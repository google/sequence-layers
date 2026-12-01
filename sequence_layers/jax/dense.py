# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Dense layers."""

from collections.abc import Callable
import dataclasses
import typing
from typing import Any, override

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
from sequence_layers.jax import meta
from sequence_layers.jax import normalization
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import dense as spec

__all__ = (
    # go/keep-sorted start
    'Dense',
    'DenseShaped',
    'EinsumDense',
    # go/keep-sorted end
)


def _validate_and_promote_dense_dtype(
    layer_name: str,
    input_dtype: types.DType,
    param_dtype: types.DType,
    compute_dtype: types.DType | None,
) -> types.DType:
  """Validates numeric input dtype and returns promoted inexact output dtype."""
  if not (utils.is_inexact(input_dtype) or utils.is_integral(input_dtype)):
    raise ValueError(
        f'{layer_name} requires a numeric (floating-point, complex, or integer)'
        f' input dtype, got {input_dtype=}.'
    )
  return utils.get_promoted_dtype(input_dtype, param_dtype, dtype=compute_dtype)


class Dense(
    types.Stateless,
    utils.EinsumCommon,
    spec.Dense[types.Sequence, types.ChannelSpec],
):
  """A basic dense layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Dense.Config):
    """Dense config."""

    # The number of output features for the dense layer.
    features: int
    # Whether to use a bias.
    use_bias: bool = True
    # An optional activation to apply after the dense layer.
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # Initializer for the kernel.
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel. Any axes that are present in the input
    # spec are marked as FANIN.
    kernel_sharding: types.Sharding | None = None
    # Initializer for the bias, if used and not gated by another config option.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # Optional callable that returns a jnp.einsum-compatible function to use
    # instead of jnp.einsum. For example, to enable quantization aware training.
    einsum_factory: types.EinsumFactoryT | None = None
    # An optional name for the layer.
    name: str | None = None
    projectable: bool = True
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # kernel initializer.
    kernel_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # bias initializer.
    bias_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Optional quantization provider for quantization aware training.
    quantization_provider: types.QuantizationProviderT | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.features <= 0:
        raise ValueError(
            f'Expected positive integer `features`, got {self.features=}.'
        )

    @override
    def make(self) -> 'Dense':
      return Dense(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_and_promote_dense_dtype(
        type(self).__name__,
        input_dtype,
        self.config.param_dtype,
        self.config.compute_dtype,
    )

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if not input_shape or input_shape[-1] <= 0:
      raise ValueError(
          f'Dense requires at least rank 3 input. Got: {input_shape=}'
      )
    return input_shape[:-1] + (self.config.features,)

  @override
  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del constants

    # Preserve masked state if no bias or activation are in use.
    apply_fn = (
        x.apply_values
        if self.config.use_bias or self.config.activation is not None
        else x.apply_values_masked
    )

    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        **{
            'projectable': self.config.projectable,
            'axes_types': (meta.AxisType.FANIN, None),
            **(self.config.kernel_init_kwargs or {}),
        },
    )
    bias_init = None
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init,
          self.config.bias_sharding,
          **(self.config.bias_init_kwargs or {}),
      )

    return apply_fn(
        self.einsum,
        '...a,ab->...b',
        (x.shape[-1], self.config.features),
        bias_shape=(self.config.features,) if self.config.use_bias else None,
        activation=self.config.activation,
        compute_dtype=self.config.compute_dtype,
        param_dtype=self.config.param_dtype,
        precision=self.config.precision,
        kernel_init=kernel_init,
        kernel_constraint=self.kernel_constraint
        if self.config.kernel_constraint
        else None,
        training=training,
        bias_init=bias_init,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
    )


class DenseShaped(types.Stateless, utils.EinsumCommon):
  """A dense layer that transforms the channel shape."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """DenseShaped config."""

    # The expected shape of the output tensor (excluding the batch and time
    # dimension).
    output_shape: types.ShapeLike
    # Whether to use a bias, with shape imputed from `output_shape`.
    use_bias: bool = True
    # An optional activation to apply after the dense layer.
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # Initializer for the kernel.
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional sharding for the kernel. Any axes that are present in the input
    # spec are marked as FANIN.
    kernel_sharding: types.Sharding | None = None
    # Initializer for the bias, if used and not gated by another config option.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None
    projectable: bool = True
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # kernel initializer.
    kernel_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # bias initializer.
    bias_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Optional callable that returns a jnp.einsum-compatible function to use
    # instead of jnp.einsum. For example, to enable quantization aware training.
    einsum_factory: types.EinsumFactoryT | None = None
    # Optional quantization provider for quantization aware training.
    quantization_provider: types.QuantizationProviderT | None = None

    def __post_init__(self):
      super().__post_init__()
      if any(d <= 0 for d in self.output_shape):
        raise ValueError(
            'Expected positive output_shape dimensions, got'
            f' {self.output_shape}.'
        )

    def make(self) -> 'DenseShaped':
      return DenseShaped(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_and_promote_dense_dtype(
        type(self).__name__,
        input_dtype,
        self.config.param_dtype,
        self.config.compute_dtype,
    )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del input_shape, constants
    return tuple(self.config.output_shape)

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del constants

    input_channel_shape = x.channel_shape
    output_channel_shape = tuple(self.config.output_shape)

    input_einsum_dims = ''.join(
        [chr(ord('a') + i) for i in range(len(input_channel_shape))]
    )
    output_einsum_dims = ''.join([
        chr(ord('a') + i + len(input_channel_shape))
        for i in range(len(output_channel_shape))
    ])
    input_kernel_shape = input_channel_shape
    input_weight_dims = input_einsum_dims
    if not input_weight_dims:
      input_kernel_shape = (1,)
      input_weight_dims = 'I'
    output_kernel_shape = output_channel_shape
    output_weight_dims = output_einsum_dims
    if not output_weight_dims:
      output_kernel_shape = (1,)
      output_weight_dims = 'O'

    equation = f'BT{input_einsum_dims},{input_weight_dims}{output_weight_dims}->BT{output_einsum_dims}'
    kernel_shape = input_kernel_shape + output_kernel_shape
    axes_types = (meta.AxisType.FANIN,) * len(input_kernel_shape) + (
        None,
    ) * len(output_kernel_shape)

    # Preserve masked state if no bias or activation are in use.
    apply_fn = (
        x.apply_values
        if self.config.use_bias or self.config.activation is not None
        else x.apply_values_masked
    )

    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        **{
            'projectable': self.config.projectable,
            'axes_types': axes_types,
            **(self.config.kernel_init_kwargs or {}),
        },
    )
    bias_init = None
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init,
          self.config.bias_sharding,
          **(self.config.bias_init_kwargs or {}),
      )

    return apply_fn(
        self.einsum,
        equation,
        kernel_shape,
        bias_shape=output_kernel_shape if self.config.use_bias else None,
        training=training,
        activation=self.config.activation,
        compute_dtype=self.config.compute_dtype,
        param_dtype=self.config.param_dtype,
        precision=self.config.precision,
        kernel_init=kernel_init,
        bias_init=bias_init,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
    )


class EinsumDense(
    types.Stateless,
    utils.EinsumCommon,
    spec.EinsumDense[types.Sequence, types.ChannelSpec],
):
  """A dense layer that transforms the channel shape with an einsum equation.

  Equation input and output specs must have leading ellipses to broadcast over
  the batch and time dimension.

  Example:

  Input sequence: [b, t, c1, c2, c3]
  - equation = '...abc,bd->...bd'
  - output_shape = [None, c4]
  - bias_axes = 'd'
  Output sequence: [b, t, c2, c4]

  Kernel shape: [c2, c4]
  Bias shape: [c4]

  Interpretation: Every [c1, c2, c3] tensor per timestep is transformed with the
  einsum formula abc,bd->bd.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.EinsumDense.Config):
    """EinsumDense config."""

    # An equation describing the einsum to perform. This equation must be a
    # valid einsum string of the form `...ab,bc->...ac`, or where 'ab', 'bc',
    # and 'ac' can be any valid einsum axis expression sequence.
    equation: str
    # The expected shape of the output tensor (excluding the batch and time
    # dimension). You can specify None for any dimension that should be inferred
    # from the input shape.
    output_shape: list[int | None] | tuple[int | None, ...]
    # A string containing the output dimension(s) to apply a bias to. Each
    # character in the `bias_axes` string should correspond to a character in
    # the output portion of the `equation` string.
    bias_axes: str = ''

    # An optional activation to apply after the dense layer.
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # Initializer for the kernel.
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional sharding for the kernel. Any axes that are present in the input
    # spec are marked as FANIN.
    kernel_sharding: types.Sharding | None = None
    # Initializer for the bias, if used and not gated by another config option.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None
    projectable: bool = True
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # kernel initializer.
    kernel_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # bias initializer.
    bias_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Optional callable that returns a jnp.einsum-compatible function to use
    # instead of jnp.einsum. For example, to enable quantization aware training.
    einsum_factory: types.EinsumFactoryT | None = None
    # Optional quantization provider for quantization aware training.
    quantization_provider: types.QuantizationProviderT | None = None

    def __post_init__(self):
      super().__post_init__()
      if any(d is not None and d <= 0 for d in self.output_shape):
        raise ValueError(
            'Expected positive output_shape dimensions, got'
            f' {self.output_shape}.'
        )

    @override
    def make(self) -> 'EinsumDense':
      return EinsumDense(self, name=self.name)

  config: Config

  @nn.nowrap
  def _parse_and_validate_equation(self, equation) -> tuple[str, str, str]:
    if '->' not in equation:
      raise ValueError(f'equation is not valid for EinsumDense: {equation}')
    left, output_spec = equation.split('->')
    input_spec, kernel_spec = left.split(',')
    if not input_spec.startswith('...') or not output_spec.startswith('...'):
      raise ValueError('Equation must be of the form "...X,Y->...Z".')
    if 3 + len(set(input_spec[3:])) != len(input_spec):
      raise ValueError(
          f'Equation {input_spec=} must not contain duplicate variables.'
      )

    if 3 + len(set(output_spec[3:])) != len(output_spec):
      raise ValueError(
          f'Equation {output_spec=} must not contain duplicate variables.'
      )
    return input_spec, kernel_spec, output_spec

  @nn.nowrap
  def _get_and_validate_output_shape(
      self,
      input_shape: types.ShapeLike,
  ) -> types.Shape:
    input_spec, _, output_spec = self._parse_and_validate_equation(
        self.config.equation
    )
    assert input_spec.startswith('...')
    assert output_spec.startswith('...')
    # Trim '...' off.
    input_spec, output_spec = input_spec[3:], output_spec[3:]

    if len(input_spec) != len(input_shape):
      raise ValueError(
          f'Equation {input_spec=} does not match {input_shape=} rank.'
      )

    input_dims = {d: input_shape[i] for i, d in enumerate(input_spec)}
    assert len(input_dims) == len(input_spec)

    output_shape = list(self.config.output_shape)
    if len(output_spec) != len(output_shape):
      raise ValueError(
          f'Equation {output_spec=} does not match {output_shape=}.'
      )

    for i, d in enumerate(output_spec):
      if output_shape[i] is None:
        output_shape[i] = input_dims[d]
      elif d in input_dims and output_shape[i] != input_dims[d]:
        raise ValueError(
            'Input shape and output shape inconsistent for dimension '
            f'{d=}. {output_shape=} {input_shape=}'
        )
    return typing.cast(types.Shape, tuple(output_shape))

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_and_promote_dense_dtype(
        type(self).__name__,
        input_dtype,
        self.config.param_dtype,
        self.config.compute_dtype,
    )

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return self._get_and_validate_output_shape(input_shape)

  @override
  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del constants
    input_spec, kernel_spec, output_spec = self._parse_and_validate_equation(
        self.config.equation
    )
    assert input_spec.startswith('...')
    assert output_spec.startswith('...')
    # Trim '...' off.
    input_spec, output_spec = input_spec[3:], output_spec[3:]

    input_shape = x.shape
    output_shape = self._get_and_validate_output_shape(x.channel_shape)

    kernel_shape, bias_shape, _ = utils.einsum_analyze_split_string(
        (input_spec, kernel_spec, output_spec),
        self.config.bias_axes,
        input_shape,
        output_shape,
        left_elided=True,
    )

    axes_types = []
    input_only_dims = {dim for dim in input_spec if dim not in set(output_spec)}
    for dim in kernel_spec:
      if dim in input_only_dims:
        axes_types.append(meta.AxisType.FANIN)
      else:
        axes_types.append(None)

    # Preserve masked state if no bias or activation are in use.
    apply_fn = (
        x.apply_values
        if self.config.bias_axes or self.config.activation is not None
        else x.apply_values_masked
    )

    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        **{
            'projectable': self.config.projectable,
            'axes_types': tuple(axes_types),
            **(self.config.kernel_init_kwargs or {}),
        },
    )
    bias_init = None
    if bias_shape is not None:
      bias_init = utils.shard_initializer(
          self.config.bias_init,
          self.config.bias_sharding,
          **(self.config.bias_init_kwargs or {}),
      )

    return apply_fn(
        self.einsum,
        self.config.equation,
        kernel_shape,
        bias_shape,
        training=training,
        activation=self.config.activation,
        compute_dtype=self.config.compute_dtype,
        param_dtype=self.config.param_dtype,
        precision=self.config.precision,
        kernel_init=kernel_init,
        bias_init=bias_init,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
    )
