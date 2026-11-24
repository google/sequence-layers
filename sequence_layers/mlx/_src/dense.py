# Copyright 2026 Google LLC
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
"""Dense sequence layers for MLX."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import override

from mlx import nn
import mlx.core as mx
from sequence_layers.mlx import initializers
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import dense as spec

__all__ = (
    # go/keep-sorted start
    'Dense',
    'EinsumDense',
    # go/keep-sorted end
)


def _validate_and_promote_dense_dtype(
    layer_name: str,
    input_dtype: types.DType,
    param_dtype: types.DType,
    compute_dtype: types.DType | None,
) -> types.DType:
  """Validates numeric input dtype and promotes to an inexact output dtype."""
  if not (
      mx.issubdtype(input_dtype, mx.inexact)
      or mx.issubdtype(input_dtype, mx.integer)
  ):
    raise ValueError(
        f'{layer_name} requires a numeric (floating-point, complex, or integer)'
        f' input dtype, got {input_dtype=}.'
    )
  return utils.get_promoted_dtype(input_dtype, param_dtype, dtype=compute_dtype)


class Dense(types.Stateless, spec.Dense[types.Sequence, types.ChannelSpec]):
  """A basic dense layer with deferred parameter initialization."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Dense.Config):
    """Configuration for Dense."""

    features: int
    use_bias: bool = True
    activation: Callable[[mx.array], mx.array] | None = None
    # Computation and output dtype; None promotes input and param_dtype.
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    # Called with shape (in_features, features) and transposed to linear.weight.
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros_init()
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.features <= 0:
        raise ValueError(
            f'Expected positive integer `features`, got {self.features=}.'
        )

    @override
    def make(self) -> 'Dense':
      return Dense(self)

  config: Config
  linear: nn.Module | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.linear = None

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes `self.linear` on first call in `param_dtype`."""
    del constants
    if not input_spec.shape or input_spec.shape[-1] <= 0:
      raise ValueError(
          f'Dense requires at least rank 3 input. Got: {input_spec.shape=}'
      )
    if self.linear is not None:
      return
    in_features = int(input_spec.shape[-1])
    linear = nn.Linear(
        in_features, self.config.features, bias=self.config.use_bias
    )
    param_dtype = self.config.param_dtype
    kernel = types.asarray(
        self.config.kernel_init(
            None, (in_features, self.config.features), param_dtype
        )
    )
    linear.weight = mx.transpose(kernel)
    if self.config.use_bias:
      linear.bias = types.asarray(
          self.config.bias_init(None, (self.config.features,), param_dtype)
      )
    self.linear = linear

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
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
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    self._build(x.channel_spec, constants=constants)
    linear = self.linear
    assert linear is not None
    dtype = self.get_output_dtype(x.dtype)
    activation = self.config.activation

    def _project(v: mx.array) -> mx.array:
      if isinstance(linear, nn.Linear):
        weight = linear.weight.astype(dtype).T
        if 'bias' in linear:
          y = mx.addmm(linear.bias.astype(dtype), v.astype(dtype), weight)
        else:
          y = v.astype(dtype) @ weight
      elif v.size == 0:
        y = mx.zeros((*v.shape[:-1], self.config.features), dtype=dtype)
      else:
        y = linear(v.astype(dtype)).astype(dtype)
      if activation is not None:
        y = activation(y)
      return y

    if self.config.use_bias or activation is not None:
      return x.apply_values(_project)
    return x.apply_values_masked(_project)


class EinsumDense(
    types.Stateless, spec.EinsumDense[types.Sequence, types.ChannelSpec]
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
    """Configuration for EinsumDense."""

    # Einsum equation of the form ...X,Y->...Z broadcasting over batch and time.
    equation: str
    # Expected output channel shape; None entries are inferred from the input.
    output_shape: Sequence[int | None]
    # Output axis labels from equation to apply a bias to; empty disables bias.
    bias_axes: str = ''
    activation: Callable[[mx.array], mx.array] | None = None
    # Computation and output dtype; None promotes input and param_dtype.
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros_init()
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if any(d is not None and d <= 0 for d in self.output_shape):
        raise ValueError(
            'Expected positive output_shape dimensions, got'
            f' {self.output_shape}.'
        )

    @override
    def make(self) -> 'EinsumDense':
      return EinsumDense(self)

  config: Config
  kernel: mx.array | None
  bias: mx.array | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.kernel = None
    self.bias = None

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes `self.kernel` and optional `self.bias` on first call."""
    del constants
    if self.kernel is not None:
      return
    kernel_shape, bias_shape, _ = utils.analyze_einsum(
        self.config.equation,
        self.config.bias_axes,
        input_spec.shape,
        self.config.output_shape,
    )
    param_dtype = self.config.param_dtype
    self.kernel = types.asarray(
        self.config.kernel_init(None, kernel_shape, param_dtype)
    )
    if bias_shape is not None:
      self.bias = types.asarray(
          self.config.bias_init(None, bias_shape, param_dtype)
      )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return utils.get_einsum_output_shape(
        self.config.equation, input_shape, self.config.output_shape
    )

  @override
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
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    self._build(x.channel_spec, constants=constants)
    kernel = self.kernel
    assert kernel is not None
    bias = self.bias
    dtype = self.get_output_dtype(x.dtype)
    activation = self.config.activation

    def _project(v: mx.array) -> mx.array:
      return utils.einsum_project(
          v,
          kernel,
          bias,
          equation=self.config.equation,
          dtype=dtype,
          activation=activation,
      )

    if self.config.bias_axes or activation is not None:
      return x.apply_values(_project)
    return x.apply_values_masked(_project)
