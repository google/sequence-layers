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
"""Simple (generally stateless) layers."""

import abc
from collections.abc import Mapping
import dataclasses
import fractions
import functools
import math
import typing
from typing import Any, Callable, Sequence as TypingSequence

from absl import logging
import einops
import flax
import flax.core
import flax.linen as nn
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import meta
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import utils
from sequence_layers.jax._src import dataclass_repr
from sequence_layers.jax._src import types
from sequence_layers.specs._src import simple as spec
from typing_extensions import override

try:
  # JAX v0.10.0 or newer
  from jax.extend.core import valid_jaxtype
except ImportError:
  # JAX v0.9.2 or older
  from jax.core import valid_jaxtype

# pylint: disable=logging-fstring-interpolation

__all__ = (
    # go/keep-sorted start
    'Abs',
    'Add',
    'AddNoise',
    'Affine',
    'ApplySharding',
    'Argmax',
    'Cast',
    'CheckpointName',
    'Downsample1D',
    'Dropout',
    'EinopsRearrange',
    'Elu',
    'Embedding',
    'EmbeddingTranspose',
    'Emit',
    'Exp',
    'ExpandDims',
    'Flatten',
    'GatedLinearUnit',
    'GatedTanhUnit',
    'GatedUnit',
    'Gelu',
    'GlobalEinopsRearrange',
    'GlobalReshape',
    'GradientClipping',
    'Identity',
    'Lambda',
    'LeakyRelu',
    'Log',
    'Logging',
    'MaskInvalid',
    'Max',
    'Maximum',
    'Mean',
    'Min',
    'Minimum',
    'Mod',
    'MoveAxis',
    'NamedEmit',
    'NoiseSampler',
    'NormalSampler',
    'OneHot',
    'OptimizationBarrier',
    'PRelu',
    'Power',
    'Relu',
    'Reshape',
    'Scale',
    'Sigmoid',
    'Slice',
    'Snake',
    'Softmax',
    'Softplus',
    'Squeeze',
    'StopGradient',
    'Sum',
    'SwapAxes',
    'Swish',
    'Tanh',
    'Transpose',
    'TruncatedNormalSampler',
    'UniformSampler',
    'Upsample1D',
    'Upsample2D',
    # go/keep-sorted end
)


def _to_hashable_array(
    x: complex | np.ndarray | types.HashableArray,
) -> types.HashableArray:
  if isinstance(x, types.HashableArray):
    return x
  return types.HashableArray.from_array(np.asarray(x))


def _to_array(x: complex | np.ndarray | types.HashableArray) -> np.ndarray:
  if isinstance(x, types.HashableArray):
    return x.to_array()
  return np.asarray(x)


class StatelessPointwiseBroadcasting(
    types.PreservesType, types.Stateless, metaclass=abc.ABCMeta
):
  """Abstract base class for pointwise operations with broadcasting."""

  @property
  @abc.abstractmethod
  def _broadcast_parameter(self) -> np.ndarray:
    pass

  @nn.nowrap
  def _validate(
      self, parameter: np.ndarray, input_shape: types.ShapeLike
  ) -> None:
    if len(parameter.shape) > len(input_shape):
      raise ValueError(
          f'{self} parameter ({parameter}) has too many dimensions to broadcast'
          f' with the input  channel shape ({input_shape=}).'
      )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    parameter = self._broadcast_parameter
    self._validate(parameter, input_shape)
    return jnp.broadcast_shapes(input_shape, parameter.shape)


class Scale(
    StatelessPointwiseBroadcasting, spec.Scale[types.Sequence, types.ShapeDType]
):
  """Scales the input by a provided constant or array."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Scale.Config):
    """Config for Scale."""

    # The value to scale the input by. May be a numpy array, but must be
    # broadcastable to the channels dimension of the input. This value is cast
    # to the dtype of the input, so the type of the input is preserved.
    # PEP 484 says to use complex when you mean any numeric type.
    scale: complex | np.ndarray | types.HashableArray
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'scale', _to_hashable_array(self.scale))

    def make(self) -> 'Scale':
      return Scale(self, name=self.name)

  config: Config

  @property
  def _broadcast_parameter(self) -> np.ndarray:
    return _to_array(self.config.scale)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    parameter = self._broadcast_parameter
    self._validate(parameter, x.channel_shape)
    assert isinstance(self.config.scale, types.HashableArray)
    return x.apply_values_masked(lambda v: v * parameter.astype(v.dtype))


class Affine(types.PreservesType, types.Stateless):
  """Learnable additive bias and multiplicative scale scalars."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config of the learnable scale and bias layer."""

    use_bias: bool = True
    use_scale: bool = True
    shape: types.ShapeLike | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the scale.
    scale_sharding: types.Sharding | None = None
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # scale initializer.
    scale_init_kwargs: flax.core.FrozenDict[str, Any] | None = None
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # bias initializer.
    bias_init_kwargs: flax.core.FrozenDict[str, Any] | None = None

    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.shape is None:
        object.__setattr__(self, 'shape', ())

    def make(self) -> 'Affine':
      return Affine(self, name=self.name)

  def setup(self):
    cfg = self.config
    if cfg.use_scale:
      scale_init = utils.shard_initializer(
          self.config.scale_init,
          self.config.scale_sharding,
          **(self.config.scale_init_kwargs or {}),
      )
      self.scale = self.param(
          'scale', scale_init, self.config.shape, cfg.param_dtype
      )
    if cfg.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init,
          self.config.bias_sharding,
          **(self.config.bias_init_kwargs or {}),
      )
      self.bias = self.param(
          'bias', bias_init, self.config.shape, cfg.param_dtype
      )

  config: Config

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    shape = self.config.shape
    assert shape is not None

    # Check that the parameters do not have batch or time dimension.
    if len(input_shape) < len(shape):
      raise ValueError(
          f'The parameter has too many dimensions (input: {len(input_shape)},'
          f' parameter: {len(shape)}'
      )

    # This function throws a value error if the shapes are not broadcastable.
    return jnp.broadcast_shapes(input_shape, shape)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    if self.config.use_scale:
      x = x.apply_values(lambda v: v * self.scale.astype(v.dtype))
    if self.config.use_bias:
      x = x.apply_values(lambda v: v + self.bias.astype(v.dtype))
    return x


class Add(
    StatelessPointwiseBroadcasting, spec.Add[types.Sequence, types.ShapeDType]
):
  """Adds the provided constant or array to the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Add.Config):
    """Config for Add."""

    # The value to add to the input. May be a numpy array, but must be
    # broadcastable to the channels dimension of the input. This value is cast
    # to the dtype of the input, so the type of the input is preserved.
    # PEP 484 says to use complex when you mean any numeric type.
    shift: complex | np.ndarray | types.HashableArray
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'shift', _to_hashable_array(self.shift))

    def make(self) -> 'Add':
      return Add(self, name=self.name)

  config: Config

  @property
  def _broadcast_parameter(self) -> np.ndarray:
    return _to_array(self.config.shift)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    parameter = self._broadcast_parameter
    self._validate(parameter, x.channel_shape)
    assert isinstance(self.config.shift, types.HashableArray)
    return x.apply_values(lambda v: v + parameter.astype(v.dtype))


class Maximum(StatelessPointwiseBroadcasting):
  """Clips the input with the provided maximum value."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Maximum."""

    # The value to clip the input with. May be a numpy array, but must be
    # broadcastable to the channels dimension of the input. This value is cast
    # to the dtype of the input, so the type of the input is preserved.
    # PEP 484 says to use complex when you mean any numeric type.
    maximum: complex | np.ndarray | types.HashableArray
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'maximum', _to_hashable_array(self.maximum))

    def make(self) -> 'Maximum':
      return Maximum(self, name=self.name)

  config: Config

  @property
  def _broadcast_parameter(self) -> np.ndarray:
    return _to_array(self.config.maximum)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    parameter = self._broadcast_parameter
    self._validate(parameter, x.channel_shape)
    assert isinstance(self.config.maximum, types.HashableArray)
    return x.apply_values(lambda v: jnp.maximum(v, parameter.astype(v.dtype)))


class Mod(StatelessPointwiseBroadcasting):
  """Returns the remainder of division of the input by the provided divisor."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Mod."""

    # The divisor to compute the remainder with. May be a numpy array, but must
    # be broadcastable to the channels dimension of the input. This value is
    # cast to the dtype of the input, so the type of the input is preserved.
    # PEP 484 says to use complex when you mean any numeric type.
    divisor: complex | np.ndarray | types.HashableArray
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'divisor', _to_hashable_array(self.divisor))

    def make(self) -> 'Mod':
      return Mod(self, name=self.name)

  config: Config

  @property
  def _broadcast_parameter(self) -> np.ndarray:
    return _to_array(self.config.divisor)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if not (utils.is_floating(input_dtype) or utils.is_integral(input_dtype)):
      raise ValueError(
          'Mod requires a real floating-point or integer input dtype, got'
          f' {input_dtype=}.'
      )
    return input_dtype

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    parameter = self._broadcast_parameter
    self._validate(parameter, x.channel_shape)
    assert isinstance(self.config.divisor, types.HashableArray)
    return x.apply_values_masked(
        lambda v: jnp.mod(v, parameter.astype(v.dtype))
    )


class Minimum(StatelessPointwiseBroadcasting):
  """Clips the input with the provided minimum value."""

  @dataclasses.dataclass(frozen=True, unsafe_hash=True)
  class Config(types.SequenceLayerConfig):
    """Config for Minimum."""

    # The value to clip the input with. May be a numpy array, but must be
    # broadcastable to the channels dimension of the input. This value is cast
    # to the dtype of the input, so the type of the input is preserved.
    # PEP 484 says to use complex when you mean any numeric type.
    minimum: complex | np.ndarray | types.HashableArray
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'minimum', _to_hashable_array(self.minimum))

    def make(self) -> 'Minimum':
      return Minimum(self, name=self.name)

  config: Config

  @property
  def _broadcast_parameter(self) -> np.ndarray:
    return _to_array(self.config.minimum)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    parameter = self._broadcast_parameter
    self._validate(parameter, x.channel_shape)
    assert isinstance(self.config.minimum, types.HashableArray)
    return x.apply_values(lambda v: jnp.minimum(v, parameter.astype(v.dtype)))


def _require_floating_dtype(
    input_dtype: types.DType, layer_name: str
) -> types.DType:
  if not utils.is_floating(input_dtype):
    raise ValueError(
        f'{layer_name} requires a floating-point input dtype, got'
        f' {input_dtype=}.'
    )
  return input_dtype


def _require_inexact_dtype(
    input_dtype: types.DType, layer_name: str
) -> types.DType:
  if not utils.is_inexact(input_dtype):
    raise ValueError(
        f'{layer_name} requires floating-point or complex input dtype, got'
        f' {input_dtype=}.'
    )
  return input_dtype


class _ReduceChannels(
    types.PreservesType, types.Stateless, metaclass=abc.ABCMeta
):
  """Abstract base class for reductions over the channels dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for _Reduce."""

    # The axis or axes to reduce over. Negative axis values are supported.
    axis: int | TypingSequence[int] | None = -1
    keepdims: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if isinstance(self.axis, int):
        object.__setattr__(self, 'axis', (self.axis,))

    def make(self) -> '_ReduceChannels':
      raise NotImplementedError()

  config: Config

  @property
  @abc.abstractmethod
  def _reduce_fn(self) -> Callable[..., jax.Array]:
    ...

  @property
  def supports_step(self) -> bool:
    return True

  @nn.nowrap
  def _validate_axis(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    """Validates the axis to reduce over."""
    rank = len(input_shape) + 2
    cfg_axis = self.config.axis
    if isinstance(cfg_axis, int):
      cfg_axis = (cfg_axis,)
    if cfg_axis is not None:
      axis = [a + rank if a < 0 else a for a in cfg_axis]
    else:
      axis = list(range(2, rank))
    for a in axis:
      if a < 2 or a >= rank:
        raise ValueError(
            f'Reduction axis {a} is invalid for input shape {input_shape}.'
            ' The batch and time dimensions cannot be reduced over.'
        )
    if len(set(axis)) != len(axis):
      raise ValueError(
          f'Duplicate reduction axes {self.config.axis} for input shape'
          f' {input_shape}.'
      )
    return tuple(axis)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    axis = self._validate_axis(input_shape)
    if self.config.keepdims:
      return tuple(1 if i + 2 in axis else d for i, d in enumerate(input_shape))
    else:
      return tuple(d for i, d in enumerate(input_shape) if i + 2 not in axis)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    axis = self._validate_axis(x.channel_shape)
    return x.apply_values_masked(
        self._reduce_fn, axis=axis, keepdims=self.config.keepdims
    )


class Mean(_ReduceChannels):
  """Computes the mean over the specified axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(_ReduceChannels.Config):
    """Config for Mean."""

    def make(self) -> 'Mean':
      return Mean(self, name=self.name)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @property
  def _reduce_fn(self) -> Callable[..., jax.Array]:
    return jnp.mean


class Min(_ReduceChannels):
  """Computes the minimum over the specified axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(_ReduceChannels.Config):
    """Config for Min."""

    def make(self) -> 'Min':
      return Min(self, name=self.name)

  @property
  def _reduce_fn(self) -> Callable[..., jax.Array]:
    return jnp.min


class Max(_ReduceChannels):
  """Computes the maximum over the specified axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(_ReduceChannels.Config):
    """Config for Max."""

    def make(self) -> 'Max':
      return Max(self, name=self.name)

  @property
  def _reduce_fn(self) -> Callable[..., jax.Array]:
    return jnp.max


class Sum(_ReduceChannels):
  """Computes the sum over the specified axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(_ReduceChannels.Config):
    """Config for Sum."""

    def make(self) -> 'Sum':
      return Sum(self, name=self.name)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if jnp.dtype(input_dtype) == jnp.bool_:
      raise ValueError('Sum does not support boolean input dtype.')
    return input_dtype

  @property
  def _reduce_fn(self) -> Callable[..., jax.Array]:
    return jnp.sum


class Abs(
    types.StatelessPointwiseFunctor, spec.Abs[types.Sequence, types.ShapeDType]
):
  """Absolute value layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Abs.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Abs':
      return Abs(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    return typing.cast(types.ValuesT, jnp.abs(values)), mask

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    # The absolute value of complex numbers is a real magnitude.
    match input_dtype:
      case jnp.complex64:
        return jnp.float32
      case jnp.complex128:
        return jnp.float64
      case _:
        return input_dtype


class Cast(
    types.StatelessPointwiseFunctor, spec.Cast[types.Sequence, types.ShapeDType]
):
  """Cast input values to the specified type."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Cast.Config):
    dtype: types.DType
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Cast':
      return Cast(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    return values.astype(self.config.dtype), mask

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self.config.dtype


class _BaseGatedUnit(types.PreservesType, types.Stateless):
  """Shared base class for gated units."""

  config: 'GatedUnit.Config'

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    channels = x.values.shape[-1]
    if self.config.interleave:
      feature_gate = x.values.reshape(*x.values.shape[:-1], channels // 2, 2)
      feature, gate = jnp.split(feature_gate, 2, axis=-1)
      feature = jnp.squeeze(feature, axis=-1)
      gate = jnp.squeeze(gate, axis=-1)
    else:
      feature, gate = jnp.split(x.values, 2, axis=-1)
    if self.config.feature_activation:
      feature = self.config.feature_activation(feature)
    if self.config.gate_activation:
      gate = self.config.gate_activation(gate)
    values = feature * gate
    return types.Sequence(values, x.mask)

  @nn.nowrap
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
          f'{type(self).__name__} requires at least rank 3 input with positive'
          f' channels, got {input_shape=}.'
      )
    channels = input_shape[-1]
    if channels % 2 != 0:
      raise ValueError(
          f'Final dimension of input ({input_shape=}) to {self} must have an'
          ' even number of channels.'
      )
    return input_shape[:-1] + (channels // 2,)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if (
        self.config.feature_activation is not None
        or self.config.gate_activation is not None
    ):
      return _require_inexact_dtype(input_dtype, type(self).__name__)
    if jnp.dtype(input_dtype) == jnp.bool_:
      raise ValueError(
          f'{type(self).__name__} does not support boolean inputs, got'
          f' {input_dtype=}.'
      )
    return input_dtype


class GatedUnit(
    _BaseGatedUnit, spec.GatedUnit[types.Sequence, types.ShapeDType]
):
  """Computes a generalized Gated Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GatedUnit.Config):
    """Configuration for GatedUnit."""

    # Optional activation applied to the feature half of the split input.
    feature_activation: Callable[[jax.Array], jax.Array] | None
    # Optional activation applied to the gate half of the split input.
    gate_activation: Callable[[jax.Array], jax.Array] | None
    # An optional name for the layer.
    name: str | None = None
    # If True, reshapes the trailing 2 * C channel dimension to (C, 2) and
    # splits interleaved (feature, gate) pairs along axis=-1 rather than
    # splitting contiguous halves. Interleaving keeps matching (feature, gate)
    # pairs co-located on each shard when a fused upstream 2 * C projection is
    # tensor-parallel sharded along its trailing channel axis, avoiding a
    # cross-shard reshard before multiplying feature and gate.
    interleave: bool = False

    def make(self) -> 'GatedUnit':
      return GatedUnit(self, name=self.name)

  config: Config


def _tanh(in_at_least_fp32: bool) -> Callable[[jax.Array], jax.Array]:
  if in_at_least_fp32:
    return utils.maybe_in_at_least_fp32(True)(
        functools.partial(jax.lax.tanh, accuracy=jax.lax.AccuracyMode.HIGHEST)
    )
  return jax.nn.tanh


def _sigmoid(
    in_at_least_fp32: bool,
) -> Callable[[jax.Array], jax.Array]:
  if in_at_least_fp32:
    return utils.maybe_in_at_least_fp32(True)(
        functools.partial(
            jax.lax.logistic, accuracy=jax.lax.AccuracyMode.HIGHEST
        )
    )
  return jax.nn.sigmoid


def _swish(
    in_at_least_fp32: bool,
) -> Callable[[jax.Array], jax.Array]:
  if in_at_least_fp32:
    return utils.maybe_in_at_least_fp32(True)(
        lambda x: x * jax.lax.logistic(x, accuracy=jax.lax.AccuracyMode.HIGHEST)
    )
  return jax.nn.swish


def _gelu(
    approximate: bool,
    in_at_least_fp32: bool,
) -> Callable[[jax.Array], jax.Array]:
  """Returns a GELU activation function."""
  if in_at_least_fp32 and approximate:

    def _approx_gelu_highest(values: jax.Array) -> jax.Array:
      u = math.sqrt(8.0 / math.pi) * (values + 0.044715 * (values**3))
      return values * jax.lax.logistic(u, accuracy=jax.lax.AccuracyMode.HIGHEST)

    return utils.maybe_in_at_least_fp32(True)(_approx_gelu_highest)
  return utils.maybe_in_at_least_fp32(in_at_least_fp32)(
      functools.partial(jax.nn.gelu, approximate=approximate)
  )


class GatedLinearUnit(
    _BaseGatedUnit, spec.GatedLinearUnit[types.Sequence, types.ShapeDType]
):
  """Computes a Gated Linear Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GatedLinearUnit.Config):
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'GatedLinearUnit':
      return GatedLinearUnit(
          GatedUnit.Config(
              None, _sigmoid(self.in_at_least_fp32), name=self.name
          ),
          name=self.name,
      )


class GatedTanhUnit(
    _BaseGatedUnit, spec.GatedTanhUnit[types.Sequence, types.ShapeDType]
):
  """Computes a Gated Tanh Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GatedTanhUnit.Config):
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'GatedTanhUnit':
      return GatedTanhUnit(
          GatedUnit.Config(
              _tanh(self.in_at_least_fp32),
              _sigmoid(self.in_at_least_fp32),
              name=self.name,
          ),
          name=self.name,
      )


class GradientClipping(types.PreservesType, types.StatelessPointwise):
  """Identity except the gradient is clipped."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for GradientClipping."""

    clip_value: float
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.clip_value <= 0:
        raise ValueError(
            f'Expected positive `clip_value`, got {self.clip_value=}.'
        )

    def make(self) -> 'GradientClipping':
      return GradientClipping(self, name=self.name)

  config: Config

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training

    @jax.custom_gradient
    def _clip_gradient(values):
      def _custom_gradient(input_gradients):
        return (
            jnp.clip(
                input_gradients,
                -self.config.clip_value,
                +self.config.clip_value,
            ),
        )

      return values, _custom_gradient

    return x.apply_values_masked(_clip_gradient)


class StopGradient(types.PreservesType, types.StatelessPointwiseFunctor):
  """An identity layer that stops gradient flow.

  The forward pass is an identity function, but ``jax.lax.stop_gradient`` is
  applied to the values, preventing gradients from flowing through this layer
  during backpropagation. This can be inserted at any point in a ``Serial``
  config to block gradient flow between upstream and downstream layers.

  Example usage::

    sl.Serial.Config(layers=[
        encoder,
        sl.StopGradient.Config(),  # Gradients from decoder won't reach encoder.
        decoder,
    ])
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    # An optional name for the layer.
    name: str | None = 'stop_gradient'

    def make(self) -> 'StopGradient':
      return StopGradient(name=self.name)

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    return jax.lax.stop_gradient(values), mask


class Identity(
    types.PreservesType,
    types.StatelessPointwise,
    spec.Identity[types.Sequence, types.ShapeDType],
):
  """Identity pass-through of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Identity.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Identity':
      return Identity(name=self.name)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    return x


class ApplySharding(types.PreservesType, types.StatelessPointwise):
  """Applies sharding annotations to the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    values_sharding: types.Sharding | None = None
    mask_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'ApplySharding':
      return ApplySharding(self, name=self.name)

  config: Config

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training

    # If only values sharding is provided, use the first two dimensions for the
    # mask sharding.
    values_sharding = self.config.values_sharding
    mask_sharding = self.config.mask_sharding
    if values_sharding and not mask_sharding:
      mask_sharding = values_sharding[:2]

    def shard_values_mask(values, mask):
      values = sharding_lib.shard(values, values_sharding)
      mask = sharding_lib.shard(mask, mask_sharding)
      return values, mask

    return x.apply_masked(shard_values_mask)


class OptimizationBarrier(types.PreservesType, types.StatelessPointwise):
  """Applies an optimization barrier to the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    apply_to_mask: bool = False
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'OptimizationBarrier':
      return OptimizationBarrier(self, name=self.name)

  config: Config

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training

    def shard_values_mask(values, mask):
      values = jax.lax.optimization_barrier(values)
      if self.config.apply_to_mask:
        mask = jax.lax.optimization_barrier(mask)
      return values, mask

    return x.apply_masked(shard_values_mask)


class Lambda(types.Stateless, spec.Lambda[types.Sequence, types.ShapeDType]):
  """A SequenceLayer that wraps a Python lambda function.

  The wrapped lambda is assumed to be stateless. The receptive field of the
  function in the time dimension should be 1 (i.e. no information crosses
  timesteps). The function may change the shape and dtype of the input.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Lambda.Config):
    """Configuration for a Lambda layer."""

    # If sequence_input is True, a callable that takes an sl.Sequence and
    # returns an sl.Sequence. If sequence_input is False, a callable that takes
    # a jax.Array and returns a jax.Array. The function should be a pure,
    # stateless function of the inputs and its receptive field should be 1.
    fn: (
        Callable[[jax.Array], jax.Array]
        | Callable[[types.Sequence], types.Sequence]
    )
    # If true, the callable accepts and returns sequences.
    sequence_input: bool = False
    # If true, the output of fn is assumed to have potentially changed the
    # masked status of its inputs.
    mask_required: bool = True
    # If get_output_shape or get_output_dtype are called, the input_spec to use
    # for type or shape information (respectively). Prefer to use
    # get_output_spec to avoid having to specify this.
    expected_input_spec: types.ChannelSpec | None = None
    # Whether to validate that inputs match expected_input_spec when provided.
    validate_input_spec: bool = True
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Lambda':
      return Lambda(self, name=self.name)

  config: Config

  @property
  def supports_step(self) -> bool:
    return True

  def _validate_input_spec(self, input_spec: types.ChannelSpec) -> None:
    if (
        self.config.validate_input_spec
        and (expected_input_spec := self.config.expected_input_spec) is not None
    ):
      if (
          expected_input_spec.shape != input_spec.shape
          or expected_input_spec.dtype != input_spec.dtype
      ):
        raise ValueError(
            f'Input to Lambda layer ({self.name=}, {self.config.fn=},'
            f' {input_spec=}) does not match expected input spec'
            f' {expected_input_spec=}'
        )

  def get_output_spec(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> types.ChannelSpec:
    self._validate_input_spec(input_spec)
    fn_input_spec: types.Sequence | types.ShapeDType
    if self.config.sequence_input:
      fn_input_spec = types.Sequence(
          types.ShapeDType(
              (1, 1) + tuple(input_spec.shape),
              input_spec.dtype,
          ),
          types.ShapeDType((1, 1), jnp.bool_),
      )
    else:
      fn_input_spec = types.ShapeDType(
          (1, 1) + tuple(input_spec.shape),
          input_spec.dtype,
      )
    output_spec = jax.eval_shape(self.config.fn, fn_input_spec)
    return jax.ShapeDtypeStruct(output_spec.shape[2:], output_spec.dtype)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    # We don't know the input shape.
    if self.config.expected_input_spec is None:
      raise ValueError(
          f'get_output_dtype requires expected_input_spec. {self.config=}'
      )
    return self.get_output_spec(
        jax.ShapeDtypeStruct(
            tuple(self.config.expected_input_spec.shape), input_dtype
        )
    ).dtype

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    # We don't know the input dtype.
    if self.config.expected_input_spec is None:
      raise ValueError(
          f'get_output_shape requires expected_input_spec. {self.config=}'
      )
    return self.get_output_spec(
        jax.ShapeDtypeStruct(
            tuple(input_shape), self.config.expected_input_spec.dtype
        )
    ).shape

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._validate_input_spec(x.channel_spec)
    if self.config.sequence_input:
      fn = typing.cast(
          Callable[[types.Sequence], types.Sequence], self.config.fn
      )
      y = fn(x)
      if y.shape[:2] != x.shape[:2]:
        raise ValueError(
            f'sl.Lambda function ({self.config.fn=}) should not change the'
            f' batch or time shape of the input. fn({x.shape=}) -> {y.shape}'
        )
    else:
      # TODO(b/325346885): Use apply_values/apply_values_masked when the pytype
      # bug is resolved.
      values = self.config.fn(x.values)
      if values.shape[:2] != x.shape[:2]:
        raise ValueError(
            f'sl.Lambda function ({self.config.fn=}) should not change the'
            f' batch or time shape of the input. fn({x.shape=}) ->'
            f' {values.shape=}'
        )
      if self.config.mask_required:
        y = types.Sequence(values, x.mask)
      else:
        y = type(x)(values, x.mask)

    return y


class CheckpointName(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.CheckpointName[types.Sequence, types.ShapeDType],
):
  """Applies a checkpoint name to the sequence values."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.CheckpointName.Config):
    checkpoint_name: str
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'CheckpointName':
      return CheckpointName(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    values = jax.ad_checkpoint.checkpoint_name(
        values, self.config.checkpoint_name
    )
    return values, mask


class Snake(types.StatelessPointwiseFunctor):
  """The "snake" activation, i.e. x + 1/beta * sin^2(x*alpha) activation.

  Originally proposed in: https://arxiv.org/abs/2006.08195

  Follows the extension in BigVGAN: https://arxiv.org/abs/2206.04658
  which uses a separate beta, models a parameter per channel dimension, and
  learns the parameters in log scale.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Snake."""

    separate_beta: bool
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Snake':
      return Snake(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _require_floating_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(input_dtype, self.config.param_dtype)

  @nn.compact
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    channel_shape = values.shape[2:]
    alpha_log = self.param(
        'alpha_log',
        nn.initializers.zeros_init(),
        channel_shape,
        self.config.param_dtype,
    )
    alpha = jnp.exp(alpha_log)[jnp.newaxis, jnp.newaxis, ...]
    if self.config.separate_beta:
      beta_log = self.param(
          'beta_log',
          nn.initializers.zeros_init(),
          channel_shape,
          self.config.param_dtype,
      )
      beta = jnp.exp(beta_log)[jnp.newaxis, jnp.newaxis, ...]
    else:
      beta = alpha

    values += jnp.square(jnp.sin(values * alpha)) / (beta + 1e-12)
    return values, mask


class Tanh(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Tanh[types.Sequence, types.ShapeDType],
):
  """A tanh layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Tanh.Config):
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'Tanh':
      return Tanh(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if self.config.in_at_least_fp32:
      return _require_floating_dtype(input_dtype, type(self).__name__)
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = _tanh(self.config.in_at_least_fp32)(values)
    return typing.cast(types.ValuesT, out), mask


class Relu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Relu[types.Sequence, types.ShapeDType],
):
  """A Relu layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Relu.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Relu':
      return Relu(name=self.name)

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if not (utils.is_floating(input_dtype) or utils.is_integral(input_dtype)):
      raise ValueError(
          'Relu requires floating-point or integer input dtype, got'
          f' {input_dtype=}.'
      )
    return input_dtype

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    return typing.cast(types.ValuesT, jax.nn.relu(values)), mask


class LeakyRelu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.LeakyRelu[types.Sequence, types.ShapeDType],
):
  """A Leaky Relu layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.LeakyRelu.Config):
    negative_slope: complex = 0.01
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'LeakyRelu':
      return LeakyRelu(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = jax.nn.leaky_relu(values, self.config.negative_slope)
    return typing.cast(types.ValuesT, out), mask


class PRelu(types.PreservesType, types.StatelessPointwiseFunctor):
  """Parametric Relu, i.e., a Leaky Relu where the negative slope is learnable."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    negative_slope_init: float = 0.01
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'PRelu':
      return PRelu(self, name=self.name)

  config: Config

  def setup(self):
    self.negative_slope = self.param(
        'negative_slope',
        lambda k: jnp.array(
            self.config.negative_slope_init, self.config.param_dtype
        ),
    )

  @property
  def mask_required(self) -> bool:
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = jnp.where(
        values >= 0,
        values,
        self.negative_slope.astype(values.dtype) * values,
    )
    return typing.cast(types.ValuesT, out), mask


class Elu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Elu[types.Sequence, types.ShapeDType],
):
  """An elu activation layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Elu.Config):
    alpha: complex = 1.0
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Elu':
      return Elu(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = jax.nn.elu(values, self.config.alpha)
    return typing.cast(types.ValuesT, out), mask


class Exp(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Exp[types.Sequence, types.ShapeDType],
):
  """An exp layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Exp.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Exp':
      return Exp(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    return typing.cast(types.ValuesT, jnp.exp(values)), mask


class Log(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Log[types.Sequence, types.ShapeDType],
):
  """A log layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Log.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Log':
      return Log(self, name=self.name)

  config: Config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    # Substitute 1 on invalid timesteps so log(0) on zero-masked padding does
    # not produce -inf forward values or 1/0 = inf VJP derivatives (0 * inf =
    # NaN in backward gradients). Since log(1) == 0, MaskedSequence is
    # preserved.
    values = types.Sequence(values, mask).mask_invalid(1).values
    out = jnp.log(values)
    return typing.cast(types.ValuesT, out), mask


class Power(types.StatelessPointwiseFunctor):
  """Raises the input to the specified power."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    power: complex = 1.0
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Power':
      return Power(self, name=self.name)

  config: Config

  @property
  @override
  def mask_required(self) -> bool:
    return True

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if jnp.dtype(input_dtype) == jnp.bool_:
      raise ValueError('Power does not support boolean input dtype.')
    if isinstance(self.config.power, complex):
      if (
          self.config.power.imag != 0
          or self.config.power.real < 0
          or not float(self.config.power.real).is_integer()
      ):
        _require_inexact_dtype(input_dtype, type(self).__name__)
    elif self.config.power < 0 or not float(self.config.power).is_integer():
      _require_inexact_dtype(input_dtype, type(self).__name__)
    return jnp.result_type(input_dtype, self.config.power)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    # Substitute 1 on invalid timesteps so 0**power on zero-masked padding does
    # not produce NaN/inf forward values (for power <= 0) or infinite VJP
    # derivatives (for real(power) < 1) that cause 0 * inf = NaN in backward
    # gradients.
    values = types.Sequence(values, mask).mask_invalid(1).values
    out = jnp.power(values, self.config.power)
    return typing.cast(types.ValuesT, out), mask


class Sigmoid(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Sigmoid[types.Sequence, types.ShapeDType],
):
  """A sigmoid layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Sigmoid.Config):
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'Sigmoid':
      return Sigmoid(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = _sigmoid(self.config.in_at_least_fp32)(values)
    return typing.cast(types.ValuesT, out), mask


class Softplus(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Softplus[types.Sequence, types.ShapeDType],
):
  """A softplus layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Softplus.Config):
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'Softplus':
      return Softplus(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    softplus_fn = utils.maybe_in_at_least_fp32(self.config.in_at_least_fp32)(
        jax.nn.softplus
    )
    return softplus_fn(values), mask


class Softmax(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Softmax[types.Sequence, types.ShapeDType],
):
  """A softmax layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Softmax.Config):
    axis: int = -1
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'Softmax':
      return Softmax(self, name=self.name)

  config: Config

  @nn.nowrap
  def _validate_axis(self, input_shape: types.ShapeLike) -> int:
    ndim = len(input_shape) + 2
    axis = (
        self.config.axis if self.config.axis >= 0 else ndim + self.config.axis
    )
    if axis < 2 or axis >= ndim:
      raise ValueError(
          'Softmax axis must refer to a channels dimension (got'
          f' axis={self.config.axis} for channel shape={input_shape}).'
      )
    return axis

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    self._validate_axis(input_shape)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    axis = self._validate_axis(values.shape[2:])
    softmax_fn = utils.maybe_in_at_least_fp32(self.config.in_at_least_fp32)(
        functools.partial(jax.nn.softmax, axis=axis)
    )
    return softmax_fn(values), mask


class Swish(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Swish[types.Sequence, types.ShapeDType],
):
  """A Swish layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Swish.Config):
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'Swish':
      return Swish(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = _swish(self.config.in_at_least_fp32)(values)
    return typing.cast(types.ValuesT, out), mask


class Gelu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Gelu[types.Sequence, types.ShapeDType],
):
  """A Gaussian Error Linear Unit (GELU) layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Gelu.Config):
    approximate: bool = True
    # An optional name for the layer.
    name: str | None = None
    in_at_least_fp32: bool = False

    def make(self) -> 'Gelu':
      return Gelu(self, name=self.name)

  config: Config

  @property
  def mask_required(self):
    return False

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def fn(
      self,
      values: types.ValuesT,
      mask: types.MaskT,
  ) -> tuple[types.ValuesT, types.MaskT]:
    out = _gelu(self.config.approximate, self.config.in_at_least_fp32)(values)
    return typing.cast(types.ValuesT, out), mask


class Slice(types.PreservesType, types.Stateless):
  """Slices the channels dimensions of input tensors."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Slice."""

    # A slice to apply to each channel dimension of the input sequence. Follows
    # numpy strided-slice semantics:
    # - tuple[int | None, int | None, int | None]: An explicit
    #   slice(start, stop, step) for the dimension.
    # - int: An index to slice.
    # - None: Insert a dimension at this position.
    # The number of non-None entries in slices must match the number of channel
    # dimensions.
    slices: TypingSequence[
        tuple[int | None, int | None, int | None] | int | None
    ]
    # An optional name for the layer.
    name: str | None = None

    def as_slices(self) -> tuple[slice | int | None, ...]:
      return tuple(
          slice(*s) if isinstance(s, tuple) else s for s in self.slices
      )

    def make(self) -> 'Slice':
      return Slice(self, name=self.name)

  config: Config

  def _validate_slice_for_input_shape(self, input_shape: types.ShapeLike):
    input_shape = tuple(input_shape)
    # None (jnp.newaxis) dimensions are expansions.
    non_none_dimensions = sum(1 for s in self.config.slices if s is not None)
    if non_none_dimensions != len(input_shape):
      raise ValueError(
          'Slice has wrong size for input: input_shape=%s slices=%s'
          % (input_shape, self.config.slices)
      )
    input_index = 0
    for slice_i in self.config.slices:
      if isinstance(slice_i, tuple):
        if len(slice_i) > 3:
          raise ValueError(f'Invalid slice tuple: {slice_i}')
        if len(slice_i) == 3 and slice_i[2] == 0:
          raise ValueError(f'Slice step cannot be zero: {slice_i}')
        input_index += 1
      elif isinstance(slice_i, int):
        dim = input_shape[input_index]
        if slice_i < -dim or slice_i >= dim:
          raise ValueError(
              f'Slice index {slice_i} out of bounds for dimension size {dim}.'
          )
        input_index += 1
      elif slice_i is None:
        pass
      else:
        raise NotImplementedError(
            f'Unsupported slice type: {type(slice_i)}, {slice_i}'
        )

  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    self._validate_slice_for_input_shape(input_shape)
    output_dims = []
    input_index = 0

    # Compute the output shape:
    # - int: Remove the current input dimension.
    # - slice: Compute the output dimension size using slice.indices.
    # - None (tf.newaxis): Add a dimension.
    for slice_i in self.config.slices:
      if isinstance(slice_i, tuple):
        slice_i = slice(*slice_i)
        # Use slice.indices(dim_size) to figure out the new length of the
        # dimension.
        output_dims.append(
            len(range(*slice_i.indices(input_shape[input_index])))
        )
        input_index += 1
      elif isinstance(slice_i, int):
        # Skip this input dimension.
        input_index += 1
      elif slice_i is None:
        # Add a dimension.
        output_dims.append(1)
      else:
        raise NotImplementedError(
            f'Unsupported slice type: {type(slice_i)}, {slice_i}'
        )
    return tuple(output_dims)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Slice the batch and time dimensions with [:, :].
    full_slice = (
        slice(None, None, None),
        slice(None, None, None),
    ) + self.config.as_slices()
    self._validate_slice_for_input_shape(x.channel_shape)
    # Masking status is unchanged by the slice.
    return x.apply_values_masked(lambda v: v.__getitem__(full_slice))


class Flatten(
    types.PreservesType,
    types.Stateless,
    spec.Flatten[types.Sequence, types.ShapeDType],
):
  """Flattens the channel dimensions of the input sequence.

  An input sequence with shape [batch_size, time, ...] is reshaped to
  [batch_size, time, prod(...)]. The mask is unchanged.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Flatten.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Flatten':
      return Flatten(name=self.name)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return (math.prod(input_shape),)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    batch_size, time = x.values.shape[:2]
    num_elements = math.prod(x.channel_shape)
    return x.apply_values_masked(jnp.reshape, [batch_size, time, num_elements])


class OneHot(types.Stateless, spec.OneHot[types.Sequence, types.ShapeDType]):
  """Computes one-hot vector of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.OneHot.Config):
    """Config for OneHot."""

    depth: int
    # The dtype of the layer's computations.
    compute_dtype: types.DType = jnp.float32
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.depth <= 0:
        raise ValueError(f'Expected positive `depth`, got {self.depth=}.')

    def make(self) -> 'OneHot':
      return OneHot(self, name=self.name)

  config: Config

  @nn.nowrap
  def _validate(self, dtype: types.DType):
    if not jnp.issubdtype(dtype, jnp.integer):
      raise ValueError(
          'Input to OneHot must be an integer or unsigned integer. Got:'
          f' {dtype}'
      )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    return tuple(input_shape) + (self.config.depth,)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    self._validate(input_dtype)
    return self.config.compute_dtype

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    # "0" is mapped to "[1] + [0] * (depth - 1)", so mask status is not
    # preserved.
    return x.apply_values(
        lambda v: jax.nn.one_hot(
            v, self.config.depth, dtype=self.config.compute_dtype
        )
    )


class Embedding(
    types.Stateless, spec.Embedding[types.Sequence, types.ShapeDType]
):
  """Computes embeddings of integer input codes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Embedding.Config):
    """Config for Embedding."""

    # Dimensionality of the embedded values.
    dimension: int
    # The number of embeddings in the embedding table. Inputs are expected to be
    # in the range [0, num_embeddings).
    num_embeddings: int
    # The dtype of the layer's computations (i.e. the output embeddings).
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # By default, initialize embeddings to have a norm of 1.
    embedding_init: nn.initializers.Initializer = nn.linear.default_embed_init
    # Optional sharding for the embedding table.
    embedding_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None
    embedding_param_name: str = 'embedding'
    projectable: bool = True

    def __post_init__(self):
      super().__post_init__()
      if self.dimension <= 0:
        raise ValueError(
            f'Expected positive `dimension`, got {self.dimension=}.'
        )
      if self.num_embeddings <= 0:
        raise ValueError(
            f'Expected positive `num_embeddings`, got {self.num_embeddings=}.'
        )

    def make(self) -> 'Embedding':
      return Embedding(self, name=self.name)

  config: Config

  def setup(self):
    self.embedding = self.param(
        self.config.embedding_param_name,
        utils.shard_initializer(
            self.config.embedding_init,
            self.config.embedding_sharding,
            projectable=self.config.projectable,
            axes_types=(meta.AxisType.CHANNEL, meta.AxisType.FANIN),
            labels=frozenset([meta.IS_EMBEDDING]),
        ),
        (self.config.num_embeddings, self.config.dimension),
        self.config.param_dtype,
    )

  @nn.nowrap
  def _validate(self, dtype: types.DType):
    if not jnp.issubdtype(dtype, jnp.integer):
      raise ValueError(
          'Input to Embedding must be an integer or unsigned integer, got:'
          f' {dtype}'
      )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    return tuple(input_shape) + (self.config.dimension,)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    self._validate(input_dtype)
    if self.config.compute_dtype is None:
      return self.config.param_dtype
    return self.config.compute_dtype

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    embedding = self.embedding
    (embedding,) = nn.dtypes.promote_dtype(
        embedding, dtype=self.config.compute_dtype, inexact=False
    )
    return x.apply_values(lambda v: jnp.take(embedding, v, axis=0))

  def attend(
      self,
      x: types.Sequence,
      embedding_dtype: types.DType | None = None,
      compute_dtype: types.DType | None = None,
  ) -> types.Sequence:
    """Attend over the embedding using a query array.

    Args:
      x: Sequence whose last dimension's size is equal to ``dimension`` of the
        embedding.
      embedding_dtype: Optionally override the Embedding parameters' dtype. Used
        by containers like EmbeddingTranspose that call attend(), to achieve
        behavior consistent with their dtype settings.
      compute_dtype: Optionally overrides Embedding.dtype for computation.
        Useful for e.g. computing logits with a upcast dtype.

    Returns:
      A Sequence with final dim ``num_embeddings`` corresponding to the batched
      inner-product of the array of query vectors against each embedding.
      Commonly used for weight-sharing between embeddings and logit transform
      in NLP models.

    Raises:
      ValueError: Input query does not have a channel dimension (i.e., 0-dim).
    """
    if not x.channel_shape:
      raise ValueError('Input query must have a channel dimension.')
    values = x.values
    embedding = (
        self.embedding.astype(embedding_dtype)
        if embedding_dtype
        else self.embedding
    )
    values, embedding = nn.dtypes.promote_dtype(
        values, embedding, dtype=(compute_dtype or self.config.compute_dtype)
    )
    return type(x)(jnp.dot(values, embedding.T), x.mask)


class EmbeddingTranspose(types.Stateless):
  """Wraps a bound Embedding layer to be attended upon (e.g. pre-softmax)."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for EmbeddingTranspose."""

    # Embedding layer to allow weight sharing. If not weight sharing, prefer to
    # use Embedding directly instead of wrapping it with EmbeddingTranspose.
    embedding: Embedding

    # Whether to use a bias, with shape imputed from `output_shape`.
    use_bias: bool = True
    # Initializer for the bias.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding = None

    # The dtype of the layer's computations. If set, overrides embedding's
    # compute_dtype.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters. If set, overrides embedding's
    # param_dtype.
    param_dtype: types.DType | None = None
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'EmbeddingTranspose':
      return EmbeddingTranspose(self, name=self.name)

  config: Config

  @override
  def setup(self):
    # Bind the Embedding as a submodule. If it is not already parented, this
    # also ensures that Embedding is initialized alongside this layer.
    self.embedding = self.config.embedding

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _require_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype,
        self.config.param_dtype or self.embedding.config.param_dtype,
        dtype=self.config.compute_dtype or self.embedding.config.compute_dtype,
    )

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if (
        not input_shape
        or input_shape[-1] != self.config.embedding.config.dimension
    ):
      raise ValueError(
          "Input query's final channel dimension must be equal to the embedding"
          ' dimension.'
      )
    return (*input_shape[:-1], self.config.embedding.config.num_embeddings)

  @override
  @types.check_layer
  @nn.compact
  def layer(
      self,
      x: types.Sequence,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants

    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.embedding.config.num_embeddings,),
          self.config.param_dtype or self.embedding.config.param_dtype,
      )
    else:
      bias = None

    ret = self.embedding.attend(
        x,
        compute_dtype=self.config.compute_dtype,
        embedding_dtype=self.config.param_dtype,
    )
    if bias is not None:
      ret = ret.apply_values(lambda x: utils.bias_add(x, bias.astype(x.dtype)))

    return ret


class ExpandDims(
    types.PreservesType,
    types.Stateless,
    spec.ExpandDims[types.Sequence, types.ShapeDType],
):
  """Applies jnp.expand_dims to the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.ExpandDims.Config):
    """Configuration for ExpandDims."""

    # The axis or axes in the channel shape to expand dims on.
    # For example, axis (0, -2) maps [b, t, c, d] to [b, t, 1, c, 1, d].
    axis: int | TypingSequence[int]
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'ExpandDims':
      return ExpandDims(self, name=self.name)

  config: Config

  @nn.nowrap
  def _normalize_and_validate_axes(
      self, input_shape: types.ShapeLike
  ) -> list[int]:
    rank = len(input_shape)
    axis = self.config.axis
    if isinstance(axis, int):
      axis = (axis,)

    out_ndim = rank + len(axis)
    dims = [a + out_ndim if a < 0 else a for a in axis]
    for dim in dims:
      if dim < 0 or dim >= out_ndim:
        raise ValueError(
            'ExpandDims axes must all refer to channels dimensions. Got:'
            f' {self.config.axis}.'
        )
    if len(set(dims)) != len(dims):
      raise ValueError(
          'ExpandDims axes must not contain repeated axes. Got:'
          f' {self.config.axis}.'
      )
    return sorted(dims)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    dims = self._normalize_and_validate_axes(input_shape)
    output_shape = list(input_shape)
    for a in dims:
      output_shape.insert(a, 1)
    return tuple(output_shape)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    dims = [2 + d for d in self._normalize_and_validate_axes(x.channel_shape)]
    return x.apply_values_masked(jnp.expand_dims, dims)


class Reshape(
    types.PreservesType,
    types.Stateless,
    spec.Reshape[types.Sequence, types.ShapeDType],
):
  """Reshapes the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Reshape.Config):
    """Configuration for Reshape."""

    # The new shape of the channels dimension. Can't contain -1, and must have
    # the same number of elements as the input channels shape.
    output_shape: TypingSequence[int]
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if any(d <= 0 for d in self.output_shape):
        raise ValueError(
            'Expected positive `output_shape` dimensions, got'
            f' {self.output_shape=}.'
        )

    def make(self) -> 'Reshape':
      return Reshape(self, name=self.name)

  config: Config

  def _validate_output_shape(self, input_shape: types.ShapeLike) -> None:
    input_elements = np.prod(input_shape)
    output_elements = np.prod(self.config.output_shape)
    if input_elements != output_elements:
      raise ValueError(
          f'Reshape output_shape={self.config.output_shape} must have the same'
          f' number of elements as {input_shape=}.'
      )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    self._validate_output_shape(input_shape)
    return tuple(self.config.output_shape)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    return x.apply_values_masked(
        lambda v: jnp.reshape(v, v.shape[:2] + self.config.output_shape)
    )


class GlobalReshape(types.PreservesType, types.Stateless):
  """Reshapes the time and channel dimensions of the input sequence globally.

  This layer reshapes inputs of shape [batch_size, time_in, *channel_shape_in]
  to outputs of shape `[batch_size, *output_shape]`.  The total number of
  elements across the time and channel dimensions must remain constant.

  Examples:
  * shape = [4, 3, 6], tensor shape [8, 6, 2, 6], output shape is [8, 4, 3, 6]
  * shape = [12, 6], tensor shape [8, 6, 2, 6], output shape is [8, 12, 6]
  * shape = [4, 18], tensor shape [8, 6, 2, 6], output shape is [8, 4, 18]

  Important notes:
  * A timestep in the output is valid (mask=True) only if *all* values that were
    reshaped into that timestep came from a valid timestep in the input.
  * Because this operation depends on the full time dimension of the input,
    it is neither padding invariant nor streamable (`supports_step` is False).
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for GlobalReshape."""

    # The desired [new_time, *new_channels] shape *after* the batch dimension.
    # Can't contain -1, and the product of elements in output_shape must equal
    # the product of the input time and channel dimensions.
    output_shape: TypingSequence[int]
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if not self.output_shape or any(d < 0 for d in self.output_shape):
        raise ValueError(
            'GlobalReshape requires non-empty non-negative `output_shape`, got'
            f' {self.output_shape=}.'
        )

    def make(self) -> 'GlobalReshape':
      return GlobalReshape(self, name=self.name)

  config: Config

  def _validate_reshape(self, input_shape: types.ShapeLike) -> None:
    input_elements = np.prod(input_shape)
    output_elements = np.prod(self.config.output_shape)
    if input_elements != output_elements:
      raise ValueError(
          f'{self.config.output_shape=} must have the same number of '
          f'elements as {input_shape=}.'
      )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return tuple(self.config.output_shape[1:])

  @property
  def supports_step(self) -> bool:
    return False

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (-np.inf, np.inf)}

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:

    self._validate_reshape(x.shape[1:])

    # Perform reshape across time and channels.
    out_shape = (x.shape[0],) + tuple(self.config.output_shape)
    out = jnp.reshape(x.values, out_shape)
    # Since output_time can be {=, >, <} input_time, we may be splitting or
    # joining input timesteps into the reshaped output. This means we need to
    # carefully calculate the output mask:
    # 1. Broadcast the mask to the full input shape, and then reshape it to the
    # output shape.
    mask = jnp.reshape(x.mask, x.shape[:2] + (1,) * len(x.channel_shape))
    mask = jnp.broadcast_to(mask, x.shape)
    # 2. Reshape the mask to the output shape, and then call jnp.all to ensure
    # that any timestep with *any* invalid input is invalid in the output).
    mask = jnp.reshape(mask, out_shape)
    mask = jnp.all(mask, axis=range(2, mask.ndim))
    return types.Sequence(out, mask=mask)


class _BaseTranspose(
    types.PreservesType, types.Stateless, metaclass=abc.ABCMeta
):
  """Shared base class for channel-permuting layers."""

  @abc.abstractmethod
  def _validate_axes(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    pass

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    axes = self._validate_axes(input_shape)
    return tuple(input_shape[a - 2] for a in axes)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    axes = self._validate_axes(x.channel_shape)
    return x.apply_values_masked(lambda v: jnp.transpose(v, (0, 1) + axes))


class Transpose(
    _BaseTranspose, spec.Transpose[types.Sequence, types.ShapeDType]
):
  """Transposes (i.e., permutes) the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Transpose.Config):
    """Configuration for Transpose.

    The usage is the same as that of jax.numpy.transpose.

    Attributes:
      axes: This parameters allows to specify the desired order of the axis. It
        must be a permutation of range(2, ndim), where ndim is the number of
        dimensions of the input array. The first axis that can be permuted is 2
        because the batch and time dimensions are excluded. When axes is not
        specified (i.e., is None), then the order of the channel axes are
        reversed. E.g., an input with shape (batch, time, ch1, ch2, ch3) will
        results in an output of shape (batch, time, ch3, ch2, ch1).
    """

    # The axis can only be between 2 and ndim - 1.
    # We do not allow to permute batch and time.
    axes: TypingSequence[int] | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.axes is not None and (0 in self.axes or 1 in self.axes):
        raise ValueError("Can't transpose batch or time dimension.")

    def make(self) -> 'Transpose':
      return Transpose(self, name=self.name)

  config: Config

  @override
  def _validate_axes(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    axes = self.config.axes
    input_axes = tuple(range(2, 2 + len(input_shape)))

    if axes is None:
      return input_axes[::-1]

    sorted_axes = tuple(sorted(axes))
    if sorted_axes != input_axes:
      raise ValueError(
          f'The provided axes {sorted_axes} does not match those'
          f' of the input {input_axes}.'
      )

    return tuple(axes)


class SwapAxes(_BaseTranspose):
  """Swap two channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    axis1: int
    axis2: int
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'SwapAxes':

      if self.axis1 in (0, 1) or self.axis2 in (0, 1):
        raise ValueError("Can't swap batch or time dimension.")

      return SwapAxes(self, name=self.name)

  config: Config

  @override
  def _validate_axes(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    ndim = 2 + len(input_shape)  # ndim including batch and time.
    axes = [
        a if a >= 0 else ndim + a
        for a in (self.config.axis1, self.config.axis2)
    ]
    if 0 in axes or 1 in axes:
      raise ValueError("Can't move batch or time dimension.")
    axis1, axis2 = axes
    if axis1 < 2 or axis1 >= ndim or axis2 < 2 or axis2 >= ndim:
      raise ValueError(
          f'Out of bound axis (got {axis1=} {axis2=} for {ndim=}).'
      )
    axes = list(range(2 + len(input_shape)))
    axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
    return tuple(axes[2:])


class MoveAxis(_BaseTranspose):
  """Moves one or several channel axes to new locations."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config of MoveAxis layer."""

    source: int | TypingSequence[int]
    destination: int | TypingSequence[int]
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if isinstance(self.source, int):
        object.__setattr__(self, 'source', (self.source,))
      if isinstance(self.destination, int):
        object.__setattr__(self, 'destination', (self.destination,))

    def make(self) -> 'MoveAxis':
      source = (self.source,) if isinstance(self.source, int) else self.source
      destination = (
          (self.destination,)
          if isinstance(self.destination, int)
          else self.destination
      )

      if 0 in source or 1 in source or 0 in destination or 1 in destination:
        raise ValueError("Can't move batch or time dimension.")

      if len(source) != len(destination):
        raise ValueError(
            f'Inconsistent number of elements: {len(source)} vs'
            f' {len(destination)}'
        )

      return MoveAxis(self, name=self.name)

  config: Config

  @override
  def _validate_axes(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    ndim = 2 + len(input_shape)  # ndim including batch and time.

    canonicalize_axes = lambda axes: [a if a >= 0 else ndim + a for a in axes]
    source = canonicalize_axes(self.config.source)
    destination = canonicalize_axes(self.config.destination)

    if 0 in source or 1 in source or 0 in destination or 1 in destination:
      raise ValueError("Can't move batch or time dimension.")
    if any(a < 2 or a >= ndim for a in source) or any(
        a < 2 or a >= ndim for a in destination
    ):
      raise ValueError(
          f'Out of bound MoveAxis axes (got {source=} {destination=} for'
          f' {ndim=}).'
      )
    if len(set(source)) != len(source) or len(set(destination)) != len(
        destination
    ):
      raise ValueError(
          'MoveAxis source and destination must not contain duplicates (got'
          f' {source=} {destination=}).'
      )

    perm = [i for i in range(ndim) if i not in source]
    for dest, src in sorted(zip(destination, source, strict=True)):
      perm.insert(dest, src)

    return tuple(perm[2:])


class Emit(types.PreservesType, types.PreservesShape, types.StatelessEmitting):
  """An identity layer that emits its input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Emit':
      return Emit(self, name=self.name)

  config: Config

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Sequence]:
    return x, x


class NamedEmit(
    types.PreservesType, types.PreservesShape, types.StatelessEmitting
):
  """An identity layer that emits its input with a named output."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    emit_name: str
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'NamedEmit':
      return NamedEmit(self, name=self.name)

  config: Config

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    return x, {self.config.emit_name: x}


class Dropout(
    types.PreservesType,
    types.StatelessPointwise,
    spec.Dropout[types.Sequence, types.ShapeDType, jax.Array],
):
  """Computes dropout using Flax RNGs."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Dropout.Config):
    """Config for Dropout."""

    rate: float = 0.0
    broadcast_dims: TypingSequence[int] = ()
    rng_collection: str = 'dropout'
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if not 0.0 <= self.rate <= 1.0:
        raise ValueError(f'Dropout rate must be in [0, 1], got {self.rate=}.')

    def make(self) -> 'Dropout':
      return Dropout(self, name=self.name)

  config: Config

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    if training:
      # TODO(rryan): Layer/step-wise equivalence is not yet possible. Requires
      # deterministic dropout.
      raise ValueError('Step-wise training is not supported for Dropout yet.')
    return self.layer(x, training=training, constants=constants), state

  def apply_dropout(
      self,
      x: jax.Array,
      training: bool,
      constants: types.Constants | None = None,
  ) -> jax.Array:
    """Applies dropout to array x.

    Args:
      x: The array to apply dropout to.
      training: Whether we are in training mode.
      constants: Optional layer constants.

    Returns:
      The array with dropout applied.
    """
    del constants
    if (self.config.rate == 0.0) or not training:
      return x

    # Prevent gradient NaNs in 1.0 edge-case.
    if self.config.rate == 1.0:
      return jnp.zeros_like(x)

    keep_prob = 1.0 - self.config.rate
    rng = self.make_rng(self.config.rng_collection)
    broadcast_shape = list(x.shape)
    for dim in self.config.broadcast_dims:
      broadcast_shape[dim] = 1

    input_is_floating = utils.is_floating(x.dtype)

    # If the input is not floating point, we use jnp.where to apply the dropout
    # mask. Otherwise, we use multiplication by 1 or 0 to apply dropout. In
    # practice, multiplication leads to faster compiled code because it is
    # easier to fuse with other operations.
    use_select = not input_is_floating

    if input_is_floating:
      mask_dtype = x.dtype
    else:
      mask_dtype = jnp.float32

    dropout_mask = jax.random.uniform(
        rng, shape=broadcast_shape, dtype=mask_dtype
    )

    if use_select:
      dropout_mask = dropout_mask < keep_prob
      # Only scale the input if floating. This is a hack to support integer /
      # boolean dropout.
      if input_is_floating:
        x /= keep_prob
    else:
      # If not using select, scale the dropout mask.
      dropout_mask = jnp.floor(keep_prob + dropout_mask) / keep_prob

    dropout_mask = jnp.broadcast_to(dropout_mask, x.shape)

    if use_select:
      x = jax.lax.select(dropout_mask, x, jnp.zeros_like(x))
    else:
      x *= dropout_mask
    return x

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # No mask status change since dropout only zeros values.
    return x.apply_values_masked(
        self.apply_dropout, training=training, constants=constants
    )


class NoiseSampler(dataclass_repr.DataclassReprMixin, metaclass=abc.ABCMeta):
  """Interface for sampling noise from a distribution."""

  @abc.abstractmethod
  def sample(self, spec: types.ShapeDType, rng: jax.Array) -> jax.Array:  # pylint: disable=redefined-outer-name
    pass


@dataclasses.dataclass(frozen=True)
class UniformSampler(NoiseSampler):
  """Samples noise from a uniform distribution over [minval, maxval)."""

  minval: float
  maxval: float

  def sample(self, spec: types.ShapeDType, rng: jax.Array) -> jax.Array:  # pylint: disable=redefined-outer-name
    return jax.random.uniform(
        rng,
        spec.shape,
        minval=jnp.array(self.minval, spec.dtype),
        maxval=jnp.array(self.maxval, spec.dtype),
        dtype=spec.dtype,
    )


@dataclasses.dataclass(frozen=True)
class NormalSampler(NoiseSampler):
  """Samples noise from a normal distribution."""

  mean: float
  stddev: float

  def sample(self, spec: types.ShapeDType, rng: jax.Array) -> jax.Array:  # pylint: disable=redefined-outer-name
    return jax.random.normal(
        rng,
        spec.shape,
        dtype=spec.dtype,
    ) * jnp.array(self.stddev, spec.dtype) + jnp.array(self.mean, spec.dtype)


@dataclasses.dataclass(frozen=True)
class TruncatedNormalSampler(NoiseSampler):
  """Samples noise from a normal distribution truncated to [-2, 2] stddevs."""

  mean: float
  stddev: float

  def sample(self, spec: types.ShapeDType, rng: jax.Array) -> jax.Array:  # pylint: disable=redefined-outer-name
    return jax.random.truncated_normal(
        rng,
        lower=-2.0,
        upper=2.0,
        shape=spec.shape,
        dtype=spec.dtype,
    ) * jnp.array(self.stddev, spec.dtype) + jnp.array(self.mean, spec.dtype)


class AddNoise(types.PreservesType, types.PreservesShape, types.SequenceLayer):
  """Adds noise to inputs from a specified distribution.

  The noise distribution is specified by the NoiseSampler interface, and
  UniformSampler, NormalSampler, and TruncatedNormalSampler are provided due to
  their common use.

  In layer-wise execution, noise is sampled in a single batch from the
  configured Flax RNG collection. In step-wise execution, get_initial_state
  splits a per-example PRNG key into the layer state (stored as uint32 key data
  with leading batch dimension) and step evolves that state on each non-empty
  step, so consecutive steps draw independent noise without requiring new Flax
  RNGs on each step. When training_only is True and training is False, state is
  empty and both layer and step return the input unchanged.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for AddNoise."""

    # A NoiseSampler that is used to generate the noise to add.
    sampler: NoiseSampler
    # If true, only apply noise in training.
    training_only: bool
    # Flax RNG collection used to sample noise. Any caller-bound RNG collection
    # name works (e.g. 'random'); defaults to 'dropout' as the standard Flax and
    # SequenceLayers runtime stochastic stream (reserving 'params' for weight
    # initialization, which Repeat/nn.scan keeps unsplit across steps).
    rng_collection: str = 'dropout'
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'AddNoise':
      return AddNoise(self, name=self.name)

  config: Config

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (0, 0)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del input_spec, constants
    if self.config.training_only and not training:
      return ()
    rng = self.make_rng(self.config.rng_collection)
    return jax.random.key_data(jax.random.split(rng, batch_size))

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del constants
    if self.config.training_only and not training:
      return x
    rng = self.make_rng(self.config.rng_collection)
    noise = self.config.sampler.sample(types.ShapeDType(x.shape, x.dtype), rng)
    return x.apply_values(lambda v: v + noise)

  @override
  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del constants
    if self.config.training_only and not training:
      return x, state
    if (
        not isinstance(state, types.ARRAY_LIKE_TYPES)
        or state.ndim < 2
        or state.shape[0] != x.shape[0]
    ):
      raise ValueError(
          'Expected state to be a batched PRNG key data array with leading '
          f'dimension {x.shape[0]}, got: {state}'
      )
    if x.shape[1] == 0:
      return types.Sequence(x.values, x.mask), jnp.asarray(state)
    per_example_spec = types.ShapeDType(x.shape[1:], x.dtype)

    def _sample_one(key_data: jax.Array) -> tuple[jax.Array, jax.Array]:
      next_key, step_key = jax.random.split(jax.random.wrap_key_data(key_data))
      noise = self.config.sampler.sample(per_example_spec, step_key)
      return jax.random.key_data(next_key), noise

    state, noise = jax.vmap(_sample_one)(jnp.asarray(state))
    return x.apply_values(lambda v: v + noise), state


class Downsample1D(
    types.PreservesType,
    types.PreservesShape,
    types.Stateless,
    spec.Downsample1D[types.Sequence, types.ShapeDType],
):
  """A 1D downsampling layer.

  Uses causal ``same``-like strided padding/decimation (``x[:, ::rate]``, output
  length ``ceil(T / rate)``), taking the first timestep and mask of each
  ``rate``-timestep block in both ``layer()`` and ``step()`` with
  ``input_latency == 0`` (matching
  ``Conv1D(kernel_size=1, strides=rate, padding='causal')``).
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Downsample1D.Config):
    """Configuration for Downsample1D."""

    rate: int
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.rate <= 0:
        raise ValueError(f'Expected positive `rate`, got {self.rate=}.')

    def make(self) -> 'Downsample1D':
      return Downsample1D(self, name=self.name)

  config: Config

  @property
  def block_size(self) -> int:
    return self.config.rate

  @property
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self.config.rate)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Downsampling does not change the masked state, so use the type of x to
    # repack the downsampled values and mask.
    return type(x)(
        x.values[:, :: self.config.rate], x.mask[:, :: self.config.rate]
    )


class Upsample1D(
    types.PreservesType,
    types.PreservesShape,
    types.Stateless,
    spec.Upsample1D[types.Sequence, types.ShapeDType],
):
  """A 1D upsampling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Upsample1D.Config):
    """Configuration for Upsample1D."""

    rate: int
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.rate <= 0:
        raise ValueError(f'Expected positive `rate`, got {self.rate=}.')

    def make(self) -> 'Upsample1D':
      return Upsample1D(self, name=self.name)

  config: Config

  @property
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self.config.rate)

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {s: (0, 0) for s in range(self.config.rate)}

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Upsampling does not change the masked state, so use the type of x to
    # repack the upsampled values and mask.
    return type(x)(
        jnp.repeat(x.values, self.config.rate, axis=1),
        jnp.repeat(x.mask, self.config.rate, axis=1),
    )


class Upsample2D(
    types.PreservesType,
    types.Stateless,
    spec.Upsample2D[types.Sequence, types.ShapeDType],
):
  """A 2D upsampling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Upsample2D.Config):
    """Configuration for Upsample2D."""

    rate: int | TypingSequence[int]
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      rate = utils.normalize_2tuple(self.rate)
      object.__setattr__(self, 'rate', rate)
      if any(r <= 0 for r in rate):
        raise ValueError(f'Expected positive `rate`, got {rate=}.')

    def make(self) -> 'Upsample2D':
      return Upsample2D(self, name=self.name)

  config: Config

  @property
  def _rate(self) -> tuple[int, int]:
    return utils.normalize_2tuple(self.config.rate)

  @property
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self._rate[0])

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {s: (0, 0) for s in range(self._rate[0])}

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if len(input_shape) != 2 or input_shape[0] < 0 or input_shape[1] <= 0:
      raise ValueError(
          'Upsample2D requires rank 4 input with positive channels, got:'
          f' {(None, None) + input_shape}'
      )

    return (
        input_shape[0] * self._rate[1],
        input_shape[1],
    )

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    rate = self._rate
    values = jnp.repeat(x.values, rate[0], axis=1)
    values = jnp.repeat(values, rate[1], axis=2)
    mask = jnp.repeat(x.mask, rate[0], axis=1)

    # Upsampling does not change the masked state, so use the type of x to
    # repack the upsampled values and mask.
    return type(x)(values, mask)


class MaskInvalid(
    types.PreservesType,
    types.StatelessPointwise,
    spec.MaskInvalid[types.Sequence, types.ShapeDType],
):
  """Masks the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.MaskInvalid.Config):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'MaskInvalid':
      return MaskInvalid(self, name=self.name)

  config: Config

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    return x.mask_invalid()


class Logging(
    types.PreservesType,
    types.StatelessPointwise,
    spec.Logging[types.Sequence, types.ShapeDType],
):
  """Layer that logs input arguments to get_initial_state, step, and layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Logging.Config):
    """Configuration for the Logging layer."""

    prefix: str = ''
    dump_tensors: bool = False
    _: dataclasses.KW_ONLY
    layer_format_str: str = (
        '{prefix} layer():\n'
        '\tx={x}\n\ttraining={training}\n\tconstants={constants}'
    )
    get_initial_state_format_str: str = (
        '{prefix} get_initial_state():\n'
        '\tbatch_size={batch_size}\n\tinput_spec={input_spec}\n\t'
        'training={training}\n\tconstants={constants}'
    )
    step_format_str: str = (
        '{prefix} step():\n'
        '\tx={x}\n\tstate={state}\n'
        '\ttraining={training}\n\tconstants={constants}'
    )

    def make(self) -> 'Logging':
      return Logging(self)

  config: Config

  @nn.nowrap
  def _register_callback(self, format_str: str, **kwargs) -> None:
    if self.config.dump_tensors:
      # Non-JAX types are not accepted by jax.debug.callback, so we separate
      # them out.
      nonjax_kwargs: dict[str, Any] = {'prefix': self.config.prefix}
      for k, v in list(kwargs.items()):
        if isinstance(v, jax.ShapeDtypeStruct) or not valid_jaxtype(v):
          nonjax_kwargs[k] = v
          del kwargs[k]
      # We then set up a callback for the remaining tensor values:
      jax.debug.callback(
          lambda *cb_args, **cb_kwargs: logging.info(
              format_str.format(*cb_args, **nonjax_kwargs, **cb_kwargs)
          ),
          **kwargs,
      )
    else:

      def arrays_to_specs(leaf: Any) -> types.ShapeDType | str:
        if isinstance(leaf, jax.Array) or isinstance(leaf, np.ndarray):
          return types.ShapeDType(leaf.shape, leaf.dtype)
        # `types.Sequence`s repr() as their specs; we can return them directly.
        return leaf

      kwargs = jax.tree.map(arrays_to_specs, kwargs)
      logging.info(format_str.format(prefix=self.config.prefix, **kwargs))

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._register_callback(
        self.config.layer_format_str,
        x=x,
        training=training,
        constants=constants,
    )
    return x

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    self._register_callback(
        self.config.get_initial_state_format_str,
        batch_size=batch_size,
        input_spec=input_spec,
        training=training,
        constants=constants,
    )
    return super().get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    self._register_callback(
        self.config.step_format_str,
        x=x,
        state=state,
        training=training,
        constants=constants,
    )
    return x, state


class Argmax(types.Stateless):
  """An Argmax layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Argmax':
      return Argmax(self, name=self.name)

  config: Config

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    return x.apply_values(jnp.argmax, axis=-1)

  @nn.nowrap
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
          'Argmax requires at least rank 3 input, got channel shape'
          f' {input_shape}.'
      )
    return input_shape[:-1]

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if not (utils.is_floating(input_dtype) or utils.is_integral(input_dtype)):
      raise ValueError(
          'Argmax requires floating-point or integer input dtype, got'
          f' {input_dtype=}.'
      )
    return jnp.int32


class EinopsRearrange(types.PreservesType, types.Stateless):
  """A wrapper for einops.rearrange applied to the channel dimensions."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config of EinopsRearrange."""

    # Rearrangement pattern excluding the batch and time dimensions.
    pattern: str
    # A dictionary of additional length specifications for dimensions.
    axes_lengths: Mapping[str, int] | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.axes_lengths is not None and not isinstance(
          self.axes_lengths, flax.core.FrozenDict
      ):
        object.__setattr__(
            self, 'axes_lengths', flax.core.FrozenDict(self.axes_lengths)
        )
      if '->' not in self.pattern:
        raise ValueError(
            f'The input pattern is not valid (got {self.pattern}).'
        )

      # Find all unique labels.
      labels = set(self.pattern.replace('(', ' ').replace(')', ' ').split(' '))
      if 'batch' in labels or 'time' in labels:
        raise ValueError(
            f'`batch` and `time` are reserved axes labels (got {self.pattern}).'
        )

    def make(self) -> 'EinopsRearrange':
      return EinopsRearrange(self, name=self.name)

  config: Config

  @property
  def supports_step(self) -> bool:
    return True

  def _get_rearrange_fn(self) -> Callable[[jax.Array], jax.Array]:
    before, after = self.config.pattern.split('->')
    pattern = f'batch time {before} -> batch time {after}'
    axes_lengths = self.config.axes_lengths if self.config.axes_lengths else {}
    return functools.partial(einops.rearrange, pattern=pattern, **axes_lengths)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    rearrange_fn = self._get_rearrange_fn()
    return x.apply_values(rearrange_fn)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    rearrange_fn = self._get_rearrange_fn()
    output = jax.eval_shape(
        rearrange_fn, jnp.zeros((1, 1) + tuple(input_shape))
    )
    return tuple(output.shape[2:])


class GlobalEinopsRearrange(types.PreservesType, types.Stateless):
  """A wrapper for einops.rearrange applied to the time and channel dimensions."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config of GlobalEinopsRearrange."""

    # Rearrangement pattern excluding the batch dimension.
    pattern: str
    # A dictionary of additional length specifications for dimensions.
    axes_lengths: Mapping[str, int] | None = None
    # When ceil mode is False, the last frame is invalid if it contains any
    # invalid steps. If ceil mode is True, then Then the last frame is valid if
    # it contains at least one valid value.
    ceil_mode: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.axes_lengths is not None and not isinstance(
          self.axes_lengths, flax.core.FrozenDict
      ):
        object.__setattr__(
            self, 'axes_lengths', flax.core.FrozenDict(self.axes_lengths)
        )
      if '->' not in self.pattern:
        raise ValueError(
            f'The input pattern is not valid (got {self.pattern}).'
        )

      # Find all unique labels.
      labels = set(self.pattern.replace('(', ' ').replace(')', ' ').split(' '))
      if 'batch' in labels:
        raise ValueError(
            f'`batch` is a reserved axes labels (got {self.pattern}).'
        )

    def make(self) -> 'GlobalEinopsRearrange':
      return GlobalEinopsRearrange(self, name=self.name)

  config: Config

  @property
  def supports_step(self) -> bool:
    return False

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (-np.inf, np.inf)}

  def _get_rearrange_fn(self) -> Callable[[jax.Array], jax.Array]:
    before, after = self.config.pattern.split('->')
    pattern = f'batch {before} -> batch {after}'
    axes_lengths = self.config.axes_lengths if self.config.axes_lengths else {}
    return functools.partial(einops.rearrange, pattern=pattern, **axes_lengths)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    rearrange_fn = self._get_rearrange_fn()

    values = rearrange_fn(x.mask_invalid().values)

    # 1. Broadcast the mask to the full input shape, and then reshape it to the
    # output shape.
    mask = jnp.reshape(x.mask, x.shape[:2] + (1,) * len(x.channel_shape))
    mask = jnp.broadcast_to(mask, x.shape)
    # 2. EinopsRearrange the mask to the output shape, and then call jnp.all (in
    # ceil_mode==False) to ensure that any timestep with *any* invalid input is
    # invalid in the output).
    mask = rearrange_fn(mask)

    if self.config.ceil_mode:
      mask = jnp.any(mask, axis=range(2, mask.ndim))
    else:
      mask = jnp.all(mask, axis=range(2, mask.ndim))

    return types.Sequence(values, mask)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    rearrange_fn = self._get_rearrange_fn()
    if self.config.axes_lengths is not None:
      time_dim = math.prod(self.config.axes_lengths.values())
    else:
      time_dim = 1
    output = jax.eval_shape(
        rearrange_fn, jnp.zeros((1, time_dim) + tuple(input_shape))
    )
    return tuple(output.shape[2:])


class Squeeze(
    types.PreservesType,
    types.Stateless,
    spec.Squeeze[types.Sequence, types.ShapeDType],
):
  """This layer squeezes all the depth dimensions of the input.

  I.e. [batch_size, time, *depth_dims -> [batch_size, time] (where all the
  `depth_dims` need to be 1).
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Squeeze.Config):
    """Config of Squeeze."""

    axis: int | TypingSequence[int] | None = None

    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      axis = self.axis
      axes = () if axis is None else (axis,) if isinstance(axis, int) else axis
      if 0 in axes or 1 in axes:
        raise ValueError('Batch and time (axis=0 or 1) cannot be squeezed.')

    def make(self) -> 'Squeeze':
      return Squeeze(self, name=self.name)

  config: Config

  def _validate_axis(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    input_shape = tuple(input_shape)
    axis = self.config.axis

    if axis is None:
      return tuple(a + 2 for a, n in enumerate(input_shape) if n == 1)

    ndim = 2 + len(input_shape)
    raw_axes = (axis,) if isinstance(axis, int) else tuple(axis)
    resolved = []
    for a in raw_axes:
      norm_a = a + ndim if a < 0 else a
      if norm_a < 2 or norm_a >= ndim:
        raise ValueError(
            f'Squeeze axis {a} out of bounds for input channel shape'
            f' {input_shape}.'
        )
      if input_shape[norm_a - 2] != 1:
        raise ValueError(
            f'Cannot squeeze axis {a} with size {input_shape[norm_a - 2]} != 1'
            f' for channel shape {input_shape}.'
        )
      resolved.append(norm_a)
    if len(set(resolved)) != len(resolved):
      raise ValueError(f'Duplicate axes in Squeeze: {self.config.axis}.')
    return tuple(resolved)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    squeezed = set(self._validate_axis(input_shape))
    return tuple(
        d for i, d in enumerate(input_shape) if (i + 2) not in squeezed
    )

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    axis = self._validate_axis(x.channel_shape)
    return x.apply_values_masked(jnp.squeeze, axis)
