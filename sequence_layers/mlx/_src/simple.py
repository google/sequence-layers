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
"""Simple (generally stateless) layers for MLX."""

from collections.abc import Callable, Mapping
from collections.abc import Sequence as TypingSequence
import dataclasses
import fractions
import math
from typing import Any, override

from absl import logging
from mlx import nn
import mlx.core as mx
import numpy as np
from sequence_layers.mlx import initializers
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import simple as spec

__all__ = (
    # go/keep-sorted start
    'Abs',
    'Add',
    'Cast',
    'CheckpointName',
    'Downsample1D',
    'Dropout',
    'Elu',
    'Embedding',
    'Exp',
    'ExpandDims',
    'Flatten',
    'GatedLinearUnit',
    'GatedTanhUnit',
    'GatedUnit',
    'Gelu',
    'Identity',
    'Lambda',
    'LeakyRelu',
    'Log',
    'Logging',
    'MaskInvalid',
    'OneHot',
    'Relu',
    'Reshape',
    'Scale',
    'Sigmoid',
    'Softmax',
    'Softplus',
    'Squeeze',
    'Swish',
    'Tanh',
    'Transpose',
    'Upsample1D',
    'Upsample2D',
    # go/keep-sorted end
)


def _is_integer(dtype: types.DType) -> bool:
  return mx.issubdtype(dtype, mx.integer)


def _require_floating_dtype(
    input_dtype: types.DType, layer_name: str
) -> types.DType:
  if not mx.issubdtype(input_dtype, mx.floating):
    raise ValueError(
        f'{layer_name} requires a floating-point input dtype, got'
        f' {input_dtype=}.'
    )
  return input_dtype


def _require_inexact_dtype(
    input_dtype: types.DType, layer_name: str
) -> types.DType:
  if not mx.issubdtype(input_dtype, mx.inexact):
    raise ValueError(
        f'{layer_name} requires floating-point or complex input dtype, got'
        f' {input_dtype=}.'
    )
  return input_dtype


def _normalize_2tuple(x: int | TypingSequence[int]) -> tuple[int, int]:
  if isinstance(x, int):
    return (x, x)
  if len(x) != 2:
    raise ValueError(f'Expected an int or a sequence of 2 ints, got {x}.')
  return (x[0], x[1])


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


class Identity(
    types.PreservesType,
    types.StatelessPointwise,
    spec.Identity[types.Sequence, types.ShapeDType],
):
  """Identity pass-through of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Identity.Config):
    """Configuration for Identity."""

    name: str | None = None

    @override
    def make(self) -> 'Identity':
      return Identity(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    return x


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


class Relu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Relu[types.Sequence, types.ShapeDType],
):
  """A Relu layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Relu.Config):
    """Configuration for Relu."""

    name: str | None = None

    @override
    def make(self) -> 'Relu':
      return Relu(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if not (
        mx.issubdtype(input_dtype, mx.floating)
        or mx.issubdtype(input_dtype, mx.integer)
    ):
      raise ValueError(
          'Relu requires floating-point or integer input dtype, got'
          f' {input_dtype=}.'
      )
    return input_dtype

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return nn.relu(values), mask


class Gelu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Gelu[types.Sequence, types.ShapeDType],
):
  """A Gaussian Error Linear Unit (GELU) layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Gelu.Config):
    """Configuration for Gelu."""

    # If true, uses the tanh approximation of GELU; otherwise the exact form.
    approximate: bool = True
    name: str | None = None

    @override
    def make(self) -> 'Gelu':
      return Gelu(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    if self.config.approximate:
      return nn.gelu_approx(values), mask
    return nn.gelu(values), mask


class Abs(
    types.StatelessPointwiseFunctor,
    spec.Abs[types.Sequence, types.ShapeDType],
):
  """Absolute value layer. Complex inputs produce real magnitudes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Abs.Config):
    """Configuration for Abs."""

    name: str | None = None

    @override
    def make(self) -> 'Abs':
      return Abs(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return mx.abs(values), mask

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    # The absolute value of complex numbers is a real magnitude.
    if input_dtype == mx.complex64:
      return mx.float32
    return input_dtype


class Exp(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Exp[types.Sequence, types.ShapeDType],
):
  """An exp layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Exp.Config):
    """Configuration for Exp."""

    name: str | None = None

    @override
    def make(self) -> 'Exp':
      return Exp(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return mx.exp(values), mask


class Log(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Log[types.Sequence, types.ShapeDType],
):
  """A log layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Log.Config):
    """Configuration for Log."""

    name: str | None = None

    @override
    def make(self) -> 'Log':
      return Log(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    # Substitute 1 on invalid timesteps so log(0) on zero-masked padding does
    # not produce -inf forward values or NaN VJP gradients; log(1) == 0
    # preserves MaskedSequence.
    values = types.Sequence(values, mask).mask_invalid(1).values
    return mx.log(values), mask


class Swish(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Swish[types.Sequence, types.ShapeDType],
):
  """A Swish (SiLU) layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Swish.Config):
    """Configuration for Swish."""

    name: str | None = None

    @override
    def make(self) -> 'Swish':
      return Swish(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return nn.silu(values), mask


class Tanh(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Tanh[types.Sequence, types.ShapeDType],
):
  """A tanh layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Tanh.Config):
    """Configuration for Tanh."""

    name: str | None = None

    @override
    def make(self) -> 'Tanh':
      return Tanh(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_inexact_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return mx.tanh(values), mask


class Sigmoid(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Sigmoid[types.Sequence, types.ShapeDType],
):
  """A sigmoid layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Sigmoid.Config):
    """Configuration for Sigmoid."""

    name: str | None = None

    @override
    def make(self) -> 'Sigmoid':
      return Sigmoid(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return mx.sigmoid(values), mask


class LeakyRelu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.LeakyRelu[types.Sequence, types.ShapeDType],
):
  """A Leaky Relu layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.LeakyRelu.Config):
    """Configuration for LeakyRelu."""

    negative_slope: complex = 0.01
    name: str | None = None

    @override
    def make(self) -> 'LeakyRelu':
      return LeakyRelu(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return nn.leaky_relu(values, self.config.negative_slope), mask


class Elu(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Elu[types.Sequence, types.ShapeDType],
):
  """An elu activation layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Elu.Config):
    """Configuration for Elu."""

    alpha: complex = 1.0
    name: str | None = None

    @override
    def make(self) -> 'Elu':
      return Elu(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return nn.elu(values, self.config.alpha), mask


class Softmax(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Softmax[types.Sequence, types.ShapeDType],
):
  """A softmax layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Softmax.Config):
    """Configuration for Softmax."""

    # The channel axis to normalize over. The batch and time axes are invalid.
    axis: int = -1
    name: str | None = None

    @override
    def make(self) -> 'Softmax':
      return Softmax(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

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

  @override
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

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    axis = self._validate_axis(values.shape[2:])
    return mx.softmax(values, axis=axis), mask


class Softplus(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.Softplus[types.Sequence, types.ShapeDType],
):
  """A softplus layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Softplus.Config):
    """Configuration for Softplus."""

    name: str | None = None

    @override
    def make(self) -> 'Softplus':
      return Softplus(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _require_floating_dtype(input_dtype, type(self).__name__)

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return nn.softplus(values), mask


# ---------------------------------------------------------------------------
# Value manipulation
# ---------------------------------------------------------------------------


class Cast(
    types.StatelessPointwiseFunctor,
    spec.Cast[types.Sequence, types.ShapeDType],
):
  """Cast input values to the specified type."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Cast.Config):
    """Configuration for Cast."""

    dtype: types.DType
    name: str | None = None

    @override
    def make(self) -> 'Cast':
      return Cast(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return values.astype(self.config.dtype), mask

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del input_dtype, constants
    return self.config.dtype


def _to_hashable_array(
    x: complex | np.ndarray | types.HashableArray,
) -> types.HashableArray:
  if isinstance(x, types.HashableArray):
    return x
  return types.HashableArray.from_array(x)


def _validate_broadcast(
    layer: types.SequenceLayer, parameter: np.ndarray, input_shape: Any
) -> types.Shape:
  """Returns the shape of input_shape broadcast with parameter's shape."""
  if parameter.ndim > len(input_shape):
    raise ValueError(
        f'{layer} parameter ({parameter}) has too many dimensions to broadcast'
        f' with the input channel shape ({input_shape=}).'
    )
  return tuple(np.broadcast_shapes(tuple(input_shape), parameter.shape))


class Scale(
    types.PreservesType,
    types.Stateless,
    spec.Scale[types.Sequence, types.ShapeDType],
):
  """Scales the input by a provided constant or array."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Scale.Config):
    """Configuration for Scale."""

    # The value to scale the input by, broadcastable to the input channel
    # shape. It is cast to the input dtype, so the input dtype is preserved.
    scale: complex | np.ndarray | types.HashableArray
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'scale', _to_hashable_array(self.scale))

    @override
    def make(self) -> 'Scale':
      return Scale(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  def _parameter(self) -> np.ndarray:
    assert isinstance(self.config.scale, types.HashableArray)
    return self.config.scale.to_array()

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return _validate_broadcast(self, self._parameter, input_shape)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    parameter = self._parameter
    _validate_broadcast(self, parameter, x.channel_shape)
    scale = mx.array(parameter, dtype=x.dtype)
    return x.apply_values_masked(lambda v: v * scale)


class Add(
    types.PreservesType,
    types.Stateless,
    spec.Add[types.Sequence, types.ShapeDType],
):
  """Adds the provided constant or array to the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Add.Config):
    """Configuration for Add."""

    # The value to add to the input, broadcastable to the input channel shape.
    # It is cast to the input dtype, so the input dtype is preserved.
    shift: complex | np.ndarray | types.HashableArray
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'shift', _to_hashable_array(self.shift))

    @override
    def make(self) -> 'Add':
      return Add(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  def _parameter(self) -> np.ndarray:
    assert isinstance(self.config.shift, types.HashableArray)
    return self.config.shift.to_array()

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return _validate_broadcast(self, self._parameter, input_shape)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    parameter = self._parameter
    _validate_broadcast(self, parameter, x.channel_shape)
    shift = mx.array(parameter, dtype=x.dtype)
    return x.apply_values(lambda v: v + shift)


class MaskInvalid(
    types.PreservesType,
    types.StatelessPointwise,
    spec.MaskInvalid[types.Sequence, types.ShapeDType],
):
  """Masks the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.MaskInvalid.Config):
    """Configuration for MaskInvalid."""

    name: str | None = None

    @override
    def make(self) -> 'MaskInvalid':
      return MaskInvalid(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    return x.mask_invalid()


# ---------------------------------------------------------------------------
# Gated units
# ---------------------------------------------------------------------------


class _BaseGatedUnit(types.PreservesType, types.Stateless):
  """Shared base class for gated units."""

  config: 'GatedUnit.Config'

  def __init__(self, config: 'GatedUnit.Config'):
    super().__init__()
    self.config = config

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

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if (
        self.config.feature_activation is mx.sigmoid
        or self.config.gate_activation is mx.sigmoid
    ):
      return _require_floating_dtype(input_dtype, type(self).__name__)
    if (
        self.config.feature_activation is not None
        or self.config.gate_activation is not None
    ):
      return _require_inexact_dtype(input_dtype, type(self).__name__)
    if input_dtype == mx.bool_:
      raise ValueError(
          f'{type(self).__name__} does not support boolean inputs, got'
          f' {input_dtype=}.'
      )
    return input_dtype

  @override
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
      feature_gate = mx.reshape(
          x.values, (*x.values.shape[:-1], channels // 2, 2)
      )
      feature, gate = mx.split(feature_gate, 2, axis=-1)
      feature = mx.squeeze(feature, axis=-1)
      gate = mx.squeeze(gate, axis=-1)
    else:
      feature, gate = mx.split(x.values, 2, axis=-1)
    if self.config.feature_activation:
      feature = self.config.feature_activation(feature)
    if self.config.gate_activation:
      gate = self.config.gate_activation(gate)
    return types.Sequence(feature * gate, x.mask)


class GatedUnit(
    _BaseGatedUnit, spec.GatedUnit[types.Sequence, types.ShapeDType]
):
  """Computes a generalized Gated Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GatedUnit.Config):
    """Configuration for GatedUnit."""

    feature_activation: Callable[[mx.array], mx.array] | None
    gate_activation: Callable[[mx.array], mx.array] | None
    name: str | None = None
    # If true, splits interleaved (feature, gate) pairs along the last axis
    # rather than contiguous halves.
    interleave: bool = False

    @override
    def make(self) -> 'GatedUnit':
      return GatedUnit(self)

  config: Config


class GatedLinearUnit(
    _BaseGatedUnit, spec.GatedLinearUnit[types.Sequence, types.ShapeDType]
):
  """Computes a Gated Linear Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GatedLinearUnit.Config):
    """Configuration for GatedLinearUnit."""

    name: str | None = None

    @override
    def make(self) -> 'GatedLinearUnit':
      return GatedLinearUnit(self)

  def __init__(self, config: 'GatedLinearUnit.Config | GatedUnit.Config'):
    if isinstance(config, GatedLinearUnit.Config):
      config = GatedUnit.Config(None, mx.sigmoid, name=config.name)
    super().__init__(config)


class GatedTanhUnit(
    _BaseGatedUnit, spec.GatedTanhUnit[types.Sequence, types.ShapeDType]
):
  """Computes a Gated Tanh Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GatedTanhUnit.Config):
    """Configuration for GatedTanhUnit."""

    name: str | None = None

    @override
    def make(self) -> 'GatedTanhUnit':
      return GatedTanhUnit(self)

  def __init__(self, config: 'GatedTanhUnit.Config | GatedUnit.Config'):
    if isinstance(config, GatedTanhUnit.Config):
      config = GatedUnit.Config(mx.tanh, mx.sigmoid, name=config.name)
    super().__init__(config)


# ---------------------------------------------------------------------------
# Shape manipulation
# ---------------------------------------------------------------------------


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
    """Configuration for Flatten."""

    name: str | None = None

    @override
    def make(self) -> 'Flatten':
      return Flatten(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return (math.prod(input_shape),)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    batch_size, time = x.shape[:2]
    num_elements = math.prod(x.channel_shape)
    return x.apply_values_masked(mx.reshape, (batch_size, time, num_elements))


class Reshape(
    types.PreservesType,
    types.Stateless,
    spec.Reshape[types.Sequence, types.ShapeDType],
):
  """Reshapes the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Reshape.Config):
    """Configuration for Reshape."""

    # The new channel shape. Can't contain -1, and must have the same number of
    # elements as the input channel shape.
    output_shape: TypingSequence[int]
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if any(d <= 0 for d in self.output_shape):
        raise ValueError(
            'Expected positive `output_shape` dimensions, got'
            f' {self.output_shape=}.'
        )

    @override
    def make(self) -> 'Reshape':
      return Reshape(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _validate_output_shape(self, input_shape: types.ShapeLike) -> None:
    if math.prod(input_shape) != math.prod(self.config.output_shape):
      raise ValueError(
          f'Reshape output_shape={self.config.output_shape} must have the same'
          f' number of elements as {input_shape=}.'
      )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    self._validate_output_shape(input_shape)
    return tuple(self.config.output_shape)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    self._validate_output_shape(x.channel_shape)
    shape = x.shape[:2] + tuple(self.config.output_shape)
    return x.apply_values_masked(mx.reshape, shape)


class ExpandDims(
    types.PreservesType,
    types.Stateless,
    spec.ExpandDims[types.Sequence, types.ShapeDType],
):
  """Inserts unit dimensions into the channel shape of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.ExpandDims.Config):
    """Configuration for ExpandDims."""

    # The axis or axes in the channel shape to expand dims on.
    # Negative axes index the output channel shape, as in np.expand_dims.
    # For example, axis (0, -2) maps [b, t, c, d] to [b, t, 1, c, 1, d].
    axis: int | TypingSequence[int]
    name: str | None = None

    @override
    def make(self) -> 'ExpandDims':
      return ExpandDims(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _normalize_and_validate_axes(
      self, input_shape: types.ShapeLike
  ) -> list[int]:
    rank = len(input_shape)
    axis = self.config.axis
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    # As in np.expand_dims, negative axes index the output channel shape.
    out_ndim = rank + len(axes)
    dims = [a + out_ndim if a < 0 else a for a in axes]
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

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    output_shape = list(input_shape)
    for dim in self._normalize_and_validate_axes(input_shape):
      output_shape.insert(dim, 1)
    return tuple(output_shape)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    dims = [2 + d for d in self._normalize_and_validate_axes(x.channel_shape)]
    return x.apply_values_masked(mx.expand_dims, dims)


class Squeeze(
    types.PreservesType,
    types.Stateless,
    spec.Squeeze[types.Sequence, types.ShapeDType],
):
  """Squeezes unit channel dimensions of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Squeeze.Config):
    """Configuration for Squeeze."""

    # The axis or axes to squeeze, indexing the full [batch, time, ...] shape
    # (so the first channel axis is 2). None squeezes all unit channel axes.
    axis: int | TypingSequence[int] | None = None
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      axis = self.axis
      axes = () if axis is None else (axis,) if isinstance(axis, int) else axis
      if 0 in axes or 1 in axes:
        raise ValueError('Batch and time (axis=0 or 1) cannot be squeezed.')

    @override
    def make(self) -> 'Squeeze':
      return Squeeze(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _channel_axes(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    """Returns the channel axes (0 is the first channel axis) to squeeze."""
    axis = self.config.axis
    if axis is None:
      return tuple(i for i, n in enumerate(input_shape) if n == 1)
    ndim = 2 + len(input_shape)
    axes = (axis,) if isinstance(axis, int) else axis
    channel_axes = tuple((a + ndim if a < 0 else a) - 2 for a in axes)
    for a in channel_axes:
      if a < 0 or a >= len(input_shape) or input_shape[a] != 1:
        raise ValueError(
            f'Squeeze axis={axis} must refer to unit channel dimensions of'
            f' input shape {input_shape}.'
        )
    if len(set(channel_axes)) != len(channel_axes):
      raise ValueError(f'Duplicate axes in Squeeze: {self.config.axis}.')
    return channel_axes

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    axes = self._channel_axes(input_shape)
    return tuple(n for i, n in enumerate(input_shape) if i not in axes)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    axes = tuple(2 + a for a in self._channel_axes(x.channel_shape))
    return x.apply_values_masked(mx.squeeze, axes)


class Transpose(
    types.PreservesType,
    types.Stateless,
    spec.Transpose[types.Sequence, types.ShapeDType],
):
  """Transposes (i.e., permutes) the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Transpose.Config):
    """Configuration for Transpose."""

    # A permutation of range(2, ndim), indexing the full [batch, time, ...]
    # shape. None reverses the channel axes, e.g. [batch, time, ch1, ch2, ch3]
    # maps to [batch, time, ch3, ch2, ch1].
    axes: TypingSequence[int] | None = None
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.axes is not None and (0 in self.axes or 1 in self.axes):
        raise ValueError("Can't transpose batch or time dimension.")

    @override
    def make(self) -> 'Transpose':
      return Transpose(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _validate_axes(self, input_shape: types.ShapeLike) -> tuple[int, ...]:
    input_axes = tuple(range(2, 2 + len(input_shape)))
    axes = self.config.axes
    if axes is None:
      return input_axes[::-1]
    if tuple(sorted(axes)) != input_axes:
      raise ValueError(
          f'The provided axes {tuple(sorted(axes))} do not match those of'
          f' the input {input_axes}.'
      )
    return tuple(axes)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    axes = self._validate_axes(input_shape)
    return tuple(input_shape[a - 2] for a in axes)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    axes = self._validate_axes(x.channel_shape)
    return x.apply_values_masked(mx.transpose, (0, 1) + axes)


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class OneHot(types.Stateless, spec.OneHot[types.Sequence, types.ShapeDType]):
  """Computes one-hot vector of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.OneHot.Config):
    """Configuration for OneHot."""

    depth: int
    # The output dtype.
    compute_dtype: types.DType = mx.float32
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.depth <= 0:
        raise ValueError(f'Expected positive `depth`, got {self.depth=}.')

    @override
    def make(self) -> 'OneHot':
      return OneHot(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _validate(self, dtype: types.DType) -> None:
    if not _is_integer(dtype):
      raise ValueError(
          'Input to OneHot must be an integer or unsigned integer. Got:'
          f' {dtype}'
      )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return tuple(input_shape) + (self.config.depth,)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._validate(input_dtype)
    return self.config.compute_dtype

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    self._validate(x.dtype)
    dtype = self.config.compute_dtype
    classes = mx.arange(self.config.depth)
    # "0" is mapped to "[1] + [0] * (depth - 1)", so mask status is not
    # preserved.
    return x.apply_values(lambda v: (v[..., None] == classes).astype(dtype))


class Embedding(
    types.Stateless, spec.Embedding[types.Sequence, types.ShapeDType]
):
  """Computes embeddings of integer input codes.

  The [num_embeddings, dimension] `embedding` parameter is created in
  `__init__`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Embedding.Config):
    """Configuration for Embedding."""

    # Dimensionality of the embedded values.
    dimension: int
    # The number of embeddings. Inputs are expected in [0, num_embeddings).
    num_embeddings: int
    # The dtype of the embeddings output by the layer. None uses param_dtype.
    compute_dtype: types.DType | None = None
    # The dtype of the embedding table.
    param_dtype: types.DType = mx.float32
    # Initializer for the embedding table, called as init(key, shape, dtype).
    # By default, initializes embeddings to have a norm of 1, as
    # flax.linen.linear.default_embed_init and mlx.nn.Embedding do.
    embedding_init: types.Initializer = initializers.variance_scaling(
        1.0, 'fan_in', 'normal', out_axis=0
    )
    name: str | None = None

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

    @override
    def make(self) -> 'Embedding':
      return Embedding(self)

  config: Config
  embedding: mx.array

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    shape = (config.num_embeddings, config.dimension)
    self.embedding = types.asarray(
        config.embedding_init(None, shape, config.param_dtype)
    )

  def _validate(self, dtype: types.DType) -> None:
    if not _is_integer(dtype):
      raise ValueError(
          'Input to Embedding must be an integer or unsigned integer, got:'
          f' {dtype}'
      )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return tuple(input_shape) + (self.config.dimension,)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._validate(input_dtype)
    if self.config.compute_dtype is None:
      return self.config.param_dtype
    return self.config.compute_dtype

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    self._validate(x.dtype)
    embedding = self.embedding
    if self.config.compute_dtype is not None:
      embedding = embedding.astype(self.config.compute_dtype)
    return x.apply_values(lambda v: mx.take(embedding, v, axis=0))


# ---------------------------------------------------------------------------
# Regularization
# ---------------------------------------------------------------------------


class Dropout(
    types.PreservesType,
    types.StatelessPointwise,
    spec.Dropout[types.Sequence, types.ShapeDType, mx.array],
):
  """Computes dropout in training with MLX's PRNG; the identity otherwise."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Dropout.Config):
    """Configuration for Dropout."""

    rate: float = 0.0
    # Dimensions along which the same dropout mask is shared.
    broadcast_dims: TypingSequence[int] = ()
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if not 0.0 <= self.rate <= 1.0:
        raise ValueError(f'Dropout rate must be in [0, 1], got {self.rate=}.')

    @override
    def make(self) -> 'Dropout':
      return Dropout(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def apply_dropout(
      self,
      x: mx.array,
      training: bool,
      constants: types.Constants | None = None,
  ) -> mx.array:
    """Applies dropout to array x."""
    del constants
    if (self.config.rate == 0.0) or not training:
      return x

    # Return zeros rather than dividing by a keep probability of zero.
    if self.config.rate == 1.0:
      return mx.zeros_like(x)

    keep_prob = 1.0 - self.config.rate
    mask_shape = list(x.shape)
    for dim in self.config.broadcast_dims:
      mask_shape[dim] = 1
    keep = mx.random.bernoulli(keep_prob, mask_shape)

    # As in JAX, scale floating inputs, and only zero (without scaling)
    # integer or boolean inputs.
    if mx.issubdtype(x.dtype, mx.floating):
      return x * (keep.astype(x.dtype) / keep_prob)
    return mx.where(keep, x, mx.zeros_like(x))

  @override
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
    if training:
      # Layer-wise and step-wise dropout masks would differ.
      raise ValueError('Step-wise training is not supported for Dropout yet.')
    return self.layer(x, training=training, constants=constants), state


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


class Downsample1D(
    types.PreservesType,
    types.PreservesShape,
    types.Stateless,
    spec.Downsample1D[types.Sequence, types.ShapeDType],
):
  """A 1D downsampling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Downsample1D.Config):
    """Configuration for Downsample1D."""

    rate: int
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.rate <= 0:
        raise ValueError(f'Expected positive `rate`, got {self.rate=}.')

    @override
    def make(self) -> 'Downsample1D':
      return Downsample1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def block_size(self) -> int:
    return self.config.rate

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self.config.rate)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    # Downsampling does not change the masked state, so use the type of x to
    # repack the downsampled values and mask.
    rate = self.config.rate
    return type(x)(x.values[:, ::rate], x.mask[:, ::rate])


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
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.rate <= 0:
        raise ValueError(f'Expected positive `rate`, got {self.rate=}.')

    @override
    def make(self) -> 'Upsample1D':
      return Upsample1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self.config.rate)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {s: (0, 0) for s in range(self.config.rate)}

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    # Upsampling does not change the masked state, so use the type of x to
    # repack the upsampled values and mask.
    rate = self.config.rate
    return type(x)(
        mx.repeat(x.values, rate, axis=1), mx.repeat(x.mask, rate, axis=1)
    )


class Upsample2D(
    types.PreservesType,
    types.Stateless,
    spec.Upsample2D[types.Sequence, types.ShapeDType],
):
  """A 2D upsampling layer for [batch, time, frequency, channels] inputs."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Upsample2D.Config):
    """Configuration for Upsample2D."""

    # The (time, frequency) upsampling rates. An int applies to both axes.
    rate: int | TypingSequence[int]
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      rate = _normalize_2tuple(self.rate)
      object.__setattr__(self, 'rate', rate)
      if any(r <= 0 for r in rate):
        raise ValueError(f'Expected positive `rate`, got {rate=}.')

    @override
    def make(self) -> 'Upsample2D':
      return Upsample2D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  def _rate(self) -> tuple[int, int]:
    return _normalize_2tuple(self.config.rate)

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self._rate[0])

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {s: (0, 0) for s in range(self._rate[0])}

  @override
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
    return (input_shape[0] * self._rate[1], input_shape[1])

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    time_rate, frequency_rate = self._rate
    values = mx.repeat(x.values, time_rate, axis=1)
    values = mx.repeat(values, frequency_rate, axis=2)
    mask = mx.repeat(x.mask, time_rate, axis=1)
    # Upsampling does not change the masked state, so use the type of x to
    # repack the upsampled values and mask.
    return type(x)(values, mask)


# ---------------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------------


class CheckpointName(
    types.PreservesType,
    types.StatelessPointwiseFunctor,
    spec.CheckpointName[types.Sequence, types.ShapeDType],
):
  """The identity; MLX has no activation checkpointing to name values for."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.CheckpointName.Config):
    """Configuration for CheckpointName."""

    checkpoint_name: str
    name: str | None = None

    @override
    def make(self) -> 'CheckpointName':
      return CheckpointName(self)

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def mask_required(self) -> bool:
    return False

  @override
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    return values, mask


class Lambda(types.Stateless, spec.Lambda[types.Sequence, types.ShapeDType]):
  """A SequenceLayer that wraps a stateless Python function.

  The receptive field of the function in the time dimension should be 1 (i.e.
  no information crosses timesteps). The function may change the channel shape
  and dtype of the input.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Lambda.Config):
    """Configuration for Lambda."""

    # If sequence_input is True, maps a Sequence to a Sequence; otherwise maps
    # the values array to an array. The function should be a pure, stateless
    # function of the inputs and its receptive field should be 1.
    fn: Callable[..., Any]
    # If true, the callable accepts and returns sequences.
    sequence_input: bool = False
    # If true, the output of fn is assumed to have changed the masked status of
    # its inputs.
    mask_required: bool = True
    # If get_output_shape or get_output_dtype are called, the input_spec to use
    # for type or shape information (respectively). Prefer to use
    # get_output_spec to avoid having to specify this.
    expected_input_spec: types.ChannelSpec | None = None
    # Whether to validate that inputs match expected_input_spec when provided.
    validate_input_spec: bool = True
    name: str | None = None

    @override
    def make(self) -> 'Lambda':
      return Lambda(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    object.__setattr__(self, '_cached_output_specs', {})

  def _validate_input_spec(self, input_spec: types.ChannelSpec) -> None:
    if (
        self.config.validate_input_spec
        and (expected_input_spec := self.config.expected_input_spec) is not None
    ):
      if (
          tuple(expected_input_spec.shape) != tuple(input_spec.shape)
          or expected_input_spec.dtype != input_spec.dtype
      ):
        raise ValueError(
            f'Input to Lambda layer ({self.name=}, {self.config.fn=},'
            f' {input_spec=}) does not match expected input spec'
            f' {expected_input_spec=}'
        )

  def _probe_output(
      self, input_shape: types.ShapeLike, input_dtype: types.DType
  ) -> types.ShapeDType:
    """Probes fn with a dummy input to infer its output shape and dtype."""
    probe_shape = tuple(input_shape)
    cache_key = (probe_shape, input_dtype)
    if cache_key in self._cached_output_specs:
      return self._cached_output_specs[cache_key]
    dummy_values = mx.zeros((1, 1) + probe_shape, dtype=input_dtype)
    dummy_mask = mx.ones((1, 1), dtype=mx.bool_)
    if self.config.sequence_input:
      result = self.config.fn(types.Sequence(dummy_values, dummy_mask))
      out_values = result.values
    else:
      out_values = self.config.fn(dummy_values)
    out_spec = types.ShapeDType(tuple(out_values.shape[2:]), out_values.dtype)
    self._cached_output_specs[cache_key] = out_spec
    return out_spec

  @override
  def get_output_spec(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> types.ChannelSpec:
    del constants
    self._validate_input_spec(input_spec)
    return self._probe_output(input_spec.shape, input_spec.dtype)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    if (expected := self.config.expected_input_spec) is None:
      raise ValueError(
          f'get_output_shape requires expected_input_spec. {self.config=}'
      )
    return tuple(
        self.get_output_spec(
            types.ShapeDType(tuple(input_shape), expected.dtype),
            constants=constants,
        ).shape
    )

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    if (expected := self.config.expected_input_spec) is None:
      raise ValueError(
          f'get_output_dtype requires expected_input_spec. {self.config=}'
      )
    return self.get_output_spec(
        types.ShapeDType(tuple(expected.shape), input_dtype),
        constants=constants,
    ).dtype

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    self._validate_input_spec(x.channel_spec)
    if self.config.sequence_input:
      y = self.config.fn(x)
      if not isinstance(y, types.Sequence):
        raise ValueError(
            'Lambda with sequence_input=True must return a Sequence, got'
            f' {type(y)}.'
        )
      if y.shape[:2] != x.shape[:2]:
        raise ValueError(
            f'sl.Lambda function ({self.config.fn=}) should not change the'
            f' batch or time shape of the input. fn({x.shape=}) -> {y.shape}'
        )
      return y

    values = self.config.fn(x.values)
    if values.shape[:2] != x.shape[:2]:
      raise ValueError(
          f'sl.Lambda function ({self.config.fn=}) should not change the'
          f' batch or time shape of the input. fn({x.shape=}) ->'
          f' {values.shape=}'
      )
    if self.config.mask_required:
      return types.Sequence(values, x.mask)
    return type(x)(values, x.mask)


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
    # If true, logs array values; otherwise logs only their shapes and dtypes.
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

    @override
    def make(self) -> 'Logging':
      return Logging(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def name(self) -> str:
    return type(self).__name__

  def _loggable(self, value: Any) -> Any:
    """Returns value with arrays replaced by specs unless dumping tensors."""
    if isinstance(value, types.Sequence):
      values = self._loggable(value.values)
      mask = self._loggable(value.mask)
      return f'{type(value).__name__}(values={values}, mask={mask})'
    if isinstance(value, mx.array):
      if self.config.dump_tensors:
        return value
      return types.ShapeDType(tuple(value.shape), value.dtype)
    if isinstance(value, np.ndarray):
      # NumPy data, e.g. in constants. Its dtype is a NumPy dtype, so its spec
      # is logged as text rather than as a ShapeDType.
      if self.config.dump_tensors:
        return value
      return f'ndarray(shape={value.shape}, dtype={value.dtype})'
    if isinstance(value, Mapping):
      return {k: self._loggable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
      return type(value)(self._loggable(v) for v in value)
    return value

  def _log(self, format_str: str, **kwargs: Any) -> None:
    kwargs = {k: self._loggable(v) for k, v in kwargs.items()}
    logging.info(format_str.format(prefix=self.config.prefix, **kwargs))

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._log(
        self.config.layer_format_str,
        x=x,
        training=training,
        constants=constants,
    )
    return x

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    self._log(
        self.config.get_initial_state_format_str,
        batch_size=batch_size,
        input_spec=input_spec,
        training=training,
        constants=constants,
    )
    return super().get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )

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
    self._log(
        self.config.step_format_str,
        x=x,
        state=state,
        training=training,
        constants=constants,
    )
    return x, state
