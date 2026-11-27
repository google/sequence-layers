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
"""Pooling sequence layers for MLX."""

import abc
from collections.abc import Callable, Sequence as TypingSequence
import dataclasses
import fractions
import itertools
import math
from typing import Any, override

import mlx.core as mx
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import convolution
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import pooling as spec

__all__ = (
    # go/keep-sorted start
    'AveragePooling1D',
    'AveragePooling2D',
    'MaxPooling1D',
    'MaxPooling2D',
    'MinPooling1D',
    'MinPooling2D',
    # go/keep-sorted end
)


def _max_pool_init_value(dtype: types.DType) -> float | int:
  """Returns a dtype-appropriate initial value for max reduction."""
  if mx.issubdtype(dtype, mx.floating):
    return float('-inf')
  if mx.issubdtype(dtype, mx.integer):
    return int(mx.iinfo(dtype).min)
  raise ValueError(f'Unsupported dtype: {dtype}')


def _min_pool_init_value(dtype: types.DType) -> float | int:
  """Returns a dtype-appropriate initial value for min reduction."""
  if mx.issubdtype(dtype, mx.floating):
    return float('inf')
  if mx.issubdtype(dtype, mx.integer):
    return int(mx.iinfo(dtype).max)
  raise ValueError(f'Unsupported dtype: {dtype}')


def _validate_positive_tuple(
    values: int | TypingSequence[int], name: str
) -> None:
  vals = (values,) if isinstance(values, int) else tuple(values)
  if any(v <= 0 for v in vals):
    raise ValueError(f'Expected positive {name}, got {vals}.')


def _normalize_1d_config(config: Any) -> None:
  """Validates and normalizes the fields of a frozen 1D pooling config."""
  object.__setattr__(
      config, 'padding', convolution.validate_padding(config.padding)
  )
  _validate_positive_tuple((config.pool_size,), 'pool_size')
  _validate_positive_tuple((config.strides,), 'strides')
  _validate_positive_tuple((config.dilation_rate,), 'dilation_rate')


def _normalize_2d_config(config: Any) -> None:
  """Validates and normalizes the fields of a frozen 2D pooling config."""
  object.__setattr__(
      config, 'time_padding', convolution.validate_padding(config.time_padding)
  )
  if isinstance(config.spatial_padding, str):
    spatial_padding = convolution.validate_padding(config.spatial_padding)
  else:
    spatial_padding = convolution.validate_explicit_padding(
        config.spatial_padding
    )
  object.__setattr__(config, 'spatial_padding', spatial_padding)
  pool_size = utils.normalize_2tuple(config.pool_size)
  strides = utils.normalize_2tuple(config.strides)
  dilation_rate = utils.normalize_2tuple(config.dilation_rate)
  _validate_positive_tuple(pool_size, 'pool_size')
  _validate_positive_tuple(strides, 'strides')
  _validate_positive_tuple(dilation_rate, 'dilation_rate')
  object.__setattr__(config, 'pool_size', pool_size)
  object.__setattr__(config, 'strides', strides)
  object.__setattr__(config, 'dilation_rate', dilation_rate)


def _div_no_nan(
    x: typing.Float[typing.ArrayT, '...'],
    y: typing.Float[typing.ArrayT, '...'],
) -> typing.Float[typing.ArrayT, '...']:
  """Divides `x` by `y` elementwise, returning `0` where `y == 0`."""
  is_zero = mx.equal(y, 0)
  safe_x = mx.where(is_zero, mx.zeros_like(x), x)
  safe_y = mx.where(is_zero, mx.ones_like(y), y)
  return safe_x / safe_y


def _reduce_window(
    x: typing.Shaped[typing.ArrayT, 'B *D'],
    init_value: float | int,
    reduce_fn: Callable[[mx.array, int], mx.array],
    window_dimensions: TypingSequence[int],
    window_strides: TypingSequence[int],
    window_dilation: TypingSequence[int],
    padding: TypingSequence[tuple[int, int]],
) -> typing.Shaped[typing.ArrayT, 'B *D_out']:
  """Reduces N-D windows along spatial axes `1..len(window_dimensions)`."""
  num_spatial = len(window_dimensions)

  if any(pad_l > 0 or pad_r > 0 for pad_l, pad_r in padding):
    pad_widths = (
        [(0, 0)]
        + [(int(pad_l), int(pad_r)) for pad_l, pad_r in padding]
        + [(0, 0)] * (x.ndim - 1 - num_spatial)
    )
    x = mx.pad(x, pad_widths, constant_values=init_value)

  out_lens: list[int] = []
  for i in range(num_spatial):
    ek = utils.convolution_effective_kernel_size(
        window_dimensions[i], window_dilation[i]
    )
    in_len = x.shape[1 + i]
    out_len = 0 if in_len < ek else (in_len - ek) // window_strides[i] + 1
    out_lens.append(out_len)

  if any(length == 0 for length in out_lens):
    out_shape = (x.shape[0], *out_lens, *x.shape[1 + num_spatial :])
    return mx.zeros(out_shape, dtype=x.dtype)

  patches: list[mx.array] = []
  for offsets in itertools.product(*(range(w) for w in window_dimensions)):
    slices: list[slice] = [slice(None)]
    for i, d_i in enumerate(offsets):
      start = d_i * window_dilation[i]
      stop = start + (out_lens[i] - 1) * window_strides[i] + 1
      slices.append(slice(start, stop, window_strides[i]))
    patches.append(x[tuple(slices)])

  if len(patches) == 1:
    return patches[0]
  stacked = mx.stack(patches, axis=0)
  return reduce_fn(stacked, 0)


class _BasePooling(
    types.PreservesType,
    types.SequenceLayer,
    abc.ABC,
):
  """Shared N-D base logic for MLX pooling layers."""

  @property
  @abc.abstractmethod
  def _pool_size(self) -> tuple[int, ...]:
    ...

  @property
  @abc.abstractmethod
  def _strides(self) -> tuple[int, ...]:
    ...

  @property
  @abc.abstractmethod
  def _dilation_rate(self) -> tuple[int, ...]:
    ...

  @property
  @abc.abstractmethod
  def _paddings(self) -> tuple[Any, ...]:
    ...

  @property
  @abc.abstractmethod
  def _reduce_fn(self) -> Callable[[mx.array, int], mx.array]:
    ...

  @abc.abstractmethod
  def _pad_value(self, input_dtype: types.DType) -> float | int:
    ...

  def _layer(
      self,
      x: typing.Shaped[typing.ArrayT, 'B T *D'],
      mask: typing.Bool[typing.ArrayT, 'B T'],
      padding: tuple[tuple[int, int], ...],
  ) -> typing.Shaped[typing.ArrayT, 'B T_out *D_out']:
    del mask
    return _reduce_window(
        x,
        init_value=self._pad_value(x.dtype),
        reduce_fn=self._reduce_fn,
        window_dimensions=self._pool_size,
        window_strides=self._strides,
        window_dilation=self._dilation_rate,
        padding=padding,
    )

  @property
  @override
  def supports_step(self) -> bool:
    return self._paddings[0] in (
        types.PaddingMode.CAUSAL_VALID.value,
        types.PaddingMode.REVERSE_CAUSAL_VALID.value,
        types.PaddingMode.CAUSAL.value,
        types.PaddingMode.REVERSE_CAUSAL.value,
        types.PaddingMode.SEMICAUSAL.value,
    )

  @property
  @override
  def block_size(self) -> int:
    return self._strides[0]

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self._strides[0])

  @property
  @override
  def input_latency(self) -> int:
    effective_pool_size = utils.convolution_effective_kernel_size(
        self._pool_size[0], self._dilation_rate[0]
    )
    match self._paddings[0]:
      case (
          types.PaddingMode.CAUSAL_VALID.value
          | types.PaddingMode.CAUSAL.value
          | types.PaddingMode.SEMICAUSAL.value
      ):
        return 0
      case (
          types.PaddingMode.REVERSE_CAUSAL_VALID.value
          | types.PaddingMode.REVERSE_CAUSAL.value
      ):
        return effective_pool_size - 1
      case _:
        return 0

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return convolution.conv_receptive_field_per_step(
        self._pool_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
    )

  @property
  def _buffer_width(self) -> int:
    effective_pool_size = utils.convolution_effective_kernel_size(
        self._pool_size[0], self._dilation_rate[0]
    )
    match self._paddings[0]:
      case types.PaddingMode.SEMICAUSAL.value:
        return max(effective_pool_size - self._strides[0], 0)
      case (
          types.PaddingMode.REVERSE_CAUSAL.value
          | types.PaddingMode.REVERSE_CAUSAL_VALID.value
      ):
        return (effective_pool_size - 1) // self._strides[0] * self._strides[0]
      case _:
        return effective_pool_size - 1

  @property
  def _separate_value_mask(self) -> bool:
    return False

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    if not self._buffer_width:
      return ()
    initial_state = convolution.compute_conv_initial_state(
        batch_size,
        input_spec,
        self._buffer_width,
        self._paddings[0],
        self._pad_value(input_spec.dtype),
    ).unmask()
    if self._separate_value_mask:
      value_mask = mx.zeros(
          (batch_size, self._buffer_width), dtype=types.MASK_DTYPE
      )
      return initial_state, value_mask
    return initial_state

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
    del training, constants
    explicit_paddings = ((0, 0),) + tuple(
        utils.convolution_explicit_padding(
            padding, kernel_size, stride, dilation_rate
        )
        for padding, kernel_size, stride, dilation_rate in zip(
            self._paddings[1:],
            self._pool_size[1:],
            self._strides[1:],
            self._dilation_rate[1:],
            strict=True,
        )
    )

    x_masked = x.mask_invalid(self._pad_value(x.dtype))

    if buffer_width := self._buffer_width:
      if self._separate_value_mask:
        buf, value_mask = state
        assert isinstance(buf, types.Sequence)
        assert isinstance(value_mask, mx.array)
        buf = buf.concatenate(x_masked)
        value_mask = mx.concatenate([value_mask, x.mask], axis=1)
      else:
        assert isinstance(state, types.Sequence)
        buf = state.concatenate(x_masked)
        value_mask = buf.mask
    else:
      buf = x_masked
      value_mask = buf.mask

    values = self._layer(buf.values, value_mask, padding=explicit_paddings)
    mask = convolution.compute_conv_mask(
        mask=buf.mask,
        kernel_size=self._pool_size[0],
        stride=self._strides[0],
        dilation_rate=self._dilation_rate[0],
        padding=self._paddings[0],
        is_step=True,
    )

    if buffer_width:
      buf = buf[:, -buffer_width:]
      if self._separate_value_mask:
        next_state: types.State = (buf, value_mask[:, -buffer_width:])
      else:
        next_state = buf
    else:
      next_state = ()
    return types.Sequence(values, mask), next_state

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
    explicit_paddings = tuple(
        utils.convolution_explicit_padding(p, k, s, d)
        for p, k, s, d in zip(
            self._paddings,
            self._pool_size,
            self._strides,
            self._dilation_rate,
            strict=True,
        )
    )

    x = x.mask_invalid(self._pad_value(x.dtype))
    values = self._layer(x.values, x.mask, explicit_paddings)
    mask = convolution.compute_conv_mask(
        x.mask,
        self._pool_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
        is_step=False,
    )
    return types.Sequence(values, mask)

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
          f'{type(self).__name__} requires floating-point or integer input'
          f' dtype, got {input_dtype=}.'
      )
    return input_dtype

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    min_channel_rank = len(self._pool_size) - 1
    if len(input_shape) < min_channel_rank:
      raise ValueError(
          f'{type(self).__name__} requires input channel rank >='
          f' {min_channel_rank}, got {input_shape}'
      )
    output_shape = list(input_shape)
    for i in range(1, len(self._pool_size)):
      spatial_output_size = utils.convolution_padding_output_size(
          input_shape[i - 1],
          self._paddings[i],
          kernel_size=self._pool_size[i],
          stride=self._strides[i],
          dilation_rate=self._dilation_rate[i],
      )
      output_shape[i - 1] = spatial_output_size
    return tuple(output_shape)


class _BaseMinPooling(_BasePooling):
  """Base class for min pooling layers."""

  @override
  def _pad_value(self, input_dtype: types.DType) -> float | int:
    return _min_pool_init_value(input_dtype)

  @property
  @override
  def _reduce_fn(self) -> Callable[[mx.array, int], mx.array]:
    return lambda arr, axis: mx.min(arr, axis=axis)


class _BaseMaxPooling(_BasePooling):
  """Base class for max pooling layers."""

  @override
  def _pad_value(self, input_dtype: types.DType) -> float | int:
    return _max_pool_init_value(input_dtype)

  @property
  @override
  def _reduce_fn(self) -> Callable[[mx.array, int], mx.array]:
    return lambda arr, axis: mx.max(arr, axis=axis)


class _BaseAveragePooling(_BasePooling):
  """Base class for average pooling layers."""

  config: Any

  @property
  @override
  def _separate_value_mask(self) -> bool:
    return (
        self.config.masked_average
        and self._paddings[0] == types.PaddingMode.CAUSAL_VALID.value
    )

  @override
  def _pad_value(self, input_dtype: types.DType) -> float | int:
    del input_dtype
    return 0

  @property
  @override
  def _reduce_fn(self) -> Callable[[mx.array, int], mx.array]:
    return lambda arr, axis: mx.sum(arr, axis=axis)

  @override
  def _layer(
      self,
      x: typing.Shaped[typing.ArrayT, 'B T *D'],
      mask: typing.Bool[typing.ArrayT, 'B T'],
      padding: tuple[tuple[int, int], ...],
  ) -> typing.Shaped[typing.ArrayT, 'B T_out *D_out']:
    y_sum = _reduce_window(
        x,
        init_value=0,
        reduce_fn=self._reduce_fn,
        window_dimensions=self._pool_size,
        window_strides=self._strides,
        window_dilation=self._dilation_rate,
        padding=padding,
    )
    is_int = mx.issubdtype(x.dtype, mx.integer)
    if self.config.masked_average:
      mask_sum = _reduce_window(
          mask.astype(y_sum.dtype),
          init_value=0,
          reduce_fn=self._reduce_fn,
          window_dimensions=self._pool_size[:1],
          window_strides=self._strides[:1],
          window_dilation=self._dilation_rate[:1],
          padding=padding[:1],
      )
      for _ in range(2, y_sum.ndim):
        mask_sum = mx.expand_dims(mask_sum, axis=-1)
      spatial_count = int(math.prod(self._pool_size[1:]))
      if spatial_count != 1:
        mask_sum = mask_sum * spatial_count
      if is_int:
        is_zero = mx.equal(mask_sum, 0)
        d = mx.where(is_zero, mx.ones_like(mask_sum), mask_sum)
        q = y_sum // d
        q = q - (q * d > y_sum).astype(q.dtype)
        return mx.where(is_zero, mx.zeros_like(y_sum), q).astype(x.dtype)
      return _div_no_nan(y_sum, mask_sum).astype(x.dtype)

    d = int(math.prod(self._pool_size))
    if is_int:
      q = y_sum // d
      q = q - (q * d > y_sum).astype(q.dtype)
      return q.astype(x.dtype)
    return (y_sum / d).astype(x.dtype)


class _Pooling1DMixin:
  """Mixin for 1D pooling layers."""

  config: Any

  @property
  def _pool_size(self) -> tuple[int, ...]:
    return (self.config.pool_size,)

  @property
  def _strides(self) -> tuple[int, ...]:
    return (self.config.strides,)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    return (self.config.dilation_rate,)

  @property
  def _paddings(self) -> tuple[Any, ...]:
    return (self.config.padding,)


class _Pooling2DMixin:
  """Mixin for 2D pooling layers."""

  config: Any

  @property
  def _pool_size(self) -> tuple[int, ...]:
    return utils.normalize_2tuple(self.config.pool_size)

  @property
  def _strides(self) -> tuple[int, ...]:
    return utils.normalize_2tuple(self.config.strides)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    return utils.normalize_2tuple(self.config.dilation_rate)

  @property
  def _paddings(self) -> tuple[Any, ...]:
    return (self.config.time_padding, self.config.spatial_padding)


class MinPooling1D(
    _Pooling1DMixin,
    _BaseMinPooling,
    spec.MinPooling1D[types.Sequence, types.ChannelSpec],
):
  """1D min pooling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.MinPooling1D.Config):
    """Configuration for `MinPooling1D`."""

    pool_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _normalize_1d_config(self)

    @override
    def make(self) -> 'MinPooling1D':
      return MinPooling1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config


class MaxPooling1D(
    _Pooling1DMixin,
    _BaseMaxPooling,
    spec.MaxPooling1D[types.Sequence, types.ChannelSpec],
):
  """1D max pooling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.MaxPooling1D.Config):
    """Configuration for `MaxPooling1D`."""

    pool_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _normalize_1d_config(self)

    @override
    def make(self) -> 'MaxPooling1D':
      return MaxPooling1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config


class AveragePooling1D(
    _Pooling1DMixin,
    _BaseAveragePooling,
    spec.AveragePooling1D[types.Sequence, types.ChannelSpec],
):
  """1D average pooling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.AveragePooling1D.Config):
    """Configuration for `AveragePooling1D`."""

    pool_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # If true, divide by the number of valid timesteps in each window instead
    # of pool_size.
    masked_average: bool = False
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _normalize_1d_config(self)

    @override
    def make(self) -> 'AveragePooling1D':
      return AveragePooling1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config


class MinPooling2D(
    _Pooling2DMixin,
    _BaseMinPooling,
    spec.MinPooling2D[types.Sequence, types.ChannelSpec],
):
  """2D min pooling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.MinPooling2D.Config):
    """Configuration for `MinPooling2D`."""

    pool_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # Padding mode along the time axis; streaming requires causal, causal_valid,
    # reverse_causal, reverse_causal_valid, or semicausal.
    time_padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # Padding mode or explicit (left, right) padding along the spatial axis.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        types.PaddingMode.SAME.value
    )
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _normalize_2d_config(self)

    @override
    def make(self) -> 'MinPooling2D':
      return MinPooling2D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config


class MaxPooling2D(
    _Pooling2DMixin,
    _BaseMaxPooling,
    spec.MaxPooling2D[types.Sequence, types.ChannelSpec],
):
  """2D max pooling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.MaxPooling2D.Config):
    """Configuration for `MaxPooling2D`."""

    pool_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # Padding mode along the time axis; streaming requires causal, causal_valid,
    # reverse_causal, reverse_causal_valid, or semicausal.
    time_padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # Padding mode or explicit (left, right) padding along the spatial axis.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        types.PaddingMode.SAME.value
    )
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _normalize_2d_config(self)

    @override
    def make(self) -> 'MaxPooling2D':
      return MaxPooling2D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config


class AveragePooling2D(
    _Pooling2DMixin,
    _BaseAveragePooling,
    spec.AveragePooling2D[types.Sequence, types.ChannelSpec],
):
  """2D average pooling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.AveragePooling2D.Config):
    """Configuration for `AveragePooling2D`."""

    pool_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # Padding mode along the time axis; streaming requires causal, causal_valid,
    # reverse_causal, reverse_causal_valid, or semicausal.
    time_padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # Padding mode or explicit (left, right) padding along the spatial axis.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        types.PaddingMode.SAME.value
    )
    # If true, divide by the number of valid elements in each window instead
    # of the full window size.
    masked_average: bool = False
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _normalize_2d_config(self)

    @override
    def make(self) -> 'AveragePooling2D':
      return AveragePooling2D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
