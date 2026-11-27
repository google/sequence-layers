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
"""Digital signal processing (DSP) sequence layers for MLX."""

from collections.abc import Callable
import dataclasses
import fractions
import math
from typing import Any, Literal, override

import mlx.core as mx
import numpy as np
from sequence_layers.mlx import signal
from sequence_layers.mlx._src import convolution
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import dsp as spec

__all__ = (
    # go/keep-sorted start
    'Delay',
    'FFT',
    'Frame',
    'IFFT',
    'IRFFT',
    'InverseSTFT',
    'LinearToMelSpectrogram',
    'Lookahead',
    'OverlapAdd',
    'RFFT',
    'STFT',
    'Window',
    # go/keep-sorted end
)

FFTPaddingString = Literal['center', 'right']
_DEFAULT_FFT_PADDING: FFTPaddingString = 'right'
PaddingMode = types.PaddingMode


def _is_real_floating_dtype(dtype: types.DType) -> bool:
  return dtype in (mx.float16, mx.bfloat16, mx.float32)


# ---------------------------------------------------------------------------
# Delay & Lookahead
# ---------------------------------------------------------------------------


class Delay(
    types.PreservesShape,
    types.PreservesType,
    types.SequenceLayer,
    spec.Delay[types.Sequence, types.ChannelSpec],
):
  """Delays its input sequence by `length` invalid timesteps."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Delay.Config):
    """Configuration for Delay."""

    length: int
    # If true, delays both layer() and step(); if false, delays only step().
    delay_layer_output: bool = True
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.length < 0:
        raise ValueError(f'Expected nonnegative delay length. Got: {self}')

    @override
    def make(self) -> 'Delay':
      return Delay(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def input_latency(self) -> int:
    return self.config.length

  @property
  @override
  def output_latency(self) -> int:
    return 0 if self.config.delay_layer_output else self.config.length

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.delay_layer_output:
      return {0: (-self.config.length, -self.config.length)}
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
    del training, constants
    if not self.config.length:
      return ()
    return types.Sequence(
        mx.zeros(
            (batch_size, self.config.length) + tuple(input_spec.shape),
            dtype=input_spec.dtype,
        ),
        mx.zeros((batch_size, self.config.length), dtype=types.MASK_DTYPE),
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
    del training, constants
    if not self.config.length:
      return x, state
    assert isinstance(state, types.Sequence)
    combined = state.concatenate(x)
    t = x.shape[1]
    y = types.Sequence(combined.values[:, :t], combined.mask[:, :t])
    next_state = types.Sequence(combined.values[:, t:], combined.mask[:, t:])
    return y, next_state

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
    if self.config.delay_layer_output:
      return x.pad_time(self.config.length, 0, valid=False)
    return x


class Lookahead(
    types.PreservesShape,
    types.PreservesType,
    types.SequenceLayer,
    spec.Lookahead[types.Sequence, types.ChannelSpec],
):
  """Drops the first `length` timesteps from its input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Lookahead.Config):
    """Configuration for Lookahead."""

    length: int
    # If true, layer() right-pads with invalid steps to preserve time length.
    preserve_length_in_layer: bool = False
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.length < 0:
        raise ValueError(f'Expected nonnegative lookahead length. Got: {self}')

    @override
    def make(self) -> 'Lookahead':
      return Lookahead(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def input_latency(self) -> int:
    return 0

  @property
  @override
  def output_latency(self) -> int:
    return self.config.length

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (self.config.length, self.config.length)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del input_spec, training, constants
    if not self.config.length:
      return ()
    return mx.full((batch_size,), self.config.length + 1, dtype=mx.int32)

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
    if not self.config.length or x.shape[1] == 0:
      return x, state
    assert isinstance(state, mx.array)
    increments = mx.cumsum(x.mask.astype(mx.int32), axis=1)
    countdown = mx.maximum(0, state[:, None] - increments)
    mask = x.mask & mx.equal(countdown, 0)
    y = types.Sequence(x.values, mask)
    next_state = countdown[:, -1]
    return y, next_state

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
    if not self.config.length:
      return x
    x = x[:, self.config.length :]
    if self.config.preserve_length_in_layer:
      return x.pad_time(0, self.config.length, valid=False)
    return x


# ---------------------------------------------------------------------------
# Window
# ---------------------------------------------------------------------------


class Window(
    types.PreservesShape,
    types.PreservesType,
    types.Stateless,
    spec.Window[types.Sequence, types.ChannelSpec],
):
  """Applies a window function along a channel axis."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Window.Config):
    """Configuration for Window."""

    axis: int
    # Window callable, or None to leave inputs unwindowed.
    window_fn: Callable[..., mx.array | np.ndarray] | None = signal.hann_window
    name: str | None = None

    @override
    def make(self) -> 'Window':
      return Window(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _validate_axis(self, full_shape: tuple[int | None, ...]) -> int:
    axis = self.config.axis
    if axis < 0:
      axis += len(full_shape)
    if axis < 0 or axis >= len(full_shape):
      raise ValueError(
          f'Axis {self.config.axis} out of bounds for input rank'
          f' {len(full_shape)}.'
      )
    if axis in (0, 1):
      raise ValueError(
          f'The axis cannot be 0 (batch) or 1 (time) (got {self.config.axis}).'
      )
    return axis

  def _get_axis(self, x: types.Sequence) -> int:
    return self._validate_axis(x.shape)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    axis = self._validate_axis((None, None) + input_shape)
    if input_shape[axis - 2] <= 0:
      raise ValueError(
          f'Expected positive input size along Window axis {self.config.axis},'
          f' got {input_shape[axis - 2]}.'
      )
    return input_shape

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if self.config.window_fn is not None and not _is_real_floating_dtype(
        input_dtype
    ):
      raise ValueError(
          f'Window requires a floating-point input dtype, got: {input_dtype}'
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
    axis = self._get_axis(x)
    if self.config.window_fn is None:
      return x
    window_length = x.shape[axis]
    window = self.config.window_fn(window_length, dtype=x.dtype)
    window_arr = mx.array(window, dtype=x.dtype)
    shape = [1] * x.ndim
    shape[axis] = window_length
    window_arr = window_arr.reshape(shape)
    return x.apply_values(lambda v: v * window_arr)


# ---------------------------------------------------------------------------
# Frame & OverlapAdd
# ---------------------------------------------------------------------------


class Frame(
    types.PreservesType,
    types.SequenceLayer,
    spec.Frame[types.Sequence, types.ChannelSpec],
):
  """Produces a sequence of overlapping frames of the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Frame.Config):
    """Configuration for Frame."""

    frame_length: int
    frame_step: int
    # Time padding mode, or an explicit (left, right) pair summing to
    # frame_length - 1.
    padding: tuple[int, int] | types.PaddingModeString = (
        PaddingMode.REVERSE_CAUSAL_VALID.value
    )
    # If true, explicit tuple padding initializes streaming state with
    # mask=False (like causal/same) instead of mask=True.
    explicit_padding_is_same_like: bool = False
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.frame_length <= 0:
        raise ValueError(
            f'frame_length must be positive, got: {self.frame_length}'
        )
      if self.frame_step <= 0:
        raise ValueError(f'frame_step must be positive, got: {self.frame_step}')
      if isinstance(self.padding, str):
        object.__setattr__(
            self, 'padding', convolution.validate_padding(self.padding)
        )
      else:
        pad_tuple = convolution.validate_explicit_padding(self.padding)
        object.__setattr__(self, 'padding', pad_tuple)
        if sum(pad_tuple) != self.frame_length - 1:
          raise NotImplementedError(
              f'{self.padding=} must sum to {self.frame_length - 1=}'
          )

    @override
    def make(self) -> 'Frame':
      return Frame(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def supports_step(self) -> bool:
    if isinstance(self.config.padding, str):
      return self.config.padding in (
          PaddingMode.CAUSAL_VALID.value,
          PaddingMode.REVERSE_CAUSAL_VALID.value,
          PaddingMode.CAUSAL.value,
          PaddingMode.REVERSE_CAUSAL.value,
          PaddingMode.SEMICAUSAL.value,
      )
    past_pad, future_pad = self.config.padding
    return past_pad + future_pad == self.config.frame_length - 1

  @property
  @override
  def block_size(self) -> int:
    return self.config.frame_step

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self.config.frame_step)

  @property
  @override
  def input_latency(self) -> int:
    if not isinstance(self.config.padding, str):
      past_pad, _ = self.config.padding
      return max(0, (self.config.frame_length - 1) - past_pad)
    match self.config.padding:
      case (
          PaddingMode.CAUSAL_VALID.value
          | PaddingMode.CAUSAL.value
          | PaddingMode.SEMICAUSAL.value
      ):
        return 0
      case (
          PaddingMode.REVERSE_CAUSAL_VALID.value
          | PaddingMode.REVERSE_CAUSAL.value
      ):
        return self.config.frame_length - 1
      case PaddingMode.SEMICAUSAL_FULL.value:
        return self.config.frame_step - 1
      case _:
        return 0

  @property
  @override
  def output_latency(self) -> int:
    if self.config.padding == PaddingMode.SEMICAUSAL_FULL.value:
      return 0
    return super().output_latency

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return convolution.conv_receptive_field_per_step(
        self.config.frame_length, self.config.frame_step, 1, self.config.padding
    )

  @property
  def _buffer_width(self) -> int:
    if not isinstance(self.config.padding, str):
      past_pad, future_pad = self.config.padding
      assert past_pad + future_pad == self.config.frame_length - 1
      return (
          self.config.frame_length - 1 - (future_pad % self.config.frame_step)
      )
    match self.config.padding:
      case PaddingMode.SEMICAUSAL.value:
        return max(self.config.frame_length - self.config.frame_step, 0)
      case (
          PaddingMode.REVERSE_CAUSAL.value
          | PaddingMode.REVERSE_CAUSAL_VALID.value
      ):
        return (
            (self.config.frame_length - 1)
            // self.config.frame_step
            * self.config.frame_step
        )
      case PaddingMode.CAUSAL.value | PaddingMode.CAUSAL_VALID.value:
        return self.config.frame_length - 1
      case _:
        raise NotImplementedError(
            f'Unsupported padding mode: {self.config.padding}'
        )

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
    if not (buffer_width := self._buffer_width):
      return ()
    if isinstance(self.config.padding, str):
      return convolution.compute_conv_initial_state(
          batch_size, input_spec, buffer_width, self.config.padding
      )
    if self.config.explicit_padding_is_same_like:
      mask = mx.zeros((batch_size, buffer_width), dtype=types.MASK_DTYPE)
    else:
      mask = mx.ones((batch_size, buffer_width), dtype=types.MASK_DTYPE)
    return types.MaskedSequence(
        mx.zeros(
            (batch_size, buffer_width) + tuple(input_spec.shape),
            dtype=input_spec.dtype,
        ),
        mask,
    )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return (self.config.frame_length,) + tuple(input_shape)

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
    if self.config.frame_length > 1:
      x = x.mask_invalid()

    if buffer_width := self._buffer_width:
      assert isinstance(state, types.Sequence)
      combined = state.concatenate(x)
    else:
      combined = x

    values = signal.frame(
        combined.values,
        frame_length=self.config.frame_length,
        frame_step=self.config.frame_step,
        pad_mode=PaddingMode.VALID.value,
        axis=1,
    )
    mask = convolution.compute_conv_mask(
        combined.mask,
        kernel_size=self.config.frame_length,
        stride=self.config.frame_step,
        dilation_rate=1,
        padding=self.config.padding,
        is_step=True,
    )

    next_state: types.State = (
        combined[:, -buffer_width:] if buffer_width else ()
    )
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
    if self.config.frame_length > 1:
      x = x.mask_invalid()

    values = signal.frame(
        x.values,
        frame_length=self.config.frame_length,
        frame_step=self.config.frame_step,
        pad_mode=self.config.padding,
        axis=1,
    )
    mask = convolution.compute_conv_mask(
        x.mask,
        kernel_size=self.config.frame_length,
        stride=self.config.frame_step,
        dilation_rate=1,
        padding=self.config.padding,
        is_step=False,
    )
    result_type = types.Sequence if self.config.frame_length > 1 else type(x)
    return result_type(values, mask)


class OverlapAdd(
    types.PreservesType,
    types.SequenceLayer,
    spec.OverlapAdd[types.Sequence, types.ChannelSpec],
):
  """Overlap-adds framed windows of `[b, t, frame_length, ...]`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.OverlapAdd.Config):
    """Configuration for OverlapAdd."""

    frame_length: int
    frame_step: int
    # Time padding mode ('valid', 'causal', or 'semicausal_full').
    padding: types.PaddingModeString = PaddingMode.VALID.value
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.frame_length <= 0:
        raise ValueError(
            f'frame_length must be positive, got: {self.frame_length}'
        )
      if self.frame_step <= 0:
        raise ValueError(f'frame_step must be positive, got: {self.frame_step}')
      if self.frame_length < self.frame_step:
        raise ValueError('frame_length must be at least frame_step.')
      validated = convolution.validate_padding(self.padding)
      object.__setattr__(self, 'padding', validated)
      if validated not in (
          PaddingMode.CAUSAL.value,
          PaddingMode.VALID.value,
          PaddingMode.SEMICAUSAL_FULL.value,
      ):
        raise ValueError(f'Unsupported padding mode: {validated}')

    @override
    def make(self) -> 'OverlapAdd':
      return OverlapAdd(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def supports_step(self) -> bool:
    return self.config.padding == PaddingMode.CAUSAL.value

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self.config.frame_step)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return convolution.transpose_conv_receptive_field_per_step(
        self.config.frame_length,
        self.config.frame_step,
        1,
        self.config.padding,
    )

  def _validate_input_shape(self, input_shape: types.ShapeLike) -> None:
    if not input_shape or input_shape[0] != self.config.frame_length:
      raise ValueError(
          'OverlapAdd expects an input of shape (frame_length, ...), got:'
          f' {input_shape=}'
      )

  @property
  def _buffer_width(self) -> int:
    return max(0, self.config.frame_length - self.config.frame_step)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    self._validate_input_shape(input_shape)
    return tuple(input_shape[1:])

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training
    self._validate_input_shape(input_spec.shape)
    if buffer_width := self._buffer_width:
      output_spec = self.get_output_spec(input_spec, constants=constants)
      return mx.zeros(
          (batch_size, buffer_width) + tuple(output_spec.shape),
          dtype=output_spec.dtype,
      )
    return ()

  def _overlap_add_values(self, x: types.Sequence) -> mx.array:
    if x.ndim > 3:
      axes = list(range(x.ndim))
      axes.remove(1)
      axes.remove(2)
      axes.extend([1, 2])
      values = mx.transpose(x.values, axes)
    else:
      values = x.values
    values = signal.overlap_and_add(values, self.config.frame_step)
    if x.ndim > 3:
      values = mx.moveaxis(values, -1, 1)
    return values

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
    if x.shape[1] == 0:
      return (
          types.Sequence(
              mx.zeros(
                  (x.shape[0], 0) + tuple(x.channel_shape[1:]), dtype=x.dtype
              ),
              mx.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE),
          ),
          state,
      )
    if self.config.frame_length > 1:
      x = x.mask_invalid()

    values = self._overlap_add_values(x)
    mask = convolution.compute_conv_transpose_mask(
        x.mask,
        self.config.frame_length,
        self.config.frame_step,
        dilation_rate=1,
        padding=self.config.padding,
    )

    if bw := self._buffer_width:
      assert isinstance(state, mx.array)
      time = x.shape[1]
      pad_right = max(0, values.shape[1] - bw)
      pad_widths = [(0, 0)] * state.ndim
      pad_widths[1] = (0, pad_right)
      padded_state = mx.pad(state, pad_widths)
      if values.shape[1] < padded_state.shape[1]:
        val_pad = [(0, 0)] * values.ndim
        val_pad[1] = (0, padded_state.shape[1] - values.shape[1])
        values = mx.pad(values, val_pad)
      values = values + padded_state

      output_samples = self.config.frame_step * time
      output = values[:, :output_samples]
      next_state_arr = values[:, output_samples : output_samples + bw]
      if next_state_arr.shape[1] < bw:
        pad_widths = [(0, 0)] * next_state_arr.ndim
        pad_widths[1] = (0, bw - next_state_arr.shape[1])
        next_state_arr = mx.pad(next_state_arr, pad_widths)
      return types.Sequence(output, mask), next_state_arr

    return types.Sequence(values, mask), state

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
    self._validate_input_shape(x.channel_shape)
    if x.shape[1] == 0:
      return types.Sequence(
          mx.zeros((x.shape[0], 0) + tuple(x.channel_shape[1:]), dtype=x.dtype),
          mx.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE),
      )
    if self.config.frame_length > 1:
      x = x.mask_invalid()

    values = self._overlap_add_values(x)
    mask = convolution.compute_conv_transpose_mask(
        x.mask,
        self.config.frame_length,
        self.config.frame_step,
        dilation_rate=1,
        padding=self.config.padding,
    )

    trim = max(self.config.frame_length - self.config.frame_step, 0)
    match self.config.padding:
      case PaddingMode.CAUSAL.value:
        if trim:
          values = values[:, :-trim]
      case PaddingMode.SEMICAUSAL_FULL.value:
        # `signal.overlap_and_add` produces an uncropped `(T - 1) * S + K`
        # output, so drop the `trim = K - S` front-padded samples to align with
        # `x[0]`. `compute_conv_transpose_mask` already accounts for this crop
        # via `transpose_conv_explicit_padding` (just as in `CAUSAL` above).
        if trim:
          values = values[:, trim:]
      case _:
        pass

    return types.Sequence(values, mask)


# ---------------------------------------------------------------------------
# FFT / IFFT / RFFT / IRFFT
# ---------------------------------------------------------------------------


def _validate_and_normalize_axis(
    axis: int, input_shape: tuple[int | None, ...]
) -> int:
  """Validates a non-batch/non-time axis and normalizes negative indices."""
  if axis < 0:
    axis += len(input_shape)
  if axis < 0 or axis > len(input_shape) - 1:
    raise ValueError(
        f'Axis out of range {axis=} for {axis=} with {input_shape=}.'
    )
  if axis in (0, 1):
    raise ValueError(
        'Computing FFTs over the batch or time dimension is '
        f'not allowed. Got: {axis}'
    )
  return axis


def _validate_fft_params(fft_length: int | None, padding: str) -> None:
  if fft_length is not None and fft_length <= 0:
    raise ValueError(f'fft_length must be positive, got: {fft_length}')
  if padding not in ('center', 'right'):
    raise ValueError(f'padding must be "center" or "right", got: {padding}')


def _fft_output_shape(
    input_shape: types.ShapeLike,
    config_axis: int,
    output_length_fn: Callable[[int], int],
) -> types.Shape:
  """Validates FFT axis and input size and returns the output channel shape."""
  shape = list(input_shape)
  axis = _validate_and_normalize_axis(
      config_axis, (None, None) + tuple(input_shape)
  )
  axis -= 2
  if shape[axis] <= 0:
    raise ValueError(
        f'Expected positive input size along FFT axis {config_axis}, got'
        f' {shape[axis]}.'
    )
  shape[axis] = output_length_fn(shape[axis])
  return tuple(shape)


def _pad_or_truncate_for_fft(
    x: types.Sequence,
    normalized_axis: int,
    required_input_length: int,
    padding: str,
) -> types.Sequence:
  """Pads or truncates `x` on `normalized_axis` to `required_input_length`."""
  input_dim = x.shape[normalized_axis]
  if input_dim == required_input_length:
    return x
  if input_dim < required_input_length:
    pad_amount = required_input_length - input_dim
    if padding == 'center':
      pad_left = pad_amount // 2
      pad_right = pad_amount - pad_left
    else:
      pad_left = 0
      pad_right = pad_amount
    paddings = [(0, 0)] * x.ndim
    paddings[normalized_axis] = (pad_left, pad_right)
    return x.apply_values_masked(mx.pad, paddings)

  start = (input_dim - required_input_length) // 2 if padding == 'center' else 0
  slices = [slice(None)] * x.ndim
  slices[normalized_axis] = slice(start, start + required_input_length)
  return x.apply_values(lambda v: v[tuple(slices)])


class _FFTBase(types.Stateless):
  """Shared output-shape computation for FFT / IFFT / RFFT / IRFFT layers."""

  config: Any

  def _get_output_length(self, input_size: int) -> int:
    raise NotImplementedError

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return _fft_output_shape(
        input_shape, self.config.axis, self._get_output_length
    )


class FFT(
    types.PreservesType,
    _FFTBase,
    spec.FFT[types.Sequence, types.ChannelSpec],
):
  """Applies an FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.FFT.Config):
    """Configuration for FFT."""

    # Transform size; None uses the input size along axis.
    fft_length: int | None = None
    axis: int = -1
    # How inputs are padded or trimmed to fft_length ('right' or 'center').
    padding: FFTPaddingString = _DEFAULT_FFT_PADDING
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      _validate_fft_params(self.fft_length, self.padding)

    @override
    def make(self) -> 'FFT':
      return FFT(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def _get_output_length(self, input_size: int) -> int:
    return self.config.fft_length or input_size

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if input_dtype != mx.complex64:
      raise ValueError(
          f'FFT requires a complex input dtype, got: {input_dtype}'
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
    axis = _validate_and_normalize_axis(self.config.axis, x.shape)
    required = self._get_output_length(x.shape[axis])
    x = _pad_or_truncate_for_fft(x, axis, required, self.config.padding)
    return x.apply_values(mx.fft.fft, axis=axis)


class IFFT(
    types.PreservesType,
    _FFTBase,
    spec.IFFT[types.Sequence, types.ChannelSpec],
):
  """Applies an inverse FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.IFFT.Config):
    """Configuration for IFFT."""

    fft_length: int | None = None
    # Output length along axis after padding or trimming; None keeps input size.
    frame_length: int | None = None
    axis: int = -1
    # How outputs are padded or trimmed to frame_length ('right' or 'center').
    padding: FFTPaddingString = _DEFAULT_FFT_PADDING
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      _validate_fft_params(self.fft_length, self.padding)
      if self.frame_length is not None and self.frame_length <= 0:
        raise ValueError(
            f'frame_length must be positive, got: {self.frame_length}'
        )

    @override
    def make(self) -> 'IFFT':
      return IFFT(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @override
  def _get_output_length(self, input_size: int) -> int:
    return self.config.frame_length or input_size

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if input_dtype != mx.complex64:
      raise ValueError(
          f'IFFT requires a complex input dtype, got: {input_dtype}'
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
    axis = _validate_and_normalize_axis(self.config.axis, x.shape)
    x = x.apply_values(mx.fft.ifft, axis=axis)
    required = self._get_output_length(x.shape[axis])
    return _pad_or_truncate_for_fft(x, axis, required, self.config.padding)


class RFFT(_FFTBase, spec.RFFT[types.Sequence, types.ChannelSpec]):
  """Applies a real FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.RFFT.Config):
    """Configuration for RFFT."""

    # Transform size; None uses the input size along axis.
    fft_length: int | None = None
    axis: int = -1
    # How inputs are padded or trimmed to fft_length ('right' or 'center').
    padding: FFTPaddingString = _DEFAULT_FFT_PADDING
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      _validate_fft_params(self.fft_length, self.padding)

    @override
    def make(self) -> 'RFFT':
      return RFFT(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _get_fft_length(self, input_size: int) -> int:
    return self.config.fft_length or input_size

  @override
  def _get_output_length(self, input_size: int) -> int:
    return self._get_fft_length(input_size) // 2 + 1

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if input_dtype in (mx.bfloat16, mx.float16, mx.float32):
      return mx.complex64
    raise ValueError(f'Unsupported input dtype: {input_dtype}')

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
    axis = _validate_and_normalize_axis(self.config.axis, x.shape)
    fft_len = self._get_fft_length(x.shape[axis])
    x = _pad_or_truncate_for_fft(x, axis, fft_len, self.config.padding)

    def rfft_fn(v: mx.array) -> mx.array:
      if v.dtype in (mx.bfloat16, mx.float16):
        v = v.astype(mx.float32)
      return mx.fft.rfft(v, n=fft_len, axis=axis)

    return x.apply_values(rfft_fn)


class IRFFT(_FFTBase, spec.IRFFT[types.Sequence, types.ChannelSpec]):
  """Applies an inverse real FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.IRFFT.Config):
    """Configuration for IRFFT."""

    # Real transform size; None uses 2 * (input_size - 1) along axis.
    fft_length: int | None = None
    # Output length along axis after padding or trimming; None uses fft_length.
    frame_length: int | None = None
    axis: int = -1
    # How outputs are padded or trimmed to frame_length ('right' or 'center').
    padding: FFTPaddingString = _DEFAULT_FFT_PADDING
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      _validate_fft_params(self.fft_length, self.padding)
      if self.frame_length is not None and self.frame_length <= 0:
        raise ValueError(
            f'frame_length must be positive, got: {self.frame_length}'
        )

    @override
    def make(self) -> 'IRFFT':
      return IRFFT(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  def _get_fft_length(self, input_size: int) -> int:
    if self.config.fft_length is not None:
      return self.config.fft_length
    if input_size < 2:
      raise ValueError(
          'IRFFT with fft_length=None requires at least 2 frequency bins,'
          f' got: {input_size}'
      )
    return (input_size - 1) * 2

  @override
  def _get_output_length(self, input_size: int) -> int:
    return self.config.frame_length or self._get_fft_length(input_size)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if input_dtype == mx.complex64:
      return mx.float32
    raise ValueError(f'Unsupported input dtype: {input_dtype}')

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
    axis = _validate_and_normalize_axis(self.config.axis, x.shape)
    fft_len = self._get_fft_length(x.shape[axis])
    x = x.apply_values(lambda v: mx.fft.irfft(v, n=fft_len, axis=axis))
    required = self.config.frame_length or x.shape[axis]
    return _pad_or_truncate_for_fft(x, axis, required, self.config.padding)


# ---------------------------------------------------------------------------
# STFT, InverseSTFT, & LinearToMelSpectrogram
# ---------------------------------------------------------------------------


class STFT(
    types.SequenceLayer,
    spec.STFT[types.Sequence, types.ChannelSpec],
):
  """Computes the Short-Time Fourier Transform of input signals."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.STFT.Config):
    """Configuration for STFT."""

    frame_length: int
    frame_step: int
    fft_length: int
    # Window callable, or None to leave frames unwindowed.
    window_fn: Callable[..., mx.array | np.ndarray] | None = signal.hann_window
    time_padding: types.PaddingModeString = (
        PaddingMode.REVERSE_CAUSAL_VALID.value
    )
    # How frames are padded or trimmed to fft_length ('right' or 'center').
    fft_padding: FFTPaddingString = _DEFAULT_FFT_PADDING
    # If true, outputs real magnitudes instead of complex spectra.
    output_magnitude: bool = False
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.frame_length <= 0:
        raise ValueError(
            f'frame_length must be positive, got: {self.frame_length}'
        )
      if self.frame_step <= 0:
        raise ValueError(f'frame_step must be positive, got: {self.frame_step}')
      _validate_fft_params(self.fft_length, self.fft_padding)
      object.__setattr__(
          self, 'time_padding', convolution.validate_padding(self.time_padding)
      )

    @override
    def make(self) -> 'STFT':
      return STFT(self)

  config: Config
  framer: Frame
  fft: RFFT

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.framer = Frame.Config(
        frame_length=config.frame_length,
        frame_step=config.frame_step,
        padding=config.time_padding,
    ).make()
    self.fft = RFFT.Config(
        fft_length=config.fft_length,
        axis=2,
        padding=config.fft_padding,
    ).make()

  @property
  @override
  def supports_step(self) -> bool:
    return self.framer.supports_step and self.fft.supports_step

  @property
  @override
  def block_size(self) -> int:
    return self.framer.block_size

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return self.framer.output_ratio

  @property
  @override
  def input_latency(self) -> int:
    return self.framer.input_latency

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.window_fn is not None:
      window = np.asarray(self.config.window_fn(self.config.frame_length))
    else:
      window = np.ones(self.config.frame_length)
    receptive_field = self.framer.receptive_field
    assert receptive_field is not None, 'Layer has no receptive field.'
    start, end = receptive_field
    receptive_field_list = np.arange(int(start), int(end) + 1, dtype=np.int32)

    if self.config.fft_length < self.config.frame_length:
      if self.config.fft_padding == 'center':
        trim_left = (self.config.frame_length - self.config.fft_length) // 2
        trim_right = (
            self.config.frame_length - self.config.fft_length - trim_left
        )
      elif self.config.fft_padding == 'right':
        trim_left = 0
        trim_right = self.config.frame_length - self.config.fft_length
      else:
        raise ValueError(f'Unsupported FFT padding: {self.config.fft_padding}')
      trim_mask = np.array(
          [0] * trim_left
          + [1] * (self.config.frame_length - trim_left - trim_right)
          + [0] * trim_right
      )
      window = window * trim_mask

    receptive_field_list = receptive_field_list[window > 0]
    if receptive_field_list.size > 0:
      rf_start: int | float = int(np.nanmin(receptive_field_list))
      rf_end: int | float = int(np.nanmax(receptive_field_list))
    else:
      rf_start = np.inf
      rf_end = -np.inf
    return {0: (rf_start, rf_end)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    return self.framer.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    frame_shape = self.framer.get_output_shape(input_shape, constants=constants)
    return self.fft.get_output_shape(frame_shape, constants=constants)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    fft_output_type = self.fft.get_output_dtype(
        input_dtype, constants=constants
    )
    if self.config.output_magnitude:
      if fft_output_type == mx.complex64:
        return mx.float32
      raise ValueError(
          f'Unsupported FFT output dtype: {input_dtype=} {fft_output_type=}'
      )
    return fft_output_type

  def _apply_window(self, x: types.Sequence) -> types.Sequence:
    if self.config.window_fn is not None:
      window = self.config.window_fn(self.config.frame_length)
      window_arr = mx.array(window, dtype=x.dtype).reshape(
          (1, 1, self.config.frame_length) + (1,) * (x.ndim - 3)
      )
      return x.apply_values_masked(lambda v: v * window_arr)
    return x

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
    framed, next_state = self.framer.step(
        x, state, training=training, constants=constants
    )
    framed = self._apply_window(framed)
    dft, _ = self.fft.step(framed, (), training=training, constants=constants)
    if self.config.output_magnitude:
      dft = dft.apply_values_masked(mx.abs)
    return dft, next_state

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    framed = self.framer.layer(x, training=training, constants=constants)
    framed = self._apply_window(framed)
    dft = self.fft.layer(framed, training=training, constants=constants)
    if self.config.output_magnitude:
      dft = dft.apply_values_masked(mx.abs)
    return dft


class InverseSTFT(
    types.SequenceLayer,
    spec.InverseSTFT[types.Sequence, types.ChannelSpec],
):
  """Computes the inverse Short-Time Fourier Transform of input signals."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.InverseSTFT.Config):
    """Configuration for InverseSTFT."""

    frame_length: int
    frame_step: int
    fft_length: int
    # Synthesis window callable (see signal.inverse_stft_window_fn), or None.
    window_fn: Callable[..., mx.array | np.ndarray] | None = signal.hann_window
    # Overlap-add padding mode ('causal', 'valid', or 'semicausal_full').
    time_padding: types.PaddingModeString = PaddingMode.CAUSAL.value
    # How IRFFT outputs are padded or trimmed to frame_length ('right' or
    # 'center').
    fft_padding: FFTPaddingString = _DEFAULT_FFT_PADDING
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.frame_length <= 0:
        raise ValueError(
            f'frame_length must be positive, got: {self.frame_length}'
        )
      if self.frame_step <= 0:
        raise ValueError(f'frame_step must be positive, got: {self.frame_step}')
      if self.frame_length < self.frame_step:
        raise ValueError('frame_length must be at least frame_step.')
      _validate_fft_params(self.fft_length, self.fft_padding)
      validated = convolution.validate_padding(self.time_padding)
      object.__setattr__(self, 'time_padding', validated)
      if validated not in (
          PaddingMode.CAUSAL.value,
          PaddingMode.VALID.value,
          PaddingMode.SEMICAUSAL_FULL.value,
      ):
        raise ValueError(f'Unsupported padding mode: {validated}')

    @override
    def make(self) -> 'InverseSTFT':
      return InverseSTFT(self)

  config: Config
  overlap_add: OverlapAdd
  irfft: IRFFT

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.overlap_add = OverlapAdd.Config(
        frame_length=config.frame_length,
        frame_step=config.frame_step,
        padding=config.time_padding,
    ).make()
    self.irfft = IRFFT.Config(
        fft_length=config.fft_length,
        frame_length=config.frame_length,
        axis=2,
        padding=config.fft_padding,
    ).make()

  @property
  @override
  def supports_step(self) -> bool:
    return self.overlap_add.supports_step and self.irfft.supports_step

  @property
  @override
  def block_size(self) -> int:
    assert self.irfft.block_size == 1
    return self.overlap_add.block_size

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    assert self.irfft.output_ratio == 1
    return self.overlap_add.output_ratio

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    fft_length = self.config.fft_length
    frame_length = self.config.frame_length
    frame_step = self.config.frame_step
    time_padding = self.config.time_padding
    fft_padding = self.config.fft_padding

    explicit_padding = convolution.transpose_conv_explicit_padding(
        frame_length, frame_step, 1, time_padding
    )
    shift_left = frame_length - explicit_padding[0] - 1
    if (pad_amount := frame_length - fft_length) > 0:
      if fft_padding == 'right':
        pad_left = 0
        pad_right = pad_amount
      elif fft_padding == 'center':
        pad_left = pad_amount // 2
        pad_right = pad_amount - pad_left
      else:
        raise ValueError(f'Unsupported FFT padding: {fft_padding}')
    else:
      pad_left = 0
      pad_right = 0

    if self.config.window_fn is not None:
      window = np.asarray(self.config.window_fn(frame_length, dtype=mx.int32))
      if pad_amount > 0:
        window = np.array([
            v if pad_left <= idx < pad_left + fft_length else 0
            for idx, v in enumerate(window)
        ])
      window_mask = window != 0
    else:
      window_mask = np.ones(frame_length, dtype=bool)

    if pad_amount > 0:
      padding_mask = np.array(
          [0] * pad_left + [1] * fft_length + [0] * pad_right, dtype=bool
      )
    else:
      padding_mask = np.ones(frame_length, dtype=bool)

    p = -math.ceil(float(explicit_padding[0] + 1) / frame_step) + 1
    f = math.ceil(float(shift_left) / frame_step) - 1
    rf_per_step: dict[int, types.ReceptiveField] = {}
    for i in range(frame_step):
      if (explicit_padding[0] + 1) % frame_step == 0 or (
          i < (explicit_padding[0] + 1) % frame_step
      ):
        p_i = p
      else:
        p_i = p + 1
      f_i = f if i < -shift_left % frame_step else f + 1

      rf_frame_index = (i + shift_left) - np.arange(p_i, f_i + 1) * frame_step
      rf_frame_index_mask = (window_mask & padding_mask)[rf_frame_index]
      receptive_field_list = np.arange(p_i, f_i + 1, dtype=np.int32)[
          rf_frame_index_mask
      ]
      if receptive_field_list.size > 0:
        min_i = int(np.nanmin(receptive_field_list))
        max_i = int(np.nanmax(receptive_field_list))
        rf_per_step[i] = (min_i, max_i) if min_i <= max_i else None
      else:
        rf_per_step[i] = None
    return rf_per_step

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    irfft_spec = self.irfft.get_output_spec(input_spec, constants=constants)
    irfft_shape = list(irfft_spec.shape)
    irfft_shape[0] = self.config.frame_length
    padded_spec = types.ShapeDType(tuple(irfft_shape), irfft_spec.dtype)
    return self.overlap_add.get_initial_state(
        batch_size, padded_spec, training=training, constants=constants
    )

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    irfft_shape = list(
        self.irfft.get_output_shape(input_shape, constants=constants)
    )
    irfft_shape[0] = self.config.frame_length
    return self.overlap_add.get_output_shape(irfft_shape, constants=constants)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self.irfft.get_output_dtype(input_dtype, constants=constants)

  def _apply_window(self, irfft: types.Sequence) -> types.Sequence:
    fft_length = irfft.shape[2]
    if fft_length > self.config.frame_length:
      irfft = irfft.apply_values_masked(
          lambda v: v[:, :, : self.config.frame_length]
      )
    elif fft_length < self.config.frame_length:
      pad_amount = self.config.frame_length - fft_length
      match self.config.fft_padding:
        case 'right':
          pad_left, pad_right = 0, pad_amount
        case 'center':
          pad_left, pad_right = pad_amount // 2, pad_amount - pad_amount // 2
        case _:
          raise ValueError(
              f'Unsupported FFT padding: {self.config.fft_padding=}'
          )
      paddings = [(0, 0)] * irfft.ndim
      paddings[2] = (pad_left, pad_right)
      irfft = irfft.apply_values_masked(mx.pad, paddings)

    if self.config.window_fn is not None:
      window = self.config.window_fn(
          self.config.frame_length, dtype=irfft.dtype
      )
      window_arr = mx.array(window, dtype=irfft.dtype).reshape(
          (1, 1, self.config.frame_length) + (1,) * (irfft.ndim - 3)
      )
      irfft = irfft.apply_values_masked(lambda v: v * window_arr)
    return irfft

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
    irfft, _ = self.irfft.step(x, (), training=training, constants=constants)
    irfft = self._apply_window(irfft)
    return self.overlap_add.step(
        irfft, state, training=training, constants=constants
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
    irfft = self.irfft.layer(x, training=training, constants=constants)
    irfft = self._apply_window(irfft)
    return self.overlap_add.layer(irfft, training=training, constants=constants)


class LinearToMelSpectrogram(
    types.PreservesType,
    types.Stateless,
    spec.LinearToMelSpectrogram[types.Sequence, types.ChannelSpec],
):
  """Converts a linear-scale magnitude spectrogram to mel scale."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.LinearToMelSpectrogram.Config):
    """Configuration for LinearToMelSpectrogram."""

    num_mel_bins: int
    sample_rate: float
    lower_edge_hertz: float
    upper_edge_hertz: float
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.num_mel_bins <= 0:
        raise ValueError(
            f'num_mel_bins must be positive. Got: {self.num_mel_bins}'
        )
      if self.sample_rate <= 0.0:
        raise ValueError(
            f'sample_rate must be positive. Got: {self.sample_rate}'
        )
      if self.lower_edge_hertz < 0.0:
        raise ValueError(
            'lower_edge_hertz must be non-negative. Got:'
            f' {self.lower_edge_hertz}'
        )
      if self.lower_edge_hertz >= self.upper_edge_hertz:
        raise ValueError(
            f'lower_edge_hertz ({self.lower_edge_hertz}) >='
            f' upper_edge_hertz ({self.upper_edge_hertz})'
        )
      if self.upper_edge_hertz > self.sample_rate / 2.0:
        raise ValueError(
            'upper_edge_hertz must not exceed Nyquist frequency'
            f' ({self.sample_rate / 2.0}), got {self.upper_edge_hertz}'
        )

    @override
    def make(self) -> 'LinearToMelSpectrogram':
      return LinearToMelSpectrogram(self)

  config: Config
  _mel_weights: dict[tuple[int, types.DType], mx.array]

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    # `object.__setattr__` keeps the cache out of `layer.state`, which tracks
    # every dict attribute set on an `nn.Module`.
    object.__setattr__(self, '_mel_weights', {})

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if not input_shape or input_shape[-1] < 2:
      raise ValueError(
          f'{self} requires input with at least 1 channel axis and >= 2'
          f' spectrogram bins, got: {input_shape}'
      )
    return input_shape[:-1] + (self.config.num_mel_bins,)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    if not _is_real_floating_dtype(input_dtype):
      raise ValueError(
          'LinearToMelSpectrogram requires a floating-point input dtype, got:'
          f' {input_dtype}'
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
    key = (x.shape[-1], x.dtype)
    linear_to_mel = self._mel_weights.get(key)
    if linear_to_mel is None:
      linear_to_mel = mx.array(
          signal.linear_to_mel_weight_matrix(
              num_mel_bins=self.config.num_mel_bins,
              num_spectrogram_bins=x.shape[-1],
              sample_rate=self.config.sample_rate,
              lower_edge_hertz=self.config.lower_edge_hertz,
              upper_edge_hertz=self.config.upper_edge_hertz,
              dtype=mx.float64,
          ),
          dtype=x.dtype,
      )
      self._mel_weights[key] = linear_to_mel
    return x.apply_values_masked(
        lambda v: mx.einsum('...a,ab->...b', v, linear_to_mel)
    )
