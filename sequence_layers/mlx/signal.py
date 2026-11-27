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
"""Signal utilities for MLX, mirroring `sequence_layers.jax.signal`."""

from collections.abc import Callable
import math
from typing import Any

import mlx.core as mx
import numpy as np
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils

__all__ = (
    # go/keep-sorted start
    'frame',
    'hamming_window',
    'hann_window',
    'inverse_stft_window_fn',
    'linear_to_mel_weight_matrix',
    'overlap_and_add',
    # go/keep-sorted end
)

_MX_TO_NP_DTYPE: dict[mx.Dtype, np.dtype[Any]] = {
    mx.bool_: np.dtype(np.bool_),
    mx.uint8: np.dtype(np.uint8),
    mx.uint16: np.dtype(np.uint16),
    mx.uint32: np.dtype(np.uint32),
    mx.uint64: np.dtype(np.uint64),
    mx.int8: np.dtype(np.int8),
    mx.int16: np.dtype(np.int16),
    mx.int32: np.dtype(np.int32),
    mx.int64: np.dtype(np.int64),
    mx.float16: np.dtype(np.float16),
    mx.float32: np.dtype(np.float32),
    mx.float64: np.dtype(np.float64),
    # NumPy has no built-in bfloat16; compute in float32 (callers cast to
    # x.dtype).
    mx.bfloat16: np.dtype(np.float32),
    mx.complex64: np.dtype(np.complex64),
}


def _to_np_dtype(dtype: mx.Dtype) -> np.dtype[Any]:
  """Maps an `mx.Dtype` to a `np.dtype`."""
  if dtype not in _MX_TO_NP_DTYPE:
    raise TypeError(f'Unsupported MLX dtype for signal utility: {dtype}')
  return _MX_TO_NP_DTYPE[dtype]


def _raised_cosine_window(
    window_length: int,
    periodic: bool,
    dtype: mx.Dtype,
    a: float,
    b: float,
) -> np.ndarray:
  """Computes a raised cosine window in NumPy, matching `jax.signal`."""
  if window_length < 0:
    raise ValueError(f'window_length must be non-negative, got {window_length}')
  np_dtype = _to_np_dtype(dtype)
  if window_length == 0:
    return np.zeros([0], dtype=np_dtype)
  if window_length == 1:
    return np.ones([1], dtype=np_dtype)
  n = np.asarray(window_length + int(periodic) - 1, dtype=np_dtype)
  count = np.arange(window_length, dtype=np_dtype)
  cos_arg = 2 * np.pi * count / n
  return a - b * np.cos(cos_arg)


def hann_window(
    window_length: int,
    periodic: bool = True,
    dtype: mx.Dtype = mx.float32,
) -> np.ndarray:
  """Computes a Hann window (`np.ndarray`) for `dtype`."""
  return _raised_cosine_window(window_length, periodic, dtype, 0.5, 0.5)


def hamming_window(
    window_length: int,
    periodic: bool = True,
    dtype: mx.Dtype = mx.float32,
) -> np.ndarray:
  """Computes a Hamming window (`np.ndarray`) for `dtype`."""
  a0 = 0.54
  return _raised_cosine_window(window_length, periodic, dtype, a0, 1.0 - a0)


def inverse_stft_window_fn(
    frame_step: int,
    forward_window_fn: Callable[..., np.ndarray | mx.array] = hann_window,
) -> Callable[..., np.ndarray]:
  """Returns a Griffin-Lim inverse-STFT window callable (`np.ndarray`)."""
  if frame_step <= 0:
    raise ValueError(f'frame_step must be positive, got {frame_step}')

  def inverse_stft_window_fn_inner(
      frame_length: int, dtype: mx.Dtype = mx.float32
  ) -> np.ndarray:
    """Computes a window suitable for inverse STFT reconstruction."""
    if frame_length < 0:
      raise ValueError(f'frame_length must be non-negative, got {frame_length}')
    forward_window = np.asarray(forward_window_fn(frame_length, dtype=dtype))
    denom = np.square(forward_window)
    overlaps = -(-frame_length // frame_step)
    denom = np.pad(denom, [(0, overlaps * frame_step - frame_length)])
    denom = np.reshape(denom, [overlaps, frame_step])
    denom = np.sum(denom, axis=0, keepdims=True)
    denom = np.tile(denom, [overlaps, 1])
    denom = np.reshape(denom, [overlaps * frame_step])
    denom = denom[:frame_length]
    safe_denom = np.where(denom == 0.0, np.ones_like(denom), denom)
    return np.where(
        denom == 0.0, np.zeros_like(forward_window), forward_window / safe_denom
    )

  return inverse_stft_window_fn_inner


def frame(
    x: mx.array,
    frame_length: int,
    frame_step: int,
    axis: int = -1,
    pad_mode: tuple[int, int] | str = 'reverse_causal_valid',
    pad_value: complex = 0,
) -> mx.array:
  """Expands `axis` of `x` into overlapping frames of `frame_length`."""
  if frame_length < 0:
    raise ValueError('frame_length must be non-negative.')
  if frame_step <= 0:
    raise ValueError('frame_step must be positive.')
  if x.ndim < 1:
    raise ValueError('signal must have rank at least 1.')

  axis = axis % x.ndim
  outer_dimensions = x.shape[:axis]
  inner_dimensions = x.shape[axis + 1 :]

  if isinstance(pad_mode, str):
    pad_mode = types.PaddingMode(pad_mode).value
  pad_left, pad_right = utils.convolution_explicit_padding(
      pad_mode, frame_length, frame_step, dilation_rate=1
  )
  num_frames = utils.convolution_padding_output_size(
      x.shape[axis], pad_mode, frame_length, frame_step, dilation_rate=1
  )

  if not num_frames:
    return mx.zeros(
        outer_dimensions + (0, frame_length) + inner_dimensions,
        dtype=x.dtype,
    )

  def _slice_axis(arr: mx.array, start: int, limit: int) -> mx.array:
    slices = [slice(None)] * arr.ndim
    slices[axis] = slice(start, limit)
    return arr[tuple(slices)]

  # Fast path 1 reshapes non-overlapping blocks when frame_length == frame_step.
  if frame_length == frame_step:
    needed_length = num_frames * frame_length
    eff_pad_right = min(
        max(0, needed_length - x.shape[axis] - pad_left), pad_right
    )
    if pad_left + eff_pad_right:
      paddings = [(0, 0)] * x.ndim
      paddings[axis] = (pad_left, eff_pad_right)
      x = mx.pad(
          x, paddings, constant_values=mx.array(pad_value, dtype=x.dtype)
      )
    if x.shape[axis] > needed_length:
      x = _slice_axis(x, 0, needed_length)
    return x.reshape(
        outer_dimensions + (num_frames, frame_length) + inner_dimensions
    )

  # Fast path 2 tiles step blocks when 1 < frame_length // frame_step <= 8.
  if frame_length % frame_step == 0 and 1 < frame_length // frame_step <= 8:
    k = frame_length // frame_step
    num_step_blocks = num_frames + k - 1
    needed_length = num_step_blocks * frame_step
    eff_pad_right = min(
        max(0, needed_length - x.shape[axis] - pad_left), pad_right
    )
    if pad_left + eff_pad_right:
      paddings = [(0, 0)] * x.ndim
      paddings[axis] = (pad_left, eff_pad_right)
      x = mx.pad(
          x, paddings, constant_values=mx.array(pad_value, dtype=x.dtype)
      )
    if x.shape[axis] > needed_length:
      x = _slice_axis(x, 0, needed_length)
    x = x.reshape(
        outer_dimensions + (num_step_blocks, frame_step) + inner_dimensions
    )
    prefix = (slice(None),) * axis
    window_blocks = [x[prefix + (slice(i, i + num_frames),)] for i in range(k)]
    return mx.concatenate(window_blocks, axis=axis + 1)

  # General path: subframe GCD factor + index gather.
  subframe_factor = math.gcd(frame_length, frame_step)
  eff_pad_right = pad_right
  if subframe_factor > 1 and frame_length > 0:
    eff_pad_right += (-x.shape[axis] - pad_left - eff_pad_right) % frame_length

  if pad_left + eff_pad_right:
    paddings = [(0, 0)] * x.ndim
    paddings[axis] = (pad_left, eff_pad_right)
    x = mx.pad(x, paddings, constant_values=mx.array(pad_value, dtype=x.dtype))

  sub_fl = frame_length
  sub_fs = frame_step
  if subframe_factor > 1 and frame_length > 0:
    x = x.reshape(outer_dimensions + (-1, subframe_factor) + inner_dimensions)
    sub_fl = frame_length // subframe_factor
    sub_fs = frame_step // subframe_factor

  if sub_fl == 0:
    return mx.zeros(
        outer_dimensions + (num_frames, 0) + inner_dimensions, dtype=x.dtype
    )

  indices = mx.arange(num_frames)[:, None] * sub_fs + mx.arange(sub_fl)[None, :]
  gathered = mx.take(x, indices, axis=axis)
  return gathered.reshape(
      outer_dimensions + (num_frames, frame_length) + inner_dimensions
  )


def overlap_and_add(signal: mx.array, frame_step: int) -> mx.array:
  """Reconstructs `[..., output_size]` from `[..., frames, frame_length]`."""
  if signal.ndim < 2:
    raise ValueError(f'signal must have rank at least 2, got {signal.ndim}.')
  if frame_step <= 0:
    raise ValueError(f'frame_step must be positive, got {frame_step}.')

  shape = signal.shape
  outer_dims = shape[:-2]
  frames = shape[-2]
  frame_length = shape[-1]
  output_length = frame_length + frame_step * (frames - 1) if frames else 0

  if output_length == 0:
    return mx.zeros(outer_dims + (0,), dtype=signal.dtype)

  if frame_length == frame_step:
    return signal.reshape(outer_dims + (output_length,))

  outer_size = math.prod(outer_dims) if outer_dims else 1
  flat = signal.reshape(outer_size, frames, frame_length)
  offsets = mx.arange(frames)[:, None] * frame_step
  positions = (offsets + mx.arange(frame_length)[None, :]).reshape(-1)
  flat_signal = flat.reshape(outer_size, frames * frame_length)
  result = mx.zeros((outer_size, output_length), dtype=flat.dtype)
  result = result.at[:, positions].add(flat_signal)
  return result.reshape(outer_dims + (output_length,))


_MEL_BREAK_FREQUENCY_HERTZ = 700.0
_MEL_HIGH_FREQUENCY_Q = 1127.0


def _hertz_to_mel(
    frequencies_hertz: float | int | np.ndarray,
) -> float | np.ndarray:
  """Converts Hertz to the HTK mel scale (`1127 * ln(1 + f / 700)`)."""
  return _MEL_HIGH_FREQUENCY_Q * np.log(
      1.0 + (frequencies_hertz / _MEL_BREAK_FREQUENCY_HERTZ)
  )


def linear_to_mel_weight_matrix(
    num_mel_bins: int = 20,
    num_spectrogram_bins: int = 129,
    sample_rate: int | float = 8000,
    lower_edge_hertz: int | float = 125.0,
    upper_edge_hertz: int | float = 3800.0,
    dtype: mx.Dtype = mx.float32,
) -> np.ndarray:
  """Computes the `[num_spectrogram_bins, num_mel_bins]` mel weight matrix."""
  if num_mel_bins <= 0:
    raise ValueError(f'num_mel_bins must be positive. Got: {num_mel_bins}')
  if num_spectrogram_bins <= 0:
    raise ValueError(
        f'num_spectrogram_bins must be positive. Got: {num_spectrogram_bins}'
    )
  if lower_edge_hertz < 0.0:
    raise ValueError(
        f'lower_edge_hertz must be non-negative. Got: {lower_edge_hertz}'
    )
  if lower_edge_hertz >= upper_edge_hertz:
    raise ValueError(
        f'lower_edge_hertz {lower_edge_hertz:.1f} >='
        f' upper_edge_hertz {upper_edge_hertz:.1f}'
    )
  if sample_rate <= 0.0:
    raise ValueError(f'sample_rate must be positive. Got: {sample_rate}')
  if upper_edge_hertz > sample_rate / 2:
    raise ValueError(
        'upper_edge_hertz must not be larger than the Nyquist frequency'
        f' (sample_rate / 2). Got {upper_edge_hertz} for sample_rate:'
        f' {sample_rate}'
    )

  np_dtype = _to_np_dtype(dtype)
  internal_dtype = np.float64
  bands_to_zero = 1
  nyquist_hertz = sample_rate / 2.0
  linear_frequencies = np.linspace(
      0.0, nyquist_hertz, num_spectrogram_bins, dtype=internal_dtype
  )[bands_to_zero:]
  spectrogram_bins_mel = np.asarray(
      _hertz_to_mel(linear_frequencies), dtype=internal_dtype
  )[:, np.newaxis]

  edges = np.linspace(
      _hertz_to_mel(lower_edge_hertz),
      _hertz_to_mel(upper_edge_hertz),
      num_mel_bins + 2,
      dtype=internal_dtype,
  )
  lower_edge_mel = edges[:-2][np.newaxis, :]
  center_mel = edges[1:-1][np.newaxis, :]
  upper_edge_mel = edges[2:][np.newaxis, :]

  lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (
      center_mel - lower_edge_mel
  )
  upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (
      upper_edge_mel - center_mel
  )
  mel_weights_matrix = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
  return np.pad(mel_weights_matrix, [[bands_to_zero, 0], [0, 0]]).astype(
      np_dtype
  )
