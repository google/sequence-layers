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
"""Position embeddings and timing signals for MLX."""

from collections.abc import Sequence as TypingSequence
import dataclasses
import logging
import math
from typing import override

import mlx.core as mx
import numpy as np
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import position as spec

__all__ = (
    # go/keep-sorted start
    'AddTimingSignal',
    'ApplyRotaryPositionalEncoding',
    # go/keep-sorted end
)

_LOG = logging.getLogger(__name__)
# The (layer name, reason) pairs for which the RoPE slow path has warned.
_WARNED_ROPE_SLOW_PATH: set[tuple[str | None, str]] = set()


def _check_dtype(layer: types.SequenceLayer, input_dtype: types.DType) -> None:
  if not mx.issubdtype(input_dtype, mx.floating):
    raise ValueError(
        f'{type(layer).__name__} requires floating point argument.'
    )


def _match_shape_along_axes(
    channel_shape: types.Shape,
    axes: int | TypingSequence[int] | None,
) -> tuple[int, ...]:
  """Returns a shape matching `channel_shape` on `axes` and 1 elsewhere."""
  if axes is None:
    return tuple(channel_shape)

  target_shape = [1] * len(channel_shape)
  axes_seq = (axes,) if isinstance(axes, int) else tuple(axes)
  for axis in axes_seq:
    if not -len(channel_shape) <= axis < len(channel_shape):
      raise ValueError(f'Invalid {axis=} found in {axes=}.')
    target_shape[axis] = channel_shape[axis]
  return tuple(target_shape)


def _get_timing_signal_1d_pos(
    position: mx.array,
    channels: int,
    *,
    min_timescale: float = 1.0,
    max_timescale: float = 1.0e4,
    dtype: types.DType = mx.float32,
) -> mx.array:
  """Computes 1D sinusoidal timing signals (`get_timing_signal_1d_pos`)."""
  position_f32 = position.astype(mx.float32)
  num_timescales = channels // 2
  log_timescale_increment = math.log(
      float(max_timescale) / float(min_timescale)
  ) / max(num_timescales - 1, 1)

  inv_timescales = min_timescale * np.exp(
      np.arange(num_timescales, dtype=np.float32) * -log_timescale_increment
  )
  inv_timescales_mx = mx.array(inv_timescales, dtype=mx.float32)

  scaled_time = (
      mx.expand_dims(position_f32, axis=2) * inv_timescales_mx[None, None, :]
  )
  timing_signal = mx.concatenate(
      [mx.sin(scaled_time), mx.cos(scaled_time)], axis=2
  )
  if channels % 2 != 0:
    padding = mx.zeros(
        (timing_signal.shape[0], timing_signal.shape[1], 1),
        dtype=timing_signal.dtype,
    )
    timing_signal = mx.concatenate([timing_signal, padding], axis=2)
  return timing_signal.astype(dtype)


def _initial_position_state(
    batch_size: int,
    *,
    only_advance_for_valid: bool,
) -> mx.array:
  """Returns initial `(batch_size, 1)` int32 position state."""
  if batch_size < 0:
    raise ValueError(f'batch_size must be >= 0, got {batch_size}.')
  if only_advance_for_valid:
    return mx.full((batch_size, 1), -1, dtype=mx.int32)
  return mx.zeros((batch_size, 1), dtype=mx.int32)


def _advance_step_positions(
    x: types.Sequence,
    state: mx.array,
    *,
    only_advance_for_valid: bool,
) -> tuple[mx.array, mx.array]:
  """Advances `(B, 1)` position state, clamping leading invalid steps to 0."""
  time = x.shape[1]
  if time == 0:
    return mx.zeros((x.shape[0], 0), dtype=mx.int32), state
  if only_advance_for_valid:
    mask_i32 = x.mask.astype(mx.int32)
    cum = mx.cumsum(mask_i32, axis=1)
    positions = mx.maximum(0, state + cum)
    next_state = state + mx.sum(mask_i32, axis=1, keepdims=True)
    return positions, next_state
  positions = state + mx.arange(time, dtype=mx.int32)[None, :]
  next_state = state + time
  return positions, next_state


def _layer_positions(
    x: types.Sequence,
    *,
    only_advance_for_valid: bool,
) -> mx.array:
  """Computes `[batch, time]` or `[1, time]` positions for `layer`."""
  if x.shape[1] == 0:
    batch = x.shape[0] if only_advance_for_valid else 1
    return mx.zeros((batch, 0), dtype=mx.int32)
  if only_advance_for_valid:
    return mx.maximum(0, mx.cumsum(x.mask.astype(mx.int32), axis=1) - 1)
  return mx.arange(x.shape[1], dtype=mx.int32)[None, :]


def _get_positions_constant(
    layer_cls_name: str,
    constants: types.Constants | None,
    name: str,
    expected_shape: tuple[int, int],
    *,
    is_step: bool,
) -> mx.array:
  """Reads and validates external `positions` from `constants`."""
  value = (constants or {}).get(name)
  if value is None:
    raise ValueError(
        f'{layer_cls_name} requires the constant {name!r} to be provided via'
        f' constants, got: {constants}'
    )
  if isinstance(value, types.Sequence):
    value = value.values
  if not isinstance(value, mx.array):
    raise ValueError(
        f'{layer_cls_name} requires the constant {name!r} to be an array or'
        f' Sequence, got: {type(value)}'
    )

  try:
    bcast = mx.broadcast_shapes(value.shape, expected_shape)
  except ValueError as exc:
    raise ValueError(
        f'{layer_cls_name} requires the constant {name!r} to be broadcastable'
        f' to {expected_shape}, got shape {value.shape}.'
    ) from exc
  if bcast != expected_shape:
    raise ValueError(
        f'{layer_cls_name} requires the constant {name!r} to broadcast to'
        f' {expected_shape}, got shape {value.shape} (broadcasts to {bcast}).'
    )

  if is_step:
    if len(value.shape) != len(expected_shape):
      raise ValueError(
          f'Shapes differ in rank: {value.shape=} vs. {expected_shape=}'
      )
    for i, (d1, d2) in enumerate(zip(value.shape, expected_shape, strict=True)):
      if d2 == 1:
        continue
      if d1 != d2:
        raise ValueError(
            f'Incompatible dimension {i} {value.shape=} {expected_shape=}.'
        )
  return value


class AddTimingSignal(
    types.PreservesType,
    types.PreservesShape,
    types.SequenceLayer,
    spec.AddTimingSignal[types.Sequence, types.ChannelSpec],
):
  """Adds sinusoids at varying frequencies to the input channels dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.AddTimingSignal.Config):
    """Configuration for AddTimingSignal."""

    # Minimum timescale for the geometric frequency progression.
    min_timescale: float = 1.0
    # Maximum timescale for the geometric frequency progression.
    max_timescale: float = 1.0e4
    # Whether to multiply the timing signal by a learned scalar scale.
    trainable_scale: bool = False
    # Channel axes over which the timing signal's entries vary.
    axes: int | TypingSequence[int] | None = None
    param_dtype: types.DType = mx.float32
    # If true, advances the position counter only on valid timesteps; if false,
    # uses physical timestep indices.
    only_advance_position_for_valid_timesteps: bool = True
    name: str | None = None

    @override
    def make(self) -> 'AddTimingSignal':
      return AddTimingSignal(self)

  config: Config
  scale: mx.array | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    if config.trainable_scale:
      self.scale = mx.ones((), dtype=config.param_dtype)
    else:
      self.scale = None

  def _check_inputs(self, input_spec: types.ChannelSpec) -> None:
    _check_dtype(self, input_spec.dtype)
    _match_shape_along_axes(input_spec.shape, axes=self.config.axes)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    _match_shape_along_axes(input_shape, axes=self.config.axes)
    return input_shape

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _check_dtype(self, input_dtype)
    return input_dtype

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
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
    self._check_inputs(input_spec)
    return _initial_position_state(
        batch_size,
        only_advance_for_valid=(
            self.config.only_advance_position_for_valid_timesteps
        ),
    )

  def _add_timing_signal(
      self, x: types.Sequence, position: mx.array
  ) -> types.Sequence:
    """Adds the timing signal for `[batch or 1, time]` `position` to `x`."""
    target_shape = _match_shape_along_axes(
        x.channel_shape, axes=self.config.axes
    )
    timing_signal = _get_timing_signal_1d_pos(
        position,
        int(np.prod(target_shape)),
        min_timescale=self.config.min_timescale,
        max_timescale=self.config.max_timescale,
        dtype=self.config.param_dtype,
    )
    timing_signal = mx.reshape(
        timing_signal, (*position.shape[:2], *target_shape)
    )
    if self.scale is not None:
      timing_signal = timing_signal * self.scale
    return x.apply_values(lambda v: v + timing_signal.astype(v.dtype))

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
    self._check_inputs(x.channel_spec)
    position, next_state = _advance_step_positions(
        x,
        state,
        only_advance_for_valid=(
            self.config.only_advance_position_for_valid_timesteps
        ),
    )
    return self._add_timing_signal(x, position), next_state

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
    self._check_inputs(x.channel_spec)
    position = _layer_positions(
        x,
        only_advance_for_valid=(
            self.config.only_advance_position_for_valid_timesteps
        ),
    )
    return self._add_timing_signal(x, position)


class ApplyRotaryPositionalEncoding(
    types.PreservesType,
    types.PreservesShape,
    types.SequenceLayer,
    spec.ApplyRotaryPositionalEncoding[types.Sequence, types.ChannelSpec],
):
  """Applies Rotary Positional Encodings (RoPE) to the sequence.

  RoPE (Su et al., "RoFormer: Enhanced Transformer with Rotary Position
  Embedding", https://arxiv.org/abs/2104.09864) rotates each pair of channels
  `i` along `axis` by the angle `theta_i = pos * max_wavelength**(-2i / D)`;
  see `spec.ApplyRotaryPositionalEncoding` for the pairing and the role of
  `position_offset` and `position_scale`. The layer calls the fused
  `mx.fast.rope` when `axis` is the last axis, `position_offset` is an integer
  and the positions of the block are consecutive, and otherwise computes the
  rotation with `mx.sin` and `mx.cos`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(
      types.SequenceLayerConfig,
      spec.ApplyRotaryPositionalEncoding.Config,
  ):
    """Configuration for ApplyRotaryPositionalEncoding."""

    # Maximum wavelength of the geometric frequency progression.
    max_wavelength: float
    # Channel axis (indexing [batch, time, *channels]) along which pairs are
    # rotated. Must refer to an even-sized channel dimension (axis > 1 after
    # resolving negative indices).
    axis: int = -1
    # If true, advances the position counter only on valid timesteps; if false,
    # uses physical timestep indices.
    only_advance_position_for_valid_timesteps: bool = True
    # Whether RoPE computes position angles in at least float32 precision.
    positions_in_at_least_fp32: bool = True
    # Optional key in constants supplying [batch, time] positions instead of
    # tracking position internally. Incompatible with
    # only_advance_position_for_valid_timesteps=True.
    positions_name: str | None = None
    # Additive offset applied to positions before scaling:
    # (positions + position_offset) * position_scale.
    position_offset: float = 0.0
    # Multiplicative scale applied to offset positions before computing angles.
    position_scale: float = 1.0
    # If true, rotates adjacent even/odd pairs (0::2, 1::2) instead of
    # first/second halves (:D//2, D//2:).
    interleaved: bool = False
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.only_advance_position_for_valid_timesteps and self.positions_name:
        raise ValueError(
            'only_advance_position_for_valid_timesteps is incompatible with'
            f' {self.positions_name=}.'
        )

    @override
    def make(self) -> 'ApplyRotaryPositionalEncoding':
      return ApplyRotaryPositionalEncoding(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
    return {0: (0, 0)}

  def _check_shape(self, channel_shape: types.Shape) -> None:
    input_shape = (None, None) + tuple(channel_shape)
    axis = (
        self.config.axis + len(input_shape)
        if self.config.axis < 0
        else self.config.axis
    )
    if axis <= 1 or axis >= len(input_shape):
      raise ValueError(
          f'{type(self).__name__} axis ({self.config.axis}) must refer to a'
          f' channels dimension ({channel_shape=}).'
      )
    axis_size = input_shape[axis]
    assert axis_size is not None
    if axis_size <= 0 or axis_size % 2 != 0:
      raise ValueError(
          f'{type(self).__name__} requires input_shape[{axis}]={axis_size} to'
          ' be positive and even.'
      )

  def _check_inputs(self, input_spec: types.ChannelSpec) -> None:
    _check_dtype(self, input_spec.dtype)
    self._check_shape(input_spec.shape)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    channel_shape = tuple(input_shape)
    self._check_shape(channel_shape)
    return channel_shape

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _check_dtype(self, input_dtype)
    return input_dtype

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
    self._check_inputs(input_spec)
    if self.config.positions_name:
      return ()
    return _initial_position_state(
        batch_size,
        only_advance_for_valid=(
            self.config.only_advance_position_for_valid_timesteps
        ),
    )

  def _apply_rope(
      self,
      x: mx.array,
      positions: mx.array,
      *,
      contiguous_offset: int | mx.array | None = None,
  ) -> mx.array:
    """Applies RoPE using `mx.fast.rope` when contiguous on the last axis."""
    if x.size == 0:
      return x

    axis = (
        self.config.axis + x.ndim if self.config.axis < 0 else self.config.axis
    )
    if axis != x.ndim - 1:
      slow_path_reason = 'non_last_axis'
    elif not float(self.config.position_offset).is_integer():
      slow_path_reason = 'fractional_offset'
    elif contiguous_offset is None:
      slow_path_reason = 'non_contiguous'
    else:
      int_offset = int(self.config.position_offset)
      fast_offset = (
          contiguous_offset + int_offset
          if int_offset != 0
          else contiguous_offset
      )
      x_t = mx.moveaxis(x, 1, -2) if x.ndim > 3 else x

      # mx.fast.rope computes in x.dtype (up to 1 ULP from fp32 in bf16/fp16).
      y_t = mx.fast.rope(
          x_t,
          dims=x.shape[-1],
          traditional=self.config.interleaved,
          base=self.config.max_wavelength,
          scale=float(self.config.position_scale),
          offset=fast_offset,
      )

      return mx.moveaxis(y_t, -2, 1) if x.ndim > 3 else y_t

    warning_key = (self.config.name, slow_path_reason)
    if warning_key not in _WARNED_ROPE_SLOW_PATH:
      _WARNED_ROPE_SLOW_PATH.add(warning_key)
      _LOG.warning(
          'ApplyRotaryPositionalEncoding (name=%s) falling back to manual ops'
          ' path (reason=%s, axis=%s, position_offset=%s); fused mx.fast.rope'
          ' requires last-axis rotation, an integral position_offset, and'
          ' contiguous positions.',
          self.config.name,
          slow_path_reason,
          self.config.axis,
          self.config.position_offset,
      )

    channel_ndim = x.ndim - 2
    axis_dim = x.shape[axis]
    freq_exponents = (
        2.0 * mx.arange(axis_dim // 2, dtype=mx.float32) / float(axis_dim)
    )
    timescale = float(self.config.max_wavelength) ** freq_exponents

    broadcast_shape = [1] * x.ndim
    broadcast_shape[axis] = axis_dim // 2

    if not mx.issubdtype(positions.dtype, mx.floating) or (
        self.config.positions_in_at_least_fp32
        and positions.dtype in (mx.float16, mx.bfloat16)
    ):
      pos = positions.astype(mx.float32)
    else:
      pos = positions

    if self.config.position_offset != 0:
      pos = pos + mx.array(self.config.position_offset, dtype=pos.dtype)
    if self.config.position_scale != 1:
      pos = pos * mx.array(self.config.position_scale, dtype=pos.dtype)

    radians = pos.reshape(pos.shape + (1,) * channel_ndim) / timescale.astype(
        pos.dtype
    ).reshape(broadcast_shape)
    sin_r = mx.sin(radians)
    cos_r = mx.cos(radians)

    if self.config.interleaved:
      x_pairs = mx.reshape(
          x, x.shape[:axis] + (axis_dim // 2, 2) + x.shape[axis + 1 :]
      )
      x1 = x_pairs[(slice(None),) * (axis + 1) + (0,)]
      x2 = x_pairs[(slice(None),) * (axis + 1) + (1,)]
      result = mx.reshape(
          mx.stack(
              [x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r],
              axis=axis + 1,
          ),
          x.shape,
      )
      return result.astype(x.dtype)

    splits = mx.split(x, 2, axis=axis)
    x1, x2 = splits[0], splits[1]
    result = mx.concatenate(
        [x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r],
        axis=axis,
    )
    return result.astype(x.dtype)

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
    del training
    self._check_inputs(x.channel_spec)
    x_time = x.shape[1]

    contiguous_offset: int | mx.array | None = None
    if self.config.positions_name:
      positions = _get_positions_constant(
          type(self).__name__,
          constants,
          self.config.positions_name,
          (x.shape[0], x_time),
          is_step=True,
      )
      next_state = state
    elif self.config.only_advance_position_for_valid_timesteps:
      positions, next_state = _advance_step_positions(
          x, state, only_advance_for_valid=True
      )
      if x_time == 1:
        contiguous_offset = positions[:, 0]
    else:
      positions, next_state = _advance_step_positions(
          x, state, only_advance_for_valid=False
      )
      contiguous_offset = state[:, 0]

    y = x.apply_values(
        lambda v: self._apply_rope(
            v, positions, contiguous_offset=contiguous_offset
        )
    )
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
    del training
    self._check_inputs(x.channel_spec)
    contiguous_offset: int | mx.array | None = None
    if self.config.positions_name:
      positions = _get_positions_constant(
          type(self).__name__,
          constants,
          self.config.positions_name,
          (x.shape[0], x.shape[1]),
          is_step=False,
      )
    elif self.config.only_advance_position_for_valid_timesteps:
      positions = _layer_positions(x, only_advance_for_valid=True)
    else:
      positions = _layer_positions(x, only_advance_for_valid=False)
      contiguous_offset = 0

    return x.apply_values(
        lambda v: self._apply_rope(
            v, positions, contiguous_offset=contiguous_offset
        )
    )
