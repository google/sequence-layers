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
"""Position embeddings and timing signals."""

import dataclasses
from typing import Literal, override

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import position as spec

__all__ = (
    # go/keep-sorted start
    'AddPositionEmbedding',
    'AddTimingSignal',
    'ApplyRotaryPositionalEncoding',
    'ConcatPositionEmbedding',
    'ConcatTimingSignal',
    'ProvidePositions',
    # go/keep-sorted end
)


class AddTimingSignal(
    types.PreservesType,
    types.PreservesShape,
    types.SequenceLayer,
    spec.AddTimingSignal[types.Sequence, types.ChannelSpec],
):
  """Adds sinusoids at varying frequencies to the input channels dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.AddTimingSignal.Config):
    """Config for AddTimingSignal."""

    min_timescale: float = 1.0
    max_timescale: float = 1.0e4
    trainable_scale: bool = False
    # Channel axes over which the timing signal's entries should vary.
    axes: int | tuple[int, ...] | None = None
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, only advances position counter for valid timesteps. If false, the
    # position is determined by the physical length of the inputs.
    only_advance_position_for_valid_timesteps: bool = True
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'AddTimingSignal':
      return AddTimingSignal(self, name=self.name)

  config: Config

  @override
  def setup(self) -> None:
    if self.config.trainable_scale:
      self.scale = self.param(
          'scale',
          utils.shard_initializer(
              nn.initializers.ones_init(),
              self.config.sharding,
          ),
          [],
          self.config.param_dtype,
      )
    else:
      self.scale = None

  @nn.nowrap
  def _check_dtype(self, input_dtype: types.DType):
    if not utils.is_floating(input_dtype):
      raise ValueError(
          f'{type(self).__name__} requires floating point argument.'
      )

  @nn.nowrap
  def _check_inputs(self, input_spec: types.ShapeDType) -> None:
    self._check_dtype(input_spec.dtype)
    utils.match_shape_along_axes(input_spec.shape, axes=self.config.axes)

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    utils.match_shape_along_axes(input_shape, axes=self.config.axes)
    return input_shape

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._check_dtype(input_dtype)
    return input_dtype

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
    else:
      return {0: (0, 0)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    self._check_inputs(input_spec)
    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    return utils.PositionCounterState.initial(
        batch_size, only_advance_for_valid=only_advance_for_valid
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
    time = x.shape[1]
    target_shape = utils.match_shape_along_axes(
        x.channel_shape, axes=self.config.axes
    )
    position, state = state.advance(x.mask)

    timing_signal = utils.get_timing_signal_1d_pos(
        position,
        int(np.prod(target_shape)),
        min_timescale=self.config.min_timescale,
        max_timescale=self.config.max_timescale,
        dtype=self.config.param_dtype,
    )
    batch_size = x.shape[0]
    timing_signal = jnp.reshape(
        timing_signal, [batch_size, time] + list(target_shape)
    )
    if self.scale is not None:
      scale: jax.Array = self.scale
      timing_signal *= scale
    x = x.apply_values(lambda v: v + timing_signal.astype(v.dtype))
    return x, state

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    target_shape = utils.match_shape_along_axes(
        x.channel_shape, axes=self.config.axes
    )
    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    position = utils.PositionCounterState.layer_positions(
        x.mask, only_advance_for_valid=only_advance_for_valid
    )
    timing_signal = utils.get_timing_signal_1d_pos(
        position,
        int(np.prod(target_shape)),
        min_timescale=self.config.min_timescale,
        max_timescale=self.config.max_timescale,
        dtype=self.config.param_dtype,
    )
    timing_signal = jnp.reshape(
        timing_signal, position.shape[:2] + target_shape
    )
    if self.scale is not None:
      scale: jax.Array = self.scale
      timing_signal *= scale
    x = x.apply_values(lambda v: v + timing_signal.astype(v.dtype))
    return x


class ConcatTimingSignal(types.PreservesType, types.SequenceLayer):
  """Concatenates sinusoid timing signals to the input inner channels dimension.

  If input channel rank > 1, then the timing signal is tiled over the outer
  channel dimensions, e.g. (for `channels=4`):
    - x: `[b, t]` -> `[b, t, 5]`
    - x: `[b, t, 3]` -> `[b, t, 7]`
    - x: `[b, t, 3, 6]` -> `[b, t, 3, 10]`
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for ConcatTimingSignal."""

    # Number of sinusoidal timing signal channels to concatenate.
    channels: int = 8
    # Minimum timescale for the sinusoidal timing signal.
    min_timescale: float = 1.0
    # Maximum timescale for the sinusoidal timing signal.
    max_timescale: float = 1.0e4
    # Whether to multiply the timing signal by a learnable scalar scale.
    trainable_scale: bool = False
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, only advances position counter for valid timesteps. If false, the
    # position is determined by the physical length of the inputs.
    only_advance_position_for_valid_timesteps: bool = True
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.channels <= 0:
        raise ValueError(f'Expected {self.channels=} > 0.')

    @override
    def make(self) -> 'ConcatTimingSignal':
      return ConcatTimingSignal(self, name=self.name)

  config: Config

  @override
  def setup(self) -> None:
    if self.config.trainable_scale:
      self.scale = self.param(
          'scale',
          utils.shard_initializer(
              nn.initializers.ones_init(),
              self.config.sharding,
          ),
          [],
          self.config.param_dtype,
      )
    else:
      self.scale = None

  @nn.nowrap
  def _check_dtype(self, input_dtype: types.DType) -> None:
    if not utils.is_floating(input_dtype):
      raise ValueError(
          f'{type(self).__name__} requires floating point argument.'
      )

  @nn.nowrap
  def _check_inputs(self, input_spec: types.ShapeDType) -> None:
    self._check_dtype(input_spec.dtype)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
    else:
      return {0: (0, 0)}

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return utils.sequence_broadcast_combine_output_channel_shape(
        utils.CombinationMode.CONCAT,
        tuple(input_shape),
        (self.config.channels,),
    )

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._check_dtype(input_dtype)
    return input_dtype

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    self._check_inputs(input_spec)
    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    return utils.PositionCounterState.initial(
        batch_size, only_advance_for_valid=only_advance_for_valid
    )

  def _concat_timing_signal(
      self, x: types.Sequence, position: jax.Array
  ) -> types.Sequence:
    batch_size, time = x.shape[:2]
    timing_signal = utils.get_timing_signal_1d_pos(
        position,
        self.config.channels,
        min_timescale=self.config.min_timescale,
        max_timescale=self.config.max_timescale,
        dtype=self.config.param_dtype,
    )
    if self.scale is not None:
      scale: jax.Array = self.scale
      timing_signal *= scale
    timing_signal = jnp.broadcast_to(
        timing_signal.astype(x.dtype),
        (batch_size, time, self.config.channels),
    )
    return utils.sequence_broadcast_concat(
        x, types.Sequence(timing_signal, x.mask)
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
    position, state = state.advance(x.mask)
    return self._concat_timing_signal(x, position), state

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
    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    position = utils.PositionCounterState.layer_positions(
        x.mask, only_advance_for_valid=only_advance_for_valid
    )
    return self._concat_timing_signal(x, position)


class ApplyRotaryPositionalEncoding(
    types.PreservesType,
    types.PreservesShape,
    types.SequenceLayer,
    spec.ApplyRotaryPositionalEncoding[types.Sequence, types.ChannelSpec],
):
  """Applies Rotary Positional Encodings (RoPE) to the sequence.

  See the blogpost https://blog.eleuther.ai/rotary-embeddings/ and the paper
  https://arxiv.org/abs/2104.09864.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(
      types.SequenceLayerConfig,
      spec.ApplyRotaryPositionalEncoding.Config,
  ):
    """Config for ApplyRotaryPositionalEncoding."""

    max_wavelength: float
    axis: int = -1
    # If true, only advances position counter for valid timesteps. If false, the
    # position is determined by the physical length of the inputs.
    only_advance_position_for_valid_timesteps: bool = True
    # Whether RoPE should be applied with positions in at least float32. This
    # option is for backwards compatibility. True is the recommended value.
    positions_in_at_least_fp32: bool = True
    # If specified, the [batch_size, time] jnp.int32 position used for computing
    # RoPE will be read from the constants dictionary with this name. Otherwise,
    # the physical position in the array is used. If specified,
    # only_advance_position_for_valid_timesteps has no effect.
    positions_name: str | None = None
    # Additive offset and multiplicative scale applied to positions before
    # computing RoPE angles: `(positions + position_offset) * position_scale`.
    position_offset: float = 0.0
    position_scale: float = 1.0
    # If true, rotates adjacent even/odd channel pairs (x[..., 0::2],
    # x[..., 1::2]) instead of first/second half splits (x[..., :D//2],
    # x[..., D//2:]).
    interleaved: bool = False
    # An optional name for the layer.
    name: str | None = None

    @override
    def __post_init__(self):
      super().__post_init__()
      if self.only_advance_position_for_valid_timesteps and self.positions_name:
        raise ValueError(
            'only_advance_position_for_valid_timesteps is incompatible with'
            f' {self.positions_name=}.'
        )

    @override
    def make(self) -> 'ApplyRotaryPositionalEncoding':
      return ApplyRotaryPositionalEncoding(self, name=self.name)

  config: Config

  @override
  def setup(self) -> None:
    if (
        self.config.only_advance_position_for_valid_timesteps
        and self.config.positions_name
    ):
      raise ValueError(
          'only_advance_position_for_valid_timesteps is incompatible with'
          f' {self.config.positions_name=}.'
      )

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
    else:
      return {0: (0, 0)}

  @nn.nowrap
  def _check_dtype(self, input_dtype: types.DType):
    if not utils.is_floating(input_dtype):
      raise ValueError(
          f'{type(self).__name__} requires floating point argument.'
      )

  @nn.nowrap
  def _check_shape(self, channel_shape: types.Shape):
    input_shape = (None, None) + channel_shape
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

  @nn.nowrap
  def _check_inputs(self, input_spec: types.ShapeDType) -> None:
    self._check_dtype(input_spec.dtype)
    self._check_shape(input_spec.shape)

  @override
  @nn.nowrap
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
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._check_dtype(input_dtype)
    return input_dtype

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    self._check_inputs(input_spec)

    # State holds the current timestep (batched). If step_positions_name is
    # specified, the layer does not track position internally.
    if self.config.positions_name:
      return ()
    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    return utils.PositionCounterState.initial(
        batch_size, only_advance_for_valid=only_advance_for_valid
    )

  @nn.nowrap
  def _apply_rope(self, x: jax.Array, positions: jax.Array) -> jax.Array:
    axis = (
        self.config.axis + x.ndim if self.config.axis < 0 else self.config.axis
    )
    assert axis > 1
    channel_ndim = x.ndim - 2
    broadcast_shape = [1] * x.ndim
    axis_dim = x.shape[axis]
    broadcast_shape[axis] = axis_dim // 2
    assert axis_dim % 2 == 0

    freq_exponents = 2.0 * jnp.arange(axis_dim // 2) / axis_dim
    timescale = self.config.max_wavelength**freq_exponents

    @utils.maybe_in_at_least_fp32(
        self.config.positions_in_at_least_fp32,
        restore_dtypes=False,
    )
    def apply_position_embeddings(positions):
      if self.config.position_offset != 0:
        positions = positions + float(self.config.position_offset)
      if self.config.position_scale != 1:
        positions = positions * float(self.config.position_scale)
      radians = positions.reshape(
          positions.shape + (1,) * channel_ndim
      ) / timescale.reshape(broadcast_shape)
      sin, cos = jnp.sin(radians), jnp.cos(radians)
      if self.config.interleaved:
        x_pairs = x.reshape(
            x.shape[:axis] + (axis_dim // 2, 2) + x.shape[axis + 1 :]
        )
        x1 = x_pairs[(slice(None),) * (axis + 1) + (0,)]
        x2 = x_pairs[(slice(None),) * (axis + 1) + (1,)]
        return jnp.stack(
            [x1 * cos - x2 * sin, x2 * cos + x1 * sin],
            axis=axis + 1,
            dtype=x.dtype,
        ).reshape(x.shape)
      x1, x2 = jnp.split(x, 2, axis=axis)
      return jnp.concatenate(
          [x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=axis, dtype=x.dtype
      )

    return apply_position_embeddings(positions)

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
    x_time = x.shape[1]

    # Get positions for the batch.
    if self.config.positions_name:
      positions = utils.get_constant_array(
          self,
          constants,
          self.config.positions_name,
          expected_shape=(x.shape[0], x_time),
          unpack_sequence=True,
          allow_broadcastable=True,
      )
    else:
      positions, state = state.advance(x.mask)
    utils.assert_is_compatible_with(positions.shape, [x.shape[0], x_time])

    y = x.apply_values(self._apply_rope, positions)
    return y, state

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    if self.config.positions_name:
      positions = utils.get_constant_array(
          self,
          constants,
          self.config.positions_name,
          expected_shape=x.shape[:2],
          unpack_sequence=True,
          allow_broadcastable=True,
      )
    else:
      only_advance_for_valid = (
          self.config.only_advance_position_for_valid_timesteps
      )
      positions = utils.PositionCounterState.layer_positions(
          x.mask, only_advance_for_valid=only_advance_for_valid
      )
    x = x.apply_values(self._apply_rope, positions)
    return x


class ProvidePositions(combinators.WrapperMixin, types.Emitting):
  """Computes timestep positions once and passes them to the wrapped layer.

  The positions are passed as the `[batch_size, time]` int32 constant
  `positions_name`. Layers inside `child_layer` that read positions from that
  constant (e.g. `ApplyRotaryPositionalEncoding` with `positions_name` set) then
  share one position counter instead of each keeping their own.

  The positions match those `ApplyRotaryPositionalEncoding` computes without
  `positions_name`, for the same `only_advance_position_for_valid_timesteps`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for ProvidePositions."""

    child_layer: types.SequenceLayerConfig
    # The name of the constant to provide the positions as.
    positions_name: str
    # If true, only advances the position for valid timesteps. If false, the
    # position is the physical position in the input.
    only_advance_position_for_valid_timesteps: bool = True
    # An optional name for the layer. Defaults to the name of `child_layer`, so
    # its parameters keep the same path.
    name: str | None = None

    def make(self) -> 'ProvidePositions':
      name = self.name
      if name is None:
        name = getattr(self.child_layer, 'name', None)
      return ProvidePositions(self, name=name)

  config: Config

  def setup(self) -> None:
    self.child_layer = self.config.child_layer.make()
    # Keeps the child layer's parameters at the same path as without wrapping.
    nn.share_scope(self, self.child_layer)

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    child_rf = self.child_layer.receptive_field_per_step
    if not self.config.only_advance_position_for_valid_timesteps:
      return child_rf
    # Positions depend on the number of valid timesteps so far.
    return {
        step: None if rf is None else (-np.inf, rf[1])
        for step, rf in child_rf.items()
    }

  @nn.nowrap
  def _with_positions(
      self, constants: types.Constants | None, positions: jax.Array
  ) -> types.Constants:
    constants = dict(constants or {})
    if self.config.positions_name in constants:
      raise ValueError(
          f'{self}: constant {self.config.positions_name!r} is already set.'
      )
    constants[self.config.positions_name] = positions
    return constants

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    counter = utils.PositionCounterState.initial(
        batch_size,
        only_advance_for_valid=self.config.only_advance_position_for_valid_timesteps,
    )
    child_state = self.child_layer.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )
    return (counter, child_state)

  @nn.nowrap
  def _layer_constants(
      self, x: types.Sequence, constants: types.Constants | None
  ) -> types.Constants:
    positions = utils.PositionCounterState.layer_positions(
        x.mask,
        only_advance_for_valid=self.config.only_advance_position_for_valid_timesteps,
    )
    return self._with_positions(
        constants, jnp.broadcast_to(positions, x.shape[:2])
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
    counter, child_state = state
    positions, counter = counter.advance(x.mask)
    y, child_state = self.child_layer.step(
        x,
        child_state,
        training=training,
        constants=self._with_positions(constants, positions),
    )
    return y, (counter, child_state)

  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    counter, child_state = state
    positions, counter = counter.advance(x.mask)
    y, child_state, emits = self.child_layer.step_with_emits(
        x,
        child_state,
        training=training,
        constants=self._with_positions(constants, positions),
    )
    return y, (counter, child_state), emits

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    return self.child_layer.layer(
        x, training=training, constants=self._layer_constants(x, constants)
    )

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    return self.child_layer.layer_with_emits(
        x, training=training, constants=self._layer_constants(x, constants)
    )


class AddPositionEmbedding(
    types.PreservesType, types.PreservesShape, types.SequenceLayer
):
  """Adds learnable position embeddings to the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for AddPositionEmbedding."""

    # The maximum number of positions to embed.
    max_positions: int
    # Out-of-bounds handling mode, similar to jnp.take.
    # Supported: "fill" (returns fill_value), "clip" (clips to boundary),
    # "wrap" (modular wraparound).
    mode: Literal['fill', 'clip', 'wrap'] = 'fill'
    # Value to use when mode is "fill".
    fill_value: complex = jnp.nan
    # Channel axes over which the position embedding's entries should vary.
    axes: int | tuple[int, ...] | None = None
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # By default, initialize embeddings to have a norm of 1.
    embedding_init: nn.initializers.Initializer = nn.linear.default_embed_init
    # If true, only advances position counter for valid timesteps. If false, the
    # position is determined by the physical length of the inputs.
    only_advance_position_for_valid_timesteps: bool = True
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.max_positions <= 0:
        raise ValueError(f'{self.max_positions=} must be positive.')

    def make(self) -> 'AddPositionEmbedding':
      return AddPositionEmbedding(self, name=self.name)

  config: Config

  @nn.nowrap
  def _check_dtype(self, input_dtype: types.DType):
    if not utils.is_floating(input_dtype):
      raise ValueError(
          f'{type(self).__name__} requires floating point argument.'
      )

  @nn.nowrap
  def _check_inputs(self, input_spec: types.ShapeDType) -> None:
    self._check_dtype(input_spec.dtype)
    utils.match_shape_along_axes(input_spec.shape, axes=self.config.axes)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    utils.match_shape_along_axes(input_shape, axes=self.config.axes)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._check_dtype(input_dtype)
    return input_dtype

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
    else:
      return {0: (0, 0)}

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    self._check_inputs(input_spec)
    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    return utils.PositionCounterState.initial(
        batch_size, only_advance_for_valid=only_advance_for_valid
    )

  def _get_embedding(self, target_shape: tuple[int, ...]) -> jax.Array:
    embedding_shape = (self.config.max_positions,) + target_shape
    embedding_init = utils.shard_initializer(
        self.config.embedding_init,
        self.config.sharding,
    )
    return self.param(
        'embedding',
        embedding_init,
        embedding_shape,
        self.config.param_dtype,
    )

  @nn.compact
  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    target_shape = utils.match_shape_along_axes(
        x.channel_shape, axes=self.config.axes
    )

    embedding = self._get_embedding(target_shape)

    position, state = state.advance(x.mask)

    mode = self.config.mode
    # Clamp invalid timesteps to index 0 so out-of-bounds padded frames do not
    # look up NaN fill_value and produce NaN gradients when masked downstream.
    lookup_position = jnp.where(x.mask, position, 0)
    if mode == 'wrap':
      lookup_position = lookup_position % self.config.max_positions
      mode = 'fill'

    # Look up embedding: shape [batch, time] + target_shape
    pos_embedding = jnp.take(
        embedding,
        lookup_position,
        axis=0,
        mode=mode,
        fill_value=self.config.fill_value,
    )

    pos_embedding = pos_embedding.astype(x.dtype)
    x = x.apply_values(lambda v: v + pos_embedding)
    return x, state

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    target_shape = utils.match_shape_along_axes(
        x.channel_shape, axes=self.config.axes
    )

    embedding = self._get_embedding(target_shape)

    only_advance_for_valid = (
        self.config.only_advance_position_for_valid_timesteps
    )
    position = utils.PositionCounterState.layer_positions(
        x.mask, only_advance_for_valid=only_advance_for_valid
    )

    mode = self.config.mode
    # Clamp invalid timesteps to index 0 so out-of-bounds padded frames do not
    # look up NaN fill_value and produce NaN gradients when masked downstream.
    lookup_position = jnp.where(x.mask, position, 0)
    if mode == 'wrap':
      lookup_position = lookup_position % self.config.max_positions
      mode = 'fill'

    # Look up embedding: shape [batch, time] + target_shape
    pos_embedding = jnp.take(
        embedding,
        lookup_position,
        axis=0,
        mode=mode,
        fill_value=self.config.fill_value,
    )

    pos_embedding = pos_embedding.astype(x.dtype)
    x = x.apply_values(lambda v: v + pos_embedding)
    return x


class ConcatPositionEmbedding(types.PreservesType, types.SequenceLayer):
  """Concatenates learnable position embeddings onto the input channels axis.

  Position embeddings of shape `[batch, time, channels]` are broadcast along
  any outer channel dimensions of the input and concatenated onto the innermost
  channel axis (expanding 2D `[batch, time]` inputs to 3D
  `[batch, time, 1 + channels]`), e.g. for `channels=4`:
    - x: `[b, t]` -> `[b, t, 5]`
    - x: `[b, t, 3]` -> `[b, t, 7]`
    - x: `[b, t, 3, 6]` -> `[b, t, 3, 10]`
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for ConcatPositionEmbedding."""

    # The maximum number of positions to embed.
    max_positions: int
    # Number of position embedding channels to concatenate.
    channels: int
    # Out-of-bounds handling mode, similar to jnp.take.
    # Supported: "fill" (returns fill_value), "clip" (clips to boundary),
    # "wrap" (modular wraparound).
    mode: Literal['fill', 'clip', 'wrap'] = 'fill'
    # Value to use when mode is "fill".
    fill_value: complex = jnp.nan
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # By default, initialize embeddings to have a norm of 1.
    embedding_init: nn.initializers.Initializer = nn.linear.default_embed_init
    # If true, only advances position counter for valid timesteps. If false, the
    # position is determined by the physical length of the inputs.
    only_advance_position_for_valid_timesteps: bool = True
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self) -> None:
      super().__post_init__()
      if self.max_positions <= 0:
        raise ValueError(f'Expected {self.max_positions=} > 0.')
      if self.channels <= 0:
        raise ValueError(f'Expected {self.channels=} > 0.')

    @override
    def make(self) -> 'ConcatPositionEmbedding':
      return ConcatPositionEmbedding(self, name=self.name)

  config: Config

  @override
  def setup(self) -> None:
    embedding_init = utils.shard_initializer(
        self.config.embedding_init,
        self.config.sharding,
    )
    self.embedding = self.param(
        'embedding',
        embedding_init,
        (self.config.max_positions, self.config.channels),
        self.config.param_dtype,
    )

  @nn.nowrap
  def _check_dtype(self, input_dtype: types.DType) -> None:
    if not utils.is_floating(input_dtype):
      raise ValueError(
          f'{type(self).__name__} requires floating point argument.'
      )

  @nn.nowrap
  def _check_inputs(self, input_spec: types.ShapeDType) -> None:
    self._check_dtype(input_spec.dtype)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.only_advance_position_for_valid_timesteps:
      return {0: (-np.inf, 0)}
    else:
      return {0: (0, 0)}

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return utils.sequence_broadcast_combine_output_channel_shape(
        utils.CombinationMode.CONCAT,
        tuple(input_shape),
        (self.config.channels,),
    )

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    self._check_dtype(input_dtype)
    return input_dtype

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    self._check_inputs(input_spec)
    return utils.PositionCounterState.initial(
        batch_size,
        only_advance_for_valid=(
            self.config.only_advance_position_for_valid_timesteps
        ),
    )

  def _concat_position_embedding(
      self, x: types.Sequence, position: jax.Array
  ) -> types.Sequence:
    batch_size, time = x.shape[:2]
    mode = self.config.mode
    if mode == 'wrap':
      position = position % self.config.max_positions
      mode = 'fill'

    embedding: jax.Array = self.embedding
    pos_embedding = jnp.take(
        embedding,
        position,
        axis=0,
        mode=mode,
        fill_value=self.config.fill_value,
    )
    # `position` has shape [1, time] when `only_advance_for_valid=False` in
    # `layer()`, so `pos_embedding` has shape [1 or batch, time, channels];
    # cast to `x.dtype` and broadcast to [batch, time, channels] for `Sequence`.
    pos_embedding = jnp.broadcast_to(
        pos_embedding.astype(x.dtype),
        (batch_size, time, self.config.channels),
    )
    # Broadcast `pos_embedding` across any outer channel dims of `x` (expanding
    # 2D [batch, time] inputs to [batch, time, 1]) and concatenate along the
    # innermost channel axis.
    return utils.sequence_broadcast_concat(
        x, types.Sequence(pos_embedding, x.mask)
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
    self._check_inputs(x.channel_spec)
    position, state = state.advance(x.mask)
    return self._concat_position_embedding(x, position), state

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
    position = utils.PositionCounterState.layer_positions(
        x.mask,
        only_advance_for_valid=(
            self.config.only_advance_position_for_valid_timesteps
        ),
    )
    return self._concat_position_embedding(x, position)
