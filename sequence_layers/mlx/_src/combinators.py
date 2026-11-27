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
"""Combinator sequence layers for MLX."""

from collections.abc import Sequence as TypingSequence
import copy
import dataclasses
import fractions
import math
from typing import override

import mlx.core as mx
from sequence_layers.mlx._src import simple
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import combinators as spec

CombinationMode = utils.CombinationMode

__all__ = (
    # go/keep-sorted start
    'CombinationMode',
    'Parallel',
    'ParallelChannels',
    'Repeat',
    'Residual',
    'Serial',
    'SerialCombinatorMixin',
    'SerialModules',
    # go/keep-sorted end
)


def _copy_constants(
    constants: types.Constants | None,
) -> types.Constants | None:
  if constants is None:
    return None
  return copy.copy(constants)


def _child_emit_key(index: int, child_layer: types.SequenceLayer) -> str:
  return child_layer.name if child_layer.name is not None else f'layers_{index}'


def _check_state_structure(
    combinator: object,
    layers: TypingSequence[types.SequenceLayer],
    state: types.State,
) -> None:
  if len(layers) != len(state):
    raise ValueError(
        f'type(self)={type(combinator)} received unexpected state structure:'
        f' len(self.layers)={len(layers)} != {len(state)=}:'
        f' {state=} [type(l) for l in self.layers]={[type(l) for l in layers]}'
    )


def _check_num_channels(
    channel_shape: types.ShapeLike, num_groups: int
) -> None:
  if not channel_shape or channel_shape[-1] <= 0:
    raise ValueError(
        'Input must be at least 3D with positive channels, got:'
        f' {channel_shape=}.'
    )
  if channel_shape[-1] % num_groups != 0:
    raise ValueError(
        f'Input channels ({channel_shape[-1]}) must be divisible by'
        f' num_groups ({num_groups}).'
    )


class SerialCombinatorMixin(
    spec.SerialCombinatorMixin[types.Sequence, types.ChannelSpec]
):
  """Mixin providing serial execution across `self.layers`."""

  layers: list[types.SequenceLayer]

  @property
  @override
  def supports_step(self) -> bool:
    return all(child_layer.supports_step for child_layer in self.layers)

  @property
  @override
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  @override
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @property
  @override
  def receptive_field(self) -> types.ReceptiveField:
    return utils.reduce_receptive_field_per_step(self.receptive_field_per_step)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return utils.receptive_field_per_step_of_serial_layers(self.layers)

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return utils.serial_input_latency(self.layers, input_latency)

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    return utils.serial_output_latency(self.layers, output_latency)

  @property
  @override
  def block_size(self) -> int:
    return utils.serial_block_size(self.layers)

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return utils.serial_output_ratio(self.layers)

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    curr_spec = input_spec
    states = []
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      states.append(
          child_layer.get_initial_state(
              batch_size, curr_spec, training=training, constants=constants
          )
      )
      curr_spec = child_layer.get_output_spec(curr_spec, constants=constants)
    return tuple(states)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    constants = _copy_constants(constants)
    dtype = input_dtype
    for child_layer in self.layers:
      dtype = child_layer.get_output_dtype(dtype, constants=constants)
    return dtype

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    shape = tuple(input_shape)
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      shape = child_layer.get_output_shape(shape, constants=constants)
    return shape

  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    constants = _copy_constants(constants)
    _check_state_structure(self, self.layers, state)
    new_state = []
    for child_layer, state_i in zip(self.layers, state, strict=True):
      x, state_i = child_layer.step(
          x, state_i, training=training, constants=constants
      )
      new_state.append(state_i)
    return x, tuple(new_state)

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      x = child_layer.layer(x, training=training, constants=constants)
    return x

  @override
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    new_state = []
    emits: dict[str, types.Emits] = {}
    constants = _copy_constants(constants)
    _check_state_structure(self, self.layers, state)
    for i, (child_layer, state_i) in enumerate(
        zip(self.layers, state, strict=True)
    ):
      x, state_i, emits_i = child_layer.step_with_emits(
          x, state_i, training=training, constants=constants
      )
      new_state.append(state_i)
      utils.insert_with_unique_key(
          emits, _child_emit_key(i, child_layer), emits_i
      )
    return x, tuple(new_state), emits

  @override
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    emits: dict[str, types.Emits] = {}
    constants = _copy_constants(constants)
    for i, child_layer in enumerate(self.layers):
      x, emits_i = child_layer.layer_with_emits(
          x, training=training, constants=constants
      )
      utils.insert_with_unique_key(
          emits, _child_emit_key(i, child_layer), emits_i
      )
    return x, emits


class Serial(
    SerialCombinatorMixin,
    types.Emitting,
    spec.Serial[types.Sequence, types.ChannelSpec],
):
  """Processes child `SequenceLayer`s serially."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Serial.Config):
    """Configuration for Serial."""

    layers: TypingSequence[types.SequenceLayerConfig]
    name: str | None = None

    @override
    def make(self) -> 'Serial':
      return Serial(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.layers = [c.make() for c in config.layers]


class SerialModules(
    SerialCombinatorMixin,
    types.Emitting,
    spec.SerialModules[types.Sequence, types.ChannelSpec],
):
  """A serial combinator wrapping pre-constructed `SequenceLayer` instances."""

  _module_name: str | None

  def __init__(
      self,
      layers: TypingSequence[types.SequenceLayer],
      *,
      name: str | None = None,
  ):
    super().__init__()
    self.layers = list(layers)
    self._module_name = name

  @property
  @override
  def name(self) -> str | None:
    return self._module_name


class Parallel(
    types.Emitting,
    spec.Parallel[types.Sequence, types.ChannelSpec],
):
  """Applies child layers in parallel and combines their outputs."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Parallel.Config):
    """Configuration for Parallel."""

    layers: TypingSequence[types.SequenceLayerConfig]
    # How branch outputs are broadcast and combined across channels.
    combination: utils.CombinationMode = utils.CombinationMode.STACK
    name: str | None = None

    @override
    def make(self) -> 'Parallel':
      return Parallel(self)

  config: Config
  layers: list[types.SequenceLayer]
  _output_ratio: fractions.Fraction

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.layers = [c.make() for c in config.layers]

    if not self.layers:
      self._output_ratio = fractions.Fraction(1)
      return

    first, *rest = self.layers
    self._output_ratio = first.output_ratio
    for child_layer in rest:
      if child_layer.output_ratio != self._output_ratio:
        raise ValueError(
            'Output ratios must be equal for all layers:'
            f' {self._output_ratio} != {child_layer.output_ratio} for'
            f' {child_layer}'
        )

    input_latency = first.input_latency
    for child_layer in rest:
      if (child_input_latency := child_layer.input_latency) != input_latency:
        raise ValueError(
            f'{self.name}: Parallel layers must have the same'
            f' input latency. Child layer {child_layer.name} has'
            f' input_latency={child_input_latency} which is not equal to the'
            " first layer's input latency"
            f' ({input_latency=}). ({self.layers=}'
        )

  @property
  @override
  def supports_step(self) -> bool:
    return all(child_layer.supports_step for child_layer in self.layers)

  @property
  @override
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  @override
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if not self.layers:
      return {0: (0, 0)}
    return utils.aggregate_layers_receptive_field_per_steps(self.layers)

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    if not self.layers:
      return input_latency
    child_latencies = [
        layer.get_accumulated_input_latency(input_latency)
        for layer in self.layers
    ]
    if len(set(child_latencies)) > 1:
      raise ValueError(
          f'{self.name}: Parallel layers must have the same accumulated input'
          f' latency. Got: {child_latencies} for {input_latency=}.'
      )
    return child_latencies[0]

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    if not self.layers:
      return output_latency
    child_latencies = [
        layer.get_accumulated_output_latency(output_latency)
        for layer in self.layers
    ]
    if len(set(child_latencies)) > 1:
      raise ValueError(
          f'{self.name}: Parallel layers must have the same accumulated output'
          f' latency. Got: {child_latencies} for {output_latency=}.'
      )
    return child_latencies[0]

  @property
  @override
  def block_size(self) -> int:
    return math.lcm(*(child_layer.block_size for child_layer in self.layers))

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return self._output_ratio

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    states = []
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      states.append(
          child_layer.get_initial_state(
              batch_size, input_spec, training=training, constants=constants
          )
      )
    return tuple(states)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    if not self.layers:
      return tuple(input_shape)
    constants = _copy_constants(constants)
    output_shapes = [
        child_layer.get_output_shape(input_shape, constants=constants)
        for child_layer in self.layers
    ]
    return utils.sequence_broadcast_combine_output_channel_shape(
        self.config.combination, *output_shapes
    )

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    if not self.layers:
      return input_dtype
    constants = _copy_constants(constants)
    dtype = self.layers[0].get_output_dtype(input_dtype, constants=constants)
    for child_layer in self.layers[1:]:
      dtype = mx.result_type(
          dtype,
          child_layer.get_output_dtype(input_dtype, constants=constants),
      )
    return dtype

  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    constants = _copy_constants(constants)
    _check_state_structure(self, self.layers, state)
    if not self.layers:
      return x, state
    ys = []
    new_state = []
    for child_layer, layer_state in zip(self.layers, state, strict=True):
      y, layer_state = child_layer.step(
          x, layer_state, training=training, constants=constants
      )
      ys.append(y)
      new_state.append(layer_state)
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, tuple(new_state)

  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    constants = _copy_constants(constants)
    if not self.layers:
      return x
    ys = [
        child_layer.layer(x, training=training, constants=constants)
        for child_layer in self.layers
    ]
    return utils.sequence_broadcast_combine(self.config.combination, *ys)

  @override
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    new_state = []
    emits: dict[str, types.Emits] = {}
    constants = _copy_constants(constants)
    _check_state_structure(self, self.layers, state)
    if not self.layers:
      return x, state, emits

    ys = []
    for i, (child_layer, layer_state) in enumerate(
        zip(self.layers, state, strict=True)
    ):
      y, layer_state, layer_emits = child_layer.step_with_emits(
          x, layer_state, training=training, constants=constants
      )
      ys.append(y)
      new_state.append(layer_state)
      utils.insert_with_unique_key(
          emits, _child_emit_key(i, child_layer), layer_emits
      )
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, tuple(new_state), emits

  @override
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    emits: dict[str, types.Emits] = {}
    constants = _copy_constants(constants)
    if not self.layers:
      return x, emits

    ys = []
    for i, child_layer in enumerate(self.layers):
      y, layer_emits = child_layer.layer_with_emits(
          x, training=training, constants=constants
      )
      ys.append(y)
      utils.insert_with_unique_key(
          emits, _child_emit_key(i, child_layer), layer_emits
      )
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, emits


class ParallelChannels(
    types.SequenceLayer,
    spec.ParallelChannels[types.Sequence, types.ChannelSpec],
):
  """Applies a shared-parameter layer across `num_groups` channel splits."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.ParallelChannels.Config):
    """Configuration for ParallelChannels."""

    child_layer: types.SequenceLayerConfig
    # Number of equal groups to split the final channel dimension into.
    num_groups: int
    # How group outputs are broadcast and combined across channels.
    combination: utils.CombinationMode = utils.CombinationMode.STACK
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.num_groups <= 0:
        raise ValueError(
            f'Expected positive integer `num_groups`, got {self.num_groups=}.'
        )

    @override
    def make(self) -> 'ParallelChannels':
      return ParallelChannels(self)

  config: Config
  child_layer: types.SequenceLayer

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.child_layer = config.child_layer.make()

  @property
  @override
  def supports_step(self) -> bool:
    return self.child_layer.supports_step

  @property
  @override
  def input_latency(self) -> int:
    return self.child_layer.input_latency

  @property
  @override
  def output_latency(self) -> int:
    return self.child_layer.output_latency

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return self.child_layer.receptive_field_per_step

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return self.child_layer.get_accumulated_input_latency(input_latency)

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    return self.child_layer.get_accumulated_output_latency(output_latency)

  @property
  @override
  def block_size(self) -> int:
    return self.child_layer.block_size

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return self.child_layer.output_ratio

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self.child_layer.get_output_dtype(input_dtype, constants=constants)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    constants = _copy_constants(constants)
    shape_list = list(input_shape)
    _check_num_channels(shape_list, self.config.num_groups)
    shape_list[-1] //= self.config.num_groups
    result_shape = self.child_layer.get_output_shape(
        tuple(shape_list), constants=constants
    )
    output_shapes = (result_shape,) * self.config.num_groups
    return utils.sequence_broadcast_combine_output_channel_shape(
        self.config.combination, *output_shapes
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
    constants = _copy_constants(constants)
    ys = [
        self.child_layer.layer(x_i, training=training, constants=constants)
        for x_i in utils.sequence_split(x, self.config.num_groups, axis=-1)
    ]
    return utils.sequence_broadcast_combine(self.config.combination, *ys)

  @override
  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    ys = []
    emits = []
    constants = _copy_constants(constants)
    for x_i in utils.sequence_split(x, self.config.num_groups, axis=-1):
      y_i, emits_i = self.child_layer.layer_with_emits(
          x_i, training=training, constants=constants
      )
      ys.append(y_i)
      emits.append(emits_i)
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, tuple(emits)

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    _check_num_channels(input_spec.shape, self.config.num_groups)
    constants = _copy_constants(constants)
    group_shape = list(input_spec.shape)
    group_shape[-1] //= self.config.num_groups
    group_spec = types.ChannelSpec(
        shape=tuple(group_shape),
        dtype=input_spec.dtype,
    )
    state = self.child_layer.get_initial_state(
        batch_size, group_spec, training=training, constants=constants
    )
    return (state,) * self.config.num_groups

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
    xs = utils.sequence_split(x, self.config.num_groups, axis=-1)
    ys = []
    states = []
    constants = _copy_constants(constants)
    for x_i, state_i in zip(xs, state, strict=True):
      y_i, state_i = self.child_layer.step(
          x_i, state_i, training=training, constants=constants
      )
      ys.append(y_i)
      states.append(state_i)
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, tuple(states)

  @override
  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    xs = utils.sequence_split(x, self.config.num_groups, axis=-1)
    ys = []
    states = []
    emits = []
    constants = _copy_constants(constants)
    for x_i, state_i in zip(xs, state, strict=True):
      y_i, state_i, emits_i = self.child_layer.step_with_emits(
          x_i, state_i, training=training, constants=constants
      )
      ys.append(y_i)
      states.append(state_i)
      emits.append(emits_i)
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, tuple(states), tuple(emits)


class Residual(
    SerialCombinatorMixin,
    types.Emitting,
    spec.Residual[types.Sequence, types.ChannelSpec],
):
  """A residual wrapper computing `residual_function(body(x), shortcut(x))`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Residual.Config):
    """Configuration for Residual."""

    layers: TypingSequence[types.SequenceLayerConfig]
    # Shortcut branch layer configs; defaults to Identity when None.
    shortcut_layers: TypingSequence[types.SequenceLayerConfig] | None = None
    name: str | None = None

    @override
    def make(self) -> 'Residual':
      return Residual(self)

  config: Config
  shortcut_layer: types.SequenceLayer

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.layers = [c.make() for c in config.layers]
    if config.shortcut_layers is None:
      self.shortcut_layer = simple.Identity.Config().make()
    else:
      self.shortcut_layer = Serial.Config(layers=config.shortcut_layers).make()

    if self.shortcut_layer.output_ratio != super().output_ratio:
      raise ValueError(
          'Residual layers and shortcut_layers must have the same output '
          f'ratio {super().output_ratio} != '
          f'{self.shortcut_layer.output_ratio}.'
      )
    if self.shortcut_layer.input_latency != super().input_latency:
      raise ValueError(
          f'{self.name}: Residual layers and shortcut_layers must have the same'
          f' input latency {super().input_latency} !='
          f' {self.shortcut_layer.input_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )

  @property
  @override
  def supports_step(self) -> bool:
    return super().supports_step and self.shortcut_layer.supports_step

  @property
  @override
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  @override
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    layers_rf_per_step = super().receptive_field_per_step
    shortcut_rf_per_step = self.shortcut_layer.receptive_field_per_step
    layers_output_ratio = super().output_ratio
    shortcut_output_ratio = self.shortcut_layer.output_ratio
    types.validate_receptive_field_per_step(layers_rf_per_step)
    types.validate_receptive_field_per_step(shortcut_rf_per_step)
    steps = range(math.lcm(len(layers_rf_per_step), len(shortcut_rf_per_step)))
    rf_per_step: dict[int, types.ReceptiveField] = {}
    for step in steps:
      rf_abs = utils.receptive_field_union(
          utils.receptive_field_at(
              layers_rf_per_step, layers_output_ratio, step
          ),
          utils.receptive_field_at(
              shortcut_rf_per_step, shortcut_output_ratio, step
          ),
      )
      if rf_abs is not None:
        offset = step // layers_output_ratio
        rf_per_step[step] = (rf_abs[0] - offset, rf_abs[1] - offset)
      else:
        rf_per_step[step] = None
    types.validate_receptive_field_per_step(rf_per_step)
    return rf_per_step

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    latency = super().get_accumulated_input_latency(input_latency)
    shortcut_latency = self.shortcut_layer.get_accumulated_input_latency(
        input_latency
    )
    if latency != shortcut_latency:
      raise ValueError(
          'Residual layers and shortcut_layers must have the same input'
          f' latency {latency} != {shortcut_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )
    return latency

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    latency = super().get_accumulated_output_latency(output_latency)
    shortcut_latency = self.shortcut_layer.get_accumulated_output_latency(
        output_latency
    )
    if latency != shortcut_latency:
      raise ValueError(
          'Residual layers and shortcut_layers must have the same output'
          f' latency {latency} != {shortcut_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )
    return latency

  @property
  @override
  def block_size(self) -> int:
    return math.lcm(super().block_size, self.shortcut_layer.block_size)

  def _validate(
      self,
      x_spec: types.ChannelSpec,
      constants: types.Constants | None = None,
  ) -> None:
    layer_shape = super().get_output_shape(x_spec.shape, constants=constants)
    shortcut_shape = self.shortcut_layer.get_output_shape(
        x_spec.shape, constants=constants
    )
    if layer_shape != shortcut_shape:
      raise ValueError(
          f'{self.name}: Residual connection must have same output shape: '
          f'layer: {layer_shape} shortcut: {shortcut_shape}'
      )

  @override
  def residual_function(
      self, y_body: types.Sequence, y_shortcut: types.Sequence
  ) -> types.Sequence:
    y_values = y_body.values + y_shortcut.values
    y_mask = utils.combine_mask(y_body.mask, y_shortcut.mask)
    return types.Sequence(y_values, y_mask)

  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    self._validate(x.channel_spec, constants)
    body_state, shortcut_state = state
    constants = _copy_constants(constants)
    y_body, body_state = super().step(
        x, body_state, training=training, constants=constants
    )
    y_shortcut, shortcut_state = self.shortcut_layer.step(
        x, shortcut_state, training=training, constants=constants
    )
    y = self.residual_function(y_body, y_shortcut)
    return y, (body_state, shortcut_state)

  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._validate(x.channel_spec, constants)
    constants = _copy_constants(constants)
    y_body = super().layer(x, training=training, constants=constants)
    y_shortcut = self.shortcut_layer.layer(
        x, training=training, constants=constants
    )
    return self.residual_function(y_body, y_shortcut)

  @override
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    self._validate(x.channel_spec, constants)
    body_state, shortcut_state = state
    constants = _copy_constants(constants)
    y_body, body_state, body_emits = super().step_with_emits(
        x, body_state, training=training, constants=constants
    )
    y_shortcut, shortcut_state, shortcut_emits = (
        self.shortcut_layer.step_with_emits(
            x, shortcut_state, training=training, constants=constants
        )
    )
    y = self.residual_function(y_body, y_shortcut)
    return y, (body_state, shortcut_state), (body_emits, shortcut_emits)

  @override
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    self._validate(x.channel_spec, constants)
    constants = _copy_constants(constants)
    y_body, body_emits = super().layer_with_emits(
        x, training=training, constants=constants
    )
    y_shortcut, shortcut_emits = self.shortcut_layer.layer_with_emits(
        x, training=training, constants=constants
    )
    y = self.residual_function(y_body, y_shortcut)
    return y, (body_emits, shortcut_emits)

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    constants = _copy_constants(constants)
    body_state = super().get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )
    shortcut_state = self.shortcut_layer.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )
    return body_state, shortcut_state

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    constants = _copy_constants(constants)
    layer_dtype = super().get_output_dtype(input_dtype, constants=constants)
    shortcut_dtype = self.shortcut_layer.get_output_dtype(
        input_dtype, constants=constants
    )
    return mx.result_type(layer_dtype, shortcut_dtype)


class Repeat(
    types.Emitting,
    spec.Repeat[types.Sequence, types.ChannelSpec],
):
  """Repeats a `SequenceLayer` `num_repeats` times sequentially."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Repeat.Config):
    """Configuration for Repeat."""

    layer: types.SequenceLayerConfig
    num_repeats: int
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.num_repeats <= 0:
        raise ValueError(f'Expected {self.num_repeats=} > 0.')

    @override
    def make(self) -> 'Repeat':
      return Repeat(self)

  config: Config
  layers: list[types.SequenceLayer]

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.layers = [config.layer.make() for _ in range(config.num_repeats)]

  @property
  @override
  def supports_step(self) -> bool:
    return self.layers[0].supports_step

  @property
  @override
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  @override
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    child_rf = self.layers[0].receptive_field_per_step
    child_ratio = self.layers[0].output_ratio
    overall_rf = child_rf
    accumulated_ratio = child_ratio
    for _ in range(self.config.num_repeats - 1):
      overall_rf = utils.propagate_receptive_field_to_prev_layer(
          overall_rf,
          child_rf,
          child_ratio,
          accumulated_ratio,
      )
      accumulated_ratio *= child_ratio
    return overall_rf

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return utils.serial_input_latency(self.layers, input_latency)

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    return utils.serial_output_latency(self.layers, output_latency)

  @property
  @override
  def block_size(self) -> int:
    return utils.serial_block_size(self.layers)

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return self.layers[0].output_ratio ** self.config.num_repeats

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return input_dtype

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    return tuple(input_shape)

  def _validate(self) -> None:
    child_output_ratio = self.layers[0].output_ratio
    if child_output_ratio != 1:
      raise ValueError(
          f'Repeat layer must have output ratio of 1: {child_output_ratio=}.'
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
    self._validate()
    constants = _copy_constants(constants)
    states = []
    for child_layer in self.layers:
      states.append(
          child_layer.get_initial_state(
              batch_size, input_spec, training=training, constants=constants
          )
      )
    return tuple(states)

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._validate()
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      x = child_layer.layer(x, training=training, constants=constants)
    return x

  @override
  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    self._validate()
    constants = _copy_constants(constants)
    emits = []
    for child_layer in self.layers:
      x, e = child_layer.layer_with_emits(
          x, training=training, constants=constants
      )
      emits.append(e)
    return x, tuple(emits)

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
    self._validate()
    constants = _copy_constants(constants)
    _check_state_structure(self, self.layers, state)
    new_state = []
    for child_layer, s in zip(self.layers, state, strict=True):
      x, s = child_layer.step(x, s, training=training, constants=constants)
      new_state.append(s)
    return x, tuple(new_state)

  @override
  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    self._validate()
    constants = _copy_constants(constants)
    _check_state_structure(self, self.layers, state)
    new_state = []
    emits = []
    for child_layer, s in zip(self.layers, state, strict=True):
      x, s, e = child_layer.step_with_emits(
          x, s, training=training, constants=constants
      )
      new_state.append(s)
      emits.append(e)
    return x, tuple(new_state), tuple(emits)
