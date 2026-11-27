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
"""Combinators."""

import copy
import dataclasses
import fractions
import functools
import math
import typing
from typing import Callable, Sequence as TypingSequence, TypeVar, override

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import meta
from sequence_layers.jax import normalization
from sequence_layers.jax import simple
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import combinators as spec

CombinationMode = utils.CombinationMode

__all__ = (
    # go/keep-sorted start
    'Bidirectional',
    'Blockwise',
    'CheckpointGradient',
    'CombinationMode',
    'HyperConnection',
    'Parallel',
    'ParallelChannels',
    'Repeat',
    'Residual',
    'Serial',
    'SerialCombinatorMixin',
    'SerialModules',
    'Skip',
    'WrapperMixin',
    # go/keep-sorted end
)


T = TypeVar('T')
SequenceLayerConfigOrList = (
    types.SequenceLayerConfig | TypingSequence[types.SequenceLayerConfig]
)


def _wrap_layers(layers: SequenceLayerConfigOrList) -> types.SequenceLayer:
  if isinstance(layers, types.SequenceLayerConfig):
    return layers.make()
  else:
    return Serial.Config(layers=tuple(layers)).make()


def _copy_constants(
    constants: types.Constants | None,
) -> types.Constants | None:
  if constants is None:
    return None
  return copy.copy(constants)


class WrapperMixin:
  """A wrapper mixin where the wrapped layer properties are unchanged.

  Used for layers that modify the wrapped layer's behavior in a way that does
  not change any of the layer properties or utility functions.
  """

  child_layer: types.SequenceLayer

  @property
  def supports_step(self) -> bool:
    return self.child_layer.supports_step

  @property
  def input_latency(self) -> int:
    return self.child_layer.input_latency

  @property
  def output_latency(self) -> int:
    return self.child_layer.output_latency

  @functools.cached_property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return self.child_layer.receptive_field_per_step

  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return self.child_layer.get_accumulated_input_latency(input_latency)

  def get_accumulated_output_latency(self, output_latency: int) -> int:
    return self.child_layer.get_accumulated_output_latency(output_latency)

  @property
  def block_size(self) -> int:
    return self.child_layer.block_size

  @property
  def output_ratio(self) -> fractions.Fraction:
    return self.child_layer.output_ratio

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self.child_layer.get_output_dtype(input_dtype, constants=constants)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    return self.child_layer.get_output_shape(input_shape, constants=constants)

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    return self.child_layer.layer(x, training=training, constants=constants)

  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    return self.child_layer.layer_with_emits(
        x, training=training, constants=constants
    )

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    return self.child_layer.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )

  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    return self.child_layer.step(
        x, state, training=training, constants=constants
    )

  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    return self.child_layer.step_with_emits(
        x, state, training=training, constants=constants
    )


class SerialCombinatorMixin(
    spec.SerialCombinatorMixin[types.Sequence, types.ChannelSpec]
):
  """Mixin for Serial logic."""

  layers: tuple[types.SequenceLayer, ...]
  # Provided by nn.Module.path.
  path: tuple[str, ...]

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

  @functools.cached_property
  @override
  def receptive_field(self) -> types.ReceptiveField:
    """Returns the receptive field of the serial combinator."""
    return utils.reduce_receptive_field_per_step(self.receptive_field_per_step)

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    """Returns the range of the receptive field of this layer per step."""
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
    """The block size of the layer."""
    return utils.serial_block_size(self.layers)

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return utils.serial_output_ratio(self.layers)

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    """Returns initial state for the layer."""
    cur_spec = input_spec
    states = []
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      states.append(
          child_layer.get_initial_state(
              batch_size, cur_spec, training=training, constants=constants
          )
      )
      cur_spec = child_layer.get_output_spec(cur_spec, constants=constants)
    return tuple(states)

  @override
  @nn.nowrap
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
  @nn.nowrap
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

  @override
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    """Applies the layer to a block of inputs."""
    new_state = []
    emits = {}
    constants = _copy_constants(constants)
    if len(self.layers) != len(state):
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' {len(self.layers)=} != {len(state)=}:'
          f' {state=} {[type(l) for l in self.layers]=}'
      )

    for child_layer, state_i in zip(self.layers, state):
      x, state_i, emits_i = child_layer.step_with_emits(
          x, state_i, training=training, constants=constants
      )
      new_state.append(state_i)
      assert child_layer.name is not None
      utils.insert_with_unique_key(emits, child_layer.name, emits_i)
    return x, tuple(new_state), emits

  @override
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    """Applies the layer to the input sequence."""
    emits = {}
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      x, emits_i = child_layer.layer_with_emits(
          x, training=training, constants=constants
      )
      assert child_layer.name is not None
      utils.insert_with_unique_key(emits, child_layer.name, emits_i)
    return x, emits

  @nn.nowrap
  def _step_without_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    """Applies the layer to a block of inputs without computing emits."""
    new_state = []
    constants = _copy_constants(constants)
    if not isinstance(state, tuple) or len(self.layers) != len(state):
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' {len(self.layers)=} !='
          f' {len(state) if isinstance(state, tuple) else state}: {state=}'
          f' {[type(l) for l in self.layers]=}'
      )

    for child_layer, state_i in zip(self.layers, state):
      x, state_i = child_layer.step(
          x, state_i, training=training, constants=constants
      )
      new_state.append(state_i)
    return x, tuple(new_state)

  @nn.nowrap
  def _layer_without_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    """Applies the layer to the input sequence without computing emits."""
    constants = _copy_constants(constants)
    for child_layer in self.layers:
      x = child_layer.layer(x, training=training, constants=constants)
    return x


class Serial(
    SerialCombinatorMixin,
    types.Emitting,
    spec.Serial[types.Sequence, types.ChannelSpec],
):
  """A combinator that processes SequenceLayers serially."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Serial.Config):
    """Configuration for Serial."""

    layers: TypingSequence[types.SequenceLayerConfig]
    # If true, a list of boolean values for each layer in `layers` indicating
    # whether to share this Serial's Flax parameter scope with that layer. This
    # is useful to avoid representing the Serial layer in the parameter tree. If
    # child layers have conflicting parameter names, a flax.errors.NameInUsError
    # is thrown. No parameter sharing will occur.
    share_scope: bool | TypingSequence[bool] = False
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'Serial':
      return Serial(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.layers = tuple(l.make() for l in self.config.layers)

    if self.config.share_scope:
      utils.setup_shared_scope(self, self.layers, self.config.share_scope)


class SerialModules(
    SerialCombinatorMixin,
    types.Emitting,
    spec.SerialModules[types.Sequence, types.ChannelSpec],
):
  """A Serial combinator that processes pre-existing SequenceLayers serially.

  Passing pre-constructed modules into another nn.Module can have unintended
  effects with respect to variable trees. The intended use of SerialModules is
  to create a Serial from pre-constructed SequenceLayers when those modules are
  parented to another nn.Module. For example:

  class MyModule(nn.Module):
    class Config:
      def make(self) -> 'MyModule':
        return MyModule(self)

    config: Config

    def setup(self) -> None:
      self.encoder = self.config.encoder.make()
      self.decoder = self.config.decoder.make()

      # Sampler is a SequenceLayer that runs encoder and decoder.get_sampler()
      # but does not own encoder or decoder.
      self.sampler = sl.SerialModules(
        [self.encoder, self.decoder.get_sampler()])

    def get_sampler(self) -> sl.SequenceLayer:
      return self.sampler
  """

  layers: tuple[types.SequenceLayer, ...]


class Parallel(
    types.Emitting,
    spec.Parallel[types.Sequence, types.ChannelSpec],
):
  """Applies a sequence of layers in parallel.

  Outputs are broadcasted and combined together.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Parallel.Config):
    """Config for Parallel."""

    layers: TypingSequence[types.SequenceLayerConfig]
    combination: utils.CombinationMode = utils.CombinationMode.STACK
    # If true, a list of boolean values for each layer in `layers` indicating
    # whether to share this Serial's Flax parameter scope with that layer. This
    # is useful to avoid representing the Serial layer in the parameter tree. If
    # child layers have conflicting parameter names, a flax.errors.NameInUsError
    # is thrown. No parameter sharing will occur.
    share_scope: bool | TypingSequence[bool] = False
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'Parallel':
      return Parallel(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.layers = tuple(l.make() for l in self.config.layers)

    if self.config.share_scope:
      utils.setup_shared_scope(self, self.layers, self.config.share_scope)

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

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if not self.layers:
      return {0: (0, 0)}
    return utils.aggregate_layers_receptive_field_per_steps(self.layers)

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    """Latency of a parallel is the same for all layers."""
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
    """Latency of a parallel is the same for all layers."""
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
    block_size = 1
    for child_layer in self.layers:
      block_size = np.lcm(block_size, child_layer.block_size)
    return int(block_size)

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return self._output_ratio

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    """Returns initial state for the layer."""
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
  @nn.nowrap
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
  @nn.nowrap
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
      # TODO(rryan): We should probably disallow automatic type promotion
      # between integer and float types, since this is usually a sign of a bug.
      dtype = jnp.result_type(
          dtype, child_layer.get_output_dtype(input_dtype, constants=constants)
      )
    return dtype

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
    emits = {}
    constants = _copy_constants(constants)
    if len(self.layers) != len(state):
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' {len(self.layers)=} != {len(state)=}:'
          f' {state=} {[type(l) for l in self.layers]=}'
      )
    if not self.layers:
      return x, state, emits

    ys = []
    for child_layer, layer_state in zip(self.layers, state):
      y, layer_state, layer_emits = child_layer.step_with_emits(
          x, layer_state, training=training, constants=constants
      )
      ys.append(y)
      new_state.append(layer_state)
      assert child_layer.name is not None
      utils.insert_with_unique_key(emits, child_layer.name, layer_emits)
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
    emits = {}
    constants = _copy_constants(constants)

    if not self.layers:
      return x, emits

    ys = []
    for child_layer in self.layers:
      y, layer_emits = child_layer.layer_with_emits(
          x, training=training, constants=constants
      )
      ys.append(y)
      assert child_layer.name is not None
      utils.insert_with_unique_key(emits, child_layer.name, layer_emits)
    y = utils.sequence_broadcast_combine(self.config.combination, *ys)
    return y, emits


class ParallelChannels(
    WrapperMixin,
    types.SequenceLayer,
    spec.ParallelChannels[types.Sequence, types.ChannelSpec],
):
  """Applies a layer with shared parameters to groups of input channels.

  The input sequence is split on its final channels dimension into num_groups
  separate sequences and processed with the child layer. Unlike sl.Parallel,
  parameters for the child layer are shared across all parallel invocations.

  This is like a grouped convolution, but works with an arbitrary SequenceLayer.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.ParallelChannels.Config):
    """Config for ParallelChannels."""

    child_layer: types.SequenceLayerConfig
    num_groups: int
    combination: utils.CombinationMode = utils.CombinationMode.STACK
    # An optional name for the layer.
    name: str | None = None

    @override
    def __post_init__(self):
      super().__post_init__()
      if self.num_groups <= 0:
        raise ValueError(
            f'Expected positive integer `num_groups`, got {self.num_groups=}.'
        )

    @override
    def make(self) -> types.SequenceLayer:
      return ParallelChannels(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.child_layer = self.config.child_layer.make()
    nn.share_scope(self, self.child_layer)

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    constants = _copy_constants(constants)
    input_shape = list(input_shape)
    if not input_shape or input_shape[-1] <= 0:
      raise ValueError(
          'Input must be at least 3D with positive channels, got:'
          f' {input_shape=}.'
      )
    if input_shape[-1] % self.config.num_groups != 0:
      raise ValueError(
          f'Input channels ({input_shape[-1]}) must be divisible by'
          f' num_groups ({self.config.num_groups}).'
      )
    input_shape[-1] //= self.config.num_groups
    result_shape = self.child_layer.get_output_shape(
        input_shape, constants=constants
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
    ys, emits = [], []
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
    if not input_spec.shape or input_spec.shape[-1] <= 0:
      raise ValueError(
          'Input must be at least 3D with positive channels, got:'
          f' {input_spec.shape=}.'
      )
    if input_spec.shape[-1] % self.config.num_groups != 0:
      raise ValueError(
          f'Input channels ({input_spec.shape[-1]}) must be divisible by'
          f' num_groups ({self.config.num_groups}).'
      )
    constants = _copy_constants(constants)
    input_shape = list(input_spec.shape)
    input_shape[-1] //= self.config.num_groups
    input_spec = types.ChannelSpec(
        shape=tuple(input_shape),
        dtype=input_spec.dtype,
    )
    state = self.child_layer.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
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
  """A residual wrapper around l that computes `y = l(x) + shortcut(x)`.

  If shortcut is not provided, it defaults to an identity or a linear projection
  to match the output shape of l(x).

  Subclasses may override the combination logic via `residual_function`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Residual.Config):
    """Config for Residual."""

    layers: TypingSequence[types.SequenceLayerConfig]
    shortcut_layers: TypingSequence[types.SequenceLayerConfig] | None = None
    # If true, a list of boolean values for each layer in `layers` indicating
    # whether to share this Residual's Flax parameter scope with that layer.
    # This is useful to avoid representing the Residual layer in the parameter
    # tree. If child layers have conflicting parameter names, a
    # flax.errors.NameInUsError is thrown. No parameter sharing will occur.
    share_scope: bool | TypingSequence[bool] = False
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'Residual':
      return Residual(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.layers = tuple(l.make() for l in self.config.layers)
    if self.config.share_scope:
      utils.setup_shared_scope(self, self.layers, self.config.share_scope)

    if self.config.shortcut_layers is None:
      self.shortcut_layer = simple.Identity()
    else:
      self.shortcut_layer = _wrap_layers(self.config.shortcut_layers)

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

  @functools.cached_property
  @override
  def receptive_field(self) -> types.ReceptiveField:
    return utils.reduce_receptive_field_per_step(self.receptive_field_per_step)

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    layers_rf_per_step = super().receptive_field_per_step
    shortcut_rf_per_step = self.shortcut_layer.receptive_field_per_step
    layers_output_ratio = super().output_ratio
    shortcut_output_ratio = self.shortcut_layer.output_ratio
    types.validate_receptive_field_per_step(layers_rf_per_step)
    types.validate_receptive_field_per_step(shortcut_rf_per_step)
    steps = range(math.lcm(len(layers_rf_per_step), len(shortcut_rf_per_step)))
    rf_per_step = {}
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
    if self.shortcut_layer:
      return int(np.lcm(super().block_size, self.shortcut_layer.block_size))
    return super().block_size

  @nn.nowrap
  def _validate(
      self,
      x_spec: types.ShapeDType,
      constants: types.Constants | None = None,
  ):
    layer_shape = super().get_output_shape(x_spec.shape, constants=constants)
    shortcut_shape = self.shortcut_layer.get_output_shape(
        x_spec.shape, constants=constants
    )
    # TODO(rryan): Support broadcastable shapes.
    if layer_shape != shortcut_shape:
      raise ValueError(
          f'{self.name}: Residual connection must have same output shape: '
          f'layer: {layer_shape} shortcut: {shortcut_shape}'
      )

    layer_dtype = super().get_output_dtype(x_spec.dtype, constants=constants)
    shortcut_dtype = self.shortcut_layer.get_output_dtype(
        x_spec.dtype, constants=constants
    )
    # Make sure we can compute a result dtype.
    jnp.result_type(layer_dtype, shortcut_dtype)

  @override
  def residual_function(
      self, y_body: types.Sequence, y_shortcut: types.Sequence
  ) -> types.Sequence:
    """Combines the body and shortcut layer outputs."""
    y_values = y_body.values + y_shortcut.values
    y_mask = utils.combine_mask(y_body.mask, y_shortcut.mask)

    # Assume unmasked since masking is only preserved when both sequences are
    # masked and the body and shortcut masks are equal.
    return types.Sequence(y_values, y_mask)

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

    state = (body_state, shortcut_state)
    emits = (body_emits, shortcut_emits)
    return y, state, emits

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
        x,
        training=training,
        constants=constants,
    )
    y = self.residual_function(y_body, y_shortcut)
    emits = (body_emits, shortcut_emits)
    return y, emits

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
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
  @nn.nowrap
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
    # TODO(rryan): We should probably disallow automatic type promotion between
    # integer and float types, since this is usually a sign of a bug.
    return jnp.result_type(layer_dtype, shortcut_dtype)


def _sinkhorn_knopp(
    logits: jax.Array,
    num_iterations: int = 20,
    epsilon: float = 1e-6,
) -> jax.Array:
  """Projects logits onto doubly stochastic matrices via Sinkhorn-Knopp.

  `logits[..., i, j]` is the log-weight with which source stream `i` feeds
  destination stream `j`. This follows the official DeepSeek-V4 reference
  (`hc_split_sinkhorn`) and MaxText (`maxtext.layers.mhc.sinkhorn`): a row
  softmax (plus `epsilon`), a column normalization, then `num_iterations - 1`
  alternating row/column normalizations. Transposed, this is exactly Eq. (9)
  of arXiv:2512.24880: M(0) = exp(logits^T) followed by `num_iterations` steps
  of M(t) = T_r(T_c(M(t-1))).

  Args:
    logits: Input matrices of shape [..., n, n].
    num_iterations: Number of Sinkhorn-Knopp iterations (t_max in the paper).
    epsilon: Small constant for numerical stability.

  Returns:
    Doubly stochastic matrices of shape [..., n, n] in float32.
  """
  if num_iterations < 1:
    raise ValueError(f'{num_iterations=} must be >= 1.')
  m = jax.nn.softmax(logits.astype(jnp.float32), axis=-1) + epsilon
  m = m / (jnp.sum(m, axis=-2, keepdims=True) + epsilon)

  def body_fun(_, val):
    val = val / (jnp.sum(val, axis=-1, keepdims=True) + epsilon)
    val = val / (jnp.sum(val, axis=-2, keepdims=True) + epsilon)
    return val

  return jax.lax.fori_loop(0, num_iterations - 1, body_fun, m)


class HyperConnection(SerialCombinatorMixin, types.Emitting):
  """Hyper-Connection wrapper implementing HC/mHC n-stream residuals.

  Wraps a sequence of layers with hyper-connection mappings that enable
  richer information flow via n parallel residual streams. The input is
  expected to have shape [batch, time, num_streams * channels], representing
  n parallel streams of features (stream-major).

  This implements both:
  - HC (Hyper-Connections): arxiv.org/abs/2409.19606 (use_sinkhorn=False).
  - mHC (Manifold-Constrained HC): arxiv.org/abs/2512.24880 (use_sinkhorn=True).

  With H = [h_0, ..., h_{n-1}] the n input streams, the forward pass is:
    1. Width connection: x = sum_i a_m[i] h_i.
    2. Apply layers: y = F(x).
    3. Depth connection: h'_j = sum_i a_r[i, j] h_i + beta[j] y.

  `a_r` is indexed [source, destination], matching the official HC pseudocode
  (Algorithm 2, `alpha.transpose(-1, -2) @ h`) and the official DeepSeek-V4 /
  MaxText mHC code, so parameters can be ported directly. In the notation of
  arXiv:2512.24880 Eq. (3), H^pre = a_m, H^post = beta and H^res = a_r^T.

  mHC (use_sinkhorn=True) uses Eq. (7)-(9) of arXiv:2512.24880:
    a_m = sigmoid(pre) + epsilon, beta = 2 sigmoid(post),
    a_r = Sinkhorn-Knopp(res) (doubly stochastic).
  where, when dynamic=True, the pre-activations are
    alpha * (RMSNorm(vec(H)) @ phi) + b
  computed from all n * channels features of the current timestep.

  HC (use_sinkhorn=False) uses the unconstrained mappings
    alpha * tanh(RMSNorm(h_i) @ theta) + b
  computed per stream, following the 3-gate RMSNorm formulation of Eq. (5) of
  arXiv:2512.24880. Note that Algorithm 2 of arXiv:2409.19606 instead uses a
  LayerNorm and a single gate shared by the pre and res mappings. The static
  mappings are initialized as in Eq. (14) of arXiv:2409.19606.

  Differences from arXiv:2512.24880: `epsilon` and `norm_epsilon` default to
  the DeepSeek-V4 reference values (the paper has no epsilon on H^pre or in
  Sinkhorn-Knopp), and the RMSNorm has no learnable scale (as in the
  DeepSeek-V4 reference, where it is absorbed into phi). To port MaxText
  weights, fold `mhc_norm.scale[:, None]` into the `kernel_*` kernels.

  Static mHC (use_sinkhorn=True, dynamic=False) is symmetric across streams at
  initialization (uniform a_m and a_r, beta = 1), so identical input streams
  never differentiate. Prefer dynamic mappings, as in both papers.

  Parameters (paper notation in parentheses):
    bias_pre, bias_post: [n] static mappings (b^pre, b^post).
    bias_residual: [n, n] static residual mapping (b^res, transposed).
    kernel_{pre,post,residual}: dynamic projections (phi or theta).
    gating_{pre,post,residual}: scalar gating factors (alpha).

  Attributes:
    config: The configuration for this layer.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for HyperConnection."""

    layers: TypingSequence[types.SequenceLayerConfig]
    # Expansion rate n of the residual stream.
    num_streams: int = 4
    # Layer index, used for the HC static initialization of a_m.
    layer_index: int = 0
    # If true, uses mHC (manifold-constrained) mappings, otherwise HC.
    use_sinkhorn: bool = True
    # Number of Sinkhorn-Knopp iterations (t_max).
    sinkhorn_iterations: int = 20
    # Whether to use input-dependent (dynamic) mappings, as in both papers.
    dynamic: bool = True
    # Initial value of the gating factors alpha^{pre, post, res} (0.01 in
    # Table 5 of arXiv:2512.24880 and Algorithm 2 of arXiv:2409.19606).
    gating_init: float = 0.01
    # mHC epsilon added to H^pre and used in Sinkhorn-Knopp (`hc_eps` in the
    # DeepSeek-V4 reference).
    epsilon: float = 1e-6
    # Epsilon of the RMS normalization of the dynamic mapping inputs.
    norm_epsilon: float = 1e-6
    # Initializer of the dynamic projections. Defaults to LeCun normal for
    # mHC and zeros for HC (Algorithm 2 of arXiv:2409.19606).
    kernel_init: nn.initializers.Initializer | None = None
    # Optional sharding for the kernel. Applies to the dynamic projection
    # kernels.
    kernel_sharding: types.Sharding | None = None
    # Whether the dynamic projection kernels are projectable by optimizers.
    projectable: bool = True
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    share_scope: bool | TypingSequence[bool] = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.num_streams < 1:
        raise ValueError(f'{self.num_streams=} must be >= 1.')
      if self.sinkhorn_iterations < 1:
        raise ValueError(f'{self.sinkhorn_iterations=} must be >= 1.')
      if self.epsilon < 0.0:
        raise ValueError(f'{self.epsilon=} must be >= 0.')
      if self.norm_epsilon <= 0.0:
        raise ValueError(f'{self.norm_epsilon=} must be > 0.')

    def make(self) -> 'HyperConnection':
      return HyperConnection(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.layers = tuple(l.make() for l in self.config.layers)
    if self.config.share_scope:
      utils.setup_shared_scope(self, self.layers, self.config.share_scope)

    if super().output_ratio != 1:
      raise ValueError(
          f'{self.name}: HyperConnection layers must have an output ratio of'
          f' 1, got {super().output_ratio}.'
      )
    if super().input_latency != 0 or super().output_latency != 0:
      raise ValueError(
          f'{self.name}: HyperConnection layers must have zero input and'
          f' output latency, got {super().input_latency=} and'
          f' {super().output_latency=}.'
      )

    n = self.config.num_streams
    param_dtype = self.config.param_dtype

    def constant_init(value: np.ndarray) -> nn.initializers.Initializer:
      return lambda key, shape, dtype: jnp.asarray(value, dtype)

    if self.config.use_sinkhorn:
      # sigmoid(0) + eps ~= 0.5, 2 sigmoid(0) = 1 and Sinkhorn(0) = 1/n, as in
      # the MaxText / GLM-5 mHC implementations.
      bias_pre = np.zeros((n,), np.float32)
      bias_residual = np.zeros((n, n), np.float32)
      bias_post = np.zeros((n,), np.float32)
    else:
      # Eq. (14) of arXiv:2409.19606.
      bias_pre = np.zeros((n,), np.float32)
      bias_pre[self.config.layer_index % n] = 1.0
      bias_residual = np.eye(n, dtype=np.float32)
      bias_post = np.ones((n,), np.float32)

    # bias_residual is indexed [source, destination].
    self.bias_pre = self.param(
        'bias_pre', constant_init(bias_pre), (n,), param_dtype
    )
    self.bias_residual = self.param(
        'bias_residual', constant_init(bias_residual), (n, n), param_dtype
    )
    self.bias_post = self.param(
        'bias_post', constant_init(bias_post), (n,), param_dtype
    )

    if self.config.dynamic:
      if self.config.kernel_init is not None:
        kernel_init = self.config.kernel_init
      elif self.config.use_sinkhorn:
        kernel_init = nn.linear.default_kernel_init
      else:
        kernel_init = nn.initializers.zeros

      def dense(features: int, name: str) -> utils.FlaxEinsumDense:
        # The static mappings act as the biases (Eq. (7) of arXiv:2512.24880).
        return utils.FlaxEinsumDense(
            '...a,ab->...b',
            output_shape=(features,),
            param_dtype=param_dtype,
            precision=self.config.precision,
            kernel_init=utils.shard_initializer(
                kernel_init,
                self.config.kernel_sharding,
                projectable=self.config.projectable,
                axes_types=(meta.AxisType.FANIN, None),
            ),
            name=name,
        )

      if self.config.use_sinkhorn:
        # phi^pre, phi^post in R^{nC x n}, phi^res in R^{nC x n^2}.
        self.kernel_pre = dense(n, 'kernel_pre')
        self.kernel_post = dense(n, 'kernel_post')
        self.kernel_residual = dense(n * n, 'kernel_residual')
      else:
        # theta^pre, theta^post in R^{C x 1}, theta^res in R^{C x n}, shared
        # across streams.
        self.kernel_pre = dense(1, 'kernel_pre')
        self.kernel_post = dense(1, 'kernel_post')
        self.kernel_residual = dense(n, 'kernel_residual')
      gating_init = nn.initializers.constant(self.config.gating_init)
      self.gating_pre = self.param('gating_pre', gating_init, (), param_dtype)
      self.gating_post = self.param('gating_post', gating_init, (), param_dtype)
      self.gating_residual = self.param(
          'gating_residual', gating_init, (), param_dtype
      )

  def get_accumulated_input_latency(self, input_latency: int) -> int:
    latency = super().get_accumulated_input_latency(input_latency)
    if latency != input_latency:
      raise ValueError(
          f'{self.name}: HyperConnection layers must not add input latency,'
          f' got {latency} for {input_latency=}.'
      )
    return latency

  def get_accumulated_output_latency(self, output_latency: int) -> int:
    latency = super().get_accumulated_output_latency(output_latency)
    if latency != output_latency:
      raise ValueError(
          f'{self.name}: HyperConnection layers must not add output latency,'
          f' got {latency} for {output_latency=}.'
      )
    return latency

  @functools.cached_property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    # The mappings and the stream shortcut only see the current timestep.
    body_rf_per_step = super().receptive_field_per_step
    types.validate_receptive_field_per_step(body_rf_per_step)
    return {
        step: utils.receptive_field_union(rf, (0, 0))
        for step, rf in body_rf_per_step.items()
    }

  @nn.nowrap
  def _get_body_input_shape(self, input_shape: types.ShapeLike) -> types.Shape:
    """Returns the input shape for the body layers (after width connection)."""
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[-1] <= 0:
      raise ValueError(
          f'{self.name}: HyperConnection requires a rank 3 input [batch, time,'
          f' num_streams * channels], got channel shape {input_shape=}.'
      )
    n = self.config.num_streams
    if input_shape[-1] % n != 0:
      raise ValueError(
          f'Input channels ({input_shape[-1]}) must be divisible by'
          f' num_streams ({n}).'
      )
    return (input_shape[-1] // n,)

  @nn.nowrap
  def _get_body_layers_for_spec(self) -> tuple[types.SequenceLayer, ...]:
    if self.scope is not None and (
        self.is_initializing() or 'params' in self.variables
    ):
      return tuple(self.layers)
    return tuple(cfg.make().bind({}) for cfg in self.config.layers)

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    body_input_shape = self._get_body_input_shape(input_shape)
    body_output_shape = body_input_shape
    copied_constants = _copy_constants(constants)
    for child_layer in self._get_body_layers_for_spec():
      body_output_shape = child_layer.get_output_shape(
          body_output_shape, constants=copied_constants
      )
    if tuple(body_output_shape) != body_input_shape:
      raise ValueError(
          f'{self.name}: HyperConnection layers must preserve the per-stream'
          f' shape {body_input_shape}, got {body_output_shape}.'
      )
    return tuple(input_shape)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    if not utils.is_floating(input_dtype):
      raise ValueError(
          f'{self.name}: HyperConnection requires a floating-point input'
          f' dtype, got {input_dtype=}.'
      )
    body_output_dtype = input_dtype
    copied_constants = _copy_constants(constants)
    for child_layer in self._get_body_layers_for_spec():
      body_output_dtype = child_layer.get_output_dtype(
          body_output_dtype, constants=copied_constants
      )
    if not utils.is_floating(body_output_dtype):
      raise ValueError(
          f'{self.name}: HyperConnection body layers must produce a'
          f' floating-point dtype, got {body_output_dtype=}.'
      )
    # The updated residual streams are cast back to the input dtype.
    return input_dtype

  def _compute_mappings(
      self, h: types.MaskedSequence
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes the a_m (width), a_r (residual) and beta (depth) mappings.

    Args:
      h: Input sequence with shape [batch, time, n, channels]. Used for dynamic
        mappings when config.dynamic=True.

    Returns:
      Tuple of float32 (a_m, a_r, beta) where:
        - a_m: [n] or [batch, time, n] width mapping (H^pre).
        - a_r: [n, n] or [batch, time, n, n] residual mapping indexed [source,
          destination] (H^res transposed); doubly stochastic if use_sinkhorn.
        - beta: [n] or [batch, time, n] depth mapping (H^post).
    """
    n = self.config.num_streams
    # Mappings are computed in float32 (Eq. (12)-(19) of arXiv:2512.24880).
    pre = self.bias_pre.astype(jnp.float32)
    res = self.bias_residual.astype(jnp.float32)
    post = self.bias_post.astype(jnp.float32)

    def rms_normalize(x: jax.Array) -> jax.Array:
      return normalization.rms_normalize(
          x.astype(jnp.float32),
          epsilon=self.config.norm_epsilon,
          reductions_in_at_least_fp32=True,
          guard_against_excess_precision=False,
      )

    if self.config.dynamic:
      if self.config.use_sinkhorn:
        # Eq. (7) of arXiv:2512.24880 on the flattened streams vec(H).
        batch, time, _, channels = h.values.shape
        x = rms_normalize(h.values.reshape(batch, time, n * channels))
        d_pre = self.kernel_pre(x)
        d_post = self.kernel_post(x)
        d_res = self.kernel_residual(x).reshape(batch, time, n, n)
      else:
        # Eq. (5) of arXiv:2512.24880 / Algorithm 2 of arXiv:2409.19606.
        x = rms_normalize(h.values)
        d_pre = jnp.tanh(self.kernel_pre(x)[..., 0])
        d_post = jnp.tanh(self.kernel_post(x)[..., 0])
        d_res = jnp.tanh(self.kernel_residual(x))
      pre = self.gating_pre.astype(jnp.float32) * d_pre + pre
      post = self.gating_post.astype(jnp.float32) * d_post + post
      res = self.gating_residual.astype(jnp.float32) * d_res + res

    if self.config.use_sinkhorn:
      # Eq. (8) of arXiv:2512.24880.
      pre = jax.nn.sigmoid(pre) + self.config.epsilon
      post = 2.0 * jax.nn.sigmoid(post)
      res = _sinkhorn_knopp(
          res, self.config.sinkhorn_iterations, self.config.epsilon
      )
    return pre, res, post

  def _width_connection(
      self, h: types.MaskedSequence, a_m: jax.Array
  ) -> types.Sequence:
    """Aggregates n streams into single layer input via a_m.

    Args:
      h: Input with shape [batch, time, n, channels].
      a_m: Aggregation weights [n] or [batch, time, n].

    Returns:
      Layer input with shape [batch, time, channels].
    """
    precision = self.config.precision
    if self.config.dynamic:
      h0 = jnp.einsum('btn,btnc->btc', a_m, h.values, precision=precision)
    else:
      h0 = jnp.einsum('n,btnc->btc', a_m, h.values, precision=precision)
    return types.Sequence(h0.astype(h.values.dtype), h.mask)

  def _depth_connection(
      self,
      h: types.Sequence,
      y: types.Sequence,
      a_r: jax.Array,
      beta: jax.Array,
  ) -> types.Sequence:
    """Mixes residual streams and writes layer output back.

    Args:
      h: Original input [batch, time, n, channels].
      y: Layer output [batch, time, channels].
      a_r: Residual mixing matrix [n, n] or [batch, time, n, n], indexed
        [source, destination].
      beta: Output broadcast weights [n] or [batch, time, n].

    Returns:
      Updated streams [batch, time, n, channels].
    """
    if y.values.shape[:2] != h.values.shape[:2]:
      raise ValueError(
          f'{self.name}: HyperConnection layers must preserve the batch and'
          f' time shape {h.values.shape[:2]}, got {y.values.shape[:2]}.'
      )
    precision = self.config.precision
    if self.config.dynamic:
      h_mixed = jnp.einsum(
          'btmn,btmc->btnc', a_r, h.values, precision=precision
      )
      y_broadcast = jnp.einsum(
          'btn,btc->btnc', beta, y.values, precision=precision
      )
    else:
      h_mixed = jnp.einsum('mn,btmc->btnc', a_r, h.values, precision=precision)
      y_broadcast = jnp.einsum(
          'n,btc->btnc', beta, y.values, precision=precision
      )
    h_out = (h_mixed + y_broadcast).astype(h.values.dtype)
    return types.Sequence(h_out, utils.combine_mask(h.mask, y.mask))

  def _reshape_to_streams(self, x: types.Sequence) -> types.Sequence:
    """Reshapes [batch, time, n*c] to [batch, time, n, c]."""
    n = self.config.num_streams
    batch, time = x.values.shape[:2]
    (channels,) = self._get_body_input_shape(x.values.shape[2:])
    return x.apply_values_masked(lambda v: v.reshape(batch, time, n, channels))

  def _reshape_from_streams(self, h: types.Sequence) -> types.Sequence:
    """Reshapes [batch, time, n, c] to [batch, time, n*c]."""
    batch, time, n, channels = h.values.shape
    return h.apply_values_masked(lambda v: v.reshape(batch, time, n * channels))

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    # Zero invalid timesteps so they cannot leak NaNs into the dynamic mappings
    # and parameter gradients.
    h = typing.cast(
        types.MaskedSequence, self._reshape_to_streams(x).mask_invalid()
    )
    a_m, a_r, beta = self._compute_mappings(h)
    h0 = self._width_connection(h, a_m)
    y, body_emits = super().layer_with_emits(
        h0, training=training, constants=_copy_constants(constants)
    )
    h_out = self._depth_connection(h, y, a_r, beta)
    return self._reshape_from_streams(h_out), body_emits

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    body_input_shape = self._get_body_input_shape(input_spec.shape)
    body_input_spec = types.ChannelSpec(
        shape=body_input_shape, dtype=input_spec.dtype
    )
    return super().get_initial_state(
        batch_size,
        body_input_spec,
        training=training,
        constants=_copy_constants(constants),
    )

  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    # Zero invalid timesteps so they cannot leak NaNs into the dynamic mappings
    # and parameter gradients.
    h = typing.cast(
        types.MaskedSequence, self._reshape_to_streams(x).mask_invalid()
    )
    a_m, a_r, beta = self._compute_mappings(h)
    h0 = self._width_connection(h, a_m)
    y, new_state, body_emits = super().step_with_emits(
        h0, state, training=training, constants=_copy_constants(constants)
    )
    h_out = self._depth_connection(h, y, a_r, beta)
    return self._reshape_from_streams(h_out), new_state, body_emits


class _SkipShortcutSerial(Serial):
  """Serial wrapper for Skip shortcut_layers that delegates step and layer."""

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    return self._step_without_emits(
        x, state, training=training, constants=constants
    )

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    return self._layer_without_emits(x, training=training, constants=constants)


class Skip(SerialCombinatorMixin, types.Emitting):
  """A skip wrapper that computes `y = concat([shortcut(x), layers(x)])`.

  If `shortcut_layers` is not provided, the shortcut defaults to an identity
  mapping (`y = concat([x, layers(x)])`). Outputs are broadcast-concatenated on
  their final channel dimension.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Skip."""

    # Sequence of layers to apply in the skip body branch.
    layers: TypingSequence[types.SequenceLayerConfig]
    # Optional sequence of layers to apply to the shortcut branch before
    # concatenating. Defaults to Identity when None.
    shortcut_layers: TypingSequence[types.SequenceLayerConfig] | None = None
    # If true, or a sequence of boolean values for each layer in `layers`,
    # indicates whether to share this Skip's Flax parameter scope with that
    # layer. This is useful to avoid representing the Skip layer in the
    # parameter tree. If child layers have conflicting parameter names, a
    # flax.errors.NameInUseError is thrown. No parameter sharing will occur.
    share_scope: bool | TypingSequence[bool] = False
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Skip':
      return Skip(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.layers = tuple(l.make() for l in self.config.layers)
    if self.config.share_scope:
      utils.setup_shared_scope(self, self.layers, self.config.share_scope)

    if self.config.shortcut_layers is None:
      self.shortcut_layer = simple.Identity()
    else:
      self.shortcut_layer = _SkipShortcutSerial(
          Serial.Config(layers=self.config.shortcut_layers)
      )

    if self.shortcut_layer.output_ratio != super().output_ratio:
      raise ValueError(
          'Skip layers and shortcut_layers must have the same output '
          f'ratio {super().output_ratio} != '
          f'{self.shortcut_layer.output_ratio}.'
      )
    if self.shortcut_layer.input_latency != super().input_latency:
      raise ValueError(
          f'{self.name}: Skip layers and shortcut_layers must have the same'
          f' input latency {super().input_latency} !='
          f' {self.shortcut_layer.input_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )
    if self.supports_step and (
        self.shortcut_layer.output_latency != super().output_latency
    ):
      raise ValueError(
          f'{self.name}: Skip layers and shortcut_layers must have the same'
          f' output latency {super().output_latency} !='
          f' {self.shortcut_layer.output_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )

  @property
  def supports_step(self) -> bool:
    return super().supports_step and self.shortcut_layer.supports_step

  @property
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @functools.cached_property
  def receptive_field(self) -> types.ReceptiveField:
    return utils.reduce_receptive_field_per_step(self.receptive_field_per_step)

  @functools.cached_property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    layers_rf_per_step = super().receptive_field_per_step
    shortcut_rf_per_step = self.shortcut_layer.receptive_field_per_step
    layers_output_ratio = super().output_ratio
    shortcut_output_ratio = self.shortcut_layer.output_ratio
    types.validate_receptive_field_per_step(layers_rf_per_step)
    types.validate_receptive_field_per_step(shortcut_rf_per_step)
    steps = range(math.lcm(len(layers_rf_per_step), len(shortcut_rf_per_step)))
    rf_per_step = {}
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

  def get_accumulated_input_latency(self, input_latency: int) -> int:
    latency = super().get_accumulated_input_latency(input_latency)
    shortcut_latency = self.shortcut_layer.get_accumulated_input_latency(
        input_latency
    )
    if latency != shortcut_latency:
      raise ValueError(
          'Skip layers and shortcut_layers must have the same input'
          f' latency {latency} != {shortcut_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )
    return latency

  def get_accumulated_output_latency(self, output_latency: int) -> int:
    latency = super().get_accumulated_output_latency(output_latency)
    shortcut_latency = self.shortcut_layer.get_accumulated_output_latency(
        output_latency
    )
    if latency != shortcut_latency:
      raise ValueError(
          'Skip layers and shortcut_layers must have the same output'
          f' latency {latency} != {shortcut_latency}. ({self.layers=},'
          f' {self.shortcut_layer=})'
      )
    return latency

  @property
  def block_size(self) -> int:
    if self.shortcut_layer:
      return int(np.lcm(super().block_size, self.shortcut_layer.block_size))
    return super().block_size

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    layer_shape = super().get_output_shape(
        input_shape, constants=_copy_constants(constants)
    )
    shortcut_shape = self.shortcut_layer.get_output_shape(
        input_shape, constants=_copy_constants(constants)
    )
    return utils.sequence_broadcast_combine_output_channel_shape(
        utils.CombinationMode.CONCAT, shortcut_shape, layer_shape
    )

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    layer_dtype = super().get_output_dtype(
        input_dtype, constants=_copy_constants(constants)
    )
    shortcut_dtype = self.shortcut_layer.get_output_dtype(
        input_dtype, constants=_copy_constants(constants)
    )
    return jnp.result_type(shortcut_dtype, layer_dtype)

  @nn.nowrap
  def _validate(
      self,
      x_spec: types.ShapeDType,
      constants: types.Constants | None = None,
  ) -> None:
    self.get_output_shape(x_spec.shape, constants=constants)
    self.get_output_dtype(x_spec.dtype, constants=constants)

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    self._validate(x.channel_spec, constants)
    if not isinstance(state, tuple) or len(state) != 2:
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' expected (body_state, shortcut_state), got {state=}.'
      )
    body_state, shortcut_state = state
    y_body, body_state = super()._step_without_emits(
        x, body_state, training=training, constants=_copy_constants(constants)
    )
    y_shortcut, shortcut_state = self.shortcut_layer.step(
        x,
        shortcut_state,
        training=training,
        constants=_copy_constants(constants),
    )
    y = utils.sequence_broadcast_concat(y_shortcut, y_body)
    return y, (body_state, shortcut_state)

  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    self._validate(x.channel_spec, constants)
    if not isinstance(state, tuple) or len(state) != 2:
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' expected (body_state, shortcut_state), got {state=}.'
      )
    body_state, shortcut_state = state
    y_body, body_state, body_emits = super().step_with_emits(
        x, body_state, training=training, constants=_copy_constants(constants)
    )
    y_shortcut, shortcut_state, shortcut_emits = (
        self.shortcut_layer.step_with_emits(
            x,
            shortcut_state,
            training=training,
            constants=_copy_constants(constants),
        )
    )
    y = utils.sequence_broadcast_concat(y_shortcut, y_body)
    return y, (body_state, shortcut_state), (body_emits, shortcut_emits)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._validate(x.channel_spec, constants)
    y_body = super()._layer_without_emits(
        x, training=training, constants=_copy_constants(constants)
    )
    y_shortcut = self.shortcut_layer.layer(
        x,
        training=training,
        constants=_copy_constants(constants),
    )
    return utils.sequence_broadcast_concat(y_shortcut, y_body)

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    self._validate(x.channel_spec, constants)
    y_body, body_emits = super().layer_with_emits(
        x, training=training, constants=_copy_constants(constants)
    )
    y_shortcut, shortcut_emits = self.shortcut_layer.layer_with_emits(
        x,
        training=training,
        constants=_copy_constants(constants),
    )
    y = utils.sequence_broadcast_concat(y_shortcut, y_body)
    return y, (body_emits, shortcut_emits)

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    self._validate(input_spec, constants)
    body_state = super().get_initial_state(
        batch_size,
        input_spec,
        training=training,
        constants=_copy_constants(constants),
    )
    shortcut_state = self.shortcut_layer.get_initial_state(
        batch_size,
        input_spec,
        training=training,
        constants=_copy_constants(constants),
    )
    return body_state, shortcut_state


def _finalize_repeat_scanned_emits(
    emits: types.Emits, *, num_repeats: int, with_emits: bool
) -> types.Emits:
  if not with_emits:
    return ()
  leaves, treedef = jax.tree_util.tree_flatten(emits)
  if not leaves:
    return tuple(
        jax.tree_util.tree_unflatten(treedef, ()) for _ in range(num_repeats)
    )
  return tuple(utils.unstack_tree(emits, axis=0))


class Repeat(
    types.Emitting,
    spec.Repeat[types.Sequence, types.ChannelSpec],
):
  """A combinator that repeats the specified SequenceLayer N times.

  Execution is performed in a loop, enabling reduced compilation times since the
  layer logic only has to be compiled once.

  Variables and layer state are represented in a stacked fashion, with a
  `num_repeats` leading dimension. Emits from `layer_with_emits` and
  `step_with_emits` are returned as a tuple of length `num_repeats` containing
  each repeated layer's emits.

  Requires that the layer being repeated has an `output_ratio` of 1, and that
  the output dtype and shape are equal to the input dtype and shape, since the
  input and output to jax.nn.scan must be equal.

  TODO(rryan): It's possible to support `output_ratios` with padding of the
  inputs or outputs.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Repeat.Config):
    """Configuration for Repeat."""

    layer: types.SequenceLayerConfig
    num_repeats: int
    remat: bool = False
    # Whether to prevent common subexpression elimination (CSE). Preventing CSE
    # comes with a potentially high cost performance-wise, but is true by
    # default since it can prevent the intended behavior of gradient
    # checkpointing.
    prevent_cse: bool = False
    # JAX checkpoint policy. By default, recalculates everything.
    # https://jax.readthedocs.io/en/latest/notebooks/autodiff_remat.html
    policy: Callable[..., bool] | None = None
    # Whether to unroll the repeat layer when running layer-wise.
    unroll_layer: bool = False
    # Whether to unroll the repeat layer when running step-wise.
    unroll_step: bool = False
    # An optional name for the layer.
    name: str | None = None

    @override
    def __post_init__(self):
      super().__post_init__()
      if self.num_repeats <= 0:
        raise ValueError(f'Expected {self.num_repeats=} > 0.')

    @override
    def make(self) -> 'Repeat':
      return Repeat(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.num_repeats <= 0:
      raise ValueError(f'Expected {self.config.num_repeats=} > 0.')
    self.child_layer = self.config.layer.make()

  def _get_child_property(
      self, property_fn: Callable[[types.SequenceLayer], T]
  ) -> T:
    """Returns `property_fn` applied to the child layer inside `nn.scan`.

    `nn.scan` may call its body more than once, so `property_fn` must not have
    side effects and must return the same hashable value on every call.

    Args:
      property_fn: Computes a value from the child layer.

    Raises:
      ValueError: If `property_fn` does not return the same value on every
        call.
    """
    results = []

    def scan_fn(
        child_layer: types.SequenceLayer,
        scan_carry,
        scan_input,
    ):
      del scan_carry, scan_input
      results.append(property_fn(child_layer))
      return (), ()

    repeat = nn.scan(
        scan_fn,
        variable_axes={True: 0},  # Slice all variables on axis 0.
        variable_broadcast=False,
        in_axes=0,  # No input.
        out_axes=0,  # No output.
        split_rngs={
            'params': self.is_initializing(),
            nn.DenyList(('params',)): True,
        },
        length=self.config.num_repeats,
        metadata_params={
            # For params we replicate along this scan-over-layers axis.
            meta.MESH_AXIS: None,
            # For optimizers mark this axis in params as 'independent'.
            meta.AXIS_TYPE: meta.AxisType.STACKED,
        },
    )

    # No inputs or outputs.
    repeat(self.child_layer, (), ())
    if len(set(results)) != 1:
      raise ValueError(
          'Repeat._get_child_property expected all results to be equal:'
          f' {results=}'
      )
    return results[0]

  def _build_child_layer_scanner(self, scan_fn):
    return nn.scan(
        scan_fn,
        variable_axes={True: 0},  # Slice all variables on axis 0.
        variable_broadcast=False,
        in_axes=0,  # No input.
        out_axes=0,  # No output.
        split_rngs={
            'params': self.is_initializing(),
            nn.DenyList(('params',)): True,
        },
        length=self.config.num_repeats,
        metadata_params={
            # For params we replicate along this scan-over-layers axis.
            meta.MESH_AXIS: None,
            # For optimizers mark this axis in params as 'independent'.
            meta.AXIS_TYPE: meta.AxisType.STACKED,
        },
    )

  @property
  @override
  def supports_step(self) -> bool:
    return self._get_child_property(lambda l: l.supports_step)

  @property
  @override
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  @override
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    layer_rf_per_step = [{}]
    layer_output_ratio = [fractions.Fraction(1)]

    def scan_fn(
        child_layer: types.SequenceLayer,
        scan_carry,
        scan_input,
    ):
      layer_rf_per_step[0] = child_layer.receptive_field_per_step
      layer_output_ratio[0] = child_layer.output_ratio
      return scan_carry, scan_input

    # This is slightly inefficient since scan keeps overwritting the receptive
    # field and output ratios which do not change in scan iterations.
    self._build_child_layer_scanner(scan_fn)(self.child_layer, (), ())

    overall_rf_per_step = layer_rf_per_step[0]
    accumulated_ratio = layer_output_ratio[0]
    for _ in range(self.config.num_repeats - 1):
      overall_rf_per_step = utils.propagate_receptive_field_to_prev_layer(
          overall_rf_per_step,
          layer_rf_per_step[0],
          layer_output_ratio[0],
          accumulated_ratio,
      )
      accumulated_ratio *= layer_output_ratio[0]
    return overall_rf_per_step

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:

    def accumulate(child_layer: types.SequenceLayer) -> int:
      latency = input_latency
      for _ in range(self.config.num_repeats):
        latency = child_layer.get_accumulated_input_latency(latency)
      return latency

    return self._get_child_property(accumulate)

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:

    def accumulate(child_layer: types.SequenceLayer) -> int:
      latency = output_latency
      for _ in range(self.config.num_repeats):
        latency = child_layer.get_accumulated_output_latency(latency)
      return latency

    return self._get_child_property(accumulate)

  @property
  @override
  def block_size(self) -> int:
    """The block size of the layer."""
    block_size = fractions.Fraction(1)
    output_ratio = fractions.Fraction(1)

    layer_output_ratio = self._get_child_property(lambda l: l.output_ratio)
    layer_block_size = self._get_child_property(lambda l: l.block_size)

    # TODO(rryan): Clean up logic.
    for _ in range(self.config.num_repeats):
      block_size = (
          fractions.Fraction(
              math.lcm((block_size * output_ratio).numerator, layer_block_size)
          )
          / output_ratio
      )
      output_ratio *= layer_output_ratio

    assert block_size.denominator == 1
    return block_size.numerator

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    layer_output_ratio = self._get_child_property(lambda l: l.output_ratio)
    return layer_output_ratio**self.config.num_repeats

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    # _validate asserts that input_dtype equals output_dtype.
    return input_dtype

  @override
  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    # _validate asserts that input shape equals output shape.
    return tuple(input_shape)

  @nn.nowrap
  def _validate(
      self, input_spec: types.ChannelSpec, constants: types.Constants | None
  ):
    del input_spec
    del constants

    child_output_ratio = self._get_child_property(lambda l: l.output_ratio)
    if child_output_ratio != 1:
      raise ValueError(
          f'Repeat layer must have output ratio of 1: {child_output_ratio=}.'
      )

    # TODO(rryan): Check that child layer's output dtype matches the input
    # dtype. We cannot accurately compute child_layer's output type using
    # SequenceLayer.get_output_dtype, since our weights might have
    # been replaced with donwcasted versions.

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    y, _ = self._layer_internal(x, training, constants, with_emits=False)
    return y

  @override
  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    return self._layer_internal(x, training, constants, with_emits=True)

  def _layer_internal(
      self,
      x: types.Sequence,
      training: bool,
      constants: types.Constants | None,
      with_emits: bool,
  ) -> tuple[types.Sequence, types.Emits]:
    self._validate(x.channel_spec, constants)
    constants = _copy_constants(constants)

    def scan_fn(child_layer, scan_carry: types.Sequence, scan_input):
      del scan_input
      x = scan_carry
      if with_emits:
        y, emits = child_layer.layer_with_emits(
            x, training=training, constants=constants
        )
      else:
        y = child_layer.layer(x, training=training, constants=constants)
        emits = ()

      scan_output = emits
      # Unmask the sequence so that scan's type checks pass.
      scan_carry_output = y.unmask()
      return scan_carry_output, scan_output

    if self.config.remat:
      scan_fn = nn.remat(
          scan_fn,
          prevent_cse=self.config.prevent_cse,
          policy=self.config.policy,
      )

    metadata_params = {
        # For params we replicate along this scan-over-layers axis.
        meta.MESH_AXIS: None,
        # For optimizers mark this axis in params as 'independent'.
        meta.AXIS_TYPE: meta.AxisType.STACKED,
    }

    if not self.is_initializing() and self.config.unroll_layer:
      emits = []

      def trans_in_fn(tree, i):
        tree = flax.core.meta.remove_axis(tree, 0, metadata_params)
        return jax.tree.map(lambda a: a[i], tree)

      def trans_out_fn(tree):
        return flax.core.meta.add_axis(tree, 0, metadata_params)

      for i in range(self.config.num_repeats):
        x, emit_i = nn.map_variables(
            scan_fn,
            trans_in_fn=functools.partial(trans_in_fn, i=i),
            trans_out_fn=trans_out_fn,
        )(self.child_layer, x, ())
        emits.append(emit_i)

      return x, tuple(emits) if with_emits else ()

    repeat = nn.scan(
        scan_fn,
        variable_axes={True: 0},  # Slice all variables on axis 0.
        variable_broadcast=False,
        in_axes=0,  # No inputs.
        out_axes=0,  # Emits packed on axis 0.
        # Split all RNGs in our scope except for params when not initializing.
        split_rngs={
            'params': self.is_initializing(),
            nn.DenyList(('params',)): True,
        },
        length=self.config.num_repeats,
        metadata_params=metadata_params,
    )

    # repeat(module, carry, *xs)
    # Unmask the sequence so that scan's type checks pass.
    scan_carry = x.unmask()
    scan_input = ()
    scan_carry_output, scan_output = repeat(
        self.child_layer, scan_carry, scan_input
    )

    y = scan_carry_output
    emits = _finalize_repeat_scanned_emits(
        scan_output, num_repeats=self.config.num_repeats, with_emits=with_emits
    )

    return y, emits

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    self._validate(input_spec, constants)
    constants = _copy_constants(constants)

    def scan_fn(
        child_layer: types.SequenceLayer,
        scan_carry,
        scan_input,
    ):
      del scan_carry, scan_input
      state = child_layer.get_initial_state(
          batch_size, input_spec, training=training, constants=constants
      )
      scan_output = state
      scan_carry_output = ()
      return scan_carry_output, scan_output

    metadata_params = {
        # For params we replicate along this scan-over-layers axis.
        meta.MESH_AXIS: None,
        # For optimizers mark this axis in params as 'independent'.
        meta.AXIS_TYPE: meta.AxisType.STACKED,
    }

    if not self.is_initializing() and self.config.unroll_step:
      states = []

      def trans_in_fn(tree, i):
        tree = flax.core.meta.remove_axis(tree, 0, metadata_params)
        return jax.tree.map(lambda a: a[i], tree)

      def trans_out_fn(tree):
        return flax.core.meta.add_axis(tree, 0, metadata_params)

      for i in range(self.config.num_repeats):
        _, state = nn.map_variables(
            scan_fn,
            trans_in_fn=functools.partial(trans_in_fn, i=i),
            trans_out_fn=trans_out_fn,
        )(self.child_layer, (), ())
        states.append(state)
      return tuple(states)

    repeat = nn.scan(
        scan_fn,
        variable_axes={True: 0},  # Slice all variables on axis 0.
        variable_broadcast=False,
        in_axes=0,  # No input.
        out_axes=1,  # State stacked on axis 1.
        split_rngs={
            'params': self.is_initializing(),
            nn.DenyList(('params',)): True,
        },
        length=self.config.num_repeats,
        metadata_params=metadata_params,
    )

    # No carry or input.
    scan_carry = ()
    scan_input = ()
    # repeat(module, carry, *xs)
    scan_carry_output, scan_output = repeat(
        self.child_layer, scan_carry, scan_input
    )
    # No carry output.
    del scan_carry_output
    state = scan_output

    return state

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
    y, state, _ = self._step_internal(
        x, state, training=training, constants=constants, with_emits=False
    )
    return y, state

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
    return self._step_internal(
        x, state, training=training, constants=constants, with_emits=True
    )

  def _step_internal(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None,
      with_emits: bool,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    self._validate(x.channel_spec, constants)
    constants = _copy_constants(constants)

    def scan_fn(
        child_layer: types.SequenceLayer,
        scan_carry: types.Sequence,
        scan_input: types.State,
    ):
      x = scan_carry
      state = scan_input
      if with_emits:
        y, state, emits = child_layer.step_with_emits(
            x, state, training=training, constants=constants
        )
      else:
        y, state = child_layer.step(
            x, state, training=training, constants=constants
        )
        emits = ()

      scan_output = (state, emits)
      # Unmask the sequence so that scan's type checks pass.
      scan_carry_output = y.unmask()
      return scan_carry_output, scan_output

    if self.config.remat:
      scan_fn = nn.remat(
          scan_fn,
          prevent_cse=self.config.prevent_cse,
          policy=self.config.policy,
      )

    metadata_params = {
        # For params we replicate along this scan-over-layers axis.
        meta.MESH_AXIS: None,
        # For optimizers mark this axis in params as 'independent'.
        meta.AXIS_TYPE: meta.AxisType.STACKED,
    }

    if not self.is_initializing() and self.config.unroll_step:
      states = []
      emits = []

      def trans_in_fn(tree, i):
        tree = flax.core.meta.remove_axis(tree, 0, metadata_params)
        return jax.tree.map(lambda a: a[i], tree)

      def trans_out_fn(tree):
        return flax.core.meta.add_axis(tree, 0, metadata_params)

      for i, state_i in enumerate(state):
        x, (state_i, emit_i) = nn.map_variables(
            scan_fn,
            trans_in_fn=functools.partial(trans_in_fn, i=i),
            trans_out_fn=trans_out_fn,
        )(self.child_layer, x, state_i)
        states.append(state_i)
        emits.append(emit_i)

      return (
          x,
          tuple(states),
          tuple(emits) if with_emits else (),
      )

    repeat = nn.scan(
        scan_fn,
        variable_axes={True: 0},  # Slice all variables on axis 0.
        variable_broadcast=False,
        in_axes=1,  # State packed on axis 1.
        out_axes=(1, 0),  # State stacked on axis 1, emits stacked on axis 0.
        split_rngs={
            'params': self.is_initializing(),
            nn.DenyList(('params',)): True,
        },
        length=self.config.num_repeats,
        metadata_params=metadata_params,
    )

    # Unmask the sequence so that scan's type checks pass.
    scan_carry = x.unmask()
    scan_input = state
    scan_carry_output, scan_output = repeat(
        self.child_layer, scan_carry, scan_input
    )

    y = scan_carry_output
    state, emits = scan_output

    emits = _finalize_repeat_scanned_emits(
        emits, num_repeats=self.config.num_repeats, with_emits=with_emits
    )

    return y, state, emits


class CheckpointGradient(WrapperMixin, types.Emitting):
  """A layer that wraps the specified SequenceLayer with a gradient checkpoint.

  This enables a memory/compute trade-off during gradient calculations by
  discarding intermediate activations within the wrapped SequenceLayer in the
  forward pass, and recalculating the forward activations in the backward pass.

  This layer is a no-op when not computing gradients, however it will introduce
  an additional layer in the variable tree due to how Flax variable tracking
  works, so wrapping a layer with CheckpointGradient is not checkpoint
  compatible with a non-wrapped layer.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for CheckpointGradient."""

    layer: types.SequenceLayerConfig
    # Whether to prevent common subexpression elimination (CSE). Preventing CSE
    # comes with a potentially high cost performance-wise, but is true by
    # default since it can prevent the intended behavior of gradient
    # checkpointing. If used inside of an nn.scan, this is unnecessary and can
    # be set to false.
    prevent_cse: bool = True
    # JAX checkpoint policy. By default, recalculates everything.
    # https://jax.readthedocs.io/en/latest/notebooks/autodiff_remat.html
    # TODO(rryan): Do we need a layer vs. step policy?
    policy: Callable[..., bool] | None = None
    # Whether to share the scope of the wrapped layer. This is useful to avoid
    # representing the CheckpointGradient layer in the parameter tree.
    share_scope: bool = False
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'CheckpointGradient':
      return CheckpointGradient(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.child_layer = self.config.layer.make()
    if self.config.share_scope:
      nn.share_scope(self, self.child_layer)

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Skip `nn.checkpoint` during parameter initialization: `init` is never
    # differentiated, and tracing `jax.checkpoint` during `init` enables eager
    # constant folding that hoists >1 MB constant-initialized weights (e.g.
    # zeros_init) into `const_args`, breaking `Lowered.in_avals`.
    if self.is_initializing():
      return self.child_layer.layer(x, training=training, constants=constants)

    @functools.partial(
        nn.checkpoint,
        prevent_cse=self.config.prevent_cse,
        policy=self.config.policy,
    )
    def checkpoint_fn(
        child_layer: types.SequenceLayer,
        x: types.Sequence,
        constants: types.Constants | None,
    ) -> types.Sequence:
      return child_layer.layer(x, training=training, constants=constants)

    return checkpoint_fn(self.child_layer, x, constants)

  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    if self.is_initializing():
      return self.child_layer.layer_with_emits(
          x, training=training, constants=constants
      )

    @functools.partial(
        nn.checkpoint,
        prevent_cse=self.config.prevent_cse,
        policy=self.config.policy,
    )
    def checkpoint_fn(
        child_layer: types.SequenceLayer,
        x: types.Sequence,
        constants: types.Constants | None,
    ) -> tuple[types.Sequence, types.Emits]:
      return child_layer.layer_with_emits(
          x, training=training, constants=constants
      )

    return checkpoint_fn(self.child_layer, x, constants)

  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    if self.is_initializing():
      return self.child_layer.step(
          x, state, training=training, constants=constants
      )

    @functools.partial(
        nn.checkpoint,
        prevent_cse=self.config.prevent_cse,
        policy=self.config.policy,
    )
    def checkpoint_fn(
        child_layer: types.SequenceLayer,
        x: types.Sequence,
        state: types.State,
        constants: types.Constants | None,
    ) -> tuple[types.Sequence, types.State]:
      return child_layer.step(x, state, training=training, constants=constants)

    return checkpoint_fn(self.child_layer, x, state, constants)

  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    if self.is_initializing():
      return self.child_layer.step_with_emits(
          x, state, training=training, constants=constants
      )

    @functools.partial(
        nn.checkpoint,
        prevent_cse=self.config.prevent_cse,
        policy=self.config.policy,
    )
    def checkpoint_fn(
        child_layer: types.SequenceLayer,
        x: types.Sequence,
        state: types.State,
        constants: types.Constants | None,
    ) -> tuple[types.Sequence, types.State, types.Emits]:
      return child_layer.step_with_emits(
          x, state, training=training, constants=constants
      )

    return checkpoint_fn(self.child_layer, x, state, constants)


class Bidirectional(types.Emitting):
  """Performs bidirectional processing of a sequence.

  Input sequences are processed by a "forward" and "backward" layer. The forward
  layer processes the sequence unmodified, while the input sequence is reversed
  and processed with the backward layer. Finally, it is reversed again and then
  combined with the forward layer's output according to a combination mode.

  Sequence reversal is performed by reversing the physical time dimension of the
  sequence without making any assumptions about the layout or valid timesteps in
  the sequence.

  For example a sequence with 3 padding timesteps:

  A B C D E X X X

  Is processed by the forward layer to produce:

  FA FB FC FD FE FX FX FX

  The backward layer processes the sequence:

  X X X E D C B A

  To produce:

  BX BX BX BE BD BC BB BA

  Which is then reversed and combined with the forward layer outputs according
  to the combination mode. For example, with combination = STACK, the result is
  a [2, output_shape...] sequence:

  [FA BA] [FB BB] [FC BC] [FD BD] [FE BE] [XX] [XX] [XX]

  The resulting mask from processesing the forward and backward is combined via
  boolean AND.

  WARNING: Causal convolution layers do not work well in backward mode due to
  how causal padding is applied and masked. The physical reversal of the
  sequence combined with causal padding leads to improper masking like:

  For kernel_size = 3:

  P P X X X E D C B A

  Where P is the causal padding applied to the sequence. The correct behavior
  would be to pad like:

  X X X P P E D C B A

  The impact of this is that timestep E and D (for this kernel_size 3 example)
  become invalid, incorrectly shrinking the sequence length.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for Bidirectional."""

    # The forward layer definition.
    forward: types.SequenceLayerConfig
    # The backward layer definition.
    backward: types.SequenceLayerConfig
    # The combination mode to use for combining the forward and backward layer
    # outputs.
    combination: utils.CombinationMode = utils.CombinationMode.STACK
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'Bidirectional':
      return Bidirectional(self, name=self.name)

  config: Config

  def setup(self) -> None:
    self.forward = self.config.forward.make()
    self.backward = self.config.backward.make()

    if self.forward.output_ratio != self.backward.output_ratio:
      raise ValueError(
          f'{self}: output ratios for the forward '
          'and backward direction must be equal. '
          f'forward={self.forward.output_ratio} '
          f'backward={self.backward.output_ratio}.'
      )

  @property
  def supports_step(self) -> bool:
    return False

  @property
  def block_size(self) -> int:
    # Bidirectional is not steppable, so block size does not matter.
    return 1

  @property
  def output_ratio(self) -> fractions.Fraction:
    # setup() checks forward and backward output ratio is equal.
    return self.forward.output_ratio

  @functools.cached_property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    rf_per_step_fwd = self.forward.receptive_field_per_step
    rf_per_step_bwd = self.backward.receptive_field_per_step
    types.validate_receptive_field_per_step(rf_per_step_fwd)
    types.validate_receptive_field_per_step(rf_per_step_bwd)
    num_steps_fwd = len(rf_per_step_fwd)
    num_steps_bwd = len(rf_per_step_bwd)
    num_steps = math.lcm(num_steps_fwd, num_steps_bwd)
    rf_per_step = {}
    for step in range(num_steps):
      fwd_step = step % num_steps_fwd
      bwd_step = (num_steps - step) % num_steps_bwd
      rf_f = rf_per_step_fwd.get(fwd_step)
      rf_b = rf_per_step_bwd.get(bwd_step)
      rf_b = tuple(-r for r in reversed(rf_b)) if rf_b is not None else None
      if rf_f is None and rf_b is None:
        rf_per_step[step] = None
      elif rf_f is None:
        rf_per_step[step] = rf_b
      elif rf_b is None:
        rf_per_step[step] = rf_f
      else:
        rf_per_step[step] = (min(rf_f[0], rf_b[0]), max(rf_f[1], rf_b[1]))
    return rf_per_step

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    forward_output_shape = self.forward.get_output_shape(
        input_shape, constants=constants
    )
    backward_output_shape = self.backward.get_output_shape(
        input_shape,
        constants=constants,
    )
    return utils.sequence_broadcast_combine_output_channel_shape(
        self.config.combination, forward_output_shape, backward_output_shape
    )

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    forward_dtype = self.forward.get_output_dtype(
        input_dtype, constants=constants
    )
    backward_dtype = self.backward.get_output_dtype(
        input_dtype, constants=constants
    )
    # TODO(rryan): We should probably disallow automatic type promotion between
    # integer and float types, since this is usually a sign of a bug.
    return jnp.result_type(forward_dtype, backward_dtype)

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    forward_state = self.forward.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )
    backward_state = self.backward.get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )
    return (forward_state, backward_state)

  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    raise ValueError('Bidirectional does not support step-wise processing.')

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    y_forward = self.forward.layer(x, training=training, constants=constants)

    x_reverse = x.reverse_time()
    y_backward = self.backward.layer(
        x_reverse,
        training=training,
        constants=constants,
    )
    y_backward = y_backward.reverse_time()

    return utils.sequence_broadcast_combine(
        self.config.combination, y_forward, y_backward
    )

  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    y_forward, forward_emits = self.forward.layer_with_emits(
        x, training=training, constants=constants
    )

    x_reverse = x.reverse_time()
    y_backward, backward_emits = self.backward.layer_with_emits(
        x_reverse,
        training=training,
        constants=constants,
    )
    y_backward = y_backward.reverse_time()
    y = utils.sequence_broadcast_combine(
        self.config.combination, y_forward, y_backward
    )
    emits = (forward_emits, backward_emits)
    return y, emits


class Blockwise(WrapperMixin, types.SequenceLayer):
  """Overrides `block_size` to a multiple of `child_layer.block_size`.

  `Blockwise` is a metadata wrapper around `child_layer` that overrides
  `block_size` (which must be a multiple of `child_layer.block_size`) while
  delegating `layer`, `layer_with_emits`, `step`, and `step_with_emits` directly
  to `child_layer`. Unlike `tensorflow.Blockwise`, it does not chunk `layer`
  execution into blocks via `step`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Blockwise."""

    child_layer: types.SequenceLayerConfig
    block_size: int
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.block_size <= 0:
        raise ValueError(
            f'Expected positive `block_size`, got {self.block_size=}.'
        )

    def make(self) -> 'Blockwise':
      return Blockwise(self, name=self.name)

  config: Config

  def setup(self) -> None:
    if self.config.block_size <= 0:
      raise ValueError(
          f'Expected positive `block_size`, got {self.config.block_size=}.'
      )
    self.child_layer = self.config.child_layer.make()
    nn.share_scope(self, self.child_layer)

    if self.config.block_size % self.child_layer.block_size != 0:
      raise ValueError(
          'Block size must be a multiple of the child layer block size.'
          f' {self.config.block_size=} % {self.child_layer.block_size=} =='
          f' {self.config.block_size % self.child_layer.block_size}'
      )

  @property
  def block_size(self) -> int:
    return self.config.block_size
