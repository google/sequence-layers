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
"""Tests for combinator MLX sequence layers."""

import dataclasses
from typing import Any, override

import mlx.core as mx
import mlx.utils
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import combinators
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import combinators_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests MLX combinators ModuleSpec conformance."""

  def test_reexports_and_combination_mode_identity(self):
    for name in combinators.__all__:
      self.assertIs(getattr(sl, name), getattr(combinators, name))
    self.assertIs(sl.CombinationMode, utils.CombinationMode)


class ConstructionTest(test_utils.SequenceLayerTest):
  """Tests MLX SerialModules, lazy init, and non-emitting fast paths."""

  def test_layer_and_step_skip_child_with_emits(self):
    class _FailOnEmitsLayer(sl.PreservesType, sl.PreservesShape, sl.Stateless):

      @dataclasses.dataclass(frozen=True)
      class Config(sl.SequenceLayerConfig):
        name: str | None = None

        @override
        def make(self) -> '_FailOnEmitsLayer':
          return _FailOnEmitsLayer(self)

      config: Config

      def __init__(self, config: Config):
        super().__init__()
        self.config = config

      @override
      def layer(
          self,
          x: sl.Sequence,
          *,
          training: bool,
          constants: sl.Constants | None = None,
      ) -> sl.Sequence:
        del training, constants
        return x

      @override
      def layer_with_emits(
          self,
          x: sl.Sequence,
          *,
          training: bool,
          constants: sl.Constants | None = None,
      ) -> tuple[sl.Sequence, sl.Emits]:
        raise AssertionError('layer() must not call child layer_with_emits()')

      @override
      def step_with_emits(
          self,
          x: sl.Sequence,
          state: sl.State,
          *,
          training: bool,
          constants: sl.Constants | None = None,
      ) -> tuple[sl.Sequence, sl.State, sl.Emits]:
        raise AssertionError('step() must not call child step_with_emits()')

    child = _FailOnEmitsLayer.Config()
    x = self.random_sequence(2, 4, 3)
    for name, layer in (
        ('serial', sl.Serial.Config([child]).make()),
        ('parallel', sl.Parallel.Config([child]).make()),
        (
            'residual',
            sl.Residual.Config([child], shortcut_layers=[child]).make(),
        ),
        (
            'parallel_channels',
            sl.ParallelChannels.Config(child, num_groups=3).make(),
        ),
        ('repeat', sl.Repeat.Config(child, num_repeats=2).make()),
    ):
      with self.subTest(combinator=name):
        _ = layer.layer(x, training=False)
        state = layer.get_initial_state(2, x.channel_spec, training=False)
        _, _ = layer.step(x[:, :1], state, training=False)

  def test_serial_modules_wraps_preconstructed_layers(self):
    shared_dense = sl.Dense.Config(4, name='shared_dense').make()
    scale1 = sl.Scale.Config(2.0, name='dup').make()
    scale2 = sl.Scale.Config(1.5, name='dup').make()
    sm = sl.SerialModules([shared_dense, scale1, scale2], name='sampler_chain')
    self.assertEqual(sm.name, 'sampler_chain')
    x = self.random_sequence(2, 5, 3)
    self.verify_contract(sm, x, training=False)
    _, emits = sm.layer_with_emits(x, training=False)
    self.assertEqual(list(emits.keys()), ['shared_dense', 'dup', 'dup_1'])
    flat_params = dict(mlx.utils.tree_flatten(sm.parameters()))
    self.assertNotEmpty(flat_params)

  def test_step_first_lazy_init_and_parameter_visibility(self):
    # Before layer or step runs, parameters are unallocated while
    # get_output_spec works; calling step first initializes every child and
    # exposes all weights via parameters().
    config = sl.Serial.Config([
        sl.Residual.Config(
            [sl.LayerNormalization.Config(), sl.Dense.Config(6)],
            shortcut_layers=[sl.Dense.Config(6)],
        ),
        sl.ParallelChannels.Config(
            sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
            num_groups=2,
            combination=sl.CombinationMode.CONCAT,
        ),
        sl.Repeat.Config(sl.Dense.Config(8), num_repeats=2),
    ])
    model = config.make()
    in_spec = sl.ChannelSpec((4,), mx.float32)
    out_spec = model.get_output_spec(in_spec)
    self.assertEqual(tuple(out_spec.shape), (8,))
    self.assertEqual(out_spec.dtype, mx.float32)
    self.assertEmpty(dict(mlx.utils.tree_flatten(model.parameters())))

    s0 = model.get_initial_state(2, in_spec, training=False)
    x_step = self.random_sequence(2, 1, 4)
    y_step, _ = model.step(x_step, s0, training=False)
    self.assertEqual(y_step.shape, (2, 1, 8))
    flat_after = dict(mlx.utils.tree_flatten(model.parameters()))
    # Residual body (LN scale/bias = 2 + Dense weight/bias = 2) + shortcut
    # Dense (2) + ParallelChannels Conv1D (2) + Repeat 2x Dense (4) = 12 arrays.
    self.assertLen(flat_after, 12)

  def test_constants_shallow_copy_isolation(self):
    class _MutateConstantsLayer(
        sl.PreservesType, sl.PreservesShape, sl.Stateless
    ):

      @override
      def layer(
          self,
          x: sl.Sequence,
          *,
          training: bool,
          constants: sl.Constants | None = None,
      ) -> sl.Sequence:
        del training
        if constants is not None:
          constants['mutated_by_child'] = True
        return x

    sm = sl.SerialModules([_MutateConstantsLayer()])
    x = self.random_sequence(2, 3, 4)
    outer: dict[str, Any] = {'keep': 1}
    _ = sm.layer(x, training=False, constants=outer)
    self.assertNotIn('mutated_by_child', outer)
    s0 = sm.get_initial_state(
        2, x.channel_spec, training=False, constants=outer
    )
    _, _ = sm.step(x, s0, training=False, constants=outer)
    self.assertNotIn('mutated_by_child', outer)

  def test_sequence_broadcast_stack_broadcasts_zero_length_time(self):
    # A length-1 time axis broadcasts against a length-0 one, giving an empty
    # output rather than a broadcast error.
    empty = sl.Sequence(mx.zeros((2, 0, 3)), mx.ones((2, 0), dtype=mx.bool_))
    single = sl.Sequence(mx.ones((2, 1, 3)), mx.ones((2, 1), dtype=mx.bool_))
    y = utils.sequence_broadcast_stack(empty, single)
    self.assertEqual(y.values.shape, (2, 0, 2, 3))
    self.assertEqual(y.mask.shape, (2, 0))


class SerialTest(test_utils.SequenceLayerTest, spec.SerialTest):
  pass


class ParallelTest(test_utils.SequenceLayerTest, spec.ParallelTest):
  pass


class ResidualTest(test_utils.SequenceLayerTest, spec.ResidualTest):
  pass


class RepeatTest(test_utils.SequenceLayerTest, spec.RepeatTest):
  pass


class ParallelChannelsTest(
    test_utils.SequenceLayerTest, spec.ParallelChannelsTest
):
  pass


if __name__ == '__main__':
  test_utils.main()
