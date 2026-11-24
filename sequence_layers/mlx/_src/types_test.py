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
"""Tests for MLX sequence types."""

from typing import override

from sequence_layers import specs
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import types_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):

  def test_static_module_spec(self) -> None:
    sl_module: specs.ModuleSpec = sl
    self.assertIsNotNone(sl_module)


class SequenceTest(test_utils.SequenceLayerTest, spec.SequenceTest):
  pass


class SequenceLayerConfigTest(
    test_utils.SequenceLayerTest, spec.SequenceLayerConfigTest
):
  pass


class SteppableTest(test_utils.SequenceLayerTest, spec.SteppableTest):
  pass


class PreservesTypeTest(test_utils.SequenceLayerTest, spec.PreservesTypeTest):
  pass


class PreservesShapeTest(test_utils.SequenceLayerTest, spec.PreservesShapeTest):
  pass


class StatelessTest(test_utils.SequenceLayerTest, spec.StatelessTest):
  pass


class EmittingTest(test_utils.SequenceLayerTest, spec.EmittingTest):
  pass


class StatelessEmittingTest(
    test_utils.SequenceLayerTest, spec.StatelessEmittingTest
):
  pass


class StatelessPointwiseTest(
    test_utils.SequenceLayerTest, spec.StatelessPointwiseTest
):
  pass


class StatelessPointwiseFunctorTest(
    test_utils.SequenceLayerTest, spec.StatelessPointwiseFunctorTest
):
  pass


class HashableArrayTest(test_utils.SequenceLayerTest, spec.HashableArrayTest):
  pass


class CheckDecoratorsTest(
    test_utils.SequenceLayerTest, spec.CheckDecoratorsTest
):

  def test_check_decorators_reject_output_dtype_mismatch(self) -> None:
    xp = self.xp

    class MismatchedDTypeLayer(types.SequenceLayer):
      """Declares `input_dtype` spec while casting output to `float32`."""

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
        del batch_size, input_spec, training, constants
        return ()

      @override
      def get_output_shape(
          self,
          input_shape: types.ShapeLike,
          *,
          constants: types.Constants | None = None,
      ) -> types.Shape:
        del constants
        return tuple(input_shape)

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
      @types.check_layer
      def layer(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.Sequence:
        del training, constants
        return x.astype(xp.float32)

      @override
      @types.check_layer_with_emits
      def layer_with_emits(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> tuple[types.Sequence, types.Emits]:
        del training, constants
        return x.astype(xp.float32), ()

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
        return x.astype(xp.float32), state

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
        del training, constants
        return x.astype(xp.float32), state, ()

    layer = MismatchedDTypeLayer()
    float_x = sl.Sequence.from_values(xp.zeros((1, 2, 3), dtype=xp.float32))
    self.assertEqual(layer.layer(float_x, training=False).dtype, xp.float32)

    int_x = sl.Sequence.from_values(xp.zeros((1, 2, 3), dtype=xp.int32))
    for call_fn in (
        lambda: layer.layer(int_x, training=False),
        lambda: layer.layer_with_emits(int_x, training=False),
        lambda: layer.step(int_x, (), training=False),
        lambda: layer.step_with_emits(int_x, (), training=False),
    ):
      with self.assertRaisesRegex(
          ValueError, 'dtype does not match get_output_spec'
      ):
        call_fn()


if __name__ == '__main__':
  test_utils.main()
