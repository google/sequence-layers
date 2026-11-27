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
"""Tests for `sequence_layers.mlx` pooling layers."""

from sequence_layers.mlx import test_utils
from sequence_layers.specs._src import pooling_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class Pooling1DTest(test_utils.SequenceLayerTest, spec.Pooling1DTest):
  pass


class Pooling2DTest(test_utils.SequenceLayerTest, spec.Pooling2DTest):

  def test_int8_large_spatial_pool_masked_average_no_overflow(self):
    # Temporal pool_size=1 skips mx.sum widening on the mask while
    # spatial_count=130 exceeds int8 max (127); casting mask to y_sum.dtype
    # keeps mask_sum in int32 so mask_sum * 130 does not overflow.
    int8 = self.random_sequence(1, 1, 1, dtype='int8').dtype
    # Row 0: 129 * 5 + 6 = 651 -> 651 // 130 = 5.
    # Row 1: 100 * (-2) + 30 * (-1) = -230 -> -230 // 130 = -2 (floor).
    # Row 2: invalid timestep -> masked to 0.
    row0 = [[5]] * 129 + [[6]]
    row1 = [[-2]] * 100 + [[-1]] * 30
    row2 = [[7]] * 130
    x = test_utils.Sequence(
        self.xp.array([[row0, row1, row2]], dtype=int8),
        self.xp.array([[True, True, False]], dtype=self.xp.bool_),
    ).mask_invalid()
    layer = self.sl.AveragePooling2D.Config(
        pool_size=(1, 130),
        time_padding='causal',
        spatial_padding='valid',
        masked_average=True,
    ).make()
    y = self.verify_contract(
        layer,
        x,
        training=False,
        test_gradients=False,
        test_receptive_field=False,
    )
    expected = test_utils.Sequence(
        self.xp.array([[[[5]], [[-2]], [[0]]]], dtype=int8),
        self.xp.array([[True, True, False]], dtype=self.xp.bool_),
    )
    self.assertEqual(y.dtype, int8)
    self.assertSequencesEqual(y, expected)


class ReceptiveFieldTest(test_utils.SequenceLayerTest, spec.ReceptiveFieldTest):
  pass


class ValidationTest(test_utils.SequenceLayerTest, spec.ValidationTest):
  pass


if __name__ == '__main__':
  test_utils.main()
