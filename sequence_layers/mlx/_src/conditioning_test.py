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
"""Tests for conditioning MLX sequence layers."""

from typing import Any, override

import mlx.core as mx
import mlx.utils
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.specs._src import conditioning_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests MLX conditioning ModuleSpec conformance."""


class ConstructionTest(test_utils.SequenceLayerTest):
  """Tests MLX validation of weights assigned before the first call."""

  def test_preloaded_weights_with_wrong_shape_raise(self):
    x = self.random_sequence(2, 3, 4)
    constants = {'c': self.random_sequence(2, 3, 5)}
    config = sl.Conditioning.Config(
        'c',
        sl.Conditioning.Projection.LINEAR,
        sl.Conditioning.Combination.ADD,
    )
    # The LINEAR projection from 5 to 4 channels needs a (5, 4) kernel and a
    # (4,) bias.
    for name, kernel_shape, bias_shape in (
        ('kernel', (5, 3), (4,)),
        ('bias', (5, 4), (3,)),
    ):
      with self.subTest(name):
        layer = config.make()
        layer.kernel = mx.zeros(kernel_shape, dtype=mx.float32)
        layer.bias = mx.zeros(bias_shape, dtype=mx.float32)
        with self.assertRaisesRegex(ValueError, f'has {name} shape'):
          layer.layer(x, training=False, constants=constants)


class ConditioningTest(test_utils.SequenceLayerTest, spec.ConditioningTest):

  @override
  def conditioning_params(self, layer: Any) -> dict[str, Any]:
    return dict(mlx.utils.tree_flatten(layer.parameters()))


if __name__ == '__main__':
  test_utils.main()
