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
"""Tests for normalization MLX sequence layers."""

from absl.testing import absltest
import mlx.core as mx
import numpy as np
from sequence_layers.mlx import normalization
from sequence_layers.mlx import test_utils
from sequence_layers.specs import normalization_behaviors as spec_normalization_behaviors


class L2NormalizeTest(
    test_utils.SequenceLayerTest,
    spec_normalization_behaviors.L2NormalizeTest,
):

  def test_from_config(self):
    import sequence_layers.mlx
    from sequence_layers.jax import normalization as jax_norm

    config = jax_norm.L2Normalize.Config()
    mlx_layer = config.make(backend='mlx')
    self.assertIsInstance(mlx_layer, normalization.L2Normalize)
    self.verify_contract(mlx_layer, (8,))


class RMSNormalizationTest(
    test_utils.SequenceLayerTest,
    spec_normalization_behaviors.RMSNormalizationTest,
):

  def test_no_scale(self):
    layer = normalization.RMSNormalization(use_scale=False)
    self.verify_contract(layer, (8,))

  def test_from_config(self):
    import sequence_layers.mlx
    from sequence_layers.jax import normalization as jax_norm

    config = jax_norm.RMSNormalization.Config()
    mlx_layer = config.make(backend='mlx')
    self.assertIsInstance(mlx_layer, normalization.RMSNormalization)
    self.verify_contract(mlx_layer, (8,))


class LayerNormalizationTest(
    test_utils.SequenceLayerTest,
    spec_normalization_behaviors.LayerNormalizationTest,
):

  def test_no_affine(self):
    layer = normalization.LayerNormalization(use_scale=False, use_bias=False)
    self.verify_contract(layer, (8,))

  def test_from_config(self):
    import sequence_layers.mlx
    from sequence_layers.jax import normalization as jax_norm

    config = jax_norm.LayerNormalization.Config()
    mlx_layer = config.make(backend='mlx')
    self.assertIsInstance(mlx_layer, normalization.LayerNormalization)
    self.verify_contract(mlx_layer, (8,))


class BatchNormalizationTest(
    test_utils.SequenceLayerTest,
    spec_normalization_behaviors.BatchNormalizationTest,
):

  def test_no_affine(self):
    layer = normalization.BatchNormalization(use_scale=False, use_bias=False)
    self.verify_contract(layer, (8,))

  def test_normalizes(self):
    layer = normalization.BatchNormalization(use_scale=False, use_bias=False)
    # Set known running stats.
    layer._ensure_initialized((1, 1, 4))
    layer._running_mean = mx.array([1.0, 2.0, 3.0, 4.0])
    layer._running_var = mx.array([1.0, 1.0, 1.0, 1.0])
    values = mx.array([[[1.0, 2.0, 3.0, 4.0]]])
    mask = mx.ones((1, 1), dtype=mx.bool_)
    x = type(test_utils.random_sequence(1, 1, 4))(values, mask)
    y = layer.layer(x, training=False)
    # (x - mean) / sqrt(var + eps) should be ~0
    np.testing.assert_allclose(y.values, np.zeros((1, 1, 4)), atol=1e-3)

  def test_scale_and_bias(self):
    layer = normalization.BatchNormalization()
    layer._ensure_initialized((1, 1, 4))
    layer._running_mean = mx.zeros((4,))
    layer._running_var = mx.ones((4,))
    layer._scale = mx.array([2.0, 2.0, 2.0, 2.0])
    layer._bias = mx.array([1.0, 1.0, 1.0, 1.0])
    values = mx.array([[[1.0, 0.0, -1.0, 2.0]]])
    mask = mx.ones((1, 1), dtype=mx.bool_)
    x = type(test_utils.random_sequence(1, 1, 4))(values, mask)
    y = layer.layer(x, training=False)
    # (x - 0) / sqrt(1 + 0.001) * 2 + 1
    scale = 2.0 / float(mx.sqrt(mx.array(1.001)))
    expected = np.array([[[
        1.0 * scale + 1.0,
        0.0 * scale + 1.0,
        -1.0 * scale + 1.0,
        2.0 * scale + 1.0,
    ]]])
    np.testing.assert_allclose(y.values, expected, atol=1e-5)

  def test_from_config(self):
    import sequence_layers.mlx
    from sequence_layers.jax import normalization as jax_norm

    config = jax_norm.BatchNormalization.Config()
    mlx_layer = config.make(backend='mlx')
    self.assertIsInstance(mlx_layer, normalization.BatchNormalization)
    self.verify_contract(mlx_layer, (8,))


class GroupNormalizationTest(test_utils.SequenceLayerTest):

  def test_layer(self):
    layer = normalization.GroupNormalization(num_groups=2)
    self.verify_contract(layer, (8,))

  def test_no_affine(self):
    layer = normalization.GroupNormalization(
        num_groups=4, use_scale=False, use_bias=False
    )
    self.verify_contract(layer, (8,))

  def test_num_groups_must_divide(self):
    layer = normalization.GroupNormalization(num_groups=3)
    with self.assertRaises(ValueError):
      layer.layer(test_utils.random_sequence(1, 2, 8), training=False)

  def test_from_config(self):
    import sequence_layers.mlx
    from sequence_layers.jax import normalization as jax_norm

    config = jax_norm.GroupNormalization.Config(num_groups=2)
    mlx_layer = config.make(backend='mlx')
    self.assertIsInstance(mlx_layer, normalization.GroupNormalization)
    self.verify_contract(mlx_layer, (8,))


if __name__ == '__main__':
  absltest.main()
