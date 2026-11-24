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
"""Tests for Dense MLX sequence layers."""

import dataclasses
from typing import Any, override

from absl.testing import parameterized
from mlx import nn
import mlx.core as mx
import mlx.utils
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import dense
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import dense_behaviors as spec


def _extract_mlx_dense_params(layer: Any) -> dict[str, Any]:
  if isinstance(layer, dense.Dense):
    assert layer.linear is not None
    weight = layer.linear.weight
    assert isinstance(weight, mx.array)
    params: dict[str, Any] = {'kernel': mx.transpose(weight)}
    if 'bias' in layer.linear:
      params['bias'] = layer.linear.bias
    return params
  if isinstance(layer, dense.EinsumDense):
    assert layer.kernel is not None
    params = {'kernel': layer.kernel}
    if layer.bias is not None:
      params['bias'] = layer.bias
    return params
  raise TypeError(f'Unsupported dense layer: {type(layer)}')


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests MLX dense ModuleSpec conformance."""

  def test_reexports(self):
    self.assertIs(sl.Dense, dense.Dense)
    self.assertIs(sl.EinsumDense, dense.EinsumDense)


# (name, config factory, flattened public parameter names).
_CONFIG_CASES = (
    (
        'dense',
        lambda: sl.Dense.Config(features=8, bias_init=sl.initializers.normal()),
        ['linear.weight', 'linear.bias'],
    ),
    (
        'einsum_dense',
        lambda: sl.EinsumDense.Config(
            equation='...a,ab->...b',
            output_shape=(8,),
            bias_axes='b',
            bias_init=sl.initializers.normal(),
        ),
        ['kernel', 'bias'],
    ),
)


class ConstructionTest(test_utils.SequenceLayerTest):
  """Tests MLX-specific construction and public parameter visibility."""

  @parameterized.named_parameters(*_CONFIG_CASES)
  def test_config_only_init(self, make_config, unused_param_names):
    config = make_config()
    cls: Any = type(config.make())
    self.assertFalse(hasattr(cls, 'from_config'))
    self.assertFalse(hasattr(cls, 'to_quantized'))
    config_fields = {
        f.name: getattr(config, f.name)
        for f in dataclasses.fields(config)
        if f.init
    }
    with self.assertRaises(TypeError):
      cls(**config_fields)
    self.assertEqual(cls(config).config, config.make().config)

  @parameterized.named_parameters(*_CONFIG_CASES)
  def test_public_parameters_visible(self, make_config, param_names):
    layer = self.init_layer(make_config().make(), self.random_sequence(2, 3, 4))
    flat = dict(mlx.utils.tree_flatten(layer.parameters()))
    self.assertCountEqual(flat.keys(), param_names)

  @parameterized.named_parameters(*_CONFIG_CASES)
  def test_sequential_builds_draw_distinct_weights_unless_reseeded(
      self, make_config, unused_param_names
  ):
    x = self.random_sequence(2, 3, 4)
    mx.random.seed(101)
    first = _extract_mlx_dense_params(self.init_layer(make_config().make(), x))
    second = _extract_mlx_dense_params(self.init_layer(make_config().make(), x))
    mx.random.seed(101)
    reseeded = _extract_mlx_dense_params(
        self.init_layer(make_config().make(), x)
    )
    for name in ('kernel', 'bias'):
      self.assertNotAllEqual(first[name], second[name])
      self.assertAllEqual(first[name], reseeded[name])


class DenseTest(test_utils.SequenceLayerTest, spec.DenseTest):
  """Test behavior of MLX Dense layer."""

  @override
  def dense_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_dense_params(layer)

  def test_nn_quantize_swaps_linear_and_runs(self):
    layer = sl.Dense.Config(
        features=16,
        use_bias=True,
        compute_dtype=mx.bfloat16,
        activation=nn.silu,
    ).make()
    x = self.random_sequence(2, 4, 32, dtype=mx.bfloat16)
    layer = self.init_layer(layer, x)
    y_fp = layer.layer(x, training=False)

    nn.quantize(layer, group_size=32, bits=4)
    self.assertIsInstance(layer.linear, nn.QuantizedLinear)
    y_q = layer.layer(x, training=False)
    state = layer.get_initial_state(x.shape[0], x.channel_spec, training=False)
    y_step, _ = layer.step(x, state, training=False)
    self.assertSequencesClose(y_q, y_step, atol=5e-2, rtol=5e-2)
    self.assertEqual(y_q.dtype, mx.bfloat16)
    self.assertEqual(y_q.shape, y_fp.shape)

    # Zero-length input through QuantizedLinear must also succeed.
    x_empty = types.Sequence(
        mx.zeros((2, 0, 32), dtype=mx.bfloat16),
        mx.zeros((2, 0), dtype=mx.bool_),
    )
    y_empty = layer.layer(x_empty, training=False)
    self.assertEqual(y_empty.shape, (2, 0, 16))
    self.assertEqual(y_empty.dtype, mx.bfloat16)

  def test_nn_quantize_preserves_masked_sequence(self):
    layer = sl.Dense.Config(
        features=16,
        use_bias=False,
        activation=None,
        compute_dtype=mx.bfloat16,
    ).make()
    x = self.random_sequence(
        2, 4, 32, random_mask=True, dtype=mx.bfloat16
    ).mask_invalid()
    self.assertIsInstance(x, sl.MaskedSequence)
    layer = self.init_layer(layer, x)

    nn.quantize(layer, group_size=32, bits=4)
    self.assertIsInstance(layer.linear, nn.QuantizedLinear)
    y = layer.layer(x, training=False)
    self.assertIsInstance(y, sl.MaskedSequence)
    self.assertAllEqual(y.values, y.mask_invalid().values)


class EinsumDenseTest(test_utils.SequenceLayerTest, spec.EinsumDenseTest):
  """Test behavior of MLX EinsumDense layer."""

  @override
  def dense_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_dense_params(layer)


if __name__ == '__main__':
  test_utils.main()
