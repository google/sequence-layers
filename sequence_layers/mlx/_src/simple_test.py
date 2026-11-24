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
"""Tests for simple MLX sequence layers."""

from absl.testing import parameterized
import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.specs._src import simple_behaviors as spec


def _to_numpy(values: mx.array) -> np.ndarray:
  """Converts to NumPy, upcasting bfloat16 (which NumPy lacks) to float32."""
  if values.dtype == mx.bfloat16:
    values = values.astype(mx.float32)
  return np.array(values)


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class ConstructionTest(test_utils.SequenceLayerTest):
  """Tests that `Layer(config)` and `config.make()` agree."""

  @parameterized.parameters(
      (sl.Abs, sl.Abs.Config()),
      (sl.Add, sl.Add.Config(1.0)),
      (sl.Cast, sl.Cast.Config(mx.int32)),
      (sl.CheckpointName, sl.CheckpointName.Config('checkpoint')),
      (sl.Downsample1D, sl.Downsample1D.Config(2)),
      (sl.Dropout, sl.Dropout.Config(0.5)),
      (sl.Elu, sl.Elu.Config()),
      (sl.Embedding, sl.Embedding.Config(4, 3)),
      (sl.Exp, sl.Exp.Config()),
      (sl.ExpandDims, sl.ExpandDims.Config(0)),
      (sl.Flatten, sl.Flatten.Config()),
      (sl.GatedUnit, sl.GatedUnit.Config(None, None)),
      (sl.Gelu, sl.Gelu.Config()),
      (sl.Identity, sl.Identity.Config()),
      (sl.Lambda, sl.Lambda.Config(lambda v: v)),
      (sl.LeakyRelu, sl.LeakyRelu.Config()),
      (sl.Log, sl.Log.Config()),
      (sl.Logging, sl.Logging.Config()),
      (sl.MaskInvalid, sl.MaskInvalid.Config()),
      (sl.OneHot, sl.OneHot.Config(3)),
      (sl.Relu, sl.Relu.Config()),
      (sl.Reshape, sl.Reshape.Config((2,))),
      (sl.Scale, sl.Scale.Config(2.0)),
      (sl.Sigmoid, sl.Sigmoid.Config()),
      (sl.Softmax, sl.Softmax.Config()),
      (sl.Softplus, sl.Softplus.Config()),
      (sl.Squeeze, sl.Squeeze.Config()),
      (sl.Swish, sl.Swish.Config()),
      (sl.Tanh, sl.Tanh.Config()),
      (sl.Transpose, sl.Transpose.Config()),
      (sl.Upsample1D, sl.Upsample1D.Config(2)),
      (sl.Upsample2D, sl.Upsample2D.Config(2)),
  )
  def test_make(self, layer_cls, config):
    layer = config.make()
    self.assertIsInstance(layer, layer_cls)
    self.assertEqual(layer.config, config)
    self.assertEqual(layer_cls(config).config, config)

  @parameterized.parameters(
      (sl.GatedLinearUnit, None, mx.sigmoid),
      (sl.GatedTanhUnit, mx.tanh, mx.sigmoid),
  )
  def test_gated_unit_make(self, layer_cls, feature, gate):
    # As in JAX, these wrap a GatedUnit.Config with fixed activations.
    config = layer_cls.Config(name='gated')
    expected_config = sl.GatedUnit.Config(feature, gate, name='gated')
    layer = config.make()
    direct = layer_cls(config)
    self.assertIsInstance(layer, layer_cls)
    self.assertIsInstance(direct, layer_cls)
    self.assertEqual(layer.config, expected_config)
    self.assertEqual(direct.config, expected_config)
    x = self.random_sequence(2, 3, 6)
    self.assertSequencesEqual(
        direct.layer(x, training=False), layer.layer(x, training=False)
    )


class IdentityTest(test_utils.SequenceLayerTest, spec.IdentityTest):
  pass


class PointwiseMathTest(test_utils.SequenceLayerTest, spec.PointwiseMathTest):

  def test_log_masked_grad(self):
    layer = sl.Log.Config().make()
    values = mx.array([[[2.0, 4.0], [0.0, 0.0]]], dtype=mx.float32)
    mask = mx.array([[True, False]])

    def loss_fn(v):
      y = layer.layer(sl.MaskedSequence(v, mask), training=False)
      return mx.sum(y.mask_invalid().values)

    grad = mx.grad(loss_fn)(values)
    np.testing.assert_allclose(
        np.array(grad),
        np.array([[[0.5, 0.25], [0.0, 0.0]]], dtype=np.float32),
    )


class CastTest(test_utils.SequenceLayerTest, spec.CastTest):

  def test_mlx_dtype(self):
    layer = sl.Cast.Config(mx.bfloat16).make()
    x = self.random_sequence(2, 3, 4)
    self.assertEqual(layer.get_output_dtype(x.dtype), mx.bfloat16)
    self.assertEqual(layer.layer(x, training=False).dtype, mx.bfloat16)


class ScaleTest(test_utils.SequenceLayerTest, spec.ScaleTest):
  pass


class AddTest(test_utils.SequenceLayerTest, spec.AddTest):
  pass


class MaskInvalidTest(test_utils.SequenceLayerTest, spec.MaskInvalidTest):
  pass


class GatedUnitTest(test_utils.SequenceLayerTest, spec.GatedUnitTest):

  @parameterized.parameters(sl.GatedLinearUnit, sl.GatedTanhUnit)
  def test_rejects_complex64(self, layer_cls):
    layer = layer_cls.Config().make()
    with self.assertRaises(ValueError):
      layer.get_output_dtype(mx.complex64)
    x = self.random_sequence(2, 4, 6, dtype=mx.complex64)
    with self.assertRaises(ValueError):
      layer.layer(x, training=False)


class FlattenTest(test_utils.SequenceLayerTest, spec.FlattenTest):
  pass


class ReshapeTest(test_utils.SequenceLayerTest, spec.ReshapeTest):
  pass


class ExpandDimsTest(test_utils.SequenceLayerTest, spec.ExpandDimsTest):
  pass


class SqueezeTest(test_utils.SequenceLayerTest, spec.SqueezeTest):
  pass


class TransposeTest(test_utils.SequenceLayerTest, spec.TransposeTest):
  pass


class OneHotTest(test_utils.SequenceLayerTest, spec.OneHotTest):
  pass


class EmbeddingTest(test_utils.SequenceLayerTest, spec.EmbeddingTest):

  def test_parameters_initialized_in_init(self):
    dimension, num_embeddings = 8, 5
    layer = sl.Embedding.Config(
        dimension=dimension, num_embeddings=num_embeddings
    ).make()
    embedding = layer.parameters()['embedding']
    self.assertEqual(embedding.shape, (num_embeddings, dimension))
    self.assertEqual(embedding.dtype, mx.float32)

    x = self.random_sequence(2, 3, dtype=mx.int32, high=num_embeddings)
    y = layer.layer(x, training=False)
    expected = np.take(_to_numpy(embedding), _to_numpy(x.values), axis=0)
    expected *= _to_numpy(x.mask)[..., None]
    self.assertAllClose(y.mask_invalid().values, expected)

  def test_dtypes(self):
    layer = sl.Embedding.Config(
        dimension=3,
        num_embeddings=4,
        param_dtype=mx.float16,
        compute_dtype=mx.bfloat16,
    ).make()
    x = self.random_sequence(2, 3, dtype=mx.int32, high=4)
    y = layer.layer(x, training=False)
    self.assertEqual(layer.parameters()['embedding'].dtype, mx.float16)
    self.assertEqual(y.dtype, mx.bfloat16)


class DropoutTest(test_utils.SequenceLayerTest, spec.DropoutTest):

  def test_constructor(self):
    config = sl.Dropout.Config(rate=0.25, broadcast_dims=(1,), name='drop')
    self.assertEqual(sl.Dropout(config).config, config)
    self.assertEqual(config.make().config, config)

  @parameterized.parameters(
      mx.float32, mx.bfloat16, mx.int32, mx.int8, mx.bool_
  )
  def test_basic(self, dtype):
    mx.random.seed(1234)
    l = sl.Dropout.Config(rate=0.1, name='dropout').make()
    x = self.random_sequence(2, 13, 5, dtype=dtype)
    y_layer = l.layer(x, training=False)
    y_step, _ = l.step(x, (), training=False)
    for y in (y_layer, y_step):
      self.assertEqual(y.dtype, dtype)
      np.testing.assert_array_equal(_to_numpy(y.values), _to_numpy(x.values))
    y = l.layer(x, training=True)
    self.assertEqual(y.dtype, dtype)
    self.assertFalse(np.array_equal(_to_numpy(y.values), _to_numpy(x.values)))

  def test_rate_zero(self):
    l = sl.Dropout.Config(rate=0.0).make()
    x = self.random_sequence(2, 13, 5)
    self.assertSequencesEqual(l.layer(x, training=True), x)

  def test_rate_one(self):
    l = sl.Dropout.Config(rate=1.0).make()
    x = self.random_sequence(2, 13, 5)
    y = l.layer(x, training=True)
    self.assertAllEqual(y.values, mx.zeros_like(x.values))

  def test_broadcast_dims(self):
    mx.random.seed(1234)
    l = sl.Dropout.Config(rate=0.5, broadcast_dims=(0,)).make()
    x = sl.Sequence(mx.ones((2, 13, 5)), mx.ones((2, 13), dtype=mx.bool_))
    y = np.array(l.layer(x, training=True).values)
    # One mask for all batch items; kept values are scaled by 1 / keep_prob.
    np.testing.assert_array_equal(y[0], y[1])
    self.assertEqual(set(np.unique(y).tolist()), {0.0, 2.0})

  def test_integer_input(self):
    mx.random.seed(1234)
    l = sl.Dropout.Config(rate=0.5, broadcast_dims=(0,)).make()
    x = sl.Sequence.from_values(mx.ones((2, 13, 5), mx.int32))
    y = l.layer(x, training=True)
    self.assertEqual(y.dtype, mx.int32)
    self.assertEqual(set(np.unique(np.array(y.values)).tolist()), {0, 1})

  def test_apply_dropout(self):
    # Attention's dropout hook calls apply_dropout(weights, training=training).
    mx.random.seed(1234)
    l = sl.Dropout.Config(rate=0.5, broadcast_dims=(1,)).make()
    w = mx.random.uniform(low=0.5, high=1.0, shape=(2, 3, 4, 5))
    self.assertAllEqual(l.apply_dropout(w, training=False), w)
    self.assertAllEqual(
        l.apply_dropout(w, training=False, constants={'alpha': mx.array(0.5)}),
        w,
    )
    y = np.array(l.apply_dropout(w, training=True))
    kept = y != 0
    self.assertTrue(kept.any() and not kept.all())
    # The mask is shared along broadcast dim 1.
    np.testing.assert_array_equal(kept, np.repeat(kept[:, :1], 3, axis=1))
    np.testing.assert_allclose(y[kept], 2 * np.array(w)[kept], rtol=1e-6)

  def test_step_training_raises(self):
    # As in JAX: layer-wise and step-wise dropout masks would differ.
    l = sl.Dropout.Config(rate=0.5).make()
    x = self.random_sequence(2, 4, 5)
    with self.assertRaises(ValueError):
      l.step(x, (), training=True)


class Downsample1DTest(test_utils.SequenceLayerTest, spec.Downsample1DTest):
  pass


class Upsample1DTest(test_utils.SequenceLayerTest, spec.Upsample1DTest):
  pass


class Upsample2DTest(test_utils.SequenceLayerTest, spec.Upsample2DTest):
  pass


class CheckpointNameTest(test_utils.SequenceLayerTest, spec.CheckpointNameTest):
  pass


class LambdaTest(test_utils.SequenceLayerTest, spec.LambdaTest):
  """Tests MLX-specific Lambda behavior."""

  def test_expected_input_spec_bitcast(self):
    """A bitcasting, shape-dependent Lambda gets its output spec by probing."""
    fft_bins = 9
    num_audio_channels = 2

    def slice_and_bitcast(v: mx.array) -> mx.array:
      assert v.ndim in (3, 4)
      if v.ndim == 3:
        v = v[..., np.newaxis]
      if v.shape[3] == 1 and num_audio_channels > 1:
        v = mx.tile(v, [1, 1, 1, num_audio_channels])
      v = v.view(mx.float32)
      assert v.shape[2] == fft_bins, v.shape
      return v[:, :, :-1]

    layer = sl.Lambda.Config(
        slice_and_bitcast,
        expected_input_spec=sl.ShapeDType((fft_bins,), mx.complex64),
        # The stereo input below differs from expected_input_spec.
        validate_input_spec=False,
        mask_required=False,
    ).make()

    # 1. Mono channel shape (matches expected_input_spec.shape): the mono input
    # is tiled to 2 channels, each complex64 viewed as 2 float32s.
    self.assertEqual(layer.get_output_shape((fft_bins,)), (fft_bins - 1, 4))

    # 2. Stereo channel shape (uses the actual input_shape with
    # expected_input_spec.dtype).
    self.assertEqual(
        layer.get_output_shape((fft_bins, num_audio_channels)),
        (fft_bins - 1, 4),
    )

    # 3. Output dtype (uses expected_input_spec.shape with the actual
    # input_dtype).
    self.assertEqual(layer.get_output_dtype(mx.complex64), mx.float32)

    # 4. Output spec for stereo input.
    out_spec = layer.get_output_spec(
        sl.ShapeDType((fft_bins, num_audio_channels), mx.complex64)
    )
    self.assertEqual(out_spec.shape, (fft_bins - 1, 4))
    self.assertEqual(out_spec.dtype, mx.float32)

    # 5. Values on a complex64 sequence, against a NumPy bitcast.
    rng = np.random.default_rng(42)
    shape = (2, 3, fft_bins, num_audio_channels)
    raw = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex64
    )
    mask = np.array([[True, True, False], [True, False, True]])
    y = layer.layer(sl.Sequence(mx.array(raw), mx.array(mask)), training=False)
    self.assertEqual(y.dtype, mx.float32)
    np.testing.assert_array_equal(
        np.asarray(y.values), raw.view(np.float32)[:, :, :-1]
    )
    np.testing.assert_array_equal(np.asarray(y.mask), mask)

  def test_children_empty(self):
    layer = sl.Lambda.Config(
        lambda v: v * 2,
        expected_input_spec=sl.ShapeDType((4,), mx.float32),
    ).make()
    self.assertEqual(layer.children(), {})
    _ = layer.get_output_spec(sl.ShapeDType((4,), mx.float32))
    self.assertEqual(layer.children(), {})


class LoggingTest(test_utils.SequenceLayerTest, spec.LoggingTest):

  def test_name(self):
    self.assertEqual(sl.Logging.Config().make().name, 'Logging')


if __name__ == '__main__':
  test_utils.main()
