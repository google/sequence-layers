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

from typing import Any, override
from unittest import mock

from absl.testing import parameterized
import mlx.core as mx
import mlx.nn as mlx_nn
import mlx.utils
import numpy as np
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import normalization
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import normalization_behaviors as spec


def _extract_mlx_norm_params(layer: Any) -> dict[str, Any]:
  params: dict[str, Any] = {}
  for key in ('scale', 'bias', 'mean', 'var'):
    val = getattr(layer, key, None)
    if val is not None:
      params[key] = val
  return params


def _loss_and_grads(
    layer: Any,
    x: types.Sequence,
    *,
    training: bool,
    num_repeats: int = 1,
    cotangent: mx.array | None = None,
) -> tuple[mx.array, dict[str, mx.array], mx.array]:
  """Returns a loss of `layer` on `x` and its parameter and input gradients.

  Args:
    layer: An initialized layer.
    x: The input sequence.
    training: Whether to run the layer in training mode.
    num_repeats: How many times to apply `layer` in a row, starting from `x`.
    cotangent: Weights for the masked output values in the loss, or None for a
      plain sum.

  Returns:
    The float32 loss `sum(cotangent * y)` on the masked output `y`, the
    gradients keyed by trainable parameter name, and the gradient for
    `x.values`.
  """
  params = layer.trainable_parameters()

  def loss_fn(params: Any, values: mx.array) -> mx.array:
    layer.update(params)
    y = types.Sequence(values, x.mask)
    for _ in range(num_repeats):
      y = layer.layer(y, training=training)
    y_values = y.mask_invalid().values.astype(mx.float32)
    if cotangent is not None:
      y_values = y_values * cotangent
    return mx.sum(y_values)

  loss, (param_grads, x_grad) = mx.value_and_grad(loss_fn, argnums=(0, 1))(
      params, x.values
  )
  layer.update(params)
  mx.eval(loss, param_grads, x_grad)
  return loss, dict(mlx.utils.tree_flatten(param_grads)), x_grad


def _to_np_f32(arr: mx.array) -> np.ndarray:
  return np.array(arr.astype(mx.float32))


def _assert_all_finite(*arrays: mx.array) -> None:
  for arr in arrays:
    np.testing.assert_array_equal(np.isfinite(_to_np_f32(arr)), True)


# Maps a test name to the layer class with an `mx.fast` kernel and its name.
_FAST_PATH_LAYERS = {
    'layer_norm': (sl.LayerNormalization, 'layer_norm'),
    'rms_norm': (sl.RMSNormalization, 'rms_norm'),
}


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests MLX normalization ModuleSpec conformance."""

  def test_reexports(self):
    self.assertIs(sl.BatchNormalization, normalization.BatchNormalization)
    self.assertIs(sl.GroupNormalization, normalization.GroupNormalization)
    self.assertIs(sl.L2Normalize, normalization.L2Normalize)
    self.assertIs(sl.LayerNormalization, normalization.LayerNormalization)
    self.assertIs(sl.RMSNormalization, normalization.RMSNormalization)


class ConstructionTest(test_utils.SequenceLayerTest):
  """Tests MLX construction, public parameters, and reload stability."""

  def test_config_only_init(self):
    for config in (
        normalization.L2Normalize.Config(),
        normalization.LayerNormalization.Config(),
        normalization.RMSNormalization.Config(),
        normalization.BatchNormalization.Config(),
        normalization.GroupNormalization.Config(num_groups=2),
    ):
      cls: Any = type(config.make())
      with self.subTest(layer=cls.__name__):
        self.assertFalse(hasattr(cls, 'from_config'))
        with self.assertRaises(TypeError):
          cls(axis=-1)
        self.assertIs(cls(config).config, config)

  def test_public_parameters_and_frozen_batch_stats(self):
    x = self.random_sequence(2, 3, 6)
    for config, expected_params, expected_trainable in (
        (sl.L2Normalize.Config(), [], []),
        (sl.LayerNormalization.Config(), ['scale', 'bias'], ['scale', 'bias']),
        (sl.RMSNormalization.Config(), ['scale'], ['scale']),
        (
            sl.GroupNormalization.Config(num_groups=2),
            ['scale', 'bias'],
            ['scale', 'bias'],
        ),
        (
            sl.BatchNormalization.Config(),
            ['scale', 'bias', 'mean', 'var'],
            ['scale', 'bias'],
        ),
    ):
      with self.subTest(layer=type(config).__qualname__):
        layer = self.init_layer(config.make(), x)
        self.assertCountEqual(
            dict(mlx.utils.tree_flatten(layer.parameters())).keys(),
            expected_params,
        )
        self.assertCountEqual(
            dict(mlx.utils.tree_flatten(layer.trainable_parameters())).keys(),
            expected_trainable,
        )
        layer.unfreeze()
        self.assertCountEqual(
            dict(mlx.utils.tree_flatten(layer.trainable_parameters())).keys(),
            expected_trainable,
        )

  def test_layer_norm_use_scale_false_use_bias_true_persists_loaded_bias(self):
    # Loaded bias must survive subsequent calls when use_scale is False.
    ln = sl.LayerNormalization.Config(use_scale=False, use_bias=True).make()
    x = self.random_sequence(2, 3, 4)
    ln = self.init_layer(ln, x)
    custom_bias = mx.array([10.0, -20.0, 30.0, -40.0], dtype=mx.float32)
    ln.bias = custom_bias
    y = ln.layer(x, training=False)
    np.testing.assert_array_equal(np.array(ln.bias), np.array(custom_bias))
    self.assertGreater(float(mx.max(mx.abs(y.values))), 15.0)

  @parameterized.named_parameters(
      (
          'layer_norm',
          lambda: sl.LayerNormalization.Config(
              scale_init=sl.initializers.normal(),
              bias_init=sl.initializers.normal(),
          ),
          ('scale', 'bias'),
      ),
      (
          'rms_norm',
          lambda: sl.RMSNormalization.Config(
              scale_init=sl.initializers.normal()
          ),
          ('scale',),
      ),
      (
          'batch_norm',
          lambda: sl.BatchNormalization.Config(
              scale_init=sl.initializers.normal(),
              bias_init=sl.initializers.normal(),
          ),
          ('scale', 'bias'),
      ),
      (
          'group_norm',
          lambda: sl.GroupNormalization.Config(
              num_groups=2,
              scale_init=sl.initializers.normal(),
              bias_init=sl.initializers.normal(),
          ),
          ('scale', 'bias'),
      ),
  )
  def test_sequential_builds_draw_distinct_weights_unless_reseeded(
      self, make_config, param_names
  ):
    x = self.random_sequence(2, 3, 6)
    mx.random.seed(123)
    first = _extract_mlx_norm_params(self.init_layer(make_config().make(), x))
    second = _extract_mlx_norm_params(self.init_layer(make_config().make(), x))
    mx.random.seed(123)
    reseeded = _extract_mlx_norm_params(
        self.init_layer(make_config().make(), x)
    )
    for name in param_names:
      self.assertNotAllEqual(first[name], second[name])
      self.assertAllEqual(first[name], reseeded[name])


class L2NormalizeTest(test_utils.SequenceLayerTest, spec.L2NormalizeTest):

  @override
  def norm_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_norm_params(layer)


class LayerNormalizationTest(
    test_utils.SequenceLayerTest, spec.LayerNormalizationTest
):

  @override
  def norm_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_norm_params(layer)


class RMSNormalizationTest(
    test_utils.SequenceLayerTest, spec.RMSNormalizationTest
):

  @override
  def norm_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_norm_params(layer)


class FastPathTest(test_utils.SequenceLayerTest):
  """Tests the `mx.fast` kernels and the slow-path warning."""

  @parameterized.product(layer=tuple(_FAST_PATH_LAYERS), training=(False, True))
  def test_fast_path_used_on_last_axis(self, layer, training):
    cls, fast_fn = _FAST_PATH_LAYERS[layer]
    for input_dtype in (mx.float32, mx.bfloat16, mx.float16):
      with self.subTest(dtype=input_dtype):
        l = cls.Config(
            axis=-1, epsilon=1e-5, reductions_in_at_least_fp32=True
        ).make()
        x = self.random_sequence(2, 4, 8, dtype=input_dtype, random_mask=True)
        with mock.patch.object(
            mx.fast, fast_fn, wraps=getattr(mx.fast, fast_fn)
        ) as fast:
          y = l.layer(x, training=training)
          self.assertEqual(fast.call_count, 1)
        self.assertEqual(y.dtype, input_dtype)
        loss, param_grads, x_grad = _loss_and_grads(l, x, training=training)
        self.assertCountEqual(param_grads, _extract_mlx_norm_params(l))
        _assert_all_finite(loss, x_grad, *param_grads.values())

  @parameterized.product(
      layer=tuple(_FAST_PATH_LAYERS),
      dtype=(mx.float32, mx.bfloat16, mx.float16),
      training=(False, True),
  )
  def test_fast_path_matches_slow_path(self, layer, dtype, training):
    # Normalizing `[B, T, 1, C]` over `axis=(-2, -1)` matches normalizing
    # `[B, T, C]` over `axis=-1`, but runs the manual path.
    cls, _ = _FAST_PATH_LAYERS[layer]
    inits = dict(scale_init=sl.initializers.normal(stddev=0.5))
    if cls is sl.LayerNormalization:
      inits['bias_init'] = sl.initializers.normal(stddev=0.2)
    x = self.random_sequence(2, 4, 8, dtype=dtype, random_mask=True)
    x_slow = types.Sequence(x.values[:, :, None, :], x.mask)
    fast = self.init_layer(cls.Config(axis=-1, epsilon=1e-5, **inits).make(), x)
    slow = cls.Config(axis=(-2, -1), epsilon=1e-5).make()
    for key, value in _extract_mlx_norm_params(fast).items():
      setattr(slow, key, value.reshape(1, -1))
    cotangent = mx.array(
        np.random.default_rng(0).normal(size=x.values.shape), dtype=mx.float32
    )

    y_fast = fast.layer(x, training=training).mask_invalid().values
    y_slow = slow.layer(x_slow, training=training).mask_invalid().values
    _, param_grads_fast, x_grad_fast = _loss_and_grads(
        fast, x, training=training, cotangent=cotangent
    )
    _, param_grads_slow, x_grad_slow = _loss_and_grads(
        slow, x_slow, training=training, cotangent=cotangent[:, :, None, :]
    )
    self.assertCountEqual(param_grads_fast, param_grads_slow)
    pairs = {
        'y': (y_fast, y_slow),
        'x_grad': (x_grad_fast, x_grad_slow),
        **{
            f'{key}_grad': (param_grads_fast[key], param_grads_slow[key])
            for key in param_grads_fast
        },
    }
    # On CPU the paths agree to within 2e-8; the bfloat16 and float16
    # tolerances allow about 2 ulps at magnitude 2 for fused GPU kernels.
    tol = {mx.float32: 1e-5, mx.bfloat16: 3e-2, mx.float16: 4e-3}[dtype]
    for name, (fast_value, slow_value) in pairs.items():
      fast_np = _to_np_f32(fast_value)
      slow_np = _to_np_f32(slow_value).reshape(fast_np.shape)
      np.testing.assert_allclose(
          fast_np, slow_np, atol=tol, rtol=tol, err_msg=name
      )

  @parameterized.named_parameters(
      (
          'layer_norm',
          sl.LayerNormalization,
          'layer_norm',
          '_WARNED_LAYER_NORM_SLOW_PATH',
      ),
      (
          'rms_norm',
          sl.RMSNormalization,
          'rms_norm',
          '_WARNED_RMS_NORM_SLOW_PATH',
      ),
  )
  def test_slow_path_warns_once(self, cls, fast_fn, warned_flag):
    x_4d = self.random_sequence(2, 3, 4, 5)
    x_3d = self.random_sequence(2, 3, 5)
    with mock.patch.object(normalization, warned_flag, False):
      with self.assertLogs(normalization._LOG, level='WARNING') as logs:
        cls.Config(axis=(-2, -1)).make().layer(x_4d, training=False)
        cls.Config(axis=-1, epsilon=0.0).make().layer(x_3d, training=False)
        cls.Config(axis=-1, reductions_in_at_least_fp32=False).make().layer(
            x_3d, training=False
        )
      self.assertLen(logs.output, 1)
      self.assertIn(f'mx.fast.{fast_fn}', logs.output[0])


class BatchNormalizationTest(
    test_utils.SequenceLayerTest, spec.BatchNormalizationTest
):

  @override
  def norm_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_norm_params(layer)

  @parameterized.named_parameters(
      ('3d_fast_var', (4, 6, 3), -1, True),
      ('3d_two_pass', (4, 6, 3), -1, False),
      ('4d_axis_m2_fast_var', (3, 4, 5, 7), -2, True),
      ('4d_axis_m2_two_pass', (3, 4, 5, 7), -2, False),
  )
  def test_layer_training_true_outputs_and_running_stats(
      self, shape, axis, use_fast_variance
  ):
    momentum = 0.8
    epsilon = 1e-3
    bn = sl.BatchNormalization.Config(
        axis=axis,
        momentum=momentum,
        epsilon=epsilon,
        use_fast_variance=use_fast_variance,
        scale_init=sl.initializers.normal(stddev=0.5),
        bias_init=sl.initializers.normal(stddev=0.2),
    ).make()
    x = self.random_sequence(*shape, random_mask=True)
    bn = self.init_layer(bn, x)
    assert bn.mean is not None and bn.var is not None
    assert bn.scale is not None and bn.bias is not None
    prev_mean = np.array(bn.mean, dtype=np.float64)
    prev_var = np.array(bn.var, dtype=np.float64)

    y = bn.layer(x, training=True).mask_invalid()

    # Independent float64 NumPy oracle over masked valid entries.
    norm_axis = axis + len(shape) if axis < 0 else axis
    reduce_axes = tuple(ax for ax in range(len(shape)) if ax != norm_axis)
    x_np = np.array(x.values, dtype=np.float64)
    mask_np = np.broadcast_to(
        np.asarray(x.mask, dtype=bool).reshape(
            x.mask.shape + (1,) * (len(shape) - 2)
        ),
        shape,
    )
    batch_mean = np.mean(x_np, axis=reduce_axes, where=mask_np, keepdims=True)
    batch_var = np.mean(
        np.square(x_np - batch_mean),
        axis=reduce_axes,
        where=mask_np,
        keepdims=True,
    )
    bcast = [1] * len(shape)
    bcast[norm_axis] = shape[norm_axis]
    s_np = np.array(bn.scale, dtype=np.float64).reshape(bcast)
    b_np = np.array(bn.bias, dtype=np.float64).reshape(bcast)
    expected_y = np.where(
        mask_np,
        s_np * (x_np - batch_mean) / np.sqrt(batch_var + epsilon) + b_np,
        0.0,
    )
    np.testing.assert_allclose(
        np.array(y.values, dtype=np.float64), expected_y, rtol=1e-5, atol=1e-5
    )

    expected_mean = momentum * prev_mean + (
        1.0 - momentum
    ) * batch_mean.reshape(-1)
    expected_var = momentum * prev_var + (1.0 - momentum) * batch_var.reshape(
        -1
    )
    np.testing.assert_allclose(
        np.array(bn.mean, dtype=np.float64), expected_mean, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.array(bn.var, dtype=np.float64), expected_var, rtol=1e-5, atol=1e-5
    )
    self.assertCountEqual(
        dict(mlx.utils.tree_flatten(bn.trainable_parameters())).keys(),
        ['scale', 'bias'],
    )

  def test_layer_training_true_all_masked_preserves_stats_with_finite_grads(
      self,
  ):
    bn = sl.BatchNormalization.Config(momentum=0.5, epsilon=1e-3).make()
    x_init = self.random_sequence(2, 4, 3)
    bn = self.init_layer(bn, x_init)
    init_mean = mx.array([0.5, -1.0, 2.0], dtype=mx.float32)
    init_var = mx.array([0.25, 1.5, 4.0], dtype=mx.float32)
    bn.mean = init_mean
    bn.var = init_var

    x_masked = types.Sequence(
        mx.ones((2, 4, 3), dtype=mx.float32) * 5.0,
        mx.zeros((2, 4), dtype=mx.bool_),
    )
    y = bn.layer(x_masked, training=True)
    mx.eval(y.values, bn.mean, bn.var)
    self.assertTrue(bool(mx.all(mx.isfinite(y.values))))
    np.testing.assert_array_equal(np.array(bn.mean), np.array(init_mean))
    np.testing.assert_array_equal(np.array(bn.var), np.array(init_var))

    def param_loss(model: sl.BatchNormalization) -> mx.array:
      return mx.sum(model.layer(x_masked, training=True).mask_invalid().values)

    def input_loss(vals: mx.array) -> mx.array:
      y = bn.layer(types.Sequence(vals, x_masked.mask), training=True)
      return mx.sum(y.mask_invalid().values)

    loss, grads = mlx_nn.value_and_grad(bn, param_loss)(bn)
    in_loss, in_grad = mx.value_and_grad(input_loss)(x_masked.values)
    flat_grads = dict(mlx.utils.tree_flatten(grads))
    self.assertCountEqual(flat_grads.keys(), ['scale', 'bias'])
    for leaf in (loss, in_loss, in_grad, *flat_grads.values()):
      self.assertTrue(bool(mx.all(mx.isfinite(leaf))))

  @parameterized.product(valid=(False, True), use_fast_variance=(False, True))
  def test_layer_training_true_zero_variance_zero_epsilon_finite(
      self, valid, use_fast_variance
  ):
    # Each channel is constant, so the batch variance is exactly 0, both over
    # the valid steps and over the zeroed steps of an all-masked batch.
    bn = sl.BatchNormalization.Config(
        epsilon=0.0, use_fast_variance=use_fast_variance
    ).make()
    x = types.Sequence(
        mx.broadcast_to(mx.array([2.0, -1.0, 0.5]), (2, 4, 3)),
        mx.full((2, 4), valid),
    )
    bn = self.init_layer(bn, x)
    y = bn.layer(x, training=True)
    loss, param_grads, x_grad = _loss_and_grads(bn, x, training=True)
    self.assertCountEqual(param_grads, ['scale', 'bias'])
    _assert_all_finite(y.values, loss, x_grad, *param_grads.values())

  def test_loaded_stats_with_wrong_channel_count_raise(self):
    # Without scale/bias, no other reshape catches the mismatch.
    bn = sl.BatchNormalization.Config(use_scale=False, use_bias=False).make()
    bn.mean = mx.zeros((1,), dtype=mx.float32)
    bn.var = mx.ones((1,), dtype=mx.float32)
    with self.assertRaisesRegex(ValueError, "'mean' of shape"):
      bn.layer(self.random_sequence(2, 3, 4), training=False)

  def test_layer_training_true_zero_length_preserves_stats(self):
    bn = sl.BatchNormalization.Config(momentum=0.5).make()
    x_init = self.random_sequence(2, 3, 4)
    bn = self.init_layer(bn, x_init)
    init_mean = mx.array([0.1, 0.2, 0.3, 0.4], dtype=mx.float32)
    init_var = mx.array([1.1, 1.2, 1.3, 1.4], dtype=mx.float32)
    bn.mean = init_mean
    bn.var = init_var
    x_empty = self.random_sequence(2, 0, 4)
    y_empty = bn.layer(x_empty, training=True)
    self.assertEqual(y_empty.values.shape, (2, 0, 4))
    np.testing.assert_array_equal(np.array(bn.mean), np.array(init_mean))
    np.testing.assert_array_equal(np.array(bn.var), np.array(init_var))


class GroupNormalizationTest(
    test_utils.SequenceLayerTest, spec.GroupNormalizationTest
):

  @override
  def norm_params(self, layer: Any) -> dict[str, Any]:
    return _extract_mlx_norm_params(layer)


class ZeroInputStabilityTest(
    test_utils.SequenceLayerTest, spec.ZeroInputStabilityTest
):

  @override
  def loss_and_grads(
      self, layer: Any, x: types.Sequence, num_repeats: int
  ) -> list[mx.array]:
    loss, param_grads, x_grad = _loss_and_grads(
        layer, x, training=True, num_repeats=num_repeats
    )
    return [loss, *param_grads.values(), x_grad]


if __name__ == '__main__':
  test_utils.main()
