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
"""Shared behavior test suite for normalization sequence layers."""

# pylint: disable=abstract-method

import abc
from collections.abc import Mapping
import itertools
from typing import Any, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import normalization as spec


def _to_np_f64(xp: Any, arr: Any) -> np.ndarray:
  """Converts a backend array (including bfloat16) to float64 NumPy."""
  if hasattr(arr, 'dtype') and arr.dtype in (xp.bfloat16, xp.float16):
    arr = arr.astype(xp.float32)
  return np.asarray(arr, dtype=np.float64)


def _grad_tol(xp: Any, param_dt: Any, input_dt: Any) -> float:
  """Returns gradient tolerance matching JAX `get_grad_tols`."""
  return 1e-5 if param_dt == xp.float32 and input_dt == xp.float32 else 1e-1


def _contract_tol(xp: Any, expected_dt: Any) -> float:
  """Returns step-vs-layer tolerance for `expected_dt`."""
  return {xp.bfloat16: 2e-2, xp.float16: 5e-3}.get(expected_dt, 1e-5)


def _reduce_axes(ndim: int, axes: Any) -> tuple[int, ...]:
  """Returns the non-negative axes of an `ndim` array named in `axes`."""
  return tuple(a for a in range(ndim) if a in axes or a - ndim in axes)


def _expanded_mask(x: Any) -> np.ndarray:
  """Returns `x.mask` as a NumPy bool array broadcastable to `x.values`."""
  mask = np.asarray(x.mask, dtype=bool)
  return mask.reshape(mask.shape + (1,) * (x.values.ndim - 2))


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for normalization ModuleSpec protocol."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class BaseNormalizationTest(test_utils_spec.SequenceLayerTest):
  """Base class for shared normalization behavior tests."""

  # Axes that `make_config(axis=...)` rejects for `[2, 3, 5]` inputs.
  INVALID_AXES: tuple[Any, ...] = (0, 1, -3, -2, 3, -4)

  @abc.abstractmethod
  def norm_params(self, layer: Any) -> dict[str, Any]:
    """Returns layer arrays keyed by `'scale'`, `'bias'`, `'mean'`, `'var'`."""

  @abc.abstractmethod
  def make_config(self, **kwargs: Any) -> Any:
    """Returns the layer's Config built from `kwargs` and required fields."""

  def _assert_dtype_contract(
      self,
      config: Any,
      shape: tuple[int, ...],
      input_dt: Any,
      param_dt: Any,
      expected_params: Mapping[str, tuple[tuple[int, ...], Any]],
      *,
      training: bool = False,
  ) -> None:
    """Checks parameters and the layer contract for `config` on `input_dt`.

    Args:
      config: The layer config to test, using the default initializers.
      shape: The input shape.
      input_dt: The input dtype.
      param_dt: The config's `param_dtype`, which sets gradient tolerances.
      expected_params: Maps each expected parameter name to (shape, dtype).
      training: Whether to verify the contract in training mode.
    """
    inputs = self.random_sequence(*shape, dtype=input_dt, random_mask=True)
    layer = self.init_layer(config.make(), inputs)
    params = self.norm_params(layer)
    self.assertCountEqual(params.keys(), expected_params.keys())
    default_values = {'scale': 1.0, 'bias': 0.0, 'mean': 0.0, 'var': 1.0}
    for key, (param_shape, param_dtype) in expected_params.items():
      self.assertEqual(tuple(params[key].shape), param_shape)
      self.assertEqual(params[key].dtype, param_dtype)
      np.testing.assert_array_equal(
          _to_np_f64(self.xp, params[key]),
          np.full(param_shape, default_values[key]),
          err_msg=key,
      )

    tol = _contract_tol(self.xp, input_dt)
    grad_tol = _grad_tol(self.xp, param_dt, input_dt)
    y = self.verify_contract(
        layer,
        inputs,
        training=training,
        atol=tol,
        rtol=tol,
        grad_atol=grad_tol,
        grad_rtol=grad_tol,
    )
    self.assertEqual(y.dtype, input_dt)

  def test_invalid_axis(self):
    x = self.random_sequence(2, 3, 5)
    for bad_axis in self.INVALID_AXES:
      with self.subTest(axis=bad_axis):
        l = self.make_config(axis=bad_axis).make()
        with self.assertRaises(ValueError):
          l.get_output_shape(x.channel_shape)
        with self.assertRaises(ValueError):
          self.init_layer(l, x)
    self.init_layer(self.make_config(axis=2).make(), x)

  def test_validation_bounds_and_dtypes(self):
    with self.assertRaises(ValueError):
      self.make_config(epsilon=-1e-6)
    # Zero is a valid epsilon.
    self.make_config(epsilon=0.0)

    layer = self.make_config().make()
    with self.assertRaises(ValueError):
      layer.get_output_shape((0,))

    for bad_dt in (self.xp.int32, self.xp.bool_, self.xp.complex64):
      with self.assertRaises(ValueError):
        layer.get_output_dtype(bad_dt)
      x_bad = self.sl.Sequence(
          self.xp.zeros((2, 3, 4), dtype=bad_dt),
          self.xp.array([[True, True, True], [True, True, True]]),
      )
      with self.assertRaises(ValueError):
        self.init_layer(self.make_config().make(), x_bad)

  def test_layer_properties_and_output_spec_before_init(self):
    l = self.make_config(name='norm').make()
    x = self.random_sequence(2, 3, 4, 6, dtype=self.xp.bfloat16)
    out_spec = l.get_output_spec(x.channel_spec)
    self.assertEqual(out_spec.shape, (4, 6))
    self.assertEqual(out_spec.dtype, self.xp.bfloat16)

    l = self.init_layer(l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'norm')
    self.assertEqual(l.get_output_shape_for_sequence(x), (4, 6))

  def test_zero_length(self):
    l = self.make_config().make()
    l = self.init_layer(l, self.random_sequence(2, 3, 6))
    y_empty = l.layer(self.random_sequence(2, 0, 6), training=False)
    self.assertEqual(y_empty.values.shape, (2, 0, 6))
    self.assertEqual(y_empty.mask.shape, (2, 0))


class BaseMultiAxisNormalizationTest(BaseNormalizationTest):
  """Shared tests for normalizations over one or more channel axes."""

  INVALID_AXES = (
      0,
      1,
      -2,
      3,
      [],
      [0],
      [1],
      [-1, -2],
      [5],
      [-4],
      [2, 2],
      [2, -1],
  )

  def test_config_hashable_with_list_axis(self):
    config = self.make_config(axis=[-1, -2])
    self.assertEqual(config.axis, (-1, -2))
    self.assertIsInstance(hash(config), int)


class L2NormalizeTest(BaseMultiAxisNormalizationTest):
  """Shared behavior tests for L2Normalize."""

  @override
  def make_config(self, **kwargs: Any) -> Any:
    return self.sl.L2Normalize.Config(**kwargs)

  @parameterized.parameters(
      itertools.product(
          (False, True),
          [
              ((2, 10, 3), [-1]),
              ((2, 3, 5, 9), [-1]),
              ((2, 3, 5, 9), [-2]),
              ((2, 3, 5, 9), [-1, -2]),
          ],
      )
  )
  def test_l2_normalization(self, training, shape_axes):
    shape, axes = shape_axes
    epsilon = 1e-12
    l = self.sl.L2Normalize.Config(axis=axes, epsilon=epsilon).make()
    x = self.random_sequence(*shape, random_mask=True)
    l = self.init_layer(l, x)
    self.assertEmpty(self.norm_params(l))

    y = self.verify_contract(l, x, training=training).mask_invalid()
    v_f64 = _to_np_f64(self.xp, x.values)
    sum_sq = np.sum(
        np.square(v_f64), axis=_reduce_axes(len(shape), axes), keepdims=True
    )
    expected = np.where(
        _expanded_mask(x), v_f64 / np.sqrt(sum_sq + epsilon), 0.0
    )
    self.assertAllClose(
        _to_np_f64(self.xp, y.values), expected, atol=1e-5, rtol=1e-5
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(input=True),
      config=(
          dict(training=True),
          dict(epsilon=1.0),
      ),
  )
  def test_l2_normalization_dtypes(self, input_dtype, config):
    config = dict(config)
    training = config.pop('training', False)
    self._assert_dtype_contract(
        self.sl.L2Normalize.Config(axis=[-1, -2], **config),
        (2, 3, 4, 8),
        input_dtype(self.xp),
        self.xp.float32,
        {},
        training=training,
    )


class LayerNormalizationTest(BaseMultiAxisNormalizationTest):
  """Shared behavior tests for LayerNormalization."""

  @override
  def make_config(self, **kwargs: Any) -> Any:
    return self.sl.LayerNormalization.Config(**kwargs)

  @parameterized.parameters(
      itertools.product(
          (False, True),
          [
              ((2, 10, 4), [-1], (4,)),
              ((2, 3, 5, 4), [-1], (4,)),
              ((2, 3, 4, 9), [-2], (4,)),
              ((2, 3, 4, 8), [-1, -2], (4, 8)),
          ],
      )
  )
  def test_layer_normalization(self, training, shape_axes):
    shape, axes, expected_param_shape = shape_axes
    l = self.sl.LayerNormalization.Config(axis=axes).make()
    x = self.random_sequence(*shape, random_mask=True)
    l = self.init_layer(l, x)

    params = self.norm_params(l)
    self.assertCountEqual(params.keys(), ['scale', 'bias'])
    self.assertEqual(tuple(params['scale'].shape), expected_param_shape)
    self.assertEqual(tuple(params['bias'].shape), expected_param_shape)

    y = self.verify_contract(l, x, training=training).mask_invalid()
    reduce_axes = _reduce_axes(len(shape), axes)
    y_np = _to_np_f64(self.xp, y.values)
    mean = np.mean(y_np, axis=reduce_axes)
    var = np.var(y_np, axis=reduce_axes)
    self.assertAllClose(mean, np.zeros_like(mean), rtol=1e-6, atol=1e-6)
    mask_np = np.asarray(y.mask, dtype=np.float64)
    mask_np = mask_np.reshape(
        mask_np.shape + (1,) * (len(mean.shape) - len(mask_np.shape))
    )
    self.assertAllClose(
        var, np.broadcast_to(mask_np, mean.shape), rtol=1e-4, atol=1e-4
    )

  def test_custom_initializers_and_numpy_oracle(self):
    l = self.sl.LayerNormalization.Config(
        axis=[-1, -2],
        epsilon=1e-5,
        scale_init=self.sl.initializers.normal(stddev=0.5),
        bias_init=self.sl.initializers.normal(stddev=0.3),
    ).make()
    x = self.random_sequence(2, 4, 3, 5, random_mask=True)
    l = self.init_layer(l, x)
    y = l.layer(x, training=False).mask_invalid()
    params = self.norm_params(l)
    s_f64 = _to_np_f64(self.xp, params['scale']).reshape(1, 1, 3, 5)
    b_f64 = _to_np_f64(self.xp, params['bias']).reshape(1, 1, 3, 5)
    v_f64 = _to_np_f64(self.xp, x.values)
    mean = np.mean(v_f64, axis=(2, 3), keepdims=True)
    var = np.mean(np.square(v_f64 - mean), axis=(2, 3), keepdims=True)
    normed = (v_f64 - mean) / np.sqrt(var + 1e-5) * s_f64 + b_f64
    expected = np.where(_expanded_mask(x), normed, 0.0)
    self.assertAllClose(
        _to_np_f64(self.xp, y.values), expected, atol=1e-5, rtol=1e-5
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(param=True, input=True),
      config=(
          dict(training=True),
          dict(epsilon=1.0),
          dict(use_bias=False),
          dict(use_scale=False),
          dict(use_bias=False, use_scale=False),
          dict(reductions_in_at_least_fp32=False),
      ),
  )
  def test_layer_normalization_dtypes(self, param_dtype, input_dtype, config):
    param_dt = param_dtype(self.xp)
    config = dict(config)
    training = config.pop('training', False)
    layer_config = self.sl.LayerNormalization.Config(
        axis=[-1, -2], param_dtype=param_dt, **config
    )
    self._assert_dtype_contract(
        layer_config,
        (2, 3, 4, 8),
        input_dtype(self.xp),
        param_dt,
        {
            key: ((4, 8), param_dt)
            for key in ('scale', 'bias')
            if getattr(layer_config, f'use_{key}')
        },
        training=training,
    )


class RMSNormalizationTest(BaseMultiAxisNormalizationTest):
  """Shared behavior tests for RMSNormalization."""

  @override
  def make_config(self, **kwargs: Any) -> Any:
    return self.sl.RMSNormalization.Config(**kwargs)

  @parameterized.parameters(
      itertools.product(
          (False, True),
          [
              ((2, 10, 3), [-1], (3,)),
              ((2, 3, 5, 9), [-1], (9,)),
              ((2, 3, 5, 9), [-2], (5,)),
              ((2, 3, 5, 9), [-1, -2], (5, 9)),
          ],
      )
  )
  def test_rms_normalization(self, training, shape_axes):
    shape, axes, expected_param_shape = shape_axes
    epsilon = 1e-1
    l = self.sl.RMSNormalization.Config(axes, epsilon=epsilon).make()
    x = self.random_sequence(*shape, random_mask=True)
    l = self.init_layer(l, x)

    params = self.norm_params(l)
    self.assertCountEqual(params.keys(), ['scale'])
    self.assertEqual(tuple(params['scale'].shape), expected_param_shape)

    y = self.verify_contract(l, x, training=training).mask_invalid()
    v_f64 = _to_np_f64(self.xp, x.values)
    x_ss = np.mean(
        np.square(v_f64), axis=_reduce_axes(len(shape), axes), keepdims=True
    )
    expected = np.where(_expanded_mask(x), v_f64 / np.sqrt(x_ss + epsilon), 0.0)
    self.assertAllClose(
        _to_np_f64(self.xp, y.values), expected, atol=1e-5, rtol=1e-5
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(param=True, input=True),
      config=(
          dict(training=True),
          dict(epsilon=1.0),
          dict(use_scale=False),
          dict(reductions_in_at_least_fp32=False),
      ),
  )
  def test_rms_normalization_dtypes(self, param_dtype, input_dtype, config):
    param_dt = param_dtype(self.xp)
    config = dict(config)
    training = config.pop('training', False)
    layer_config = self.sl.RMSNormalization.Config(
        axis=[-1, -2], param_dtype=param_dt, **config
    )
    self._assert_dtype_contract(
        layer_config,
        (2, 3, 4, 8),
        input_dtype(self.xp),
        param_dt,
        {'scale': ((4, 8), param_dt)} if layer_config.use_scale else {},
        training=training,
    )


class BatchNormalizationTest(BaseNormalizationTest):
  """Shared inference-mode behavior tests for BatchNormalization."""

  @override
  def make_config(self, **kwargs: Any) -> Any:
    return self.sl.BatchNormalization.Config(**kwargs)

  @parameterized.parameters(
      ((4, 10, 3), -1, (3,)),
      ((4, 3, 5, 9), -2, (5,)),
  )
  def test_batch_normalization_inference_and_step_training_error(
      self, shape, axis, expected_param_shape
  ):
    epsilon = 1e-3
    l = self.sl.BatchNormalization.Config(
        axis=axis,
        epsilon=epsilon,
        scale_init=self.sl.initializers.normal(stddev=0.5),
        bias_init=self.sl.initializers.normal(stddev=0.2),
    ).make()
    x = self.random_sequence(*shape, random_mask=True)
    l = self.init_layer(l, x)

    state = l.get_initial_state(
        batch_size=shape[0], input_spec=x.channel_spec, training=True
    )
    with self.assertRaises(ValueError):
      l.step(x[:, :1], state, training=True)

    y_test = self.verify_contract(l, x, training=False).mask_invalid()
    params = self.norm_params(l)
    self.assertCountEqual(params.keys(), ['scale', 'bias', 'mean', 'var'])
    for k in ('scale', 'bias', 'mean', 'var'):
      self.assertEqual(tuple(params[k].shape), expected_param_shape)

    expanded = [1] * len(shape)
    expanded[axis] = shape[axis]
    s_f64 = _to_np_f64(self.xp, params['scale']).reshape(expanded)
    b_f64 = _to_np_f64(self.xp, params['bias']).reshape(expanded)
    m_f64 = _to_np_f64(self.xp, params['mean']).reshape(expanded)
    v_f64 = _to_np_f64(self.xp, params['var']).reshape(expanded)
    x_f64 = _to_np_f64(self.xp, x.values)
    expected = np.where(
        _expanded_mask(x),
        s_f64 * (x_f64 - m_f64) / np.sqrt(epsilon + v_f64) + b_f64,
        0.0,
    )
    self.assertAllClose(
        _to_np_f64(self.xp, y_test.values), expected, atol=1e-5, rtol=1e-5
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(param=True, input=True),
      config=(
          dict(epsilon=1.0),
          dict(use_bias=False),
          dict(use_scale=False),
          dict(use_bias=False, use_scale=False),
          dict(use_fast_variance=False),
      ),
  )
  def test_batch_normalization_dtypes(self, param_dtype, input_dtype, config):
    param_dt = param_dtype(self.xp)
    layer_config = self.sl.BatchNormalization.Config(
        axis=-2, param_dtype=param_dt, **config
    )
    stats = {key: ((5,), self.xp.float32) for key in ('mean', 'var')}
    self._assert_dtype_contract(
        layer_config,
        (4, 3, 5, 9),
        input_dtype(self.xp),
        param_dt,
        stats | {
            key: ((5,), param_dt)
            for key in ('scale', 'bias')
            if getattr(layer_config, f'use_{key}')
        },
    )


class GroupNormalizationTest(BaseNormalizationTest):
  """Shared behavior tests for GroupNormalization."""

  @override
  def make_config(self, **kwargs: Any) -> Any:
    kwargs.setdefault('num_groups', 1)
    return self.sl.GroupNormalization.Config(**kwargs)

  def test_invalid_groups(self):
    with self.assertRaises(ValueError):
      self.sl.GroupNormalization.Config(num_groups=0)
    with self.assertRaises(ValueError):
      self.sl.GroupNormalization.Config(num_groups=-2)

    x = self.random_sequence(2, 3, 5)
    l = self.sl.GroupNormalization.Config(num_groups=2).make()
    with self.assertRaises(ValueError):
      l.get_output_shape(x.channel_shape)
    with self.assertRaises(ValueError):
      self.init_layer(l, x)

  def test_receptive_field_and_supports_step(self):
    l_non_cum = self.sl.GroupNormalization.Config(
        num_groups=2, cumulative=False
    ).make()
    self.assertFalse(l_non_cum.supports_step)
    self.assertEqual(l_non_cum.receptive_field_per_step, {0: (-np.inf, np.inf)})
    self.assertEqual(l_non_cum.receptive_field, (-np.inf, np.inf))

    l_cum = self.sl.GroupNormalization.Config(
        num_groups=2, cumulative=True
    ).make()
    self.assertTrue(l_cum.supports_step)
    self.assertEqual(l_cum.receptive_field_per_step, {0: (-np.inf, 0)})
    self.assertEqual(l_cum.receptive_field, (-np.inf, 0))

    x = self.random_sequence(2, 4, 6)
    l_non_cum = self.init_layer(l_non_cum, x)
    with self.assertRaises(ValueError):
      l_non_cum.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      l_non_cum.step(x[:, :1], (), training=False)

  @parameterized.parameters(
      itertools.product(
          [
              ((4, 6, 6), -1, 3, (6,)),
              ((4, 6, 5, 6), -2, 5, (5,)),
              ((4, 6, 5, 6), -2, 1, (5,)),
          ],
          (False, True),
      )
  )
  def test_group_normalization(self, shape_axes, cumulative):
    shape, axis, num_groups, expected_param_shape = shape_axes
    epsilon = 1e-6
    l = self.sl.GroupNormalization.Config(
        num_groups=num_groups,
        cumulative=cumulative,
        axis=axis,
        epsilon=epsilon,
    ).make()
    x = self.random_sequence(*shape, random_mask=True)
    l = self.init_layer(l, x)

    y = self.verify_contract(
        l, x, training=True, grad_rtol=1e-5, grad_atol=1e-4
    ).mask_invalid()
    y_test = self.verify_contract(
        l, x, training=False, grad_rtol=1e-5, grad_atol=1e-4
    ).mask_invalid()
    self.assertSequencesEqual(y, y_test)

    params = self.norm_params(l)
    self.assertCountEqual(params.keys(), ['scale', 'bias'])
    self.assertEqual(tuple(params['scale'].shape), expected_param_shape)
    self.assertEqual(tuple(params['bias'].shape), expected_param_shape)

    norm_axis = axis + len(shape) if axis < 0 else axis
    axis_dim = shape[norm_axis]
    group_size = axis_dim // num_groups
    expanded_param_shape = [1] * len(shape)
    expanded_param_shape[norm_axis] = axis_dim
    s_f64 = _to_np_f64(self.xp, params['scale']).reshape(expanded_param_shape)
    b_f64 = _to_np_f64(self.xp, params['bias']).reshape(expanded_param_shape)

    v_f64 = _to_np_f64(self.xp, x.values)
    mask_np = np.asarray(x.mask, dtype=bool)
    mask_exp_full = _expanded_mask(x)
    v_masked = np.where(mask_exp_full, v_f64, 0.0)
    grouped_shape = (
        list(shape[:norm_axis])
        + [num_groups, group_size]
        + list(shape[norm_axis + 1 :])
    )
    v_grouped = v_masked.reshape(grouped_shape)
    mask_grouped = mask_np.reshape(
        mask_np.shape + (1,) * (len(grouped_shape) - 2)
    )

    if cumulative:
      # Independent float64 NumPy cumulative masked-moments oracle per step t.
      reduce_within_step = tuple(
          a for a in range(len(grouped_shape)) if a not in (0, 1, norm_axis)
      )
      non_bt_count = int(
          np.prod([grouped_shape[a] for a in reduce_within_step])
      )
      normed_grouped = np.zeros_like(v_grouped)
      acc_sum_v = np.zeros(
          [
              grouped_shape[a] if a in (0, norm_axis) else 1
              for a in range(len(grouped_shape))
          ],
          dtype=np.float64,
      )
      acc_cnt_v = np.zeros_like(acc_sum_v)
      acc_sum_vv = np.zeros_like(acc_sum_v)
      for t in range(shape[1]):
        step_v = v_grouped[:, t : t + 1]
        step_m = mask_grouped[:, t : t + 1]
        acc_sum_v = acc_sum_v + np.sum(
            step_v, axis=reduce_within_step, keepdims=True
        )
        acc_cnt_v = acc_cnt_v + (
            np.sum(
                step_m.astype(np.float64),
                axis=reduce_within_step,
                keepdims=True,
            )
            * non_bt_count
        )
        denom = np.maximum(acc_cnt_v, 1.0)
        mean_t = acc_sum_v / denom
        sq_diff = np.where(step_m, np.square(step_v - mean_t), 0.0)
        acc_sum_vv = acc_sum_vv + np.sum(
            sq_diff, axis=reduce_within_step, keepdims=True
        )
        var_t = acc_sum_vv / denom
        normed_grouped[:, t : t + 1] = (step_v - mean_t) / np.sqrt(
            var_t + epsilon
        )
    else:
      reduce_dims = tuple(
          a for a in range(len(grouped_shape)) if a not in (0, norm_axis)
      )
      non_bt_count = int(
          np.prod([grouped_shape[a] for a in reduce_dims if a != 1])
      )
      sum_v = np.sum(v_grouped, axis=reduce_dims, keepdims=True)
      cnt = (
          np.sum(
              mask_grouped.astype(np.float64), axis=reduce_dims, keepdims=True
          )
          * non_bt_count
      )
      denom = np.maximum(cnt, 1.0)
      mean = sum_v / denom
      var = (
          np.sum(
              np.where(mask_grouped, np.square(v_grouped - mean), 0.0),
              axis=reduce_dims,
              keepdims=True,
          )
          / denom
      )
      normed_grouped = (v_grouped - mean) / np.sqrt(var + epsilon)
    expected = np.where(
        mask_exp_full, normed_grouped.reshape(shape) * s_f64 + b_f64, 0.0
    )
    self.assertAllClose(
        _to_np_f64(self.xp, y.values), expected, atol=1e-4, rtol=1e-4
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(param=True, input=True),
      config=(
          dict(epsilon=1.0),
          dict(cumulative=True),
          dict(use_bias=False),
          dict(use_scale=False),
          dict(use_bias=False, use_scale=False),
      ),
      training=(False, True),
  )
  def test_group_normalization_dtypes(
      self, param_dtype, input_dtype, config, training
  ):
    param_dt = param_dtype(self.xp)
    layer_config = self.sl.GroupNormalization.Config(
        num_groups=5, axis=-2, param_dtype=param_dt, **config
    )
    self._assert_dtype_contract(
        layer_config,
        (4, 6, 5, 4),
        input_dtype(self.xp),
        param_dt,
        {
            key: ((5,), param_dt)
            for key in ('scale', 'bias')
            if getattr(layer_config, f'use_{key}')
        },
        training=training,
    )

  @override
  def test_zero_length(self):
    for cumulative in (False, True):
      with self.subTest(cumulative=cumulative):
        l = self.sl.GroupNormalization.Config(
            num_groups=4, cumulative=cumulative
        ).make()
        x_all_invalid = self.sl.MaskedSequence(
            self.xp.zeros((1, 3, 8), dtype=self.xp.float32),
            self.xp.zeros((1, 3), dtype=self.xp.bool_),
        )
        l = self.init_layer(l, x_all_invalid)
        y_invalid = l.layer(x_all_invalid, training=False).mask_invalid()
        self.assertSequencesEqual(x_all_invalid, y_invalid)

        x_empty = self.random_sequence(2, 0, 8)
        y_empty = l.layer(x_empty, training=False)
        self.assertEqual(y_empty.values.shape, (2, 0, 8))
        self.assertEqual(y_empty.mask.shape, (2, 0))


class ZeroInputStabilityTest(test_utils_spec.SequenceLayerTest):
  """Checks for finite outputs and gradients on all-zero inputs."""

  @abc.abstractmethod
  def loss_and_grads(self, layer: Any, x: Any, num_repeats: int) -> list[Any]:
    """Returns the loss of `layer` applied `num_repeats` times and its grads.

    Args:
      layer: An initialized layer.
      x: The input sequence.
      num_repeats: How many times to apply `layer.layer(..., training=True)` in
        a row, starting from `x`.

    Returns:
      The sum of the masked final output values, followed by its gradients
      with respect to each trainable parameter and `x.values`.
    """

  def assert_finite_zero_input_gradients(self, config: Any) -> None:
    """Checks finite loss and gradients on zeros for a `scale`-only config."""
    x = self.sl.Sequence(
        self.xp.zeros((2, 3, 8), dtype=self.xp.float32),
        self.xp.array([[True] * 3] * 2),
    )
    layer = self.init_layer(config.make(), x)
    # Without a zero-safe gradient at zero moments, each application scales
    # the input gradient by about 1 / sqrt(epsilon) = 1e16, so the stacked
    # gradient overflows float32.
    leaves = self.loss_and_grads(layer, x, num_repeats=10)
    # The loss, the scale gradient, and the input gradient.
    self.assertLen(leaves, 3)
    for leaf in leaves:
      self.assertTrue(np.all(np.isfinite(_to_np_f64(self.xp, leaf))))

  @parameterized.named_parameters(
      (
          'layer_norm',
          lambda sl: sl.LayerNormalization.Config(
              epsilon=1e-32, use_bias=False
          ),
      ),
      ('rms_norm', lambda sl: sl.RMSNormalization.Config(epsilon=1e-32)),
      # TODO(b/589973022): Fix BatchNormalization stability with all zero input.
      # (
      #     'batch_norm',
      #     lambda sl: sl.BatchNormalization.Config(
      #         epsilon=1e-32, use_bias=False
      #     ),
      # ),
      (
          'group_norm',
          lambda sl: sl.GroupNormalization.Config(
              num_groups=2, epsilon=1e-32, use_bias=False
          ),
      ),
      (
          'group_norm_cumulative',
          lambda sl: sl.GroupNormalization.Config(
              num_groups=2, epsilon=1e-32, cumulative=True, use_bias=False
          ),
      ),
  )
  def test_zero_input_gradient(self, make_config):
    self.assert_finite_zero_input_gradients(make_config(self.sl))
