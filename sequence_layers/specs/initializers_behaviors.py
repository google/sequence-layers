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
"""Abstract tests for initializers."""

# pylint: disable=abstract-method

from typing import override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import initializers as initializers_spec
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import types as types_spec


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests that the initializers module implements `specs.initializers`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec):
    return {backend_sl.initializers: initializers_spec.ModuleSpec}


class InitializersTest(test_utils_spec.SequenceLayerTest):
  """Tests `sequence_layers.<backend>.initializers`."""

  def _sample(self, init: types_spec.Initializer, shape) -> np.ndarray:
    w = np.asarray(init(self.random_key(0), shape, self.xp.float32))
    self.assertEqual(w.shape, shape)
    self.assertEqual(w.dtype, np.float32)
    return w

  def _assert_max_abs_near(self, w: np.ndarray, bound: float):
    """Asserts that all samples lie within `bound` and some within 5% of it."""
    max_abs = float(np.max(np.abs(w)))
    self.assertLessEqual(max_abs, bound * (1 + 1e-4))
    self.assertGreater(max_abs, 0.95 * bound)

  @parameterized.parameters((4,), (4, 8), (2, 3, 5))
  def test_zeros_and_ones(self, *shape: int):
    inits = self.sl.initializers
    for name, init, value in (
        ('zeros', inits.zeros, 0.0),
        ('ones', inits.ones, 1.0),
        ('zeros_init', inits.zeros_init(), 0.0),
        ('ones_init', inits.ones_init(), 1.0),
    ):
      with self.subTest(name):
        np.testing.assert_array_equal(
            self._sample(init, shape), np.full(shape, value, np.float32)
        )

  @test_utils_spec.named_product(
      (
          ('zeros', lambda inits: inits.zeros),
          ('ones', lambda inits: inits.ones),
          ('normal', lambda inits: inits.normal()),
          ('uniform', lambda inits: inits.uniform()),
          ('truncated_normal', lambda inits: inits.truncated_normal()),
          ('lecun_normal', lambda inits: inits.lecun_normal()),
      ),
      (
          ('default', None),
          ('float16', lambda xp: xp.float16),
          ('bfloat16', lambda xp: xp.bfloat16),
      ),
  )
  def test_dtypes(self, make_init, get_dtype):
    init = make_init(self.sl.initializers)
    key, shape = self.random_key(0), (4, 8)
    if get_dtype is None:
      # Without a dtype, initializers return the backend's default float.
      self.assertEqual(init(key, shape).dtype, self.xp.zeros((1,)).dtype)
    else:
      dtype = get_dtype(self.xp)
      self.assertEqual(init(key, shape, dtype).dtype, dtype)

  def test_factory_dtype(self):
    """A factory's `dtype` is the default; a call-time `dtype` overrides it."""
    key, shape = self.random_key(0), (4, 8)
    xp, inits = self.xp, self.sl.initializers
    init = inits.uniform(dtype=xp.float16)
    self.assertEqual(init(key, shape).dtype, xp.float16)
    self.assertEqual(init(key, shape, xp.bfloat16).dtype, xp.bfloat16)
    self.assertEqual(
        inits.he_uniform(dtype=xp.bfloat16)(key, shape).dtype, xp.bfloat16
    )

  def test_defaults(self):
    inits = self.sl.initializers
    # Defaults: `normal(stddev=1e-2)`, `uniform(scale=1e-2)` on [0, scale)
    # with mean scale / 2, and `truncated_normal(stddev=1e-2)` on
    # [-2 * stddev, 2 * stddev].
    w = self._sample(inits.normal(), (100, 100))
    self.assertAlmostEqual(float(np.std(w)), 0.01, delta=0.0005)
    w = self._sample(inits.uniform(), (100, 100))
    self.assertGreaterEqual(float(np.min(w)), 0.0)
    self.assertLessEqual(float(np.max(w)), 0.01)
    self.assertAlmostEqual(float(np.mean(w)), 0.005, delta=0.0002)
    w = self._sample(inits.truncated_normal(), (100, 100))
    self._assert_max_abs_near(w, 0.02)

  def test_normal(self):
    w = self._sample(self.sl.initializers.normal(stddev=0.1), (100, 100))
    self.assertAlmostEqual(float(np.mean(w)), 0.0, delta=0.01)
    self.assertAlmostEqual(float(np.std(w)), 0.1, delta=0.005)

  def test_uniform(self):
    w = self._sample(self.sl.initializers.uniform(scale=0.5), (100, 100))
    self.assertTrue(np.all(w >= 0.0))
    self.assertTrue(np.all(w <= 0.5))
    self.assertAlmostEqual(float(np.mean(w)), 0.25, delta=0.01)  # scale / 2

  def test_truncated_normal(self):
    w = self._sample(
        self.sl.initializers.truncated_normal(stddev=0.1), (100, 100)
    )
    # `truncated_normal` scales a standard normal truncated to [-2, 2] by
    # `stddev`: bound = 2 * 0.1, std = 0.1 * c, where
    # c = scipy.stats.truncnorm.std(-2, 2) = 0.8796256610.
    self._assert_max_abs_near(w, 0.2)
    self.assertAlmostEqual(float(np.std(w)), 0.0879626, delta=0.0044)

  # Expected values for `variance_scaling`, derived by hand:
  # - var = scale / n, where n is fan_in, fan_out, (fan_in + fan_out) / 2 or
  #   sqrt(fan_in * fan_out). fan_in = in_size * receptive_field and
  #   fan_out = out_size * receptive_field, where receptive_field is the
  #   product of the axes outside in_axis, out_axis and batch_axis.
  # - 'uniform' samples [-sqrt(3 * var), sqrt(3 * var)].
  # - 'truncated_normal' samples [-2 * sqrt(var) / c, 2 * sqrt(var) / c], with
  #   c = scipy.stats.truncnorm.std(-2, 2) = 0.8796256610.
  # - 'normal' is unbounded, so the test checks for a sample beyond
  #   2.5 * sqrt(var), which neither bounded distribution reaches
  #   ('uniform' stops at 1.73 * sqrt(var), 'truncated_normal' at 2.27 *
  #   sqrt(var)).
  @parameterized.parameters(
      # fan_in = 50: var = 1 / 50; bound = 2 * sqrt(var) / c.
      ('fan_in', 'truncated_normal', 1.0, (50, 200), {}, 0.02, 0.321549),
      # fan_out = 200: var = 2 / 200.
      ('fan_out', 'normal', 2.0, (50, 200), {}, 0.01, None),
      # fan_avg = 125: var = 1 / 125; bound = sqrt(3 * var).
      ('fan_avg', 'uniform', 1.0, (50, 200), {}, 0.008, 0.154919),
      # fan_geo_avg = sqrt(25 * 400) = 100: var = 1 / 100.
      ('fan_geo_avg', 'normal', 1.0, (25, 400), {}, 0.01, None),
      # Swapped axes, fan_in = 400: var = 1 / 400.
      (
          'fan_in',
          'normal',
          1.0,
          (100, 400),
          {'in_axis': -1, 'out_axis': -2},
          0.0025,
          None,
      ),
      # receptive_field = 4, fan_in = 4 * 50 = 200: var = 1 / 200.
      ('fan_in', 'normal', 1.0, (4, 50, 60), {}, 0.005, None),
      # 1D with explicit axes, fan_in = 10000: var = 1 / 10000.
      (
          'fan_in',
          'normal',
          1.0,
          (10000,),
          {'in_axis': 0, 'out_axis': ()},
          0.0001,
          None,
      ),
  )
  def test_variance_scaling(
      self, mode, distribution, scale, shape, axes, expected_var, max_abs
  ):
    init = self.sl.initializers.variance_scaling(
        scale=scale, mode=mode, distribution=distribution, **axes
    )
    w = self._sample(init, shape)
    self.assertAlmostEqual(
        float(np.var(w)), expected_var, delta=expected_var * 0.1
    )
    if max_abs is None:
      self.assertGreater(
          float(np.max(np.abs(w))), 2.5 * float(np.sqrt(expected_var))
      )
    else:
      self._assert_max_abs_near(w, max_abs)

  def test_variance_scaling_rejects_1d(self):
    init = self.sl.initializers.lecun_normal()
    with self.assertRaises(ValueError):
      init(self.random_key(0), (8,), self.xp.float32)

  @parameterized.named_parameters(
      ('fan_in_truncated_normal', 'fan_in', (0, 8), 'truncated_normal'),
      ('fan_out_normal', 'fan_out', (8, 0), 'normal'),
      ('fan_avg_uniform', 'fan_avg', (0, 0), 'uniform'),
      ('fan_geo_avg_uniform', 'fan_geo_avg', (0, 8), 'uniform'),
  )
  def test_variance_scaling_zero_fan(self, mode, shape, distribution):
    init = self.sl.initializers.variance_scaling(
        scale=1.0, mode=mode, distribution=distribution
    )
    w = init(self.random_key(0), shape, self.xp.float32)
    self.assertEqual(w.shape, shape)
    self.assertEqual(w.dtype, self.xp.float32)

  # On a (50, 200) weight, using the formulas above test_variance_scaling:
  # glorot is fan_avg with scale 1 (var = 1 / 125), lecun is fan_in with
  # scale 1 (var = 1 / 50) and he is fan_in with scale 2 (var = 2 / 50).
  # '*_uniform' bound = sqrt(3 * var); '*_normal' bound = 2 * sqrt(var) / c.
  @parameterized.named_parameters(
      ('glorot_uniform', lambda inits: inits.glorot_uniform(), 0.008, 0.154919),
      ('glorot_normal', lambda inits: inits.glorot_normal(), 0.008, 0.203365),
      ('lecun_uniform', lambda inits: inits.lecun_uniform(), 0.02, 0.244949),
      ('lecun_normal', lambda inits: inits.lecun_normal(), 0.02, 0.321549),
      ('he_uniform', lambda inits: inits.he_uniform(), 0.04, 0.34641),
      ('he_normal', lambda inits: inits.he_normal(), 0.04, 0.454739),
  )
  def test_variance_scaling_factories(self, make_init, expected_var, max_abs):
    init = make_init(self.sl.initializers)
    w = self._sample(init, (50, 200))
    self.assertAlmostEqual(
        float(np.var(w)), expected_var, delta=expected_var * 0.1
    )
    self._assert_max_abs_near(w, max_abs)

  def test_initializer_type(self) -> None:
    inits = self.sl.initializers
    for name, init in (
        ('zeros', inits.zeros),
        ('ones', inits.ones),
        ('zeros_init', inits.zeros_init()),
        ('ones_init', inits.ones_init()),
        ('normal', inits.normal()),
        ('uniform', inits.uniform()),
        ('variance_scaling', inits.variance_scaling(1.0, 'fan_in', 'normal')),
        ('glorot_uniform', inits.glorot_uniform()),
        ('glorot_normal', inits.glorot_normal()),
        ('lecun_uniform', inits.lecun_uniform()),
        ('lecun_normal', inits.lecun_normal()),
        ('he_uniform', inits.he_uniform()),
        ('he_normal', inits.he_normal()),
        ('truncated_normal', inits.truncated_normal()),
    ):
      with self.subTest(name):
        self.assertIsInstance(init, self.sl.Initializer)
    self.assertNotIsInstance(None, self.sl.Initializer)
