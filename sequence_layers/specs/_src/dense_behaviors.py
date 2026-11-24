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
"""Shared behavior test suite for dense sequence layers."""

# pylint: disable=abstract-method

import abc
import math
from typing import Any, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import dense as spec


def _to_np(xp: Any, arr: Any, dtype: Any = np.float64) -> np.ndarray:
  """Converts a backend array (including bfloat16) to a NumPy `dtype` array."""
  if hasattr(arr, 'dtype') and arr.dtype in (xp.bfloat16, xp.float16):
    arr = arr.astype(xp.float32)
  return np.asarray(arr, dtype=dtype)


def _masked_einsum_reference(
    xp: Any,
    equation: str,
    x: Any,
    params: dict[str, Any],
    dtype: Any = np.float64,
) -> np.ndarray:
  """Returns `einsum(equation, x, kernel) + bias` with invalid steps zeroed."""
  expected = np.einsum(
      equation, _to_np(xp, x.values, dtype), _to_np(xp, params['kernel'], dtype)
  )
  if 'bias' in params:
    expected = expected + _to_np(xp, params['bias'], dtype)
  mask = np.asarray(x.mask, dtype=bool)
  mask = mask.reshape(mask.shape + (1,) * (expected.ndim - mask.ndim))
  return np.where(mask, expected, 0.0)


# (name, input, param, compute, output) dtypes for int32 inputs, which Dense
# and EinsumDense accept and promote to the parameter dtype.
_INT32_INPUT_DTYPE_CASES = (
    (
        'i32_f32_none',
        lambda xp: xp.int32,
        lambda xp: xp.float32,
        lambda xp: None,
        lambda xp: xp.float32,
    ),
    (
        'i32_bf16_none',
        lambda xp: xp.int32,
        lambda xp: xp.bfloat16,
        lambda xp: None,
        lambda xp: xp.bfloat16,
    ),
)


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for dense ModuleSpec protocol."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class BaseDenseTest(test_utils_spec.SequenceLayerTest):
  """Base class for shared Dense and EinsumDense behavior tests.

  Tests defined here run on both layers through `projection_config`.
  """

  @abc.abstractmethod
  def dense_params(self, layer: Any) -> dict[str, Any]:
    """Returns initialized parameter arrays keyed by `'kernel'` and `'bias'`."""

  @abc.abstractmethod
  def projection_config(
      self, features: int, *, use_bias: bool = True, **kwargs: Any
  ) -> Any:
    """Returns a config computing `'...a,ab->...b'` with `features` outputs."""

  def assert_dtype_contract(
      self,
      l: Any,
      x: Any,
      dtypes: tuple[Any, Any, Any],
      expected_kernel_shape: tuple[int, ...],
      expected_bias_shape: tuple[int, ...] | None,
  ) -> None:
    """Checks `l` on `x` against `(param, compute, expected output)` dtypes."""
    param_dt, compute_dt, expected_dt = dtypes
    l = self.init_layer(l, x)
    if expected_dt == self.xp.bfloat16:
      tol = 2e-2
    elif expected_dt == self.xp.float16:
      tol = 5e-3
    else:
      tol = 1e-5
    # Gradient tolerances match JAX `get_grad_tols`.
    if param_dt == self.xp.float32 and (
        compute_dt is None or compute_dt == self.xp.float32
    ):
      grad_tol = 1e-5
    else:
      grad_tol = 1e-1
    y = self.verify_contract(
        l,
        x,
        training=False,
        atol=tol,
        rtol=tol,
        grad_atol=grad_tol,
        grad_rtol=grad_tol,
    )
    self.assertEqual(y.dtype, expected_dt)

    params = self.dense_params(l)
    self.assertEqual(tuple(params['kernel'].shape), expected_kernel_shape)
    self.assertEqual(params['kernel'].dtype, param_dt)
    if expected_bias_shape is None:
      self.assertNotIn('bias', params)
    else:
      self.assertEqual(tuple(params['bias'].shape), expected_bias_shape)
      self.assertEqual(params['bias'].dtype, param_dt)

  def test_rank2_unsupported(self):
    l = self.projection_config(3).make()
    with self.assertRaises(ValueError):
      l.get_output_shape(())
    with self.assertRaises(ValueError):
      self.init_layer(l, self.random_sequence(2, 13))

  def test_bool_input_unsupported(self):
    l = self.projection_config(4).make()
    with self.assertRaises(ValueError):
      l.get_output_dtype(self.xp.bool_)
    with self.assertRaises(ValueError):
      self.init_layer(l, self.random_sequence(2, 3, 4, dtype=self.xp.bool_))

  @parameterized.named_parameters(*_INT32_INPUT_DTYPE_CASES)
  def test_int32_input_dtype_promotion(
      self, input_dtype, param_dtype, compute_dtype, expected_output
  ):
    xp = self.xp
    l = self.projection_config(
        4, param_dtype=param_dtype(xp), compute_dtype=compute_dtype(xp)
    ).make()
    x = self.random_sequence(2, 4, 3, dtype=input_dtype(xp))
    l = self.init_layer(l, x)
    expected_dt = expected_output(xp)
    self.assertEqual(l.get_output_dtype(x.dtype), expected_dt)
    self.assertEqual(l.layer(x, training=False).dtype, expected_dt)
    params = self.dense_params(l)
    self.assertEqual(params['kernel'].dtype, param_dtype(xp))
    self.assertEqual(params['bias'].dtype, param_dtype(xp))

  def test_complex64_input(self):
    l = self.projection_config(
        4,
        bias_init=self.sl.initializers.normal(stddev=0.5),
        param_dtype=self.xp.float32,
    ).make()
    x = self.random_sequence(2, 4, 5, random_mask=True, dtype=self.xp.complex64)
    l = self.init_layer(l, x)
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.complex64)
    y = l.layer(x, training=False).mask_invalid()
    self.assertEqual(y.dtype, self.xp.complex64)
    state = l.get_initial_state(2, x.channel_spec, training=False)
    y_step, _ = l.step(x, state, training=False)
    self.assertEqual(y_step.dtype, self.xp.complex64)
    self.assertSequencesClose(y, y_step.mask_invalid(), atol=1e-5, rtol=1e-5)

    expected = _masked_einsum_reference(
        self.xp, '...a,ab->...b', x, self.dense_params(l), np.complex128
    )
    self.assertAllClose(
        np.asarray(y.values, dtype=np.complex128),
        expected,
        atol=1e-5,
        rtol=1e-5,
    )

  def test_masked_sequence_preserved(self):
    x = self.random_sequence(2, 4, 5, random_mask=True).mask_invalid()
    self.assertIsInstance(x, self.sl.MaskedSequence)
    # Only a bias-free, activation-free projection keeps masked steps at zero.
    for use_bias, activation, preserved in (
        (False, None, True),
        (True, None, False),
        (False, self.nn.relu, False),
    ):
      with self.subTest(use_bias=use_bias, activation=activation):
        l = self.projection_config(
            3, use_bias=use_bias, activation=activation
        ).make()
        y = self.init_layer(l, x).layer(x, training=False)
        self.assertIsInstance(y, self.sl.Sequence)
        self.assertEqual(isinstance(y, self.sl.MaskedSequence), preserved)

  def test_default_init_nonzero_and_scaled(self):
    fan_in, fan_out = 128, 64
    l = self.projection_config(fan_out).make()
    l = self.init_layer(l, self.random_sequence(1, 2, fan_in))
    params = self.dense_params(l)
    kernel = _to_np(self.xp, params['kernel'])
    self.assertEqual(kernel.shape, (fan_in, fan_out))
    self.assertGreater(float(np.abs(kernel).max()), 0.0)
    self.assertAlmostEqual(
        float(kernel.std()), 1.0 / math.sqrt(fan_in), delta=0.015
    )
    np.testing.assert_array_equal(
        _to_np(self.xp, params['bias']), np.zeros((fan_out,))
    )

  @parameterized.parameters(True, False)
  def test_zero_length(self, use_bias):
    l = self.projection_config(4, use_bias=use_bias).make()
    l = self.init_layer(l, self.random_sequence(2, 1, 5))
    x_empty = self.random_sequence(2, 0, 5)
    y = l.layer(x_empty, training=False)
    state = l.get_initial_state(2, x_empty.channel_spec, training=False)
    y_step, _ = l.step(x_empty, state, training=False)
    for out in (y, y_step):
      self.assertEqual(out.values.shape, (2, 0, 4))
      self.assertEqual(out.mask.shape, (2, 0))


class DenseTest(BaseDenseTest):
  """Shared behavior tests for Dense."""

  @override
  def projection_config(
      self, features: int, *, use_bias: bool = True, **kwargs: Any
  ) -> Any:
    return self.sl.Dense.Config(features, use_bias=use_bias, **kwargs)

  @parameterized.parameters(((5,),), ((5, 7),))
  def test_dense(self, channels_shape):
    l = self.sl.Dense.Config(
        3, bias_init=self.sl.initializers.normal(), name='dense'
    ).make()
    x = self.random_sequence(2, 13, *channels_shape, random_mask=True)
    l = self.init_layer(l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dense')
    self.assertEqual(l.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(l.receptive_field, (0, 0))
    self.assertEqual(
        l.get_output_shape_for_sequence(x), channels_shape[:-1] + (3,)
    )
    y = self.verify_contract(
        l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5
    )

    params = self.dense_params(l)
    self.assertCountEqual(params.keys(), ['kernel', 'bias'])
    self.assertEqual(tuple(params['kernel'].shape), (channels_shape[-1], 3))
    self.assertEqual(tuple(params['bias'].shape), (3,))
    self.assertEqual(params['kernel'].dtype, self.xp.float32)
    self.assertEqual(params['bias'].dtype, self.xp.float32)
    self.assertAllClose(
        _to_np(self.xp, y.mask_invalid().values),
        _masked_einsum_reference(self.xp, '...a,ab->...b', x, params),
        atol=1e-5,
        rtol=1e-5,
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(expected=True),
      use_bias=(True, False),
  )
  def test_dtypes(
      self, param_dtype, input_dtype, compute_dtype, expected_dtype, use_bias
  ):
    xp = self.xp
    l = self.sl.Dense.Config(
        2,
        use_bias=use_bias,
        bias_init=self.sl.initializers.normal(),
        compute_dtype=compute_dtype(xp),
        param_dtype=param_dtype(xp),
        name='dense',
    ).make()
    x = self.random_sequence(
        7, 9, 3, 5, random_mask=True, dtype=input_dtype(xp)
    )
    self.assert_dtype_contract(
        l,
        x,
        (param_dtype(xp), compute_dtype(xp), expected_dtype(xp)),
        expected_kernel_shape=(5, 2),
        expected_bias_shape=(2,) if use_bias else None,
    )

  def test_activation(self):
    l = self.sl.Dense.Config(8, activation=self.nn.relu).make()
    x = self.random_sequence(2, 3, 4)
    l = self.init_layer(l, x)
    y = self.verify_contract(l, x, training=False)
    self.assertGreaterEqual(float(np.asarray(y.values).min()), 0.0)

  def test_output_spec_before_init_and_imputed_param_shapes(self):
    l = self.sl.Dense.Config(4, param_dtype=self.xp.float32).make()
    x = self.random_sequence(2, 3, 5, 7, dtype=self.xp.bfloat16)
    # Output shape, dtype, and spec work before parameter allocation.
    self.assertEqual(l.get_output_shape(x.channel_shape), (5, 4))
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.float32)
    out_spec = l.get_output_spec(x.channel_spec)
    self.assertEqual(out_spec.shape, (5, 4))
    self.assertEqual(out_spec.dtype, self.xp.float32)
    # Allocated parameter shapes match static spec imputation.
    l = self.init_layer(l, x)
    params = self.dense_params(l)
    self.assertEqual(
        tuple(params['kernel'].shape),
        (x.channel_spec.shape[-1], out_spec.shape[-1]),
    )
    self.assertEqual(tuple(params['bias'].shape), (out_spec.shape[-1],))

  def test_validation_and_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.Dense.Config,
        {
            'use_bias': True,
            'activation': None,
            'compute_dtype': None,
            'param_dtype': self.xp.float32,
            'name': None,
        },
        features=4,
    )
    for bad_features in (0, -2):
      with self.assertRaises(ValueError):
        self.sl.Dense.Config(bad_features)

    config = self.sl.Dense.Config(4, use_bias=False, name='dense')
    self.assertEqual(hash(config.copy()), hash(config))
    l = config.make()
    for bad_shape in ((0,), (5, 0), (5, -1)):
      with self.assertRaises(ValueError):
        l.get_output_shape(bad_shape)
    with self.assertRaises(ValueError):
      self.init_layer(l, self.random_sequence(2, 3, 0))


class EinsumDenseTest(BaseDenseTest):
  """Shared behavior tests for EinsumDense."""

  @override
  def projection_config(
      self, features: int, *, use_bias: bool = True, **kwargs: Any
  ) -> Any:
    return self.sl.EinsumDense.Config(
        '...a,ab->...b', (features,), 'b' if use_bias else '', **kwargs
    )

  @parameterized.parameters(
      # Without bias.
      ((2, 3, 5), '...a,ab->...b', '', (7,), (5, 7), None, (7,)),
      ((2, 3, 5, 7), '...ab,ac->...cb', '', (11, 7), (5, 11), None, (11, 7)),
      ((2, 3, 5, 7), '...ab,b->...a', '', (None,), (7,), None, (5,)),
      ((2, 3, 5, 7), '...ab,ab->...ba', '', (None, None), (5, 7), None, (7, 5)),
      (
          (2, 3, 5, 7),
          '...ab,abc->...bac',
          '',
          (None, None, 2),
          (5, 7, 2),
          None,
          (7, 5, 2),
      ),
      # With bias, broadcast over output axes not in `bias_axes`.
      ((2, 3, 5), '...a,ab->...b', 'b', (7,), (5, 7), (7,), (7,)),
      ((2, 3, 5), '...a,abc->...bc', 'b', (7, 11), (5, 7, 11), (7, 1), (7, 11)),
      (
          (2, 3, 5),
          '...a,abcd->...bcd',
          'c',
          (7, 11, 13),
          (5, 7, 11, 13),
          (11, 1),
          (7, 11, 13),
      ),
      (
          (2, 3, 5),
          '...a,abcd->...bcd',
          'bc',
          (7, 11, 13),
          (5, 7, 11, 13),
          (7, 11, 1),
          (7, 11, 13),
      ),
      (
          (2, 3, 5),
          '...a,abcd->...bcd',
          'cd',
          (7, 11, 13),
          (5, 7, 11, 13),
          (11, 13),
          (7, 11, 13),
      ),
      # Multi-head output projection.
      ((2, 5, 3, 4), '...nh,dnh->...d', 'd', (6,), (6, 3, 4), (6,), (6,)),
  )
  def test_einsum_dense(
      self,
      shape,
      equation,
      bias_axes,
      output_shape,
      expected_kernel_shape,
      expected_bias_shape,
      expected_output_shape,
  ):
    x = self.random_sequence(*shape, random_mask=True)
    kwargs = {}
    if len(expected_kernel_shape) == 1:
      kwargs['kernel_init'] = self.sl.initializers.normal()
    if bias_axes:
      kwargs['bias_init'] = self.sl.initializers.normal(stddev=0.2)
    l = self.sl.EinsumDense.Config(
        equation, output_shape, bias_axes, name='einsum_dense', **kwargs
    ).make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'einsum_dense')
    self.assertEqual(l.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(l.receptive_field, (0, 0))
    self.assertEqual(l.get_output_shape_for_sequence(x), expected_output_shape)
    y = self.verify_contract(l, x, training=False)

    params = self.dense_params(l)
    self.assertEqual(tuple(params['kernel'].shape), expected_kernel_shape)
    self.assertEqual(params['kernel'].dtype, self.xp.float32)
    if expected_bias_shape is None:
      self.assertCountEqual(params.keys(), ['kernel'])
    else:
      self.assertCountEqual(params.keys(), ['kernel', 'bias'])
      self.assertEqual(tuple(params['bias'].shape), expected_bias_shape)
    self.assertAllClose(
        _to_np(self.xp, y.mask_invalid().values),
        _masked_einsum_reference(self.xp, equation, x, params),
        atol=1e-5,
        rtol=1e-5,
    )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(expected=True),
      (
          dict(
              shape=(2, 3, 5, 7, 11),
              equation='...abc,bd->...bd',
              output_shape=(None, 13),
              expected_kernel_shape=(7, 13),
              bias_axes='',
              expected_bias_shape=None,
          ),
          dict(
              shape=(2, 3, 5),
              equation='...a,abcd->...bcd',
              output_shape=(7, 11, 13),
              expected_kernel_shape=(5, 7, 11, 13),
              bias_axes='cd',
              expected_bias_shape=(11, 13),
          ),
      ),
  )
  def test_dtypes(
      self,
      param_dtype,
      input_dtype,
      compute_dtype,
      expected_dtype,
      shape,
      equation,
      output_shape,
      expected_kernel_shape,
      bias_axes,
      expected_bias_shape,
  ):
    xp = self.xp
    x = self.random_sequence(*shape, random_mask=True, dtype=input_dtype(xp))
    l = self.sl.EinsumDense.Config(
        equation,
        output_shape,
        bias_axes,
        compute_dtype=compute_dtype(xp),
        param_dtype=param_dtype(xp),
        name='einsum_dense',
    ).make()
    self.assert_dtype_contract(
        l,
        x,
        (param_dtype(xp), compute_dtype(xp), expected_dtype(xp)),
        expected_kernel_shape,
        expected_bias_shape,
    )

  def test_zero_length_multi_axis_output(self):
    l = self.sl.EinsumDense.Config(
        '...a,abc->...bc', (3, 2), bias_axes='c'
    ).make()
    l = self.init_layer(l, self.random_sequence(2, 1, 5))
    x_empty = self.random_sequence(2, 0, 5)
    y = l.layer(x_empty, training=False)
    state = l.get_initial_state(2, x_empty.channel_spec, training=False)
    y_step, _ = l.step(x_empty, state, training=False)
    for out in (y, y_step):
      self.assertEqual(out.values.shape, (2, 0, 3, 2))
      self.assertEqual(out.mask.shape, (2, 0))

  @parameterized.named_parameters(
      ('nonbroadcasting_equation', 'btabc,bc->btad', [None, 2], '', (4, 5, 6)),
      ('inconsistent_input_rank', '...abc,bc->...ad', [None, 2], '', (5,)),
      ('invalid_bias_axes', '...a,ab->...b', (7,), 'c', (5,)),
      ('unmatched_output_dim', '...a,ab->...bc', (7, 11), '', (5,)),
  )
  def test_invalid_equation_raises(
      self, equation, output_shape, bias_axes, channels_shape
  ):
    x = self.random_sequence(2, 3, *channels_shape)
    with self.assertRaises(ValueError):
      l = self.sl.EinsumDense.Config(equation, output_shape, bias_axes).make()
      self.init_layer(l, x)

  def test_inconsistent_input_rank_accepts_matching_rank(self):
    l = self.sl.EinsumDense.Config(
        '...abc,bc->...ad', output_shape=[None, 2]
    ).make()
    x = self.random_sequence(2, 3, 5, 7, 11)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 2))

  def test_output_spec_before_init_and_imputed_param_shapes(self):
    l = self.sl.EinsumDense.Config(
        '...nh,dnh->...d', (6,), bias_axes='d', param_dtype=self.xp.float32
    ).make()
    x = self.random_sequence(2, 3, 5, 4, dtype=self.xp.bfloat16)
    # Output shape, dtype, and spec work before parameter allocation.
    self.assertEqual(l.get_output_shape(x.channel_shape), (6,))
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.float32)
    out_spec = l.get_output_spec(x.channel_spec)
    self.assertEqual(out_spec.shape, (6,))
    self.assertEqual(out_spec.dtype, self.xp.float32)
    # Allocated parameter shapes match static spec imputation.
    l = self.init_layer(l, x)
    params = self.dense_params(l)
    self.assertEqual(
        tuple(params['kernel'].shape),
        (out_spec.shape[0], *x.channel_spec.shape),
    )
    self.assertEqual(tuple(params['bias'].shape), out_spec.shape)

  def test_validation_and_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.EinsumDense.Config,
        {
            'bias_axes': '',
            'activation': None,
            'compute_dtype': None,
            'param_dtype': self.xp.float32,
            'name': None,
        },
        equation='...a,ab->...b',
        output_shape=(4,),
    )
    for bad_output_shape in ((0,), (4, -1), [None, 0]):
      with self.assertRaises(ValueError):
        self.sl.EinsumDense.Config('...ab,bc->...ac', bad_output_shape)

    config = self.sl.EinsumDense.Config('...ab,bc->...ac', [None, 4])
    self.assertEqual(config.output_shape, (None, 4))
    self.assertEqual(hash(config.copy()), hash(config))
