# Copyright 2025 Google LLC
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
"""Tests for recurrent layers."""

from typing import Any

from absl.testing import parameterized
import chex
import flax
import jax
import jax.numpy as jnp
import recurrentgemma
from sequence_layers.jax import meta
from sequence_layers.jax import recurrent
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types
import tensorflow.compat.v2 as tf


class LSTMTest(test_utils.SequenceLayerTest):

  @parameterized.product(random_mask=(False, True))
  def test_lstm(self, random_mask):
    key = jax.random.PRNGKey(1234)
    l = recurrent.LSTM.Config(units=8, name='lstm').make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'lstm')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': {'kernel': jnp.zeros((channels, 32), jnp.float32)},
                'recurrent_kernel': {'kernel': jnp.zeros((8, 32), jnp.float32)},
                'bias': jnp.zeros((32,), jnp.float32),
            }
        },
    )

    for time in range(8, 11):
      x = test_utils.random_sequence(
          batch_size, time, channels, random_mask=random_mask
      )
      self.verify_contract(l, x, training=False)

  @parameterized.parameters(*test_utils.standard_dtype_configs())
  def test_dtypes(self, input_dtype, param_dtype, compute_dtype):
    """Check that input and compute dtypes interact correctly."""
    key = jax.random.PRNGKey(1234)
    l = recurrent.LSTM.Config(
        units=8,
        param_dtype=param_dtype,
        compute_dtype=compute_dtype,
        name='lstm',
    ).make()

    batch_size, channels, time = 2, 3, 8
    x = test_utils.random_sequence(batch_size, 1, channels, dtype=input_dtype)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'lstm')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': {'kernel': jnp.zeros((channels, 32), param_dtype)},
                'recurrent_kernel': {'kernel': jnp.zeros((8, 32), param_dtype)},
                'bias': jnp.zeros((32,), param_dtype),
            }
        },
    )

    x = test_utils.random_sequence(batch_size, time, channels)
    # Output dtypes are checked in verify_contract.
    # TODO(b/398200724): Figure out why jit=True changes the tolerances we can
    # achieve with mixed precision.
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
        jit=False,
    )

  @parameterized.parameters(True, False)
  def test_keras_equivalence(self, random_mask):
    x = test_utils.random_sequence(8, 31, 13, random_mask=random_mask)
    l_keras = tf.keras.layers.LSTM(units=8, return_sequences=True)
    y_keras = jnp.asarray(
        l_keras(
            tf.convert_to_tensor(x.values),
            mask=tf.convert_to_tensor(x.mask),
        ).numpy()
    )
    kernel, recurrent_kernel, bias, *_ = l_keras.variables
    assert 'kernel' in kernel.name
    assert 'recurrent_kernel' in recurrent_kernel.name
    assert 'bias' in bias.name
    kernel = jnp.asarray(kernel.numpy())
    recurrent_kernel = jnp.asarray(recurrent_kernel.numpy())
    bias = jnp.asarray(bias.numpy())

    l = (
        recurrent.LSTM.Config(units=8)
        .make()
        .bind({
            'params': {
                'kernel': {'kernel': kernel},
                'recurrent_kernel': {'kernel': recurrent_kernel},
                'bias': bias,
            }
        })
    )

    y = l.layer(x, training=False).mask_invalid()
    y_keras = types.Sequence(y_keras, y.mask).mask_invalid()
    self.assertSequencesClose(y, y_keras)

  @parameterized.parameters(True, False)
  def test_sharding_and_projectable_metadata(self, projectable: bool):
    l = recurrent.LSTM.Config(
        units=8,
        kernel_sharding=('data', 'model'),
        recurrent_kernel_sharding=(None, 'model'),
        bias_sharding=('model',),
        projectable=projectable,
    ).make()
    variables = l.init(
        jax.random.PRNGKey(0),
        test_utils.random_sequence(2, 1, 4),
        training=False,
    )
    kernel = variables['params']['kernel']['kernel']
    recurrent_kernel = variables['params']['recurrent_kernel']['kernel']
    bias = variables['params']['bias']
    for param, spec in (
        (kernel, jax.sharding.PartitionSpec('data', 'model')),
        (recurrent_kernel, jax.sharding.PartitionSpec(None, 'model')),
        (bias, jax.sharding.PartitionSpec('model')),
    ):
      self.assertIsInstance(param, meta.Partitioned)
      self.assertIsInstance(param.value, jax.Array)
      self.assertEqual(param.get_partition_spec(), spec)
    if hasattr(kernel, 'projectable'):
      self.assertEqual(getattr(kernel, 'projectable'), projectable)
      self.assertEqual(getattr(recurrent_kernel, 'projectable'), projectable)
      self.assertFalse(getattr(bias, 'projectable'))
    if hasattr(kernel, 'axes_types'):
      self.assertEqual(
          getattr(kernel, 'axes_types'), (meta.AxisType.FANIN, None)
      )
      self.assertEqual(
          getattr(recurrent_kernel, 'axes_types'), (meta.AxisType.FANIN, None)
      )


class GRUTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      random_mask=(False, True),
      reset_after=(True, False),
      use_bias=(True, False),
  )
  def test_gru(self, random_mask, reset_after, use_bias):
    key = jax.random.PRNGKey(1234)
    l = recurrent.GRU.Config(
        units=8,
        reset_after=reset_after,
        use_bias=use_bias,
        name='gru',
    ).make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'gru')

    variables = flax.core.meta.unbox(l.variables)
    expected_params: dict[str, Any] = {
        'kernel': {'kernel': jnp.zeros((channels, 24), jnp.float32)},
    }
    if reset_after:
      expected_params['recurrent_kernel'] = {
          'kernel': jnp.zeros((8, 24), jnp.float32)
      }
      if use_bias:
        expected_params['bias'] = jnp.zeros((2, 24), jnp.float32)
    else:
      expected_params['recurrent_kernel_zr'] = {
          'kernel': jnp.zeros((8, 16), jnp.float32)
      }
      expected_params['recurrent_kernel_h'] = {
          'kernel': jnp.zeros((8, 8), jnp.float32)
      }
      if use_bias:
        expected_params['bias'] = jnp.zeros((24,), jnp.float32)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {'params': expected_params},
    )

    for time in range(8, 11):
      x = test_utils.random_sequence(
          batch_size, time, channels, random_mask=random_mask
      )
      self.verify_contract(l, x, training=False)

  @parameterized.parameters(*test_utils.standard_dtype_configs())
  def test_dtypes(self, input_dtype, param_dtype, compute_dtype):
    """Check that input and compute dtypes interact correctly."""
    key = jax.random.PRNGKey(1234)
    l = recurrent.GRU.Config(
        units=8,
        param_dtype=param_dtype,
        compute_dtype=compute_dtype,
        name='gru',
    ).make()

    batch_size, channels, time = 2, 3, 8
    x = test_utils.random_sequence(batch_size, 1, channels, dtype=input_dtype)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'gru')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': {'kernel': jnp.zeros((channels, 24), param_dtype)},
                'recurrent_kernel': {'kernel': jnp.zeros((8, 24), param_dtype)},
                'bias': jnp.zeros((2, 24), param_dtype),
            }
        },
    )

    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
        jit=False,
    )

  @parameterized.product(
      random_mask=(True, False),
      reset_after=(True, False),
      use_bias=(True, False),
  )
  def test_keras_equivalence(self, random_mask, reset_after, use_bias):
    x = test_utils.random_sequence(8, 31, 13, random_mask=random_mask)
    l_keras = tf.keras.layers.GRU(
        units=8,
        reset_after=reset_after,
        use_bias=use_bias,
        bias_initializer='random_normal',
        return_sequences=True,
    )
    y_keras = jnp.asarray(
        l_keras(
            tf.convert_to_tensor(x.values),
            mask=tf.convert_to_tensor(x.mask),
        ).numpy()
    )
    kernel, recurrent_kernel, *maybe_bias = l_keras.variables
    assert 'kernel' in kernel.name
    assert 'recurrent_kernel' in recurrent_kernel.name
    kernel = jnp.asarray(kernel.numpy())
    recurrent_kernel = jnp.asarray(recurrent_kernel.numpy())

    params: dict[str, Any] = {'kernel': {'kernel': kernel}}
    if reset_after:
      params['recurrent_kernel'] = {'kernel': recurrent_kernel}
    else:
      params['recurrent_kernel_zr'] = {'kernel': recurrent_kernel[:, :16]}
      params['recurrent_kernel_h'] = {'kernel': recurrent_kernel[:, 16:]}
    if use_bias:
      (bias,) = maybe_bias
      assert 'bias' in bias.name
      params['bias'] = jnp.asarray(bias.numpy())

    l = (
        recurrent.GRU.Config(
            units=8, reset_after=reset_after, use_bias=use_bias
        )
        .make()
        .bind({'params': params})
    )

    y = l.layer(x, training=False).mask_invalid()
    y_keras = types.Sequence(y_keras, y.mask).mask_invalid()
    self.assertSequencesClose(y, y_keras)

  def test_invalid_config_and_input_shape(self):
    with self.assertRaises(ValueError):
      recurrent.GRU.Config(units=0)
    with self.assertRaises(ValueError):
      recurrent.GRU.Config(units=-4)

    l = recurrent.GRU.Config(units=8).make()
    with self.assertRaises(ValueError):
      l.get_output_shape((3, 4))

  @parameterized.product(reset_after=(True, False), projectable=(True, False))
  def test_sharding_and_projectable_metadata(
      self, reset_after: bool, projectable: bool
  ):
    bias_sharding = (None, 'model') if reset_after else ('model',)
    l = recurrent.GRU.Config(
        units=8,
        reset_after=reset_after,
        kernel_sharding=('data', 'model'),
        recurrent_kernel_sharding=(None, 'model'),
        bias_sharding=bias_sharding,
        projectable=projectable,
    ).make()
    variables = l.init(
        jax.random.PRNGKey(0),
        test_utils.random_sequence(2, 1, 4),
        training=False,
    )
    recurrent_names = (
        ('recurrent_kernel',)
        if reset_after
        else ('recurrent_kernel_zr', 'recurrent_kernel_h')
    )
    kernel = variables['params']['kernel']['kernel']
    self.assertIsInstance(kernel, meta.Partitioned)
    self.assertIsInstance(kernel.value, jax.Array)
    self.assertEqual(
        kernel.get_partition_spec(),
        jax.sharding.PartitionSpec('data', 'model'),
    )
    if hasattr(kernel, 'projectable'):
      self.assertEqual(getattr(kernel, 'projectable'), projectable)
    if hasattr(kernel, 'axes_types'):
      self.assertEqual(
          getattr(kernel, 'axes_types'), (meta.AxisType.FANIN, None)
      )
    for name in recurrent_names:
      rec_kernel = variables['params'][name]['kernel']
      self.assertIsInstance(rec_kernel, meta.Partitioned)
      self.assertIsInstance(rec_kernel.value, jax.Array)
      self.assertEqual(
          rec_kernel.get_partition_spec(),
          jax.sharding.PartitionSpec(None, 'model'),
      )
      if hasattr(rec_kernel, 'projectable'):
        self.assertEqual(getattr(rec_kernel, 'projectable'), projectable)
      if hasattr(rec_kernel, 'axes_types'):
        self.assertEqual(
            getattr(rec_kernel, 'axes_types'), (meta.AxisType.FANIN, None)
        )
    bias = variables['params']['bias']
    self.assertIsInstance(bias, meta.Partitioned)
    self.assertIsInstance(bias.value, jax.Array)
    self.assertEqual(
        bias.get_partition_spec(), jax.sharding.PartitionSpec(*bias_sharding)
    )
    if hasattr(bias, 'projectable'):
      self.assertFalse(getattr(bias, 'projectable'))


class RGLRUTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      param_dtype=(jnp.float32, jnp.bfloat16),
      random_mask=(False,),
      scan_type=(
          'auto',
          'linear_native',
          'associative_native',
          # 'linear_pallas',  # Doesn't work on CPU.
      ),
      only_real=(True, False),
  )
  def test_rglru(self, param_dtype, random_mask, scan_type, only_real):
    key = jax.random.PRNGKey(1234)
    batch_size, time, units, num_heads = 2, 32, 8, 2
    l = recurrent.RGLRU.Config(
        units=units,
        num_heads=num_heads,
        scan_type=scan_type,
        only_real=only_real,
        param_dtype=param_dtype,
        name='rglru',
    ).make()

    x = test_utils.random_sequence(batch_size, 1, units)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'rglru')

    variables = flax.core.meta.unbox(l.variables)
    complex_units = units if only_real else units // 2
    expected_variables = {
        'params': {
            'input_gate': {
                'kernel': jnp.zeros(
                    (num_heads, units // num_heads, complex_units // num_heads),
                    param_dtype,
                ),
                'bias': jnp.zeros(
                    (num_heads, complex_units // num_heads), param_dtype
                ),
            },
            'a_gate': {
                'kernel': jnp.zeros(
                    (num_heads, units // num_heads, complex_units // num_heads),
                    param_dtype,
                ),
                'bias': jnp.zeros(
                    (num_heads, complex_units // num_heads), param_dtype
                ),
            },
            'a_param': jnp.zeros([complex_units], param_dtype),
        }
    }
    if not only_real:
      expected_variables['params']['a_imag_param'] = jnp.zeros(
          complex_units, param_dtype
      )

    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )

    reference_layer = recurrentgemma.layers.RGLRU(
        width=units,
        num_heads=num_heads,
        scan_type=l._scan_type,
        param_dtype=param_dtype,
        only_real=only_real,
    )

    reference_params = {
        'params': {
            'a_param': variables['params']['a_param'],
            'input_gate': {
                'w': variables['params']['input_gate']['kernel'],
                'b': variables['params']['input_gate']['bias'],
            },
            'a_gate': {
                'w': variables['params']['a_gate']['kernel'],
                'b': variables['params']['a_gate']['bias'],
            },
        }
    }
    if not only_real:
      reference_params['params']['a_imag_param'] = variables['params'][
          'a_imag_param'
      ]

    reference_layer = reference_layer.bind(reference_params)
    reference_state = reference_layer.init_cache(batch_size, units)

    for time in range(time, time + 1):
      x = test_utils.random_sequence(
          batch_size, time, units, random_mask=random_mask
      )

      y = self.verify_contract(
          l,
          x,
          training=False,
          **test_utils.get_grad_tols(l, x, param_dtype, None),
      )

      # Compare to recurrentgemma reference implementation.
      # NOTE: The recurrentgemma layer implementation uses x[: 0] by default as
      #   the state, while the step implementation uses all-zeros. This is a
      #   layer/step mismatch! To avoid this, use all zeros as the initial state
      #   when running the reference layer.
      segment_pos = jnp.tile(
          jnp.arange(x.shape[1], dtype=jnp.int32)[jnp.newaxis, :],
          (batch_size, 1),
      )
      expected_values, _ = reference_layer(
          x.values, segment_pos, reference_state
      )
      y_expected = types.Sequence(expected_values, x.mask).mask_invalid()
      self.assertAllClose(y, y_expected)

  @parameterized.parameters(True, False)
  def test_sharding_and_projectable_metadata(self, projectable: bool):
    l = recurrent.RGLRU.Config(
        units=8,
        num_heads=2,
        a_sharding=('model',),
        gate_kernel_sharding=('model', 'data', None),
        gate_bias_sharding=('model', None),
        projectable=projectable,
    ).make()
    variables = l.init(
        jax.random.PRNGKey(0),
        test_utils.random_sequence(2, 1, 8),
        training=False,
    )
    for gate_name in ('input_gate', 'a_gate'):
      kernel = variables['params'][gate_name]['kernel']
      bias = variables['params'][gate_name]['bias']
      self.assertIsInstance(kernel, meta.Partitioned)
      self.assertIsInstance(kernel.value, jax.Array)
      self.assertEqual(
          kernel.get_partition_spec(),
          jax.sharding.PartitionSpec('model', 'data', None),
      )
      self.assertIsInstance(bias, meta.Partitioned)
      self.assertIsInstance(bias.value, jax.Array)
      self.assertEqual(
          bias.get_partition_spec(), jax.sharding.PartitionSpec('model', None)
      )
      if hasattr(kernel, 'projectable'):
        self.assertEqual(getattr(kernel, 'projectable'), projectable)
        self.assertFalse(getattr(bias, 'projectable'))
      if hasattr(kernel, 'axes_types'):
        self.assertEqual(
            getattr(kernel, 'axes_types'), (None, meta.AxisType.FANIN, None)
        )

  @parameterized.parameters(
      *(
          (cfg, False)
          for cfg in (
              {
                  'param_dtype': jnp.bfloat16,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.float32,
                  'compute_dtype': jnp.bfloat16,
              },
              {
                  'param_dtype': jnp.bfloat16,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': None,
              },
              {
                  'param_dtype': jnp.float16,
                  'input_dtype': jnp.float16,
                  'compute_dtype': jnp.float16,
              },
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.float16,
                  'compute_dtype': jnp.float16,
              },
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.float32,
                  'compute_dtype': jnp.float16,
              },
              {
                  'param_dtype': jnp.float16,
                  'input_dtype': jnp.float16,
                  'compute_dtype': None,
              },
          )
      ),
      (
          {
              'param_dtype': jnp.bfloat16,
              'input_dtype': jnp.bfloat16,
              'compute_dtype': None,
          },
          True,
      ),
      (
          {
              'param_dtype': jnp.float16,
              'input_dtype': jnp.float16,
              'compute_dtype': jnp.float16,
          },
          True,
      ),
  )
  def test_dtypes(self, dtype_cfg, only_real):
    param_dtype = dtype_cfg['param_dtype']
    input_dtype = dtype_cfg['input_dtype']
    compute_dtype = dtype_cfg['compute_dtype']
    key = jax.random.PRNGKey(1234)
    batch_size, time, units, num_heads = 2, 4, 4, 2
    l = recurrent.RGLRU.Config(
        units=units,
        num_heads=num_heads,
        scan_type='linear_native',
        only_real=only_real,
        param_dtype=param_dtype,
        compute_dtype=compute_dtype,
        name='rglru_dtypes',
    ).make()

    x_init = test_utils.random_sequence(batch_size, 1, units, dtype=input_dtype)
    l = self.init_and_bind_layer(key, l, x_init)
    h0, idx0 = l.get_initial_state(
        batch_size, x_init.channel_spec, training=False
    )
    self.assertEqual(h0.dtype, jnp.float32)
    self.assertEqual(idx0.position.dtype, jnp.int32)

    x = test_utils.random_sequence(
        batch_size, time, units, dtype=input_dtype, random_mask=False
    )
    out_dtype = l.get_output_dtype(input_dtype)
    tol = 2e-2 if out_dtype in (jnp.bfloat16, jnp.float16) else 1e-6

    y = self.verify_contract(
        l,
        x,
        training=False,
        rtol=tol,
        atol=tol,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
        jit=False,
    )
    self.assertEqual(y.dtype, out_dtype)

    variables = flax.core.meta.unbox(l.variables)
    reference_layer = recurrentgemma.layers.RGLRU(
        width=units,
        num_heads=num_heads,
        scan_type=l._scan_type,
        dtype=compute_dtype,
        param_dtype=param_dtype,
        only_real=only_real,
    )
    reference_params = {
        'params': {
            'a_param': variables['params']['a_param'],
            'input_gate': {
                'w': variables['params']['input_gate']['kernel'],
                'b': variables['params']['input_gate']['bias'],
            },
            'a_gate': {
                'w': variables['params']['a_gate']['kernel'],
                'b': variables['params']['a_gate']['bias'],
            },
        }
    }
    if not only_real:
      reference_params['params']['a_imag_param'] = variables['params'][
          'a_imag_param'
      ]
    reference_layer = reference_layer.bind(reference_params)
    segment_pos = jnp.tile(
        jnp.arange(time, dtype=jnp.int32)[jnp.newaxis, :],
        (batch_size, 1),
    )
    # recurrentgemma.layers.RGLRU crashes if a float32 cache is passed when
    # only_real=False and compute dtype is bfloat16/float16; segment_pos[:, 0]
    # == 0 already resets the initial state at t=0.
    reference_cache = (
        None
        if out_dtype in (jnp.bfloat16, jnp.float16)
        else reference_layer.init_cache(batch_size, units)
    )
    expected_values, _ = reference_layer(x.values, segment_pos, reference_cache)
    y_expected = types.Sequence(expected_values, x.mask).mask_invalid()
    self.assertSequencesClose(y, y_expected, rtol=tol, atol=tol)

  @parameterized.product(
      compute_dtype=(jnp.bfloat16, jnp.float16),
      scan_type=('auto', 'associative_native'),
  )
  def test_complex_low_precision_scan_types(self, compute_dtype, scan_type):
    key = jax.random.PRNGKey(1234)
    batch_size, time, units, num_heads = 2, 4, 4, 1
    unbound = recurrent.RGLRU.Config(
        units=units,
        num_heads=num_heads,
        scan_type=scan_type,
        only_real=False,
        param_dtype=jnp.float32,
        compute_dtype=compute_dtype,
        name='rglru_complex_scan',
    ).make()

    x = test_utils.random_sequence(
        batch_size, time, units, dtype=compute_dtype, random_mask=False
    )
    variables = jax.jit(lambda k, seq: unbound.init(k, seq, training=False))(
        key, x[:, :1]
    )
    l = unbound.bind(variables)
    tol = 2e-2
    y = self.verify_contract(
        l,
        x,
        training=False,
        rtol=tol,
        atol=tol,
        **test_utils.get_grad_tols(l, x, jnp.float32, compute_dtype),
        test_receptive_field=False,
        jit=False,
    )
    self.assertEqual(y.dtype, compute_dtype)

    y_jit = jax.jit(
        lambda v, seq: unbound.apply(
            v, seq, training=False, method=unbound.layer
        )
    )(variables, x).mask_invalid()
    self.assertSequencesClose(y, y_jit, rtol=tol, atol=tol)

    state0 = unbound.apply(
        variables,
        batch_size,
        x.channel_spec,
        training=False,
        method=unbound.get_initial_state,
    )
    y_step0_jit, _ = jax.jit(
        lambda v, seq, st: unbound.apply(
            v, seq, st, training=False, method=unbound.step
        )
    )(variables, x[:, :1], state0)
    self.assertSequencesClose(
        y[:, :1], y_step0_jit.mask_invalid(), rtol=tol, atol=tol
    )

    unboxed = flax.core.meta.unbox(l.variables)
    reference_layer = recurrentgemma.layers.RGLRU(
        width=units,
        num_heads=num_heads,
        scan_type=l._scan_type,
        dtype=compute_dtype,
        param_dtype=jnp.float32,
        only_real=False,
    ).bind({
        'params': {
            'a_param': unboxed['params']['a_param'],
            'a_imag_param': unboxed['params']['a_imag_param'],
            'input_gate': {
                'w': unboxed['params']['input_gate']['kernel'],
                'b': unboxed['params']['input_gate']['bias'],
            },
            'a_gate': {
                'w': unboxed['params']['a_gate']['kernel'],
                'b': unboxed['params']['a_gate']['bias'],
            },
        }
    })
    segment_pos = jnp.tile(
        jnp.arange(time, dtype=jnp.int32)[jnp.newaxis, :],
        (batch_size, 1),
    )
    expected_values, _ = reference_layer(x.values, segment_pos)
    y_expected = types.Sequence(expected_values, x.mask).mask_invalid()
    self.assertSequencesClose(y, y_expected, rtol=tol, atol=tol)


class CumulativeSumAcrossTimeTest(test_utils.SequenceLayerTest):

  def test_cumsum(self):
    key = jax.random.PRNGKey(1234)
    l = recurrent.CumulativeSumAcrossTime.Config(name='cumsum').make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'cumsum')

    self.assertEmpty(l.variables)

    for time in range(8, 11):
      x = test_utils.random_sequence(
          batch_size, time, channels, random_mask=True
      )
      self.verify_contract(l, x, training=False)

  @parameterized.parameters(jnp.float32, jnp.bfloat16)
  def test_correctness(self, dtype):
    key = jax.random.PRNGKey(1234)
    l = recurrent.CumulativeSumAcrossTime.Config().make()

    values = jnp.array(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            [[2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]],
        ],
        dtype=dtype,
    )
    mask = jnp.array([
        [True, True, False, True],
        [True, False, True, True],
    ])
    x = types.Sequence(values, mask)
    l = self.init_and_bind_layer(key, l, x)

    y = l(x, training=False)

    # Expected values with explicit 0.0 at invalid timesteps.
    expected_values = jnp.array(
        [
            [[1.0, 2.0], [4.0, 6.0], [0.0, 0.0], [11.0, 14.0]],
            [[2.0, 3.0], [0.0, 0.0], [8.0, 10.0], [16.0, 19.0]],
        ],
        dtype=dtype,
    )

    expected_y = types.Sequence(expected_values, mask)
    self.assertSequencesClose(y, expected_y)


class CumulativeAverageAcrossTimeTest(test_utils.SequenceLayerTest):

  def test_cumavg(self):
    key = jax.random.PRNGKey(1234)
    l = recurrent.CumulativeAverageAcrossTime.Config(name='cumavg').make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'cumavg')

    self.assertEmpty(l.variables)

    for time in range(8, 11):
      x = test_utils.random_sequence(
          batch_size, time, channels, random_mask=True
      )
      self.verify_contract(l, x, training=False)

  @parameterized.parameters(jnp.float32, jnp.bfloat16, jnp.int32)
  def test_correctness(self, dtype):
    key = jax.random.PRNGKey(1234)
    l = recurrent.CumulativeAverageAcrossTime.Config().make()

    values = jnp.array(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            [[2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]],
        ],
        dtype=dtype,
    )
    mask = jnp.array([
        [True, True, False, True],
        [True, False, True, True],
    ])
    x = types.Sequence(values, mask)
    l = self.init_and_bind_layer(key, l, x)

    y = l(x, training=False)

    if jnp.issubdtype(dtype, jnp.integer):
      expected_values = jnp.array(
          [
              [[1, 2], [2, 3], [0, 0], [11 // 3, 14 // 3]],
              [[2, 3], [0, 0], [4, 5], [16 // 3, 19 // 3]],
          ],
          dtype=dtype,
      )
    else:
      expected_values = jnp.array(
          [
              [[1.0, 2.0], [2.0, 3.0], [0.0, 0.0], [11.0 / 3.0, 14.0 / 3.0]],
              [[2.0, 3.0], [0.0, 0.0], [4.0, 5.0], [16.0 / 3.0, 19.0 / 3.0]],
          ],
          dtype=dtype,
      )

    expected_y = types.Sequence(expected_values, mask)
    self.assertSequencesClose(y, expected_y)


if __name__ == '__main__':
  test_utils.main()
