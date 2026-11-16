# Copyright 2024 Google LLC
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
"""Normalization tests."""

import itertools
from absl.testing import parameterized
import chex
import flax
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import dense
from sequence_layers.jax import normalization
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types


class L2NormalizeTest(test_utils.SequenceLayerTest):

  def test_invalid_axis(self):
    """Normalizing over the batch or time dimension is not allowed."""
    key = jax.random.PRNGKey(1234)
    l = normalization.L2Normalize.Config(axis=[-1, -2]).make()
    x = test_utils.random_sequence(2, 3, 5)
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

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
    key = jax.random.PRNGKey(1234)
    shape, axes = shape_axes
    epsilon = 1e-12
    l = normalization.L2Normalize.Config(
        axis=axes, epsilon=epsilon, name='l2_normalization'
    ).make()
    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'l2_normalization')
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])

    y = self.verify_contract(l, x, training=training)
    self.assertEmpty(flax.core.meta.unbox(l.variables))

    # Verify the train batch is normalized correctly.
    reduce_axes = tuple(
        a for a in range(len(shape)) if a in axes or a - len(shape) in axes
    )
    x_ss = np.sum(np.square(x.values), axis=reduce_axes, keepdims=True)

    y_expected = types.Sequence(
        x.values / np.sqrt(x_ss + epsilon), x.mask
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  @parameterized.product(
      test_utils.standard_dtype_configs(input=True),
      config=(
          dict(training=True),
          dict(epsilon=1.0),
      ),
  )
  def test_l2_normalization_dtypes(self, input_dtype, config):
    key = jax.random.PRNGKey(1234)
    shape, axes = (2, 3, 4, 8), [-1, -2]
    training = config.pop('training', False)
    layer = normalization.L2Normalize.Config(axis=axes, **config).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)
    unboxed_variables = flax.core.meta.unbox(layer.variables)

    self.assertEmpty(unboxed_variables)

    self.verify_contract(
        layer,
        inputs,
        training=training,
        **test_utils.get_grad_tols(layer, inputs, jnp.float32, input_dtype),
    )


class LayerNormalizationTest(test_utils.SequenceLayerTest):

  def test_invalid_axis(self):
    """Normalizing over the batch or time dimension is not allowed."""
    key = jax.random.PRNGKey(1234)
    l = normalization.LayerNormalization.Config(axis=[-1, -2]).make()
    x = test_utils.random_sequence(2, 3, 5)
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  @parameterized.parameters(
      itertools.product(
          (False, True),
          [
              ((2, 10, 4), [-1], [4]),
              ((2, 3, 5, 4), [-1], [4]),
              ((2, 3, 4, 9), [-2], [4]),
              ((2, 3, 4, 8), [-1, -2], [4, 8]),
          ],
      )
  )
  def test_layer_normalization(self, training, shape_axes):
    key = jax.random.PRNGKey(1234)
    shape, axes, expected_param_shape = shape_axes
    l = normalization.LayerNormalization.Config(
        axis=axes, name='layer_normalization'
    ).make()
    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'layer_normalization')
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])

    y = self.verify_contract(l, x, training=training)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'scale': jnp.zeros(expected_param_shape),
                'bias': jnp.zeros(expected_param_shape),
            }
        },
    )

    # Verify the train batch is normalized correctly.
    reduce_axes = tuple(
        a for a in range(len(shape)) if a in axes or a - len(shape) in axes
    )
    mean = np.mean(y.values, axis=reduce_axes)
    var = np.var(y.values, axis=reduce_axes)

    # Invalid timesteps will have a mean and variance of zero.
    chex.assert_trees_all_close(mean, np.zeros_like(mean), rtol=1e-6, atol=1e-6)
    mask = y.mask.astype(jnp.float32)
    mask = np.reshape(
        mask, mask.shape + (1,) * (len(mean.shape) - len(mask.shape))
    )
    chex.assert_trees_all_close(
        var, np.broadcast_to(mask, mean.shape), rtol=1e-4, atol=1e-4
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      config=(
          dict(training=True),
          dict(epsilon=1.0),
          dict(use_bias=False),
          dict(use_bias=False, use_scale=False),
          dict(reductions_in_at_least_fp32=False),
      ),
  )
  def test_layer_normalization_dtypes(self, param_dtype, input_dtype, config):
    key = jax.random.PRNGKey(1234)
    shape, axes, expected_param_shape = (2, 3, 4, 8), [-1, -2], [4, 8]
    training = config.pop('training', False)
    defaults = dict(
        axis=axes,
        epsilon=1e-6,
        use_bias=True,
        use_scale=True,
        reductions_in_at_least_fp32=True,
        param_dtype=param_dtype,
    )
    layer = normalization.LayerNormalization.Config(
        **(defaults | config)
    ).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)
    unboxed_variables = flax.core.meta.unbox(layer.variables)

    params = {}
    if layer.config.use_scale:
      params['scale'] = jnp.ones(expected_param_shape, dtype=param_dtype)
    if layer.config.use_bias:
      params['bias'] = jnp.zeros(expected_param_shape, dtype=param_dtype)
    if params:
      chex.assert_trees_all_equal(unboxed_variables['params'], params)
      chex.assert_trees_all_equal_dtypes(unboxed_variables['params'], params)
    else:
      self.assertNotIn('params', unboxed_variables)

    self.verify_contract(
        layer,
        inputs,
        training=training,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, input_dtype),
    )


class RMSNormalizationTest(test_utils.SequenceLayerTest):

  def test_invalid_axis(self):
    """Normalizing over the batch or time dimension is not allowed."""
    key = jax.random.PRNGKey(1234)
    l = normalization.RMSNormalization.Config(
        axis=[-1, -2],
    ).make()
    x = test_utils.random_sequence(2, 3, 5)
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  @parameterized.parameters(
      itertools.product(
          (False, True),
          [
              ((2, 10, 3), [-1], [3]),
              ((2, 3, 5, 9), [-1], [9]),
              ((2, 3, 5, 9), [-2], [5]),
              ((2, 3, 5, 9), [-1, -2], [5, 9]),
          ],
      )
  )
  def test_rms_normalization(self, training, shape_axes):
    key = jax.random.PRNGKey(1234)
    shape, axes, expected_param_shape = shape_axes
    epsilon = 1e-1
    l = normalization.RMSNormalization.Config(
        axes, epsilon=epsilon, name='rms_normalization'
    ).make()
    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'rms_normalization')
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])

    y = self.verify_contract(l, x, training=training)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'scale': jnp.zeros(expected_param_shape),
            }
        },
    )

    # Verify the train batch is normalized correctly.
    reduce_axes = tuple(
        a for a in range(len(shape)) if a in axes or a - len(shape) in axes
    )
    x_ss = np.mean(np.square(x.values), axis=reduce_axes, keepdims=True)

    y_expected = types.Sequence(
        x.values / np.sqrt(x_ss + epsilon), x.mask
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      config=(
          dict(training=True),
          dict(epsilon=1.0),
          dict(use_scale=False),
          dict(reductions_in_at_least_fp32=False),
      ),
  )
  def test_rms_normalization_dtypes(self, param_dtype, input_dtype, config):
    key = jax.random.PRNGKey(1234)
    shape, axes, expected_param_shape = (2, 3, 4, 8), [-1, -2], [4, 8]
    training = config.pop('training', False)
    defaults = dict(
        axis=axes,
        epsilon=1e-6,
        use_scale=True,
        reductions_in_at_least_fp32=True,
        param_dtype=param_dtype,
    )
    layer = normalization.RMSNormalization.Config(**(defaults | config)).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)
    unboxed_variables = flax.core.meta.unbox(layer.variables)

    expected_variables = {}
    if layer.config.use_scale:
      expected_variables['params'] = {
          'scale': jnp.ones(expected_param_shape, dtype=param_dtype)
      }
    chex.assert_trees_all_equal(unboxed_variables, expected_variables)
    chex.assert_trees_all_equal_dtypes(unboxed_variables, expected_variables)

    self.verify_contract(
        layer,
        inputs,
        training=training,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, input_dtype),
    )


class RmsNormalizeTest(parameterized.TestCase):

  @parameterized.parameters(
      ((2, 3, 8), -1),
      ((2, 3, 4, 8), (-2, -1)),
  )
  def test_matches_reference(self, shape, axes):
    x = jax.random.normal(jax.random.PRNGKey(0), shape)
    epsilon = 1e-1
    y = normalization.rms_normalize(x, axes=axes, epsilon=epsilon)
    mean_square = np.mean(np.square(x), axis=axes, keepdims=True)
    chex.assert_trees_all_close(
        y, x / np.sqrt(mean_square + epsilon), rtol=1e-5, atol=1e-5
    )

  @parameterized.product(
      reductions_in_at_least_fp32=(False, True),
      guard_against_excess_precision=(False, True),
  )
  def test_options(
      self, reductions_in_at_least_fp32, guard_against_excess_precision
  ):
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 8))
    kwargs = dict(
        reductions_in_at_least_fp32=reductions_in_at_least_fp32,
        guard_against_excess_precision=guard_against_excess_precision,
    )
    # The options preserve the input dtype and do not change the float32
    # result.
    y_bf16 = normalization.rms_normalize(x.astype(jnp.bfloat16), **kwargs)
    self.assertEqual(y_bf16.dtype, jnp.bfloat16)
    chex.assert_trees_all_close(
        normalization.rms_normalize(x, **kwargs),
        normalization.rms_normalize(x),
    )
    # Gradients flow through the guard.
    grad = jax.grad(
        lambda x: jnp.sum(normalization.rms_normalize(x, **kwargs) * x)
    )(x)
    self.assertTrue(np.all(np.isfinite(grad)))
    self.assertGreater(np.max(np.abs(grad)), 0.0)

  def test_zero_input_has_zero_gradient(self):
    x = jnp.zeros((2, 3, 8)).at[0].set(1.0)
    y, grad = jax.value_and_grad(
        lambda x: jnp.sum(normalization.rms_normalize(x))
    )(x)
    self.assertTrue(np.isfinite(y))
    chex.assert_trees_all_equal(grad[1], jnp.zeros_like(grad[1]))
    self.assertTrue(np.all(np.isfinite(grad)))

  def test_matches_rms_normalization_without_scale(self):
    x = test_utils.random_sequence(2, 3, 4, 8)
    l = normalization.RMSNormalization.Config(
        axis=(-2, -1), use_scale=False
    ).make()
    y = l.bind({}).layer(x, training=False)
    chex.assert_trees_all_close(
        y.values, normalization.rms_normalize(x.values, axes=(-2, -1))
    )


class BatchNormalizationTest(test_utils.SequenceLayerTest):

  def test_batch_normalization_invalid_axis(self):
    """Normalizing over the batch or time dimension is not allowed."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = normalization.BatchNormalization.Config(axis=0).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

    l = normalization.BatchNormalization.Config(axis=1).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

    l = normalization.BatchNormalization.Config(axis=2).make()
    self.init_and_bind_layer(key, l, x)

  @parameterized.parameters(
      ((4, 10, 3), -1, [3]),
      ((4, 3, 5, 9), -2, [5]),
      # TODO(rryan): Support multiple axes.
      # ((2, 3, 5, 9), [-1, -2], [5, 9]),
  )
  def test_batch_normalization(self, shape, axis, expected_param_shape):
    key = jax.random.PRNGKey(1234)
    epsilon = 1e-3
    l = normalization.BatchNormalization.Config(
        axis=axis, epsilon=epsilon, name='batch_normalization'
    ).make()
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'batch_normalization')

    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x, randomize_weights=False)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])

    unboxed_variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        unboxed_variables,
        {
            'batch_stats': {
                'batch_normalization': {
                    'mean': jnp.zeros(expected_param_shape),
                    'var': jnp.zeros(expected_param_shape),
                },
            },
            'params': {
                'batch_normalization': {
                    'scale': jnp.zeros(expected_param_shape),
                    'bias': jnp.zeros(expected_param_shape),
                },
            },
        },
    )

    expanded_param_shape = [1] * x.values.ndim
    expanded_param_shape[axis] = x.values.shape[axis]

    scale = unboxed_variables['params']['batch_normalization']['scale'].reshape(
        expanded_param_shape
    )
    bias = unboxed_variables['params']['batch_normalization']['bias'].reshape(
        expanded_param_shape
    )

    y_train, _ = l.apply(
        l.variables, x, training=True, method=l.layer, mutable=['batch_stats']
    )

    # Step-wise training is not supported.
    state = l.get_initial_state(
        batch_size=1, input_spec=x.channel_spec, training=True
    )
    with self.assertRaises(ValueError):
      l.step(x, state, training=True)

    # Verify the train batch is normalized correctly.
    reduce_axes = tuple(
        a for a in range(len(shape)) if a != axis and a - len(shape) != axis
    )

    expanded_mask = y_train.expanded_mask()
    y_unscaled = (y_train.values - bias) / scale
    mean = np.mean(
        y_unscaled, axis=reduce_axes, keepdims=True, where=expanded_mask
    )
    var = np.var(
        y_unscaled, axis=reduce_axes, keepdims=True, where=expanded_mask
    )
    chex.assert_trees_all_close(mean, jnp.zeros_like(mean), atol=1e-6)
    chex.assert_trees_all_close(var, jnp.ones_like(var), atol=1e-2)

    # Verify that layer-wise and step-wise processing are identical in
    # non-training mode.
    y_test = self.verify_contract(l, x, training=False)

    # Check that y2_np is correct given x, scale, bias and moving mean/var.
    moving_mean = unboxed_variables['batch_stats']['batch_normalization'][
        'mean'
    ].reshape(expanded_param_shape)
    moving_variance = unboxed_variables['batch_stats']['batch_normalization'][
        'var'
    ].reshape(expanded_param_shape)

    y_test_expected = types.Sequence(
        scale * (x.values - moving_mean) / np.sqrt(epsilon + moving_variance)
        + bias,
        x.mask,
    ).mask_invalid()
    self.assertSequencesClose(y_test, y_test_expected)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      config=(
          dict(epsilon=1.0),
          dict(use_bias=False),
          dict(use_bias=False, use_scale=False),
          dict(use_fast_variance=False),
      ),
  )
  def test_batch_normalization_dtypes(self, param_dtype, input_dtype, config):
    key = jax.random.PRNGKey(1234)
    name = 'batch_normalization'
    shape, axis, expected_param_shape = (4, 3, 5, 9), -2, [5]
    defaults = dict(
        axis=axis,
        epsilon=1e-3,
        use_bias=True,
        use_scale=True,
        use_fast_variance=True,
        param_dtype=param_dtype,
        name=name,
    )
    layer = normalization.BatchNormalization.Config(
        **(defaults | config)
    ).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)
    unboxed_variables = flax.core.meta.unbox(layer.variables)

    params = {}
    if layer.config.use_scale:
      params['scale'] = jnp.ones(expected_param_shape, dtype=param_dtype)
    if layer.config.use_bias:
      params['bias'] = jnp.zeros(expected_param_shape, dtype=param_dtype)
    if params:
      chex.assert_trees_all_equal(unboxed_variables['params'], {name: params})
      chex.assert_trees_all_equal_dtypes(
          unboxed_variables['params'], {name: params}
      )
    else:
      self.assertNotIn('params', unboxed_variables)

    # BN computes statistics in at least float32:
    stats_dtype = jnp.promote_types(input_dtype, jnp.float32)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        unboxed_variables['batch_stats'],
        {
            name: {
                'mean': jnp.zeros(expected_param_shape, dtype=stats_dtype),
                'var': jnp.zeros(expected_param_shape, dtype=stats_dtype),
            }
        },
    )

    self.verify_contract(
        layer,
        inputs,
        training=False,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, input_dtype),
    )

  @parameterized.product(use_fast_variance=(True, False))
  def test_batch_normalization_all_false_batch_training_finite_grads(
      self, use_fast_variance: bool
  ):
    raw_vals = jax.random.normal(
        jax.random.PRNGKey(0), (2, 3, 4), dtype=jnp.float32
    )
    x_unmasked = types.Sequence.from_lengths(raw_vals, jnp.array([0, 0]))
    x_zero = x_unmasked.mask_invalid()

    bn_layer = normalization.BatchNormalization.Config(
        use_fast_variance=use_fast_variance,
        name='batch_normalization',
    ).make()
    init_x = types.Sequence.from_lengths(raw_vals, jnp.array([2, 3]))
    variables = bn_layer.init(jax.random.PRNGKey(1), init_x, training=True)
    orig_batch_stats = {
        'batch_normalization': {
            'mean': jnp.full((4,), 2.5, dtype=jnp.float32),
            'var': jnp.full((4,), 1.7, dtype=jnp.float32),
        }
    }
    variables = {**variables, 'batch_stats': orig_batch_stats}

    def loss_fn(vars_in, inp_vals):
      y, updates = bn_layer.apply(
          vars_in,
          types.Sequence(inp_vals, x_unmasked.mask),
          training=True,
          method=bn_layer.layer,
          mutable=['batch_stats'],
      )
      return jnp.sum(y.mask_invalid().values), (y, updates)

    grad_fn = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
    jit_grad_fn = jax.jit(grad_fn)

    for inp_vals in (x_unmasked.values, x_zero.values):
      for fn in (grad_fn, jit_grad_fn):
        (loss, (y, updates)), (grads_params, grads_x) = fn(variables, inp_vals)
        self.assertAllEqual(jnp.isfinite(loss), True)
        self.assertAllEqual(jnp.isfinite(y.values), True)
        chex.assert_trees_all_equal(updates['batch_stats'], orig_batch_stats)
        for leaf in jax.tree.leaves((grads_params, grads_x)):
          self.assertAllEqual(jnp.isfinite(leaf), True)

  @parameterized.product(use_fast_variance=(True, False))
  def test_batch_normalization_zero_time_training_finite_grads(
      self, use_fast_variance: bool
  ):
    bn_layer = normalization.BatchNormalization.Config(
        use_fast_variance=use_fast_variance,
        name='batch_normalization',
    ).make()
    init_vals = jax.random.normal(
        jax.random.PRNGKey(0), (2, 3, 4), dtype=jnp.float32
    )
    init_x = types.Sequence.from_lengths(init_vals, jnp.array([2, 3]))
    ref_vars = bn_layer.init(jax.random.PRNGKey(1), init_x, training=True)
    orig_batch_stats = {
        'batch_normalization': {
            'mean': jnp.full((4,), 2.5, dtype=jnp.float32),
            'var': jnp.full((4,), 1.7, dtype=jnp.float32),
        }
    }

    x_empty = types.MaskedSequence(
        jnp.zeros((2, 0, 4), dtype=jnp.float32),
        jnp.zeros((2, 0), dtype=jnp.bool_),
    )
    empty_vars = bn_layer.init(jax.random.PRNGKey(2), x_empty, training=True)
    chex.assert_trees_all_equal_shapes_and_dtypes(empty_vars, ref_vars)
    empty_vars = {**empty_vars, 'batch_stats': orig_batch_stats}

    def empty_loss_fn(vars_in, inp_vals):
      y, updates = bn_layer.apply(
          vars_in,
          types.MaskedSequence(inp_vals, x_empty.mask),
          training=True,
          method=bn_layer.layer,
          mutable=['batch_stats'],
      )
      return jnp.sum(y.mask_invalid().values), (y, updates)

    (loss_e, (y_e, updates_e)), (grads_p_e, grads_x_e) = jax.jit(
        jax.value_and_grad(empty_loss_fn, argnums=(0, 1), has_aux=True)
    )(empty_vars, x_empty.values)
    self.assertEqual(y_e.shape, (2, 0, 4))
    self.assertAllEqual(jnp.isfinite(loss_e), True)
    chex.assert_trees_all_equal(updates_e['batch_stats'], orig_batch_stats)
    for leaf in jax.tree.leaves((grads_p_e, grads_x_e)):
      self.assertAllEqual(jnp.isfinite(leaf), True)


class GroupNormalizationTest(test_utils.SequenceLayerTest):

  def test_invalid_axis(self):
    """Normalizing over the batch or time dimension is not allowed."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = normalization.GroupNormalization.Config(num_groups=1, axis=0).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

    l = normalization.GroupNormalization.Config(num_groups=1, axis=1).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

    l = normalization.GroupNormalization.Config(num_groups=1, axis=2).make()
    self.init_and_bind_layer(key, l, x)

  def test_invalid_groups(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = normalization.GroupNormalization.Config(num_groups=2).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  @parameterized.parameters(
      itertools.product(
          [
              ((8, 6, 6), -1, 3, [6]),
              ((8, 6, 5, 6), -2, 5, [5]),
              ((8, 6, 5, 6), -2, 1, [5]),
          ],
          (False, True),
      )
  )
  def test_group_normalization(self, shape_axes, cumulative):
    key = jax.random.PRNGKey(1234)
    shape, axis, num_groups, expected_param_shape = shape_axes
    l = normalization.GroupNormalization.Config(
        num_groups=num_groups,
        cumulative=cumulative,
        axis=axis,
        name='group_normalization',
    ).make()
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'group_normalization')

    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x, randomize_weights=False)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])

    y = self.verify_contract(
        l,
        x,
        training=True,
        grad_rtol=1e-5,
        grad_atol=1e-4,
    )
    y_test = self.verify_contract(
        l,
        x,
        training=False,
        grad_rtol=1e-5,
        grad_atol=1e-4,
    )

    # Training mode doesn't affect behavior.
    self.assertSequencesEqual(y, y_test)

    unboxed_variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        unboxed_variables,
        {
            'params': {
                'scale': jnp.zeros(expected_param_shape),
                'bias': jnp.zeros(expected_param_shape),
            }
        },
    )

    axis = axis + x.ndim if axis < 0 else axis
    axis_dim = y.values.shape[axis]
    group_size = axis_dim // num_groups
    outer_dims, _, inner_dims = np.split(y.values.shape, [axis, axis + 1])

    expanded_param_shape = [1] * y.values.ndim
    expanded_param_shape[axis] = axis_dim
    scale = unboxed_variables['params']['scale'].reshape(expanded_param_shape)
    bias = unboxed_variables['params']['bias'].reshape(expanded_param_shape)

    y_grouped = np.reshape(
        (y.values - bias) / scale,
        outer_dims.tolist() + [num_groups, group_size] + inner_dims.tolist(),
    )

    if cumulative:
      # TODO(rryan): Test cumulative mode numerically.
      return

    reduction_dims = tuple(
        a for a in range(y_grouped.ndim) if a not in (0, axis)
    )

    expanded_mask = types.Sequence(y_grouped, x.mask).expanded_mask()

    # Check each group is mean zero and unit variance.
    mean = np.mean(
        y_grouped, axis=reduction_dims, keepdims=True, where=expanded_mask
    )
    var = np.var(
        y_grouped, axis=reduction_dims, keepdims=True, where=expanded_mask
    )

    # Handle zero length sequences. The moment calculation avoids NaNs by
    # capping divisors at 1.
    mean = np.where(np.isnan(mean), np.zeros_like(mean), mean)
    var = np.where(np.isnan(var), np.ones_like(var), var)

    chex.assert_trees_all_close(mean, jnp.zeros_like(mean), atol=1e-6)
    chex.assert_trees_all_close(var, jnp.ones_like(var), atol=1e-4)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      config=(
          dict(epsilon=1.0),
          dict(cumulative=True),
          dict(use_bias=False),
          dict(use_bias=False, use_scale=False),
      ),
      training=(False, True),
  )
  def test_group_normalization_dtypes(
      self, param_dtype, input_dtype, config, training
  ):
    key = jax.random.PRNGKey(1234)
    shape, axis, num_groups, expected_param_shape = (8, 6, 5, 4), -2, 5, [5]
    defaults = dict(
        num_groups=num_groups,
        axis=axis,
        epsilon=1e-6,
        cumulative=False,
        use_scale=True,
        use_bias=True,
        param_dtype=param_dtype,
    )
    layer = normalization.GroupNormalization.Config(
        **(defaults | config)
    ).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)
    unboxed_variables = flax.core.meta.unbox(layer.variables)

    params = {}
    if layer.config.use_scale:
      params['scale'] = jnp.ones(expected_param_shape, dtype=param_dtype)
    if layer.config.use_bias:
      params['bias'] = jnp.zeros(expected_param_shape, dtype=param_dtype)
    if params:
      chex.assert_trees_all_equal(unboxed_variables['params'], params)
      chex.assert_trees_all_equal_dtypes(unboxed_variables['params'], params)
    else:
      self.assertNotIn('params', unboxed_variables)

    self.verify_contract(
        layer,
        inputs,
        training=training,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, input_dtype),
    )

  def test_group_normalization_zero_length_sequence(self):
    key = jax.random.PRNGKey(1234)
    l = normalization.GroupNormalization.Config(
        num_groups=4,
        cumulative=False,
        axis=-1,
        name='group_normalization',
    ).make()

    x = types.MaskedSequence(jnp.zeros((1, 3, 8)), jnp.zeros((1, 3), jnp.bool_))
    l = self.init_and_bind_layer(key, l, x, randomize_weights=True)

    y = l.layer(x, training=False).mask_invalid()
    # GroupNormalization leaves the length zero sequences unchanged.
    self.assertSequencesEqual(x, y)


class InstanceNormalizationTest(test_utils.SequenceLayerTest):

  def test_invalid_axis(self):
    """Normalizing over batch/time or empty/out-of-range axes is disallowed."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    for bad_axis in (0, 1, -3, -2, 3, -4, ()):
      l = normalization.InstanceNormalization.Config(axis=bad_axis).make()
      with self.assertRaises(ValueError):
        self.init_and_bind_layer(key, l, x)

    x_2d = test_utils.random_sequence(2, 3)
    l_default = normalization.InstanceNormalization.Config().make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l_default, x_2d)

    l_valid = normalization.InstanceNormalization.Config(axis=2).make()
    self.init_and_bind_layer(key, l_valid, x)

  @parameterized.parameters(
      itertools.product(
          [
              ((8, 6, 6), -1, [6]),
              ((8, 6, 5, 6), -2, [5]),
              ((8, 6, 5, 6), [-1, -2], [5, 6]),
          ],
          (False, True),
      )
  )
  def test_instance_normalization(self, shape_axes, cumulative):
    key = jax.random.PRNGKey(1234)
    shape, axis, expected_param_shape = shape_axes
    l = normalization.InstanceNormalization.Config(
        cumulative=cumulative,
        axis=axis,
        name='instance_normalization',
    ).make()
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'instance_normalization')
    self.assertEqual(l.supports_step, cumulative)
    self.assertEqual(l.receptive_field, (-np.inf, 0 if cumulative else np.inf))

    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x, randomize_weights=False)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])

    if not cumulative:
      with self.assertRaises(ValueError):
        l.get_initial_state(shape[0], x.channel_spec, training=False)
      with self.assertRaises(ValueError):
        l.step(x, (), training=False)

    y = self.verify_contract(
        l,
        x,
        training=True,
        grad_rtol=1e-5,
        grad_atol=1e-4,
    )
    y_test = self.verify_contract(
        l,
        x,
        training=False,
        grad_rtol=1e-5,
        grad_atol=1e-4,
    )

    # Training mode doesn't affect behavior.
    self.assertSequencesEqual(y, y_test)

    unboxed_variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        unboxed_variables,
        {
            'params': {
                'scale': jnp.zeros(expected_param_shape),
                'bias': jnp.zeros(expected_param_shape),
            }
        },
    )

    # For single-axis configs, verify exact equivalence with GroupNormalization
    # when num_groups == num_channels.
    if isinstance(axis, int):
      resolved_axis = axis + len(shape) if axis < 0 else axis
      gn = normalization.GroupNormalization.Config(
          num_groups=shape[resolved_axis],
          axis=axis,
          cumulative=cumulative,
      ).make()
      gn = gn.bind(unboxed_variables)
      y_gn = gn.layer(x, training=False).mask_invalid()
      self.assertSequencesClose(y, y_gn)

    if cumulative:
      return

    axes_list = [axis] if isinstance(axis, int) else list(axis)
    resolved_axes = sorted(
        ax + len(shape) if ax < 0 else ax for ax in axes_list
    )
    expanded_param_shape = [
        shape[ax] if ax in resolved_axes else 1 for ax in range(len(shape))
    ]
    scale = unboxed_variables['params']['scale'].reshape(expanded_param_shape)
    bias = unboxed_variables['params']['bias'].reshape(expanded_param_shape)

    reduction_dims = tuple(
        a for a in range(len(shape)) if a not in (0, *resolved_axes)
    )
    x_masked = x.mask_invalid()
    expanded_mask = x_masked.expanded_mask()
    x_mean = np.mean(
        x_masked.values,
        axis=reduction_dims,
        keepdims=True,
        where=expanded_mask,
    )
    x_var = np.var(
        x_masked.values,
        axis=reduction_dims,
        keepdims=True,
        where=expanded_mask,
    )
    x_mean = np.where(np.isnan(x_mean), 0.0, x_mean)
    x_var = np.where(np.isnan(x_var), 0.0, x_var)
    y_expected = types.Sequence(
        scale * (x_masked.values - x_mean) / np.sqrt(x_var + l.config.epsilon)
        + bias,
        x.mask,
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      config=(
          dict(epsilon=1.0),
          dict(cumulative=True),
          dict(use_bias=False),
          dict(use_bias=False, use_scale=False),
          dict(guard_against_excess_precision=True),
          dict(cumulative=True, guard_against_excess_precision=True),
      ),
      training=(False, True),
  )
  def test_instance_normalization_dtypes(
      self, param_dtype, input_dtype, config, training
  ):
    key = jax.random.PRNGKey(1234)
    shape, axis, expected_param_shape = (8, 6, 5, 4), [-1, -2], [5, 4]
    defaults = dict(
        axis=axis,
        epsilon=1e-6,
        cumulative=False,
        use_scale=True,
        use_bias=True,
        param_dtype=param_dtype,
    )
    layer = normalization.InstanceNormalization.Config(
        **(defaults | config)
    ).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)
    unboxed_variables = flax.core.meta.unbox(layer.variables)

    params = {}
    if layer.config.use_scale:
      params['scale'] = jnp.ones(expected_param_shape, dtype=param_dtype)
    if layer.config.use_bias:
      params['bias'] = jnp.zeros(expected_param_shape, dtype=param_dtype)
    if params:
      chex.assert_trees_all_equal(unboxed_variables['params'], params)
      chex.assert_trees_all_equal_dtypes(unboxed_variables['params'], params)
    else:
      self.assertNotIn('params', unboxed_variables)

    self.verify_contract(
        layer,
        inputs,
        training=training,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, input_dtype),
    )

  def test_instance_normalization_zero_length_sequence(self):
    key = jax.random.PRNGKey(1234)
    l = normalization.InstanceNormalization.Config(
        cumulative=False,
        axis=-1,
        name='instance_normalization',
    ).make()

    x = types.MaskedSequence(jnp.zeros((1, 3, 8)), jnp.zeros((1, 3), jnp.bool_))
    l = self.init_and_bind_layer(key, l, x, randomize_weights=True)

    y = l.layer(x, training=False).mask_invalid()
    # InstanceNormalization leaves length-zero sequences unchanged.
    self.assertSequencesEqual(x, y)

    x_empty = test_utils.random_sequence(2, 0, 8)
    y_empty = l.layer(x_empty, training=False)
    self.assertEqual(y_empty.shape, (2, 0, 8))

  @parameterized.product(
      cumulative=(False, True),
      axis=(-1, (-2, -1)),
  )
  def test_instance_normalization_padded_finite_grads(self, cumulative, axis):
    raw_vals = jax.random.normal(
        jax.random.PRNGKey(0), (2, 5, 3, 4), dtype=jnp.float32
    )
    x_unmasked = types.Sequence.from_lengths(raw_vals, jnp.array([3, 0]))
    x_zero = x_unmasked.mask_invalid()

    in_config = normalization.InstanceNormalization.Config(
        axis=axis,
        cumulative=cumulative,
        name='instance_normalization',
    )
    model_config = combinators.Serial.Config([
        dense.Dense.Config(4, use_bias=False, name='in_dense'),
        in_config,
        dense.Dense.Config(3, name='out_dense'),
    ])
    model = model_config.make()
    variables = model.init(jax.random.PRNGKey(1), x_zero, training=True)

    def loss_layer(params, inp_vals):
      seq = types.Sequence(inp_vals, x_unmasked.mask)
      y = model.bind(params).layer(seq, training=True).mask_invalid()
      return jnp.sum(y.values)

    grad_fn = jax.jit(jax.grad(loss_layer, argnums=(0, 1)))
    for inp_vals in (x_unmasked.values, x_zero.values):
      grads_p, grads_x = grad_fn(variables, inp_vals)
      for leaf in jax.tree.leaves((grads_p, grads_x)):
        self.assertAllEqual(jnp.isfinite(leaf), True)


class ZeroInputStabilityTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      normalization.LayerNormalization.Config(epsilon=1e-32, use_bias=False),
      normalization.RMSNormalization.Config(epsilon=1e-32),
      # TODO(rryan): Fix BatchNormalization stability with all zero input.
      # normalization.BatchNormalization.Config(epsilon=1e-32, use_bias=False),
      normalization.GroupNormalization.Config(
          num_groups=2, epsilon=1e-32, use_bias=False
      ),
      normalization.GroupNormalization.Config(
          num_groups=2,
          epsilon=1e-32,
          cumulative=True,
          use_bias=False,
      ),
      normalization.InstanceNormalization.Config(epsilon=1e-32, use_bias=False),
      normalization.InstanceNormalization.Config(
          epsilon=1e-32,
          cumulative=True,
          use_bias=False,
      ),
  )
  def test_zero_input_gradient(self, norm_config):
    config = combinators.Repeat.Config(
        combinators.Serial.Config([
            dense.Dense.Config(8, use_bias=False),
            norm_config,
        ]),
        num_repeats=10,
    )
    x = types.Sequence.from_values(jnp.zeros((1, 1, 8)))
    l = self.init_and_bind_layer(jax.random.PRNGKey(42), config.make(), x)

    def f(params, x):
      y = (
          config.make()
          .bind(params, mutable='batch_stats')
          .layer(x, training=True)
          .mask_invalid()
      )
      return jnp.sum(y.values)

    grad_fn = jax.value_and_grad(f)
    outputs, grads = grad_fn(l.variables, x)

    self.assertAllEqual(jnp.isfinite(outputs), True)
    for grad in jax.tree.leaves(grads):
      self.assertAllEqual(jnp.isfinite(grad), True)


class WeightNormalizationTest(test_utils.SequenceLayerTest):

  def test_l2_normalization(self):
    epsilon = 1e-12
    normalizer = normalization.L2WeightNormalization.Config(
        name='l2_normalization',
        epsilon=epsilon,
    ).make()
    w = jnp.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    )
    key = jax.random.PRNGKey(0)
    params = normalizer.init(key, w=w, training=False)
    normalized = normalizer.apply(params, w=w, training=False)
    self.assertAllClose(
        normalized,
        w / (jnp.sqrt((w**2).sum(axis=[0], keepdims=True)) + epsilon),
    )

  @parameterized.product(kernel_size=[2, 3, 5], training=[True, False])
  def test_spectral_norm(self, kernel_size: int, training: bool):
    epsilon = 1e-12
    normalizer = normalization.SpectralWeightNormalization.Config(
        name='spectral_normalization',
        epsilon=epsilon,
        n_power_iteration=10,
    ).make()
    # This test is based on keras SpectralNormalizationTest.test_normalization,
    # which checks that SN normalizes weights by the maximum eigen value.
    w = np.random.rand(kernel_size, kernel_size).astype(np.float32)
    w = w @ w.T
    eigen_val, _ = jnp.linalg.eig(w)
    expected = w / jnp.max(jnp.abs(eigen_val))

    key = jax.random.PRNGKey(0)
    params = normalizer.init(key, w=w, training=training)
    normalized, _ = normalizer.apply(
        params,
        w=w,
        training=training,
        mutable=['batch_stats'],
    )
    self.assertAllClose(normalized, expected)


if __name__ == '__main__':
  test_utils.main()
