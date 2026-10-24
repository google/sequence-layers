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
from absl.testing import parameterized
import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import meta
from sequence_layers.jax import test_utils
from sequence_layers.jax import time_varying
from sequence_layers.jax import utils
from sequence_layers.jax._src import types


def _round_up_to_multiple_of(x: int, multiple_of: int) -> int:
  return (x + multiple_of - 1) // multiple_of * multiple_of


class SequenceEmbeddingTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      shape=((3, 4), (1, 2, 3), (2, 3, 5, 9)),
      round_multiple=(None, 128),
  )
  def test_constant_num_embeddings_per_step(
      self,
      shape: tuple[int, ...],
      round_multiple: int | None,
  ):
    key = jax.random.PRNGKey(1234)
    dimension, num_embeddings, num_steps = 8, 5, 7
    x = test_utils.random_sequence(
        *shape, dtype=jnp.int32, low=0, high=num_embeddings - 1
    )
    l = time_varying.SequenceEmbedding.Config(
        dimension=dimension,
        num_embeddings_per_step=num_embeddings,
        num_steps=num_steps,
        round_num_embeddings_to_multiple_of=round_multiple,
        name='sequence_embedding',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'sequence_embedding')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), shape[2:] + (dimension,)
    )
    y = self.verify_contract(
        l,
        x,
        training=False,
        # Integer tensors have no gradient to test.
        test_gradients=False,
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    ).mask_invalid()

    variables = flax.core.meta.unbox(l.variables)
    expected_num_embs = num_embeddings * num_steps
    if round_multiple:
      expected_num_embs = _round_up_to_multiple_of(
          expected_num_embs, round_multiple
      )
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'embedding': jnp.zeros((expected_num_embs, dimension)),
            }
        },
    )

    embedding = variables['params']['embedding']
    seqlen = shape[1]
    offsets = jnp.reshape(
        jnp.arange(seqlen) % num_steps, [seqlen] + [1] * (len(shape) - 2)
    )
    expected = types.Sequence(
        jnp.take(
            embedding,
            x.values + offsets * num_embeddings,
            axis=0,
        ),
        x.mask,
    ).mask_invalid()
    self.assertSequencesClose(y, expected)

  @parameterized.parameters(None, 20)
  def test_num_embeddings_per_step(self, round_multiple: int | None):
    key = jax.random.PRNGKey(1234)
    dimension, num_steps = 8, 8
    num_embeddings_per_step = (3, 5, 7, 11, 13, 17, 19, 23)

    x = types.Sequence.concatenate_sequences(
        test_utils.random_sequence(
            2,
            1,
            3,
            4,
            dtype=jnp.int32,
            low=0,
            high=n,
            random_lengths=False,
        )
        for n in num_embeddings_per_step
    )

    l = time_varying.SequenceEmbedding.Config(
        dimension=dimension,
        num_embeddings_per_step=num_embeddings_per_step,
        num_steps=num_steps,
        round_num_embeddings_to_multiple_of=round_multiple,
        name='sequence_embedding',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'sequence_embedding')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), x.channel_shape + (dimension,)
    )
    self.verify_contract(
        l,
        # Truncate for contract verification because of padding within
        # verify_contract.
        x[:4],
        training=False,
        # Integer tensors have no gradient to test.
        test_gradients=False,
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    )

    expected_num_embs = sum(num_embeddings_per_step)
    if round_multiple:
      expected_num_embs = _round_up_to_multiple_of(
          expected_num_embs, round_multiple
      )

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'embedding': jnp.zeros((expected_num_embs, dimension)),
            }
        },
    )

    y = l.layer(x, training=False)
    embedding = variables['params']['embedding']
    seqlen = x.shape[1]
    steps = jnp.arange(seqlen)
    offsets = np.cumsum((0,) + num_embeddings_per_step[:-1])
    offsets = jnp.take(offsets, steps)
    offsets = jnp.reshape(offsets, [1, seqlen] + [1] * (x.ndim - 2))
    expected = types.Sequence(
        jnp.take(
            embedding,
            x.values + offsets,
            axis=0,
        ),
        x.mask,
    ).mask_invalid()

    self.assertSequencesClose(y, expected)

  def test_out_of_range(self):
    key = jax.random.PRNGKey(1234)
    dimension, num_steps = 8, 8
    num_embeddings_per_step = (3, 5, 7, 11, 13, 17, 19, 23)

    x = types.Sequence.from_values(
        jnp.stack([
            jnp.array([-1, 0, 2, 3]),
            jnp.array([-1, 0, 4, 5]),
            jnp.array([-1, 0, 6, 7]),
            jnp.array([-1, 0, 10, 11]),
            jnp.array([-1, 0, 12, 13]),
            jnp.array([-1, 0, 16, 17]),
            jnp.array([-1, 0, 18, 19]),
            jnp.array([-1, 0, 22, 23]),
            # Step out of range.
            jnp.array([0, 0, 0, 0]),
        ])[jnp.newaxis, ...]
    )

    l = time_varying.SequenceEmbedding.Config(
        dimension=dimension,
        num_embeddings_per_step=num_embeddings_per_step,
        num_steps=num_steps,
        name='sequence_embedding',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    embedding = flax.core.meta.unbox(l.variables)['params']['embedding']
    y = l.layer(x, training=False)

    # The -1 and num_embeddings_per_step values get replaced with NaN.
    self.assertAllEqual(jnp.isnan(y.values[0, :-1, 0]), True)
    self.assertAllEqual(jnp.isnan(y.values[0, :-1, 3]), True)

    # The final step is all NaN since it's out of range.
    self.assertAllEqual(jnp.isnan(y.values[0, -1, :]), True)

    def get_embeddings(*indices):
      return jnp.take(embedding, jnp.array(indices), axis=0)

    expected_embeddings = jnp.stack([
        get_embeddings(0 + 0, 0 + 2),
        get_embeddings(3 + 0, 3 + 4),
        get_embeddings(8 + 0, 8 + 6),
        get_embeddings(15 + 0, 15 + 10),
        get_embeddings(26 + 0, 26 + 12),
        get_embeddings(39 + 0, 39 + 16),
        get_embeddings(56 + 0, 56 + 18),
        get_embeddings(75 + 0, 75 + 22),
    ])
    self.assertAllEqual(y.values[0, :-1, 1:3], expected_embeddings)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=False, compute=True)
  )
  def test_dtypes(self, param_dtype, compute_dtype):
    channels_shape = (3, 5)
    key = jax.random.PRNGKey(1234)
    dimension, num_embeddings, num_groups = 8, 5, 7
    l = time_varying.SequenceEmbedding.Config(
        dimension=dimension,
        num_embeddings_per_step=num_embeddings,
        num_steps=num_groups,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='sequence_embedding',
    ).make()
    x = test_utils.random_sequence(
        7, 9, *channels_shape, dtype=jnp.int32, low=0, high=num_embeddings - 1
    )
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),  # pyrefly: ignore[bad-argument-type]
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    )
    if compute_dtype:
      self.assertEqual(y.dtype, compute_dtype)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'embedding': jnp.zeros(
                    (num_embeddings * num_groups, dimension), dtype=param_dtype
                ),
            }
        },
    )


class SequenceDenseTest(test_utils.SequenceLayerTest):

  def test_sequence_dense(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    # We need to support more steps than the input time dim because
    # verify_contract() pads the input in various ways.
    input_time, num_steps = 4, 8
    input_dim, output_dim = 5, 6
    l = time_varying.SequenceDense.Config(
        features=output_dim,
        num_steps=num_steps,
        bias_init=nn.initializers.normal(),
        name='sequence_dense',
    ).make()
    x = test_utils.random_sequence(batch_size, input_time, input_dim)
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'sequence_dense')
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        (output_dim,),
    )

    y = self.verify_contract(l, x, training=False)

    params = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        params,
        {
            'params': {
                'kernel': jnp.zeros((num_steps, input_dim, output_dim)),
                'bias': jnp.zeros((
                    num_steps,
                    output_dim,
                )),
            }
        },
    )

    kernel = params['params']['kernel']
    bias = params['params']['bias']

    ys = []
    for i in range(x.shape[1]):
      kernel_i = kernel[i]
      bias_i = bias[i]
      x_i = x[:, i : i + 1]

      ys.append(
          x_i.apply_values(
              lambda v: jnp.einsum('...a,ab->...b', v, kernel_i) + bias_i  # pylint: disable=cell-var-from-loop
          )
      )

    expected = types.Sequence.concatenate_sequences(ys).mask_invalid()
    self.assertSequencesClose(y, expected)

  def test_out_of_range(self):
    key = jax.random.PRNGKey(1234)
    dimension, num_steps = 8, 8
    # Include one out of range step.
    x = types.Sequence.from_values(
        jnp.arange(1, num_steps + 2)[jnp.newaxis, :, jnp.newaxis]
    )

    l = time_varying.SequenceDense.Config(
        features=dimension,
        num_steps=num_steps,
        name='sequence_dense',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    kernel = variables['params']['kernel']
    bias = variables['params']['bias']
    y = l.layer(x, training=False)
    y_step, _, _ = utils.step_by_step_dynamic(l, x, training=False)

    # The final step is all NaN since it's out of range.
    self.assertAllEqual(jnp.isnan(y.values[0, -1, :]), True)
    self.assertAllEqual(jnp.isnan(y_step.values[0, -1, :]), True)

    def get_projection_and_bias(i):
      return kernel[i, 0] + bias[i]

    expected_embeddings = jnp.stack([
        1 * get_projection_and_bias(0),
        2 * get_projection_and_bias(1),
        3 * get_projection_and_bias(2),
        4 * get_projection_and_bias(3),
        5 * get_projection_and_bias(4),
        6 * get_projection_and_bias(5),
        7 * get_projection_and_bias(6),
        8 * get_projection_and_bias(7),
    ])
    self.assertAllEqual(y.values[0, :-1], expected_embeddings)
    self.assertAllEqual(y_step.values[0, :-1], expected_embeddings)

  @parameterized.product(
      test_utils.standard_dtype_configs(),
      use_bias=(True, False),
  )
  def test_dtypes(self, param_dtype, input_dtype, compute_dtype, use_bias):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    # We need to support more steps than the input time dim because
    # verify_contract() pads the input in various ways.
    input_time, num_steps = 4, 8
    input_dim, output_dim = 5, 6
    l = time_varying.SequenceDense.Config(
        output_dim,
        num_steps=num_steps,
        use_bias=use_bias,
        bias_init=nn.initializers.normal(),
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='sequence_dense',
    ).make()
    x = test_utils.random_sequence(
        batch_size, input_time, input_dim, random_mask=True, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),  # pyrefly: ignore[bad-argument-type]
    )
    if compute_dtype:
      self.assertEqual(y.dtype, compute_dtype)

    bias_parameters = {
        'bias': jnp.zeros(
            (
                num_steps,
                output_dim,
            ),
            dtype=param_dtype,
        )
    }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'kernel': jnp.zeros(
                    (num_steps, input_dim, output_dim), dtype=param_dtype
                ),
            } | (bias_parameters if use_bias else {})
        },
    )

  def test_kernel_init(self):
    key = jax.random.PRNGKey(1234)
    num_steps, input_dim, output_dim = 16, 128, 256
    l = time_varying.SequenceDense.Config(
        features=output_dim,
        num_steps=num_steps,
    ).make()
    x = test_utils.random_sequence(2, 4, input_dim)
    l = self.init_and_bind_layer(key, l, x)
    kernel_boxed = l.variables['params']['kernel']
    if hasattr(kernel_boxed, 'axes_types'):
      self.assertEqual(
          kernel_boxed.axes_types,
          (meta.AxisType.CHANNEL, meta.AxisType.FANIN, None),
      )
    kernel = flax.core.meta.unbox(kernel_boxed)
    expected_var = 1.0 / input_dim
    self.assertAlmostEqual(
        float(jnp.var(kernel)), expected_var, delta=expected_var * 0.1
    )


class MaskedDenseTest(test_utils.SequenceLayerTest):

  def test_causality(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    num_steps = 3
    input_dim, output_dim = 4, 5

    input_shape = (batch_size, num_steps, input_dim)
    output_shape = (batch_size, num_steps, output_dim)

    l = time_varying.MaskedDense.Config(
        features=output_dim,
        num_steps=num_steps,
        bias_init=nn.initializers.normal(),
    ).make()
    x = test_utils.random_sequence(*input_shape, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)

    @jax.jit
    def forward_fn(x):
      # We can't pass mask through jacfwd.
      x = types.Sequence.from_values(x)
      return l.layer(x, training=False).values

    y = forward_fn(x.values)
    self.assertEqual(y.shape, output_shape)

    # Confirm that autoregressive causality is obeyed.
    # Take Jacobian of y=[By, Ty, O] wrt x=[Bx, Tx, I].
    jac = jax.jacfwd(forward_fn)(x.values)  # [By, Ty, O, Bx, Tx, I]

    self.assertEqual(jac.shape, output_shape + input_shape)

    # Reduce Jacobian across channel dim to get boolean connectedness.
    # [By, Ty, O, Bx, Tx, I] -> [By, Ty, Bx, Tx]
    connected = jnp.any(jnp.not_equal(jac, 0.0), axis=[2, 5])

    for by in range(batch_size):
      for bx in range(batch_size):
        for ty in range(num_steps):  # y[by, ty]
          if bx == by:
            # For matching batch index, y[n] is only connected to x[<=n].
            for tx in range(ty + 1):  # x[bx=by, tx<=ty]
              self.assertTrue(connected[by, ty, bx, tx])
            for tx in range(ty + 1, num_steps):  # x[bx=by, tx>ty]
              self.assertFalse(connected[by, ty, bx, tx])
          else:
            # For non-matching batch index, nothing is connected.
            for tx in range(num_steps):  # x[bx!=by, tx]
              self.assertFalse(connected[by, ty, bx, tx])

  def test_masked_dense(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    # We need to support more steps than the input time dim because
    # verify_contract() pads the input in various ways.
    input_time, num_steps = 4, 8
    input_dim, output_dim = 5, 6

    l = time_varying.MaskedDense.Config(
        features=output_dim,
        num_steps=num_steps,
        bias_init=nn.initializers.normal(),
    ).make()
    x = test_utils.random_sequence(batch_size, input_time, input_dim)
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (output_dim,))

    # Don't use NaN for padding invariance checks since they can pass through
    # the causality mask.
    self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=1e9,
        test_receptive_field=False,
    )

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': jnp.zeros(
                    (num_steps, num_steps, input_dim, output_dim)
                ),
                'bias': jnp.zeros((
                    num_steps,
                    output_dim,
                )),
            }
        },
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(),
      use_bias=(True, False),
  )
  def test_dtypes(self, param_dtype, input_dtype, compute_dtype, use_bias):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    # We need to support more steps than the input time dim because
    # verify_contract() pads the input in various ways.
    input_time, num_steps = 4, 8
    input_dim, output_dim = 5, 6
    l = time_varying.MaskedDense.Config(
        output_dim,
        num_steps=num_steps,
        use_bias=use_bias,
        bias_init=nn.initializers.normal(),
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='masked_dense',
    ).make()
    x = test_utils.random_sequence(
        batch_size, input_time, input_dim, random_mask=True, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    # Don't use NaN for padding invariance checks since they can pass through
    # the causality mask.
    y = self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=1e9,
        test_receptive_field=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),  # pyrefly: ignore[bad-argument-type]
    )
    if compute_dtype:
      self.assertEqual(y.dtype, compute_dtype)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': (
                {
                    'kernel': jnp.zeros(
                        (num_steps, num_steps, input_dim, output_dim),
                        dtype=param_dtype,
                    ),
                }
                | (
                    {
                        'bias': jnp.zeros(
                            (
                                num_steps,
                                output_dim,
                            ),
                            dtype=param_dtype,
                        )
                    }
                    if use_bias
                    else {}
                )
            )
        },
    )

  def test_kernel_init(self):
    key = jax.random.PRNGKey(1234)
    num_steps, input_dim, output_dim = 16, 128, 256
    l = time_varying.MaskedDense.Config(
        features=output_dim,
        num_steps=num_steps,
    ).make()
    x = test_utils.random_sequence(2, 4, input_dim)
    l = self.init_and_bind_layer(key, l, x)
    kernel_boxed = l.variables['params']['kernel']
    if hasattr(kernel_boxed, 'axes_types'):
      self.assertEqual(
          kernel_boxed.axes_types,
          (
              meta.AxisType.FANIN,
              meta.AxisType.CHANNEL,
              meta.AxisType.FANIN,
              None,
          ),
      )
    kernel = flax.core.meta.unbox(kernel_boxed)
    expected_var = 1.0 / (num_steps * input_dim)
    self.assertAlmostEqual(
        float(jnp.var(kernel)), expected_var, delta=expected_var * 0.1
    )


class MaskedDenseV2Test(test_utils.SequenceLayerTest):

  def test_v1_v2_equivalence(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    num_steps = 4
    input_dim, output_dim = 3, 5

    input_shape = (batch_size, num_steps, input_dim)
    x = test_utils.random_sequence(*input_shape, random_lengths=False)

    l_v1 = time_varying.MaskedDense.Config(
        features=output_dim,
        num_steps=num_steps,
        bias_init=nn.initializers.normal(),
    ).make()
    l_v1 = self.init_and_bind_layer(key, l_v1, x)
    v1_params = flax.core.meta.unbox(l_v1.variables)['params']

    v2_params = {'params': {}}
    for t in range(num_steps):
      v2_params['params'][f'kernel_{t}'] = v1_params['kernel'][: t + 1, t, :, :]
    v2_params['params']['bias'] = v1_params['bias']

    l_v2 = (
        time_varying.MaskedDenseV2.Config(
            features=output_dim,
            num_steps=num_steps,
        )
        .make()
        .bind(v2_params)
    )

    # Compare layer() mode
    y_v1 = l_v1.layer(x, training=False)
    y_v2 = l_v2.layer(x, training=False)
    chex.assert_trees_all_close(y_v1.values, y_v2.values, rtol=1e-6, atol=1e-6)

    # Compare step() mode
    state_v1 = l_v1.get_initial_state(
        batch_size, x.channel_spec, training=False
    )
    state_v2 = l_v2.get_initial_state(
        batch_size, x.channel_spec, training=False
    )
    for i in range(num_steps):
      x_i = x[:, i : i + 1]
      y_v1_step, state_v1 = l_v1.step(x_i, state_v1, training=False)
      y_v2_step, state_v2 = l_v2.step(x_i, state_v2, training=False)
      chex.assert_trees_all_close(
          y_v1_step.values, y_v2_step.values, rtol=1e-6, atol=1e-6
      )

  def test_causality(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    num_steps = 3
    input_dim, output_dim = 4, 5

    input_shape = (batch_size, num_steps, input_dim)
    output_shape = (batch_size, num_steps, output_dim)

    l = time_varying.MaskedDenseV2.Config(
        features=output_dim,
        num_steps=num_steps,
        bias_init=nn.initializers.normal(),
    ).make()
    x = test_utils.random_sequence(*input_shape, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)

    @jax.jit
    def forward_fn(x):
      # We can't pass mask through jacfwd.
      x = types.Sequence.from_values(x)
      return l.layer(x, training=False).values

    y = forward_fn(x.values)
    self.assertEqual(y.shape, output_shape)

    # Confirm that autoregressive causality is obeyed.
    # Take Jacobian of y=[By, Ty, O] wrt x=[Bx, Tx, I].
    jac = jax.jacfwd(forward_fn)(x.values)  # [By, Ty, O, Bx, Tx, I]

    self.assertEqual(jac.shape, output_shape + input_shape)

    # Reduce Jacobian across channel dim to get boolean connectedness.
    # [By, Ty, O, Bx, Tx, I] -> [By, Ty, Bx, Tx]
    connected = jnp.any(jnp.not_equal(jac, 0.0), axis=[2, 5])

    for by in range(batch_size):
      for bx in range(batch_size):
        for ty in range(num_steps):  # y[by, ty]
          if bx == by:
            # For matching batch index, y[n] is only connected to x[<=n].
            for tx in range(ty + 1):  # x[bx=by, tx<=ty]
              self.assertTrue(connected[by, ty, bx, tx])
            for tx in range(ty + 1, num_steps):  # x[bx=by, tx>ty]
              self.assertFalse(connected[by, ty, bx, tx])
          else:
            # For non-matching batch index, nothing is connected.
            for tx in range(num_steps):  # x[bx!=by, tx]
              self.assertFalse(connected[by, ty, bx, tx])

  def test_masked_dense_v2(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    # We need to support more steps than the input time dim because
    # verify_contract() pads the input in various ways.
    input_time, num_steps = 4, 8
    input_dim, output_dim = 5, 6

    l = time_varying.MaskedDenseV2.Config(
        features=output_dim,
        num_steps=num_steps,
        bias_init=nn.initializers.normal(),
    ).make()
    x = test_utils.random_sequence(batch_size, input_time, input_dim)
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (output_dim,))

    # Don't use NaN for padding invariance checks since they can pass through
    # the causality mask.
    self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=1e9,
        test_receptive_field=False,
    )

    variables = flax.core.meta.unbox(l.variables)
    expected_params = {
        f'kernel_{t}': jnp.zeros((t + 1, input_dim, output_dim))
        for t in range(num_steps)
    }
    expected_params['bias'] = jnp.zeros((num_steps, output_dim))
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {'params': expected_params},
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(),
      use_bias=(True, False),
  )
  def test_dtypes(self, param_dtype, input_dtype, compute_dtype, use_bias):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    # We need to support more steps than the input time dim because
    # verify_contract() pads the input in various ways.
    input_time, num_steps = 4, 8
    input_dim, output_dim = 5, 6
    l = time_varying.MaskedDenseV2.Config(
        output_dim,
        num_steps=num_steps,
        use_bias=use_bias,
        bias_init=nn.initializers.normal(),
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='masked_dense_v2',
    ).make()
    x = test_utils.random_sequence(
        batch_size, input_time, input_dim, random_mask=True, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    # Don't use NaN for padding invariance checks since they can pass through
    # the causality mask.
    y = self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=1e9,
        test_receptive_field=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),  # pyrefly: ignore[bad-argument-type]
    )
    if compute_dtype:
      self.assertEqual(y.dtype, compute_dtype)

    expected_params = {
        f'kernel_{t}': jnp.zeros(
            (t + 1, input_dim, output_dim), dtype=param_dtype
        )
        for t in range(num_steps)
    }
    if use_bias:
      expected_params['bias'] = jnp.zeros(
          (num_steps, output_dim), dtype=param_dtype
      )

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {'params': expected_params},
    )


class SequenceAffineTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      training=(False, True),
      shape=((2, 4, 6), (2, 4, 3, 5)),
  )
  def test_sequence_affine(self, training, shape):
    key = jax.random.PRNGKey(1234)
    num_steps = 8
    channel_shape = shape[2:]
    l = time_varying.SequenceAffine.Config(
        num_steps=num_steps,
        scale_init=nn.initializers.normal(),
        bias_init=nn.initializers.normal(),
        name='sequence_affine',
    ).make()
    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'sequence_affine')
    self.assertEqual(l.get_output_shape_for_sequence(x), channel_shape)

    self.verify_contract(l, x, training=training)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'scale': jnp.zeros((num_steps, *channel_shape)),
                'bias': jnp.zeros((num_steps, *channel_shape)),
            }
        },
    )

  def test_matches_per_step(self):
    key = jax.random.PRNGKey(1234)
    batch_size, seqlen, input_dim = 2, 4, 6
    num_steps = 8
    l = time_varying.SequenceAffine.Config(
        num_steps=num_steps,
        scale_init=nn.initializers.normal(),
        bias_init=nn.initializers.normal(),
        name='sequence_affine',
    ).make()
    x = test_utils.random_sequence(batch_size, seqlen, input_dim)
    l = self.init_and_bind_layer(key, l, x)

    params = flax.core.meta.unbox(l.variables)['params']
    scale = params['scale']
    bias = params['bias']

    y = l.layer(x, training=False)

    # Calculate expected output by applying per-step scale and bias.
    ys = []
    for i in range(seqlen):
      x_i = x[:, i : i + 1]
      scaled = x_i.values * scale[i] + bias[i]
      ys.append(x_i.apply_values(lambda _, s=scaled: s))

    expected = types.Sequence.concatenate_sequences(ys).mask_invalid()
    self.assertSequencesClose(y, expected)

  def test_out_of_range(self):
    key = jax.random.PRNGKey(1234)
    num_steps = 8
    # Include one out of range step.
    x = types.Sequence.from_values(
        jnp.arange(1, num_steps + 2, dtype=jnp.float32)[
            jnp.newaxis, :, jnp.newaxis
        ]
    )

    l = time_varying.SequenceAffine.Config(
        num_steps=num_steps,
        name='sequence_affine',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    y = l.layer(x, training=False)
    y_step, _, _ = utils.step_by_step_dynamic(l, x, training=False)

    # The final step is all NaN since it's out of range.
    self.assertAllEqual(jnp.isnan(y.values[0, -1, :]), True)
    self.assertAllEqual(jnp.isnan(y_step.values[0, -1, :]), True)

    # Steps in range are not NaN.
    self.assertAllEqual(jnp.isnan(y.values[0, :-1, :]), False)
    self.assertAllEqual(jnp.isnan(y_step.values[0, :-1, :]), False)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True, compute=False),
      use_bias=(True, False),
      use_scale=(True, False),
  )
  def test_dtypes(self, param_dtype, input_dtype, use_bias, use_scale):
    key = jax.random.PRNGKey(1234)
    shape = (2, 4, 4, 8)
    channel_shape = shape[2:]
    num_steps = 8
    layer = time_varying.SequenceAffine.Config(
        num_steps=num_steps,
        use_bias=use_bias,
        use_scale=use_scale,
        param_dtype=param_dtype,
    ).make()
    inputs = test_utils.random_sequence(*shape, dtype=input_dtype)
    layer = self.init_and_bind_layer(key, layer, inputs)

    self.verify_contract(
        layer,
        inputs,
        training=False,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, input_dtype),  # pyrefly: ignore[bad-argument-type]
    )

    expected_params = {}
    if use_scale:
      expected_params['scale'] = jnp.zeros(
          (num_steps, *channel_shape), dtype=param_dtype
      )
    if use_bias:
      expected_params['bias'] = jnp.zeros(
          (num_steps, *channel_shape), dtype=param_dtype
      )

    expected_variables = {'params': expected_params} if expected_params else {}
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(layer.variables),
        expected_variables,
    )

  def test_zero_init_scale(self):
    key = jax.random.PRNGKey(1234)
    num_steps = 8
    x = test_utils.random_sequence(2, 4, 5)
    layer = time_varying.SequenceAffine.Config(
        num_steps=num_steps,
        use_scale=True,
        use_bias=False,
        scale_init=nn.initializers.zeros_init(),
    ).make()
    layer = self.init_and_bind_layer(key, layer, x)
    y = layer.layer(x, training=False)
    chex.assert_trees_all_close(
        y.values, jnp.zeros_like(y.values), rtol=1e-6, atol=1e-6
    )


if __name__ == '__main__':
  test_utils.main()
