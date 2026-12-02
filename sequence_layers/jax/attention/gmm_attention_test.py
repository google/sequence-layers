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
from absl.testing import parameterized
import chex
import flax
import jax
import jax.numpy as jnp
from sequence_layers.jax import meta
from sequence_layers.jax import test_utils
from sequence_layers.jax.attention import gmm_attention


class GmmAttentionTest(test_utils.SequenceLayerTest):

  def _verify_gmm_attention(self, num_heads, units_per_head, monotonic):
    key = jax.random.PRNGKey(1234)
    batch_size, source_time, source_channels = 2, 11, 5
    channels = 3
    num_components = 7
    source_name = 'source'
    l = gmm_attention.GmmAttention.Config(
        source_name,
        num_heads=num_heads,
        units_per_head=units_per_head,
        num_components=num_components,
        monotonic=monotonic,
        init_offset_bias=1.0,
        init_scale_bias=1.0,
        name='gmm_attention',
    ).make()
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = test_utils.random_sequence(
        batch_size, source_time, source_channels
    )
    constants = {source_name: source}

    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'gmm_attention')

    # Shapes here should be the FlaxEinsumDense equation's second argument.
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'hidden': {
                    'kernel': jnp.zeros((channels, num_heads, units_per_head)),
                },
                'output': {
                    'kernel': jnp.zeros(
                        (num_heads, units_per_head, num_components, 3)
                    ),
                    'bias': jnp.zeros((num_heads, num_components, 3)),
                },
            },
        },
    )

    for time in [11, 12]:
      x = test_utils.random_sequence(
          batch_size, time, channels, random_mask=True
      )
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants=constants),
          (num_heads, source_channels),
      )
      self.verify_contract(
          l,
          x,
          training=False,
          constants=constants,
          pad_constants=True,
          atol=1e-5,
          rtol=1e-5,
          grad_atol=1e-5,
          grad_rtol=1e-5,
      )

  @parameterized.parameters(
      (1, 2),
      (3, 5),
  )
  def test_gmm_attention_monotonic(self, num_heads, units_per_head):
    self._verify_gmm_attention(num_heads, units_per_head, monotonic=True)

  @parameterized.parameters(
      (1, 2),
      (3, 5),
  )
  def test_gmm_attention_non_monotonic(self, num_heads, units_per_head):
    self._verify_gmm_attention(num_heads, units_per_head, monotonic=False)

  def test_emit_outputs(self):
    """Run a separate test since verify_contract() can't return emits."""
    key = jax.random.PRNGKey(1234)
    num_heads, units_per_head, monotonic = 3, 5, True
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    l = gmm_attention.GmmAttention.Config(
        source_name,
        num_heads=num_heads,
        units_per_head=units_per_head,
        num_components=5,
        monotonic=monotonic,
        init_offset_bias=1.0,
        init_scale_bias=1.0,
        name='gmm_attention',
    ).make()
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = test_utils.random_sequence(
        batch_size, source_time, source_channels
    )
    constants = {source_name: source}
    time, channels = 7, 3
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    _, emits = l.layer_with_emits(x, training=False, constants=constants)
    self.assertEqual(
        emits.probabilities_by_source[source_name].values.shape,
        (batch_size, time, num_heads, source_time),
    )

    # Only run three timesteps of the sequence.
    x = x[:, :3]
    _, _, emits = l.step_with_emits(
        x,
        l.get_initial_state(
            batch_size=batch_size,
            input_spec=x.channel_spec,
            training=False,
            constants=constants,
        ),
        training=False,
        constants=constants,
    )
    self.assertEqual(
        emits.probabilities_by_source[source_name].values.shape,
        (batch_size, 3, num_heads, source_time),
    )

  def test_sharding_metadata(self):
    source_name = 'source'
    l = gmm_attention.GmmAttention.Config(
        source_name,
        num_heads=4,
        units_per_head=8,
        num_components=6,
        monotonic=True,
        hidden_kernel_sharding=('data', 'model', None),
        output_kernel_sharding=('model', None, None, None),
        output_bias_sharding=('model', None, None),
        name='gmm_attention',
    ).make()
    x = test_utils.random_sequence(2, 1, 4)
    constants = {source_name: test_utils.random_sequence(2, 5, 3)}
    variables = l.init(
        jax.random.PRNGKey(0), x, training=False, constants=constants
    )
    hidden_kernel = variables['params']['hidden']['kernel']
    output_kernel = variables['params']['output']['kernel']
    output_bias = variables['params']['output']['bias']
    for param, expected_spec in (
        (
            hidden_kernel,
            jax.sharding.PartitionSpec('data', 'model', None),
        ),
        (
            output_kernel,
            jax.sharding.PartitionSpec('model', None, None, None),
        ),
        (
            output_bias,
            jax.sharding.PartitionSpec('model', None, None),
        ),
    ):
      self.assertIsInstance(param, meta.Partitioned)
      self.assertIsInstance(param.value, jax.Array)
      self.assertEqual(param.get_partition_spec(), expected_spec)
    if hasattr(output_bias, 'projectable'):
      self.assertTrue(getattr(hidden_kernel, 'projectable'))
      self.assertTrue(getattr(output_kernel, 'projectable'))
      self.assertFalse(getattr(output_bias, 'projectable'))

  @parameterized.product(
      input_dtype=(jnp.bfloat16, jnp.float16),
      monotonic=(True, False),
  )
  def test_low_precision_inputs(self, input_dtype, monotonic):
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels = 2, 6, 3
    source_time, source_channels = 7, 4
    source_name = 'source'
    layer = gmm_attention.GmmAttention.Config(
        source_name=source_name,
        num_heads=2,
        units_per_head=4,
        num_components=3,
        monotonic=monotonic,
        precision=jax.lax.Precision.HIGHEST,
    ).make()
    self.assertEqual(layer.get_output_dtype(input_dtype), jnp.float32)

    source = test_utils.random_sequence(
        batch_size,
        source_time,
        source_channels,
        dtype=input_dtype,
        random_mask=True,
    )
    constants = {source_name: source}
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype, random_mask=True
    )
    bound = self.init_and_bind_layer(key, layer, x, constants=constants)
    self.assertEqual(
        bound.get_output_dtype(input_dtype, constants=constants), jnp.float32
    )
    self.verify_contract(
        bound,
        x,
        training=False,
        constants=constants,
        pad_constants=True,
        atol=1e-2,
        rtol=1e-2,
        grad_atol=5e-2,
        grad_rtol=5e-2,
    )

    low_prec_vars = test_utils.cast_from_to(
        bound.variables, jnp.float32, input_dtype
    )
    bound_low = layer.bind(low_prec_vars)
    self.assertEqual(
        bound_low.get_output_dtype(input_dtype, constants=constants),
        input_dtype,
    )
    y_low = bound_low.layer(x, training=False, constants=constants)
    self.assertEqual(y_low.dtype, input_dtype)

  @parameterized.parameters(True, False)
  def test_masked_source_nan_and_inf_do_not_leak(self, monotonic):
    key = jax.random.PRNGKey(42)
    source_name = 'source'
    layer = gmm_attention.GmmAttention.Config(
        source_name=source_name,
        num_heads=2,
        units_per_head=3,
        num_components=2,
        monotonic=monotonic,
    ).make()

    q = test_utils.random_sequence(2, 4, 3, random_mask=False)
    src_clean = test_utils.random_sequence(
        2, 5, 4, random_lengths=False
    ).pad_time(0, 2, valid=False)
    bound = self.init_and_bind_layer(
        key, layer, q, constants={source_name: src_clean}
    )
    y_clean = bound.layer(
        q, training=False, constants={source_name: src_clean}
    ).mask_invalid()

    for bad_val in (jnp.nan, jnp.inf):
      src_bad = src_clean.mask_invalid(bad_val)
      y_layer = bound.layer(
          q, training=False, constants={source_name: src_bad}
      ).mask_invalid()
      self.assertFalse(bool(jnp.isnan(y_layer.values).any()))
      self.assertFalse(bool(jnp.isinf(y_layer.values).any()))
      self.assertSequencesClose(y_clean, y_layer)

      state = bound.get_initial_state(
          2, q.channel_spec, training=False, constants={source_name: src_bad}
      )
      y_step, _ = bound.step(
          q[:, :1], state, training=False, constants={source_name: src_bad}
      )
      y_step = y_step.mask_invalid()
      self.assertFalse(bool(jnp.isnan(y_step.values).any()))
      self.assertFalse(bool(jnp.isinf(y_step.values).any()))

  def test_monotonic_state_unchanged_on_invalid_query_steps(self):
    key = jax.random.PRNGKey(7)
    source_name = 'source'
    layer = gmm_attention.GmmAttention.Config(
        source_name=source_name,
        num_heads=2,
        units_per_head=3,
        num_components=2,
        monotonic=True,
        init_offset_bias=1.0,
    ).make()

    src = test_utils.random_sequence(1, 6, 3, random_lengths=False)
    constants = {source_name: src}
    q_valid = test_utils.random_sequence(1, 2, 2, random_lengths=False)
    bound = self.init_and_bind_layer(key, layer, q_valid, constants=constants)

    # Compact valid queries [q0, q1] vs queries with invalid holes
    # [q0, hole, hole, q1].
    y_compact = bound.layer(q_valid, training=False, constants=constants)

    q_hole_0 = q_valid[:, :1]
    q_hole_invalid = (
        test_utils.random_sequence(1, 0, 2, random_lengths=False)
        .pad_time(0, 2, valid=False)
        .mask_invalid(jnp.nan)
    )
    q_hole_1 = q_valid[:, 1:2]
    q_with_holes = q_hole_0.concatenate(q_hole_invalid).concatenate(q_hole_1)

    s0 = bound.get_initial_state(
        1, q_valid.channel_spec, training=False, constants=constants
    )
    y0, s1 = bound.step(q_hole_0, s0, training=False, constants=constants)
    _, s2 = bound.step(
        q_hole_invalid[:, :1], s1, training=False, constants=constants
    )
    _, s3 = bound.step(
        q_hole_invalid[:, 1:2], s2, training=False, constants=constants
    )
    self.assertAllEqual(s1, s2)
    self.assertAllEqual(s1, s3)
    y1, _ = bound.step(q_hole_1, s3, training=False, constants=constants)

    self.assertAllClose(y0.values, y_compact.values[:, :1])
    self.assertAllClose(y1.values, y_compact.values[:, 1:2])

    y_holes_layer = bound.layer(
        q_with_holes, training=False, constants=constants
    )
    self.assertAllClose(y_holes_layer.values[:, :1], y_compact.values[:, :1])
    self.assertAllClose(y_holes_layer.values[:, 3:4], y_compact.values[:, 1:2])


if __name__ == '__main__':
  test_utils.main()
