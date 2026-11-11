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
import jax
import jax.numpy as jnp
from sequence_layers.jax import position
from sequence_layers.jax import test_utils
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import multi_source_dot_product_attention
from sequence_layers.jax.attention import test_utils as attention_test_utils


class MultiSourceDotProductAttentionTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      {
          'num_heads': 1,
          'units_per_head': 2,
          'use_separate_kv_projections': False,
      },
      {
          'num_heads': 3,
          'units_per_head': 5,
          'use_separate_kv_projections': False,
      },
      {
          'num_heads': 3,
          'units_per_head': 5,
          'use_separate_kv_projections': True,
      },
  )
  def test_multi_source_dot_product_attention(
      self,
      num_heads: int,
      units_per_head: int,
      use_separate_kv_projections: bool,
  ):
    key = jax.random.PRNGKey(1234)
    time, channels = 11, 3
    batch_size, source_time, source_channels = 2, 11, 2
    source1_name, source2_name = 'source1', 'source2'
    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        source_names=(source1_name, source2_name),
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=num_heads,
        units_per_head=units_per_head,
        per_dim_scale=True,
        use_separate_kv_projections=use_separate_kv_projections,
        name='multi_source_dot_product_attention',
    ).make()

    x = test_utils.random_sequence(batch_size, time, channels)

    source1 = test_utils.random_sequence(
        batch_size, source_time, source_channels
    )
    source2 = test_utils.random_sequence(
        batch_size, source_time * 2, source_channels
    )
    constants = {source1_name: source1, source2_name: source2}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'multi_source_dot_product_attention')

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        constants=constants,
        input_projection=l.config.input_projection,
        kv_projection_source_names=(source1_name, source2_name)
        if use_separate_kv_projections
        else (),
    )

    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        (num_heads, units_per_head),
    )
    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  def test_segment_ids_and_positions_sequences(self):
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels = 2, 5, 3
    s1_time, s2_time, source_channels = 4, 6, 2
    layer = (
        multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
            source_names=('s1', 's2'),
            flash_attention_query_block_size=2,
            flash_attention_source_block_sizes=(2, 3),
            num_heads=2,
            units_per_head=4,
            query_positions_name='qp',
            query_segment_ids_name='qs',
            source_position_names=('sp1', 'sp2'),
            source_segment_ids_names=('ss1', 'ss2'),
        ).make()
    )

    x = test_utils.random_sequence(
        batch_size, time, channels, random_lengths=False
    )
    seq_cls = type(x.unmask())
    s1 = test_utils.random_sequence(
        batch_size, s1_time, source_channels, random_lengths=False
    )
    s2 = test_utils.random_sequence(
        batch_size, s2_time, source_channels, random_lengths=False
    )

    qp = seq_cls(
        jnp.broadcast_to(jnp.arange(time, dtype=jnp.int32), (batch_size, time)),
        jnp.ones((batch_size, time), dtype=jnp.bool_),
    )
    qs = seq_cls(
        jnp.array([[0, 0, 1, 1, 1], [1, 1, 0, 0, 1]], dtype=jnp.int32),
        jnp.ones((batch_size, time), dtype=jnp.bool_),
    )
    sp1 = seq_cls(
        jnp.broadcast_to(
            jnp.arange(s1_time, dtype=jnp.int32), (batch_size, s1_time)
        ),
        jnp.ones((batch_size, s1_time), dtype=jnp.bool_),
    )
    sp2 = seq_cls(
        jnp.broadcast_to(
            jnp.arange(s2_time, dtype=jnp.int32), (batch_size, s2_time)
        ),
        jnp.ones((batch_size, s2_time), dtype=jnp.bool_),
    )
    ss1 = seq_cls(
        jnp.array([[0, 0, 1, 1], [1, 0, 0, 1]], dtype=jnp.int32),
        jnp.ones((batch_size, s1_time), dtype=jnp.bool_),
    )
    ss2 = seq_cls(
        jnp.array([[0, 1, 1, 0, 1, 1], [1, 1, 0, 0, 0, 1]], dtype=jnp.int32),
        jnp.ones((batch_size, s2_time), dtype=jnp.bool_),
    )
    constants = {
        's1': s1,
        's2': s2,
        'qp': qp,
        'qs': qs,
        'sp1': sp1,
        'sp2': sp2,
        'ss1': ss1,
        'ss2': ss2,
    }
    bound = self.init_and_bind_layer(
        key, layer, x, randomize_weights=True, constants=constants
    )
    y_layer = bound.layer(x, training=False, constants=constants)

    # Verify step-by-step equivalence with streamed query positions/segments.
    state = bound.get_initial_state(
        batch_size, x.channel_spec, training=False, constants=constants
    )
    step_outputs = []
    for t in range(time):
      step_constants = dict(
          constants,
          qp=qp[:, t : t + 1],
          qs=qs[:, t : t + 1],
      )
      y_t, state = bound.step(
          x[:, t : t + 1], state, training=False, constants=step_constants
      )
      step_outputs.append(y_t)
    y_step = seq_cls.concatenate_sequences(step_outputs)
    self.assertSequencesClose(y_layer, y_step, atol=1e-5, rtol=1e-5)

    # Verify SegmentMask isolates segment 0 queries from segment 1 keys.
    s1_perturbed = seq_cls(
        jnp.where(
            (ss1.values == 1)[:, :, jnp.newaxis], s1.values + 100.0, s1.values
        ),
        s1.mask,
    )
    s2_perturbed = seq_cls(
        jnp.where(
            (ss2.values == 1)[:, :, jnp.newaxis], s2.values + 100.0, s2.values
        ),
        s2.mask,
    )
    y_perturbed = bound.layer(
        x,
        training=False,
        constants=dict(constants, s1=s1_perturbed, s2=s2_perturbed),
    )
    # Batch 0 queries 0..1 and batch 1 queries 2..3 have segment_id == 0.
    self.assertAllClose(
        y_layer.values[0, :2], y_perturbed.values[0, :2], atol=1e-5, rtol=1e-5
    )
    self.assertAllClose(
        y_layer.values[1, 2:4], y_perturbed.values[1, 2:4], atol=1e-5, rtol=1e-5
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(),
      config=(
          dict(per_dim_scale=True),
          dict(attention_logits_soft_cap=20.0),
          dict(
              query_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=1000
              ),
              key_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=1000
              ),
          ),
      ),
  )
  def test_dtypes(self, param_dtype, input_dtype, compute_dtype, config):
    key = jax.random.PRNGKey(1234)
    batch_size, source_time, source_channels = 3, 7, 4
    random_mask = True
    source_name = 'source'
    num_heads, units_per_head = 2, 6
    defaults = dict(
        source_names=source_name,
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=num_heads,
        units_per_head=units_per_head,
        precision=jax.lax.Precision.HIGHEST,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
    )
    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        **(defaults | config)
    ).make()

    source = test_utils.random_sequence(
        batch_size,
        source_time,
        source_channels,
        random_mask=random_mask,
        dtype=input_dtype,
    )
    constants = {source_name: source}
    time, channels = 5, 2
    x = test_utils.random_sequence(
        batch_size, time, channels, random_mask=random_mask, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, constants=constants, input_projection=l.config.input_projection
    )

    x = test_utils.random_sequence(
        batch_size, time, channels, random_mask=random_mask, dtype=input_dtype
    )
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        (num_heads, units_per_head),
    )
    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
    )

  @parameterized.product(
      config=(
          dict(per_dim_scale=True),
          dict(attention_logits_soft_cap=20.0),
          dict(
              query_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=1000
              ),
              key_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=1000
              ),
          ),
      )
  )
  def test_bf16_mode(self, config):
    """Tests that when inputs / params are bfloat16, the output is bfloat16."""
    key = jax.random.PRNGKey(1234)
    batch_size, source_time, source_channels = 3, 7, 4
    random_mask = True
    source_name = 'source'
    num_heads, units_per_head = 2, 6
    defaults = dict(
        source_names=source_name,
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=num_heads,
        units_per_head=units_per_head,
        precision=jax.lax.Precision.HIGHEST,
    )
    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        **(defaults | config)
    ).make()

    source = test_utils.random_sequence(
        batch_size,
        source_time,
        source_channels,
        random_mask=random_mask,
        dtype=jnp.bfloat16,
    )
    constants = {source_name: source}
    time, channels = 5, 2
    x = test_utils.random_sequence(
        batch_size, time, channels, random_mask=random_mask, dtype=jnp.bfloat16
    )
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    bf16_params = test_utils.cast_from_to(
        l.variables, jnp.float32, jnp.bfloat16
    )
    l = l.bind(bf16_params)
    y = l.layer(x, training=False, constants=constants)
    self.assertEqual(y.dtype, jnp.bfloat16)

  def test_query_key_value_network_supports_step(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 1, 3)
    source = test_utils.random_sequence(2, 1, 5)
    constants = {'source': source}
    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        'source',
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=3,
        units_per_head=5,
        query_network=position.AddTimingSignal.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    self.assertTrue(l.supports_step)

    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        'source',
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=3,
        units_per_head=5,
        query_network=test_utils.NonSteppableLayer.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    self.assertFalse(l.supports_step)

    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        'source',
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=3,
        units_per_head=5,
        query_network=position.AddTimingSignal.Config(),
        key_network=test_utils.NonSteppableLayer.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    # Even if key / value network not steppable, we can still step.
    self.assertTrue(l.supports_step)

    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        'source',
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=3,
        units_per_head=5,
        query_network=position.AddTimingSignal.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=test_utils.NonSteppableLayer.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    # Even if key / value network not steppable, we can still step.
    self.assertTrue(l.supports_step)

  @parameterized.product(
      (
          {
              'input_projection': common.SeparateQueryKeyValueProjection(),
              'num_heads': 3,
          },
          {
              'input_projection': common.QueryAndKeyValueProjection(),
              'num_heads': 3,
          },
          {
              'input_projection': common.QueryAndSharedKeyValueProjection(),
              'num_heads': 3,
          },
      ),
  )
  def test_projection_config(
      self,
      input_projection: (
          common.SeparateQueryKeyValueProjection
          | common.QueryAndKeyValueProjection
          | common.QueryAndSharedKeyValueProjection
      ),
      num_heads: int,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    units_per_head = 5
    l = multi_source_dot_product_attention.MultiSourceDotProductAttention.Config(
        source_name,
        flash_attention_source_block_sizes=3,
        flash_attention_query_block_size=5,
        num_heads=num_heads,
        input_projection=input_projection,
        units_per_head=units_per_head,
        per_dim_scale=True,
        name='multi_source_dot_product_attention',
    ).make()

    source = test_utils.random_sequence(
        batch_size, source_time, source_channels
    )
    constants = {source_name: source}
    channels = 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'multi_source_dot_product_attention')

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        constants=constants,
        input_projection=l.config.input_projection,
    )

    x = test_utils.random_sequence(batch_size, 10, channels)
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        (num_heads, units_per_head),
    )
    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )


if __name__ == '__main__':
  test_utils.main()
