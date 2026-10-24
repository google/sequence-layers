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
import jax
import jax.numpy as jnp
from sequence_layers.jax import position
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import dot_product_self_attention_v2
from sequence_layers.jax.attention import test_utils as attention_test_utils


class DotProductSelfAttentionV2Test(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      # max_past_horizon > 0, max_future_horizon == 0. Steppable.
      (1, 2, 3, 0),
      (3, 5, 3, 0),
      # max_past_horizon > 0, max_future_horizon > 0. Steppable.
      (3, 5, 3, 2),
      (3, 5, 3, 5),
      # max_past_horizon == -1, max_future_horizon > 0. Not steppable.
      (3, 5, -1, 2),
      # max_past_horizon > 0, max_future_horizon == -1. Not steppable.
      (3, 5, 3, -1),
      # max_past_horizon == -1, max_future_horizon == -1. Not steppable.
      (3, 5, -1, -1),
  )
  def test_dot_product_self_attention_v2(
      self,
      num_heads,
      units_per_head,
      max_past_horizon,
      max_future_horizon,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        precision=jax.lax.Precision.HIGHEST,
        per_dim_scale=True,
        flash_attention_query_block_size=17,
        flash_attention_key_block_size=31,
        name='dot_product_self_attention_v2',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dot_product_self_attention_v2')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )
    self.assertEqual(
        l.supports_step, max_past_horizon >= 0 and max_future_horizon >= 0
    )
    self.assertEqual(l.input_latency, max(0, max_future_horizon))

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        input_projection=l.config.input_projection,
    )

    x = test_utils.random_sequence(batch_size, 64, channels, random_mask=True)
    self.verify_contract(
        l,
        x,
        training=False,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(),
      config=(
          dict(per_dim_scale=True),
          dict(attention_logits_soft_cap=50.0),
          dict(max_future_horizon=0),
          dict(max_past_horizon=3, max_future_horizon=3),
          dict(max_past_horizon=0, max_future_horizon=-1),
          dict(
              query_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000
              ),
              key_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000
              ),
              # RoPE requires even embeddings:
              units_per_head=4,
          ),
      ),
  )
  def test_dtypes(self, param_dtype, input_dtype, compute_dtype, config):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    random_mask = True
    defaults = dict(
        num_heads=4,
        units_per_head=3,
        max_past_horizon=-1,
        precision=jax.lax.Precision.HIGHEST,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
    )
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        **(defaults | config)
    ).make()

    channels = 2
    x = test_utils.random_sequence(
        batch_size, 1, channels, random_mask=random_mask, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    x = test_utils.random_sequence(
        batch_size,
        3,
        channels,
        random_mask=random_mask,
        dtype=input_dtype,
    )
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),  # pyrefly: ignore[bad-argument-type]
    )

  def test_query_key_value_network_supports_step(
      self,
  ):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 1, 3)
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=3,
        units_per_head=5,
        max_past_horizon=3,
        query_network=position.AddTimingSignal.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)

    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=3,
        units_per_head=5,
        max_past_horizon=3,
        query_network=test_utils.NonSteppableLayer.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=3,
        units_per_head=5,
        max_past_horizon=3,
        query_network=position.AddTimingSignal.Config(),
        key_network=test_utils.NonSteppableLayer.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=3,
        units_per_head=5,
        max_past_horizon=3,
        query_network=position.AddTimingSignal.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=test_utils.NonSteppableLayer.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

  @parameterized.product(
      (
          # CombinedQueryKeyValueProjection. GQA is not supported.
          {  # MHA, no sharing.
              'input_projection': common.CombinedQueryKeyValueProjection(),
              'num_heads': 3,
              'num_kv_heads': None,
          },
          {  # MHA, sharing supported.
              'input_projection': common.CombinedQueryKeyValueProjection(
                  share_kv_projection=True
              ),
              'num_heads': 3,
              'num_kv_heads': None,
          },
          # SeparateQueryKeyValueProjection. MHA and GQA supported.
          {  # MHA, sharing not supported.
              'input_projection': common.SeparateQueryKeyValueProjection(),
              'num_heads': 3,
              'num_kv_heads': None,
          },
          {  # GQA, sharing not supported.
              'input_projection': common.SeparateQueryKeyValueProjection(),
              'num_heads': 6,
              'num_kv_heads': 3,
          },
          # QueryAndKeyValueProjection. MHA and GQA supported.
          {  # MHA, sharing not supported.
              'input_projection': common.QueryAndKeyValueProjection(),
              'num_heads': 3,
              'num_kv_heads': None,
          },
          {  # GQA, sharing not supported.
              'input_projection': common.QueryAndKeyValueProjection(),
              'num_heads': 6,
              'num_kv_heads': 3,
          },
          # QueryAndSharedKeyValueProjection. MHA and GQA supported.
          {  # MHA, sharing required.
              'input_projection': common.QueryAndSharedKeyValueProjection(),
              'num_heads': 3,
              'num_kv_heads': None,
          },
          {  # GQA, sharing required.
              'input_projection': common.QueryAndSharedKeyValueProjection(),
              'num_heads': 6,
              'num_kv_heads': 3,
          },
      ),
  )
  def test_projection_config(
      self,
      input_projection: common.QueryKeyValueProjectionConfig,
      num_heads: int,
      num_kv_heads: int | None,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, units_per_head = 2, 5
    max_past_horizon = 7
    max_future_horizon = 11
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=input_projection,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        precision=jax.lax.Precision.HIGHEST,
        name='dot_product_self_attention_v2',
    ).make()

    # Input length is unlikely to affect this test so no need to sweep it.
    x = test_utils.random_sequence(batch_size, 16, 2)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dot_product_self_attention_v2')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, max(0, max_future_horizon))

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        input_projection=input_projection,
    )

    self.verify_contract(
        l,
        x,
        training=False,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  @parameterized.parameters(
      # max_past_horizon > 0, max_future_horizon == 0. Steppable.
      (3, 5, 3, 0),
      # max_past_horizon > 0, max_future_horizon > 0. Steppable.
      (3, 5, 3, 2),
  )
  def test_use_kv_cache_ringbuffer(
      self,
      num_heads,
      units_per_head,
      max_past_horizon,
      max_future_horizon,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        precision=jax.lax.Precision.HIGHEST,
        per_dim_scale=True,
        use_kv_cache_ringbuffer=True,
        flash_attention_query_block_size=32,
        flash_attention_key_block_size=32,
        name='dot_product_self_attention_v2',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 64, channels, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dot_product_self_attention_v2')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )
    self.assertEqual(
        l.supports_step, max_past_horizon >= 0 and max_future_horizon >= 0
    )
    self.assertEqual(l.input_latency, max(0, max_future_horizon))

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        input_projection=l.config.input_projection,
    )

    self.verify_contract(
        l,
        x,
        training=False,
        # Ring buffer does not support step size > 1.
        test_2x_step=False,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  @parameterized.parameters(1, 2)
  def test_use_kv_cache_ringbuffer_gqa(self, num_kv_heads: int):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    num_heads = 8
    units_per_head = 16
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        max_past_horizon=4,
        max_future_horizon=0,
        precision=jax.lax.Precision.HIGHEST,
        per_dim_scale=True,
        use_kv_cache_ringbuffer=True,
        input_projection=common.SeparateQueryKeyValueProjection(),
        name='dot_product_self_attention_v2',
    ).make()

    channels = 4
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        input_projection=l.config.input_projection,
    )

    for time in [1, 4, 9]:
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(
            batch_size, time, channels, random_mask=True
        )
        self.verify_contract(
            l,
            x,
            training=False,
            # Ring buffer does not support step size > 1.
            test_2x_step=False,
            grad_atol=1e-5,
            grad_rtol=1e-5,
        )

  @parameterized.parameters(False, True)
  def test_position_and_segment_ids_name(self, as_sequence: bool):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    seq_len = 8

    layer_no_pos = (
        dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
            num_heads=2,
            units_per_head=3,
            max_past_horizon=4,
            max_future_horizon=4,
            name='dot_product_self_attention_v2',
        ).make()
    )

    layer_pos = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=2,
        units_per_head=3,
        max_past_horizon=4,
        max_future_horizon=4,
        position_name='pos',
        segment_ids_name='seg',
        name='dot_product_self_attention_v2',
    ).make()

    x = test_utils.random_sequence(batch_size, seq_len, 1)
    # Positions match what would be generated internally: 0, 1, 2...
    pos = jnp.tile(jnp.arange(seq_len)[jnp.newaxis, :], (batch_size, 1))
    seg = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    if as_sequence:
      pos = types.Sequence.from_values(pos)
      seg = types.Sequence.from_values(seg)
    constants = {'pos': pos, 'seg': seg}

    variables_no_pos = layer_no_pos.init(key, x, training=False)
    variables_pos = layer_pos.init(key, x, training=False, constants=constants)
    chex.assert_trees_all_close(variables_no_pos, variables_pos)

    with self.assertRaises(ValueError):
      layer_pos.apply(
          variables_pos,
          x,
          training=False,
          constants={'seg': seg},
          method=layer_pos.layer_with_emits,
      )

    with self.assertRaises(ValueError):
      layer_pos.apply(
          variables_pos,
          x,
          training=False,
          constants={'pos': pos},
          method=layer_pos.layer_with_emits,
      )

    y_no_pos, _ = layer_no_pos.apply(
        variables_no_pos,
        x,
        training=False,
        method=layer_no_pos.layer_with_emits,
    )
    y_pos, _ = layer_pos.apply(
        variables_pos,
        x,
        training=False,
        constants=constants,
        method=layer_pos.layer_with_emits,
    )
    self.assertSequencesClose(y_no_pos, y_pos)

    state_pos = layer_pos.apply(
        variables_pos,
        batch_size,
        x.channel_spec,
        training=False,
        constants=constants,
        method=layer_pos.get_initial_state,
    )
    # state tuple: (kv_bundle, time_step, ...)
    self.assertIsNone(state_pos[1])

    state_no_pos = layer_no_pos.apply(
        variables_no_pos,
        batch_size,
        x.channel_spec,
        training=False,
        method=layer_no_pos.get_initial_state,
    )
    self.assertIsNotNone(state_no_pos[1])

    step_size = 2
    x_step = test_utils.random_sequence(batch_size, step_size, 1)
    pos_step0 = jnp.tile(
        jnp.arange(step_size)[jnp.newaxis, :], (batch_size, 1)
    )
    seg_step0 = jnp.ones((batch_size, step_size), dtype=jnp.int32)
    if as_sequence:
      pos_step0 = types.Sequence.from_values(pos_step0)
      seg_step0 = types.Sequence.from_values(seg_step0)
    constants_step0 = {'pos': pos_step0, 'seg': seg_step0}

    with self.assertRaises(ValueError):
      layer_pos.apply(
          variables_pos,
          x_step,
          state_pos,
          training=False,
          constants={'seg': seg_step0},
          method=layer_pos.step_with_emits,
      )

    with self.assertRaises(ValueError):
      layer_pos.apply(
          variables_pos,
          x_step,
          state_pos,
          training=False,
          constants={'pos': pos_step0},
          method=layer_pos.step_with_emits,
      )

    y_step_no_pos, state_no_pos, _ = layer_no_pos.apply(  # pyrefly: ignore[bad-unpacking]
        variables_no_pos,
        x_step,
        state_no_pos,
        training=False,
        method=layer_no_pos.step_with_emits,
    )

    y_step_pos, state_pos, _ = layer_pos.apply(  # pyrefly: ignore[bad-unpacking]
        variables_pos,
        x_step,
        state_pos,
        training=False,
        constants=constants_step0,
        method=layer_pos.step_with_emits,
    )

    self.assertSequencesClose(y_step_no_pos, y_step_pos)
    self.assertIsNotNone(state_no_pos[1])  # pyrefly: ignore[bad-index]
    self.assertIsNone(state_pos[1])  # pyrefly: ignore[bad-index]


if __name__ == '__main__':
  test_utils.main()
