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
import dataclasses
from typing import Any

from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from sequence_layers.jax import position
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import blockwise_dot_product_self_attention
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import test_utils as attention_test_utils


class BlockwiseDotProductSelfAttentionTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      # max_past_horizon > 0, max_future_horizon == 0. Steppable.
      (3, 5, 3, 0),
      # max_past_horizon > 0, max_future_horizon > 0. Steppable.
      (3, 5, 2, 1),
      (3, 5, 2, 3),
      # max_past_horizon == -1, max_future_horizon > 0. Not steppable.
      (3, 5, -1, 2),
      # max_past_horizon > 0, max_future_horizon == -1. Not steppable.
      (3, 5, 2, -1),
      # max_past_horizon == -1, max_future_horizon == -1. Not steppable.
      (3, 5, -1, -1),
  )
  def test_blockwise_dot_product_self_attention(
      self,
      num_heads,
      units_per_head,
      max_past_horizon_blocks,
      max_future_horizon_blocks,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    block_size = 4
    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=block_size,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon_blocks=max_past_horizon_blocks,
        max_future_horizon_blocks=max_future_horizon_blocks,
        precision=jax.lax.Precision.HIGHEST,
        per_dim_scale=True,
        flash_attention_query_block_size=31,
        flash_attention_key_block_size=17,
        name='blockwise_dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 64, channels, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 4)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'blockwise_dot_product_self_attention')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )
    self.assertEqual(
        l.supports_step,
        max_past_horizon_blocks >= 0 and max_future_horizon_blocks >= 0,
    )
    self.assertEqual(
        l.input_latency, max(0, max_future_horizon_blocks * block_size)
    )

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l,
        x,
        input_projection=l.config.input_projection,
    )

    self.verify_contract(
        l,
        x,
        training=False,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  def test_blockwise_dot_product_self_attention_ringbuffer(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    block_size = 4
    num_heads = 3
    units_per_head = 5
    max_past_horizon_blocks = 2
    max_future_horizon_blocks = 1

    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=block_size,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon_blocks=max_past_horizon_blocks,
        max_future_horizon_blocks=max_future_horizon_blocks,
        precision=jax.lax.Precision.HIGHEST,
        per_dim_scale=True,
        use_kv_cache_ringbuffer=True,
        name='blockwise_dot_product_self_attention_ringbuffer',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 64, channels, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.config.use_kv_cache_ringbuffer)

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
          dict(max_future_horizon_blocks=0),
          dict(max_past_horizon_blocks=3, max_future_horizon_blocks=3),
          dict(max_past_horizon_blocks=0, max_future_horizon_blocks=-1),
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
        block_size=3,
        num_heads=4,
        units_per_head=3,
        max_past_horizon_blocks=-1,
        precision=jax.lax.Precision.HIGHEST,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
    )
    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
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
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
    )

  def test_query_key_value_network_supports_step(
      self,
  ):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 1, 3)
    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=3,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=3,
        query_network=position.AddTimingSignal.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)

    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=3,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=3,
        query_network=test_utils.NonSteppableLayer.Config(),
        key_network=position.AddTimingSignal.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=3,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=3,
        query_network=position.AddTimingSignal.Config(),
        key_network=test_utils.NonSteppableLayer.Config(),
        value_network=position.AddTimingSignal.Config(),
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=3,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=3,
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
    block_size = 4
    max_past_horizon_blocks = 1
    max_future_horizon_blocks = 2
    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=block_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=input_projection,
        max_past_horizon_blocks=max_past_horizon_blocks,
        max_future_horizon_blocks=max_future_horizon_blocks,
        precision=jax.lax.Precision.HIGHEST,
        name='blockwise_dot_product_self_attention',
    ).make()

    # Input length is unlikely to affect this test so no need to sweep it.
    x = test_utils.random_sequence(batch_size, 16, 2)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, block_size)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'blockwise_dot_product_self_attention')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )
    self.assertTrue(l.supports_step)
    self.assertEqual(
        l.input_latency, max(0, max_future_horizon_blocks * block_size)
    )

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

  @parameterized.parameters(False, True)
  def test_position_and_segment_ids_name(self, as_sequence: bool):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    seq_len = 8
    block_size = 4

    layer_no_pos = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=block_size,
        num_heads=2,
        units_per_head=3,
        max_past_horizon_blocks=1,
        max_future_horizon_blocks=1,
        name='blockwise_dot_product_self_attention',
    ).make()

    layer_pos = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=block_size,
        num_heads=2,
        units_per_head=3,
        max_past_horizon_blocks=1,
        max_future_horizon_blocks=1,
        position_name='pos',
        segment_ids_name='seg',
        name='blockwise_dot_product_self_attention',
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

    bound_no_pos = layer_no_pos.bind(variables_no_pos)
    bound_pos = layer_pos.bind(variables_pos)

    y_no_pos, _ = bound_no_pos.layer_with_emits(x, training=False)
    y_pos, _ = bound_pos.layer_with_emits(
        x, training=False, constants=constants
    )
    self.assertSequencesClose(y_no_pos, y_pos)

    state_pos = bound_pos.get_initial_state(
        batch_size,
        x.channel_spec,
        training=False,
        constants=constants,
    )
    # state tuple: (kv_bundle, time_step, ...)
    self.assertIsNone(state_pos[1])

    state_no_pos = bound_no_pos.get_initial_state(
        batch_size,
        x.channel_spec,
        training=False,
    )
    self.assertIsNotNone(state_no_pos[1])

    x_step = test_utils.random_sequence(batch_size, block_size, 1)
    pos_step0 = jnp.tile(
        jnp.arange(block_size)[jnp.newaxis, :], (batch_size, 1)
    )
    seg_step0 = jnp.ones((batch_size, block_size), dtype=jnp.int32)
    if as_sequence:
      pos_step0 = types.Sequence.from_values(pos_step0)
      seg_step0 = types.Sequence.from_values(seg_step0)
    constants_step0 = {'pos': pos_step0, 'seg': seg_step0}

    with self.assertRaises(ValueError):
      bound_pos.step_with_emits(
          x_step,
          state_pos,
          training=False,
          constants={'seg': seg_step0},
      )

    with self.assertRaises(ValueError):
      bound_pos.step_with_emits(
          x_step,
          state_pos,
          training=False,
          constants={'pos': pos_step0},
      )

    y_step_no_pos, state_no_pos, _ = bound_no_pos.step_with_emits(
        x_step,
        state_no_pos,
        training=False,
    )

    y_step_pos, state_pos, _ = bound_pos.step_with_emits(
        x_step,
        state_pos,
        training=False,
        constants=constants_step0,
    )

    self.assertSequencesClose(y_step_no_pos, y_step_pos)
    self.assertIsNotNone(state_no_pos[1])
    self.assertIsNone(state_pos[1])

  @parameterized.named_parameters(
      dict(
          testcase_name='current_block_only_zero_horizons',
          block_size=3,
          num_kv_heads=None,
          horizons_blocks=(0, 0),
          flash_block_sizes=(256, 256),
          expect_no_while=True,
      ),
      dict(
          testcase_name='non_divisible_block_size_single_shot',
          block_size=3,
          num_kv_heads=None,
          horizons_blocks=(2, 1),
          flash_block_sizes=(256, 256),
          expect_no_while=True,
      ),
      dict(
          testcase_name='gqa_packed_segments_causal_blocks_single_shot',
          block_size=4,
          num_kv_heads=2,
          horizons_blocks=(1, 0),
          flash_block_sizes=(256, 256),
          expect_no_while=True,
      ),
      dict(
          testcase_name='gqa_packed_segments_chunked_scan',
          block_size=3,
          num_kv_heads=2,
          horizons_blocks=(2, 1),
          flash_block_sizes=(32, 32),
          expect_no_while=False,
      ),
      dict(
          testcase_name='disabled_by_default_uses_scan',
          block_size=4,
          num_kv_heads=2,
          horizons_blocks=(1, 0),
          flash_block_sizes=(256, 256),
          expect_no_while=False,
          enable_local_self_attention=False,
      ),
  )
  def test_local_fast_path_parity_and_hlo(
      self,
      block_size: int,
      num_kv_heads: int | None,
      horizons_blocks: tuple[int, int],
      flash_block_sizes: tuple[int, int],
      expect_no_while: bool,
      enable_local_self_attention: bool = True,
  ):
    key = jax.random.PRNGKey(2026)
    batch_size = 2
    # Multiple of block_size (3 and 4) exceeding _LOCAL_SLIDING_WINDOW_TILE_SIZE
    # (128) + window_span so 128-token local tiles cut mid-block.
    seq_len = 300
    channels = 4
    num_heads = 4
    units_per_head = 6
    max_past_blocks, max_future_blocks = horizons_blocks
    q_block_size, k_block_size = flash_block_sizes

    layer = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=block_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=common.SeparateQueryKeyValueProjection(),
        max_past_horizon_blocks=max_past_blocks,
        max_future_horizon_blocks=max_future_blocks,
        position_name='x_pos',
        segment_ids_name='x_seg',
        attention_logits_soft_cap=30.0,
        per_dim_scale=True,
        flash_attention_query_block_size=q_block_size,
        flash_attention_key_block_size=k_block_size,
        precision=jax.lax.Precision.HIGHEST,
        experimental_enable_local_self_attention=enable_local_self_attention,
        name='blockwise_local_fast_attn',
    ).make()

    x = test_utils.random_sequence(
        batch_size, seq_len, channels, random_mask=True
    )
    x_mask = x.mask.at[0, 120:145].set(False)
    x = types.Sequence(x.values, x_mask).mask_invalid()

    seg_lengths = (53, 89, 71, 87)
    seg_row = jnp.concatenate([
        jnp.full((length,), idx, dtype=jnp.int32)
        for idx, length in enumerate(seg_lengths)
    ])
    pos_row = jnp.concatenate(
        [jnp.arange(length, dtype=jnp.int32) for length in seg_lengths]
    )
    x_seg = jnp.tile(seg_row[jnp.newaxis, :], (batch_size, 1))
    x_pos = jnp.tile(pos_row[jnp.newaxis, :], (batch_size, 1))
    constants = {'x_pos': x_pos, 'x_seg': x_seg}

    bound = self.init_and_bind_layer(
        key, layer, x, randomize_weights=True, constants=constants
    )
    variables = bound.variables

    def loss_fn(vars_tree, x_vals):
      seq = types.Sequence(x_vals, x.mask)
      out = (
          layer.bind(vars_tree)
          .layer(seq, training=False, constants=constants)
          .mask_invalid()
      )
      return jnp.mean(out.values * jnp.arange(1, units_per_head + 1)), out

    (_, y_fast), grads_fast = jax.value_and_grad(
        loss_fn, argnums=(0, 1), has_aux=True
    )(variables, x.values)

    def dense_ref_loss_fn(vars_tree, x_vals):
      params = jax.tree.map(
          lambda v: v.value if hasattr(v, 'value') else v,
          vars_tree['params'],
          is_leaf=lambda v: hasattr(v, 'value'),
      )
      q = jnp.einsum(
          'btd,dnh->btnh', x_vals, params['query_projection']['kernel']
      )
      k_self = jnp.einsum(
          'btd,dnh->btnh', x_vals, params['key_projection']['kernel']
      )
      x_masked = jnp.where(x.mask[:, :, jnp.newaxis], x_vals, 0)
      v_self = jnp.einsum(
          'btd,dnh->btnh', x_masked, params['value_projection']['kernel']
      )
      eff_nk = num_kv_heads or num_heads
      nqpk = num_heads // eff_nk
      expand_kv = lambda arr: jnp.tile(arr, (1, 1, nqpk, 1))

      block_dist = (x_pos // block_size)[:, :, jnp.newaxis] - (
          x_pos // block_size
      )[:, jnp.newaxis, :]
      self_mask = (
          x.mask[:, jnp.newaxis, :]
          & (x_seg[:, :, jnp.newaxis] == x_seg[:, jnp.newaxis, :])
          & (block_dist <= max_past_blocks)
          & (block_dist >= -max_future_blocks)
      )[:, jnp.newaxis, :, :]

      ref_vals, _ = common.multi_key_value_dot_product_attention(
          queries=q,
          kv_buffers=((expand_kv(k_self), expand_kv(v_self), self_mask),),
          logit_bias=None,
          attention_logits_soft_cap=30.0,
          attention_probabilities_dropout=None,
          per_dim_scale=params['per_dim_scale'],
          per_dim_key_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=True,
          compute_dtype=None,
      )
      out = types.Sequence(ref_vals, x.mask).mask_invalid()
      return jnp.mean(out.values * jnp.arange(1, units_per_head + 1)), out

    (_, y_ref), grads_ref = jax.value_and_grad(
        dense_ref_loss_fn, argnums=(0, 1), has_aux=True
    )(variables, x.values)

    self.assertSequencesClose(y_fast, y_ref, atol=1e-5, rtol=1e-5)
    chex.assert_trees_all_close(grads_fast, grads_ref, atol=1e-5, rtol=1e-5)

    ir_text = (
        jax.jit(
            lambda v, xv: layer.bind(v)
            .layer(
                types.Sequence(xv, x.mask),
                training=False,
                constants=constants,
            )
            .values
        )
        .lower(variables, x.values)
        .as_text()
    )
    self.assertIsNotNone(ir_text)
    if expect_no_while:
      self.assertNotIn('while(', ir_text)
    else:
      self.assertIn('while(', ir_text)

  def test_value_network_constants_and_query_network_mask(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 8, 4, random_mask=True)
    constants = {
        'value_scale': jnp.array([2.5, 1.5], dtype=jnp.float32)[
            :, jnp.newaxis, jnp.newaxis, jnp.newaxis
        ]
    }
    l_const = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=2,
        num_heads=2,
        units_per_head=4,
        max_past_horizon_blocks=1,
        max_future_horizon_blocks=1,
        precision=jax.lax.Precision.HIGHEST,
        value_network=test_utils.ScaleByConstantLayer.Config(),
    ).make()
    l_const = self.init_and_bind_layer(key, l_const, x, constants=constants)
    self.verify_contract(
        l_const,
        x,
        training=False,
        constants=constants,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

    for net_name in ('query_network', 'key_network', 'value_network'):
      with self.subTest(net_name=net_name):
        mask_config = test_utils.MaskTimestepsLayer.Config(
            period=3, invalid_remainder=1
        )
        l_mask = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
            block_size=2,
            num_heads=2,
            units_per_head=4,
            max_past_horizon_blocks=1,
            max_future_horizon_blocks=1,
            precision=jax.lax.Precision.HIGHEST,
            query_network=mask_config if net_name == 'query_network' else None,
            key_network=mask_config if net_name == 'key_network' else None,
            value_network=mask_config if net_name == 'value_network' else None,
        ).make()
        l_mask = self.init_and_bind_layer(key, l_mask, x)
        if net_name == 'query_network':
          y = l_mask.layer(x, training=False)
          expected_mask = jnp.logical_and(
              x.mask, (jnp.arange(x.shape[1])[jnp.newaxis, :] % 3) != 1
          )
          self.assertAllEqual(y.mask, expected_mask)
        self.verify_contract(
            l_mask,
            x,
            training=False,
            grad_atol=1e-5,
            grad_rtol=1e-5,
        )

  @parameterized.product(
      use_kv_cache_ringbuffer=(False, True),
      max_future_horizon_blocks=(0, 1),
  )
  def test_state_classes_and_float_block_ids_match_defaults(
      self, use_kv_cache_ringbuffer: bool, max_future_horizon_blocks: int
  ):
    config = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=4,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=2,
        max_future_horizon_blocks=max_future_horizon_blocks,
        precision=jax.lax.Precision.HIGHEST,
        use_kv_cache_ringbuffer=use_kv_cache_ringbuffer,
    )
    self.assertIs(config.kv_cache_state_cls, common.KVCacheState)
    self.assertIs(config.position_counter_cls, utils.PositionCounterState)
    self.assertFalse(config.causal_mask_float_block_ids)
    x = test_utils.random_sequence(2, 32, 1, random_mask=True)
    l = self.init_and_bind_layer(jax.random.PRNGKey(1234), config.make(), x)
    custom = (
        dataclasses.replace(
            config,
            kv_cache_state_cls=common.ScatterFreeKVCacheState,
            position_counter_cls=utils.Float32PositionCounterState,
            causal_mask_float_block_ids=True,
        )
        .make()
        .bind(l.variables)
    )

    chex.assert_trees_all_equal(
        custom.layer(x, training=False), l.layer(x, training=False)
    )

    state = l.get_initial_state(2, x.channel_spec, training=False)
    custom_state = custom.get_initial_state(2, x.channel_spec, training=False)
    self.assertIs(type(state[0]), common.KVCacheState)
    self.assertIs(type(state[1]), utils.PositionCounterState)
    # Steps of one block, two blocks, and more timesteps than the KV cache
    # holds.
    for start, end in ((0, 4), (4, 12), (12, 16), (16, 32)):
      y, state, _ = l.step_with_emits(x[:, start:end], state, training=False)
      custom_y, custom_state, _ = custom.step_with_emits(
          x[:, start:end], custom_state, training=False
      )
      self.assertIsInstance(custom_state[0], common.ScatterFreeKVCacheState)
      self.assertIsInstance(custom_state[1], utils.Float32PositionCounterState)
      chex.assert_trees_all_equal(custom_y, y)
      chex.assert_trees_all_equal(
          jax.tree.leaves(custom_state), jax.tree.leaves(state)
      )

    self.verify_contract(
        custom, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
    )

  @parameterized.named_parameters(
      (
          'kv_cache_state_cls',
          dict(kv_cache_state_cls=common.ScatterFreeKVCacheState),
          'scatter',
      ),
      (
          'causal_mask_float_block_ids',
          dict(causal_mask_float_block_ids=True),
          'floor_divide',
      ),
  )
  def test_ringbuffer_step_without_op(self, overrides: dict[str, Any], op: str):
    config = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=4,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=2,
        use_kv_cache_ringbuffer=True,
    )
    x = test_utils.random_sequence(2, 4, 1)

    def step_jaxpr(
        config: blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config,
    ) -> str:
      l = self.init_and_bind_layer(jax.random.PRNGKey(1234), config.make(), x)
      state = l.get_initial_state(2, x.channel_spec, training=False)
      return str(
          jax.make_jaxpr(
              lambda x, state: l.step_with_emits(x, state, training=False)
          )(x, state)
      )

    self.assertIn(op, step_jaxpr(config))
    self.assertNotIn(op, step_jaxpr(dataclasses.replace(config, **overrides)))

  def test_layer_with_float_block_ids_has_no_integer_division(self):
    config = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=4,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=2,
    )
    x = test_utils.random_sequence(2, 8, 1)

    def layer_jaxpr(
        config: blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config,
    ) -> str:
      l = self.init_and_bind_layer(jax.random.PRNGKey(1234), config.make(), x)
      return str(jax.make_jaxpr(lambda x: l.layer(x, training=False))(x))

    self.assertIn('floor_divide', layer_jaxpr(config))
    self.assertNotIn(
        'floor_divide',
        layer_jaxpr(
            dataclasses.replace(config, causal_mask_float_block_ids=True)
        ),
    )

  @parameterized.named_parameters(
      dict(testcase_name='one_block', step_time=4, expect_mask=False),
      dict(testcase_name='two_blocks', step_time=8, expect_mask=True),
      dict(
          testcase_name='ringbuffer',
          step_time=4,
          expect_mask=True,
          use_kv_cache_ringbuffer=True,
      ),
      dict(
          testcase_name='future_horizon',
          step_time=4,
          expect_mask=True,
          max_future_horizon_blocks=1,
      ),
      dict(
          testcase_name='position_name',
          step_time=4,
          expect_mask=True,
          position_name='pos',
      ),
  )
  def test_step_skips_redundant_blockwise_mask(
      self,
      step_time: int,
      expect_mask: bool,
      use_kv_cache_ringbuffer: bool = False,
      max_future_horizon_blocks: int = 0,
      position_name: str | None = None,
  ):
    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=4,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=2,
        max_future_horizon_blocks=max_future_horizon_blocks,
        use_kv_cache_ringbuffer=use_kv_cache_ringbuffer,
        position_name=position_name,
    ).make()
    x = test_utils.random_sequence(2, step_time, 1)
    constants = {'pos': jnp.arange(step_time)[jnp.newaxis, :]}
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(1234), l, x, constants=constants
    )
    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )

    step_jaxpr = str(
        jax.make_jaxpr(
            lambda x, state: l.step_with_emits(
                x, state, training=False, constants=constants
            )
        )(x, state)
    )

    # The blockwise mask is the only integer division of a step.
    self.assertEqual('floor_divide' in step_jaxpr, expect_mask)

  def test_step_masks_external_positions_outside_horizon(self):
    l = blockwise_dot_product_self_attention.BlockwiseDotProductSelfAttention.Config(
        block_size=4,
        num_heads=3,
        units_per_head=5,
        max_past_horizon_blocks=1,
        position_name='pos',
        precision=jax.lax.Precision.HIGHEST,
    ).make()
    x = test_utils.random_sequence(2, 8, 1)
    # The second block is 25 blocks after the first one, so the keys of the
    # first block that are cached for the second step are outside its horizon.
    pos = jnp.concatenate([jnp.arange(4), 100 + jnp.arange(4)])[jnp.newaxis, :]
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(1234), l, x, constants={'pos': pos}
    )

    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants={'pos': pos}
    )
    y_steps = []
    for start in (0, 4):
      y_step, state, _ = l.step_with_emits(
          x[:, start : start + 4],
          state,
          training=False,
          constants={'pos': pos[:, start : start + 4]},
      )
      y_steps.append(y_step)

    self.assertSequencesClose(
        types.Sequence.concatenate_sequences(y_steps),
        l.layer(x, training=False, constants={'pos': pos}),
    )


if __name__ == '__main__':
  test_utils.main()
