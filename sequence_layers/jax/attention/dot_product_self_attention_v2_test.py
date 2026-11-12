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
import fractions
from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
from sequence_layers.jax import position
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import dot_product_self_attention_v2
from sequence_layers.jax.attention import test_utils as attention_test_utils


class _InvalidRatioOrBlockLayer(types.PreservesType, types.StatelessPointwise):
  """Test helper layer with configurable block_size and output_ratio."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    custom_block_size: int = 1
    custom_output_ratio: fractions.Fraction = fractions.Fraction(1)
    name: str | None = None

    def make(self) -> '_InvalidRatioOrBlockLayer':
      return _InvalidRatioOrBlockLayer(self, name=self.name)

  config: Config

  @property
  def block_size(self) -> int:
    return self.config.custom_block_size

  @property
  def output_ratio(self) -> fractions.Fraction:
    return self.config.custom_output_ratio

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    return x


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
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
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

    y_step_no_pos, state_no_pos, _ = layer_no_pos.bind(
        variables_no_pos
    ).step_with_emits(
        x_step,
        state_no_pos,
        training=False,
    )

    y_step_pos, state_pos, _ = layer_pos.bind(variables_pos).step_with_emits(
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
          testcase_name='single_source_separate_qkv',
          source_specs=(('source1', 11, 3, -1, -1),),
          input_projection=common.SeparateQueryKeyValueProjection(),
          num_kv_heads=None,
          with_kv_networks=False,
      ),
      dict(
          testcase_name='multi_source_heterogeneous_channels_and_horizons',
          source_specs=(('source1', 11, 2, -1, -1), ('source2', 9, 5, 2, 1)),
          input_projection=common.QueryAndKeyValueProjection(),
          num_kv_heads=2,
          with_kv_networks=True,
      ),
      dict(
          testcase_name='single_source_shared_kv_gqa',
          source_specs=(('source1', 7, 4, 3, 0),),
          input_projection=common.QueryAndSharedKeyValueProjection(),
          num_kv_heads=2,
          with_kv_networks=False,
      ),
  )
  def test_cross_attention_sources_verifies_contract(
      self,
      source_specs: tuple[tuple[str, int, int, int, int], ...],
      input_projection: (
          common.SeparateQueryKeyValueProjection
          | common.QueryAndKeyValueProjection
          | common.QueryAndSharedKeyValueProjection
      ),
      num_kv_heads: int | None,
      with_kv_networks: bool,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    num_heads = 4
    units_per_head = 6

    kv_net = (
        position.ApplyRotaryPositionalEncoding.Config(max_wavelength=1000)
        if with_kv_networks
        else None
    )
    cross_attention_sources = tuple(
        dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
            source_name=source_name,
            input_projection=input_projection,
            max_past_horizon=src_past,
            max_future_horizon=src_future,
            key_network=kv_net,
            value_network=position.AddTimingSignal.Config()
            if with_kv_networks
            else None,
            flash_attention_kv_block_size=5,
        )
        for source_name, _, _, src_past, src_future in source_specs
    )

    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=common.SeparateQueryKeyValueProjection(),
        use_bias=True,
        max_past_horizon=3,
        max_future_horizon=2,
        precision=jax.lax.Precision.HIGHEST,
        per_dim_scale=True,
        flash_attention_query_block_size=5,
        flash_attention_key_block_size=5,
        cross_attention_sources=cross_attention_sources,
        name='dot_product_self_attention_v2',
    ).make()

    constants = {
        source_name: test_utils.random_sequence(
            batch_size, source_time, source_channels, random_mask=True
        )
        for source_name, source_time, source_channels, _, _ in source_specs
    }
    channels = 2
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    for source_name, _, _, _, _ in source_specs:
      self.assertIn(f'{source_name}_projection', l.variables['params'])

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dot_product_self_attention_v2')
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        (num_heads, units_per_head),
    )
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 2)

    x = test_utils.random_sequence(batch_size, 16, channels, random_mask=True)
    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        pad_constants=True,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  @parameterized.parameters(False, True)
  def test_cross_attention_sources_matches_reference(self, as_sequence: bool):
    key = jax.random.PRNGKey(42)
    batch_size = 2
    seq_len = 12
    src1_len = 5
    src2_len = 8
    num_heads = 4
    num_kv_heads = 2
    units_per_head = 6
    x_channels = 3
    src1_channels = 4
    src2_channels = 5

    # src1: global cross-attention (default horizons -1, -1) with no segment IDs
    # even though self-attention uses segment_ids_name. Even for query timesteps
    # well past src1_len + self_max_past_horizon, all valid src1 tokens remain
    # visible.
    # src2: position-aligned local cross-attention (horizons 2, 1) with custom
    # position_name and segment_ids_name.
    layer = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=common.SeparateQueryKeyValueProjection(),
        max_past_horizon=2,
        max_future_horizon=1,
        position_name='x_pos',
        segment_ids_name='x_seg',
        attention_logits_soft_cap=30.0,
        flash_attention_query_block_size=4,
        flash_attention_key_block_size=3,
        precision=jax.lax.Precision.HIGHEST,
        cross_attention_sources=(
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='src1',
                flash_attention_kv_block_size=2,
            ),
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='src2',
                input_projection=common.SeparateQueryKeyValueProjection(),
                max_past_horizon=2,
                max_future_horizon=1,
                position_name='src2_pos',
                segment_ids_name='src2_seg',
                flash_attention_kv_block_size=3,
            ),
        ),
        name='joint_attn',
    ).make()

    x = test_utils.random_sequence(
        batch_size, seq_len, x_channels, random_mask=True
    )
    src1 = test_utils.random_sequence(
        batch_size, src1_len, src1_channels, random_mask=True
    )
    src2 = test_utils.random_sequence(
        batch_size, src2_len, src2_channels, random_mask=True
    )
    # Ensure at least one valid token per batch row in src1 so global cross
    # attention is always exercised.
    src1 = types.Sequence(
        src1.values, src1.mask.at[:, 0].set(True)
    ).mask_invalid()

    x_pos_arr = jnp.tile(
        jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch_size, 1)
    )
    x_seg_arr = jnp.tile(
        (jnp.arange(seq_len, dtype=jnp.int32) // 6)[None, :], (batch_size, 1)
    )
    src2_pos_arr = jnp.tile(
        (jnp.arange(src2_len, dtype=jnp.int32) * 2)[None, :], (batch_size, 1)
    )
    src2_seg_arr = jnp.tile(
        (jnp.arange(src2_len, dtype=jnp.int32) // 4)[None, :], (batch_size, 1)
    )

    def maybe_seq(arr: jax.Array) -> jax.Array | types.Sequence:
      return types.Sequence.from_values(arr) if as_sequence else arr

    constants = {
        'x_pos': maybe_seq(x_pos_arr),
        'x_seg': maybe_seq(x_seg_arr),
        'src1': src1,
        'src2': src2,
        'src2_pos': maybe_seq(src2_pos_arr),
        'src2_seg': maybe_seq(src2_seg_arr),
    }

    bound = self.init_and_bind_layer(
        key, layer, x, randomize_weights=True, constants=constants
    )
    y_layer = bound.layer(x, training=False, constants=constants).mask_invalid()

    # Step-by-step execution with streamed x_pos and x_seg (padded by
    # input_latency=1 flush step).
    input_latency = bound.input_latency
    x_padded = x.pad_time(0, input_latency, valid=False)
    x_pos_padded = jnp.pad(x_pos_arr, ((0, 0), (0, input_latency)))
    x_seg_padded = jnp.pad(x_seg_arr, ((0, 0), (0, input_latency)))
    step_constants_list: list[types.Constants] = [
        {
            'x_pos': maybe_seq(x_pos_padded[:, t : t + 1]),
            'x_seg': maybe_seq(x_seg_padded[:, t : t + 1]),
        }
        for t in range(seq_len + input_latency)
    ]
    init_state = bound.get_initial_state(
        batch_size, x.channel_spec, training=False, constants=constants
    )
    y_step, _, _ = utils.step_by_step_static(
        bound,
        x_padded,
        training=False,
        initial_state=init_state,
        constants=constants,
        stream_constants=True,
        stream_constants_list=step_constants_list,
    )
    y_step = y_step[:, bound.output_latency :].mask_invalid()

    # Exact non-flash reference using projected Q, K, V parameters.
    params = jax.tree.map(
        lambda v: v.value if hasattr(v, 'value') else v,
        bound.variables['params'],
        is_leaf=lambda v: hasattr(v, 'value'),
    )
    q = jnp.einsum(
        'btd,dnh->btnh', x.values, params['query_projection']['kernel']
    )
    k_self = jnp.einsum(
        'btd,dnh->btnh', x.values, params['key_projection']['kernel']
    )
    v_self = jnp.einsum(
        'btd,dnh->btnh',
        x.mask_invalid().values,
        params['value_projection']['kernel'],
    )

    src1_kv = jnp.einsum(
        'bsd,dcnh->bscnh',
        src1.mask_invalid().values,
        params['src1_projection']['key_value_projection']['kernel'],
    )
    k_src1, v_src1 = src1_kv[:, :, 0], src1_kv[:, :, 1]

    k_src2 = jnp.einsum(
        'bsd,dnh->bsnh',
        src2.mask_invalid().values,
        params['src2_projection']['key_projection']['kernel'],
    )
    v_src2 = jnp.einsum(
        'bsd,dnh->bsnh',
        src2.mask_invalid().values,
        params['src2_projection']['value_projection']['kernel'],
    )

    self_dist = x_pos_arr[:, :, None] - x_pos_arr[:, None, :]
    self_mask = (
        x.mask[:, None, :]
        & (x_seg_arr[:, :, None] == x_seg_arr[:, None, :])
        & (self_dist <= 2)
        & (self_dist >= -1)
    )[:, None, :, :]

    src1_mask = src1.mask[:, None, None, :]

    src2_dist = x_pos_arr[:, :, None] - src2_pos_arr[:, None, :]
    src2_mask = (
        src2.mask[:, None, :]
        & (x_seg_arr[:, :, None] == src2_seg_arr[:, None, :])
        & (src2_dist <= 2)
        & (src2_dist >= -1)
    )[:, None, :, :]

    # multi_key_value_dot_product_flash_attention groups GQA query heads as
    # (nq // nk, nk), so tile KV heads by nq // nk to compare against MHA.
    nqpk = num_heads // num_kv_heads
    tile_kv = lambda t: jnp.tile(t, (1, 1, nqpk, 1))
    expected_values, _ = common.multi_key_value_dot_product_attention(
        queries=q,
        kv_buffers=(
            (tile_kv(k_self), tile_kv(v_self), self_mask),
            (tile_kv(k_src1), tile_kv(v_src1), src1_mask),
            (tile_kv(k_src2), tile_kv(v_src2), src2_mask),
        ),
        logit_bias=None,
        training=False,
        attention_logits_soft_cap=30.0,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=jax.lax.Precision.HIGHEST,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
    )
    expected = types.Sequence(expected_values, x.mask).mask_invalid()

    self.assertSequencesClose(y_layer, expected, atol=1e-5, rtol=1e-5)
    self.assertSequencesClose(y_step, expected, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='past_and_future_wraparound',
          # kv_buffer_size=5 > block_size=4 with query_delay_buffer active;
          # wraps the ringbuffer multiple times over seq_len=12.
          self_horizons=(3, 2),
          first_src_horizons=(-1, -1),
          first_src_len=7,
          second_src_horizons=(2, 0),
          second_src_len=12,
          seq_len=12,
      ),
      dict(
          testcase_name='causal_exact_block_boundary_past_right_source_edge',
          # max_future_horizon=0 (no query_delay_buffer) and kv_buffer_size=4 ==
          # flash_attention_key_block_size; second source is shorter than x so
          # late query steps fall completely past its right window edge.
          self_horizons=(4, 0),
          first_src_horizons=(-1, -1),
          first_src_len=6,
          second_src_horizons=(2, 1),
          second_src_len=5,
          seq_len=11,
      ),
      dict(
          testcase_name='future_only_sub_block_ringbuffer_lookahead_source',
          # max_past_horizon=0 (lookahead-only self-attention) and
          # kv_buffer_size=2 < flash_attention_key_block_size=4 (no key scan on
          # ringbuffer); second source is also lookahead-only (0, 3).
          self_horizons=(0, 2),
          first_src_horizons=(-1, -1),
          first_src_len=5,
          second_src_horizons=(0, 3),
          second_src_len=9,
          seq_len=10,
      ),
      dict(
          testcase_name='unbounded_past_causal_and_zero_horizon_sources',
          # Exercises (-1, 0) causal cross-attention alongside strictly 1:1
          # frame-synchronous (0, 0) cross-attention that runs out of keys
          # halfway through x.
          self_horizons=(1, 1),
          first_src_horizons=(-1, 0),
          first_src_len=8,
          second_src_horizons=(0, 0),
          second_src_len=5,
          seq_len=9,
      ),
  )
  def test_cross_attention_sources_with_ringbuffer(
      self,
      self_horizons: tuple[int, int],
      first_src_horizons: tuple[int, int],
      first_src_len: int,
      second_src_horizons: tuple[int, int],
      second_src_len: int,
      seq_len: int,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=4,
        num_kv_heads=2,
        units_per_head=6,
        max_past_horizon=self_horizons[0],
        max_future_horizon=self_horizons[1],
        use_kv_cache_ringbuffer=True,
        input_projection=common.SeparateQueryKeyValueProjection(),
        precision=jax.lax.Precision.HIGHEST,
        flash_attention_query_block_size=4,
        flash_attention_key_block_size=4,
        cross_attention_sources=(
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='first_src',
                max_past_horizon=first_src_horizons[0],
                max_future_horizon=first_src_horizons[1],
                flash_attention_kv_block_size=3,
            ),
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='second_src',
                max_past_horizon=second_src_horizons[0],
                max_future_horizon=second_src_horizons[1],
                flash_attention_kv_block_size=4,
            ),
        ),
    ).make()

    constants = {
        'first_src': test_utils.random_sequence(
            batch_size, first_src_len, 3, random_mask=True
        ),
        'second_src': test_utils.random_sequence(
            batch_size, second_src_len, 5, random_mask=True
        ),
    }
    x = test_utils.random_sequence(batch_size, seq_len, 2, random_mask=True)
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        pad_constants=True,
        test_2x_step=False,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  def test_cross_attention_non_steppable_kv_networks_supports_step(
      self,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        max_future_horizon=0,
        precision=jax.lax.Precision.HIGHEST,
        cross_attention_sources=(
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='src',
                key_network=test_utils.NonSteppableLayer.Config(),
                value_network=test_utils.NonSteppableLayer.Config(),
            ),
        ),
    ).make()

    constants = {'src': test_utils.random_sequence(batch_size, 6, 3)}
    x = test_utils.random_sequence(batch_size, 8, 2, random_mask=True)
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertTrue(l.supports_step)
    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  def test_cross_attention_sources_validation(self):
    key = jax.random.PRNGKey(0)
    x = test_utils.random_sequence(2, 4, 3)
    src = test_utils.random_sequence(2, 5, 3)

    def init_with_source(
        *,
        source_name: str = 'src',
        query_segment_ids_name: str | None = None,
        constants: types.Constants | None = None,
        duplicate: bool = False,
        **source_kwargs,
    ):
      source_cfg = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
          source_name=source_name, **source_kwargs
      )
      sources = (source_cfg, source_cfg) if duplicate else (source_cfg,)
      layer = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
          num_heads=2,
          units_per_head=4,
          max_past_horizon=2,
          segment_ids_name=query_segment_ids_name,
          cross_attention_sources=sources,
      ).make()
      layer.init(
          key,
          x,
          training=False,
          constants={'src': src} if constants is None else constants,
      )

    with self.subTest('empty_source_name'):
      with self.assertRaisesRegex(ValueError, 'non-empty'):
        init_with_source(source_name='')

    with self.subTest('duplicate_source_name'):
      with self.assertRaisesRegex(ValueError, 'Duplicate'):
        init_with_source(duplicate=True)

    with self.subTest('combined_qkv_rejected'):
      with self.assertRaisesRegex(
          ValueError, 'CombinedQueryKeyValueProjection'
      ):
        init_with_source(
            input_projection=common.CombinedQueryKeyValueProjection()
        )

    with self.subTest('invalid_past_horizon'):
      with self.assertRaisesRegex(ValueError, 'max_past_horizon >= -1'):
        init_with_source(max_past_horizon=-2)

    with self.subTest('invalid_future_horizon'):
      with self.assertRaisesRegex(ValueError, 'max_future_horizon >= -1'):
        init_with_source(max_future_horizon=-2)

    with self.subTest('source_segment_ids_without_query_segment_ids'):
      with self.assertRaisesRegex(ValueError, 'segment_ids_name'):
        init_with_source(segment_ids_name='s_seg')

    with self.subTest('invalid_key_network_block_size'):
      with self.assertRaisesRegex(ValueError, "'src' key network"):
        init_with_source(
            key_network=_InvalidRatioOrBlockLayer.Config(custom_block_size=2)
        )

    with self.subTest('invalid_value_network_output_ratio'):
      with self.assertRaisesRegex(ValueError, "'src' value network"):
        init_with_source(
            value_network=_InvalidRatioOrBlockLayer.Config(
                custom_output_ratio=fractions.Fraction(2, 1)
            )
        )

    with self.subTest('missing_source_constant'):
      with self.assertRaisesRegex(ValueError, 'src'):
        init_with_source(constants={})

    with self.subTest('wrong_source_rank'):
      with self.assertRaisesRegex(ValueError, 'rank 3'):
        init_with_source(
            constants={'src': test_utils.random_sequence(2, 5, 3, 2)}
        )

    with self.subTest('mismatched_source_batch_size'):
      with self.assertRaisesRegex(ValueError, 'batch_size'):
        init_with_source(constants={'src': test_utils.random_sequence(3, 5, 3)})

    with self.subTest('rank_1_source_positions_rejected'):
      with self.assertRaisesRegex(ValueError, 'rank 2 positions'):
        init_with_source(
            position_name='src_pos',
            constants={'src': src, 'src_pos': jnp.arange(5)},
        )

    with self.subTest('rank_1_source_segment_ids_rejected'):
      with self.assertRaisesRegex(ValueError, 'rank 2 segment_ids'):
        init_with_source(
            query_segment_ids_name='x_seg',
            segment_ids_name='src_seg',
            constants={
                'src': src,
                'x_seg': jnp.zeros((2, 4), dtype=jnp.int32),
                'src_seg': jnp.zeros((5,), dtype=jnp.int32),
            },
        )

  @parameterized.parameters(*test_utils.standard_dtype_configs())
  def test_cross_attention_sources_dtypes(
      self, param_dtype, input_dtype, compute_dtype
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    l = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=4,
        units_per_head=3,
        max_past_horizon=2,
        max_future_horizon=1,
        precision=jax.lax.Precision.HIGHEST,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        cross_attention_sources=(
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='src_same_dtype'
            ),
            dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                source_name='src_fp32', max_past_horizon=0, max_future_horizon=0
            ),
        ),
    ).make()

    constants = {
        'src_same_dtype': test_utils.random_sequence(
            batch_size, 5, 4, random_mask=True, dtype=input_dtype
        ),
        'src_fp32': test_utils.random_sequence(
            batch_size, 5, 2, random_mask=True, dtype=jnp.float32
        ),
    }
    x = test_utils.random_sequence(
        batch_size, 5, 2, random_mask=True, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.verify_contract(
        l,
        x,
        training=False,
        constants=constants,
        pad_constants=True,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),  # pyrefly: ignore[bad-argument-type]
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='single_shot_mha_causal_packed',
          num_kv_heads=None,
          horizons=(4, 0),
          block_sizes=(256, 256),
          with_cross_attention=False,
          expect_no_while=True,
      ),
      dict(
          testcase_name='single_shot_gqa_past_and_future_packed',
          num_kv_heads=2,
          horizons=(7, 3),
          block_sizes=(256, 256),
          with_cross_attention=False,
          expect_no_while=True,
      ),
      dict(
          testcase_name='chunked_scan_gqa_small_blocks',
          num_kv_heads=2,
          horizons=(5, 2),
          block_sizes=(32, 32),
          with_cross_attention=False,
          expect_no_while=False,
      ),
      dict(
          testcase_name='joint_self_and_cross_attention_scanned_queries',
          num_kv_heads=2,
          horizons=(4, 1),
          block_sizes=(64, 64),
          with_cross_attention=True,
          expect_no_while=False,
      ),
      dict(
          testcase_name='disabled_by_default_uses_scan',
          num_kv_heads=None,
          horizons=(4, 0),
          block_sizes=(256, 256),
          with_cross_attention=False,
          expect_no_while=False,
          enable_local_self_attention=False,
      ),
  )
  def test_local_sliding_window_fast_path_parity_and_hlo(
      self,
      num_kv_heads: int | None,
      horizons: tuple[int, int],
      block_sizes: tuple[int, int],
      with_cross_attention: bool,
      expect_no_while: bool,
      enable_local_self_attention: bool = True,
  ):
    key = jax.random.PRNGKey(2026)
    batch_size = 2
    # Exceed _LOCAL_SLIDING_WINDOW_TILE_SIZE (128) + P + F so the blocked local
    # fast path executes across multiple non-divisible tiles.
    seq_len = 300
    channels = 4
    num_heads = 4
    units_per_head = 6
    max_past_horizon, max_future_horizon = horizons
    q_block_size, k_block_size = block_sizes

    cross_sources = ()
    if with_cross_attention:
      cross_sources = (
          dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
              source_name='source_global',
              input_projection=common.SeparateQueryKeyValueProjection(),
              flash_attention_kv_block_size=16,
          ),
          dot_product_self_attention_v2.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
              source_name='source_local',
              input_projection=common.SeparateQueryKeyValueProjection(),
              max_past_horizon=3,
              max_future_horizon=1,
              position_name='source_pos',
              segment_ids_name='source_seg',
              flash_attention_kv_block_size=16,
          ),
      )

    layer = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=common.SeparateQueryKeyValueProjection(),
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        position_name='x_pos',
        segment_ids_name='x_seg',
        attention_logits_soft_cap=30.0,
        per_dim_scale=True,
        flash_attention_query_block_size=q_block_size,
        flash_attention_key_block_size=k_block_size,
        precision=jax.lax.Precision.HIGHEST,
        cross_attention_sources=cross_sources,
        experimental_enable_local_self_attention=enable_local_self_attention,
        name='local_fast_attn',
    ).make()

    x = test_utils.random_sequence(
        batch_size, seq_len, channels, random_mask=True
    )
    # Include an isolated masked region so fully-masked local windows are hit.
    x_mask = x.mask.at[0, 120:145].set(False)
    x = types.Sequence(x.values, x_mask).mask_invalid()

    # Packed multi-segment document boundaries crossing 128-token tile edges.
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

    constants: dict[str, jax.Array | types.Sequence] = {
        'x_pos': x_pos,
        'x_seg': x_seg,
    }
    if with_cross_attention:
      source_len = 24
      constants['source_global'] = test_utils.random_sequence(
          batch_size, source_len, channels, random_mask=True
      )
      constants['source_local'] = test_utils.random_sequence(
          batch_size, source_len, channels, random_mask=True
      )
      # Non-unit position stride exercises independent cross-attention clocks.
      constants['source_pos'] = jnp.tile(
          (jnp.arange(source_len, dtype=jnp.int32) * 3)[jnp.newaxis, :],
          (batch_size, 1),
      )
      constants['source_seg'] = jnp.tile(
          (jnp.arange(source_len, dtype=jnp.int32) // 6)[jnp.newaxis, :],
          (batch_size, 1),
      )

    bound = self.init_and_bind_layer(
        key, layer, x, randomize_weights=True, constants=constants
    )
    variables = bound.variables

    def loss_fn(vars_tree, x_vals):
      seq = types.Sequence(x_vals, x.mask)
      out = (
          layer.bind(vars_tree)
          .layer(
              seq,
              training=False,
              constants=constants,
          )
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

      def expand_kv(arr):
        # Match multi_key_value_dot_product_flash_attention GQA head grouping
        # (nqpk, nk) flattened to nq.
        return jnp.tile(arr, (1, 1, nqpk, 1))

      self_dist = x_pos[:, :, jnp.newaxis] - x_pos[:, jnp.newaxis, :]
      self_mask = (
          x.mask[:, jnp.newaxis, :]
          & (x_seg[:, :, jnp.newaxis] == x_seg[:, jnp.newaxis, :])
          & (self_dist <= max_past_horizon)
          & (self_dist >= -max_future_horizon)
      )[:, jnp.newaxis, :, :]
      kv_buffers = [(expand_kv(k_self), expand_kv(v_self), self_mask)]

      if with_cross_attention:
        source_global = constants['source_global']
        assert isinstance(source_global, types.Sequence)
        sg_vals = source_global.mask_invalid().values
        k_sg = jnp.einsum(
            'bsd,dnh->bsnh',
            sg_vals,
            params['source_global_projection']['key_projection']['kernel'],
        )
        v_sg = jnp.einsum(
            'bsd,dnh->bsnh',
            sg_vals,
            params['source_global_projection']['value_projection']['kernel'],
        )
        kv_buffers.append((
            expand_kv(k_sg),
            expand_kv(v_sg),
            source_global.mask[:, None, None, :],
        ))

        source_local = constants['source_local']
        assert isinstance(source_local, types.Sequence)
        sl_vals = source_local.mask_invalid().values
        k_sl = jnp.einsum(
            'bsd,dnh->bsnh',
            sl_vals,
            params['source_local_projection']['key_projection']['kernel'],
        )
        v_sl = jnp.einsum(
            'bsd,dnh->bsnh',
            sl_vals,
            params['source_local_projection']['value_projection']['kernel'],
        )
        source_pos = constants['source_pos']
        source_seg = constants['source_seg']
        assert isinstance(source_pos, jax.Array)
        assert isinstance(source_seg, jax.Array)
        sl_dist = x_pos[:, :, jnp.newaxis] - source_pos[:, jnp.newaxis, :]
        sl_mask = (
            source_local.mask[:, jnp.newaxis, :]
            & (x_seg[:, :, jnp.newaxis] == source_seg[:, jnp.newaxis, :])
            & (sl_dist <= 3)
            & (sl_dist >= -1)
        )[:, jnp.newaxis, :, :]
        kv_buffers.append((expand_kv(k_sl), expand_kv(v_sl), sl_mask))

      ref_vals, _ = common.multi_key_value_dot_product_attention(
          queries=q,
          kv_buffers=tuple(kv_buffers),
          logit_bias=None,
          training=False,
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
    if expect_no_while:
      self.assertNotIn('while(', ir_text)
    else:
      self.assertIn('while(', ir_text)

  def test_value_network_constants_and_query_network_mask(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 9, 4, random_mask=True)
    constants = {
        'value_scale': jnp.array([2.5, 1.5], dtype=jnp.float32)[
            :, jnp.newaxis, jnp.newaxis, jnp.newaxis
        ]
    }
    l_const = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        max_future_horizon=2,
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
        mask_config = test_utils.MaskTimestepsLayer.Config()
        l_mask = dot_product_self_attention_v2.DotProductSelfAttentionV2.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=3,
            max_future_horizon=2,
            precision=jax.lax.Precision.HIGHEST,
            query_network=mask_config if net_name == 'query_network' else None,
            key_network=mask_config if net_name == 'key_network' else None,
            value_network=mask_config if net_name == 'value_network' else None,
        ).make()
        l_mask = self.init_and_bind_layer(key, l_mask, x)
        if net_name == 'query_network':
          y = l_mask.layer(x, training=False)
          expected_mask = jnp.logical_and(
              x.mask, (jnp.arange(x.shape[1])[jnp.newaxis, :] % 2) == 0
          )
          self.assertAllEqual(y.mask, expected_mask)
        self.verify_contract(
            l_mask,
            x,
            training=False,
            grad_atol=1e-5,
            grad_rtol=1e-5,
        )


if __name__ == '__main__':
  test_utils.main()
