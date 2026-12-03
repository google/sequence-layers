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
from typing import Any, override

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from sequence_layers.jax import position
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import local_dot_product_self_attention
from sequence_layers.jax.attention import test_utils as attention_test_utils
from sequence_layers.jax.attention import transformer_xl_relative_position_embedding
from sequence_layers.specs._src import attention_behaviors as spec


class LocalDotProductSelfAttentionTest(
    test_utils.SequenceLayerTest,
    spec.LocalDotProductSelfAttentionTest,
):

  _assert_param_shapes = staticmethod(
      attention_test_utils.assert_param_dtypes_inits_shapes
  )

  @override
  def _default_config_kwargs(self) -> dict[str, Any]:
    return dict(precision=jax.lax.Precision.HIGHEST)

  @override
  def _cast_params(self, layer: Any, dtype: Any) -> Any:
    return layer.bind(
        test_utils.cast_from_to(layer.variables, jnp.float32, dtype)
    )

  @parameterized.parameters(False, True)
  def test_per_dim_key_scale_causal_ringbuffer(self, random_mask: bool):
    self._check_layer(
        times=(1, 3, 11),
        random_mask=random_mask,
        test_2x_step=False,
        num_heads=3,
        units_per_head=5,
        max_past_horizon=3,
        max_future_horizon=0,
        per_dim_scale=True,
        per_dim_key_scale=True,
        use_kv_cache_ringbuffer=True,
    )

  @parameterized.parameters(
      # max_past_horizon > 0, max_future_horizon == 0
      (1, 2, 3, 0, False),
      (3, 5, 3, 0, False),
      (1, 2, 3, 0, True),
      (3, 5, 3, 0, True),
      # max_past_horizon > 0, max_future_horizon > 0
      (3, 5, 3, 2, False),
      (3, 5, 3, 2, True),
      (3, 5, 3, 5, False),
      (3, 5, 3, 5, True),
  )
  def test_transformer_xl_relative_position_embeddings(
      self,
      num_heads,
      units_per_head,
      max_past_horizon,
      max_future_horizon,
      random_mask,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    block_size = max(1, max_future_horizon, max_past_horizon - 1)
    transformer_xl_dim = 8
    relative_embedding = transformer_xl_relative_position_embedding.TransformerXLRelativePositionEmbedding.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_backward=max_past_horizon,
        max_forward=max_future_horizon,
        position_bias_dim=transformer_xl_dim,
    )

    l = local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        block_size=block_size,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        relative_position_embedding=relative_embedding,
        precision=jax.lax.Precision.HIGHEST,
        name='local_dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'local_dot_product_self_attention')
    # Only streamable with a relative_position_embedding when max_future_horizon
    # is zero.
    self.assertEqual(l.supports_step, not max_future_horizon)
    self.assertEqual(l.input_latency, max_future_horizon)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    # Sweep time dimension shorter and longer than max_horizon.
    for time in [1, 2, 3, 11, 12]:
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(
            batch_size, time, channels, random_mask=random_mask
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
        )
        self.verify_contract(
            l, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
        )

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True),
      test_utils.standard_dtype_configs(compute=True),
  )
  def test_transformer_xl_relative_position_embeddings_dtypes(
      self,
      param_dtype,
      compute_dtype,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    num_heads, units_per_head = 2, 1
    max_past_horizon, max_future_horizon = 3, 2
    block_size = max(1, max_future_horizon, max_past_horizon - 1)
    transformer_xl_dim = 8
    relative_embedding = transformer_xl_relative_position_embedding.TransformerXLRelativePositionEmbedding.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_backward=max_past_horizon,
        max_forward=max_future_horizon,
        position_bias_dim=transformer_xl_dim,
        param_dtype=param_dtype,
    )
    l = local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        block_size=block_size,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        relative_position_embedding=relative_embedding,
        precision=jax.lax.Precision.HIGHEST,
        compute_dtype=compute_dtype,
        name='local_dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    x = test_utils.random_sequence(
        batch_size,
        3,
        channels,
        random_mask=True,
    )
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
    )

  def test_broadcast_dropout_across_queries(self):
    layer = (
        local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            block_size=4,
            max_past_horizon=16,
            max_future_horizon=0,
            attention_probabilities_dropout_rate=0.5,
            broadcast_dropout_across_queries=True,
        ).make()
    )
    x_ones = test_utils.random_sequence(1, 24, 3, random_lengths=False)
    x_ones = x_ones.replace(values=jnp.ones_like(x_ones.values))
    variables = layer.init(
        {'params': jax.random.PRNGKey(0), 'dropout': jax.random.PRNGKey(1)},
        x_ones,
        training=True,
    )
    _, emits = layer.bind(
        variables, rngs={'dropout': jax.random.PRNGKey(42)}
    ).layer_with_emits(x_ones, training=True)
    probabilities = emits.probabilities.values
    for t in range(17, 24):
      self.assertAllClose(
          probabilities[:, 16, :, 3:17], probabilities[:, t, :, 3:17]
      )
    self.assertNotAllClose(
        probabilities[:, 16, 0, 3:17], probabilities[:, 16, 1, 3:17]
    )

    gqa_layer = (
        local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
            num_heads=4,
            num_kv_heads=2,
            units_per_head=4,
            block_size=4,
            max_past_horizon=16,
            max_future_horizon=0,
            input_projection=common.SeparateQueryKeyValueProjection(),
            attention_probabilities_dropout_rate=0.5,
            broadcast_dropout_across_queries=True,
        ).make()
    )
    gqa_vars = gqa_layer.init(
        {'params': jax.random.PRNGKey(0), 'dropout': jax.random.PRNGKey(1)},
        x_ones,
        training=True,
    )
    bound_gqa = gqa_layer.bind(
        gqa_vars, rngs={'dropout': jax.random.PRNGKey(42)}
    )
    state = bound_gqa.get_initial_state(1, x_ones.channel_spec, training=True)
    _, state, _ = bound_gqa.step_with_emits(
        x_ones[:, :16], state, training=True
    )
    _, _, step_emits = bound_gqa.step_with_emits(
        x_ones[:, 16:20], state, training=True
    )
    step_probs = step_emits.probabilities.values
    for t in range(1, 4):
      self.assertAllClose(step_probs[:, 0, :, 3:16], step_probs[:, t, :, 3:16])
    self.assertNotAllClose(step_probs[:, 0, 0, 3:16], step_probs[:, 0, 1, 3:16])

  @parameterized.parameters(False, True)
  def test_constants(self, use_kv_cache_ringbuffer: bool):
    class AssertConstantsDropout(simple.Dropout):

      @dataclasses.dataclass(frozen=True)
      class Config(simple.Dropout.Config):

        @override
        def make(self) -> 'AssertConstantsDropout':
          return AssertConstantsDropout(self, name=self.name)

      @override
      def apply_dropout(
          self,
          x: jax.Array,
          training: bool,
          constants: types.Constants | None = None,
      ) -> jax.Array:
        del training
        if constants is None or 'test' not in constants:
          raise ValueError("'test' not present in constants")
        if not isinstance(constants.get('unused_scalar'), float):
          raise ValueError("'unused_scalar' float not preserved in constants")
        return x * jnp.asarray(constants['test'], dtype=x.dtype)

    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 4, 4)
    kwargs = dict(
        num_heads=2,
        units_per_head=4,
        block_size=2,
        max_past_horizon=3,
        max_future_horizon=0,
        use_kv_cache_ringbuffer=use_kv_cache_ringbuffer,
        precision=jax.lax.Precision.HIGHEST,
    )
    ref = self.init_and_bind_layer(
        key,
        local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
            **kwargs
        ).make(),
        x,
    )
    dropout_config = AssertConstantsDropout.Config()
    l = (
        local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
            **kwargs,
            experimental_attention_probabilities_dropout_config=dropout_config,
        )
        .make()
        .bind(ref.variables)
    )
    state = l.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)
    with self.assertRaises(ValueError):
      l.step(x[:, :1], state, training=False)
    # Include a non-array Python scalar alongside array constants so
    # @jt.typed runtime checking is verified to accept arbitrary constants.
    constants: dict[str, Any] = {
        'unused_scalar': 0.25,
        'test': jnp.asarray(0.5, dtype=jnp.float32),
    }
    self.assertSequencesClose(
        l.layer(x, training=False, constants=constants),
        ref.layer(x, training=False).apply_values(lambda v: 0.5 * v),
        atol=1e-5,
        rtol=1e-5,
    )
    ref_state = ref.get_initial_state(2, x.channel_spec, training=False)
    for t in range(2):
      y_step, state = l.step(
          x[:, t : t + 1], state, training=False, constants=constants
      )
      ref_step, ref_state = ref.step(x[:, t : t + 1], ref_state, training=False)
      self.assertSequencesClose(
          y_step, ref_step.apply_values(lambda v: 0.5 * v), atol=1e-5, rtol=1e-5
      )

  @parameterized.product(
      input_projection=(
          common.SeparateQueryKeyValueProjection(),
          common.QueryAndKeyValueProjection(),
          common.QueryAndSharedKeyValueProjection(),
      ),
      num_kv_heads=(1, 2),
  )
  def test_gqa_matches_mha_with_tiled_kv(self, input_projection, num_kv_heads):
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels = 2, 11, 3
    num_heads, units_per_head = 4, 5
    x = test_utils.random_sequence(batch_size, time, channels, random_mask=True)

    def make(n_kv):
      return (
          local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
              num_heads=num_heads,
              num_kv_heads=n_kv,
              units_per_head=units_per_head,
              block_size=3,
              max_past_horizon=3,
              max_future_horizon=2,
              input_projection=input_projection,
              per_dim_scale=True,
              num_sink_embeddings=1,
              precision=jax.lax.Precision.HIGHEST,
              name='local_dot_product_self_attention',
          ).make()
      )

    gqa = self.init_and_bind_layer(
        key, make(num_kv_heads), x, randomize_weights=True
    )
    mha = make(None)
    mha_variables = mha.init(key, x, training=False)

    # Query head n attends to KV head n // (num_heads // num_kv_heads).
    def tile(g, m):
      if g.shape == m.shape:
        return g
      return jnp.repeat(g, num_heads // num_kv_heads, axis=-2)

    mha = mha.bind(jax.tree.map(tile, gqa.variables, mha_variables))
    self.assertSequencesClose(
        gqa.layer(x, training=False).mask_invalid(),
        mha.layer(x, training=False).mask_invalid(),
    )
    self.verify_contract(
        gqa,
        x,
        training=False,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  def test_relative_position_embedding_with_gqa_rejected_in_setup(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 2)
    l_rel = local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
        num_heads=4,
        num_kv_heads=2,
        units_per_head=4,
        block_size=2,
        max_past_horizon=2,
        max_future_horizon=0,
        input_projection=common.SeparateQueryKeyValueProjection(),
        relative_position_embedding=transformer_xl_relative_position_embedding.TransformerXLRelativePositionEmbedding.Config(
            num_heads=4,
            units_per_head=4,
            max_backward=2,
            max_forward=0,
            position_bias_dim=4,
        ),
    ).make()
    with self.assertRaisesRegex(NotImplementedError, 'num_kv_heads'):
      self.init_and_bind_layer(key, l_rel, x)
    with self.assertRaisesRegex(NotImplementedError, 'num_kv_heads'):
      l_rel.init(
          key, 2, x.channel_spec, training=False, method=l_rel.get_initial_state
      )

  @parameterized.named_parameters(
      (
          'basic_p3_f0_b3',
          dict(max_past_horizon=3, max_future_horizon=0, block_size=3),
      ),
      (
          'basic_p2_f3_b3',
          dict(max_past_horizon=2, max_future_horizon=3, block_size=3),
      ),
      (
          'basic_p5_f2_b2',
          dict(max_past_horizon=5, max_future_horizon=2, block_size=2),
      ),
      (
          'basic_p3_f2_b7',
          dict(max_past_horizon=3, max_future_horizon=2, block_size=7),
      ),
      (
          'sink_embeddings',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              num_sink_embeddings=2,
          ),
      ),
      (
          'sink_scalars',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              use_sink_scalars=True,
          ),
      ),
      (
          'rope_valid_only',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              query_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000,
                  only_advance_position_for_valid_timesteps=True,
              ),
              key_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000,
                  only_advance_position_for_valid_timesteps=True,
              ),
          ),
      ),
      (
          'rope_all_timesteps',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              query_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000,
                  only_advance_position_for_valid_timesteps=False,
              ),
              key_network=position.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000,
                  only_advance_position_for_valid_timesteps=False,
              ),
          ),
      ),
      (
          'txl_rpe',
          dict(
              max_past_horizon=3,
              max_future_horizon=0,
              block_size=3,
              use_txl_rpe=True,
          ),
      ),
      (
          'ringbuffer',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              use_kv_cache_ringbuffer=True,
          ),
      ),
      (
          'zero_fully_masked',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              zero_fully_masked=True,
          ),
      ),
      (
          'mask_changing_value_network',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              value_network=test_utils.MaskTimestepsLayer.Config(),
          ),
      ),
      (
          'mask_changing_query_network',
          dict(
              max_past_horizon=3,
              max_future_horizon=2,
              block_size=3,
              query_network=test_utils.MaskTimestepsLayer.Config(),
          ),
      ),
  )
  def test_layer_step_gradient_equivalence_float64(
      self, config_overrides: dict[str, Any]
  ):
    overrides = dict(config_overrides)
    use_txl_rpe = overrides.pop('use_txl_rpe', False)
    with jax.enable_x64(True):
      if use_txl_rpe:
        overrides['relative_position_embedding'] = (
            transformer_xl_relative_position_embedding.TransformerXLRelativePositionEmbedding.Config(
                num_heads=4,
                units_per_head=4,
                max_backward=3,
                max_forward=0,
                position_bias_dim=8,
                param_dtype=jnp.float64,
            )
        )
      key = jax.random.PRNGKey(1234)
      l = local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
          num_heads=4,
          units_per_head=4,
          use_bias=True,
          per_dim_scale=True,
          per_dim_key_scale=True,
          attention_logits_soft_cap=50.0,
          param_dtype=jnp.float64,
          compute_dtype=jnp.float64,
          precision=jax.lax.Precision.HIGHEST,
          **overrides,
      ).make()
      x_init = test_utils.random_sequence(2, 1, 8, dtype=jnp.float64)
      l = self.init_and_bind_layer(key, l, x_init)
      # Populate zero-initialized scale parameters with non-zero values so
      # per_dim_scale and per_dim_key_scale gradients and scaling are exercised.
      vars_unfrozen: dict[str, Any] = dict(l.variables)
      params: dict[str, Any] = dict(vars_unfrozen['params'])
      for idx, param_name in enumerate(list(params.keys())):
        if isinstance(params[param_name], jax.Array):
          params[param_name] = (
              jax.random.normal(
                  jax.random.fold_in(key, idx),
                  params[param_name].shape,
                  dtype=jnp.float64,
              )
              * 0.5
          )
      vars_unfrozen['params'] = params
      l = l.bind(vars_unfrozen)

      for random_mask in [False, True]:
        x = test_utils.random_sequence(
            2,
            17,
            8,
            dtype=jnp.float64,
            random_mask=random_mask,
            low_length=5,
            high_length=14 if not random_mask else None,
        )
        with self.subTest(f'random_mask_{random_mask}'):
          self.verify_contract(
              l,
              x,
              training=False,
              test_2x_step=not bool(overrides.get('use_kv_cache_ringbuffer')),
              atol=1e-12,
              rtol=1e-12,
              grad_atol=1e-12,
              grad_rtol=1e-12,
          )

  @parameterized.parameters(
      (3, 0, 3),
      (2, 3, 3),
  )
  def test_layer_step_gradient_equivalence_long_sequence(
      self,
      max_past_horizon: int,
      max_future_horizon: int,
      block_size: int,
  ):
    key = jax.random.PRNGKey(1234)
    l = local_dot_product_self_attention.LocalDotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        block_size=block_size,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        per_dim_scale=True,
        per_dim_key_scale=True,
        attention_logits_soft_cap=50.0,
        precision=jax.lax.Precision.HIGHEST,
    ).make()
    x = test_utils.random_sequence(2, 64, 8, low_length=40, high_length=60)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, jnp.float32, jnp.float32),
    )


if __name__ == '__main__':
  test_utils.main()
