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

from typing import Any, override

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import streaming_local_dot_product_attention
from sequence_layers.jax.attention import test_utils as attention_test_utils
from sequence_layers.jax.attention import transformer_xl_relative_position_embedding
from sequence_layers.specs._src import attention_behaviors as spec


class StreamingLocalDotProductAttentionTest(
    test_utils.SequenceLayerTest,
    spec.StreamingLocalDotProductAttentionTest,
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
    batch_size, time, source_channels, channels = 2, 11, 2, 3
    num_heads, units_per_head = 4, 5
    source_name = 'source'
    x = test_utils.random_sequence(
        batch_size, time, channels, low_length=time // 2
    )
    source = types.Sequence(
        test_utils.random_sequence(
            batch_size, time, source_channels, random_lengths=False
        ).values,
        x.mask,
    ).mask_invalid()
    constants = {source_name: source}

    def make(n_kv):
      return streaming_local_dot_product_attention.StreamingLocalDotProductAttention.Config(
          source_name,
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
          name='streaming_local_dot_product_attention',
      ).make()

    gqa = self.init_and_bind_layer(
        key, make(num_kv_heads), x, randomize_weights=True, constants=constants
    )
    mha = make(None)
    mha_variables = mha.init(key, x, training=False, constants=constants)

    # Query head n attends to KV head n // (num_heads // num_kv_heads).
    def tile(g, m):
      if g.shape == m.shape:
        return g
      return jnp.repeat(g, num_heads // num_kv_heads, axis=-2)

    mha = mha.bind(jax.tree.map(tile, gqa.variables, mha_variables))
    self.assertSequencesClose(
        gqa.layer(x, training=False, constants=constants).mask_invalid(),
        mha.layer(x, training=False, constants=constants).mask_invalid(),
    )
    self.verify_contract(
        gqa,
        x,
        training=False,
        constants=constants,
        stream_constants=True,
        pad_constants=True,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

  def test_mask_changing_networks_and_sink_precision(self):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 8
    source_name = 'source'
    x = test_utils.random_sequence(batch_size, time, 3, random_mask=True)
    source = test_utils.random_sequence(batch_size, time, 4, random_mask=True)
    constants = {source_name: source}

    for net_name in ('query_network', 'key_network', 'value_network'):
      with self.subTest(net_name=net_name):
        mask_config = test_utils.MaskTimestepsLayer.Config()
        l = streaming_local_dot_product_attention.StreamingLocalDotProductAttention.Config(
            source_name,
            num_heads=2,
            units_per_head=4,
            block_size=3,
            max_past_horizon=3,
            max_future_horizon=2,
            precision=jax.lax.Precision.HIGHEST,
            query_network=mask_config if net_name == 'query_network' else None,
            key_network=mask_config if net_name == 'key_network' else None,
            value_network=mask_config if net_name == 'value_network' else None,
        ).make()
        l = self.init_and_bind_layer(key, l, x, constants=constants)
        if net_name == 'query_network':
          y, emits = l.layer_with_emits(x, training=False, constants=constants)
          expected_mask = jnp.logical_and(
              x.mask, (jnp.arange(time)[jnp.newaxis, :] % 2) == 0
          )
          self.assertAllEqual(y.mask, expected_mask)
          self.assertAllEqual(
              emits.probabilities_by_source[source_name].mask, expected_mask
          )
        self.verify_contract(
            l,
            x,
            training=False,
            constants=constants,
            stream_constants=True,
            pad_constants=True,
            grad_atol=1e-5,
            grad_rtol=1e-5,
        )

    l_sink = streaming_local_dot_product_attention.StreamingLocalDotProductAttention.Config(
        source_name,
        num_heads=2,
        units_per_head=4,
        block_size=2,
        max_past_horizon=2,
        max_future_horizon=0,
        num_sink_embeddings=2,
        zero_fully_masked=False,
        precision=jax.lax.Precision.HIGHEST,
    ).make()
    l_sink = self.init_and_bind_layer(key, l_sink, x, constants=constants)
    vars_tree = l_sink.variables

    layer_ir = (
        jax.jit(
            lambda v, xv, sv: l_sink.bind(v)
            .layer(
                types.Sequence(xv, x.mask),
                training=False,
                constants={source_name: types.Sequence(sv, source.mask)},
            )
            .values
        )
        .lower(vars_tree, x.values, source.values)
        .as_text()
    )
    layer_dots = [
        line for line in layer_ir.splitlines() if 'dot_general' in line
    ]
    self.assertNotEmpty(layer_dots)
    for line in layer_dots:
      self.assertIn('HIGHEST', line)

    s0 = l_sink.get_initial_state(
        batch_size,
        x.channel_spec,
        training=False,
        constants={source_name: source[:, :1]},
    )
    step_ir = (
        jax.jit(
            lambda v, xv, sv, s: l_sink.bind(v)
            .step(
                types.Sequence(xv, x.mask[:, :1]),
                s,
                training=False,
                constants={source_name: types.Sequence(sv, source.mask[:, :1])},
            )[0]
            .values
        )
        .lower(vars_tree, x.values[:, :1], source.values[:, :1], s0)
        .as_text()
    )
    step_dots = [line for line in step_ir.splitlines() if 'dot_general' in line]
    self.assertNotEmpty(step_dots)
    for line in step_dots:
      self.assertIn('HIGHEST', line)

  def test_relative_position_embedding_with_gqa_rejected_in_setup(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 1, 3)
    constants = {'source': test_utils.random_sequence(2, 1, 2)}
    l = streaming_local_dot_product_attention.StreamingLocalDotProductAttention.Config(
        'source',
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
      self.init_and_bind_layer(key, l, x, constants=constants)
    with self.assertRaisesRegex(NotImplementedError, 'num_kv_heads'):
      l.init(
          key,
          2,
          x.channel_spec,
          training=False,
          constants=constants,
          method=l.get_initial_state,
      )

  def test_broadcast_dropout_across_queries(self):
    source_name = 'source'
    dropout_layer = streaming_local_dot_product_attention.StreamingLocalDotProductAttention.Config(
        source_name,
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
    x_ones = types.Sequence(
        jnp.ones((1, 24, 3)), jnp.ones((1, 24), dtype=jnp.bool_)
    )
    source_ones = types.Sequence(
        jnp.ones((1, 24, 4)), jnp.ones((1, 24), dtype=jnp.bool_)
    )
    dropout_variables = dropout_layer.init(
        {'params': jax.random.PRNGKey(0), 'dropout': jax.random.PRNGKey(1)},
        x_ones,
        training=True,
        constants={source_name: source_ones},
    )
    bound_dropout = dropout_layer.bind(
        dropout_variables, rngs={'dropout': jax.random.PRNGKey(42)}
    )
    _, emits = bound_dropout.layer_with_emits(
        x_ones, training=True, constants={source_name: source_ones}
    )
    probabilities = emits.probabilities_by_source[source_name].values
    for t in range(17, 24):
      self.assertAllClose(
          probabilities[:, 16, :, 3:17], probabilities[:, t, :, 3:17]
      )
    self.assertNotAllClose(
        probabilities[:, 16, 0, 3:17], probabilities[:, 16, 1, 3:17]
    )

    state = bound_dropout.get_initial_state(
        1,
        x_ones.channel_spec,
        training=True,
        constants={source_name: source_ones},
    )
    _, state, _ = bound_dropout.step_with_emits(
        x_ones[:, :16],
        state,
        training=True,
        constants={source_name: source_ones[:, :16]},
    )
    _, _, step_emits = bound_dropout.step_with_emits(
        x_ones[:, 16:20],
        state,
        training=True,
        constants={source_name: source_ones[:, 16:20]},
    )
    step_probs = step_emits.probabilities_by_source[source_name].values
    for t in range(1, 4):
      self.assertAllClose(step_probs[:, 0, :, 3:16], step_probs[:, t, :, 3:16])
    self.assertNotAllClose(step_probs[:, 0, 0, 3:16], step_probs[:, 0, 1, 3:16])


if __name__ == '__main__':
  test_utils.main()
