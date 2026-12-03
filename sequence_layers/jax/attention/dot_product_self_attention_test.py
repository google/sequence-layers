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
import chex
import jax
import jax.numpy as jnp
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common
from sequence_layers.jax.attention import dot_product_self_attention
from sequence_layers.jax.attention import shaw_relative_position_embedding
from sequence_layers.jax.attention import t5_relative_position_embedding
from sequence_layers.jax.attention import test_utils as attention_test_utils
from sequence_layers.specs._src import attention_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Verifies JAX module exports against `specs.ModuleSpec`."""


class DotProductSelfAttentionTest(
    test_utils.SequenceLayerTest,
    spec.DotProductSelfAttentionTest,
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

  @parameterized.parameters(
      # Fully unmasked.
      (
          -1,
          -1,
          5,
          5,
      ),
      # Causal, fully unmasked past.
      (-1, 0, 8, 0),
      (-1, 0, 8, 8),
      # No past, fully unmasked future.
      (0, -1, 4, 4),
      # Limited past and future.
      (4, 4, 4, 4),
      (4, 4, 3, 2),
      # Causal, limited past context (streaming capable).
      (8, 0, 8, 0),  # Causal / streaming.
  )
  def test_shaw_relative_position_bias(
      self,
      max_past_horizon: int,
      max_future_horizon: int,
      max_backward: int,
      max_forward: int,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, num_heads, units_per_head = 2, 3, 5
    relative_embedding = (
        shaw_relative_position_embedding.ShawRelativePositionEmbedding.Config(
            max_forward=max_backward,
            max_backward=max_forward,
            num_heads=num_heads,
            units_per_head=units_per_head,
        )
    )
    l = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        relative_position_embedding=relative_embedding,
        name='dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dot_product_self_attention')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    for time in [21, 22]:
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, channels)
        self.verify_contract(
            l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5
        )

  @parameterized.product(
      test_utils.standard_dtype_configs(
          param=True,
          compute=True,
          compute_dtype='inner_compute_dtype',
      ),
      test_utils.standard_dtype_configs(compute=True),
  )
  def test_shaw_relative_position_bias_dtypes(
      self,
      param_dtype,
      inner_compute_dtype,
      compute_dtype,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, num_heads, units_per_head = 2, 3, 5
    max_past_horizon, max_future_horizon = 2, 2
    max_backward = 2
    max_forward = 1
    relative_embedding = (
        shaw_relative_position_embedding.ShawRelativePositionEmbedding.Config(
            max_forward=max_forward,
            max_backward=max_backward,
            num_heads=num_heads,
            units_per_head=units_per_head,
            compute_dtype=inner_compute_dtype,
            param_dtype=param_dtype,
        )
    )
    l = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        relative_position_embedding=relative_embedding,
        compute_dtype=compute_dtype,
        name='dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    time = 8
    x = test_utils.random_sequence(batch_size, time, channels)
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
    )

  @parameterized.parameters(
      # Fully unmasked.
      (-1, -1, 8, True, 16),
      (-1, -1, 8, False, 16),
      # Causal, fully unmasked past.
      (-1, 0, 8, True, 16),
      (-1, 0, 8, False, 16),
      # No past, fully unmasked future.
      (0, -1, 8, True, 16),
      # Limited past and future.
      (4, 4, 8, True, 16),
      (4, 4, 8, False, 16),
      # Causal, limited past context (streaming capable).
      (8, 0, 8, False, 16),  # Causal / streaming.
  )
  def test_t5_relative_position_bias(
      self,
      max_past_horizon,
      max_future_horizon,
      num_buckets,
      bidirectional,
      max_distance,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, num_heads, units_per_head = 2, 3, 5
    relative_embedding = (
        t5_relative_position_embedding.T5RelativePositionEmbedding.Config(
            num_buckets=num_buckets,
            bidirectional=bidirectional,
            max_distance=max_distance,
            num_heads=num_heads,
        )
    )
    l = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        relative_position_embedding=relative_embedding,
        name='dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dot_product_self_attention')
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (num_heads, units_per_head)
    )

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    for time in [21, 22]:
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, channels)
        self.verify_contract(
            l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5
        )

  @parameterized.product(
      test_utils.standard_dtype_configs(
          param=True,
          compute=True,
          compute_dtype='inner_compute_dtype',
      ),
      test_utils.standard_dtype_configs(compute=True),
      bidirectional=(True, False),
  )
  def test_t5_relative_position_bias_dtypes(
      self,
      param_dtype,
      inner_compute_dtype,
      compute_dtype,
      bidirectional,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, num_heads, units_per_head = 2, 3, 5
    max_past_horizon, max_future_horizon, num_buckets = 2, 2, 4
    max_distance = 7
    relative_embedding = (
        t5_relative_position_embedding.T5RelativePositionEmbedding.Config(
            num_buckets=num_buckets,
            bidirectional=bidirectional,
            max_distance=max_distance,
            num_heads=num_heads,
            compute_dtype=inner_compute_dtype,
            param_dtype=param_dtype,
        )
    )
    l = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        relative_position_embedding=relative_embedding,
        compute_dtype=compute_dtype,
        name='dot_product_self_attention',
    ).make()

    channels = 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    attention_test_utils.assert_param_dtypes_inits_shapes(
        l, x, input_projection=l.config.input_projection
    )

    time = 8
    x = test_utils.random_sequence(batch_size, time, channels)
    self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
    )

  @parameterized.parameters(True, False)
  def test_dropout(self, broadcast_dropout_across_queries):
    key = jax.random.PRNGKey(1234)
    l = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=8,
        units_per_head=3,
        max_past_horizon=-1,
        max_future_horizon=-1,
        attention_probabilities_dropout_rate=0.99999,
        broadcast_dropout_across_queries=broadcast_dropout_across_queries,
    ).make()
    x = test_utils.random_sequence(2, 12, 3, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)
    rngs = {'dropout': jax.random.key(1)}

    y_dropout = l.bind(l.variables, rngs=rngs).layer(x, training=True)
    y_no_dropout = l.bind(l.variables, rngs=rngs).layer(x, training=False)
    y_no_dropout2 = l.bind(l.variables, rngs=rngs).layer(x, training=False)

    chex.assert_trees_all_equal(
        y_dropout.values, jnp.zeros_like(y_dropout.values)
    )
    self.assertSequencesClose(y_no_dropout, y_no_dropout2)

  def test_gqa_broadcast_dropout_across_queries(self):
    layer = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=4,
        num_kv_heads=2,
        units_per_head=4,
        max_past_horizon=-1,
        max_future_horizon=-1,
        input_projection=common.SeparateQueryKeyValueProjection(),
        attention_probabilities_dropout_rate=0.5,
        broadcast_dropout_across_queries=True,
    ).make()
    x = types.Sequence(jnp.ones((1, 16, 8)), jnp.ones((1, 16), dtype=jnp.bool_))
    variables = layer.init(
        {'params': jax.random.PRNGKey(0), 'dropout': jax.random.PRNGKey(1)},
        x,
        training=True,
    )
    _, emits = layer.bind(
        variables, rngs={'dropout': jax.random.PRNGKey(42)}
    ).layer_with_emits(x, training=True)
    probabilities = emits.probabilities.values
    for t in range(1, 16):
      self.assertAllClose(probabilities[:, 0], probabilities[:, t])
    self.assertNotAllClose(probabilities[:, :, 0], probabilities[:, :, 1])

  @parameterized.parameters(
      (common.CombinedQueryKeyValueProjection(),),
      (common.SeparateQueryKeyValueProjection(),),
      (common.QueryAndKeyValueProjection(),),
      (common.QueryAndSharedKeyValueProjection(),),
  )
  def test_einsum_factory(
      self,
      input_projection: common.QueryKeyValueProjectionConfig,
  ):
    def einsum_factory() -> types.JnpEinsumT:
      def custom_einsum(equation, *args, **kwargs):
        return jnp.multiply(jnp.einsum(equation, *args, **kwargs), 3)

      return custom_einsum

    key = jax.random.PRNGKey(1234)
    batch_size, units_per_head = 2, 5
    max_past_horizon = 7
    max_future_horizon = 11
    num_sink_embeddings = 0
    use_sink_scalars = False
    num_heads = 3
    num_kv_heads = None
    l_default = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=input_projection,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        precision=jax.lax.Precision.HIGHEST,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
        name='dot_product_self_attention',
    ).make()
    l_einsum = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        input_projection=dataclasses.replace(
            input_projection, einsum_factory=einsum_factory
        ),
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        precision=jax.lax.Precision.HIGHEST,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
        name='dot_product_self_attention',
    ).make()

    # Input length is unlikely to affect this test so no need to sweep it.
    x = test_utils.random_sequence(batch_size, 16, 2)
    l_einsum = self.init_and_bind_layer(key, l_einsum, x)
    l_default = self.init_and_bind_layer(key, l_default, x)

    y_einsum = l_einsum.layer(x, training=False).mask_invalid()
    y_default = l_default.layer(x, training=False).mask_invalid()
    self.assertSequencesNotClose(y_einsum, y_default)

  def test_value_network_constants_and_mask_changing_networks(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 9, 4, random_mask=True)
    constants = {
        'value_scale': jnp.array([2.5, 1.5], dtype=jnp.float32)[
            :, jnp.newaxis, jnp.newaxis, jnp.newaxis
        ]
    }
    l_const = dot_product_self_attention.DotProductSelfAttention.Config(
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
        l_mask = dot_product_self_attention.DotProductSelfAttention.Config(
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
          y, emits = l_mask.layer_with_emits(x, training=False)
          expected_mask = jnp.logical_and(
              x.mask, (jnp.arange(x.shape[1])[jnp.newaxis, :] % 2) == 0
          )
          self.assertAllEqual(y.mask, expected_mask)
          self.assertAllEqual(emits.probabilities.mask, expected_mask)
        self.verify_contract(
            l_mask,
            x,
            training=False,
            grad_atol=1e-5,
            grad_rtol=1e-5,
        )

  def test_sink_key_logits_precision(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 4, 3)
    l = dot_product_self_attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=2,
        max_future_horizon=0,
        num_sink_embeddings=2,
        zero_fully_masked=False,
        precision=jax.lax.Precision.HIGHEST,
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    vars_tree = l.variables

    layer_ir = (
        jax.jit(
            lambda v, xv: l.bind(v)
            .layer(types.Sequence(xv, x.mask), training=False)
            .values
        )
        .lower(vars_tree, x.values)
        .as_text()
    )
    layer_dots = [
        line for line in layer_ir.splitlines() if 'dot_general' in line
    ]
    self.assertNotEmpty(layer_dots)
    for line in layer_dots:
      self.assertIn('HIGHEST', line)

    s0 = l.get_initial_state(2, x.channel_spec, training=False)
    step_ir = (
        jax.jit(
            lambda v, xv, s: l.bind(v)
            .step(types.Sequence(xv, x.mask[:, :1]), s, training=False)[0]
            .values
        )
        .lower(vars_tree, x.values[:, :1], s0)
        .as_text()
    )
    step_dots = [line for line in step_ir.splitlines() if 'dot_general' in line]
    self.assertNotEmpty(step_dots)
    for line in step_dots:
      self.assertIn('HIGHEST', line)


if __name__ == '__main__':
  test_utils.main()
