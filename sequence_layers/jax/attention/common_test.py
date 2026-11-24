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
import functools

from absl.testing import parameterized
import chex
import jax
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl
from sequence_layers.jax import attention
from sequence_layers.jax import meta
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common


def _dot_product_attention_reference(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    query_ids: jax.Array,
    key_ids: jax.Array,
    key_mask: jax.Array,
    query_pos: jax.Array,
    key_pos: jax.Array,
    max_past_horizon: int | None,
    max_future_horizon: int | None,
    query_scale: jax.Array | None,
    per_dim_scale: jax.Array | None,
    attention_logits_soft_cap: float | None = None,
    compute_dtype: types.DType | None = None,
) -> jax.Array:
  assert query_ids.shape == query.shape[:2], (query_ids.shape, query.shape)
  assert query_pos.shape == query.shape[:2]
  assert key_ids.shape == key.shape[:2]
  assert key_mask.shape == key.shape[:2]
  assert key_pos.shape == key.shape[:2]

  if compute_dtype is not None:
    query = query.astype(compute_dtype)
    key = key.astype(compute_dtype)
    value = value.astype(compute_dtype)

  query = common._scale_query(query, per_dim_scale, query_scale)

  num_query_heads = query.shape[-2]
  num_key_heads = key.shape[-2]

  if num_query_heads % num_key_heads != 0:
    raise ValueError(
        f'num_query_heads {num_query_heads} must be divisible by num_key_heads'
        f' {num_key_heads}'
    )

  query_heads_per_kv_head = num_query_heads // num_key_heads
  query = utils.split_dimension(
      query, axis=2, shape=(query_heads_per_kv_head, num_key_heads)
  )

  logits = jnp.einsum('biqnh,bjnh->bqnij', query, key)
  logits = logits.astype(jnp.float32)

  if attention_logits_soft_cap is not None:
    logits = attention_logits_soft_cap * jax.nn.tanh(
        logits / attention_logits_soft_cap
    )

  mask = key_mask[:, jnp.newaxis, :]
  mask &= query_ids[:, :, jnp.newaxis] == key_ids[:, jnp.newaxis, :]

  distance = query_pos[:, :, jnp.newaxis] - key_pos[:, jnp.newaxis, :]

  # Positive distance: query is ahead of key by distance timesteps.
  if max_past_horizon is not None:
    mask &= distance <= max_past_horizon

  # Negative distance: query is behind key by distance timesteps.
  if max_future_horizon is not None:
    mask &= distance >= -max_future_horizon

  logits = jnp.where(mask[:, jnp.newaxis, jnp.newaxis, :, :], logits, -1e9)
  probs = jax.nn.softmax(logits, axis=-1)
  assert probs.dtype == jnp.float32

  value = jnp.where(key_mask[:, :, jnp.newaxis, jnp.newaxis], value, 0)
  if compute_dtype is not None:
    assert value.dtype == compute_dtype

  context = jnp.einsum('bqnij,bjnh->biqnh', probs, value)

  context = context.reshape(
      (*context.shape[:2], num_query_heads, *context.shape[4:])
  )

  # Handle the case where no keys are valid for a given query.
  mask = jnp.any(mask, axis=-1, keepdims=True)[:, :, :, jnp.newaxis]
  context = jnp.where(mask, context, 0)

  context = context.astype(compute_dtype)

  return context


class DotProductAttentionHelperTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      query_scale=(None, 2.0), use_per_dim_scale=(False, True)
  )
  def test_query_scale(
      self, query_scale: float | jax.Array | None, use_per_dim_scale: bool
  ):
    batch, query_time, kv_time, num_heads, units_per_head = 1, 3, 5, 7, 11
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(42), 4)
    queries = jax.random.normal(
        k1, (batch, query_time, num_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, kv_time, num_heads, units_per_head))
    values = jax.random.normal(k3, (batch, kv_time, num_heads, units_per_head))
    valid_mask = jnp.ones((batch, num_heads, query_time, kv_time), jnp.bool_)

    if query_scale is None:
      query_scale = 1 / jnp.sqrt(units_per_head)

    if use_per_dim_scale:
      per_dim_scale = jax.random.normal(k4, [units_per_head])
      queries_scaled = (
          queries * query_scale * 1.442695041 * jax.nn.softplus(per_dim_scale)
      )
    else:
      per_dim_scale = None
      queries_scaled = queries * query_scale

    _, probabilities = common.dot_product_attention(
        queries,
        keys,
        values,
        valid_mask,
        logit_bias=None,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=None,
        per_dim_scale=per_dim_scale,
        per_dim_key_scale=None,
        query_scale=query_scale,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )

    expected_probabilities = jax.nn.softmax(
        jnp.einsum('bqnh,bknh->bqnk', queries_scaled, keys)
    )
    self.assertAllClose(probabilities, expected_probabilities)

  @parameterized.named_parameters(
      dict(testcase_name='default_none', make_query_scale=lambda: None),
      dict(
          testcase_name='python_float',
          make_query_scale=lambda: float(1 / np.sqrt(192)),
      ),
      dict(
          testcase_name='numpy_float64',
          make_query_scale=lambda: np.float64(1 / np.sqrt(192)),
      ),
      dict(
          testcase_name='numpy_float32',
          make_query_scale=lambda: np.float32(1 / np.sqrt(192)),
      ),
      dict(
          testcase_name='jax_scalar_float32',
          make_query_scale=lambda: jnp.asarray(
              1 / np.sqrt(192), dtype=jnp.float32
          ),
      ),
  )
  def test_scale_query_bfloat16_single_rounding(self, make_query_scale):
    queries = jnp.ones((1, 1, 1, 192), dtype=jnp.bfloat16)
    per_dim_scale = jnp.zeros((192,), dtype=jnp.bfloat16)
    expected_scale = jnp.array(1.442695041 / np.sqrt(192), dtype=jnp.bfloat16)
    expected = jnp.full(
        (1, 1, 1, 192),
        expected_scale * jax.nn.softplus(jnp.array(0.0, dtype=jnp.bfloat16)),
        dtype=jnp.bfloat16,
    )

    scaled = common._scale_query(queries, per_dim_scale, make_query_scale())
    jitted_scaled = jax.jit(common._scale_query)(
        queries, per_dim_scale, make_query_scale()
    )

    self.assertEqual(scaled.dtype, jnp.bfloat16)
    self.assertAllEqual(scaled, expected)
    self.assertAllEqual(jitted_scaled, expected)

  @parameterized.product(
      (
          {'num_query_heads': 1, 'num_kv_heads': 1},
          {'num_query_heads': 3, 'num_kv_heads': 1},
          {'num_query_heads': 4, 'num_kv_heads': 2},
      ),
      broadcast_valid_mask=(True, False),
  )
  def test_grouped_query_attention(
      self,
      num_query_heads: int,
      num_kv_heads: int,
      broadcast_valid_mask: bool,
  ):
    batch, query_time, kv_time, units_per_head = 1, 3, 5, 11
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(42), 3)
    queries = jax.random.normal(
        k1, (batch, query_time, num_query_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, kv_time, num_kv_heads, units_per_head))
    values = jax.random.normal(
        k3, (batch, kv_time, num_kv_heads, units_per_head)
    )
    valid_mask = jnp.ones(
        (
            batch,
            1 if broadcast_valid_mask else num_query_heads,
            query_time,
            kv_time,
        ),
        jnp.bool_,
    )

    _, probabilities = common.dot_product_attention(
        queries,
        keys,
        values,
        valid_mask,
        logit_bias=None,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )

    query_scale = 1 / jnp.sqrt(units_per_head)

    num_query_heads_per_kv_head = num_query_heads // num_kv_heads
    queries = utils.split_dimension(
        queries, axis=2, shape=(num_kv_heads, num_query_heads_per_kv_head)
    )

    expected_probabilities = jax.nn.softmax(
        jnp.einsum('bikqh,bjkh->bikqj', queries * query_scale, keys)
    ).reshape((batch, query_time, num_query_heads, kv_time))
    self.assertAllClose(probabilities, expected_probabilities)

  def test_gqa_broadcast_dropout_across_queries(self):
    batch, query_time, kv_time = 1, 5, 16
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 4
    queries = jnp.ones((batch, query_time, num_query_heads, units_per_head))
    keys = jnp.ones((batch, kv_time, num_kv_heads, units_per_head))
    values = jnp.ones((batch, kv_time, num_kv_heads, units_per_head))
    valid_mask = jnp.ones((batch, 1, query_time, kv_time), dtype=jnp.bool_)
    dropout = simple.Dropout.Config(rate=0.5, broadcast_dims=(3,)).make()
    bound_dropout = dropout.bind(
        {'params': {}}, rngs={'dropout': jax.random.PRNGKey(42)}
    )
    _, probabilities = common.dot_product_attention(
        queries,
        keys,
        values,
        valid_mask,
        logit_bias=None,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=functools.partial(
            bound_dropout.apply_dropout, training=True
        ),
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )
    for t in range(1, query_time):
      self.assertAllClose(probabilities[:, 0], probabilities[:, t])
    self.assertNotAllClose(probabilities[:, :, 0], probabilities[:, :, 1])

    _, multi_kv_probabilities_list = (
        common.multi_key_value_dot_product_attention(
            queries,
            kv_buffers=(
                (keys[:, :8], values[:, :8], valid_mask[..., :8]),
                (keys[:, 8:], values[:, 8:], valid_mask[..., 8:]),
            ),
            logit_bias=None,
            attention_logits_soft_cap=None,
            attention_probabilities_dropout=functools.partial(
                bound_dropout.apply_dropout, training=True
            ),
            per_dim_scale=None,
            per_dim_key_scale=None,
            query_scale=None,
            precision=None,
            get_logits_fn=None,
            zero_fully_masked=True,
            compute_dtype=None,
        )
    )
    multi_kv_probabilities = jnp.concatenate(
        multi_kv_probabilities_list, axis=-1
    )
    for t in range(1, query_time):
      self.assertAllClose(
          multi_kv_probabilities[:, 0], multi_kv_probabilities[:, t]
      )
    self.assertNotAllClose(
        multi_kv_probabilities[:, :, 0], multi_kv_probabilities[:, :, 1]
    )

  def test_zero_fully_masked(self):
    batch, query_time, kv_time, num_heads, units_per_head = 1, 3, 5, 1, 1

    queries = jnp.ones((batch, query_time, num_heads, units_per_head))
    keys = jnp.ones((batch, kv_time, num_heads, units_per_head))
    values = jnp.ones((batch, kv_time, num_heads, units_per_head))

    # [batch, num_heads, query_time, key_time]
    valid_mask = jnp.asarray([[[
        [True, True, True, True, True],
        [True, True, True, True, True],
        [False, False, False, False, False],
    ]]])

    context_vectors, _ = common.dot_product_attention(
        queries,
        keys,
        values,
        valid_mask,
        logit_bias=None,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )

    # Timestep 2 is fully masked so context vector is zero.
    expected_context_vectors = jnp.asarray([[[[1.0]], [[1.0]], [[0.0]]]])

    self.assertAllEqual(context_vectors, expected_context_vectors)

  @parameterized.product(
      use_per_dim_scale=(False, True),
      use_per_dim_key_scale=(False, True),
      zero_fully_masked=(True, False),
  )
  def test_multi_key_value_dot_product_attention(
      self,
      use_per_dim_scale: bool,
      use_per_dim_key_scale: bool,
      zero_fully_masked: bool,
  ):
    batch, query_time, kv_time, num_heads, units_per_head = 3, 10, 12, 7, 11
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(jax.random.PRNGKey(42), 7)
    queries = jax.random.normal(
        k1, (batch, query_time, num_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, kv_time, num_heads, units_per_head))
    values = jax.random.normal(k3, (batch, kv_time, num_heads, units_per_head))
    valid_mask = (
        jax.random.uniform(k5, (batch, num_heads, query_time, kv_time)) > 0.5
    )
    cotangent = jax.random.normal(
        k7, (batch, query_time, num_heads, units_per_head)
    )

    if use_per_dim_scale:
      per_dim_scale = jax.random.normal(k4, [units_per_head])
    else:
      per_dim_scale = None

    if use_per_dim_key_scale:
      per_dim_key_scale = jax.random.normal(k6, [units_per_head])
    else:
      per_dim_key_scale = None

    def ref_loss(q, k, v, q_scale_vec, k_scale_vec):
      ctx, probs = common.dot_product_attention(
          q,
          k,
          v,
          valid_mask,
          logit_bias=None,
          attention_logits_soft_cap=None,
          attention_probabilities_dropout=None,
          per_dim_scale=q_scale_vec,
          per_dim_key_scale=k_scale_vec,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=zero_fully_masked,
          compute_dtype=None,
          num_sink_positions=0,
          sink_key_logits=None,
          sink_value_embeddings=None,
      )
      return jnp.sum(ctx * cotangent), (ctx, probs)

    valid_mask1, valid_mask2 = jnp.split(valid_mask, 2, axis=3)

    def multi_kv_loss(q, k, v, q_scale_vec, k_scale_vec):
      k1_buf, k2_buf = jnp.split(k, 2, axis=1)
      v1_buf, v2_buf = jnp.split(v, 2, axis=1)
      ctx, (probs1, probs2) = common.multi_key_value_dot_product_attention(
          q,
          (
              (k1_buf, v1_buf, valid_mask1),
              (k2_buf, v2_buf, valid_mask2),
          ),
          logit_bias=None,
          attention_logits_soft_cap=None,
          attention_probabilities_dropout=None,
          per_dim_scale=q_scale_vec,
          per_dim_key_scale=k_scale_vec,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=zero_fully_masked,
          compute_dtype=None,
      )
      probs = jnp.concatenate([probs1, probs2], axis=-1)
      return jnp.sum(ctx * cotangent), (ctx, probs)

    grad_argnums: list[int] = [0, 1, 2]
    if use_per_dim_scale:
      grad_argnums.append(3)
    if use_per_dim_key_scale:
      grad_argnums.append(4)

    (_, (expected_context_vectors, expected_probabilities)), expected_grads = (
        jax.value_and_grad(ref_loss, argnums=tuple(grad_argnums), has_aux=True)(
            queries, keys, values, per_dim_scale, per_dim_key_scale
        )
    )
    (_, (context_vectors, probabilities)), actual_grads = jax.value_and_grad(
        multi_kv_loss, argnums=tuple(grad_argnums), has_aux=True
    )(queries, keys, values, per_dim_scale, per_dim_key_scale)

    self.assertAllClose(context_vectors, expected_context_vectors)
    self.assertAllClose(probabilities, expected_probabilities)
    for actual_grad, expected_grad in zip(
        actual_grads, expected_grads, strict=True
    ):
      self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

  @parameterized.product(
      num_kv_heads=(1, 2, 4, 8),
      attention_logits_soft_cap=(None, 50.0),
      zero_fully_masked=(False, True),
  )
  def test_multi_key_value_dot_product_attention_gqa(
      self,
      num_kv_heads: int,
      attention_logits_soft_cap: float | None,
      zero_fully_masked: bool,
  ):
    batch, query_time, num_heads, units_per_head = 2, 3, 8, 16
    k_q, k_k1, k_v1, k_m1, k_k2, k_v2, k_m2 = jax.random.split(
        jax.random.PRNGKey(42), 7
    )
    queries = jax.random.normal(
        k_q, (batch, query_time, num_heads, units_per_head), dtype=jnp.float32
    )
    k1 = jax.random.normal(
        k_k1, (batch, 5, num_kv_heads, units_per_head), dtype=jnp.float32
    )
    v1 = jax.random.normal(
        k_v1, (batch, 5, num_kv_heads, units_per_head), dtype=jnp.float32
    )
    m1 = jax.random.uniform(k_m1, (batch, 1, query_time, 5)) > 0.3
    k2 = jax.random.normal(
        k_k2, (batch, 1, num_kv_heads, units_per_head), dtype=jnp.float32
    )
    v2 = jax.random.normal(
        k_v2, (batch, 1, num_kv_heads, units_per_head), dtype=jnp.float32
    )
    m2 = jax.random.uniform(k_m2, (batch, 1, query_time, 1)) > 0.3
    if zero_fully_masked:
      m1 = m1.at[0, :, 1, :].set(False)
      m2 = m2.at[0, :, 1, :].set(False)

    context_a, probs_a = common.multi_key_value_dot_product_attention(
        queries,
        kv_buffers=((k1, v1, m1), (k2, v2, m2)),
        logit_bias=None,
        attention_logits_soft_cap=attention_logits_soft_cap,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=zero_fully_masked,
        compute_dtype=None,
    )

    keys = jnp.concatenate([k1, k2], axis=1)
    values = jnp.concatenate([v1, v2], axis=1)
    mask = jnp.concatenate([m1, m2], axis=-1)
    context_b, probs_b = common.dot_product_attention(
        queries,
        keys,
        values,
        mask,
        logit_bias=None,
        attention_logits_soft_cap=attention_logits_soft_cap,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=zero_fully_masked,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )

    self.assertAllClose(context_a, context_b, atol=1e-5)
    self.assertAllClose(jnp.concatenate(probs_a, axis=-1), probs_b, atol=1e-5)

    repeats = num_heads // num_kv_heads
    context_mha, probs_mha = common.multi_key_value_dot_product_attention(
        queries,
        kv_buffers=(
            (
                jnp.repeat(k1, repeats, axis=2),
                jnp.repeat(v1, repeats, axis=2),
                m1,
            ),
            (
                jnp.repeat(k2, repeats, axis=2),
                jnp.repeat(v2, repeats, axis=2),
                m2,
            ),
        ),
        logit_bias=None,
        attention_logits_soft_cap=attention_logits_soft_cap,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=zero_fully_masked,
        compute_dtype=None,
    )
    self.assertAllClose(context_a, context_mha, atol=1e-5)
    self.assertAllClose(
        jnp.concatenate(probs_a, axis=-1),
        jnp.concatenate(probs_mha, axis=-1),
        atol=1e-5,
    )

  @parameterized.named_parameters(('mha', 4), ('gqa', 2))
  def test_attention_probabilities_dropout_callable(self, num_kv_heads: int):
    queries = jnp.zeros((1, 2, 4, 2), dtype=jnp.float32)
    keys = jnp.ones((1, 3, num_kv_heads, 2), dtype=jnp.float32)
    base_values = jnp.array(
        [[1.0, 0.0], [0.0, 3.0], [6.0, 0.0]], dtype=jnp.float32
    )
    values = jnp.broadcast_to(
        base_values[jnp.newaxis, :, jnp.newaxis, :],
        (1, 3, num_kv_heads, 2),
    )
    valid_mask = jnp.ones((1, 1, 2, 3), dtype=jnp.bool_)
    keep_scale = jnp.array([0.0, 1.5, 1.5], dtype=jnp.float32)
    seen_shapes: list[tuple[int, ...]] = []

    def apply_dropout(probs: jax.Array) -> jax.Array:
      seen_shapes.append(probs.shape)
      return probs * keep_scale

    ctx, probs = common.dot_product_attention(
        queries,
        keys,
        values,
        valid_mask,
        logit_bias=None,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=apply_dropout,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )
    expected_shape = (1, 4, 2, 3) if num_kv_heads == 4 else (1, 2, 2, 2, 3)
    self.assertEqual(seen_shapes, [expected_shape])
    self.assertAllClose(
        probs,
        jnp.broadcast_to(
            jnp.array([0.0, 0.5, 0.5], dtype=jnp.float32), (1, 2, 4, 3)
        ),
    )
    self.assertAllClose(
        ctx,
        jnp.broadcast_to(
            jnp.array([3.0, 1.5], dtype=jnp.float32), (1, 2, 4, 2)
        ),
    )

    mkv_shapes: list[tuple[int, ...]] = []

    def apply_mkv_dropout(probs: jax.Array) -> jax.Array:
      mkv_shapes.append(probs.shape)
      return jnp.zeros_like(probs) if probs.shape[-1] == 1 else 1.5 * probs

    mkv_ctx, mkv_probs = common.multi_key_value_dot_product_attention(
        queries,
        kv_buffers=(
            (keys[:, :1], values[:, :1], valid_mask[..., :1]),
            (keys[:, 1:], values[:, 1:], valid_mask[..., 1:]),
        ),
        logit_bias=None,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=apply_mkv_dropout,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
    )
    self.assertEqual(
        mkv_shapes, [expected_shape[:-1] + (1,), expected_shape[:-1] + (2,)]
    )
    self.assertAllClose(
        mkv_probs[0], jnp.zeros((1, 2, 4, 1), dtype=jnp.float32)
    )
    self.assertAllClose(
        mkv_probs[1], jnp.full((1, 2, 4, 2), 0.5, dtype=jnp.float32)
    )
    self.assertAllClose(
        mkv_ctx,
        jnp.broadcast_to(
            jnp.array([3.0, 1.5], dtype=jnp.float32), (1, 2, 4, 2)
        ),
    )


class SameSegmentTest(test_utils.SequenceLayerTest):

  def test_no_segments(self):
    with self.assertRaises(ValueError):
      common.SegmentMask()(
          common.QBundle(
              queries=None,
              segment_ids=jnp.array([[1, 2, 3], [4, 5, 6]]),
              position=None,
              mask=None,
          ),
          common.KVBundle(
              keys=None,
              values=None,
              segment_ids=None,
              position=None,
              mask=None,
          ),
      )
    with self.assertRaises(ValueError):
      common.SegmentMask()(
          common.QBundle(
              queries=None,
              segment_ids=None,
              position=None,
              mask=None,
          ),
          common.KVBundle(
              keys=None,
              values=None,
              segment_ids=jnp.array([[1, 2, 3], [4, 5, 6]]),
              position=None,
              mask=None,
          ),
      )

  def test_basic(self):
    mask_fn = common.SegmentMask()

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=jnp.array([[1, 2, 3], [4, 5, 6]]),
            position=None,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=jnp.array([[3, 3, 2], [0, 1, 6]]),
            position=None,
            mask=None,
        ),
    )
    self.assertAllEqual(
        mask,
        jnp.array([
            [
                [False, False, False],
                [False, False, True],
                [True, True, False],
            ],
            [
                [False, False, False],
                [False, False, False],
                [False, False, True],
            ],
        ]),
    )


class LocalCausalMaskTest(test_utils.SequenceLayerTest):

  def test_unbounded(self):
    mask_fn = common.LocalCausalMask(None, None)

    query_time = 35
    key_time = 50

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    self.assertIsNone(mask)

  @parameterized.parameters(
      (0, 0),
      (None, 0),
      (0, None),
      (None, 5),
      (3, None),
      (3, 5),
      (3, 0),
      (0, 5),
  )
  def test_bounded(self, max_past_horizon, max_future_horizon):
    mask_fn = common.LocalCausalMask(max_past_horizon, max_future_horizon)

    query_time = 35
    key_time = 50

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    num_lower = max_past_horizon if max_past_horizon is not None else key_time
    num_upper = (
        max_future_horizon if max_future_horizon is not None else key_time
    )

    expected = utils.ones_matrix_band_part(
        query_time,
        key_time,
        num_lower=num_lower,
        num_upper=num_upper,
        out_dtype=jnp.bool_,
        out_shape=(1, query_time, key_time),
    )

    self.assertAllEqual(mask, expected)


class BlockwiseLocalCausalMaskTest(test_utils.SequenceLayerTest):

  def test_no_context(self):
    mask_fn = common.BlockwiseLocalCausalMask(
        block_size=2,
        max_past_horizon_blocks=0,
        max_future_horizon_blocks=0,
    )

    query_time = 10
    key_time = 10

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    expected = jnp.array([[
        [True, True, False, False, False, False, False, False, False, False],
        [True, True, False, False, False, False, False, False, False, False],
        [False, False, True, True, False, False, False, False, False, False],
        [False, False, True, True, False, False, False, False, False, False],
        [False, False, False, False, True, True, False, False, False, False],
        [False, False, False, False, True, True, False, False, False, False],
        [False, False, False, False, False, False, True, True, False, False],
        [False, False, False, False, False, False, True, True, False, False],
        [False, False, False, False, False, False, False, False, True, True],
        [False, False, False, False, False, False, False, False, True, True],
    ]])

    self.assertAllEqual(mask, expected)

  def test_one_block_past_horizon(self):
    mask_fn = common.BlockwiseLocalCausalMask(
        block_size=2,
        max_past_horizon_blocks=1,
        max_future_horizon_blocks=0,
    )

    query_time = 10
    key_time = 10

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    expected = jnp.array([[
        [True, True, False, False, False, False, False, False, False, False],
        [True, True, False, False, False, False, False, False, False, False],
        [True, True, True, True, False, False, False, False, False, False],
        [True, True, True, True, False, False, False, False, False, False],
        [False, False, True, True, True, True, False, False, False, False],
        [False, False, True, True, True, True, False, False, False, False],
        [False, False, False, False, True, True, True, True, False, False],
        [False, False, False, False, True, True, True, True, False, False],
        [False, False, False, False, False, False, True, True, True, True],
        [False, False, False, False, False, False, True, True, True, True],
    ]])

    self.assertAllEqual(mask, expected)

  def test_one_block_future_horizon(self):
    mask_fn = common.BlockwiseLocalCausalMask(
        block_size=2,
        max_past_horizon_blocks=0,
        max_future_horizon_blocks=1,
    )

    query_time = 10
    key_time = 10

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    expected = jnp.array([[
        [True, True, True, True, False, False, False, False, False, False],
        [True, True, True, True, False, False, False, False, False, False],
        [False, False, True, True, True, True, False, False, False, False],
        [False, False, True, True, True, True, False, False, False, False],
        [False, False, False, False, True, True, True, True, False, False],
        [False, False, False, False, True, True, True, True, False, False],
        [False, False, False, False, False, False, True, True, True, True],
        [False, False, False, False, False, False, True, True, True, True],
        [False, False, False, False, False, False, False, False, True, True],
        [False, False, False, False, False, False, False, False, True, True],
    ]])

    self.assertAllEqual(mask, expected)

  def test_infinite_past(self):
    mask_fn = common.BlockwiseLocalCausalMask(
        block_size=2,
        max_past_horizon_blocks=None,
        max_future_horizon_blocks=0,
    )

    query_time = 10
    key_time = 10

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    expected = jnp.array([[
        [True, True, False, False, False, False, False, False, False, False],
        [True, True, False, False, False, False, False, False, False, False],
        [True, True, True, True, False, False, False, False, False, False],
        [True, True, True, True, False, False, False, False, False, False],
        [True, True, True, True, True, True, False, False, False, False],
        [True, True, True, True, True, True, False, False, False, False],
        [True, True, True, True, True, True, True, True, False, False],
        [True, True, True, True, True, True, True, True, False, False],
        [True, True, True, True, True, True, True, True, True, True],
        [True, True, True, True, True, True, True, True, True, True],
    ]])

    self.assertAllEqual(mask, expected)

  def test_infinite_future(self):
    mask_fn = common.BlockwiseLocalCausalMask(
        block_size=2,
        max_past_horizon_blocks=0,
        max_future_horizon_blocks=None,
    )

    query_time = 10
    key_time = 10

    query_pos = jnp.arange(query_time)[jnp.newaxis, :]
    key_pos = jnp.arange(key_time)[jnp.newaxis, :]

    mask = mask_fn(
        common.QBundle(
            queries=None,
            segment_ids=None,
            position=query_pos,
            mask=None,
        ),
        common.KVBundle(
            keys=None,
            values=None,
            segment_ids=None,
            position=key_pos,
            mask=None,
        ),
    )

    x = True
    o = False

    expected = jnp.array([[
        [x, x, x, x, x, x, x, x, x, x],
        [x, x, x, x, x, x, x, x, x, x],
        [o, o, x, x, x, x, x, x, x, x],
        [o, o, x, x, x, x, x, x, x, x],
        [o, o, o, o, x, x, x, x, x, x],
        [o, o, o, o, x, x, x, x, x, x],
        [o, o, o, o, o, o, x, x, x, x],
        [o, o, o, o, o, o, x, x, x, x],
        [o, o, o, o, o, o, o, o, x, x],
        [o, o, o, o, o, o, o, o, x, x],
    ]])

    self.assertAllEqual(mask, expected)

  @parameterized.product(
      block_size=(1, 3, 4, 4095),
      horizons=((1, 0), (3, 1), (0, 2), (None, 1), (2, None), (None, None)),
  )
  def test_float_block_ids_match_integer_block_ids(
      self, block_size: int, horizons: tuple[int | None, int | None]
  ):
    max_past_horizon_blocks, max_future_horizon_blocks = horizons
    # Positions around zero, around the last block boundary below 2**22, and
    # 2**22 - 1, the largest position for which float block IDs are exact.
    last_block_start = (2**22 - 1) // block_size * block_size
    position = jnp.concatenate([
        jnp.arange(-20, 30),
        jnp.arange(last_block_start - 3, min(last_block_start + 3, 2**22)),
        jnp.array([2**22 - 1]),
    ])[jnp.newaxis, :]
    query = common.QBundle(
        queries=None, segment_ids=None, position=position[:, ::3], mask=None
    )
    key = common.KVBundle(
        keys=None, values=None, segment_ids=None, position=position, mask=None
    )

    expected = common.BlockwiseLocalCausalMask(
        block_size, max_past_horizon_blocks, max_future_horizon_blocks
    )(query, key)
    actual = common.BlockwiseLocalCausalMask(
        block_size,
        max_past_horizon_blocks,
        max_future_horizon_blocks,
        float_block_ids=True,
    )(query, key)

    if horizons == (None, None):
      self.assertIsNone(actual)
    else:
      self.assertIsNotNone(expected)
      chex.assert_trees_all_equal(actual, expected)

  def test_float_block_ids_avoid_integer_division(self):
    position = jnp.arange(10)[jnp.newaxis, :]

    def mask_jaxpr(float_block_ids: bool) -> str:
      mask_fn = common.BlockwiseLocalCausalMask(
          block_size=2,
          max_past_horizon_blocks=1,
          max_future_horizon_blocks=0,
          float_block_ids=float_block_ids,
      )
      return str(
          jax.make_jaxpr(
              lambda p: mask_fn(
                  common.QBundle(
                      queries=None, segment_ids=None, position=p, mask=None
                  ),
                  common.KVBundle(
                      keys=None,
                      values=None,
                      segment_ids=None,
                      position=p,
                      mask=None,
                  ),
              )
          )(position)
      )

    self.assertIn('floor_divide', mask_jaxpr(False))
    self.assertNotIn('floor_divide', mask_jaxpr(True))


class OnlineMultiKeyValueDotProductTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      use_per_dim_scale=(False, True),
      horizon=((None, None), (3, 5), (None, 5), (3, None)),
      attention_logits_soft_cap=(None, 5.0),
      compute_dtype=(None, jnp.bfloat16),
      num_query_kv_heads=((7, 7), (8, 4)),
      query_block_size=(7, None),
  )
  def test_online_multi_key_value_dot_product_attention(
      self,
      use_per_dim_scale: bool,
      horizon: tuple[int, int],
      attention_logits_soft_cap: float | None,
      compute_dtype: types.DType | None,
      num_query_kv_heads: tuple[int, int],
      query_block_size: int | None,
  ):
    max_past_horizon, max_future_horizon = horizon
    num_query_heads, num_kv_heads = num_query_kv_heads
    batch, query_time, kv_time, units_per_head = 5, 16, 32, 11
    k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.PRNGKey(42), 6)
    queries = jax.random.normal(
        k1, (batch, query_time, num_query_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, kv_time, num_kv_heads, units_per_head))
    values = jax.random.normal(
        k3, (batch, kv_time, num_kv_heads, units_per_head)
    )
    keys_mask = jax.random.uniform(k5, (batch, kv_time)) > 0.5
    cotangent = jax.random.normal(
        k6, (batch, query_time, num_query_heads, units_per_head)
    )

    # Reset segment after this many timesteps.
    segment_length = 5
    query_pos = jnp.arange(query_time)[jnp.newaxis, :] % segment_length
    key_pos = jnp.arange(kv_time)[jnp.newaxis, :] % segment_length
    query_segment_ids = jnp.arange(query_time)[jnp.newaxis, :] // segment_length
    key_segment_ids = jnp.arange(kv_time)[jnp.newaxis, :] // segment_length

    query_pos = jnp.tile(query_pos, (batch, 1))
    key_pos = jnp.tile(key_pos, (batch, 1))
    query_segment_ids = jnp.tile(query_segment_ids, (batch, 1))
    key_segment_ids = jnp.tile(key_segment_ids, (batch, 1))

    if use_per_dim_scale:
      per_dim_scale = jax.random.normal(k4, [units_per_head]) / np.sqrt(
          units_per_head
      )
      query_scale = None
    else:
      per_dim_scale = None
      query_scale = 1 / np.sqrt(units_per_head)

    def ref_loss_fn(params):
      q, k, v, pds = params
      out = _dot_product_attention_reference(
          q,
          k,
          v,
          query_segment_ids,
          key_segment_ids,
          keys_mask,
          query_pos,
          key_pos,
          max_past_horizon,
          max_future_horizon,
          query_scale,
          pds,
          attention_logits_soft_cap,
          compute_dtype,
      )
      return jnp.sum(out.astype(jnp.float32) * cotangent), out

    (_, expected_context_vectors), (
        expected_dq,
        expected_dk,
        expected_dv,
        expected_dpds,
    ) = jax.value_and_grad(ref_loss_fn, has_aux=True)(
        (queries, keys, values, per_dim_scale)
    )

    if compute_dtype is None:
      atol, rtol = 1e-6, 1e-6
      grad_atol, grad_rtol = 1e-5, 1e-5
    else:
      atol, rtol = 1e-2, 1e-2
      grad_atol, grad_rtol = 5e-2, 5e-2

    def assert_outputs_and_grads_close(context_vectors, dq, dk, dv, dpds):
      self.assertAllClose(
          context_vectors, expected_context_vectors, atol=atol, rtol=rtol
      )
      self.assertAllClose(dq, expected_dq, atol=grad_atol, rtol=grad_rtol)
      self.assertAllClose(dk, expected_dk, atol=grad_atol, rtol=grad_rtol)
      self.assertAllClose(dv, expected_dv, atol=grad_atol, rtol=grad_rtol)
      if use_per_dim_scale:
        self.assertAllClose(dpds, expected_dpds, atol=grad_atol, rtol=grad_rtol)
      else:
        self.assertIsNone(dpds)

    def single_bundle_loss_fn(params, *, kv_block_sizes):
      q, k, v, pds = params
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              q,
              segment_ids=query_segment_ids,
              position=query_pos,
              mask=None,
          ),
          query_block_size=query_block_size,
          kv_bundles=[
              common.KVBundle(
                  keys=k,
                  values=v,
                  segment_ids=key_segment_ids,
                  position=key_pos,
                  mask=keys_mask,
              ),
          ],
          kv_block_sizes=kv_block_sizes,
          attention_mask_fns=[
              common.SegmentMask(),
              common.LocalCausalMask(max_past_horizon, max_future_horizon),
          ],
          attention_logits_soft_cap=attention_logits_soft_cap,
          per_dim_scale=pds,
          query_scale=query_scale,
          precision=None,
          compute_dtype=compute_dtype,
      )
      return jnp.sum(out.astype(jnp.float32) * cotangent), out

    with self.subTest('single functions.KVBundle'):
      (_, context_vectors), (dq, dk, dv, dpds) = jax.value_and_grad(
          lambda params: single_bundle_loss_fn(params, kv_block_sizes=3),
          has_aux=True,
      )((queries, keys, values, per_dim_scale))
      assert_outputs_and_grads_close(context_vectors, dq, dk, dv, dpds)

    with self.subTest('no key blocking'):
      (_, context_vectors), (dq, dk, dv, dpds) = jax.value_and_grad(
          lambda params: single_bundle_loss_fn(params, kv_block_sizes=None),
          has_aux=True,
      )((queries, keys, values, per_dim_scale))
      assert_outputs_and_grads_close(context_vectors, dq, dk, dv, dpds)

    with self.subTest('multi functions.KVBundle'):
      kv_block_sizes = (3, 11)
      keys1, keys2 = jnp.split(keys, 2, axis=1)
      key_pos1, key_pos2 = jnp.split(key_pos, 2, axis=1)
      key_segment_ids1, key_segment_ids2 = jnp.split(key_segment_ids, 2, axis=1)
      values1, values2 = jnp.split(values, 2, axis=1)
      keys_mask1, keys_mask2 = jnp.split(keys_mask, 2, axis=1)

      def multi_bundle_loss_fn(params):
        q, (k1_arg, k2_arg), (v1_arg, v2_arg), pds = params
        out = common.multi_key_value_dot_product_flash_attention(
            queries=common.QBundle(
                q,
                segment_ids=query_segment_ids,
                position=query_pos,
                mask=None,
            ),
            query_block_size=query_block_size,
            kv_bundles=[
                common.KVBundle(
                    keys=k1_arg,
                    values=v1_arg,
                    segment_ids=key_segment_ids1,
                    position=key_pos1,
                    mask=keys_mask1,
                ),
                common.KVBundle(
                    keys=k2_arg,
                    values=v2_arg,
                    segment_ids=key_segment_ids2,
                    position=key_pos2,
                    mask=keys_mask2,
                ),
            ],
            kv_block_sizes=kv_block_sizes,
            attention_mask_fns=[
                common.SegmentMask(),
                common.LocalCausalMask(max_past_horizon, max_future_horizon),
            ],
            attention_logits_soft_cap=attention_logits_soft_cap,
            per_dim_scale=pds,
            query_scale=query_scale,
            precision=None,
            compute_dtype=compute_dtype,
        )
        return jnp.sum(out.astype(jnp.float32) * cotangent), out

      (_, context_vectors), (dq, (dk1, dk2), (dv1, dv2), dpds) = (
          jax.value_and_grad(multi_bundle_loss_fn, has_aux=True)(
              (queries, (keys1, keys2), (values1, values2), per_dim_scale)
          )
      )
      assert_outputs_and_grads_close(
          context_vectors,
          dq,
          jnp.concatenate([dk1, dk2], axis=1),
          jnp.concatenate([dv1, dv2], axis=1),
          dpds,
      )

  def test_per_bundle_attention_mask_fns(self):
    batch, query_time, kv1_time, kv2_time = 2, 10, 10, 7
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 6
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(jax.random.PRNGKey(7), 8)

    queries = jax.random.normal(
        k1, (batch, query_time, num_query_heads, units_per_head)
    )
    keys1 = jax.random.normal(
        k2, (batch, kv1_time, num_kv_heads, units_per_head)
    )
    values1 = jax.random.normal(
        k3, (batch, kv1_time, num_kv_heads, units_per_head)
    )
    mask1 = jax.random.uniform(k4, (batch, kv1_time)) > 0.3

    keys2 = jax.random.normal(
        k5, (batch, kv2_time, num_kv_heads, units_per_head)
    )
    values2 = jax.random.normal(
        k6, (batch, kv2_time, num_kv_heads, units_per_head)
    )
    mask2 = jax.random.uniform(k7, (batch, kv2_time)) > 0.3
    cotangent = jax.random.normal(
        k8, (batch, query_time, num_query_heads, units_per_head)
    )

    # Clear masked value entries so masked positions don't contribute via
    # multi_key_value_dot_product_attention's unmasked value einsum.
    values1 = jnp.where(mask1[:, :, jnp.newaxis, jnp.newaxis], values1, 0.0)
    values2 = jnp.where(mask2[:, :, jnp.newaxis, jnp.newaxis], values2, 0.0)

    query_pos = jnp.tile(jnp.arange(query_time)[jnp.newaxis, :], (batch, 1))
    key_pos1 = jnp.tile(jnp.arange(kv1_time)[jnp.newaxis, :], (batch, 1))
    query_seg = jnp.tile(
        (jnp.arange(query_time) // 5)[jnp.newaxis, :], (batch, 1)
    )
    key_seg1 = jnp.tile((jnp.arange(kv1_time) // 5)[jnp.newaxis, :], (batch, 1))

    causal_mask_fn = common.LocalCausalMask(
        max_past_horizon=2, max_future_horizon=0
    )
    segment_mask_fn = common.SegmentMask()

    def flash_loss(q, k1_arr, v1_arr, k2_arr, v2_arr):
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              queries=q,
              segment_ids=query_seg,
              position=query_pos,
              mask=None,
          ),
          query_block_size=4,
          kv_bundles=(
              common.KVBundle(
                  keys=k1_arr,
                  values=v1_arr,
                  segment_ids=key_seg1,
                  position=key_pos1,
                  mask=mask1,
              ),
              # Bundle 2 has neither segment_ids nor positions (unmasked
              # cross-attention).
              common.KVBundle(
                  keys=k2_arr,
                  values=v2_arr,
                  segment_ids=None,
                  position=None,
                  mask=mask2,
              ),
          ),
          kv_block_sizes=(3, 4),
          attention_mask_fns=((segment_mask_fn, causal_mask_fn), ()),
          attention_logits_soft_cap=10.0,
          per_dim_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
      )
      return jnp.sum(out * cotangent), out

    q_bundle_ref = common.QBundle(
        queries=queries,
        segment_ids=query_seg,
        position=query_pos,
        mask=None,
    )
    kv_bundle1_ref = common.KVBundle(
        keys=keys1,
        values=values1,
        segment_ids=key_seg1,
        position=key_pos1,
        mask=mask1,
    )
    kv_bundle2_ref = common.KVBundle(
        keys=keys2,
        values=values2,
        segment_ids=None,
        position=None,
        mask=mask2,
    )
    seg_mask = segment_mask_fn(q_bundle_ref, kv_bundle1_ref)
    causal_mask = causal_mask_fn(q_bundle_ref, kv_bundle1_ref)
    assert seg_mask is not None
    assert causal_mask is not None
    valid_mask1 = (mask1[:, jnp.newaxis, :] & seg_mask & causal_mask)[
        :, jnp.newaxis, :, :
    ]
    valid_mask2 = mask2[:, jnp.newaxis, jnp.newaxis, :]
    # multi_key_value_dot_product_flash_attention groups GQA query heads as
    # (nq // nk, nk), so tile KV heads by nq // nk inside ref_loss (jax.grad
    # sums tiled KV gradients back to num_kv_heads automatically).
    nqpk = num_query_heads // num_kv_heads

    def tile_kv(tensor: jax.Array) -> jax.Array:
      return jnp.tile(tensor, (1, 1, nqpk, 1))

    def ref_loss(q, k1_arr, v1_arr, k2_arr, v2_arr):
      out, _ = common.multi_key_value_dot_product_attention(
          queries=q,
          kv_buffers=(
              (tile_kv(k1_arr), tile_kv(v1_arr), valid_mask1),
              (tile_kv(k2_arr), tile_kv(v2_arr), valid_mask2),
          ),
          logit_bias=None,
          attention_logits_soft_cap=10.0,
          attention_probabilities_dropout=None,
          per_dim_scale=None,
          per_dim_key_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=True,
          compute_dtype=None,
      )
      return jnp.sum(out * cotangent), out

    (_, actual), actual_grads = jax.value_and_grad(
        flash_loss, argnums=(0, 1, 2, 3, 4), has_aux=True
    )(queries, keys1, values1, keys2, values2)
    (_, expected), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True
    )(queries, keys1, values1, keys2, values2)

    self.assertAllClose(actual, expected, atol=1e-5, rtol=1e-5)
    for grad_name, actual_grad, expected_grad in zip(
        ('dq', 'dk1', 'dv1', 'dk2', 'dv2'),
        actual_grads,
        expected_grads,
        strict=True,
    ):
      with self.subTest(grad_name):
        self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

    with self.assertRaisesRegex(ValueError, 'attention_mask_fns'):
      common.multi_key_value_dot_product_flash_attention(
          queries=q_bundle_ref,
          query_block_size=None,
          kv_bundles=(kv_bundle1_ref, kv_bundle2_ref),
          kv_block_sizes=None,
          attention_mask_fns=((causal_mask_fn,),),
          attention_logits_soft_cap=None,
          per_dim_scale=None,
          query_scale=None,
          precision=None,
          compute_dtype=None,
      )

  @parameterized.parameters(((6, 2),), ((0, 0),))
  def test_local_self_attention_window_custom_mask_fn_and_broadcasting(
      self, horizons: tuple[int, int]
  ):
    batch, seq_len = 3, 300
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 6
    max_past, max_future = horizons
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(19), 5)

    queries = jax.random.normal(
        k1, (batch, seq_len, num_query_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, seq_len, num_kv_heads, units_per_head))
    values = jax.random.normal(
        k3, (batch, seq_len, num_kv_heads, units_per_head)
    )
    # Broadcasted mask of shape (1, seq_len) with an isolated invalid span.
    mask_1_t = (
        (jax.random.uniform(k4, (1, seq_len)) > 0.25).at[0, 124:134].set(False)
    )
    cotangent = jax.random.normal(
        k5, (batch, seq_len, num_query_heads, units_per_head)
    )

    # Broadcasted position (1, seq_len) and broadcasted segment_ids (batch, 1)
    # and (1, seq_len) to exercise both batch and time broadcasting.
    pos_1_t = jnp.arange(seq_len, dtype=jnp.int32)[jnp.newaxis, :]
    q_seg_b_1 = jnp.zeros((batch, 1), dtype=jnp.int32)
    k_seg_1_t = jnp.where(pos_1_t < 150, 0, 1).astype(jnp.int32)

    def dilated_even_local_mask(
        query: common.QBundle, key: common.KVBundle
    ) -> jax.Array:
      assert query.position is not None and key.position is not None
      dist = query.position[:, :, jnp.newaxis] - key.position[:, jnp.newaxis, :]
      return (dist >= -max_future) & (dist <= max_past) & ((dist % 2) == 0)

    mask_fns = (dilated_even_local_mask, common.SegmentMask())

    def run_loss(
        q, k_arr, v_arr, local_window: tuple[int, int] | None
    ) -> tuple[jax.Array, jax.Array]:
      block_size = 32
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              queries=q,
              segment_ids=q_seg_b_1,
              position=pos_1_t,
              mask=None,
          ),
          query_block_size=block_size,
          kv_bundles=(
              common.KVBundle(
                  keys=k_arr,
                  values=v_arr,
                  segment_ids=k_seg_1_t,
                  position=pos_1_t,
                  mask=mask_1_t,
              ),
          ),
          kv_block_sizes=block_size,
          attention_mask_fns=mask_fns,
          attention_logits_soft_cap=20.0,
          per_dim_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
          local_self_attention_window=local_window,
      )
      return jnp.mean(out * cotangent), out

    (_, actual), actual_grads = jax.value_and_grad(
        lambda q, k_arr, v_arr: run_loss(q, k_arr, v_arr, horizons),
        argnums=(0, 1, 2),
        has_aux=True,
    )(queries, keys, values)
    (_, expected), expected_grads = jax.value_and_grad(
        lambda q, k_arr, v_arr: run_loss(q, k_arr, v_arr, None),
        argnums=(0, 1, 2),
        has_aux=True,
    )(queries, keys, values)

    self.assertAllClose(actual, expected, atol=1e-5, rtol=1e-5)
    for grad_name, actual_grad, expected_grad in zip(
        ('dq', 'dk', 'dv'), actual_grads, expected_grads, strict=True
    ):
      with self.subTest(grad_name):
        self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='no_block_sizes',
          seq_len=300,
          horizons=(7, 3),
          query_block_size=None,
          kv_block_sizes=None,
      ),
      dict(
          testcase_name='query_block_size_only',
          seq_len=300,
          horizons=(7, 3),
          query_block_size=64,
          kv_block_sizes=None,
      ),
      dict(
          testcase_name='key_block_size_only',
          seq_len=300,
          horizons=(7, 3),
          query_block_size=None,
          kv_block_sizes=32,
      ),
      dict(
          testcase_name='both_query_and_key_block_sizes',
          seq_len=300,
          horizons=(7, 3),
          query_block_size=64,
          kv_block_sizes=32,
      ),
      dict(
          testcase_name='block_sizes_exceeding_seq_len',
          seq_len=300,
          horizons=(4, 0),
          query_block_size=512,
          kv_block_sizes=512,
      ),
      dict(
          testcase_name='multi_tile_window_with_block_sizes',
          seq_len=500,
          horizons=(100, 50),
          query_block_size=48,
          kv_block_sizes=48,
      ),
  )
  def test_local_self_attention_window_block_sizes(
      self,
      seq_len: int,
      horizons: tuple[int, int],
      query_block_size: int | None,
      kv_block_sizes: int | None,
  ):
    batch = 2
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 6
    max_past, max_future = horizons
    k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.PRNGKey(29), 6)

    queries = jax.random.normal(
        k1, (batch, seq_len, num_query_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, seq_len, num_kv_heads, units_per_head))
    values = jax.random.normal(
        k3, (batch, seq_len, num_kv_heads, units_per_head)
    )
    per_dim_scale = jax.random.normal(k4, (units_per_head,))
    mask = (
        (jax.random.uniform(k5, (batch, seq_len)) > 0.2)
        .at[0, 120:145]
        .set(False)
    )
    cotangent = jax.random.normal(
        k6, (batch, seq_len, num_query_heads, units_per_head)
    )

    pos = jnp.broadcast_to(
        jnp.arange(seq_len, dtype=jnp.int32)[jnp.newaxis, :], (batch, seq_len)
    )
    seg = (pos // 97).astype(jnp.int32)
    mask_fns = (
        common.LocalCausalMask(
            max_past_horizon=max_past, max_future_horizon=max_future
        ),
        common.SegmentMask(),
    )

    def run_loss(
        q, k_arr, v_arr, scale_arr, local_window: tuple[int, int] | None
    ) -> tuple[jax.Array, jax.Array]:
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              queries=q,
              segment_ids=seg,
              position=pos,
              mask=None,
          ),
          query_block_size=query_block_size,
          kv_bundles=(
              common.KVBundle(
                  keys=k_arr,
                  values=v_arr,
                  segment_ids=seg,
                  position=pos,
                  mask=mask,
              ),
          ),
          kv_block_sizes=kv_block_sizes,
          attention_mask_fns=mask_fns,
          attention_logits_soft_cap=30.0,
          per_dim_scale=scale_arr,
          query_scale=0.5,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
          local_self_attention_window=local_window,
      )
      return jnp.mean(out * cotangent), out

    (_, actual), actual_grads = jax.value_and_grad(
        lambda q, k_arr, v_arr, s: run_loss(q, k_arr, v_arr, s, horizons),
        argnums=(0, 1, 2, 3),
        has_aux=True,
    )(queries, keys, values, per_dim_scale)
    (_, expected), expected_grads = jax.value_and_grad(
        lambda q, k_arr, v_arr, s: run_loss(q, k_arr, v_arr, s, None),
        argnums=(0, 1, 2, 3),
        has_aux=True,
    )(queries, keys, values, per_dim_scale)

    self.assertAllClose(actual, expected, atol=1e-5, rtol=1e-5)
    for grad_name, actual_grad, expected_grad in zip(
        ('dq', 'dk', 'dv', 'd_per_dim_scale'),
        actual_grads,
        expected_grads,
        strict=True,
    ):
      with self.subTest(grad_name):
        self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='no_block_sizes',
          query_block_size=None,
          kv_block_sizes=None,
      ),
      dict(
          testcase_name='query_block_size_only',
          query_block_size=64,
          kv_block_sizes=None,
      ),
      dict(
          testcase_name='key_block_sizes_only',
          query_block_size=None,
          kv_block_sizes=(32, 24, 16),
      ),
      dict(
          testcase_name='both_query_and_key_block_sizes',
          query_block_size=64,
          kv_block_sizes=(32, 24, 16),
      ),
      dict(
          testcase_name='block_sizes_exceeding_seq_len',
          query_block_size=512,
          kv_block_sizes=512,
      ),
  )
  def test_local_self_attention_window_multiple_kv_bundles(
      self,
      query_block_size: int | None,
      kv_block_sizes: int | tuple[int | None, ...] | None,
  ):
    batch, seq_len, kv2_len, kv3_len = 3, 300, 70, 45
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 6
    horizons = (5, 3)
    rngs = jax.random.split(jax.random.PRNGKey(43), 12)

    queries = jax.random.normal(
        rngs[0], (batch, seq_len, num_query_heads, units_per_head)
    )
    keys1 = jax.random.normal(
        rngs[1], (batch, seq_len, num_kv_heads, units_per_head)
    )
    values1 = jax.random.normal(
        rngs[2], (batch, seq_len, num_kv_heads, units_per_head)
    )
    keys2 = jax.random.normal(
        rngs[3], (batch, kv2_len, num_kv_heads, units_per_head)
    )
    values2 = jax.random.normal(
        rngs[4], (batch, kv2_len, num_kv_heads, units_per_head)
    )
    keys3 = jax.random.normal(
        rngs[5], (batch, kv3_len, num_kv_heads, units_per_head)
    )
    values3 = jax.random.normal(
        rngs[6], (batch, kv3_len, num_kv_heads, units_per_head)
    )
    per_dim_scale = jax.random.normal(rngs[7], (units_per_head,))
    cotangent = jax.random.normal(
        rngs[8], (batch, seq_len, num_query_heads, units_per_head)
    )

    # Mask out [120:145] across all batches in bundle 1 so local_initial_state
    # contains both populated queries and completely empty local windows, and
    # mask out all keys for batch 0 in bundles 2 and 3 so all four
    # (local valid/empty) x (subsequent valid/empty) transitions are exercised.
    mask1 = (
        (jax.random.uniform(rngs[9], (batch, seq_len)) > 0.2)
        .at[:, 120:145]
        .set(False)
    )
    mask2 = (
        (jax.random.uniform(rngs[10], (batch, kv2_len)) > 0.25)
        .at[0, :]
        .set(False)
    )
    mask3 = (
        (jax.random.uniform(rngs[11], (batch, kv3_len)) > 0.25)
        .at[0, :]
        .set(False)
    )

    q_pos = jnp.broadcast_to(
        jnp.arange(seq_len, dtype=jnp.int32)[jnp.newaxis, :], (batch, seq_len)
    )
    q_seg = (q_pos // 110).astype(jnp.int32)
    kv2_pos = jnp.broadcast_to(
        (jnp.arange(kv2_len, dtype=jnp.int32) * 4)[jnp.newaxis, :],
        (batch, kv2_len),
    )
    kv2_seg = (jnp.arange(kv2_len, dtype=jnp.int32) // 25)[jnp.newaxis, :]
    kv2_seg = jnp.broadcast_to(kv2_seg, (batch, kv2_len))

    mask_fns = (
        (
            common.LocalCausalMask(
                max_past_horizon=horizons[0], max_future_horizon=horizons[1]
            ),
            common.SegmentMask(),
        ),
        (
            common.LocalCausalMask(max_past_horizon=40, max_future_horizon=12),
            common.SegmentMask(),
        ),
        (),
    )

    def run_loss(
        q,
        k1_arr,
        v1_arr,
        k2_arr,
        v2_arr,
        k3_arr,
        v3_arr,
        scale_arr,
        local_window: tuple[int, int] | None,
    ) -> tuple[jax.Array, jax.Array]:
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              queries=q,
              segment_ids=q_seg,
              position=q_pos,
              mask=None,
          ),
          query_block_size=query_block_size,
          kv_bundles=(
              common.KVBundle(
                  keys=k1_arr,
                  values=v1_arr,
                  segment_ids=q_seg,
                  position=q_pos,
                  mask=mask1,
              ),
              common.KVBundle(
                  keys=k2_arr,
                  values=v2_arr,
                  segment_ids=kv2_seg,
                  position=kv2_pos,
                  mask=mask2,
              ),
              common.KVBundle(
                  keys=k3_arr,
                  values=v3_arr,
                  segment_ids=None,
                  position=None,
                  mask=mask3,
              ),
          ),
          kv_block_sizes=kv_block_sizes,
          attention_mask_fns=mask_fns,
          attention_logits_soft_cap=25.0,
          per_dim_scale=scale_arr,
          query_scale=0.75,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
          local_self_attention_window=local_window,
      )
      return jnp.mean(out * cotangent), out

    grad_argnums = (0, 1, 2, 3, 4, 5, 6, 7)
    (_, actual), actual_grads = jax.value_and_grad(
        lambda q, k1, v1, k2, v2, k3, v3, s: run_loss(
            q, k1, v1, k2, v2, k3, v3, s, horizons
        ),
        argnums=grad_argnums,
        has_aux=True,
    )(
        queries,
        keys1,
        values1,
        keys2,
        values2,
        keys3,
        values3,
        per_dim_scale,
    )
    (_, expected), expected_grads = jax.value_and_grad(
        lambda q, k1, v1, k2, v2, k3, v3, s: run_loss(
            q, k1, v1, k2, v2, k3, v3, s, None
        ),
        argnums=grad_argnums,
        has_aux=True,
    )(
        queries,
        keys1,
        values1,
        keys2,
        values2,
        keys3,
        values3,
        per_dim_scale,
    )

    self.assertAllClose(actual, expected, atol=1e-5, rtol=1e-5)
    for grad_name, actual_grad, expected_grad in zip(
        ('dq', 'dk1', 'dv1', 'dk2', 'dv2', 'dk3', 'dv3', 'd_per_dim_scale'),
        actual_grads,
        expected_grads,
        strict=True,
    ):
      with self.subTest(grad_name):
        self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(
      dict(
          testcase_name='short_sequence_fallback',
          seq_len=64,
          with_cross_kv=False,
      ),
      dict(
          testcase_name='multi_kv_bundle_after_local_fast_path',
          seq_len=200,
          with_cross_kv=True,
      ),
  )
  def test_time_broadcasted_metadata_with_block_sizes(
      self,
      seq_len: int,
      with_cross_kv: bool,
  ):
    batch, cross_len = 3, 50
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 6
    horizons = (4, 2)
    rngs = jax.random.split(jax.random.PRNGKey(71), 6)

    queries = jax.random.normal(
        rngs[0], (batch, seq_len, num_query_heads, units_per_head)
    )
    keys1 = jax.random.normal(
        rngs[1], (batch, seq_len, num_kv_heads, units_per_head)
    )
    values1 = jax.random.normal(
        rngs[2], (batch, seq_len, num_kv_heads, units_per_head)
    )
    keys2 = jax.random.normal(
        rngs[3], (batch, cross_len, num_kv_heads, units_per_head)
    )
    values2 = jax.random.normal(
        rngs[4], (batch, cross_len, num_kv_heads, units_per_head)
    )
    cotangent = jax.random.normal(
        rngs[5], (batch, seq_len, num_query_heads, units_per_head)
    )

    pos_1_t = jnp.arange(seq_len, dtype=jnp.int32)[jnp.newaxis, :]
    q_seg_b_1 = jnp.array([[0], [1], [0]], dtype=jnp.int32)
    k1_seg_1_1 = jnp.zeros((1, 1), dtype=jnp.int32)
    k1_mask_1_1 = jnp.ones((1, 1), dtype=jnp.bool_)
    k2_seg_1_1 = jnp.zeros((1, 1), dtype=jnp.int32)
    k2_mask_b_1 = jnp.array([[True], [False], [True]], dtype=jnp.bool_)

    self_mask_fns = (
        common.LocalCausalMask(
            max_past_horizon=horizons[0], max_future_horizon=horizons[1]
        ),
        common.SegmentMask(),
    )

    def run_loss(
        q,
        k1_arr,
        v1_arr,
        k2_arr,
        v2_arr,
        *,
        use_blocks_and_local_window: bool,
    ) -> tuple[jax.Array, jax.Array]:
      kv_bundles = (
          common.KVBundle(
              keys=k1_arr,
              values=v1_arr,
              segment_ids=k1_seg_1_1,
              position=pos_1_t,
              mask=k1_mask_1_1,
          ),
      )
      mask_fns: tuple[tuple[common.AttentionMaskFn, ...], ...] = (
          self_mask_fns,
      )
      kv_block_sizes: int | tuple[int, ...] | None = (
          16 if use_blocks_and_local_window else None
      )
      if with_cross_kv:
        kv_bundles = kv_bundles + (
            common.KVBundle(
                keys=k2_arr,
                values=v2_arr,
                segment_ids=k2_seg_1_1,
                position=None,
                mask=k2_mask_b_1,
            ),
        )
        mask_fns = mask_fns + ((common.SegmentMask(),),)
        kv_block_sizes = (16, 12) if use_blocks_and_local_window else None

      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              queries=q,
              segment_ids=q_seg_b_1,
              position=pos_1_t,
              mask=None,
          ),
          query_block_size=24 if use_blocks_and_local_window else None,
          kv_bundles=kv_bundles,
          kv_block_sizes=kv_block_sizes,
          attention_mask_fns=mask_fns,
          attention_logits_soft_cap=20.0,
          per_dim_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
          local_self_attention_window=(
              horizons if use_blocks_and_local_window else None
          ),
      )
      return jnp.mean(out * cotangent), out

    grad_argnums = (0, 1, 2, 3, 4) if with_cross_kv else (0, 1, 2)
    (_, actual), actual_grads = jax.value_and_grad(
        lambda q, k1, v1, k2, v2: run_loss(
            q, k1, v1, k2, v2, use_blocks_and_local_window=True
        ),
        argnums=grad_argnums,
        has_aux=True,
    )(queries, keys1, values1, keys2, values2)
    (_, expected), expected_grads = jax.value_and_grad(
        lambda q, k1, v1, k2, v2: run_loss(
            q, k1, v1, k2, v2, use_blocks_and_local_window=False
        ),
        argnums=grad_argnums,
        has_aux=True,
    )(queries, keys1, values1, keys2, values2)

    self.assertAllClose(actual, expected, atol=1e-5, rtol=1e-5)
    for actual_grad, expected_grad in zip(
        actual_grads, expected_grads, strict=True
    ):
      self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

  def test_local_self_attention_window_rejects_negative_horizon(self):
    q = jnp.ones((2, 16, 2, 4))
    q_bundle = common.QBundle(
        queries=q, segment_ids=None, position=None, mask=None
    )
    kv_bundle = common.KVBundle(
        keys=q, values=q, segment_ids=None, position=None, mask=None
    )
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      common.multi_key_value_dot_product_flash_attention(
          queries=q_bundle,
          query_block_size=None,
          kv_bundles=(kv_bundle,),
          kv_block_sizes=None,
          attention_mask_fns=(common.SegmentMask(),),
          attention_logits_soft_cap=None,
          per_dim_scale=None,
          query_scale=None,
          precision=None,
          compute_dtype=None,
          local_self_attention_window=(-1, 0),
      )

  def test_local_self_attention_window_rejects_mismatched_kv_length(self):
    q = jnp.ones((2, 16, 2, 4))
    q_bundle = common.QBundle(
        queries=q, segment_ids=None, position=None, mask=None
    )
    kv_short = common.KVBundle(
        keys=q[:, :10],
        values=q[:, :10],
        segment_ids=None,
        position=None,
        mask=None,
    )
    with self.assertRaisesRegex(ValueError, 'match query length'):
      common.multi_key_value_dot_product_flash_attention(
          queries=q_bundle,
          query_block_size=None,
          kv_bundles=(kv_short,),
          kv_block_sizes=None,
          attention_mask_fns=(common.SegmentMask(),),
          attention_logits_soft_cap=None,
          per_dim_scale=None,
          query_scale=None,
          precision=None,
          compute_dtype=None,
          local_self_attention_window=(4, 0),
      )

  def test_local_self_attention_window_rejects_empty_mask_fns(self):
    q = jnp.ones((2, 16, 2, 4))
    q_bundle = common.QBundle(
        queries=q, segment_ids=None, position=None, mask=None
    )
    kv_bundle = common.KVBundle(
        keys=q, values=q, segment_ids=None, position=None, mask=None
    )
    with self.assertRaisesRegex(ValueError, 'at least one attention_mask_fn'):
      common.multi_key_value_dot_product_flash_attention(
          queries=q_bundle,
          query_block_size=None,
          kv_bundles=(kv_bundle,),
          kv_block_sizes=None,
          attention_mask_fns=(),
          attention_logits_soft_cap=None,
          per_dim_scale=None,
          query_scale=None,
          precision=None,
          compute_dtype=None,
          local_self_attention_window=(4, 0),
      )

  @parameterized.product(with_causal_and_segment_masks=(False, True))
  def test_flash_attention_unmasked_kv_bundle_pads_invalid_key_block_tail(
      self, with_causal_and_segment_masks: bool
  ):
    batch, q_time, k_time = 2, 5, 7
    num_heads, num_kv_heads, units_per_head = 4, 2, 6
    rngs = jax.random.split(jax.random.PRNGKey(909), 4)
    q = jax.random.normal(rngs[0], (batch, q_time, num_heads, units_per_head))
    k = jax.random.normal(
        rngs[1], (batch, k_time, num_kv_heads, units_per_head)
    )
    v = jax.random.normal(
        rngs[2], (batch, k_time, num_kv_heads, units_per_head)
    )
    cot = jax.random.normal(rngs[3], (batch, q_time, num_heads, units_per_head))

    if with_causal_and_segment_masks:
      q_pos = jnp.arange(q_time, dtype=jnp.int32)[jnp.newaxis, :]
      k_pos = jnp.arange(k_time, dtype=jnp.int32)[jnp.newaxis, :]
      q_seg = (q_pos // 3).astype(jnp.int32)
      k_seg = (k_pos // 3).astype(jnp.int32)
      mask_fns = (
          common.LocalCausalMask(max_past_horizon=4, max_future_horizon=0),
          common.SegmentMask(),
      )
    else:
      q_pos = None
      k_pos = None
      q_seg = None
      k_seg = None
      mask_fns = ()

    def run_loss(q_in, k_in, v_in, *, query_block_size, kv_block_sizes):
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(q_in, q_seg, q_pos, None),
          query_block_size=query_block_size,
          kv_bundles=(common.KVBundle(k_in, v_in, k_seg, k_pos, None),),
          kv_block_sizes=kv_block_sizes,
          attention_mask_fns=mask_fns,
          attention_logits_soft_cap=10.0,
          per_dim_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
      )
      return jnp.sum(out * cot), out

    # k_time=7 with kv_block_sizes=3 creates num_k_blocks=3 and k_pad=2
    # right-padded dummy key slots when KVBundle.mask is None.
    (_, out_blocked), grads_blocked = jax.value_and_grad(
        lambda *args: run_loss(*args, query_block_size=3, kv_block_sizes=3),
        argnums=(0, 1, 2),
        has_aux=True,
    )(q, k, v)
    (_, out_unblocked), grads_unblocked = jax.value_and_grad(
        lambda *args: run_loss(
            *args, query_block_size=None, kv_block_sizes=None
        ),
        argnums=(0, 1, 2),
        has_aux=True,
    )(q, k, v)

    self.assertAllClose(out_blocked, out_unblocked, atol=1e-5, rtol=1e-5)
    for g_blk, g_unblk in zip(grads_blocked, grads_unblocked, strict=True):
      self.assertAllClose(g_blk, g_unblk, atol=1e-5, rtol=1e-5)

  def test_custom_vjp_saved_residuals_independent_of_num_key_blocks(self):
    batch, q_time, k1_time, k2_time = 2, 16, 64, 33
    num_query_heads, num_kv_heads, units_per_head = 4, 2, 8
    rngs = jax.random.split(jax.random.PRNGKey(101), 6)
    queries = jax.random.normal(
        rngs[0], (batch, q_time, num_query_heads, units_per_head)
    )
    k1 = jax.random.normal(
        rngs[1], (batch, k1_time, num_kv_heads, units_per_head)
    )
    v1 = jax.random.normal(
        rngs[2], (batch, k1_time, num_kv_heads, units_per_head)
    )
    k2 = jax.random.normal(
        rngs[3], (batch, k2_time, num_kv_heads, units_per_head)
    )
    v2 = jax.random.normal(
        rngs[4], (batch, k2_time, num_kv_heads, units_per_head)
    )
    per_dim_scale = jax.random.normal(rngs[5], (units_per_head,))
    q_pos = jnp.arange(q_time, dtype=jnp.int32)[jnp.newaxis, :]
    k1_pos = jnp.arange(k1_time, dtype=jnp.int32)[jnp.newaxis, :]

    def make_fn(kv_block_sizes):
      def fn(q, k1_arr, v1_arr, k2_arr, v2_arr, scale_arr):
        return common.multi_key_value_dot_product_flash_attention(
            queries=common.QBundle(
                queries=q, segment_ids=None, position=q_pos, mask=None
            ),
            query_block_size=4,
            kv_bundles=(
                common.KVBundle(
                    keys=k1_arr,
                    values=v1_arr,
                    segment_ids=None,
                    position=k1_pos,
                    mask=None,
                ),
                common.KVBundle(
                    keys=k2_arr,
                    values=v2_arr,
                    segment_ids=None,
                    position=None,
                    mask=None,
                ),
            ),
            kv_block_sizes=kv_block_sizes,
            attention_mask_fns=(
                (
                    common.LocalCausalMask(
                        max_past_horizon=12, max_future_horizon=2
                    ),
                ),
                (),
            ),
            attention_logits_soft_cap=20.0,
            per_dim_scale=scale_arr,
            query_scale=None,
            precision=jax.lax.Precision.HIGHEST,
            compute_dtype=None,
        )

      return fn

    # Many key blocks: ceil(64/4) + ceil(33/3) = 16 + 11 = 27 key blocks.
    out_many, vjp_many = jax.vjp(
        make_fn((4, 3)),
        queries,
        k1,
        v1,
        k2,
        v2,
        per_dim_scale,
    )
    # Single block per bundle (no key scan): 1 + 1 = 2 key blocks.
    out_few, vjp_few = jax.vjp(
        make_fn((64, 64)),
        queries,
        k1,
        v1,
        k2,
        v2,
        per_dim_scale,
    )
    self.assertAllClose(out_many, out_few, atol=1e-5, rtol=1e-5)

    def residual_bytes(vjp_fn) -> int:
      arrays = [
          leaf
          for leaf in jax.tree.leaves(vjp_fn)
          if isinstance(leaf, jax.Array)
      ]
      return sum(a.size * a.dtype.itemsize for a in arrays)

    # Residual memory must be identical between N_k=27 and N_k=2, and bounded by
    # forwarded primals + O + L (no N_k factor).
    bytes_many = residual_bytes(vjp_many)
    bytes_few = residual_bytes(vjp_few)
    self.assertEqual(bytes_many, bytes_few)

    primals_bytes = sum(
        arr.size * arr.dtype.itemsize
        for arr in (queries, k1, v1, k2, v2, per_dim_scale, q_pos, k1_pos)
    )
    # Newly allocated attention residuals in custom_vjp are float32 O
    # [B, Q, nqpk, nk, H], float32 L [B, Q, nqpk, nk, 1], and bool has_valid
    # [B, Q, nqpk, nk, 1] (4,736 bytes total; queries are not duplicated even
    # when per_dim_scale is set).
    o_l_valid_bytes = (
        batch * q_time * num_query_heads * (units_per_head * 4 + 4 + 1)
    )
    # Without custom_vjp, N_k=27 inner scan steps would add
    # 27 * B * Q * N * (H + 2) * 4 = 138,240 bytes of scan carry residuals;
    # verify non-primal residuals match (O, L, has_valid) within scalar slack.
    self.assertLessEqual(bytes_many - primals_bytes, o_l_valid_bytes + 64)

    cotangent = jax.random.normal(jax.random.PRNGKey(202), out_many.shape)
    grads_many = vjp_many(cotangent)
    grads_few = vjp_few(cotangent)
    for g_many, g_few in zip(grads_many, grads_few, strict=True):
      self.assertAllClose(g_many, g_few, atol=1e-5, rtol=1e-5)

    # Verify the traced forward+backward jaxpr contains 2 outer scans per bundle
    # (1 forward + 1 backward), not 3 from forward-replay rematerialization.
    grad_jaxpr = jax.make_jaxpr(
        jax.value_and_grad(
            lambda q, k1_a, v1_a, k2_a, v2_a, s: jnp.sum(
                make_fn((4, 3))(q, k1_a, v1_a, k2_a, v2_a, s) * cotangent
            ),
            argnums=(0, 1, 2, 3, 4, 5),
        )
    )(queries, k1, v1, k2, v2, per_dim_scale)
    top_level_scans = [
        eqn for eqn in grad_jaxpr.jaxpr.eqns if eqn.primitive.name == 'scan'
    ]
    self.assertLen(top_level_scans, 4)

  @parameterized.product(
      block_config=(
          (None, None),
          (5, None),
          (None, (4, 3)),
          (5, (4, 3)),
      ),
      num_kv_heads=(1, 2, 4),
      attention_logits_soft_cap=(None, 15.0),
      compute_dtype=(None, jnp.bfloat16),
  )
  def test_custom_vjp_gradients_and_zero_fully_masked(
      self,
      block_config: tuple[int | None, tuple[int, int] | None],
      num_kv_heads: int,
      attention_logits_soft_cap: float | None,
      compute_dtype: types.DType | None,
  ):
    query_block_size, kv_block_sizes = block_config
    batch, q_time, k1_time, k2_time = 2, 9, 11, 7
    num_query_heads, units_per_head = 4, 6
    rngs = jax.random.split(jax.random.PRNGKey(303), 9)

    queries = jax.random.normal(
        rngs[0], (batch, q_time, num_query_heads, units_per_head)
    )
    k1 = jax.random.normal(
        rngs[1], (batch, k1_time, num_kv_heads, units_per_head)
    )
    v1 = jax.random.normal(
        rngs[2], (batch, k1_time, num_kv_heads, units_per_head)
    )
    k2 = jax.random.normal(
        rngs[3], (batch, k2_time, num_kv_heads, units_per_head)
    )
    v2 = jax.random.normal(
        rngs[4], (batch, k2_time, num_kv_heads, units_per_head)
    )
    per_dim_scale = jax.random.normal(rngs[5], (units_per_head,))
    cotangent = jax.random.normal(
        rngs[6], (batch, q_time, num_query_heads, units_per_head)
    )

    mask1 = jax.random.uniform(rngs[7], (batch, k1_time)) > 0.3
    mask2 = jax.random.uniform(rngs[8], (batch, k2_time)) > 0.3
    # Put NaNs at masked key positions (both keys and values) and on the
    # fully-masked query row (both queries and upstream cotangent) to verify no
    # 0 * NaN leaks into forward outputs or VJP gradients.
    k1_corrupted = jnp.where(mask1[:, :, jnp.newaxis, jnp.newaxis], k1, jnp.nan)
    v1_corrupted = jnp.where(mask1[:, :, jnp.newaxis, jnp.newaxis], v1, jnp.nan)
    queries_corrupted = queries.at[0, 4].set(jnp.nan)
    cotangent_corrupted = cotangent.at[0, 4].set(jnp.nan)
    # Make query timestep 4 in batch 0 have zero valid keys across ALL bundles
    # (via segment ID 99 in bundle 1 and all-False mask2 for batch 0).
    mask2 = mask2.at[0, :].set(False)
    q_pos = jnp.broadcast_to(
        jnp.arange(q_time, dtype=jnp.int32)[jnp.newaxis, :], (batch, q_time)
    )
    k1_pos = jnp.broadcast_to(
        jnp.arange(k1_time, dtype=jnp.int32)[jnp.newaxis, :], (batch, k1_time)
    )
    q_seg = (q_pos // 5).astype(jnp.int32).at[0, 4].set(99)
    k1_seg = (k1_pos // 5).astype(jnp.int32)

    causal_fn = common.LocalCausalMask(max_past_horizon=3, max_future_horizon=1)
    seg_fn = common.SegmentMask()

    def flash_fn(q, k1_a, v1_a, k2_a, v2_a, scale_a):
      return common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(
              queries=q, segment_ids=q_seg, position=q_pos, mask=None
          ),
          query_block_size=query_block_size,
          kv_bundles=(
              common.KVBundle(
                  keys=k1_a,
                  values=v1_a,
                  segment_ids=k1_seg,
                  position=k1_pos,
                  mask=mask1,
              ),
              common.KVBundle(
                  keys=k2_a,
                  values=v2_a,
                  segment_ids=None,
                  position=None,
                  mask=mask2,
              ),
          ),
          kv_block_sizes=kv_block_sizes,
          attention_mask_fns=((seg_fn, causal_fn), ()),
          attention_logits_soft_cap=attention_logits_soft_cap,
          per_dim_scale=scale_a,
          query_scale=0.8,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=compute_dtype,
          experimental_accumulate_logits_in_float32=(
              compute_dtype == jnp.bfloat16
          ),
      )

    q_ref = common.QBundle(
        queries=queries, segment_ids=q_seg, position=q_pos, mask=None
    )
    kv1_ref = common.KVBundle(
        keys=k1,
        values=v1,
        segment_ids=k1_seg,
        position=k1_pos,
        mask=mask1,
    )
    m_seg = seg_fn(q_ref, kv1_ref)
    m_causal = causal_fn(q_ref, kv1_ref)
    assert m_seg is not None and m_causal is not None
    valid1 = (mask1[:, jnp.newaxis, :] & m_seg & m_causal)[:, jnp.newaxis, :, :]
    valid2 = mask2[:, jnp.newaxis, jnp.newaxis, :]
    nqpk = num_query_heads // num_kv_heads

    def tile_kv(tensor: jax.Array) -> jax.Array:
      return jnp.tile(tensor, (1, 1, nqpk, 1))

    q_row_valid = (
        jnp.ones((batch, q_time, 1, 1), dtype=jnp.bool_).at[0, 4].set(False)
    )

    def ref_loss(q, k1_a, v1_a, k2_a, v2_a, scale_a):
      q_clean = jnp.where(q_row_valid, q, 0.0)
      k1_clean = jnp.where(mask1[:, :, jnp.newaxis, jnp.newaxis], k1_a, 0.0)
      v1_clean = jnp.where(mask1[:, :, jnp.newaxis, jnp.newaxis], v1_a, 0.0)
      v2_clean = jnp.where(mask2[:, :, jnp.newaxis, jnp.newaxis], v2_a, 0.0)
      out, _ = common.multi_key_value_dot_product_attention(
          queries=q_clean,
          kv_buffers=(
              (tile_kv(k1_clean), tile_kv(v1_clean), valid1),
              (tile_kv(k2_a), tile_kv(v2_clean), valid2),
          ),
          logit_bias=None,
          attention_logits_soft_cap=attention_logits_soft_cap,
          attention_probabilities_dropout=None,
          per_dim_scale=scale_a,
          per_dim_key_scale=None,
          query_scale=0.8,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=True,
          compute_dtype=compute_dtype,
          experimental_accumulate_logits_in_float32=(
              compute_dtype == jnp.bfloat16
          ),
      )
      cot_clean = jnp.where(
          q_row_valid, cotangent.astype(out.dtype).astype(jnp.float32), 0.0
      )
      return jnp.sum(out.astype(jnp.float32) * cot_clean), out

    actual, flash_vjp = jax.vjp(
        flash_fn,
        queries_corrupted,
        k1_corrupted,
        v1_corrupted,
        k2,
        v2,
        per_dim_scale,
    )
    actual_grads = flash_vjp(cotangent_corrupted.astype(actual.dtype))
    (_, expected), expected_grads = jax.value_and_grad(
        ref_loss, argnums=(0, 1, 2, 3, 4, 5), has_aux=True
    )(
        queries_corrupted,
        k1_corrupted,
        v1_corrupted,
        k2,
        v2,
        per_dim_scale,
    )

    # Fully-masked query row (batch=0, q=4) must output exact zeros and finite
    # zero query gradients.
    self.assertAllEqual(actual[0, 4], jnp.zeros_like(actual[0, 4]))
    self.assertAllEqual(
        actual_grads[0][0, 4], jnp.zeros_like(actual_grads[0][0, 4])
    )
    for g in actual_grads:
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

    out_tol = 1e-5 if compute_dtype is None else 2e-2
    grad_tol = 1e-5 if compute_dtype is None else 5e-2
    self.assertAllClose(actual, expected, atol=out_tol, rtol=out_tol)
    for actual_g, expected_g in zip(actual_grads, expected_grads, strict=True):
      self.assertAllClose(actual_g, expected_g, atol=grad_tol, rtol=grad_tol)

  def test_custom_vjp_empty_queries_and_empty_key_bundle(self):
    batch, num_heads, num_kv_heads, units_per_head = 2, 4, 2, 6
    q_empty = jnp.zeros((batch, 0, num_heads, units_per_head))
    k_nonempty = jnp.ones((batch, 5, num_kv_heads, units_per_head))
    v_nonempty = jnp.ones((batch, 5, num_kv_heads, units_per_head))

    def empty_q_loss(q, k, v):
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(q, None, None, None),
          query_block_size=4,
          kv_bundles=(common.KVBundle(k, v, None, None, None),),
          kv_block_sizes=3,
          attention_mask_fns=(),
          attention_logits_soft_cap=None,
          per_dim_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
      )
      return jnp.sum(out), out

    (_, out_empty), (dq_e, dk_e, dv_e) = jax.value_and_grad(
        empty_q_loss, argnums=(0, 1, 2), has_aux=True
    )(q_empty, k_nonempty, v_nonempty)
    self.assertEqual(out_empty.shape, (batch, 0, num_heads, units_per_head))
    self.assertEqual(dq_e.shape, q_empty.shape)
    self.assertAllEqual(dk_e, jnp.zeros_like(k_nonempty))
    self.assertAllEqual(dv_e, jnp.zeros_like(v_nonempty))

    # Non-empty queries with one empty KVBundle (k_time=0) and one populated
    # KVBundle with mask=None and k_time % key_block_size != 0 (k_pad > 0).
    rngs = jax.random.split(jax.random.PRNGKey(404), 4)
    q = jax.random.normal(rngs[0], (batch, 6, num_heads, units_per_head))
    k_empty = jnp.zeros((batch, 0, num_kv_heads, units_per_head))
    v_empty = jnp.zeros((batch, 0, num_kv_heads, units_per_head))
    k_pop = jax.random.normal(rngs[1], (batch, 7, num_kv_heads, units_per_head))
    v_pop = jax.random.normal(rngs[2], (batch, 7, num_kv_heads, units_per_head))
    cot = jax.random.normal(rngs[3], (batch, 6, num_heads, units_per_head))

    # Compare kv_block_sizes=(3, 4) (k_pad=1 with mask=None) vs (None, None).
    def empty_loss_fn(
        queries_arg,
        keys_empty,
        values_empty,
        keys_pop,
        values_pop,
        *,
        query_block_size,
        kv_block_sizes,
    ):
      return jnp.sum(
          common.multi_key_value_dot_product_flash_attention(
              queries=common.QBundle(queries_arg, None, None, None),
              query_block_size=query_block_size,
              kv_bundles=(
                  common.KVBundle(keys_empty, values_empty, None, None, None),
                  common.KVBundle(keys_pop, values_pop, None, None, None),
              ),
              kv_block_sizes=kv_block_sizes,
              attention_mask_fns=(),
              attention_logits_soft_cap=10.0,
              per_dim_scale=None,
              query_scale=None,
              precision=jax.lax.Precision.HIGHEST,
              compute_dtype=None,
          )
          * cot
      )

    val_blk, g_blk = jax.value_and_grad(
        lambda *args: empty_loss_fn(
            *args, query_block_size=4, kv_block_sizes=(3, 4)
        ),
        argnums=(0, 1, 2, 3, 4),
    )(q, k_empty, v_empty, k_pop, v_pop)
    val_unblk, g_unblk = jax.value_and_grad(
        lambda *args: empty_loss_fn(
            *args, query_block_size=None, kv_block_sizes=None
        ),
        argnums=(0, 1, 2, 3, 4),
    )(q, k_empty, v_empty, k_pop, v_pop)
    self.assertAllClose(val_blk, val_unblk, atol=1e-5, rtol=1e-5)
    self.assertEqual(g_blk[1].shape, k_empty.shape)
    self.assertEqual(g_blk[2].shape, v_empty.shape)
    for gb, gu in zip(g_blk, g_unblk, strict=True):
      self.assertAllClose(gb, gu, atol=1e-5, rtol=1e-5)

  def test_custom_vjp_jit_and_vmap(self):
    vmap_size, batch, seq_len = 3, 2, 11
    num_heads, num_kv_heads, units_per_head = 4, 2, 5
    max_past = 3
    rngs = jax.random.split(jax.random.PRNGKey(505), 5)
    q_batch = jax.random.normal(
        rngs[0], (vmap_size, batch, seq_len, num_heads, units_per_head)
    )
    k_batch = jax.random.normal(
        rngs[1], (vmap_size, batch, seq_len, num_kv_heads, units_per_head)
    )
    v_batch = jax.random.normal(
        rngs[2], (vmap_size, batch, seq_len, num_kv_heads, units_per_head)
    )
    cot_batch = jax.random.normal(
        rngs[3], (vmap_size, batch, seq_len, num_heads, units_per_head)
    )
    seg_batch = jax.random.randint(rngs[4], (vmap_size, batch, seq_len), 0, 2)
    pos = jnp.broadcast_to(
        jnp.arange(seq_len, dtype=jnp.int32)[jnp.newaxis, :], (batch, seq_len)
    )

    nqpk = num_heads // num_kv_heads

    def tile_kv(tensor: jax.Array) -> jax.Array:
      return jnp.tile(tensor, (1, 1, nqpk, 1))

    mask_fns = (
        common.LocalCausalMask(max_past_horizon=max_past, max_future_horizon=0),
        common.SegmentMask(),
    )

    def ref_single(q, k, v, cot, seg):
      dist = pos[:, :, jnp.newaxis] - pos[:, jnp.newaxis, :]
      same_seg = seg[:, :, jnp.newaxis] == seg[:, jnp.newaxis, :]
      mask = ((dist >= 0) & (dist <= max_past) & same_seg)[:, jnp.newaxis, :, :]
      out, _ = common.multi_key_value_dot_product_attention(
          queries=q,
          kv_buffers=((tile_kv(k), tile_kv(v), mask),),
          logit_bias=None,
          attention_logits_soft_cap=12.0,
          attention_probabilities_dropout=None,
          per_dim_scale=None,
          per_dim_key_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=True,
          compute_dtype=None,
      )
      return jnp.sum(out * cot), out

    expected_outs = []
    expected_grads = []
    for idx in range(vmap_size):
      (_, e_out), e_grad = jax.value_and_grad(
          ref_single, argnums=(0, 1, 2), has_aux=True
      )(
          q_batch[idx],
          k_batch[idx],
          v_batch[idx],
          cot_batch[idx],
          seg_batch[idx],
      )
      expected_outs.append(e_out)
      expected_grads.append(e_grad)
    expected_out_arr = jnp.stack(expected_outs, axis=0)
    expected_grad_arrs = tuple(
        jnp.stack([g[i] for g in expected_grads], axis=0) for i in range(3)
    )

    def flash_loss(q, k, v, cot, seg):
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(q, seg, pos, None),
          query_block_size=4,
          kv_bundles=(common.KVBundle(k, v, seg, pos, None),),
          kv_block_sizes=3,
          attention_mask_fns=mask_fns,
          attention_logits_soft_cap=12.0,
          per_dim_scale=None,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
      )
      return jnp.sum(out * cot), out

    (_, actual_out), actual_grads = jax.jit(
        jax.vmap(
            jax.value_and_grad(flash_loss, argnums=(0, 1, 2), has_aux=True)
        )
    )(q_batch, k_batch, v_batch, cot_batch, seg_batch)
    self.assertAllClose(actual_out, expected_out_arr, atol=1e-5, rtol=1e-5)
    for actual_g, expected_g in zip(
        actual_grads, expected_grad_arrs, strict=True
    ):
      self.assertAllClose(actual_g, expected_g, atol=1e-5, rtol=1e-5)

    grad_of_jit_grads = jax.grad(
        jax.jit(lambda q, k, v, seg: flash_loss(q, k, v, cot_batch[0], seg)[0]),
        argnums=(0, 1, 2),
    )(q_batch[0], k_batch[0], v_batch[0], seg_batch[0])
    for actual_g, expected_g in zip(
        grad_of_jit_grads, expected_grads[0], strict=True
    ):
      self.assertAllClose(actual_g, expected_g, atol=1e-5, rtol=1e-5)

    # Also verify grad wrapping vmap (exercising BatchTrace.process_custom_vjp),
    # outer jax.checkpoint, and genuine second-order jax.grad(jax.grad(...)).
    def batched_loss(q_b, k_b, v_b):
      losses, outs = jax.vmap(flash_loss)(q_b, k_b, v_b, cot_batch, seg_batch)
      return jnp.sum(losses), outs

    (_, vmap_in_grad_out), vmap_in_grad_grads = jax.jit(
        jax.value_and_grad(batched_loss, argnums=(0, 1, 2), has_aux=True)
    )(q_batch, k_batch, v_batch)
    self.assertAllClose(vmap_in_grad_out, expected_out_arr, atol=1e-5)
    for actual_g, expected_g in zip(
        vmap_in_grad_grads, expected_grad_arrs, strict=True
    ):
      self.assertAllClose(actual_g, expected_g, atol=1e-5, rtol=1e-5)

    ckpt_grads = jax.jit(
        jax.grad(
            jax.checkpoint(
                lambda q, k, v: flash_loss(q, k, v, cot_batch[0], seg_batch[0])[
                    0
                ]
            ),
            argnums=(0, 1, 2),
        )
    )(q_batch[0], k_batch[0], v_batch[0])
    for actual_g, expected_g in zip(ckpt_grads, expected_grads[0], strict=True):
      self.assertAllClose(actual_g, expected_g, atol=1e-5, rtol=1e-5)

    def second_order_scalar(fn):
      def inner(q, k, v):
        dq, dk, dv = jax.grad(fn, argnums=(0, 1, 2))(q, k, v)
        return jnp.sum(dq * dq) + jnp.sum(dk * dk) + jnp.sum(dv * dv)

      return jax.grad(inner, argnums=(0, 1, 2))(
          q_batch[0], k_batch[0], v_batch[0]
      )

    hvp_actual = second_order_scalar(
        lambda q, k, v: flash_loss(q, k, v, cot_batch[0], seg_batch[0])[0]
    )
    hvp_expected = second_order_scalar(
        lambda q, k, v: ref_single(q, k, v, cot_batch[0], seg_batch[0])[0]
    )
    for actual_h, expected_h in zip(hvp_actual, hvp_expected, strict=True):
      self.assertAllClose(actual_h, expected_h, atol=1e-4, rtol=1e-4)

  def test_custom_vjp_mixed_dtypes_and_padded_nan_queries(self):
    # Padded NaN query row (where valid keys exist, masked downstream on
    # output), float32-overflowing values in another segment sharing the same
    # key block (mask=None), heterogeneous Q/K (bfloat16) vs V (float32)
    # dtypes, and decoupled bfloat16 without fp32 logit accumulation.
    batch, seq_len = 1, 7
    num_heads, num_kv_heads, units_per_head = 4, 2, 4
    rngs = jax.random.split(jax.random.PRNGKey(606), 5)
    q_bf16 = (
        jax.random.normal(rngs[0], (batch, seq_len, num_heads, units_per_head))
        .astype(jnp.bfloat16)
        .at[0, 6]
        .set(jnp.nan)
    )
    k_bf16 = jax.random.normal(
        rngs[1], (batch, seq_len, num_kv_heads, units_per_head)
    ).astype(jnp.bfloat16)
    v_fp32 = (
        jax.random.normal(
            rngs[2], (batch, seq_len, num_kv_heads, units_per_head)
        )
        .at[0, 6]
        .set(1e38)
    )
    scale_fp32 = jax.random.normal(rngs[3], (units_per_head,))
    q_seg7 = jnp.array([[0, 0, 0, 1, 1, 1, 2]], dtype=jnp.int32)
    k_seg7 = jnp.array([[0, 0, 0, 1, 1, 1, 2]], dtype=jnp.int32)
    # Row 6 has valid key 6 in segment 2, but query 6 is NaN (simulating
    # unmasked Sequence padding) and value 6 is 1e38 (sharing key block 1 with
    # keys 4 & 5 so do * v overflows float32 to inf on inactive cross-segment
    # pairs).
    q_valid7 = jnp.array([[True, True, True, True, True, True, False]])[
        :, :, jnp.newaxis, jnp.newaxis
    ]
    cot7 = (
        jax.random.normal(rngs[4], (batch, seq_len, num_heads, units_per_head))
        * 100.0
    )

    def padded_nan_loss(q_in, k_in, v_in, s_in):
      out = common.multi_key_value_dot_product_flash_attention(
          queries=common.QBundle(q_in, q_seg7, None, None),
          query_block_size=4,
          kv_bundles=(common.KVBundle(k_in, v_in, k_seg7, None, None),),
          kv_block_sizes=4,
          attention_mask_fns=(common.SegmentMask(),),
          attention_logits_soft_cap=None,
          per_dim_scale=s_in,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          compute_dtype=None,
          experimental_accumulate_logits_in_float32=False,
      )
      return jnp.sum(jnp.where(q_valid7, out * cot7, 0.0)), out

    (_, out_nan), grads_nan = jax.value_and_grad(
        padded_nan_loss, argnums=(0, 1, 2, 3), has_aux=True
    )(q_bf16, k_bf16, v_fp32, scale_fp32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_nan[:, :6]))))
    self.assertEqual(grads_nan[0].dtype, jnp.bfloat16)
    self.assertEqual(grads_nan[1].dtype, jnp.bfloat16)
    self.assertEqual(grads_nan[2].dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads_nan[0]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads_nan[1][:, :6]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads_nan[2][:, :6]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads_nan[3]))))


class LocalDotProductAttentionHelperTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      query_scale=(None, 2.0), use_per_dim_scale=(False, True)
  )
  def test_query_scale(
      self, query_scale: float | jax.Array | None, use_per_dim_scale: bool
  ):
    batch, query_time, kv_time, num_heads, units_per_head = 1, 16, 16, 1, 1
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(42), 4)
    queries = jax.random.normal(
        k1, (batch, query_time, num_heads, units_per_head)
    )
    keys = jax.random.normal(k2, (batch, kv_time, num_heads, units_per_head))
    values = jax.random.normal(k3, (batch, kv_time, num_heads, units_per_head))
    keys_mask = jnp.ones((batch, kv_time), jnp.bool_)

    if query_scale is None:
      query_scale = 1 / jnp.sqrt(units_per_head)

    if use_per_dim_scale:
      per_dim_scale = jax.random.normal(k4, [units_per_head])
      queries_scaled = (
          queries * query_scale * 1.442695041 * jax.nn.softplus(per_dim_scale)
      )
    else:
      per_dim_scale = None
      queries_scaled = queries * query_scale

    max_past_horizon = 3
    max_future_horizon = 0
    block_size = 2
    context_size = block_size + max_past_horizon + max_future_horizon

    _, probabilities = common.local_dot_product_attention(
        queries,
        keys,
        keys_mask,
        values,
        block_size=block_size,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=None,
        per_dim_scale=per_dim_scale,
        per_dim_key_scale=None,
        query_scale=query_scale,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=False,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )

    keys_blocks = common._extract_block_context(
        keys,
        block_size=block_size,
        left_context=max_past_horizon,
        right_context=max_future_horizon,
    )

    # [B, T, N, H] -> [B, U, W, N, H]; (U = T/W).
    queries_blocks = common._convert_to_block(
        queries_scaled, block_size=block_size
    )

    valid_mask_blocked = common._extract_block_context(
        keys_mask,
        block_size=block_size,
        left_context=max_past_horizon,
        right_context=max_future_horizon,
        # Mask is False for invalid timesteps.
        padding_val=False,
    )
    # Reshape to [b, h=1, num_blocks, block_size=1, context_size].
    valid_mask_blocked = valid_mask_blocked[:, jnp.newaxis, :, jnp.newaxis, :]

    local_causal_valid_mask = utils.ones_matrix_band_part(
        block_size,
        context_size,
        num_upper=max_past_horizon + max_future_horizon,
        num_lower=0,
        out_dtype=jnp.bool_,
        out_shape=[1, 1, 1, block_size, context_size],
    )

    valid_mask_blocked = jnp.logical_and(
        valid_mask_blocked,
        local_causal_valid_mask,
    )

    logits = jnp.einsum(
        'BuwNH,BucNH->BNuwc',
        queries_blocks,
        keys_blocks,
    )

    logits = jnp.where(
        valid_mask_blocked,
        logits,
        common._INVALID_LOGIT_VALUE,
    )
    logits = logits.transpose((0, 2, 3, 1, 4)).reshape(
        (batch, -1, num_heads, context_size)
    )
    expected_probabilities = jax.nn.softmax(logits)
    self.assertAllClose(probabilities, expected_probabilities)

  def test_local_broadcast_dropout_across_queries(self):
    batch, time, num_heads, units_per_head = 1, 24, 2, 4
    block_size, max_past_horizon, max_future_horizon = 4, 16, 0
    queries = jnp.ones((batch, time, num_heads, units_per_head))
    keys = jnp.ones((batch, time, num_heads, units_per_head))
    values = jnp.ones((batch, time, num_heads, units_per_head))
    keys_mask = jnp.ones((batch, time), dtype=jnp.bool_)
    dropout = simple.Dropout.Config(rate=0.5, broadcast_dims=(2, 3)).make()
    bound_dropout = dropout.bind(
        {'params': {}}, rngs={'dropout': jax.random.PRNGKey(42)}
    )
    _, probabilities = common.local_dot_product_attention(
        queries,
        keys,
        keys_mask,
        values,
        block_size=block_size,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=functools.partial(
            bound_dropout.apply_dropout, training=True
        ),
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )
    # In block u=4 (queries 16..19) and block u=5 (queries 20..23), all 17
    # causal keys are valid, so pre-dropout weights are 1/17 on [w, w + 16].
    # Context slots [3..16] are shared by all w in [0..3], so broadcast across
    # both u and w must produce identical values on slots [3..16].
    for t in range(17, time):
      self.assertAllClose(
          probabilities[:, 16, :, 3:17], probabilities[:, t, :, 3:17]
      )
    self.assertNotAllClose(
        probabilities[:, 16, 0, 3:17], probabilities[:, 16, 1, 3:17]
    )

  def test_zero_fully_masked(self):
    batch, query_time, kv_time, num_heads, units_per_head = 1, 5, 5, 1, 1

    queries = jnp.ones((batch, query_time, num_heads, units_per_head))
    keys = jnp.ones((batch, kv_time, num_heads, units_per_head))
    values = jnp.ones((batch, kv_time, num_heads, units_per_head))

    keys_mask = jnp.asarray([[False, True, True, True, True]])

    context_vectors, _ = common.local_dot_product_attention(
        queries,
        keys,
        keys_mask,
        values,
        block_size=2,
        max_past_horizon=2,
        max_future_horizon=0,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=None,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )

    # Timestep 0 is fully masked since the first key timestep is masked and the
    # attention is causal.
    expected_context_vectors = jnp.asarray(
        [[[[0.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]]]]
    )

    self.assertAllEqual(context_vectors, expected_context_vectors)

  @parameterized.product(
      (
          {'attention_sinks': 'none', 'zero_fully_masked': False},
          {'attention_sinks': 'none', 'zero_fully_masked': True},
          {'attention_sinks': 'embeddings', 'zero_fully_masked': False},
          {'attention_sinks': 'scalars', 'zero_fully_masked': False},
      ),
      num_kv_heads=(1, 2, 4),
      attention_logits_soft_cap=(None, 5.0),
  )
  def test_grouped_query_attention(
      self,
      num_kv_heads: int,
      attention_sinks: str,
      zero_fully_masked: bool,
      attention_logits_soft_cap: float | None,
  ):
    batch, time, num_heads, units_per_head = 2, 11, 4, 5
    block_size, max_past_horizon, max_future_horizon = 3, 3, 2
    rngs = jax.random.split(jax.random.PRNGKey(42), 8)
    queries = jax.random.normal(
        rngs[0], (batch, time, num_heads, units_per_head)
    )
    keys = jax.random.normal(
        rngs[1], (batch, time, num_kv_heads, units_per_head)
    )
    values = jax.random.normal(
        rngs[2], (batch, time, num_kv_heads, units_per_head)
    )
    keys_mask = jax.random.uniform(rngs[3], (batch, time)) > 0.25
    if zero_fully_masked and attention_sinks == 'none':
      keys_mask = keys_mask.at[0, : max_future_horizon + 1].set(False)
    per_dim_scale = jax.random.normal(rngs[4], (units_per_head,))
    per_dim_key_scale = jax.random.normal(rngs[5], (units_per_head,))

    if attention_sinks == 'embeddings':
      num_sink_positions = 2
      sink_key_logits = jax.random.normal(
          rngs[6], (batch, num_heads, time, num_sink_positions)
      )
      sink_value_embeddings = jax.random.normal(
          rngs[7], (num_sink_positions, num_kv_heads, units_per_head)
      )
    elif attention_sinks == 'scalars':
      num_sink_positions = 1
      sink_key_logits = jax.random.normal(rngs[6], (batch, num_heads, time, 1))
      sink_value_embeddings = jnp.zeros(
          (1, num_kv_heads, units_per_head), dtype=jnp.float32
      )
    else:
      num_sink_positions = 0
      sink_key_logits = None
      sink_value_embeddings = None

    def loss_fn(q, k, v, sink_v):
      ctx, probs = common.local_dot_product_attention(
          q,
          k,
          keys_mask,
          v,
          block_size=block_size,
          max_past_horizon=max_past_horizon,
          max_future_horizon=max_future_horizon,
          attention_logits_soft_cap=attention_logits_soft_cap,
          attention_probabilities_dropout=None,
          per_dim_scale=per_dim_scale,
          per_dim_key_scale=per_dim_key_scale,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=zero_fully_masked,
          compute_dtype=None,
          num_sink_positions=num_sink_positions,
          sink_key_logits=sink_key_logits,
          sink_value_embeddings=sink_v,
      )
      return jnp.sum(ctx), (ctx, probs)

    repeats = num_heads // num_kv_heads

    def tiled_loss_fn(q, k, v, sink_v):
      tiled_k = jnp.repeat(k, repeats, axis=2)
      tiled_v = jnp.repeat(v, repeats, axis=2)
      tiled_sink_v = (
          None if sink_v is None else jnp.repeat(sink_v, repeats, axis=1)
      )
      return loss_fn(q, tiled_k, tiled_v, tiled_sink_v)

    grad_argnums = (0, 1, 2) if sink_value_embeddings is None else (0, 1, 2, 3)
    (_, (context_gqa, probs_gqa)), grads_gqa = jax.value_and_grad(
        loss_fn, argnums=grad_argnums, has_aux=True
    )(queries, keys, values, sink_value_embeddings)
    (_, (context_mha, probs_mha)), grads_mha = jax.value_and_grad(
        tiled_loss_fn, argnums=grad_argnums, has_aux=True
    )(queries, keys, values, sink_value_embeddings)

    self.assertAllClose(context_gqa, context_mha, atol=1e-5, rtol=1e-5)
    self.assertAllClose(probs_gqa, probs_mha, atol=1e-5, rtol=1e-5)
    for g_actual, g_expected in zip(grads_gqa, grads_mha, strict=True):
      self.assertAllClose(g_actual, g_expected, atol=1e-5, rtol=1e-5)

    visibility_mask = common.self_attention_layer_visibility_mask(
        max_past_horizon, max_future_horizon, time
    )
    assert visibility_mask is not None
    full_valid_mask = jnp.logical_and(
        keys_mask[:, jnp.newaxis, jnp.newaxis, :], visibility_mask
    )
    context_global, _ = common.dot_product_attention(
        queries,
        keys,
        values,
        full_valid_mask,
        logit_bias=None,
        attention_logits_soft_cap=attention_logits_soft_cap,
        attention_probabilities_dropout=None,
        per_dim_scale=per_dim_scale,
        per_dim_key_scale=per_dim_key_scale,
        query_scale=None,
        precision=jax.lax.Precision.HIGHEST,
        get_logits_fn=None,
        zero_fully_masked=zero_fully_masked,
        compute_dtype=None,
        num_sink_positions=num_sink_positions,
        sink_key_logits=sink_key_logits,
        sink_value_embeddings=sink_value_embeddings,
    )
    self.assertAllClose(context_gqa, context_global, atol=1e-5, rtol=1e-5)

  def test_grouped_query_attention_errors(self):
    batch, time, units_per_head = 1, 6, 4
    queries = jnp.ones((batch, time, 4, units_per_head))
    bad_keys = jnp.ones((batch, time, 3, units_per_head))
    keys_mask = jnp.ones((batch, time), dtype=jnp.bool_)
    with self.assertRaisesRegex(ValueError, 'divisible'):
      common.local_dot_product_attention(
          queries,
          bad_keys,
          keys_mask,
          bad_keys,
          block_size=2,
          max_past_horizon=2,
          max_future_horizon=0,
          attention_logits_soft_cap=None,
          attention_probabilities_dropout=None,
          per_dim_scale=None,
          per_dim_key_scale=None,
          query_scale=None,
          precision=None,
          get_logits_fn=None,
          zero_fully_masked=False,
          compute_dtype=None,
          num_sink_positions=0,
          sink_key_logits=None,
          sink_value_embeddings=None,
      )

    gqa_keys = jnp.ones((batch, time, 2, units_per_head))
    with self.assertRaisesRegex(NotImplementedError, 'get_logits_fn'):
      common.local_dot_product_attention(
          queries,
          gqa_keys,
          keys_mask,
          gqa_keys,
          block_size=2,
          max_past_horizon=2,
          max_future_horizon=0,
          attention_logits_soft_cap=None,
          attention_probabilities_dropout=None,
          per_dim_scale=None,
          per_dim_key_scale=None,
          query_scale=None,
          precision=None,
          get_logits_fn=lambda q, k, p: jnp.zeros((1, 4, 3, 2, 4)),
          zero_fully_masked=False,
          compute_dtype=None,
          num_sink_positions=0,
          sink_key_logits=None,
          sink_value_embeddings=None,
      )

  def test_zero_fully_masked_with_sinks_raises(self):
    batch, time, num_heads, units_per_head, num_sinks = 2, 5, 2, 4, 1
    queries = jnp.ones((batch, time, num_heads, units_per_head))
    keys_mask = jnp.ones((batch, time), dtype=jnp.bool_)
    sink_key_logits = jnp.zeros((batch, num_heads, time, num_sinks))
    sink_value_embeddings = jnp.zeros((num_sinks, num_heads, units_per_head))
    with self.assertRaisesRegex(
        ValueError, 'zero_fully_masked and sink_key_logits are incompatible.'
    ):
      common.local_dot_product_attention(
          queries,
          queries,
          keys_mask,
          queries,
          block_size=2,
          max_past_horizon=2,
          max_future_horizon=0,
          attention_logits_soft_cap=None,
          attention_probabilities_dropout=None,
          per_dim_scale=None,
          per_dim_key_scale=None,
          query_scale=None,
          precision=None,
          get_logits_fn=None,
          zero_fully_masked=True,
          compute_dtype=None,
          num_sink_positions=num_sinks,
          sink_key_logits=sink_key_logits,
          sink_value_embeddings=sink_value_embeddings,
      )

  @parameterized.parameters(
      (1, 3, 0, False),
      (2, 3, 2, False),
      (4, 2, 3, True),
      (5, 3, 0, True),
  )
  def test_matches_dot_product_attention_forward_and_gradients(
      self,
      block_size: int,
      max_past_horizon: int,
      max_future_horizon: int,
      use_sinks: bool,
  ):
    batch, time, num_heads, units_per_head = 2, 11, 3, 4
    num_sinks = 2 if use_sinks else 0
    k1, k2, k3, k4, k5, k6, k7, k8, k9 = jax.random.split(
        jax.random.PRNGKey(17), 9
    )
    queries = jax.random.normal(k1, (batch, time, num_heads, units_per_head))
    keys = jax.random.normal(k2, (batch, time, num_heads, units_per_head))
    values = jax.random.normal(k3, (batch, time, num_heads, units_per_head))
    keys_mask = jax.random.uniform(k4, (batch, time)) > 0.3
    per_dim_scale = jax.random.normal(k5, (units_per_head,))
    per_dim_key_scale = jax.random.normal(k6, (units_per_head,))
    cotangent = jax.random.normal(k7, (batch, time, num_heads, units_per_head))
    sink_key_logits = (
        jax.random.normal(k8, (batch, num_heads, time, num_sinks))
        if use_sinks
        else None
    )
    sink_value_embeddings = (
        jax.random.normal(k9, (num_sinks, num_heads, units_per_head))
        if use_sinks
        else None
    )

    visibility_mask = common.self_attention_layer_visibility_mask(
        max_past_horizon, max_future_horizon, time
    )
    valid_mask = keys_mask[:, jnp.newaxis, jnp.newaxis, :]
    if visibility_mask is not None:
      valid_mask = jnp.logical_and(visibility_mask, valid_mask)

    def ref_loss(q, k, v, q_scale, k_scale, s_logits, s_values):
      ctx, _ = common.dot_product_attention(
          queries=q,
          keys=k,
          values=v,
          logit_visibility_mask=valid_mask,
          logit_bias=None,
          attention_logits_soft_cap=30.0,
          attention_probabilities_dropout=None,
          per_dim_scale=q_scale,
          per_dim_key_scale=k_scale,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=not use_sinks,
          compute_dtype=None,
          num_sink_positions=num_sinks,
          sink_key_logits=s_logits,
          sink_value_embeddings=s_values,
      )
      return jnp.sum(ctx * cotangent), ctx

    def local_loss(q, k, v, q_scale, k_scale, s_logits, s_values):
      ctx, _ = common.local_dot_product_attention(
          queries=q,
          keys=k,
          keys_mask=keys_mask,
          values=v,
          block_size=block_size,
          max_past_horizon=max_past_horizon,
          max_future_horizon=max_future_horizon,
          attention_logits_soft_cap=30.0,
          attention_probabilities_dropout=None,
          per_dim_scale=q_scale,
          per_dim_key_scale=k_scale,
          query_scale=None,
          precision=jax.lax.Precision.HIGHEST,
          get_logits_fn=None,
          zero_fully_masked=not use_sinks,
          compute_dtype=None,
          num_sink_positions=num_sinks,
          sink_key_logits=s_logits,
          sink_value_embeddings=s_values,
      )
      return jnp.sum(ctx * cotangent), ctx

    argnums = (0, 1, 2, 3, 4, 5, 6) if use_sinks else (0, 1, 2, 3, 4)
    (_, expected_ctx), expected_grads = jax.value_and_grad(
        ref_loss, argnums=argnums, has_aux=True
    )(
        queries,
        keys,
        values,
        per_dim_scale,
        per_dim_key_scale,
        sink_key_logits,
        sink_value_embeddings,
    )
    (_, actual_ctx), actual_grads = jax.value_and_grad(
        local_loss, argnums=argnums, has_aux=True
    )(
        queries,
        keys,
        values,
        per_dim_scale,
        per_dim_key_scale,
        sink_key_logits,
        sink_value_embeddings,
    )

    self.assertAllClose(actual_ctx, expected_ctx, atol=1e-6, rtol=1e-6)
    for actual_grad, expected_grad in zip(
        actual_grads, expected_grads, strict=True
    ):
      self.assertAllClose(actual_grad, expected_grad, atol=1e-5, rtol=1e-5)

  @parameterized.named_parameters(('mha', 4), ('gqa', 2))
  def test_local_attention_probabilities_dropout_callable(
      self, num_kv_heads: int
  ):
    queries = jnp.zeros((1, 4, 4, 2), dtype=jnp.float32)
    keys = jnp.ones((1, 4, num_kv_heads, 2), dtype=jnp.float32)
    keys_mask = jnp.ones((1, 4), dtype=jnp.bool_)
    base_values = jnp.array(
        [[1.0, 0.0], [2.0, 0.0], [0.0, 4.0], [8.0, 0.0]], dtype=jnp.float32
    )
    values = jnp.broadcast_to(
        base_values[jnp.newaxis, :, jnp.newaxis, :],
        (1, 4, num_kv_heads, 2),
    )
    keep_scale = jnp.array([2.0, 0.0, 2.0], dtype=jnp.float32)
    seen_shapes: list[tuple[int, ...]] = []

    def apply_dropout(probs: jax.Array) -> jax.Array:
      seen_shapes.append(probs.shape)
      return probs * keep_scale

    ctx, probs = common.local_dot_product_attention(
        queries,
        keys,
        keys_mask,
        values,
        block_size=2,
        max_past_horizon=1,
        max_future_horizon=0,
        attention_logits_soft_cap=None,
        attention_probabilities_dropout=apply_dropout,
        per_dim_scale=None,
        per_dim_key_scale=None,
        query_scale=None,
        precision=None,
        get_logits_fn=None,
        zero_fully_masked=True,
        compute_dtype=None,
        num_sink_positions=0,
        sink_key_logits=None,
        sink_value_embeddings=None,
    )
    self.assertEqual(seen_shapes, [(1, 4, 2, 2, 3)])
    # In query block 1 (queries t=2, 3), extracted context is [t=1, 2, 3]:
    # t=2 attends to [t=1, t=2] -> [0.5, 0.5, 0.0] * [2, 0, 2] = [1, 0, 0];
    # t=3 attends to [t=2, t=3] -> [0.0, 0.5, 0.5] * [2, 0, 2] = [0, 0, 1].
    self.assertAllClose(
        probs[:, 2],
        jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32), (1, 4, 3)
        ),
    )
    self.assertAllClose(
        probs[:, 3],
        jnp.broadcast_to(
            jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), (1, 4, 3)
        ),
    )
    self.assertAllClose(
        ctx[:, 2],
        jnp.broadcast_to(jnp.array([2.0, 0.0], dtype=jnp.float32), (1, 4, 2)),
    )
    self.assertAllClose(
        ctx[:, 3],
        jnp.broadcast_to(jnp.array([8.0, 0.0], dtype=jnp.float32), (1, 4, 2)),
    )

  def test_mask_dataclass_reprs(self):
    self.assertEqual(repr(common.SegmentMask()), 'SegmentMask()')
    self.assertEqual(
        repr(common.LocalCausalMask(max_past_horizon=4, max_future_horizon=0)),
        'LocalCausalMask(max_past_horizon=4, max_future_horizon=0)',
    )
    self.assertEqual(
        repr(
            common.BlockwiseLocalCausalMask(
                block_size=8,
                max_past_horizon_blocks=2,
                max_future_horizon_blocks=None,
            )
        ),
        'BlockwiseLocalCausalMask('
        'block_size=8, max_past_horizon_blocks=2,'
        ' max_future_horizon_blocks=None)',
    )


class KVCacheStateTest(test_utils.SequenceLayerTest):

  def test_not_publicly_exported(self):
    self.assertNotIn('KVCacheState', dir(sl))
    self.assertNotIn('KVCacheState', attention.__all__)
    self.assertFalse(hasattr(sl, 'KVCacheState'))
    self.assertFalse(hasattr(attention, 'KVCacheState'))

  @parameterized.product(
      capacity=(0, 3),
      dtype=(jnp.bfloat16, jnp.float32),
      track_metadata=(False, True),
  )
  def test_concat_and_slice_updates(
      self,
      capacity: int,
      dtype: types.DType,
      track_metadata: bool,
  ):
    batch_size, num_kv_heads, units_per_head = 2, 2, 4
    initial_cache = common.KVCacheState.zeros(
        batch_size,
        capacity,
        num_kv_heads,
        units_per_head,
        dtype,
        use_ringbuffer=False,
        track_position=track_metadata,
        track_segment_ids=track_metadata,
    )
    self.assertEqual(initial_cache.capacity, capacity)
    self.assertEqual(initial_cache.keys.dtype, dtype)
    self.assertEqual(initial_cache.values.dtype, dtype)
    self.assertFalse(initial_cache.use_ringbuffer)
    self.assertFalse(initial_cache.allow_multi_step_ringbuffer)
    self.assertIsNone(initial_cache.cache_index)

    cache = initial_cache
    history_keys = [initial_cache.keys]
    history_values = [initial_cache.values]
    history_mask = [initial_cache.mask]
    history_positions = [initial_cache.position] if track_metadata else []
    history_segments = [initial_cache.segment_ids] if track_metadata else []

    batch_key_offset = (
        jnp.arange(batch_size, dtype=dtype)[
            :, jnp.newaxis, jnp.newaxis, jnp.newaxis
        ]
        * 32
    )
    channel_key_offset = (
        jnp.arange(num_kv_heads * units_per_head, dtype=dtype).reshape(
            1, 1, num_kv_heads, units_per_head
        )
        + 1
    )
    batch_position_offset = (
        jnp.arange(batch_size, dtype=jnp.int32)[:, jnp.newaxis] * 50
    )

    cursor = 0
    for step_idx, step_time in enumerate((1, 0, 2, 4)):
      step_arange = jnp.arange(cursor, cursor + step_time, dtype=dtype)[
          jnp.newaxis, :, jnp.newaxis, jnp.newaxis
      ]
      step_keys = batch_key_offset + step_arange + channel_key_offset
      step_values = -step_keys
      if step_idx == 2:
        # Exercise all-zero validity mask boundary step.
        step_mask = jnp.zeros((batch_size, step_time), dtype=jnp.bool_)
      else:
        step_mask = (
            (
                jnp.arange(batch_size)[:, jnp.newaxis]
                + jnp.arange(step_time)[jnp.newaxis, :]
                + step_idx
            )
            % 3
        ) != 0
      if track_metadata:
        step_position = (
            batch_position_offset
            + jnp.arange(cursor, cursor + step_time, dtype=jnp.int32)[
                jnp.newaxis, :
            ]
        )
        if step_idx == 0:
          # Exercise broadcastable [1, step_time] metadata normalization.
          step_segment_ids = jnp.full((1, step_time), step_idx, dtype=jnp.int32)
        else:
          step_segment_ids = (
              jnp.arange(batch_size, dtype=jnp.int32)[:, jnp.newaxis] * 10
              + jnp.arange(step_time, dtype=jnp.int32)[jnp.newaxis, :]
              + step_idx
          )
      else:
        step_position = None
        step_segment_ids = None
      cursor += step_time

      prepared = cache.prepare_step(
          step_keys,
          step_values,
          step_mask,
          position=step_position,
          segment_ids=step_segment_ids,
      )
      self.assertEqual(prepared.capacity, capacity + step_time)
      self.assertEqual(prepared.keys.dtype, dtype)
      self.assertEqual(prepared.values.dtype, dtype)
      cache = cache.finalize_step(
          prepared,
          step_keys,
          step_values,
          step_mask,
          position=step_position,
          segment_ids=step_segment_ids,
      )
      chex.assert_trees_all_equal_shapes_and_dtypes(cache, initial_cache)

      history_keys.append(step_keys)
      history_values.append(step_values)
      history_mask.append(step_mask)
      if track_metadata:
        self.assertIsNotNone(step_position)
        self.assertIsNotNone(step_segment_ids)
        history_positions.append(step_position)
        history_segments.append(
            jnp.broadcast_to(step_segment_ids, (batch_size, step_time))
        )

      all_keys = jnp.concatenate(history_keys, axis=1)
      all_values = jnp.concatenate(history_values, axis=1)
      all_mask = jnp.concatenate(history_mask, axis=1)
      start = all_keys.shape[1] - capacity
      self.assertAllEqual(cache.keys, all_keys[:, start:])
      self.assertAllEqual(cache.values, all_values[:, start:])
      self.assertAllEqual(cache.mask, all_mask[:, start:])
      if track_metadata:
        all_positions = jnp.concatenate(history_positions, axis=1)
        all_segments = jnp.concatenate(history_segments, axis=1)
        self.assertAllEqual(cache.position, all_positions[:, start:])
        self.assertAllEqual(cache.segment_ids, all_segments[:, start:])

  @parameterized.product(
      capacity=(0, 1, 3, 4),
      dtype=(jnp.bfloat16, jnp.float32),
      allow_multi_step_ringbuffer=(False, True),
  )
  def test_ringbuffer_updates_match_sliding_window(
      self,
      capacity: int,
      dtype: types.DType,
      allow_multi_step_ringbuffer: bool,
  ):
    batch_size, num_kv_heads, units_per_head = 2, 2, 3
    ringbuffer_init = common.KVCacheState.zeros(
        batch_size,
        capacity,
        num_kv_heads,
        units_per_head,
        dtype,
        use_ringbuffer=True,
        allow_multi_step_ringbuffer=allow_multi_step_ringbuffer,
        track_position=True,
        track_segment_ids=True,
    )
    if capacity > 0:
      # Start batch elements at distinct ringbuffer cursors (sample 0 at 0,
      # sample 1 offset) to exercise per-batch cursor independence.
      ringbuffer_init = ringbuffer_init.replace(
          cache_index=jnp.arange(batch_size, dtype=jnp.int32) % capacity
      )
    single_ringbuffer_cache = common.KVCacheState.zeros(
        1,
        capacity,
        num_kv_heads,
        units_per_head,
        dtype,
        use_ringbuffer=True,
        allow_multi_step_ringbuffer=allow_multi_step_ringbuffer,
        track_position=True,
        track_segment_ids=True,
    )
    sliding_init = common.KVCacheState.zeros(
        batch_size,
        capacity,
        num_kv_heads,
        units_per_head,
        dtype,
        use_ringbuffer=False,
        track_position=True,
        track_segment_ids=True,
    )
    self.assertEqual(ringbuffer_init.keys.dtype, dtype)
    self.assertEqual(ringbuffer_init.values.dtype, dtype)
    self.assertEqual(
        ringbuffer_init.allow_multi_step_ringbuffer,
        allow_multi_step_ringbuffer,
    )

    ringbuffer_cache = ringbuffer_init
    sliding_cache = sliding_init
    cursor = 10
    if allow_multi_step_ringbuffer:
      # Exercise single-step, zero-length, multi-step <= capacity, and
      # multi-step > capacity ringbuffer updates.
      step_times = (1, 1, 0, 2, 5, 1)
    else:
      # Exercise repeated single-step updates past capacity wrap-around.
      step_times = (1, 1, 1, 1, 1, 1)

    batch_key_offset = (
        jnp.arange(batch_size, dtype=dtype)[
            :, jnp.newaxis, jnp.newaxis, jnp.newaxis
        ]
        * 32
    )
    channel_key_offset = (
        jnp.arange(num_kv_heads * units_per_head, dtype=dtype).reshape(
            1, 1, num_kv_heads, units_per_head
        )
        + 1
    )
    batch_position_offset = (
        jnp.arange(batch_size, dtype=jnp.int32)[:, jnp.newaxis] * 100
    )
    batch_segment_scale = (
        jnp.arange(batch_size, dtype=jnp.int32)[:, jnp.newaxis] * 9 + 1
    )

    for step_idx, step_time in enumerate(step_times):
      step_arange = jnp.arange(cursor, cursor + step_time, dtype=dtype)[
          jnp.newaxis, :, jnp.newaxis, jnp.newaxis
      ]
      step_keys = batch_key_offset + step_arange + channel_key_offset
      step_values = step_keys * 2
      if step_idx == 1:
        # Exercise all-zero validity mask boundary step.
        step_mask = jnp.zeros((batch_size, step_time), dtype=jnp.bool_)
      else:
        step_mask = (
            (
                jnp.arange(batch_size)[:, jnp.newaxis]
                + jnp.arange(step_time)[jnp.newaxis, :]
                + step_idx
            )
            % 3
        ) != 0
      step_position = (
          batch_position_offset
          + jnp.arange(cursor, cursor + step_time, dtype=jnp.int32)[
              jnp.newaxis, :
          ]
      )
      step_segment_ids = jnp.broadcast_to(
          batch_segment_scale * jnp.int32(step_idx + 1),
          (batch_size, step_time),
      )
      cursor += step_time

      ringbuffer_cache = ringbuffer_cache.update(
          step_keys,
          step_values,
          step_mask,
          position=step_position,
          segment_ids=step_segment_ids,
      )
      sliding_cache = sliding_cache.update(
          step_keys,
          step_values,
          step_mask,
          position=step_position,
          segment_ids=step_segment_ids,
      )
      single_ringbuffer_cache = single_ringbuffer_cache.update(
          step_keys[:1],
          step_values[:1],
          step_mask[:1],
          position=step_position[:1],
          segment_ids=step_segment_ids[:1],
      )
      chex.assert_trees_all_equal_shapes_and_dtypes(
          ringbuffer_cache, ringbuffer_init
      )
      # Verify sample 0 in the batch is bitwise identical to batch_size=1.
      jax.tree.map(
          self.assertAllEqual,
          jax.tree.map(lambda leaf: leaf[:1], ringbuffer_cache),
          single_ringbuffer_cache,
      )

      # Sort ringbuffer entries by (mask, position) per batch element and verify
      # they contain the exact same active window as concat-and-slice.
      if capacity > 0:
        for batch_idx in range(batch_size):
          ringbuffer_order = jnp.lexsort((
              ringbuffer_cache.position[batch_idx],
              ringbuffer_cache.mask[batch_idx],
          ))
          sliding_order = jnp.lexsort((
              sliding_cache.position[batch_idx],
              sliding_cache.mask[batch_idx],
          ))
          self.assertAllEqual(
              ringbuffer_cache.keys[batch_idx, ringbuffer_order],
              sliding_cache.keys[batch_idx, sliding_order],
          )
          self.assertAllEqual(
              ringbuffer_cache.values[batch_idx, ringbuffer_order],
              sliding_cache.values[batch_idx, sliding_order],
          )
          self.assertAllEqual(
              ringbuffer_cache.mask[batch_idx, ringbuffer_order],
              sliding_cache.mask[batch_idx, sliding_order],
          )
          self.assertAllEqual(
              ringbuffer_cache.position[batch_idx, ringbuffer_order],
              sliding_cache.position[batch_idx, sliding_order],
          )
          self.assertAllEqual(
              ringbuffer_cache.segment_ids[batch_idx, ringbuffer_order],
              sliding_cache.segment_ids[batch_idx, sliding_order],
          )

    if not allow_multi_step_ringbuffer:
      for invalid_step_time in (0, 2):
        invalid_keys = jnp.zeros(
            (batch_size, invalid_step_time, num_kv_heads, units_per_head),
            dtype=dtype,
        )
        invalid_mask = jnp.ones(
            (batch_size, invalid_step_time), dtype=jnp.bool_
        )
        invalid_meta = jnp.zeros(
            (batch_size, invalid_step_time), dtype=jnp.int32
        )
        with self.assertRaisesRegex(
            ValueError, 'use_kv_cache_ringbuffer requires a step size of 1'
        ):
          ringbuffer_cache.update(
              invalid_keys,
              invalid_keys,
              invalid_mask,
              position=invalid_meta,
              segment_ids=invalid_meta,
          )

  def test_from_sequences_masks_invalid_and_combines_masks(self):
    keys = types.Sequence(
        jnp.array([[[1.0, jnp.nan]], [[2.0, 3.0]]], dtype=jnp.float32).reshape(
            1, 2, 1, 2
        ),
        jnp.array([[False, True]]),
    )
    values = types.Sequence(
        jnp.array([[[4.0, 5.0]], [[jnp.inf, 6.0]]], dtype=jnp.float32).reshape(
            1, 2, 1, 2
        ),
        jnp.array([[True, False]]),
    )
    cache = common.KVCacheState.from_sequences(keys, values)
    self.assertFalse(jnp.any(jnp.isnan(cache.keys)))
    self.assertFalse(jnp.any(jnp.isinf(cache.values)))
    self.assertAllEqual(cache.mask, jnp.array([[False, False]]))
    masked_k, masked_v = cache.to_masked_sequences()
    self.assertIsInstance(masked_k, types.MaskedSequence)
    self.assertIsInstance(masked_v, types.MaskedSequence)

  @parameterized.named_parameters(
      ('concat_and_slice', False),
      ('ringbuffer', True),
  )
  def test_repeat_combinator_with_kv_cache_state(self, use_ringbuffer: bool):
    key = jax.random.PRNGKey(7)
    layer = sl.Repeat.Config(
        layer=sl.Serial.Config([
            attention.DotProductSelfAttention.Config(
                num_heads=2,
                units_per_head=4,
                max_past_horizon=3,
                max_future_horizon=1,
                use_kv_cache_ringbuffer=use_ringbuffer,
                precision=jax.lax.Precision.HIGHEST,
            ),
            sl.Flatten.Config(),
        ]),
        num_repeats=2,
    ).make()
    x = test_utils.random_sequence(2, 6, 8, random_mask=True)
    bound = self.init_and_bind_layer(key, layer, x)
    self.verify_contract(
        bound,
        x,
        training=False,
        test_2x_step=not use_ringbuffer,
        grad_atol=1e-5,
        grad_rtol=1e-5,
    )

    # Calling KVCacheState methods directly on Repeat-stacked state must fail.
    stacked_state = bound.get_initial_state(2, x.channel_spec, training=False)
    stacked_cache = stacked_state[0][0]
    self.assertIsInstance(stacked_cache, common.KVCacheState)
    self.assertEqual(stacked_cache.keys.ndim, 5)
    step_keys = jnp.zeros((2, 1, 2, 4), dtype=jnp.float32)
    step_mask = jnp.ones((2, 1), dtype=jnp.bool_)
    step_bundle = common.KVBundle(
        keys=step_keys,
        values=step_keys,
        segment_ids=None,
        position=None,
        mask=step_mask,
    )
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      _ = stacked_cache.capacity
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.to_kv_bundle()
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.to_masked_sequences()
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.prepare_step(step_keys, step_keys, step_mask)
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.finalize_step(
          stacked_cache, step_keys, step_keys, step_mask
      )
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.prepare_bundle_step(step_bundle)
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.finalize_bundle_step(stacked_cache, step_bundle)
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      stacked_cache.update(step_keys, step_keys, step_mask)

  def test_shape_compatibility_and_broadcasting(self):
    batch_size, capacity, num_kv_heads, units_per_head = 2, 3, 2, 4
    cache = common.KVCacheState.zeros(
        batch_size,
        capacity,
        num_kv_heads,
        units_per_head,
        jnp.float32,
        track_position=True,
        track_segment_ids=True,
    )
    step_keys = jnp.ones(
        (batch_size, 2, num_kv_heads, units_per_head), dtype=jnp.float32
    )
    # Broadcastable mask [1, step_time], position [1, step_time], and
    # segment_ids [1, 1] are accepted and expanded to [batch_size, step_time].
    broadcast_mask = jnp.array([[True, False]])
    broadcast_position = jnp.array([[10, 11]], dtype=jnp.int32)
    broadcast_segment = jnp.array([[7]], dtype=jnp.int32)
    updated = cache.update(
        step_keys,
        step_keys,
        broadcast_mask,
        position=broadcast_position,
        segment_ids=broadcast_segment,
    )
    self.assertEqual(updated.mask.shape, (batch_size, capacity))
    self.assertAllEqual(
        updated.mask[:, -2:], jnp.array([[True, False], [True, False]])
    )
    self.assertAllEqual(
        updated.position[:, -2:], jnp.array([[10, 11], [10, 11]])
    )
    self.assertAllEqual(
        updated.segment_ids[:, -2:], jnp.array([[7, 7], [7, 7]])
    )

    # Broadcastable metadata is also supported in from_sequences.
    source_sequence = types.Sequence(
        jnp.ones((batch_size, capacity, num_kv_heads, units_per_head)),
        jnp.ones((batch_size, capacity), dtype=jnp.bool_),
    )
    static_cache = common.KVCacheState.from_sequences(
        source_sequence,
        source_sequence,
        position=jnp.arange(capacity, dtype=jnp.int32)[jnp.newaxis, :],
        segment_ids=jnp.ones((1, 1), dtype=jnp.int32),
    )
    self.assertEqual(static_cache.position.shape, (batch_size, capacity))
    self.assertEqual(static_cache.segment_ids.shape, (batch_size, capacity))

    # Malformed internal KVCacheState fields are rejected across methods.
    bad_caches = [
        cache.replace(values=jnp.zeros((batch_size, capacity, 1, 4))),
        cache.replace(values=jnp.zeros((batch_size, capacity + 1, 2, 4))),
        cache.replace(mask=jnp.zeros((1, capacity), dtype=jnp.bool_)),
        cache.replace(mask=jnp.zeros((2, batch_size, capacity), dtype=bool)),
        cache.replace(position=jnp.zeros((1, capacity), dtype=jnp.int32)),
        cache.replace(segment_ids=jnp.zeros((batch_size, 1), dtype=jnp.int32)),
        cache.replace(cache_index=jnp.zeros((batch_size,), dtype=jnp.int32)),
        common.KVCacheState(
            keys=cache.keys,
            values=cache.values,
            mask=cache.mask,
            cache_index=None,
            use_ringbuffer=True,
        ),
        common.KVCacheState(
            keys=cache.keys,
            values=cache.values,
            mask=cache.mask,
            cache_index=jnp.zeros((batch_size + 1,), dtype=jnp.int32),
            use_ringbuffer=True,
        ),
    ]
    for bad_cache in bad_caches:
      with self.assertRaisesRegex(ValueError, 'KVCacheState'):
        _ = bad_cache.capacity
      with self.assertRaisesRegex(ValueError, 'KVCacheState'):
        bad_cache.to_kv_bundle()
      with self.assertRaisesRegex(ValueError, 'KVCacheState'):
        bad_cache.to_masked_sequences()

    # Incompatible step shapes and prepared_cache mismatches are rejected.
    valid_mask = jnp.ones((batch_size, 2), dtype=jnp.bool_)
    valid_meta = jnp.zeros((batch_size, 2), dtype=jnp.int32)
    for bad_keys in (
        jnp.zeros((batch_size + 1, 2, num_kv_heads, units_per_head)),
        jnp.zeros((batch_size, 2, num_kv_heads + 1, units_per_head)),
        jnp.zeros((batch_size, 2, num_kv_heads, units_per_head + 1)),
        jnp.zeros((1, batch_size, 2, num_kv_heads, units_per_head)),
    ):
      with self.assertRaisesRegex(ValueError, 'step keys'):
        cache.prepare_step(
            bad_keys,
            step_keys,
            valid_mask,
            position=valid_meta,
            segment_ids=valid_meta,
        )
    with self.assertRaisesRegex(ValueError, 'step values'):
      cache.prepare_step(
          step_keys,
          jnp.zeros((batch_size, 2, num_kv_heads, units_per_head + 1)),
          valid_mask,
          position=valid_meta,
          segment_ids=valid_meta,
      )
    with self.assertRaisesRegex(ValueError, 'step mask'):
      cache.prepare_step(
          step_keys,
          step_keys,
          jnp.ones((batch_size + 1, 2), dtype=jnp.bool_),
          position=valid_meta,
          segment_ids=valid_meta,
      )
    with self.assertRaisesRegex(ValueError, 'broadcastable'):
      cache.prepare_step(
          step_keys,
          step_keys,
          valid_mask,
          position=jnp.zeros((batch_size + 1, 2), dtype=jnp.int32),
          segment_ids=valid_meta,
      )
    with self.assertRaisesRegex(ValueError, 'prepared_cache'):
      # Wrong prepared_cache capacity for concat-and-slice finalize_step.
      cache.finalize_step(
          cache,
          step_keys,
          step_keys,
          valid_mask,
          position=valid_meta,
          segment_ids=valid_meta,
      )
    stacked_sequence = types.Sequence(
        jnp.zeros((2, batch_size, capacity, num_kv_heads, units_per_head)),
        jnp.ones((2, batch_size, capacity), dtype=jnp.bool_),
    )
    with self.assertRaisesRegex(ValueError, 'Expected 4D'):
      common.KVCacheState.from_sequences(stacked_sequence, stacked_sequence)
    mismatched_values = types.Sequence(
        jnp.zeros((batch_size, capacity, num_kv_heads, units_per_head + 1)),
        jnp.ones((batch_size, capacity), dtype=jnp.bool_),
    )
    with self.assertRaisesRegex(ValueError, 'values sequence shape'):
      common.KVCacheState.from_sequences(source_sequence, mismatched_values)

  def test_validation_errors(self):
    with self.assertRaisesRegex(ValueError, 'capacity must be >= 0'):
      common.KVCacheState.zeros(2, -1, 2, 4, jnp.float32)

    ringbuffer_cache = common.KVCacheState.zeros(
        2, 3, 2, 4, jnp.float32, use_ringbuffer=True
    )
    keys_two_steps = jnp.zeros((2, 2, 2, 4), dtype=jnp.float32)
    mask_two_steps = jnp.ones((2, 2), dtype=jnp.bool_)
    with self.assertRaisesRegex(
        ValueError, 'use_kv_cache_ringbuffer requires a step size of 1'
    ):
      ringbuffer_cache.prepare_step(
          keys_two_steps, keys_two_steps, mask_two_steps
      )
    with self.assertRaisesRegex(
        ValueError, 'use_kv_cache_ringbuffer requires a step size of 1'
    ):
      ringbuffer_cache.finalize_step(
          ringbuffer_cache, keys_two_steps, keys_two_steps, mask_two_steps
      )

    with self.assertRaisesRegex(ValueError, 'matching time dimension'):
      ringbuffer_cache.prepare_step(
          keys_two_steps, keys_two_steps, jnp.ones((2, 1), dtype=jnp.bool_)
      )

    with self.assertRaisesRegex(ValueError, 'position presence'):
      ringbuffer_cache.prepare_step(
          keys_two_steps[:, :1],
          keys_two_steps[:, :1],
          mask_two_steps[:, :1],
          position=jnp.zeros((2, 1), dtype=jnp.int32),
      )

    bad_bundle = common.KVBundle(
        keys=keys_two_steps[:, :1],
        values=keys_two_steps[:, :1],
        segment_ids=None,
        position=None,
        mask=None,
    )
    with self.assertRaisesRegex(ValueError, 'non-None mask'):
      ringbuffer_cache.prepare_bundle_step(bad_bundle)


class InputProjectionTest(test_utils.SequenceLayerTest):

  def test_default_kernel_initializers(self):
    combined = common.CombinedQueryKeyValueProjection()
    self.assertIs(
        combined.qkv_kernel_init,
        common.stacked_input_projection_default_kernel_init,
    )

    separate = common.SeparateQueryKeyValueProjection()
    self.assertIs(
        separate.q_kernel_init, common.input_projection_default_kernel_init
    )
    self.assertIs(
        separate.k_kernel_init, common.input_projection_default_kernel_init
    )
    self.assertIs(
        separate.v_kernel_init, common.input_projection_default_kernel_init
    )

    q_and_kv = common.QueryAndKeyValueProjection()
    self.assertIs(
        q_and_kv.q_kernel_init, common.input_projection_default_kernel_init
    )
    self.assertIs(
        q_and_kv.kv_kernel_init,
        common.stacked_input_projection_default_kernel_init,
    )

    q_and_shared_kv = common.QueryAndSharedKeyValueProjection()
    self.assertIs(
        q_and_shared_kv.q_kernel_init,
        common.input_projection_default_kernel_init,
    )
    self.assertIs(
        q_and_shared_kv.kv_kernel_init,
        common.input_projection_default_kernel_init,
    )

  @parameterized.product(
      projection_case=(
          (
              'combined_qkv',
              common.CombinedQueryKeyValueProjection(share_kv_projection=False),
              8,
              8,
              True,
              {
                  'query_key_value_projection': (3, 8),
              },
          ),
          (
              'combined_shared_kv',
              common.CombinedQueryKeyValueProjection(share_kv_projection=True),
              8,
              8,
              False,
              {
                  'query_key_value_projection': (2, 8),
              },
          ),
          (
              'separate_qkv',
              common.SeparateQueryKeyValueProjection(),
              8,
              4,
              True,
              {
                  'query_projection': (None, 8),
                  'key_projection': (None, 4),
                  'value_projection': (None, 4),
              },
          ),
          (
              'q_and_kv',
              common.QueryAndKeyValueProjection(),
              8,
              4,
              True,
              {
                  'query_projection': (None, 8),
                  'key_value_projection': (2, 4),
              },
          ),
          (
              'q_and_shared_kv',
              common.QueryAndSharedKeyValueProjection(),
              8,
              4,
              False,
              {
                  'query_projection': (None, 8),
                  'shared_key_value_projection': (None, 4),
              },
          ),
      ),
      input_dim=(64, 256),
      use_bias=(False, True),
  )
  def test_default_init_statistics(
      self,
      projection_case,
      input_dim: int,
      use_bias: bool,
  ):
    (
        case_name,
        config,
        num_query_heads,
        num_kv_heads,
        expect_distinct_kv,
        expected_submodules,
    ) = projection_case
    # Keep units_per_head distinct from input_dim, num_heads, and stacked dims
    # so any wrong fan-in axis shifts std by >= 41%.
    units_per_head = 32
    module = config.make(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        use_bias=use_bias,
        precision=None,
        compute_dtype=None,
        param_dtype=jnp.float32,
    )

    init_key, input_key = jax.random.split(jax.random.PRNGKey(0))
    x = types.Sequence(
        jax.random.normal(input_key, (8, 16, input_dim), dtype=jnp.float32),
        jnp.ones((8, 16), dtype=jnp.bool_),
    )
    raw_variables = module.init(init_key, x, method=module.get_qkv)
    params = meta.unbox(raw_variables)['params']
    self.assertSameElements(params.keys(), expected_submodules.keys())

    # Flax lecun_normal draws truncated_normal([-2, 2]) scaled by
    # 1 / (sqrt(fan_in) * std(truncnorm(-2, 2))) for target std 1/sqrt(fan_in).
    expected_std = 1.0 / np.sqrt(input_dim)
    truncnorm_std = 0.8796256610342397
    truncation_limit = (2.0 / truncnorm_std) * expected_std * (1.0 + 1e-5)

    slices_by_shape: dict[tuple[int, ...], list[jax.Array]] = {}
    for name, (num_stacked, num_heads) in expected_submodules.items():
      sub_params = params[name]
      kernel = sub_params['kernel']
      expected_kernel_shape = (
          (input_dim, num_heads, units_per_head)
          if num_stacked is None
          else (input_dim, num_stacked, num_heads, units_per_head)
      )
      self.assertEqual(kernel.shape, expected_kernel_shape, msg=case_name)
      self.assertEqual(kernel.dtype, jnp.float32, msg=case_name)

      kernel_slices = (
          [kernel]
          if num_stacked is None
          else [kernel[:, i] for i in range(num_stacked)]
      )
      for idx, kernel_slice in enumerate(kernel_slices):
        label = f'{case_name}/{name}[{idx}] (input_dim={input_dim})'
        mean = float(jnp.mean(kernel_slice))
        std = float(jnp.std(kernel_slice))
        max_abs = float(jnp.max(jnp.abs(kernel_slice)))
        self.assertAlmostEqual(mean, 0.0, delta=0.05 * expected_std, msg=label)
        self.assertAlmostEqual(
            std, expected_std, delta=0.08 * expected_std, msg=label
        )
        # Distinguishes truncated_normal([-2, 2]) from uniform (max sqrt(3))
        # and untruncated normal (max > 2.274 for N >= 8192).
        self.assertGreater(max_abs, 1.8 * expected_std, msg=label)
        self.assertLessEqual(max_abs, truncation_limit, msg=label)
        slices_by_shape.setdefault(kernel_slice.shape, []).append(kernel_slice)

      if use_bias:
        self.assertIn('bias', sub_params, msg=f'{case_name}/{name}')
        bias = sub_params['bias']
        self.assertEqual(
            bias.shape, expected_kernel_shape[1:], msg=f'{case_name}/{name}'
        )
        self.assertAllEqual(bias, jnp.zeros_like(bias))
      else:
        self.assertNotIn('bias', sub_params, msg=f'{case_name}/{name}')

    # Stacked slices and separate same-shape kernels must be independent draws.
    for same_shape_slices in slices_by_shape.values():
      for i in range(len(same_shape_slices)):
        for j in range(i + 1, len(same_shape_slices)):
          self.assertFalse(
              bool(jnp.array_equal(same_shape_slices[i], same_shape_slices[j])),
              msg=case_name,
          )

    # LeCun normal + zero bias preserves unit variance on N(0, 1) inputs.
    queries, keys, values = module.apply(
        raw_variables, x, method=module.get_qkv
    )
    for proj_name, seq in (
        ('queries', queries),
        ('keys', keys),
        ('values', values),
    ):
      label = f'{case_name}/{proj_name} (input_dim={input_dim})'
      self.assertAlmostEqual(
          float(jnp.mean(seq.values)), 0.0, delta=0.08, msg=label
      )
      self.assertAlmostEqual(
          float(jnp.std(seq.values)), 1.0, delta=0.08, msg=label
      )
    if expect_distinct_kv:
      self.assertFalse(
          bool(jnp.array_equal(keys.values, values.values)), msg=case_name
      )
    else:
      self.assertAllEqual(keys.values, values.values)


class ScatterFreeKVCacheStateTest(test_utils.SequenceLayerTest):

  def test_publicly_exported(self):
    self.assertIs(sl.ScatterFreeKVCacheState, common.ScatterFreeKVCacheState)
    self.assertIn('ScatterFreeKVCacheState', attention.__all__)

  @parameterized.parameters(
      (0, jnp.float32, True, True),
      (1, jnp.float32, False, True),
      (1, jnp.float32, True, True),
      (3, jnp.float32, False, False),
      (3, jnp.bfloat16, True, True),
      (4, jnp.float32, False, True),
      (4, jnp.bfloat16, True, False),
  )
  def test_ringbuffer_updates_match_kv_cache_state(
      self,
      capacity: int,
      dtype: types.DType,
      allow_multi_step_ringbuffer: bool,
      track_metadata: bool,
  ):
    batch_size, num_kv_heads, units_per_head = 2, 2, 3
    expected, actual = (
        cls.zeros(
            batch_size,
            capacity,
            num_kv_heads,
            units_per_head,
            dtype,
            use_ringbuffer=True,
            allow_multi_step_ringbuffer=allow_multi_step_ringbuffer,
            track_position=track_metadata,
            track_segment_ids=track_metadata,
        )
        for cls in (common.KVCacheState, common.ScatterFreeKVCacheState)
    )
    if capacity > 0:
      # Start batch elements at distinct ringbuffer cursors.
      cache_index = jnp.arange(batch_size, dtype=jnp.int32) % capacity
      expected = expected.replace(cache_index=cache_index)
      actual = actual.replace(cache_index=cache_index)
    self.assertIsInstance(actual, common.ScatterFreeKVCacheState)

    if allow_multi_step_ringbuffer:
      # Single-step, zero-length, multi-step <= capacity, and multi-step >
      # capacity ringbuffer updates.
      step_times = (1, 1, 0, 2, 5, 1)
    else:
      # Repeated single-step updates past capacity wrap-around.
      step_times = (1, 1, 1, 1, 1, 1)

    cursor = 10
    for step_idx, step_time in enumerate(step_times):
      keys_key, values_key, mask_key = jax.random.split(
          jax.random.PRNGKey(step_idx), 3
      )
      step_shape = (batch_size, step_time, num_kv_heads, units_per_head)
      step_keys = jax.random.normal(keys_key, step_shape).astype(dtype)
      step_values = jax.random.normal(values_key, step_shape).astype(dtype)
      step_mask = jax.random.bernoulli(mask_key, 0.7, (batch_size, step_time))
      if track_metadata:
        step_position = jnp.arange(batch_size, dtype=jnp.int32)[
            :, jnp.newaxis
        ] * 100 + jnp.arange(cursor, cursor + step_time, dtype=jnp.int32)
        step_segment_ids = jnp.full(
            (batch_size, step_time), step_idx + 1, dtype=jnp.int32
        )
      else:
        step_position = None
        step_segment_ids = None
      cursor += step_time

      expected = expected.update(
          step_keys,
          step_values,
          step_mask,
          position=step_position,
          segment_ids=step_segment_ids,
      )
      actual = actual.update(
          step_keys,
          step_values,
          step_mask,
          position=step_position,
          segment_ids=step_segment_ids,
      )

      self.assertIsInstance(actual, common.ScatterFreeKVCacheState)
      self.assertEqual(
          actual.allow_multi_step_ringbuffer, allow_multi_step_ringbuffer
      )
      chex.assert_trees_all_equal(
          jax.tree.leaves(actual), jax.tree.leaves(expected)
      )

  @parameterized.parameters(0, 3)
  def test_concat_and_slice_updates_match_kv_cache_state(self, capacity: int):
    batch_size, num_kv_heads, units_per_head = 2, 2, 3
    expected, actual = (
        cls.zeros(
            batch_size,
            capacity,
            num_kv_heads,
            units_per_head,
            jnp.float32,
            track_position=True,
        )
        for cls in (common.KVCacheState, common.ScatterFreeKVCacheState)
    )
    cursor = 0
    for step_idx, step_time in enumerate((1, 0, 2, 4)):
      step_keys = jax.random.normal(
          jax.random.PRNGKey(step_idx),
          (batch_size, step_time, num_kv_heads, units_per_head),
      )
      step_mask = jnp.ones((batch_size, step_time), dtype=jnp.bool_)
      step_position = jnp.broadcast_to(
          jnp.arange(cursor, cursor + step_time, dtype=jnp.int32),
          (batch_size, step_time),
      )
      cursor += step_time

      expected = expected.update(
          step_keys, -step_keys, step_mask, position=step_position
      )
      actual = actual.update(
          step_keys, -step_keys, step_mask, position=step_position
      )

      self.assertIsInstance(actual, common.ScatterFreeKVCacheState)
      self.assertIsNone(actual.cache_index)
      chex.assert_trees_all_equal(
          jax.tree.leaves(actual), jax.tree.leaves(expected)
      )

  def test_bundle_step_matches_kv_cache_state(self):
    batch_size, capacity, num_kv_heads, units_per_head = 2, 3, 2, 4
    expected, actual = (
        cls.zeros(
            batch_size,
            capacity,
            num_kv_heads,
            units_per_head,
            jnp.float32,
            use_ringbuffer=True,
            allow_multi_step_ringbuffer=True,
            track_position=True,
            track_segment_ids=True,
        )
        for cls in (common.KVCacheState, common.ScatterFreeKVCacheState)
    )
    for step_idx, step_time in enumerate((2, 2, 5)):
      step_keys = jax.random.normal(
          jax.random.PRNGKey(step_idx),
          (batch_size, step_time, num_kv_heads, units_per_head),
      )
      step_bundle = common.KVBundle(
          keys=step_keys,
          values=2 * step_keys,
          segment_ids=jnp.full((batch_size, step_time), step_idx, jnp.int32),
          position=jnp.broadcast_to(
              jnp.arange(step_time, dtype=jnp.int32), (batch_size, step_time)
          ),
          mask=jnp.ones((batch_size, step_time), dtype=jnp.bool_),
      )

      expected_bundles, expected_prepared = expected.prepare_bundle_step(
          step_bundle
      )
      actual_bundles, actual_prepared = actual.prepare_bundle_step(step_bundle)
      expected = expected.finalize_bundle_step(expected_prepared, step_bundle)
      actual = actual.finalize_bundle_step(actual_prepared, step_bundle)

      self.assertIsInstance(actual, common.ScatterFreeKVCacheState)
      chex.assert_trees_all_equal(actual_bundles, expected_bundles)
      chex.assert_trees_all_equal(
          jax.tree.leaves(actual), jax.tree.leaves(expected)
      )

  def test_ringbuffer_update_has_no_scatter_or_integer_modulo(self):
    step_keys = jnp.ones((2, 2, 2, 4), dtype=jnp.float32)
    step_mask = jnp.ones((2, 2), dtype=jnp.bool_)

    def update_jaxpr(cls: type[common.KVCacheState]) -> str:
      cache = cls.zeros(
          2,
          3,
          2,
          4,
          jnp.float32,
          use_ringbuffer=True,
          allow_multi_step_ringbuffer=True,
      )
      return str(
          jax.make_jaxpr(lambda c: c.update(step_keys, step_keys, step_mask))(
              cache
          )
      )

    default_jaxpr = update_jaxpr(common.KVCacheState)
    self.assertIn('scatter', default_jaxpr)
    self.assertIn('remainder', default_jaxpr)
    scatter_free_jaxpr = update_jaxpr(common.ScatterFreeKVCacheState)
    self.assertNotIn('scatter', scatter_free_jaxpr)
    self.assertNotIn('remainder', scatter_free_jaxpr)

  def test_cursor_wraps_exactly_at_largest_supported_capacity(self):
    # The largest ringbuffer update allowed: capacity + step_time == 2**22.
    capacity = 2**22 - 1
    expected, actual = (
        cls.zeros(1, capacity, 1, 1, jnp.float32, use_ringbuffer=True).replace(
            cache_index=jnp.array([capacity - 1], dtype=jnp.int32)
        )
        for cls in (common.KVCacheState, common.ScatterFreeKVCacheState)
    )
    step_keys = jnp.ones((1, 1, 1, 1), dtype=jnp.float32)
    step_mask = jnp.ones((1, 1), dtype=jnp.bool_)

    expected = expected.update(step_keys, step_keys, step_mask)
    actual = actual.update(step_keys, step_keys, step_mask)

    self.assertAllEqual(actual.cache_index, jnp.array([0], dtype=jnp.int32))
    self.assertAllEqual(actual.mask[0, -2:], jnp.array([False, True]))
    chex.assert_trees_all_equal(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    )

  def test_validation_errors(self):
    cache = common.ScatterFreeKVCacheState.zeros(
        2, 3, 2, 4, jnp.float32, use_ringbuffer=True
    )
    step_keys = jnp.zeros((2, 1, 2, 4), dtype=jnp.float32)
    step_mask = jnp.ones((2, 1), dtype=jnp.bool_)
    with self.assertRaisesRegex(
        ValueError, 'use_kv_cache_ringbuffer requires a step size of 1'
    ):
      cache.finalize_step(
          cache,
          jnp.zeros((2, 2, 2, 4), dtype=jnp.float32),
          jnp.zeros((2, 2, 2, 4), dtype=jnp.float32),
          jnp.ones((2, 2), dtype=jnp.bool_),
      )
    with self.assertRaisesRegex(ValueError, 'prepared_cache keys shape'):
      cache.finalize_step(
          common.ScatterFreeKVCacheState.zeros(
              2, 4, 2, 4, jnp.float32, use_ringbuffer=True
          ),
          step_keys,
          step_keys,
          step_mask,
      )
    with self.assertRaisesRegex(ValueError, 'prepared_cache configuration'):
      cache.finalize_step(
          cache.replace(allow_multi_step_ringbuffer=True),
          step_keys,
          step_keys,
          step_mask,
      )
    with self.assertRaisesRegex(ValueError, 'stacked caches'):
      jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), cache).finalize_step(
          cache, step_keys, step_keys, step_mask
      )
    too_large_cache = common.ScatterFreeKVCacheState.zeros(
        1, 2**22, 1, 1, jnp.float32, use_ringbuffer=True
    )
    with self.assertRaisesRegex(
        ValueError, r'capacity \+ step_time <= 2\*\*22'
    ):
      too_large_cache.update(
          jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
          jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
          jnp.ones((1, 1), dtype=jnp.bool_),
      )
    # The same capacity is fine for concat-and-slice updates, which have no
    # cursor.
    self.assertEqual(
        common.ScatterFreeKVCacheState.zeros(1, 2**22, 1, 1, jnp.float32)
        .update(
            jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
            jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
            jnp.ones((1, 1), dtype=jnp.bool_),
        )
        .capacity,
        2**22,
    )


class InputProjectionMetadataTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      projection_case=(
          (
              'combined',
              lambda p: common.CombinedQueryKeyValueProjection(
                  qkv_kernel_sharding=('data', None, 'model', None),
                  bias_sharding=(None, 'model', None),
                  projectable=p,
              ),
              {
                  'query_key_value_projection': (
                      jax.sharding.PartitionSpec('data', None, 'model', None),
                      jax.sharding.PartitionSpec(None, 'model', None),
                      (
                          meta.AxisType.FANIN,
                          meta.AxisType.STACKED,
                          None,
                          None,
                      ),
                  ),
              },
          ),
          (
              'separate',
              lambda p: common.SeparateQueryKeyValueProjection(
                  q_kernel_sharding=('data', 'model', None),
                  k_kernel_sharding=('data', 'model', None),
                  v_kernel_sharding=('data', 'model', None),
                  bias_sharding=('model', None),
                  projectable=p,
              ),
              {
                  'query_projection': (
                      jax.sharding.PartitionSpec('data', 'model', None),
                      jax.sharding.PartitionSpec('model', None),
                      (meta.AxisType.FANIN, None, None),
                  ),
                  'key_projection': (
                      jax.sharding.PartitionSpec('data', 'model', None),
                      jax.sharding.PartitionSpec('model', None),
                      (meta.AxisType.FANIN, None, None),
                  ),
                  'value_projection': (
                      jax.sharding.PartitionSpec('data', 'model', None),
                      jax.sharding.PartitionSpec('model', None),
                      (meta.AxisType.FANIN, None, None),
                  ),
              },
          ),
          (
              'q_and_kv',
              lambda p: common.QueryAndKeyValueProjection(
                  q_kernel_sharding=('data', 'model', None),
                  q_bias_sharding=('model', None),
                  kv_kernel_sharding=('data', None, 'model', None),
                  kv_bias_sharding=(None, 'model', None),
                  projectable=p,
              ),
              {
                  'query_projection': (
                      jax.sharding.PartitionSpec('data', 'model', None),
                      jax.sharding.PartitionSpec('model', None),
                      (meta.AxisType.FANIN, None, None),
                  ),
                  'key_value_projection': (
                      jax.sharding.PartitionSpec('data', None, 'model', None),
                      jax.sharding.PartitionSpec(None, 'model', None),
                      (
                          meta.AxisType.FANIN,
                          meta.AxisType.STACKED,
                          None,
                          None,
                      ),
                  ),
              },
          ),
          (
              'q_and_shared_kv',
              lambda p: common.QueryAndSharedKeyValueProjection(
                  q_kernel_sharding=('data', 'model', None),
                  q_bias_sharding=('model', None),
                  kv_kernel_sharding=('data', 'model', None),
                  kv_bias_sharding=('model', None),
                  projectable=p,
              ),
              {
                  'query_projection': (
                      jax.sharding.PartitionSpec('data', 'model', None),
                      jax.sharding.PartitionSpec('model', None),
                      (meta.AxisType.FANIN, None, None),
                  ),
                  'shared_key_value_projection': (
                      jax.sharding.PartitionSpec('data', 'model', None),
                      jax.sharding.PartitionSpec('model', None),
                      (meta.AxisType.FANIN, None, None),
                  ),
              },
          ),
      ),
      projectable=(True, False),
  )
  def test_sharding_and_projectable_metadata(
      self, projection_case, projectable: bool
  ):
    _, make_config, expected_submodules = projection_case
    config = make_config(projectable)
    self.assertEqual(config.projectable, projectable)
    module = config.make(
        num_query_heads=4,
        num_kv_heads=4,
        units_per_head=8,
        use_bias=True,
        precision=None,
        compute_dtype=None,
        param_dtype=jnp.float32,
    )
    x = test_utils.random_sequence(2, 3, 6)
    variables = module.init(jax.random.PRNGKey(0), x, method=module.get_qkv)
    for name, (
        kernel_spec,
        bias_spec,
        expected_axes_types,
    ) in expected_submodules.items():
      kernel = variables['params'][name]['kernel']
      bias = variables['params'][name]['bias']
      self.assertIsInstance(kernel, meta.Partitioned)
      self.assertIsInstance(kernel.value, jax.Array)
      self.assertEqual(kernel.get_partition_spec(), kernel_spec)
      self.assertIsInstance(bias, meta.Partitioned)
      self.assertIsInstance(bias.value, jax.Array)
      self.assertEqual(bias.get_partition_spec(), bias_spec)
      if hasattr(kernel, 'projectable'):
        self.assertEqual(getattr(kernel, 'projectable'), projectable)
        self.assertFalse(getattr(bias, 'projectable'))
      if hasattr(kernel, 'axes_types'):
        self.assertEqual(getattr(kernel, 'axes_types'), expected_axes_types)

  def test_default_projectable_is_true(self):
    for config in (
        common.CombinedQueryKeyValueProjection(),
        common.SeparateQueryKeyValueProjection(),
        common.QueryAndKeyValueProjection(),
        common.QueryAndSharedKeyValueProjection(),
    ):
      self.assertTrue(config.projectable)


if __name__ == '__main__':
  test_utils.main()
