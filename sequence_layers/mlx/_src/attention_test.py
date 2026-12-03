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
"""Tests for MLX attention sequence layers."""

import dataclasses
import functools
import math
from typing import Any, override
from unittest import mock

from absl.testing import parameterized
import mlx.core as mx
import mlx.utils
import numpy as np
from sequence_layers import mlx as sl
from sequence_layers.mlx import initializers
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import attention
from sequence_layers.mlx._src import simple
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import attention_behaviors as spec


class _HalvingDropout(simple.Dropout):
  """Test dropout that halves attention weights and records calls."""

  @dataclasses.dataclass(frozen=True)
  class Config(simple.Dropout.Config):
    """Configuration for `_HalvingDropout`."""

    @override
    def make(self) -> '_HalvingDropout':
      return _HalvingDropout(self)

  def __init__(self, config: Config):
    super().__init__(config)
    self._training_flags: list[bool] = []
    self._constants_seen: list[Any] = []

  @property
  def training_flags(self) -> list[bool]:
    return self._training_flags

  @property
  def constants_seen(self) -> list[Any]:
    return self._constants_seen

  @override
  def apply_dropout(
      self,
      x: mx.array,
      training: bool,
      constants: types.Constants | None = None,
  ) -> mx.array:
    self._training_flags.append(training)
    self._constants_seen.append(constants)
    return 0.5 * x


class _MlxParamShapeMixin(parameterized.TestCase):
  """Verifies MLX 2-D projection and sink parameter shapes and dtypes."""

  @override
  def setUp(self) -> None:
    super().setUp()
    mx.random.seed(0)

  def _assert_param_shapes(
      self,
      layer: Any,
      x: Any,
      *,
      input_projection: Any = None,
      constants: Any = None,
      num_sink_embeddings: int = 0,
      use_sink_scalars: bool = False,
  ) -> None:
    config = layer.config
    p_dt = config.param_dtype
    in_dim = x.shape[-1]
    num_heads = config.num_heads
    num_kv_heads = getattr(config, 'num_kv_heads', None) or num_heads
    uph = config.units_per_head
    q_dim = num_heads * uph
    kv_dim = num_kv_heads * uph

    src_dim = in_dim
    source_name = getattr(config, 'source_name', None)
    if constants is not None and source_name is not None:
      src_dim = constants[source_name].shape[-1]

    if isinstance(input_projection, attention.CombinedQueryKeyValueProjection):
      num_stacked = 2 if input_projection.share_kv_projection else 3
      self.assertIsNotNone(layer.qkv_proj)
      self.assertEqual(layer.qkv_proj.shape, (in_dim, num_stacked * q_dim))
      self.assertEqual(layer.qkv_proj.dtype, p_dt)
    elif isinstance(
        input_projection, attention.QueryAndSharedKeyValueProjection
    ):
      self.assertIsNotNone(layer.q_proj)
      self.assertIsNotNone(layer.kv_proj)
      self.assertEqual(layer.q_proj.shape, (in_dim, q_dim))
      self.assertEqual(layer.kv_proj.shape, (src_dim, kv_dim))
      self.assertEqual(layer.q_proj.dtype, p_dt)
      self.assertEqual(layer.kv_proj.dtype, p_dt)
    elif input_projection is not None:
      self.assertIsNotNone(layer.q_proj)
      self.assertIsNotNone(layer.kv_proj)
      self.assertEqual(layer.q_proj.shape, (in_dim, q_dim))
      self.assertEqual(layer.kv_proj.shape, (src_dim, 2 * kv_dim))
      self.assertEqual(layer.q_proj.dtype, p_dt)
      self.assertEqual(layer.kv_proj.dtype, p_dt)

    if config.per_dim_scale:
      self.assertIsNotNone(layer.per_dim_scale)
      self.assertEqual(layer.per_dim_scale.shape, (uph,))
      self.assertEqual(layer.per_dim_scale.dtype, p_dt)
    if num_sink_embeddings > 0:
      self.assertIsNotNone(layer.sink_key_embeddings)
      self.assertIsNotNone(layer.sink_value_embeddings)
      self.assertEqual(
          layer.sink_key_embeddings.shape,
          (num_sink_embeddings, num_heads, uph),
      )
      self.assertEqual(
          layer.sink_value_embeddings.shape,
          (num_sink_embeddings, num_kv_heads, uph),
      )
    if use_sink_scalars:
      self.assertIsNotNone(layer.sink_scalars)
      self.assertEqual(layer.sink_scalars.shape, (num_heads,))


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Verifies MLX module exports against `specs.ModuleSpec`."""


class DotProductSelfAttentionTest(
    test_utils.SequenceLayerTest,
    _MlxParamShapeMixin,
    spec.DotProductSelfAttentionTest,
):
  """MLX tests for `DotProductSelfAttention`."""

  def test_bf16_single_rounding_query_scale_literal(self):
    # For units_per_head=192 and zero per_dim_scale in bfloat16,
    # r_softplus_0 / sqrt(192) rounds once to bf16 0x3dd5 (0.10400390625), and
    # multiplying by softplus(bf16(0.0)) gives bf16 0x3d93 (0.07177734375)
    # rather than double-rounded 0x3d94 (0.072265625).
    pds = mx.zeros((192,), dtype=mx.bfloat16)
    vec = attention._query_scale_vector(pds, None, 192, mx.bfloat16)
    assert isinstance(vec, mx.array)
    bits = np.array(mx.view(vec, mx.uint16))
    np.testing.assert_array_equal(
        bits, np.full((192,), 0x3D93, dtype=np.uint16)
    )
    self.assertNotEqual(int(bits[0]), 0x3D94)

  def test_emits_warn_once_about_bypassing_sdpa(self):
    x = self.random_sequence(2, 5, 4, random_mask=True)
    layer = attention.DotProductSelfAttention.Config(
        num_heads=2, units_per_head=4, max_past_horizon=3
    ).make()
    named_layer = attention.DotProductSelfAttention.Config(
        num_heads=2, units_per_head=4, max_past_horizon=3, name='other_attn'
    ).make()
    prev_warned = set(attention._WARNED_EMITS_SDPA)
    self.addCleanup(attention._WARNED_EMITS_SDPA.update, prev_warned)
    self.addCleanup(attention._WARNED_EMITS_SDPA.clear)
    attention._WARNED_EMITS_SDPA.clear()

    with self.assertNoLogs(attention._LOG, level='WARNING'):
      layer.layer(x, training=False)
      state = layer.get_initial_state(2, x.channel_spec, training=False)
      layer.step(x[:, :1], state, training=False)
    self.assertEmpty(attention._WARNED_EMITS_SDPA)

    with self.assertLogs(attention._LOG, level='WARNING') as logs:
      layer.layer_with_emits(x, training=False)
    self.assertLen(logs.records, 1)
    self.assertIn('scaled_dot_product_attention', logs.records[0].getMessage())
    self.assertIn(
        (None, 'emit_attention_weights'), attention._WARNED_EMITS_SDPA
    )
    with self.assertNoLogs(attention._LOG, level='WARNING'):
      layer.step_with_emits(x[:, :1], state, training=False)

    with self.assertLogs(attention._LOG, level='WARNING') as logs:
      named_layer.layer_with_emits(x, training=False)
    self.assertLen(logs.records, 1)
    self.assertIn(
        ('other_attn', 'emit_attention_weights'), attention._WARNED_EMITS_SDPA
    )

  def test_sink_initializers_and_separate_bias_draws(self):
    # Default sink_embeddings_init draws non-zero unit-expected-norm embeddings.
    default_sink_layer = attention.DotProductSelfAttention.Config(
        num_heads=4,
        num_kv_heads=2,
        units_per_head=8,
        max_past_horizon=3,
        num_sink_embeddings=2,
        input_projection=attention.SeparateQueryKeyValueProjection(),
    ).make()
    assert default_sink_layer.sink_key_embeddings is not None
    assert default_sink_layer.sink_value_embeddings is not None
    self.assertGreater(
        float(np.max(np.abs(np.array(default_sink_layer.sink_key_embeddings)))),
        1e-3,
    )
    self.assertGreater(
        float(
            np.max(np.abs(np.array(default_sink_layer.sink_value_embeddings)))
        ),
        1e-3,
    )

    # Custom sink_embeddings_init and sink_scalars_init across all 4 sink
    # configs.
    for emb_layer in (
        attention.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=3,
            max_past_horizon=2,
            num_sink_embeddings=2,
            sink_embeddings_init=initializers.ones_init(),
        ).make(),
        attention.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=3,
            block_size=2,
            max_past_horizon=2,
            num_sink_embeddings=2,
            sink_embeddings_init=initializers.ones_init(),
        ).make(),
        attention.StreamingDotProductAttention.Config(
            source_name='src',
            num_heads=2,
            units_per_head=3,
            max_past_horizon=2,
            num_sink_embeddings=2,
            sink_embeddings_init=initializers.ones_init(),
        ).make(),
        attention.StreamingLocalDotProductAttention.Config(
            source_name='src',
            num_heads=2,
            units_per_head=3,
            block_size=2,
            max_past_horizon=2,
            num_sink_embeddings=2,
            sink_embeddings_init=initializers.ones_init(),
        ).make(),
    ):
      with self.subTest(layer=type(emb_layer).__name__):
        np.testing.assert_array_equal(
            np.array(emb_layer.sink_key_embeddings),
            np.ones((2, 2, 3), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.array(emb_layer.sink_value_embeddings),
            np.ones((2, 2, 3), dtype=np.float32),
        )

    scal_layer = attention.DotProductSelfAttention.Config(
        num_heads=3,
        units_per_head=4,
        max_past_horizon=2,
        use_sink_scalars=True,
        sink_scalars_init=initializers.ones_init(),
    ).make()
    np.testing.assert_array_equal(
        np.array(scal_layer.sink_scalars), np.ones((3,), dtype=np.float32)
    )

    # SeparateQueryKeyValueProjection draws independent q_bias, k_b, and v_b.
    sep_proj = attention.SeparateQueryKeyValueProjection(
        bias_init=initializers.normal(stddev=1.0)
    )
    x = self.random_sequence(1, 2, 4, random_mask=False)
    self_sep = attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=2,
        use_bias=True,
        input_projection=sep_proj,
    ).make()
    self_sep.layer(x, training=False)
    assert self_sep.q_bias is not None and self_sep.kv_bias is not None
    q_b = np.array(self_sep.q_bias)
    k_b = np.array(self_sep.kv_bias[:8])
    v_b = np.array(self_sep.kv_bias[8:])
    self.assertFalse(np.allclose(q_b, k_b))
    self.assertFalse(np.allclose(k_b, v_b))
    self.assertFalse(np.allclose(q_b, v_b))

    cross_sep = attention.DotProductAttention.Config(
        source_name='src',
        num_heads=2,
        units_per_head=4,
        use_bias=True,
        input_projection=sep_proj,
    ).make()
    cross_sep.layer(x, training=False, constants={'src': x})
    assert cross_sep.q_bias is not None and cross_sep.kv_bias is not None
    cq_b = np.array(cross_sep.q_bias)
    ck_b = np.array(cross_sep.kv_bias[:8])
    cv_b = np.array(cross_sep.kv_bias[8:])
    self.assertFalse(np.allclose(cq_b, ck_b))
    self.assertFalse(np.allclose(ck_b, cv_b))

  def test_stacked_projection_glorot_variance(self):
    # For in_features=64, num_heads=8, units_per_head=32 (head_dim=256),
    # stacked Glorot normal has fan_in=64, fan_out=256 -> variance = 2 / 320
    # = 0.00625 (whereas unbatched 2-D concatenation would shrink variance to
    # 2 / (64 + 768) = 0.002404 for QKV or 2 / (64 + 512) = 0.003472 for KV).
    mx.random.seed(0)
    glorot_3d = initializers.glorot_normal(
        in_axis=-3, out_axis=-1, batch_axis=(-2,)
    )
    x = self.random_sequence(1, 2, 64, random_mask=False)
    expected_var = 2.0 / (64 + 256)

    for share_kv, wrong_var in (
        (False, 2.0 / (64 + 3 * 256)),
        (True, 2.0 / (64 + 2 * 256)),
    ):
      with self.subTest(share_kv=share_kv):
        layer = attention.DotProductSelfAttention.Config(
            num_heads=8,
            units_per_head=32,
            max_past_horizon=2,
            input_projection=attention.CombinedQueryKeyValueProjection(
                qkv_kernel_init=glorot_3d, share_kv_projection=share_kv
            ),
        ).make()
        layer.layer(x, training=False)
        assert layer.qkv_proj is not None
        emp_var = float(np.var(np.array(layer.qkv_proj)))
        np.testing.assert_allclose(emp_var, expected_var, rtol=0.08)
        self.assertGreater(abs(emp_var - wrong_var), 0.0015)

    for kv_layer in (
        attention.DotProductSelfAttention.Config(
            num_heads=8,
            units_per_head=32,
            max_past_horizon=2,
            input_projection=attention.QueryAndKeyValueProjection(
                kv_kernel_init=glorot_3d
            ),
        ).make(),
        attention.DotProductAttention.Config(
            source_name='src',
            num_heads=8,
            units_per_head=32,
            input_projection=attention.QueryAndKeyValueProjection(
                kv_kernel_init=glorot_3d
            ),
        ).make(),
    ):
      with self.subTest(layer=type(kv_layer).__name__):
        kv_layer.layer(x, training=False, constants={'src': x})
        assert kv_layer.kv_proj is not None
        emp_var = float(np.var(np.array(kv_layer.kv_proj)))
        np.testing.assert_allclose(emp_var, expected_var, rtol=0.08)
        self.assertGreater(abs(emp_var - 2.0 / (64 + 2 * 256)), 0.0015)

  @parameterized.product(
      horizons=((0, 2), (3, 0), (3, 2)),
      step_block_size=(1, 2, 5),
      with_emits=(False, True),
  )
  def test_fifo_kv_cache_multi_step(
      self,
      horizons: tuple[int, int],
      step_block_size: int,
      with_emits: bool,
  ):
    max_past_horizon, max_future_horizon = horizons
    layer = attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        use_kv_cache_ringbuffer=False,
    ).make()
    x = self.random_sequence(2, 8, 8, random_mask=True)
    self._assert_layer_matches_blocked_step(
        layer, x, block_size=step_block_size, with_emits=with_emits
    )

  @parameterized.product(
      horizons=((2, 0), (3, 2)),
      step_block_size=(1, 2, 3, 5),
      num_kv_heads=(None, 1),
      with_emits=(False, True),
  )
  def test_ringbuffer_kv_cache_multi_step(
      self,
      horizons: tuple[int, int],
      step_block_size: int,
      num_kv_heads: int | None,
      with_emits: bool,
  ):
    # Verifies MLX multi-frame ringbuffer steps, including wrap-around across
    # buffer boundaries and step_block_size > kv_buffer_size.
    max_past_horizon, max_future_horizon = horizons
    proj = (
        attention.SeparateQueryKeyValueProjection()
        if num_kv_heads is not None
        else attention.CombinedQueryKeyValueProjection()
    )
    layer = attention.DotProductSelfAttention.Config(
        num_heads=2,
        num_kv_heads=num_kv_heads,
        units_per_head=4,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        input_projection=proj,
        use_kv_cache_ringbuffer=True,
    ).make()
    x = self.random_sequence(2, 11, 6, random_mask=True)
    self._assert_layer_matches_blocked_step(
        layer, x, block_size=step_block_size, with_emits=with_emits
    )

  def test_builtin_attention_dropout_rate_in_training(self):
    layer = attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=4,
        attention_probabilities_dropout_rate=1.0,
    ).make()
    x = self.random_sequence(2, 5, 4, random_mask=False)
    y_eval = layer.layer(x, training=False)
    y_train = layer.layer(x, training=True)
    np.testing.assert_allclose(np.array(y_train.values), 0.0, atol=1e-6)
    self.assertGreater(float(np.max(np.abs(np.array(y_eval.values)))), 1e-4)

  def test_zero_query_scale_with_sink_embeddings(self):
    # Fused SDPA scales k instead of dividing sink_k by the query scale, so
    # both query_scale == 0.0 and underflowed per_dim_scale stay on fused SDPA
    # with finite outputs and gradients.
    x = self.random_sequence(2, 5, 6, random_mask=True)
    for label, query_scale, per_dim_scale in (
        ('zero_query_scale', 0.0, False),
        ('underflow_per_dim_scale', None, True),
    ):
      with self.subTest(case=label):
        layer = attention.DotProductSelfAttention.Config(
            num_heads=4,
            num_kv_heads=2,
            units_per_head=4,
            max_past_horizon=3,
            query_scale=query_scale,
            per_dim_scale=per_dim_scale,
            num_sink_embeddings=2,
            input_projection=attention.SeparateQueryKeyValueProjection(),
        ).make()
        if per_dim_scale:
          layer.per_dim_scale = mx.full((4,), -100.0, dtype=mx.float32)
        y_emits, _ = layer.layer_with_emits(x, training=False)

        with mock.patch.object(
            mx.fast,
            'scaled_dot_product_attention',
            wraps=mx.fast.scaled_dot_product_attention,
        ) as sdpa_mock:
          y = layer.layer(x, training=False)
          self.assertEqual(sdpa_mock.call_count, 1)
          self.assertTrue(np.isfinite(np.array(y.values)).all())
          self.assertSequencesClose(y, y_emits, atol=1e-5, rtol=1e-5)

          orig_sk = layer.sink_key_embeddings
          orig_sv = layer.sink_value_embeddings
          assert orig_sk is not None and orig_sv is not None

          def loss_fn(
              vals: mx.array,
              sk: mx.array,
              sv: mx.array,
              attn_layer: attention.DotProductSelfAttention = layer,
          ) -> mx.array:
            attn_layer.sink_key_embeddings = sk
            attn_layer.sink_value_embeddings = sv
            out = attn_layer.layer(types.Sequence(vals, x.mask), training=True)
            return mx.sum(out.mask_invalid().values ** 2)

          sdpa_mock.reset_mock()
          try:
            loss, grads = mx.value_and_grad(loss_fn, argnums=(0, 1, 2))(
                x.values, orig_sk, orig_sv
            )
            mx.eval(loss, *grads)
          finally:
            layer.sink_key_embeddings = orig_sk
            layer.sink_value_embeddings = orig_sv
          self.assertEqual(sdpa_mock.call_count, 1)
          self.assertTrue(np.isfinite(np.array(loss)).all())
          for g in grads:
            self.assertTrue(np.isfinite(np.array(g)).all())
          self.assertTrue(np.any(np.array(grads[2]) != 0.0))

  def test_ringbuffer_step_with_empty_batch(self):
    layer = attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        use_kv_cache_ringbuffer=True,
    ).make()
    x = self.random_sequence(0, 2, 4)
    state = layer.get_initial_state(0, x.channel_spec, training=False)
    y, _ = layer.step(x, state, training=False)
    self.assertEqual(y.shape, (0, 2, 2, 4))
    _, _, emits = layer.step_with_emits(x, state, training=False)
    self.assertEqual(emits.probabilities.shape, (0, 2, 2, 5))

  @parameterized.parameters(1, 3)
  def test_ringbuffer_step_with_per_batch_time_steps(self, step_size: int):
    # Warming batch items up for 2 and 5 frames leaves their write cursors at
    # 2 and 1 (after wraparound) in the 4-frame buffer, so one batched step
    # must apply a different visibility window and write position per item.
    layer = attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        max_future_horizon=1,
        use_kv_cache_ringbuffer=True,
    ).make()
    x = self.random_sequence(2, 5 + step_size, 6, random_mask=True)
    inputs, states = [], []
    for i, warmup in enumerate((2, 5)):
      x_i = x[i : i + 1]
      state = layer.get_initial_state(1, x.channel_spec, training=False)
      _, state = layer.step(x_i[:, :warmup], state, training=False)
      inputs.append(x_i[:, warmup : warmup + step_size])
      states.append(state)

    x_batch = types.Sequence(
        mx.concatenate([s.values for s in inputs], axis=0),
        mx.concatenate([s.mask for s in inputs], axis=0),
    )
    state_batch = mlx.utils.tree_map(
        lambda *leaves: mx.concatenate(list(leaves), axis=0), *states
    )
    y_batch, _ = layer.step(x_batch, state_batch, training=False)
    y_emits_batch, state_out, emits_batch = layer.step_with_emits(
        x_batch, state_batch, training=False
    )
    for i, (x_i, state_i) in enumerate(zip(inputs, states)):
      with self.subTest(batch_item=i):
        y_i, state_out_i, emits_i = layer.step_with_emits(
            x_i, state_i, training=False
        )
        self.assertSequencesClose(y_batch[i : i + 1], y_i)
        self.assertSequencesClose(y_emits_batch[i : i + 1], y_i)
        self.assertSequencesClose(
            emits_batch.probabilities[i : i + 1], emits_i.probabilities
        )
        for (_, batched), (_, single) in zip(
            mlx.utils.tree_flatten(state_out),
            mlx.utils.tree_flatten(state_out_i),
            strict=True,
        ):
          np.testing.assert_array_equal(
              np.array(batched[i : i + 1]), np.array(single)
          )

  def test_all_masked_manual_attention_is_finite(self):
    # Masking logits with -1e9 overflows float16 (max 65504) to -inf unless
    # clamped to finfo.max.
    for compute_dtype in (mx.float16, mx.bfloat16, mx.float32):
      for zero_fully_masked in (False, True):
        with self.subTest(
            compute_dtype=compute_dtype, zero_fully_masked=zero_fully_masked
        ):
          layer = attention.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=3,
              attention_logits_soft_cap=30.0,
              zero_fully_masked=zero_fully_masked,
              param_dtype=compute_dtype,
              compute_dtype=compute_dtype,
          ).make()
          x = types.Sequence(
              mx.ones((2, 4, 8), dtype=compute_dtype),
              mx.zeros((2, 4), dtype=mx.bool_),
          )
          y, emits = layer.layer_with_emits(x, training=False)
          self.assertTrue(
              np.isfinite(np.array(y.values.astype(mx.float32))).all()
          )
          self.assertTrue(
              np.isfinite(
                  np.array(emits.probabilities.values.astype(mx.float32))
              ).all()
          )

          state = layer.get_initial_state(2, x.channel_spec, training=False)
          y_step, _, step_emits = layer.step_with_emits(
              x[:, :2], state, training=False
          )
          self.assertTrue(
              np.isfinite(np.array(y_step.values.astype(mx.float32))).all()
          )
          self.assertTrue(
              np.isfinite(
                  np.array(step_emits.probabilities.values.astype(mx.float32))
              ).all()
          )

          def loss_fn(
              vals: mx.array,
              attn_layer: attention.DotProductSelfAttention = layer,
              seq_mask: mx.array = x.mask,
          ) -> mx.array:
            out, out_emits = attn_layer.layer_with_emits(
                types.Sequence(vals, seq_mask), training=True
            )
            return mx.sum(out.values.astype(mx.float32)) + mx.sum(
                out_emits.probabilities.values.astype(mx.float32)
            )

          loss, grad_x = mx.value_and_grad(loss_fn)(x.values)
          mx.eval(loss, grad_x)
          self.assertTrue(np.isfinite(np.array(loss.astype(mx.float32))).all())
          self.assertTrue(
              np.isfinite(np.array(grad_x.astype(mx.float32))).all()
          )

  @parameterized.named_parameters(
      dict(testcase_name='per_dim_scale'),
      dict(testcase_name='sink_embeddings', num_sink_embeddings=2),
      dict(testcase_name='sink_scalars', use_sink_scalars=True),
  )
  def test_legacy_numerics(
      self, num_sink_embeddings: int = 0, use_sink_scalars: bool = False
  ):
    dtype = mx.bfloat16
    units_per_head = 8
    legacy_layer = attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=units_per_head,
        max_past_horizon=4,
        per_dim_scale=True,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
        sink_scalars_init=initializers.normal(stddev=1.0),
        param_dtype=dtype,
        compute_dtype=dtype,
        _legacy_numerics=True,
    ).make()
    q_key, k_key, v_key, pds_key = mx.random.split(mx.random.key(0), 4)
    pds = mx.random.normal((units_per_head,), key=pds_key).astype(dtype)
    legacy_layer.per_dim_scale = pds
    layer = legacy_layer.config.copy(_legacy_numerics=False).make()
    layer.update(legacy_layer.parameters())
    q, k, v = (
        mx.random.normal((2, 5, 2, units_per_head), key=key).astype(dtype)
        for key in (q_key, k_key, v_key)
    )

    def reference(legacy: bool) -> np.ndarray:
      """Old (legacy) or current attention formula on [B, H, T, D] arrays."""
      q_t, k_t, v_t = (mx.transpose(a, (0, 2, 1, 3)) for a in (q, k, v))
      r = 1.442695041 * (1.0 / math.sqrt(units_per_head))
      if legacy:
        scale = r * mx.log1p(mx.exp(pds))
      else:
        scale = mx.array(r, dtype=dtype) * mx.logaddexp(mx.zeros_like(pds), pds)
      sink_k = legacy_layer.sink_key_embeddings
      sink_v = legacy_layer.sink_value_embeddings
      sink_scalars = legacy_layer.sink_scalars
      if sink_k is not None and sink_v is not None:
        sink_k = mx.broadcast_to(
            mx.transpose(sink_k, (1, 0, 2))[None],
            (2, 2, num_sink_embeddings, units_per_head),
        )
        sink_v = mx.broadcast_to(
            mx.transpose(sink_v, (1, 0, 2))[None],
            (2, 2, num_sink_embeddings, units_per_head),
        )
        if legacy:
          q_t = q_t * scale
          sink_k = sink_k / scale
        else:
          k_t = k_t * scale
        k_t = mx.concatenate([sink_k, k_t], axis=2)
        v_t = mx.concatenate([sink_v, v_t], axis=2)
      else:
        q_t = q_t * scale
      if legacy and sink_scalars is not None:
        logits = mx.matmul(q_t, mx.transpose(k_t, (0, 1, 3, 2)))
        sink_logits = mx.broadcast_to(
            sink_scalars[None, :, None, None], (2, 2, 5, 1)
        )
        logits = mx.concatenate([sink_logits, logits], axis=-1)
        weights = mx.softmax(logits.astype(mx.float32), axis=-1).astype(dtype)
        v_t = mx.concatenate(
            [mx.zeros((2, 2, 1, units_per_head), dtype), v_t], axis=2
        )
        context = mx.matmul(weights, v_t)
      else:
        context = mx.fast.scaled_dot_product_attention(
            q_t, k_t, v_t, scale=1.0, sinks=sink_scalars
        )
      return np.array(mx.transpose(context, (0, 2, 1, 3)).astype(mx.float32))

    contexts: dict[bool, np.ndarray] = {}
    for legacy, attn_layer in ((True, legacy_layer), (False, layer)):
      with self.subTest(legacy=legacy):
        context, _ = attn_layer._compute_attention(
            q, k, v, None, emit_attention_weights=False, training=False
        )
        contexts[legacy] = np.array(context.astype(mx.float32))
        np.testing.assert_array_equal(contexts[legacy], reference(legacy))
    # Negative control: bfloat16 rounding separates the two formulas.
    self.assertFalse(np.array_equal(contexts[True], contexts[False]))

  def test_build_reentry_feature_dim_mismatch_raises(self):
    x8 = self.random_sequence(1, 3, 8, random_mask=False)
    x6 = self.random_sequence(1, 3, 6, random_mask=False)
    for proj in (
        attention.CombinedQueryKeyValueProjection(),
        attention.SeparateQueryKeyValueProjection(),
    ):
      with self.subTest(proj=type(proj).__name__):
        self_layer = attention.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=2,
            input_projection=proj,
        ).make()
        self_layer.layer(x8, training=False)
        self_state = self_layer.get_initial_state(
            1, x8.channel_spec, training=False
        )
        with self.assertRaisesRegex(ValueError, 'input feature dimension'):
          self_layer.layer(x6, training=False)
        with self.assertRaisesRegex(ValueError, 'input feature dimension'):
          self_layer.step(x6[:, :1], self_state, training=False)

    cross_layer = attention.DotProductAttention.Config(
        source_name='src',
        num_heads=2,
        units_per_head=4,
    ).make()
    cross_layer.layer(x8, training=False, constants={'src': x6})
    with self.assertRaisesRegex(ValueError, 'input feature dimension'):
      cross_layer.layer(x6, training=False, constants={'src': x6})
    with self.assertRaisesRegex(ValueError, 'source feature dimension'):
      cross_layer.layer(x8, training=False, constants={'src': x8})
    # DotProductAttention.step caches K/V in state and permits constants=None.
    state = cross_layer.get_initial_state(
        1, x8.channel_spec, training=False, constants={'src': x6}
    )
    y_step, _ = cross_layer.step(x8[:, :1], state, training=False)
    self.assertEqual(y_step.shape, (1, 1, 2, 4))


class LocalDotProductSelfAttentionTest(
    test_utils.SequenceLayerTest,
    _MlxParamShapeMixin,
    spec.LocalDotProductSelfAttentionTest,
):
  """MLX tests for `LocalDotProductSelfAttention`."""

  @parameterized.parameters(1, 2)
  def test_local_gqa_matches_mha_with_tiled_kv(self, num_kv_heads: int):
    # Verifies Grouped Query Attention on LocalDotProductSelfAttention matches
    # MHA with repeated KV heads in both layer() and step().
    num_heads = 4
    units_per_head = 3
    num_groups = num_heads // num_kv_heads
    gqa_layer = attention.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        block_size=2,
        max_past_horizon=3,
        max_future_horizon=1,
        num_kv_heads=num_kv_heads,
        use_bias=True,
        per_dim_scale=True,
        input_projection=attention.SeparateQueryKeyValueProjection(),
    ).make()
    self.assertNotIsInstance(gqa_layer, attention.DotProductSelfAttention)
    mha_layer = attention.LocalDotProductSelfAttention.Config(
        num_heads=num_heads,
        units_per_head=units_per_head,
        block_size=2,
        max_past_horizon=3,
        max_future_horizon=1,
        use_bias=True,
        per_dim_scale=True,
        input_projection=attention.SeparateQueryKeyValueProjection(),
    ).make()

    x = self.random_sequence(2, 9, 5, random_mask=True)
    y_gqa_layer = gqa_layer.layer(x, training=False)
    _ = mha_layer.layer(x, training=False)

    assert gqa_layer.q_proj is not None and gqa_layer.kv_proj is not None
    assert gqa_layer.q_bias is not None and gqa_layer.kv_bias is not None
    assert gqa_layer.per_dim_scale is not None
    kv_dim = num_kv_heads * units_per_head
    k_w = gqa_layer.kv_proj[:, :kv_dim].reshape(5, num_kv_heads, units_per_head)
    v_w = gqa_layer.kv_proj[:, kv_dim:].reshape(5, num_kv_heads, units_per_head)
    k_w_rep = mx.repeat(k_w, num_groups, axis=1).reshape(
        5, num_heads * units_per_head
    )
    v_w_rep = mx.repeat(v_w, num_groups, axis=1).reshape(
        5, num_heads * units_per_head
    )
    k_b = gqa_layer.kv_bias[:kv_dim].reshape(num_kv_heads, units_per_head)
    v_b = gqa_layer.kv_bias[kv_dim:].reshape(num_kv_heads, units_per_head)
    k_b_rep = mx.repeat(k_b, num_groups, axis=0).reshape(
        num_heads * units_per_head
    )
    v_b_rep = mx.repeat(v_b, num_groups, axis=0).reshape(
        num_heads * units_per_head
    )
    mha_layer.q_proj = gqa_layer.q_proj
    mha_layer.q_bias = gqa_layer.q_bias
    mha_layer.kv_proj = mx.concatenate([k_w_rep, v_w_rep], axis=-1)
    mha_layer.kv_bias = mx.concatenate([k_b_rep, v_b_rep], axis=-1)
    mha_layer.per_dim_scale = gqa_layer.per_dim_scale

    y_mha_layer = mha_layer.layer(x, training=False)
    self.assertSequencesClose(y_gqa_layer, y_mha_layer, atol=1e-5, rtol=1e-5)

    x_padded = x.pad_time(0, gqa_layer.input_latency, valid=False)
    y_gqa_step = self._step_sequence_manually(gqa_layer, x_padded)[
        :, gqa_layer.output_latency :
    ]
    y_mha_step = self._step_sequence_manually(mha_layer, x_padded)[
        :, mha_layer.output_latency :
    ]
    self.assertSequencesClose(y_gqa_step, y_mha_step, atol=1e-5, rtol=1e-5)
    self.assertSequencesClose(y_gqa_layer, y_gqa_step, atol=1e-4, rtol=1e-4)

  def test_custom_attention_probabilities_dropout(self):
    base = attention.LocalDotProductSelfAttention.Config(
        num_heads=2, units_per_head=4, block_size=2, max_past_horizon=3
    ).make()
    dropout_config = _HalvingDropout.Config()
    layer = base.config.copy(
        experimental_attention_probabilities_dropout_config=dropout_config
    ).make()
    dropout = layer.attention_probabilities_dropout
    self.assertIsInstance(dropout, _HalvingDropout)
    assert isinstance(dropout, _HalvingDropout)

    x = self.random_sequence(2, 8, 8, random_mask=True)
    y_base = base.layer(x, training=False)
    layer.layer(x, training=False)
    layer.update(base.parameters())

    y = self.verify_contract(layer, x, training=False)
    self.assertSequencesClose(y, y_base.apply_values(lambda v: 0.5 * v))
    self.assertEqual(set(dropout.training_flags), {False})

    layer.layer(x, training=True)
    self.assertTrue(dropout.training_flags[-1])
    state = layer.get_initial_state(2, x.channel_spec, training=True)
    layer.step(x[:, :1], state, training=True)
    self.assertTrue(dropout.training_flags[-1])

    constants = {'dropout_alpha': mx.array(0.5)}
    layer.layer(x, training=False, constants=constants)
    self.assertIs(dropout.constants_seen[-1], constants)
    state = layer.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    layer.step(x[:, :1], state, training=False, constants=constants)
    self.assertIs(dropout.constants_seen[-1], constants)
    layer.layer(x, training=False)
    self.assertIsNone(dropout.constants_seen[-1])

  def test_sink_scalars_uses_fused_sdpa(self):
    x_f32 = self.random_sequence(2, 6, 8, random_mask=True)
    for dtype, tol in (
        (mx.float32, 1e-5),
        (mx.bfloat16, 2e-2),
        (mx.float16, 5e-3),
    ):
      for training in (False, True):
        with self.subTest(dtype=dtype, training=training):
          layer = attention.LocalDotProductSelfAttention.Config(
              num_heads=4,
              num_kv_heads=2,
              units_per_head=8,
              block_size=2,
              max_past_horizon=4,
              use_sink_scalars=True,
              param_dtype=dtype,
              compute_dtype=dtype,
              input_projection=attention.SeparateQueryKeyValueProjection(),
          ).make()
          x = types.Sequence(x_f32.values.astype(dtype), x_f32.mask)
          y_emits, _ = layer.layer_with_emits(x, training=training)

          with mock.patch.object(
              mx.fast,
              'scaled_dot_product_attention',
              wraps=mx.fast.scaled_dot_product_attention,
          ) as sdpa_mock:
            y = layer.layer(x, training=training)
            self.assertEqual(sdpa_mock.call_count, 1)
            sinks = sdpa_mock.call_args.kwargs['sinks']
            self.assertIsNotNone(sinks)
            self.assertEqual(sinks.shape, (4,))
            self.assertEqual(sinks.dtype, dtype)
            self.assertSequencesClose(y, y_emits, atol=tol, rtol=tol)

            sdpa_mock.reset_mock()
            state = layer.get_initial_state(
                2, x.channel_spec, training=training
            )
            y_step, _ = layer.step(x[:, :2], state, training=training)
            self.assertEqual(sdpa_mock.call_count, 1)
            step_sinks = sdpa_mock.call_args.kwargs['sinks']
            self.assertIsNotNone(step_sinks)
            self.assertEqual(step_sinks.shape, (4,))

            if training:
              orig_sinks = layer.sink_scalars
              assert orig_sinks is not None

              def loss_fn(
                  vals: mx.array,
                  sink_s: mx.array,
                  attn_layer: attention.LocalDotProductSelfAttention = layer,
                  seq_mask: mx.array = x.mask,
              ) -> mx.array:
                attn_layer.sink_scalars = sink_s
                out = attn_layer.layer(
                    types.Sequence(vals, seq_mask), training=True
                )
                return mx.sum(out.mask_invalid().values.astype(mx.float32) ** 2)

              sdpa_mock.reset_mock()
              try:
                loss, grads = mx.value_and_grad(loss_fn, argnums=(0, 1))(
                    x.values, orig_sinks
                )
                mx.eval(loss, *grads)
              finally:
                layer.sink_scalars = orig_sinks
              self.assertEqual(sdpa_mock.call_count, 1)
              self.assertTrue(np.isfinite(np.array(loss)).all())
              for g in grads:
                self.assertTrue(
                    np.isfinite(np.array(g.astype(mx.float32))).all()
                )

          y_step_emits, _, _ = layer.step_with_emits(
              x[:, :2], state, training=training
          )
          self.assertSequencesClose(y_step, y_step_emits, atol=tol, rtol=tol)

  def _sink_gqa_local_layer(self) -> attention.LocalDotProductSelfAttention:
    return attention.LocalDotProductSelfAttention.Config(
        num_heads=4,
        num_kv_heads=2,
        units_per_head=4,
        block_size=3,
        max_past_horizon=4,
        max_future_horizon=2,
        num_sink_embeddings=2,
        input_projection=attention.SeparateQueryKeyValueProjection(),
    ).make()

  def test_blocked_local_attention_folds_blocks_into_sdpa_batch(self):
    # T=7 with block_size=3 pads to N=3 blocks of width W=4+3+2=9, folding
    # (B, N) into batch=6 on the fused SDPA call.
    layer = self._sink_gqa_local_layer()
    x = self.random_sequence(2, 7, 6, random_mask=True)
    with mock.patch.object(
        mx.fast,
        'scaled_dot_product_attention',
        wraps=mx.fast.scaled_dot_product_attention,
    ) as sdpa_mock:
      y = layer.layer(x, training=False)
      self.assertEqual(sdpa_mock.call_count, 1)
      q_arg, k_arg, _ = sdpa_mock.call_args.args[:3]
      self.assertEqual(q_arg.shape, (6, 4, 3, 4))
      # k_arg repeats KV heads for sink embeddings and prepends 2 sinks: 9+2=11.
      self.assertEqual(k_arg.shape, (6, 4, 11, 4))

    y_emits, emits = layer.layer_with_emits(x, training=False)
    self.assertEqual(emits.probabilities.shape, (2, 7, 4, 11))
    self.assertSequencesClose(y, y_emits, atol=1e-5, rtol=1e-5)
    self._assert_layer_matches_blocked_step(
        layer, x, block_size=3, with_emits=True
    )

  def test_blocked_local_attention_empty_input(self):
    # T == 0 returns empty context and [B, 0, H, W + num_sinks] probabilities.
    layer = self._sink_gqa_local_layer()
    x = self.random_sequence(2, 0, 6, random_mask=False)
    y, emits = layer.layer_with_emits(x, training=False)
    self.assertEqual(y.shape, (2, 0, 4, 4))
    self.assertEqual(emits.probabilities.shape, (2, 0, 4, 11))

  @parameterized.parameters((1, 2), (3, 0))
  def test_zero_fully_masked_horizons(self, past_h: int, fut_h: int):
    layer = attention.LocalDotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        block_size=2,
        max_past_horizon=past_h,
        max_future_horizon=fut_h,
        zero_fully_masked=True,
    ).make()
    x = self.random_sequence(2, 5, 6, random_mask=True)
    self.verify_contract(layer, x, training=False)

  def _local_attention_inputs(
      self,
  ) -> tuple[attention.LocalDotProductSelfAttention, mx.array, mx.array]:
    """Returns an MHA local layer and random [2, 5, 2, 4] queries and keys."""
    layer = attention.LocalDotProductSelfAttention.Config(
        num_heads=2, units_per_head=4, block_size=2, max_past_horizon=2
    ).make()
    q_key, kv_key = mx.random.split(mx.random.key(0))
    return (
        layer,
        mx.random.normal((2, 5, 2, 4), key=q_key),
        mx.random.normal((2, 5, 2, 4), key=kv_key),
    )

  @parameterized.parameters((0, 2), (2, 0), (0, 0))
  def test_compute_local_attention_emits_match_fused(
      self, past_h: int, fut_h: int
  ):
    layer, q, kv = self._local_attention_inputs()
    attend = functools.partial(
        layer._compute_local_attention,
        q,
        kv,
        kv,
        mx.ones((2, 5), dtype=mx.bool_),
        block_size=2,
        max_past_horizon=past_h,
        max_future_horizon=fut_h,
        training=False,
    )
    ctx, probs = attend(emit_attention_weights=True)
    ctx_fast, _ = attend(emit_attention_weights=False)
    assert isinstance(probs, mx.array)
    self.assertEqual(probs.shape, (2, 5, 2, past_h + 2 + fut_h))
    np.testing.assert_allclose(
        np.array(ctx_fast), np.array(ctx), atol=1e-5, rtol=1e-5
    )

  def test_compute_local_attention_get_logits_fn_matches_default(self):
    layer, q, kv = self._local_attention_inputs()
    attend = functools.partial(
        layer._compute_local_attention,
        q,
        kv,
        kv,
        mx.ones((2, 5), dtype=mx.bool_),
        block_size=2,
        max_past_horizon=2,
        max_future_horizon=1,
        emit_attention_weights=True,
        training=False,
    )
    ctx, probs = attend()
    # get_logits_fn maps [B, N, W, H, D] query and [B, N, C, H, D] key blocks
    # to [B, H, N, W, C] logits.
    ctx_custom, probs_custom = attend(
        get_logits_fn=lambda qb, kb: mx.einsum('bnqhd,bnkhd->bhnqk', qb, kb)
    )
    assert isinstance(probs, mx.array)
    assert isinstance(probs_custom, mx.array)
    self.assertEqual(probs_custom.shape, (2, 5, 2, 5))
    np.testing.assert_allclose(
        np.array(ctx_custom), np.array(ctx), atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.array(probs_custom), np.array(probs), atol=1e-6, rtol=1e-6
    )

  def test_compute_local_attention_get_logits_fn_with_gqa_raises(self):
    layer = self._sink_gqa_local_layer()
    with self.assertRaisesRegex(
        NotImplementedError,
        r'get_logits_fn is incompatible with num_heads=4 != num_kv_heads=2',
    ):
      layer._compute_local_attention(
          mx.ones((2, 5, 4, 4)),
          mx.ones((2, 5, 2, 4)),
          mx.ones((2, 5, 2, 4)),
          mx.ones((2, 5), dtype=mx.bool_),
          block_size=3,
          max_past_horizon=4,
          max_future_horizon=2,
          emit_attention_weights=False,
          training=False,
          get_logits_fn=lambda qb, kb: mx.zeros((2, 2, 3, 4, 9)),
      )

  def test_compute_local_attention_mismatched_lengths_raises(self):
    layer, q, kv = self._local_attention_inputs()
    with self.assertRaisesRegex(
        ValueError,
        r'Expected queries\.shape\[1\]=5 to match keys\.shape\[1\]=4',
    ):
      layer._compute_local_attention(
          q,
          kv[:, :4],
          kv[:, :4],
          mx.ones((2, 4), dtype=mx.bool_),
          block_size=2,
          max_past_horizon=2,
          max_future_horizon=0,
          emit_attention_weights=False,
          training=False,
      )


class DotProductAttentionTest(
    test_utils.SequenceLayerTest,
    _MlxParamShapeMixin,
    spec.DotProductAttentionTest,
):
  """MLX tests for `DotProductAttention`."""

  @staticmethod
  def _masked_f32(seq: types.Sequence) -> np.ndarray:
    return np.array(seq.mask_invalid().values.astype(mx.float32))

  @parameterized.named_parameters(
      # bfloat16 queries promote with a float32 source to float32.
      dict(
          testcase_name='f32_source',
          source_dtype=mx.float32,
          compute_dtype=None,
          expected_dtype=mx.float32,
      ),
      # bfloat16 and float16 promote to float32 (as in JAX).
      dict(
          testcase_name='f16_source',
          source_dtype=mx.float16,
          compute_dtype=None,
          expected_dtype=mx.float32,
      ),
      # An explicit compute_dtype overrides source promotion.
      dict(
          testcase_name='f32_source_bf16_compute',
          source_dtype=mx.float32,
          compute_dtype=mx.bfloat16,
          expected_dtype=mx.bfloat16,
      ),
      dict(
          testcase_name='f16_source_bf16_compute',
          source_dtype=mx.float16,
          compute_dtype=mx.bfloat16,
          expected_dtype=mx.bfloat16,
      ),
  )
  def test_output_dtype_promotes_source_dtype(
      self, source_dtype, compute_dtype, expected_dtype
  ):
    l = attention.DotProductAttention.Config(
        source_name='source',
        num_heads=2,
        units_per_head=3,
        compute_dtype=compute_dtype,
        param_dtype=mx.bfloat16,
    ).make()
    x = self.random_sequence(2, 4, 5, dtype=mx.bfloat16)
    constants = {'source': self.random_sequence(2, 6, 3, dtype=source_dtype)}

    self.assertEqual(l.get_output_dtype(mx.bfloat16), mx.bfloat16)
    self.assertEqual(l.get_output_dtype(mx.bfloat16, constants={}), mx.bfloat16)
    self.assertEqual(
        l.get_output_dtype(mx.bfloat16, constants=constants), expected_dtype
    )
    y_layer = l.layer(x, training=False, constants=constants)
    self.assertEqual(y_layer.dtype, expected_dtype)

    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    y_step, _ = l.step(x, state, training=False, constants=constants)
    self.assertEqual(y_step.dtype, expected_dtype)
    np.testing.assert_allclose(
        self._masked_f32(y_step),
        self._masked_f32(y_layer),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_output_dtype_with_subnetworks(self):
    # Stateful query_network receives bfloat16 projected queries even when a
    # float32 source promotes the attention output to float32.
    l = attention.DotProductAttention.Config(
        source_name='source',
        num_heads=2,
        units_per_head=4,
        query_network=sl.Delay.Config(length=1),
        param_dtype=mx.bfloat16,
    ).make()
    x = self.random_sequence(2, 4, 5, dtype=mx.bfloat16)
    constants = {'source': self.random_sequence(2, 6, 3, dtype=mx.float32)}
    self.assertEqual(l.get_output_dtype(mx.bfloat16), mx.bfloat16)
    self.assertEqual(
        l.get_output_dtype(mx.bfloat16, constants=constants), mx.float32
    )
    y_layer = l.layer(x, training=False, constants=constants)
    self.assertEqual(y_layer.dtype, mx.float32)
    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    y_step, _ = l.step(x, state, training=False, constants=constants)
    self.assertEqual(y_step.dtype, mx.float32)
    np.testing.assert_allclose(
        self._masked_f32(y_step),
        self._masked_f32(y_layer[:, : x.shape[1]]),
        rtol=1e-2,
        atol=1e-2,
    )

    # Value network casting to float32 promotes output dtype from bfloat16.
    l_cast = attention.DotProductAttention.Config(
        source_name='source',
        num_heads=2,
        units_per_head=4,
        value_network=simple.Cast.Config(dtype=mx.float32),
        param_dtype=mx.bfloat16,
    ).make()
    bf16_constants = {
        'source': self.random_sequence(2, 6, 3, dtype=mx.bfloat16)
    }
    self.assertEqual(
        l_cast.get_output_dtype(mx.bfloat16, constants=bf16_constants),
        mx.float32,
    )
    self.assertEqual(
        l_cast.layer(x, training=False, constants=bf16_constants).dtype,
        mx.float32,
    )


class StreamingDotProductAttentionTest(
    test_utils.SequenceLayerTest,
    _MlxParamShapeMixin,
    spec.StreamingDotProductAttentionTest,
):
  """MLX tests for `StreamingDotProductAttention`."""

  @parameterized.product(
      step_block_size=(1, 2, 4),
      with_emits=(False, True),
      zero_fully_masked=(False, True),
  )
  def test_ringbuffer_kv_cache_multi_step(
      self,
      step_block_size: int,
      with_emits: bool,
      zero_fully_masked: bool,
  ):
    layer = attention.StreamingDotProductAttention.Config(
        source_name='source',
        num_heads=2,
        units_per_head=4,
        max_past_horizon=2,
        max_future_horizon=1,
        zero_fully_masked=zero_fully_masked,
        use_kv_cache_ringbuffer=True,
    ).make()
    x = self.random_sequence(2, 9, 5, random_mask=True)
    if zero_fully_masked:
      src = self.random_sequence(2, 9, 4, random_mask=True)
    else:
      src = types.Sequence(
          self.random_sequence(2, 9, 4, random_mask=False).values, x.mask
      ).mask_invalid()
    self._assert_layer_matches_blocked_step(
        layer,
        x,
        block_size=step_block_size,
        with_emits=with_emits,
        constants={'source': src},
        stream_constants=True,
    )

  def test_get_initial_state_with_unrelated_constants(self):
    # Like JAX, get_initial_state only reads source_name when it is present.
    x = self.random_sequence(2, 3, 5)
    for config in (
        attention.StreamingDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            max_past_horizon=2,
        ),
        attention.StreamingLocalDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            block_size=2,
            max_past_horizon=2,
        ),
    ):
      with self.subTest(layer=type(config).__qualname__):
        state = config.make().get_initial_state(
            2, x.channel_spec, training=False, constants={'other': x}
        )
        kv_buf_k, _, kv_buf_mask, time_step = state[:4]
        self.assertEqual(kv_buf_k.shape, (2, 2, 2, 4))
        np.testing.assert_array_equal(np.array(kv_buf_mask), False)
        np.testing.assert_array_equal(np.array(time_step), [0, 0])


class StreamingLocalDotProductAttentionTest(
    test_utils.SequenceLayerTest,
    _MlxParamShapeMixin,
    spec.StreamingLocalDotProductAttentionTest,
):
  """MLX tests for `StreamingLocalDotProductAttention`."""

  def test_layer_with_emits_mask_changing_subnetworks(self):
    class _MaskTimestepsLayer(
        types.PreservesShape, types.PreservesType, types.SequenceLayer
    ):
      """Invalidates `t % period == invalid_remainder` in layer and step."""

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        period: int = 2
        invalid_remainder: int = 0
        name: str | None = None

        @override
        def make(self) -> '_MaskTimestepsLayer':
          return _MaskTimestepsLayer(self)

      config: Config

      def __init__(self, config: Config):
        super().__init__()
        self.config = config

      @property
      @override
      def receptive_field_per_step(
          self,
      ) -> dict[int, types.ReceptiveField]:
        return {0: (0, 0)}

      @override
      def get_initial_state(
          self,
          batch_size: int,
          input_spec: types.ChannelSpec,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.State:
        del input_spec, training, constants
        return mx.zeros((batch_size, 1), dtype=mx.int32)

      @override
      @types.check_layer
      def layer(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.Sequence:
        del training, constants
        t = mx.arange(x.shape[1], dtype=mx.int32)[None, :]
        valid = t % self.config.period != self.config.invalid_remainder
        return types.Sequence(x.values, x.mask & valid).mask_invalid()

      @override
      @types.check_step
      def step(
          self,
          x: types.Sequence,
          state: types.State,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> tuple[types.Sequence, types.State]:
        del training, constants
        t = state + mx.arange(x.shape[1], dtype=mx.int32)[None, :]
        valid = t % self.config.period != self.config.invalid_remainder
        return (
            types.Sequence(x.values, x.mask & valid).mask_invalid(),
            state + x.shape[1],
        )

    x = types.Sequence(
        self.random_sequence(2, 6, 8, random_mask=False).values,
        mx.ones((2, 6), dtype=mx.bool_),
    )
    src = types.Sequence(
        self.random_sequence(2, 6, 8, random_mask=False).values,
        mx.ones((2, 6), dtype=mx.bool_),
    )
    consts = {'source': src}
    mask_even = _MaskTimestepsLayer.Config(period=2, invalid_remainder=0)
    for config in (
        attention.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            query_network=mask_even,
            value_network=mask_even,
        ),
        attention.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            block_size=2,
            max_past_horizon=4,
            query_network=mask_even,
            value_network=mask_even,
        ),
        attention.DotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            query_network=mask_even,
            value_network=mask_even,
        ),
        attention.StreamingDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            query_network=mask_even,
            value_network=mask_even,
        ),
        attention.StreamingLocalDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            block_size=2,
            max_past_horizon=4,
            query_network=mask_even,
            value_network=mask_even,
        ),
    ):
      with self.subTest(layer=type(config).__qualname__):
        layer = self.init_layer(config.make(), x, constants=consts)
        y, emits = layer.layer_with_emits(x, training=False, constants=consts)
        # _MaskTimestepsLayer(period=2, invalid_remainder=0) masks t=0, 2, 4.
        np.testing.assert_array_equal(np.array(y.mask[0, :2]), [False, True])
        if isinstance(emits, attention.SelfAttentionEmits):
          probs_seq = emits.probabilities
        else:
          probs_seq = emits.probabilities_by_source['source']
        np.testing.assert_array_equal(
            np.array(probs_seq.mask[0, :2]), [False, True]
        )
        # Since value_network masked t=0, key t=0 gets zero probability at t=1,
        # while unmasked key t=1 receives positive probability (1.0 on causal
        # layers). For blocked local layers (max_past_horizon=4), window indices
        # 0..3 are left-padding so key t=0 sits at index 4.
        is_local = isinstance(
            config,
            (
                attention.LocalDotProductSelfAttention.Config,
                attention.StreamingLocalDotProductAttention.Config,
            ),
        )
        key_t0_idx = 4 if is_local else 0
        np.testing.assert_allclose(
            np.array(probs_seq.values[0, 1, 0, key_t0_idx]), 0.0, atol=1e-6
        )
        if not isinstance(config, attention.DotProductAttention.Config):
          np.testing.assert_allclose(
              np.array(probs_seq.values[0, 1, 0, key_t0_idx + 1]),
              1.0,
              atol=1e-6,
          )
        else:
          self.assertGreater(
              float(np.array(probs_seq.values[0, 1, 0, key_t0_idx + 1])), 0.1
          )
        is_streaming_src = isinstance(
            config,
            (
                attention.StreamingDotProductAttention.Config,
                attention.StreamingLocalDotProductAttention.Config,
            ),
        )
        self.verify_contract(
            layer,
            x,
            training=False,
            constants=consts,
            stream_constants=is_streaming_src,
            pad_constants=is_streaming_src,
        )


if __name__ == '__main__':
  test_utils.main()
