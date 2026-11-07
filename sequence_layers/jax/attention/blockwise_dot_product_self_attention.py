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
"""Blockwise dot-product self attention layer."""

import dataclasses
from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common


class BlockwiseDotProductSelfAttention(types.Emitting):
  """A multi-headed blockwise dot-product self attention layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for BlockwiseDotProductSelfAttention."""

    # The block size of the attention. This determines which groups of timesteps
    # are modeled with bidirectional attention and the minimum block size of
    # this layer for stepping.
    block_size: int

    # The number of attention heads. If num_kv_heads is set, num_heads must be
    # divisible by num_kv_heads.
    num_heads: int
    # The number of units per head.
    units_per_head: int
    # The number of past blocks each block can see.
    # -1: Disable masking of the past (all past blocks are visible)
    # 0: No past blocks are visible.
    # The layer is only steppable when max_past_horizon >= 0.
    max_past_horizon_blocks: int
    # The number of future blocks each block can see.
    # -1: Disable masking of the future (all future blocks are visible)
    # 0: No future blocks are visible.
    # The layer is only steppable when max_future_horizon >= 0.
    max_future_horizon_blocks: int = 0

    # If set, the number of heads to use for key/value projections. If
    # num_kv_heads is set, num_heads must be divisible by num_kv_heads.
    num_kv_heads: int | None = None

    # Whether to learn a bias in the query/key/value projection.
    use_bias: bool = False
    # Configuration for the query, key and value input projection parameters.
    # If num_kv_heads is set, must not be CombinedQueryKeyValueProjection.
    # If shared_kv_projection is set, must be QueryAndSharedKeyValueProjection.
    input_projection: common.QueryKeyValueProjectionConfig = dataclasses.field(
        default_factory=common.CombinedQueryKeyValueProjection
    )
    # Optional query processing network. Useful to apply stateful processing to
    # the queries, e.g. enabling RoPE.
    query_network: types.SequenceLayerConfig | None = None
    # Optional key processing network. Useful to apply stateful processing to
    # the keys, e.g. enabling RoPE.
    key_network: types.SequenceLayerConfig | None = None
    # Optional value processing network. Useful to apply stateful processing to
    # the values.
    value_network: types.SequenceLayerConfig | None = None
    # If non-zero, a soft cap applied to attention logits to prevent outliers
    # from dominating the softmax. Empirically, 50.0 works well across a variety
    # of tasks. Implemented as tanh(logits / cap) * cap.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale factor across all query
    # heads. At initialization (or if per_dim_scale is false), queries are
    # scaled by 1/sqrt(units_per_head) or query_scale.
    per_dim_scale: bool = False
    # Sharding configuration for the per_dim_scale factor.
    per_dim_scale_sharding: types.Sharding | None = None
    # A manual query scale to apply. If unset, queries are scaled by
    # 1/sqrt(units_per_head).
    query_scale: float | None = None
    # Precision config to use for einsums.
    precision: nn.linear.PrecisionLike = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32

    # If enabled, the name of the segment IDs in the constants. Only timesteps
    # with the same segment ID will be allowed to attend to each other.
    segment_ids_name: str | None = None
    # If enabled, the name of a [b, t] position in the constants. If set, the
    # position will be provided externally to the layer. If unset, position will
    # be tracked internally.
    position_name: str | None = None

    # Flash attention block sizes. If non-None, uses flash attention to split
    # the attention computation into smaller blocks. This reduces peak memory
    # usage and may lead to speedups. On TPU, block sizes less than 128 are
    # typically not worth it.
    flash_attention_query_block_size: int | None = None
    flash_attention_key_block_size: int | None = None

    # If True, when training in mixed precision (e.g. query and keys in
    # bfloat16), sets logits einsum `preferred_element_dtype` to float32 to
    # accumulate the logits in float32 instead of simply upcasting the output of
    # the logits einsum to float32.
    experimental_accumulate_logits_in_float32: bool = False
    # Experimental: If True and max_past_horizon_blocks and
    # max_future_horizon_blocks are both non-negative, evaluates blockwise
    # local self-attention in O(T * W) time via blocked context windows.
    # Requires positions to advance by at least 1 per physical timestep within
    # each segment (and segment_ids_name to be set if positions reset across
    # packed segments).
    experimental_enable_local_self_attention: bool = False
    # Whether to use an experimental ring buffer implementation for the KV cache
    # updates. This implementation is more compute and memory efficient than the
    # default implementation on TPU.
    use_kv_cache_ringbuffer: bool = False
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'BlockwiseDotProductSelfAttention':
      return BlockwiseDotProductSelfAttention(self, name=self.name)

  config: Config

  def setup(self) -> None:
    common.validate_heads(
        self.config.num_heads, self.config.units_per_head, self.name
    )
    num_kv_heads = self.config.num_kv_heads or self.config.num_heads
    self.input_projection = self.config.input_projection.make(
        num_query_heads=self.config.num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=self.config.units_per_head,
        use_bias=self.config.use_bias,
        precision=self.config.precision,
        compute_dtype=self.config.compute_dtype,
        param_dtype=self.config.param_dtype,
    )
    nn.share_scope(self, self.input_projection)
    if self.config.max_past_horizon_blocks < -1:
      raise ValueError(
          f'Expected max_past_horizon_blocks >= -1 for {self}, got'
          f' {self.config.max_past_horizon_blocks}.'
      )
    if self.config.max_future_horizon_blocks < -1:
      raise ValueError(
          'Expected max_future_horizon_blocks >= -1 for '
          f'{self}, got {self.config.max_future_horizon_blocks}.'
      )

    if (
        self.config.attention_logits_soft_cap
        and self.config.attention_logits_soft_cap < 0.0
    ):
      raise ValueError(
          f'{self.config.attention_logits_soft_cap=} should be None or non-neg.'
      )

    self.query_network = (
        self.config.query_network.make() if self.config.query_network else None
    )
    if self.query_network and (
        self.query_network.output_ratio != 1
        or self.config.block_size % self.query_network.block_size != 0
    ):
      raise ValueError(
          'Query network must have an output_ratio'
          f' ({self.query_network.output_ratio}) of 1 and block_size'
          f' ({self.query_network.block_size}) divisible by'
          f' {self.config.block_size}.'
      )

    self.key_network = (
        self.config.key_network.make() if self.config.key_network else None
    )
    if self.key_network and (
        self.key_network.output_ratio != 1
        or self.config.block_size % self.key_network.block_size != 0
    ):
      raise ValueError(
          'Key network must have an output_ratio'
          f' ({self.key_network.output_ratio}) of 1 and block_size'
          f' ({self.key_network.block_size}) divisible by'
          f' {self.config.block_size}.'
      )

    self.value_network = (
        self.config.value_network.make() if self.config.value_network else None
    )
    if self.value_network and (
        self.value_network.output_ratio != 1
        or self.config.block_size % self.value_network.block_size != 0
    ):
      raise ValueError(
          'Value network must have an output_ratio'
          f' ({self.value_network.output_ratio}) of 1 and block_size'
          f' ({self.value_network.block_size}) divisible by'
          f' {self.config.block_size}.'
      )

    self._per_dim_scale = None
    if self.config.per_dim_scale:
      self._per_dim_scale = self.param(
          'per_dim_scale',
          utils.shard_initializer(
              nn.initializers.zeros_init(), self.config.per_dim_scale_sharding
          ),
          [self.config.units_per_head],
          self.config.param_dtype,
      )

  @property
  def block_size(self) -> int:
    return self.config.block_size

  @property
  def supports_step(self) -> bool:
    supports_step = (
        self.config.max_future_horizon_blocks >= 0
        and self.config.max_past_horizon_blocks >= 0
    )
    if self.query_network:
      supports_step = supports_step and self.query_network.supports_step

    if self.key_network:
      supports_step = supports_step and self.key_network.supports_step

    if self.value_network:
      supports_step = supports_step and self.value_network.supports_step

    return supports_step

  @property
  def input_latency(self) -> int:
    return max(
        0, self.config.max_future_horizon_blocks * self.config.block_size
    )

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    max_past_horizon = (
        self.config.max_past_horizon_blocks * self.config.block_size
    )
    # The total lookahead includes the block_size - 1 samples in the current
    # block.
    max_future_horizon = (
        self.config.max_future_horizon_blocks * self.config.block_size
    )

    per_step = {}

    for i in range(self.config.block_size):
      if self.config.max_past_horizon_blocks == -1:
        start = -np.inf
      else:
        start = -max_past_horizon - i
      if self.config.max_future_horizon_blocks == -1:
        end = np.inf
      else:
        end = max_future_horizon + self.config.block_size - 1 - i
      per_step[i] = (start, end)

    return per_step

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    compute_dtype = self.input_projection.get_input_projection_output_dtype(
        input_spec.dtype, constants=constants
    )
    # State to contain the max_past_horizon + max_future_horizon projected keys
    # and values. Note, the initial state is invalid since we don't want to
    # attend to it.
    max_past_horizon = max(
        0, self.config.max_past_horizon_blocks * self.config.block_size
    )
    max_future_horizon = max(
        0, self.config.max_future_horizon_blocks * self.config.block_size
    )
    kv_buffer_size = max_past_horizon + max_future_horizon

    num_kv_heads = self.config.num_kv_heads or self.config.num_heads
    kv_zero_values = jnp.zeros(
        (
            batch_size,
            kv_buffer_size,
            num_kv_heads,
            self.config.units_per_head,
        ),
        dtype=compute_dtype,
    )
    kv_zero_mask = jnp.zeros(
        [batch_size, kv_buffer_size], dtype=types.MASK_DTYPE
    )
    kv_zero_ids = jnp.zeros(
        [batch_size, kv_buffer_size],
        dtype=jnp.int32,
    )

    kv_bundle = common.KVBundle(
        keys=kv_zero_values,
        values=kv_zero_values,
        segment_ids=kv_zero_ids if self.config.segment_ids_name else None,
        position=kv_zero_ids,
        mask=kv_zero_mask,
    )

    # If we have a finite future horizon, we cannot produce outputs for timestep
    # t until the max_future_horizon KV timesteps have arrived. Store incoming
    # queries in a delay buffer so we do not compute context vectors for them
    # until max_future_horizon KV timesteps have arrived.
    if max_future_horizon:
      query_delay_buffer = common.QBundle(
          queries=jnp.zeros(
              (
                  batch_size,
                  max_future_horizon,
                  self.config.num_heads,
                  self.config.units_per_head,
              ),
              dtype=compute_dtype,
          ),
          segment_ids=jnp.zeros(
              [batch_size, max_future_horizon], dtype=jnp.int32
          )
          if self.config.segment_ids_name
          else None,
          position=jnp.zeros([batch_size, max_future_horizon], dtype=jnp.int32),
          mask=jnp.zeros(
              [batch_size, max_future_horizon], dtype=types.MASK_DTYPE
          ),
      )
    else:
      query_delay_buffer = ()

    if self.config.use_kv_cache_ringbuffer or not self.config.position_name:
      time_step = jnp.zeros((batch_size,), dtype=jnp.int32)
    else:
      time_step = None

    query_input_spec = types.ShapeDType(
        (self.config.num_heads, self.config.units_per_head), compute_dtype
    )
    num_kv_heads = self.config.num_kv_heads or self.config.num_heads
    key_value_input_spec = types.ShapeDType(
        (num_kv_heads, self.config.units_per_head), compute_dtype
    )

    if self.query_network:
      query_network_state = self.query_network.get_initial_state(
          batch_size,
          query_input_spec,
          training=training,
          constants=constants,
      )
    else:
      query_network_state = ()
    if self.key_network:
      key_network_state = self.key_network.get_initial_state(
          batch_size,
          key_value_input_spec,
          training=training,
          constants=constants,
      )
    else:
      key_network_state = ()
    if self.value_network:
      value_network_state = self.value_network.get_initial_state(
          batch_size,
          key_value_input_spec,
          training=training,
          constants=constants,
      )
    else:
      value_network_state = ()

    return (
        kv_bundle,
        time_step,
        query_network_state,
        key_network_state,
        value_network_state,
        query_delay_buffer,
    )

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    if len(input_shape) != 1:
      raise ValueError(
          'DotProductSelfAttention requires rank 3 input got:'
          f' {(None, None) + tuple(input_shape)}'
      )
    return (self.config.num_heads, self.config.units_per_head)

  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    if not self.supports_step:
      raise ValueError(f'{self} is not steppable.')

    x_values_time = x.shape[1]

    x_queries, x_keys, x_values = self.input_projection.get_qkv(x)

    # Our params might not match param_dtype, so delegate the compute_dtype to
    # the output of the QKV layer.
    compute_dtype = x_queries.dtype

    (
        kv_bundle,
        time_step,
        query_network_state,
        key_network_state,
        value_network_state,
        query_delay_buffer,
    ) = state

    if self.config.position_name:
      x_position = utils.get_constant_array(
          self,
          constants,
          self.config.position_name,
          expected_shape=(x.shape[0], x_values_time),
          unpack_sequence=True,
          allow_broadcastable=True,
      )
    else:
      x_position = (
          jnp.arange(x_values_time)[jnp.newaxis, :] + time_step[:, jnp.newaxis]
      )

    if self.config.segment_ids_name:
      x_segment_ids = utils.get_constant_array(
          self,
          constants,
          self.config.segment_ids_name,
          expected_shape=(x.shape[0], x_values_time),
          unpack_sequence=True,
          allow_broadcastable=True,
      )
    else:
      x_segment_ids = None

    kv_buffer_size = kv_bundle.keys.shape[1]

    if self.query_network:
      x_queries, query_network_state = self.query_network.step(
          x_queries,
          query_network_state,
          training=training,
          constants=constants,
      )
    if self.key_network:
      x_keys, key_network_state = self.key_network.step(
          x_keys,
          key_network_state,
          training=training,
          constants=constants,
      )
    if self.value_network:
      x_values, value_network_state = self.value_network.step(
          x_values,
          value_network_state,
          training=training,
      )

    # Guard against NaN/Inf in values, since values are contracted when
    # computing context vectors.
    x_values = x_values.mask_invalid()

    # The key and value network could have changed the mask, so we combine the
    # keys and values mask. This is inexpensive but would be nice to skip.
    combined_mask = utils.combine_mask(x_keys.mask, x_values.mask)

    new_query_bundle = common.QBundle(
        queries=x_queries.values,
        segment_ids=x_segment_ids,
        position=x_position,
        mask=x_queries.mask,
    )
    new_kv_bundle = common.KVBundle(
        keys=x_keys.values,
        values=x_values.values,
        segment_ids=x_segment_ids,
        position=x_position,
        # The mask could differ based on key_network / value_network.
        mask=combined_mask,
    )

    # To process a step, concatenate our kv_buffer_size KV buffer with the
    # input source.shape[1] timesteps if not using ringbuffer.
    if not self.config.use_kv_cache_ringbuffer:
      kv_bundle = jax.tree.map(
          lambda a, b: jnp.concatenate([a, b], axis=1), kv_bundle, new_kv_bundle
      )

    # If we have a query delay buffer, we need to insert the current block of
    # queries into it, and pop the oldest x_values_time queries off. If no query
    # cache, the below logic is a no-op so we save the compute of running it.
    if query_delay_buffer:
      assert self.config.max_future_horizon_blocks > 0

      max_future_horizon = (
          self.config.max_future_horizon_blocks * self.config.block_size
      )

      query_delay_buffer = jax.tree.map(
          lambda a, b: jnp.concatenate([a, b], axis=1),
          query_delay_buffer,
          new_query_bundle,
      )
      assert (
          query_delay_buffer.queries.shape[1]
          == x_values_time + max_future_horizon
      )

      # Use the oldest x_values_time queries as the current step's queries. They
      # each have max_future_horizon context available in
      # kv_buffer_keys/kv_buffer_values so we can produce valid output for them.
      new_query_bundle = jax.tree.map(
          lambda a: a[:, :x_values_time], query_delay_buffer
      )

      # Preserve the last max_future_horizon queries for the next step.
      query_delay_buffer = jax.tree.map(
          lambda a: a[:, -max_future_horizon:], query_delay_buffer
      )

    # Compute context vectors:
    if self.config.use_kv_cache_ringbuffer:
      kv_buffers = (kv_bundle, new_kv_bundle)
    else:
      kv_buffers = (kv_bundle,)
    key_block_sizes = self.config.flash_attention_key_block_size

    attention_mask_fns = []
    if (
        self.config.max_past_horizon_blocks != -1
        or self.config.max_future_horizon_blocks != -1
    ):
      attention_mask_fns.append(
          common.BlockwiseLocalCausalMask(
              self.config.block_size,
              max_past_horizon_blocks=None
              if self.config.max_past_horizon_blocks == -1
              else self.config.max_past_horizon_blocks,
              max_future_horizon_blocks=None
              if self.config.max_future_horizon_blocks == -1
              else self.config.max_future_horizon_blocks,
          )
      )
    if self.config.segment_ids_name:
      attention_mask_fns.append(common.SegmentMask())

    context_vectors = common.multi_key_value_dot_product_flash_attention(
        queries=dataclasses.replace(new_query_bundle, mask=None),
        query_block_size=self.config.flash_attention_query_block_size,
        kv_bundles=kv_buffers,
        kv_block_sizes=key_block_sizes,
        attention_mask_fns=attention_mask_fns,
        attention_logits_soft_cap=self.config.attention_logits_soft_cap,
        per_dim_scale=self._per_dim_scale,
        query_scale=self.config.query_scale,
        precision=self.config.precision,
        compute_dtype=compute_dtype,
        experimental_accumulate_logits_in_float32=self.config.experimental_accumulate_logits_in_float32,
    )

    # Update KV caches and state.
    if self.config.use_kv_cache_ringbuffer:
      if kv_buffer_size > 0:
        i = time_step % kv_buffer_size

        def update_ringbuffer(x, u, idx):
          indices = (idx + jnp.arange(x_values_time)) % kv_buffer_size
          return x.at[indices].set(u)

        update_fn = jax.vmap(update_ringbuffer)

        kv_bundle_keys = update_fn(kv_bundle.keys, new_kv_bundle.keys, i)
        kv_bundle_values = update_fn(kv_bundle.values, new_kv_bundle.values, i)
        kv_bundle_mask = update_fn(kv_bundle.mask, new_kv_bundle.mask, i)
        kv_bundle_position = update_fn(
            kv_bundle.position, new_kv_bundle.position, i
        )

        kv_bundle_segment_ids = None
        if self.config.segment_ids_name:
          kv_bundle_segment_ids = update_fn(
              kv_bundle.segment_ids, new_kv_bundle.segment_ids, i
          )

        kv_bundle = common.KVBundle(
            keys=kv_bundle_keys,
            values=kv_bundle_values,
            segment_ids=kv_bundle_segment_ids,
            position=kv_bundle_position,
            mask=kv_bundle_mask,
        )
    else:
      # Preserve last kv_buffer_size timesteps as state for next step.
      kv_bundle = jax.tree.map(lambda a: a[:, -kv_buffer_size:], kv_bundle)

    if time_step is not None:
      time_step = time_step + x_values_time

    state = (
        kv_bundle,
        time_step,
        query_network_state,
        key_network_state,
        value_network_state,
        query_delay_buffer,
    )

    emits = ()

    # Context vectors contain invalid data in padding regions.
    context_vectors = types.Sequence(context_vectors, new_query_bundle.mask)

    return context_vectors, state, emits

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    values_time = x.shape[1]

    queries, keys, values = self.input_projection.get_qkv(x)

    if self.config.position_name:
      x_position = utils.get_constant_array(
          self,
          constants,
          self.config.position_name,
          expected_shape=(x.shape[0], values_time),
          unpack_sequence=True,
          allow_broadcastable=True,
      )
    else:
      x_position = jnp.arange(values_time)[jnp.newaxis, :]

    if self.config.segment_ids_name:
      x_segment_ids = utils.get_constant_array(
          self,
          constants,
          self.config.segment_ids_name,
          expected_shape=(x.shape[0], values_time),
          unpack_sequence=True,
          allow_broadcastable=True,
      )
    else:
      x_segment_ids = None

    # Our params might not match param_dtype, so delegate the compute_dtype to
    # the output of the QKV layer.
    compute_dtype = queries.dtype

    if self.query_network:
      queries = self.query_network.layer(
          queries,
          training=training,
          constants=constants,
      )
    if self.key_network:
      keys = self.key_network.layer(
          keys,
          training=training,
          constants=constants,
      )
    if self.value_network:
      values = self.value_network.layer(
          values, training=training, constants=constants
      )

    # The key and value network could have changed the mask, so we combine the
    # keys and values mask. This is inexpensive but would be nice to skip.
    combined_mask = utils.combine_mask(keys.mask, values.mask)

    attention_mask_fns = []
    if (
        self.config.max_past_horizon_blocks != -1
        or self.config.max_future_horizon_blocks != -1
    ):
      attention_mask_fns.append(
          common.BlockwiseLocalCausalMask(
              block_size=self.config.block_size,
              max_past_horizon_blocks=None
              if self.config.max_past_horizon_blocks == -1
              else self.config.max_past_horizon_blocks,
              max_future_horizon_blocks=None
              if self.config.max_future_horizon_blocks == -1
              else self.config.max_future_horizon_blocks,
          )
      )
    if self.config.segment_ids_name:
      attention_mask_fns.append(common.SegmentMask())

    local_self_attention_window = None
    if (
        self.config.experimental_enable_local_self_attention
        and self.config.max_past_horizon_blocks >= 0
        and self.config.max_future_horizon_blocks >= 0
    ):
      # Within each block_size-timestep block, attention is bidirectional: per
      # receptive_field_per_step, sample i in [0, block_size) can attend up to
      # mph * block_size + i steps back and mfh * block_size +
      # (block_size - 1 - i) steps ahead. Because 128-token local query tiles
      # need not align with block boundaries (e.g. when 128 % block_size != 0
      # or position_name resets across packed segments), include the full
      # intra-block span (block_size - 1) on both sides.
      intra_block_horizon = self.config.block_size - 1
      local_self_attention_window = (
          self.config.max_past_horizon_blocks * self.config.block_size
          + intra_block_horizon,
          self.config.max_future_horizon_blocks * self.config.block_size
          + intra_block_horizon,
      )

    context_vectors = common.multi_key_value_dot_product_flash_attention(
        queries=common.QBundle(
            queries=queries.values,
            segment_ids=x_segment_ids,
            position=x_position,
            mask=None,
        ),
        query_block_size=self.config.flash_attention_query_block_size,
        kv_bundles=(
            common.KVBundle(
                keys=keys.values,
                values=values.values,
                segment_ids=x_segment_ids,
                position=x_position,
                mask=combined_mask,
            ),
        ),
        kv_block_sizes=self.config.flash_attention_key_block_size,
        attention_mask_fns=attention_mask_fns,
        attention_logits_soft_cap=self.config.attention_logits_soft_cap,
        per_dim_scale=self._per_dim_scale,
        query_scale=self.config.query_scale,
        precision=self.config.precision,
        compute_dtype=compute_dtype,
        experimental_accumulate_logits_in_float32=self.config.experimental_accumulate_logits_in_float32,
        local_self_attention_window=local_self_attention_window,
    )

    emits = ()

    # Context vectors contain invalid data in padding regions.
    context_vectors = types.Sequence(context_vectors, x.mask)

    return context_vectors, emits
