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
"""Streaming local dot-product attention layer."""

import dataclasses
import functools
from typing import override

from flax import linen as nn
import jax.numpy as jnp
from sequence_layers.jax import simple
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.jax.attention import common
from sequence_layers.specs._src import attention as spec


class StreamingLocalDotProductAttention(
    types.Emitting,
    spec.StreamingLocalDotProductAttention[types.Sequence, types.ChannelSpec],
):
  """A multi-headed streaming local dot-product attention layer.

  Unlike most SequenceLayers, this cross-attention layer assumes that when using
  the step-wise APIs, the source sequence provided in the constants dictionary
  is provided in a streaming fashion with the same block size as the input to
  the step API. The layer-wise API functions like DotProductAttention, and
  expects the entire source sequence to be provided at once.

  TODO(rryan): Support different source/input ratios to enable strided
  attention to the source.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(
      types.SequenceLayerConfig,
      spec.StreamingLocalDotProductAttention.Config,
  ):
    """Configuration for StreamingLocalDotProductAttention."""

    # The key to lookup source sequence from constants dictionary.
    source_name: str

    # The number of attention heads. If num_kv_heads is set, num_heads must be
    # divisible by num_kv_heads.
    num_heads: int
    # The number of units per head.
    units_per_head: int

    block_size: int
    # The number of past timesteps each timestep can see. Must be non-negative.
    # 0: No past timesteps are visible.
    max_past_horizon: int
    # The number of future timesteps each timestep can see. Must be
    # non-negative.
    # 0: No future timesteps are visible.
    max_future_horizon: int = 0
    # An optional RelativePositionEmbedding to use to compute relative position
    # biases or logits.
    relative_position_embedding: (
        common.RelativePositionEmbedding.Config | None
    ) = None
    # The dropout rate for the attention probabilities.
    attention_probabilities_dropout_rate: float = 0.0
    # Whether to broadcast the dropout across the query time dimension as is
    # done in T5.
    broadcast_dropout_across_queries: bool = False
    # Whether to learn a bias in the query/key/value projection.
    use_bias: bool = False
    # Configuration for the query, key and value input projections.
    input_projection: (
        common.QueryAndKeyValueProjection
        | common.SeparateQueryKeyValueProjection
        | common.QueryAndSharedKeyValueProjection
    ) = dataclasses.field(default_factory=common.QueryAndKeyValueProjection)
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
    # Whether to learn a [units_per_head] key scale factor across all key
    # heads. At initialization (or if per_dim_key_scale is false), keys are
    # not scaled.
    per_dim_key_scale: bool = False
    # Optional sharding for the per_dim_scale factor.
    per_dim_scale_sharding: types.Sharding | None = None
    # A manual query scale to apply. If unset, queries are scaled by
    # 1/sqrt(units_per_head).
    query_scale: float | None = None
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # Outputs all-zeros context vectors for queries which have nothing to attend
    # to (i.e. all possible keys are masked).
    zero_fully_masked: bool = False
    # If true, uses a query delay buffer for supporting max_future_horizon > 0.
    # If false, assumes the user has handled delaying the queries with respect
    # to the source outside of this layer.
    use_query_delay_buffer: bool = True
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # The number of sink embeddings to include in the key and value.
    # Paper: https://arxiv.org/pdf/2309.17453.pdf.
    num_sink_embeddings: int = 0
    # By default initialize the sink token embeddings to have a norm of 1.
    sink_embeddings_init: nn.initializers.Initializer = (
        nn.linear.default_embed_init
    )
    # Optional sharding for the sink embeddings.
    sink_embeddings_sharding: types.Sharding | None = None
    # If True, use a learned scalar per attention head as an extra "sink" logit
    # for softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: nn.initializers.Initializer = (
        nn.initializers.zeros_init()
    )
    # Whether to use an experimental ring buffer implementation for the KV cache
    # updates. This implementation is more compute and memory efficient than the
    # default implementation on TPU.
    #
    # Limitations:
    # * Incompatible with attention sinks.
    # * Incompatible with relative_position_embedding.
    # * Requires streaming step sizes of 1.
    use_kv_cache_ringbuffer: bool = False
    # If True, when training in mixed precision (e.g. query and keys in
    # bfloat16), sets logits einsum `preferred_element_dtype` to float32 to
    # accumulate the logits in float32 instead of simply upcasting the output of
    # the logits einsum to float32.
    experimental_accumulate_logits_in_float32: bool = False
    # If set, the number of heads to use for key/value projections. If
    # num_kv_heads is set, num_heads must be divisible by num_kv_heads.
    num_kv_heads: int | None = None
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'StreamingLocalDotProductAttention':
      return StreamingLocalDotProductAttention(self, name=self.name)

  config: Config

  @override
  def setup(self) -> None:
    common.validate_attention(
        self.config.source_name,
        self.config.num_heads,
        self.config.units_per_head,
        self.name,
    )
    if self.config.block_size < 1:
      raise ValueError(
          f'Expected {self.config.block_size=} >= 1 for {self.name}.'
      )
    if self.config.max_past_horizon < 1:
      raise ValueError(
          f'Expected {self.config.max_past_horizon=} >= 1 for {self.name}.'
      )
    if self.config.max_future_horizon < 0:
      raise ValueError(
          f'Expected {self.config.max_future_horizon=} >= 0 for {self.name}.'
      )
    if (
        self.config.max_future_horizon == 0
        and self.config.max_past_horizon == 0
    ):
      raise ValueError(
          'Both max_horizon and max_future_horizon are 0, which '
          f'does not make sense for {self}.'
      )

    if (
        self.config.attention_logits_soft_cap
        and self.config.attention_logits_soft_cap < 0.0
    ):
      raise ValueError(
          f'{self.config.attention_logits_soft_cap=} should be None or non-neg.'
      )
    num_kv_heads = (
        self.config.num_heads
        if self.config.num_kv_heads is None
        else self.config.num_kv_heads
    )
    if num_kv_heads <= 0 or self.config.num_heads % num_kv_heads != 0:
      raise ValueError(
          f'Expected num_heads ({self.config.num_heads}) to be divisible by'
          f' positive num_kv_heads ({num_kv_heads}) for {self.name}.'
      )

    self.input_projection = self.config.input_projection.make(
        num_query_heads=self.config.num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=self.config.units_per_head,
        use_bias=self.config.use_bias,
        precision=self.config.precision,
        compute_dtype=self.config.compute_dtype,
        param_dtype=self.config.param_dtype,
        # Not possible for cross attention.
        allow_combined_qkv=False,
    )
    nn.share_scope(self, self.input_projection)

    if self.config.num_sink_embeddings < 0:
      raise ValueError(
          f'Expected {self.config.num_sink_embeddings=} >= 0 for {self.name}.'
      )
    if self.config.num_sink_embeddings > 0 and self.config.use_sink_scalars:
      raise ValueError('Cannot use both sink embeddings and sink scalars.')

    if self.config.num_sink_embeddings > 0:
      self._sink_key_embeddings = self.param(
          'sink_key_embeddings',
          utils.shard_initializer(
              self.config.sink_embeddings_init,
              self.config.sink_embeddings_sharding,
          ),
          (
              self.config.num_sink_embeddings,
              self.config.num_heads,
              self.config.units_per_head,
          ),
          self.config.param_dtype,
      )
      self._sink_value_embeddings = self.param(
          'sink_value_embeddings',
          utils.shard_initializer(
              self.config.sink_embeddings_init,
              self.config.sink_embeddings_sharding,
          ),
          (
              self.config.num_sink_embeddings,
              num_kv_heads,
              self.config.units_per_head,
          ),
          self.config.param_dtype,
      )

    elif self.config.use_sink_scalars:
      self._sink_scalars = self.param(
          'sink_scalars',
          self.config.sink_scalars_init,
          (self.config.num_heads,),
          self.config.param_dtype,
      )
      self._sink_value_embeddings = jnp.zeros(
          (
              1,
              num_kv_heads,
              self.config.units_per_head,
          ),
          dtype=self.config.param_dtype,
      )

    else:
      self._sink_value_embeddings = None

    if self.config.use_kv_cache_ringbuffer:
      if self.config.num_sink_embeddings > 0 or self.config.use_sink_scalars:
        raise NotImplementedError(
            'Sinks are not supported with use_kv_cache_ringbuffer.'
        )
      if self.config.relative_position_embedding:
        raise NotImplementedError(
            'Relative position embeddings are not supported with'
            ' use_kv_cache_ringbuffer.'
        )

    self.query_network = (
        self.config.query_network.make() if self.config.query_network else None
    )
    if self.query_network and (
        self.query_network.output_ratio != 1
        or self.query_network.block_size != 1
    ):
      raise ValueError(
          'Query network must have an output_ratio'
          f' ({self.query_network.output_ratio}) and block_size'
          f' ({self.query_network.block_size}) of 1.'
      )

    self.key_network = (
        self.config.key_network.make() if self.config.key_network else None
    )
    if self.key_network and (
        self.key_network.output_ratio != 1 or self.key_network.block_size != 1
    ):
      raise ValueError(
          'Key network must have an output_ratio'
          f' ({self.key_network.output_ratio}) and block_size'
          f' ({self.key_network.block_size}) of 1.'
      )

    self.value_network = (
        self.config.value_network.make() if self.config.value_network else None
    )
    if self.value_network and (
        self.value_network.output_ratio != 1
        or self.value_network.block_size != 1
    ):
      raise ValueError(
          'Value network must have an output_ratio'
          f' ({self.value_network.output_ratio}) and block_size'
          f' ({self.value_network.block_size}) of 1.'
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
    self._per_dim_key_scale = None
    if self.config.per_dim_key_scale:
      self._per_dim_key_scale = self.param(
          'per_dim_key_scale',
          utils.shard_initializer(
              nn.initializers.zeros_init(),
              self.config.per_dim_scale_sharding,
          ),
          [self.config.units_per_head],
          self.config.param_dtype,
      )

    if self.config.broadcast_dropout_across_queries:
      # [batch, num_heads, num_query_blocks, block_size, context_size]
      broadcast_dims = (2, 3)
      if num_kv_heads != self.config.num_heads:
        # [batch, num_kv_heads, num_query_heads_per_kv_head, query_time,
        # context_size]
        step_broadcast_dims = (3,)
      else:
        # [batch, num_heads, query_time, context_size]
        step_broadcast_dims = (2,)
    else:
      broadcast_dims = ()
      step_broadcast_dims = ()
    self._attention_probabilities_dropout = simple.Dropout.Config(
        self.config.attention_probabilities_dropout_rate,
        broadcast_dims=broadcast_dims,
        name='attention_probabilities_dropout',
    ).make()
    self._step_attention_probabilities_dropout = simple.Dropout.Config(
        self.config.attention_probabilities_dropout_rate,
        broadcast_dims=step_broadcast_dims,
        name='step_attention_probabilities_dropout',
    ).make()

    self.relative_position_embedding = (
        (self.config.relative_position_embedding.make())
        if self.config.relative_position_embedding
        else None
    )
    if (
        self.relative_position_embedding
        and self.relative_position_embedding.supports_position_bias
    ):
      raise ValueError(
          f'{self} does not support relative position embeddings with position'
          ' bias.'
      )
    if (
        self.relative_position_embedding
        and self.relative_position_embedding.supports_get_logits
        and num_kv_heads != self.config.num_heads
    ):
      raise NotImplementedError(
          f'{self} does not support relative position embeddings when'
          f' num_kv_heads ({num_kv_heads}) != num_heads'
          f' ({self.config.num_heads}).'
      )

  @property
  @override
  def supports_step(self) -> bool:
    supports_step = (
        self.config.max_future_horizon >= 0
        and self.config.max_past_horizon >= 0
        # Relative position embeddings and future horizon > 0 are not currently
        # supported.
        and (
            not self.config.max_future_horizon
            or not self.config.relative_position_embedding
        )
    )
    if self.query_network:
      supports_step = supports_step and self.query_network.supports_step

    if self.key_network:
      supports_step = supports_step and self.key_network.supports_step

    if self.value_network:
      supports_step = supports_step and self.value_network.supports_step

    return supports_step

  @property
  @override
  def input_latency(self) -> int:
    return (
        self.config.max_future_horizon
        if self.config.max_future_horizon >= 0
        and self.config.use_query_delay_buffer
        else 0
    )

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.query_network:
      return self.query_network.receptive_field_per_step
    return {0: (0, 0)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    self.get_output_shape(input_spec.shape, constants=constants)
    self.get_output_dtype(input_spec.dtype, constants=constants)
    compute_dtype = self.input_projection.get_input_projection_output_dtype(
        input_spec.dtype, constants=constants
    )
    # State to contain the max_past_horizon + max_future_horizon projected keys
    # and values. Note, the initial state is invalid since we don't want to
    # attend to it.
    max_past_horizon = max(0, self.config.max_past_horizon)
    max_future_horizon = max(0, self.config.max_future_horizon)
    kv_buffer_size = max_past_horizon + max_future_horizon
    num_kv_heads = (
        self.config.num_heads
        if self.config.num_kv_heads is None
        else self.config.num_kv_heads
    )
    kv_cache = common.KVCacheState.zeros(
        batch_size,
        kv_buffer_size,
        num_kv_heads,
        self.config.units_per_head,
        compute_dtype,
        use_ringbuffer=self.config.use_kv_cache_ringbuffer,
    )

    # If we have a finite future horizon, we cannot produce outputs for timestep
    # t until the max_future_horizon KV timesteps have arrived. Store incoming
    # queries in a delay buffer so we do not compute context vectors for them
    # until max_future_horizon KV timesteps have arrived.
    if max_future_horizon and self.config.use_query_delay_buffer:
      # Queries are buffered unmasked since we delay masking until we have
      # computed context vectors.
      query_delay_buffer = types.Sequence(
          jnp.zeros(
              (
                  batch_size,
                  max_future_horizon,
                  self.config.num_heads,
                  self.config.units_per_head,
              ),
              dtype=compute_dtype,
          ),
          jnp.zeros([batch_size, max_future_horizon], dtype=types.MASK_DTYPE),
      )
    else:
      query_delay_buffer = ()

    query_input_spec = types.ShapeDType(
        (self.config.num_heads, self.config.units_per_head), compute_dtype
    )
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
        kv_cache,
        query_network_state,
        key_network_state,
        value_network_state,
        query_delay_buffer,
    )

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return common.get_attention_output_dtype(
        type(self).__name__,
        input_dtype,
        self.config.param_dtype,
        self.config.compute_dtype,
    )

  @override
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

  @override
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
    batch_size = x.shape[0]
    x_values_time = x.shape[1]

    (
        kv_cache,
        query_network_state,
        key_network_state,
        value_network_state,
        query_delay_buffer,
    ) = state

    source = common.get_source(self, self.config.source_name, constants)

    if x.shape[1] != source.shape[1]:
      raise ValueError(f'Expected {x.shape[1]=} to match {source.shape[1]=}')

    # No mask required, since query timesteps are independent.
    queries = self.input_projection.get_q(x)

    # Our params might not match param_dtype, so delegate the compute_dtype to
    # the output of the QKV layer.
    compute_dtype = queries.dtype

    if self.query_network:
      queries, query_network_state = self.query_network.step(
          queries,
          query_network_state,
          training=training,
          constants=constants,
      )

    keys, values = self.input_projection.get_kv(source)

    if self.key_network:
      keys, key_network_state = self.key_network.step(
          keys,
          key_network_state,
          training=training,
          constants=constants,
      )
    if self.value_network:
      values, value_network_state = self.value_network.step(
          values,
          value_network_state,
          training=training,
          constants=constants,
      )

    # Guard against NaN/Inf in values, since values are contracted when
    # computing context vectors.
    values = values.mask_invalid()

    # The key and value network could have changed the mask, so we combine the
    # keys and values mask. This is inexpensive but would be nice to skip.
    combined_mask = utils.combine_mask(keys.mask, values.mask)

    attn_kv = kv_cache.prepare_step(keys.values, values.values, combined_mask)
    kv_buffer_time = attn_kv.capacity

    # If we have a query delay buffer, we need to insert the current block of
    # queries into it, and pop the oldest x_values_time queries off. If no query
    # cache, the below logic is a no-op so we save the compute of running it.
    if query_delay_buffer:
      assert self.config.max_future_horizon > 0
      query_delay_buffer = types.Sequence.concatenate_sequences(
          [query_delay_buffer, queries]
      )
      assert (
          query_delay_buffer.shape[1]
          == x_values_time + self.config.max_future_horizon
      )

      # Use the oldest x_values_time queries as the current step's queries. They
      # each have max_future_horizon context available in
      # kv_cache so we can produce valid output for them.
      queries = query_delay_buffer[:, :x_values_time]

      # Preserve the last max_future_horizon queries for the next step.
      query_delay_buffer = query_delay_buffer[
          :, -self.config.max_future_horizon :
      ]

    if self.config.num_sink_embeddings > 0:
      # TODO(b/414834251): Maybe compute this before query network.
      sink_key_logits = jnp.einsum(
          'BTNH,KNH->BNTK',
          queries.values,
          self._sink_key_embeddings,
          precision=self.config.precision,
      )
    elif self.config.use_sink_scalars:
      sink_key_logits = jnp.tile(
          self._sink_scalars[None, :, None, None],
          [queries.shape[0], 1, queries.shape[1], 1],
      )
    else:
      sink_key_logits = None

    valid_mask = attn_kv.mask[:, jnp.newaxis, jnp.newaxis, :]
    if (
        visibility_mask := common.self_attention_step_visibility_mask(
            self.config.max_past_horizon,
            self.config.max_future_horizon,
            x_values_time,
            kv_buffer_time,
        )
    ) is not None:
      # Broadcasting across batch_size, heads and query time.
      valid_mask = jnp.logical_and(valid_mask, visibility_mask)

    utils.assert_is_compatible_with(
        valid_mask.shape,
        [batch_size, 1, x_values_time, kv_buffer_time],
    )

    get_logits_fn = None
    if (
        self.relative_position_embedding
        and self.relative_position_embedding.supports_get_logits
    ):
      get_logits_fn = self.relative_position_embedding.get_logits_streaming

    attention_probabilities_dropout = None
    if self._step_attention_probabilities_dropout is not None:
      attention_probabilities_dropout = functools.partial(
          self._step_attention_probabilities_dropout.apply_dropout,
          training=training,
          constants=constants,
      )

    # Compute context vectors:
    if kv_cache.use_ringbuffer:
      assert not self.relative_position_embedding
      assert not self.config.num_sink_embeddings
      assert not self.config.use_sink_scalars
      assert not get_logits_fn

      context_vectors, probabilities = (
          common.multi_key_value_dot_product_attention(
              queries=queries.values,
              kv_buffers=(
                  (attn_kv.keys, attn_kv.values, valid_mask),
                  (
                      keys.values,
                      values.values,
                      combined_mask[:, jnp.newaxis, jnp.newaxis, :],
                  ),
              ),
              logit_bias=None,
              attention_logits_soft_cap=self.config.attention_logits_soft_cap,
              attention_probabilities_dropout=attention_probabilities_dropout,
              per_dim_scale=self._per_dim_scale,
              per_dim_key_scale=self._per_dim_key_scale,
              query_scale=self.config.query_scale,
              precision=self.config.precision,
              get_logits_fn=None,
              zero_fully_masked=self.config.zero_fully_masked,
              compute_dtype=compute_dtype,
              experimental_accumulate_logits_in_float32=self.config.experimental_accumulate_logits_in_float32,
          )
      )
      probabilities = jnp.concatenate(probabilities, axis=-1)
    else:
      context_vectors, probabilities = common.dot_product_attention(
          queries=queries.values,
          keys=attn_kv.keys,
          values=attn_kv.values,
          logit_visibility_mask=valid_mask,
          logit_bias=None,
          attention_logits_soft_cap=self.config.attention_logits_soft_cap,
          attention_probabilities_dropout=attention_probabilities_dropout,
          per_dim_scale=self._per_dim_scale,
          per_dim_key_scale=self._per_dim_key_scale,
          query_scale=self.config.query_scale,
          precision=self.config.precision,
          get_logits_fn=get_logits_fn,
          zero_fully_masked=self.config.zero_fully_masked,
          compute_dtype=compute_dtype,
          num_sink_positions=self.config.num_sink_embeddings
          + self.config.use_sink_scalars,
          sink_key_logits=sink_key_logits,
          sink_value_embeddings=self._sink_value_embeddings,
          experimental_accumulate_logits_in_float32=self.config.experimental_accumulate_logits_in_float32,
      )

    kv_cache = kv_cache.finalize_step(
        attn_kv, keys.values, values.values, combined_mask
    )

    state = (
        kv_cache,
        query_network_state,
        key_network_state,
        value_network_state,
        query_delay_buffer,
    )

    emits = common.CrossAttentionEmits(
        {self.config.source_name: types.Sequence(probabilities, queries.mask)}
    )

    # Context vectors contain invalid data in padding regions.
    context_vectors = types.Sequence(context_vectors, queries.mask)

    return context_vectors, state, emits

  @override
  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    source = common.get_source(self, self.config.source_name, constants)

    # No mask required, since query timesteps are independent.
    queries = self.input_projection.get_q(x)

    # Our params might not match param_dtype, so delegate the compute_dtype to
    # the output of the QKV layer.
    compute_dtype = queries.dtype

    if self.query_network:
      queries = self.query_network.layer(
          queries,
          training=training,
          constants=constants,
      )

    keys, values = self.input_projection.get_kv(source)

    if self.key_network:
      keys = self.key_network.layer(
          keys,
          training=training,
          constants=constants,
      )
    if self.value_network:
      values = self.value_network.layer(
          values,
          training=training,
          constants=constants,
      )

    # Guard against NaN/Inf in values, since values are contracted when
    # computing context vectors.
    values = values.mask_invalid()

    if self.config.num_sink_embeddings > 0:
      # TODO(b/414834251): Maybe compute this before query network.
      sink_key_logits = jnp.einsum(
          'BTNH,KNH->BNTK',
          queries.values,
          self._sink_key_embeddings,
          precision=self.config.precision,
      )
    elif self.config.use_sink_scalars:
      sink_key_logits = jnp.tile(
          self._sink_scalars[None, :, None, None],
          [queries.shape[0], 1, queries.shape[1], 1],
      )
    else:
      sink_key_logits = None

    get_logits_fn = None
    if (
        self.relative_position_embedding
        and self.relative_position_embedding.supports_get_logits
    ):
      get_logits_fn = self.relative_position_embedding.get_logits

    attention_probabilities_dropout = None
    if self._attention_probabilities_dropout is not None:
      attention_probabilities_dropout = functools.partial(
          self._attention_probabilities_dropout.apply_dropout,
          training=training,
          constants=constants,
      )
    context_vectors, probabilities = common.local_dot_product_attention(
        queries=queries.values,
        keys=keys.values,
        # The mask could differ based on key_network / value_network.
        keys_mask=utils.combine_mask(keys.mask, values.mask),
        values=values.values,
        block_size=self.config.block_size,
        max_past_horizon=self.config.max_past_horizon,
        max_future_horizon=self.config.max_future_horizon,
        attention_logits_soft_cap=self.config.attention_logits_soft_cap,
        attention_probabilities_dropout=attention_probabilities_dropout,
        precision=self.config.precision,
        per_dim_scale=self._per_dim_scale,
        per_dim_key_scale=self._per_dim_key_scale,
        query_scale=self.config.query_scale,
        get_logits_fn=get_logits_fn,
        zero_fully_masked=self.config.zero_fully_masked,
        compute_dtype=compute_dtype,
        num_sink_positions=self.config.num_sink_embeddings
        + self.config.use_sink_scalars,
        sink_key_logits=sink_key_logits,
        sink_value_embeddings=self._sink_value_embeddings,
        experimental_accumulate_logits_in_float32=self.config.experimental_accumulate_logits_in_float32,
    )
    emits = common.CrossAttentionEmits(
        {self.config.source_name: types.Sequence(probabilities, queries.mask)}
    )

    # Context vectors contain invalid data in padding regions.
    context_vectors = types.Sequence(context_vectors, queries.mask)

    return context_vectors, emits
