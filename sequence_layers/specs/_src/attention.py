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
"""Specifications for attention sequence layers and QKV projection configs.

See the corresponding `_behaviors` module for shared behavior tests.
"""

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import simple as simple_spec
from sequence_layers.specs._src import types as types_spec

# =============================================================================
# Emits Structures
# =============================================================================


class SelfAttentionEmits(Protocol):
  """Structure for emits produced by self-attention layers."""

  @property
  def probabilities(self) -> Any:
    """Attention probabilities `[batch, query_time, num_heads, keys_time]`."""
    ...


class CrossAttentionEmits(Protocol):
  """Structure for emits produced by cross-attention layers."""

  @property
  def probabilities_by_source(self) -> Mapping[str, Any]:
    """Attention probabilities keyed by `source_name`."""
    ...


# =============================================================================
# Projection Config Specifications
# =============================================================================


@dataclasses.dataclass(frozen=True)
class QueryKeyValueProjectionConfig:
  """Base class for QKV input projection configurations."""


@dataclasses.dataclass(frozen=True)
class CombinedQueryKeyValueProjection(QueryKeyValueProjectionConfig):
  """Single projection matrix for query, key, and value projections.

  * Incompatible with Grouped Query Attention (`num_heads != num_kv_heads`).
  * Supports shared key and value projections via `share_kv_projection`.
  """

  qkv_kernel_init: types_spec.Initializer | None = None
  bias_init: types_spec.Initializer | None = None
  # If true, share the key and value projection matrices.
  share_kv_projection: bool = False


@dataclasses.dataclass(frozen=True)
class SeparateQueryKeyValueProjection(QueryKeyValueProjectionConfig):
  """Separate projection matrices for query, key, and value projections.

  * Supports Grouped Query Attention (`num_heads != num_kv_heads`).
  * Does not support shared key and value projections; use
    `QueryAndSharedKeyValueProjection`.
  """

  q_kernel_init: types_spec.Initializer | None = None
  k_kernel_init: types_spec.Initializer | None = None
  v_kernel_init: types_spec.Initializer | None = None
  bias_init: types_spec.Initializer | None = None


@dataclasses.dataclass(frozen=True)
class QueryAndKeyValueProjection(QueryKeyValueProjectionConfig):
  """Separate query and combined key/value projection matrices.

  * Supports Grouped Query Attention (`num_heads != num_kv_heads`).
  * Does not support shared key and value projections; use
    `QueryAndSharedKeyValueProjection`.
  """

  q_kernel_init: types_spec.Initializer | None = None
  q_bias_init: types_spec.Initializer | None = None
  kv_kernel_init: types_spec.Initializer | None = None
  kv_bias_init: types_spec.Initializer | None = None


@dataclasses.dataclass(frozen=True)
class QueryAndSharedKeyValueProjection(QueryKeyValueProjectionConfig):
  """Separate query and shared key/value projection matrices.

  * Supports Grouped Query Attention (`num_heads != num_kv_heads`).
  * Shares a single projection matrix between keys and values.
  """

  q_kernel_init: types_spec.Initializer | None = None
  q_bias_init: types_spec.Initializer | None = None
  kv_kernel_init: types_spec.Initializer | None = None
  kv_bias_init: types_spec.Initializer | None = None


# =============================================================================
# Attention Layer Specifications
# =============================================================================


class DotProductSelfAttention[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Multi-headed dot-product self-attention layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `DotProductSelfAttention`."""

    num_heads: int
    units_per_head: int
    # Number of past timesteps each query can attend to (-1 = unbounded).
    max_past_horizon: int
    # Number of future timesteps each query can attend to (-1 = unbounded).
    max_future_horizon: int = 0
    # Optional number of key/value heads for Grouped Query Attention.
    num_kv_heads: int | None = None
    attention_probabilities_dropout_rate: float = 0.0
    # Whether to broadcast attention dropout across the query time dimension.
    broadcast_dropout_across_queries: bool = False
    use_bias: bool = False
    input_projection: QueryKeyValueProjectionConfig = dataclasses.field(
        default_factory=CombinedQueryKeyValueProjection
    )
    query_network: types_spec.SequenceLayerConfig | None = None
    key_network: types_spec.SequenceLayerConfig | None = None
    value_network: types_spec.SequenceLayerConfig | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types_spec.Initializer | None = None
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types_spec.Initializer | None = None
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    name: str | None = None


class LocalDotProductSelfAttention[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Block-local multi-headed dot-product self-attention layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `LocalDotProductSelfAttention`."""

    num_heads: int
    units_per_head: int
    # Block width used for block-local attention in layer mode.
    block_size: int
    # Number of past timesteps each query can attend to (>= 1).
    max_past_horizon: int
    # Number of future timesteps each query can attend to (>= 0).
    max_future_horizon: int = 0
    attention_probabilities_dropout_rate: float = 0.0
    # Optional custom dropout layer config overriding built-in dropout.
    experimental_attention_probabilities_dropout_config: (
        simple_spec.Dropout.Config | None
    ) = None
    # Whether to broadcast attention dropout across the query time dimension.
    broadcast_dropout_across_queries: bool = False
    use_bias: bool = False
    input_projection: QueryKeyValueProjectionConfig = dataclasses.field(
        default_factory=CombinedQueryKeyValueProjection
    )
    query_network: types_spec.SequenceLayerConfig | None = None
    key_network: types_spec.SequenceLayerConfig | None = None
    value_network: types_spec.SequenceLayerConfig | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types_spec.Initializer | None = None
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types_spec.Initializer | None = None
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Optional number of key/value heads for GQA/MQA (num_heads % num_kv_heads
    # == 0).
    num_kv_heads: int | None = None
    name: str | None = None


class DotProductAttention[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Multi-headed dot-product cross-attention layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `DotProductAttention`."""

    # Key in constants supplying the rank-3 source Sequence.
    source_name: str
    num_heads: int
    units_per_head: int
    attention_probabilities_dropout_rate: float = 0.0
    # Whether to broadcast attention dropout across the query time dimension.
    broadcast_dropout_across_queries: bool = False
    use_bias: bool = False
    # Input projection layout configuration (combined QKV is unsupported).
    input_projection: (
        QueryAndKeyValueProjection
        | SeparateQueryKeyValueProjection
        | QueryAndSharedKeyValueProjection
    ) = dataclasses.field(default_factory=QueryAndKeyValueProjection)
    query_network: types_spec.SequenceLayerConfig | None = None
    key_network: types_spec.SequenceLayerConfig | None = None
    value_network: types_spec.SequenceLayerConfig | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    name: str | None = None


class StreamingDotProductAttention[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Multi-headed streaming dot-product cross-attention layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `StreamingDotProductAttention`."""

    # Key in constants supplying the streaming rank-3 source Sequence.
    source_name: str
    num_heads: int
    units_per_head: int
    # Number of past source timesteps each query can attend to (>= 1).
    max_past_horizon: int
    # Number of future source timesteps each query can attend to (>= 0).
    max_future_horizon: int = 0
    attention_probabilities_dropout_rate: float = 0.0
    # Whether to broadcast attention dropout across the query time dimension.
    broadcast_dropout_across_queries: bool = False
    use_bias: bool = False
    # Input projection layout configuration (combined QKV is unsupported).
    input_projection: (
        QueryAndKeyValueProjection
        | SeparateQueryKeyValueProjection
        | QueryAndSharedKeyValueProjection
    ) = dataclasses.field(default_factory=QueryAndKeyValueProjection)
    query_network: types_spec.SequenceLayerConfig | None = None
    key_network: types_spec.SequenceLayerConfig | None = None
    value_network: types_spec.SequenceLayerConfig | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    # Whether to buffer queries by max_future_horizon steps in step().
    use_query_delay_buffer: bool = True
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types_spec.Initializer | None = None
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types_spec.Initializer | None = None
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Optional number of key/value heads for GQA/MQA (num_heads % num_kv_heads
    # == 0).
    num_kv_heads: int | None = None
    name: str | None = None


class StreamingLocalDotProductAttention[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Block-local multi-headed streaming dot-product cross-attention layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `StreamingLocalDotProductAttention`."""

    # Key in constants supplying the streaming rank-3 source Sequence.
    source_name: str
    num_heads: int
    units_per_head: int
    # Block width used for block-local attention in layer mode.
    block_size: int
    # Number of past source timesteps each query can attend to (>= 1).
    max_past_horizon: int
    # Number of future source timesteps each query can attend to (>= 0).
    max_future_horizon: int = 0
    attention_probabilities_dropout_rate: float = 0.0
    # Whether to broadcast attention dropout across the query time dimension.
    broadcast_dropout_across_queries: bool = False
    use_bias: bool = False
    # Input projection layout configuration (combined QKV is unsupported).
    input_projection: (
        QueryAndKeyValueProjection
        | SeparateQueryKeyValueProjection
        | QueryAndSharedKeyValueProjection
    ) = dataclasses.field(default_factory=QueryAndKeyValueProjection)
    query_network: types_spec.SequenceLayerConfig | None = None
    key_network: types_spec.SequenceLayerConfig | None = None
    value_network: types_spec.SequenceLayerConfig | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    # Whether to buffer queries by max_future_horizon steps in step().
    use_query_delay_buffer: bool = True
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types_spec.Initializer | None = None
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types_spec.Initializer | None = None
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Optional number of key/value heads for GQA/MQA (num_heads % num_kv_heads
    # == 0).
    num_kv_heads: int | None = None
    name: str | None = None


# pylint: disable=invalid-name,missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for attention symbols on a `sequence_layers.<backend>` module."""

  @property
  def CombinedQueryKeyValueProjection(
      self,
  ) -> type[CombinedQueryKeyValueProjection]:
    ...

  @property
  def CrossAttentionEmits(self) -> type[CrossAttentionEmits]:
    ...

  @property
  def DotProductAttention(self) -> type[DotProductAttention[Any, Any]]:
    ...

  @property
  def DotProductSelfAttention(self) -> type[DotProductSelfAttention[Any, Any]]:
    ...

  @property
  def LocalDotProductSelfAttention(
      self,
  ) -> type[LocalDotProductSelfAttention[Any, Any]]:
    ...

  @property
  def QueryAndKeyValueProjection(self) -> type[QueryAndKeyValueProjection]:
    ...

  @property
  def QueryAndSharedKeyValueProjection(
      self,
  ) -> type[QueryAndSharedKeyValueProjection]:
    ...

  @property
  def QueryKeyValueProjectionConfig(
      self,
  ) -> type[QueryKeyValueProjectionConfig]:
    ...

  @property
  def SelfAttentionEmits(self) -> type[SelfAttentionEmits]:
    ...

  @property
  def SeparateQueryKeyValueProjection(
      self,
  ) -> type[SeparateQueryKeyValueProjection]:
    ...

  @property
  def StreamingDotProductAttention(
      self,
  ) -> type[StreamingDotProductAttention[Any, Any]]:
    ...

  @property
  def StreamingLocalDotProductAttention(
      self,
  ) -> type[StreamingLocalDotProductAttention[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
