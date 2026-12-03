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
"""Attention sequence layers and QKV projection configs for MLX."""

import abc
from collections.abc import Callable, Mapping
import dataclasses
import logging
import math
from typing import Any, override

import mlx.core as mx
from sequence_layers.mlx import initializers
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import simple
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import attention as spec

__all__ = (
    # go/keep-sorted start
    'CombinedQueryKeyValueProjection',
    'CrossAttentionEmits',
    'DotProductAttention',
    'DotProductSelfAttention',
    'LocalDotProductSelfAttention',
    'QueryAndKeyValueProjection',
    'QueryAndSharedKeyValueProjection',
    'QueryKeyValueProjectionConfig',
    'SelfAttentionEmits',
    'SeparateQueryKeyValueProjection',
    'StreamingDotProductAttention',
    'StreamingLocalDotProductAttention',
    # go/keep-sorted end
)


_LOG = logging.getLogger(__name__)
_WARNED_EMITS_SDPA: set[tuple[str | None, str]] = set()

_DEFAULT_KERNEL_INIT = initializers.lecun_normal()
_STACKED_DEFAULT_KERNEL_INIT = initializers.lecun_normal(
    in_axis=-3, out_axis=-1, batch_axis=(-2,)
)
_DEFAULT_BIAS_INIT = initializers.zeros_init()
_DEFAULT_SINK_EMBEDDINGS_INIT = initializers.variance_scaling(
    1.0, 'fan_in', 'normal', out_axis=0
)
_DEFAULT_SINK_SCALARS_INIT = initializers.zeros_init()


# =============================================================================
# Emits Structures & QKV Projection Configs
# =============================================================================


@dataclasses.dataclass(frozen=True)
class SelfAttentionEmits:
  """Structure for emits produced by MLX self-attention layers."""

  # Attention probabilities [batch_size, query_time, num_heads, keys_time].
  probabilities: types.Sequence


@dataclasses.dataclass(frozen=True)
class CrossAttentionEmits:
  """Structure for emits produced by MLX cross-attention layers."""

  probabilities_by_source: Mapping[str, types.Sequence]


@dataclasses.dataclass(frozen=True)
class QueryKeyValueProjectionConfig(spec.QueryKeyValueProjectionConfig):
  """Base class for MLX QKV input projection configurations."""


@dataclasses.dataclass(frozen=True)
class CombinedQueryKeyValueProjection(
    QueryKeyValueProjectionConfig, spec.CombinedQueryKeyValueProjection
):
  """Single projection matrix for query, key, and value projections."""

  qkv_kernel_init: types.Initializer = _STACKED_DEFAULT_KERNEL_INIT
  bias_init: types.Initializer = _DEFAULT_BIAS_INIT
  # If true, share the key and value projection matrices.
  share_kv_projection: bool = False


@dataclasses.dataclass(frozen=True)
class SeparateQueryKeyValueProjection(
    QueryKeyValueProjectionConfig, spec.SeparateQueryKeyValueProjection
):
  """Separate projection matrices for query, key, and value projections."""

  q_kernel_init: types.Initializer = _DEFAULT_KERNEL_INIT
  k_kernel_init: types.Initializer = _DEFAULT_KERNEL_INIT
  v_kernel_init: types.Initializer = _DEFAULT_KERNEL_INIT
  bias_init: types.Initializer = _DEFAULT_BIAS_INIT


@dataclasses.dataclass(frozen=True)
class QueryAndKeyValueProjection(
    QueryKeyValueProjectionConfig, spec.QueryAndKeyValueProjection
):
  """Separate query and combined key/value projection matrices."""

  q_kernel_init: types.Initializer = _DEFAULT_KERNEL_INIT
  q_bias_init: types.Initializer = _DEFAULT_BIAS_INIT
  kv_kernel_init: types.Initializer = _STACKED_DEFAULT_KERNEL_INIT
  kv_bias_init: types.Initializer = _DEFAULT_BIAS_INIT


@dataclasses.dataclass(frozen=True)
class QueryAndSharedKeyValueProjection(
    QueryKeyValueProjectionConfig, spec.QueryAndSharedKeyValueProjection
):
  """Separate query and shared key/value projection matrices."""

  q_kernel_init: types.Initializer = _DEFAULT_KERNEL_INIT
  q_bias_init: types.Initializer = _DEFAULT_BIAS_INIT
  kv_kernel_init: types.Initializer = _DEFAULT_KERNEL_INIT
  kv_bias_init: types.Initializer = _DEFAULT_BIAS_INIT


# =============================================================================
# Internal Validation, PRNG, Scaling, and Masking Helpers
# =============================================================================


def get_num_kv_heads(config: Any) -> int:
  """Returns `config.num_kv_heads`, or `config.num_heads` when it is unset.

  `DotProductAttention.Config` has no `num_kv_heads` field, so that layer uses
  `num_heads` key/value heads.

  Args:
    config: The config of an MLX attention layer.
  """
  num_kv_heads = getattr(config, 'num_kv_heads', None)
  return config.num_heads if num_kv_heads is None else num_kv_heads


def _validate_heads(config: Any, name: str | None) -> None:
  """Validates the head counts and per-head dimension of `config`."""
  num_heads = config.num_heads
  units_per_head = config.units_per_head
  num_kv_heads = get_num_kv_heads(config)
  if num_heads <= 0:
    raise ValueError(f'Expected num_heads > 0 for {name}, got {num_heads}.')
  if units_per_head <= 0:
    raise ValueError(
        f'Expected units_per_head > 0 for {name}, got {units_per_head}.'
    )
  if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
    raise ValueError(
        f'num_heads ({num_heads}) must be divisible by positive '
        f'num_kv_heads ({num_kv_heads}) for {name}.'
    )


def _validate_subnetwork(net: types.SequenceLayer | None, label: str) -> None:
  """Validates that an optional Q/K/V network preserves time resolution."""
  if net is not None and (net.output_ratio != 1 or net.block_size != 1):
    raise ValueError(
        f'{label} network must have an output_ratio ({net.output_ratio}) of 1'
        f' and block_size ({net.block_size}) of 1.'
    )


def _get_attention_output_dtype(
    layer_name: str,
    input_dtype: types.DType,
    param_dtype: types.DType,
    compute_dtype: types.DType | None,
) -> types.DType:
  """Validates numeric real input dtype and returns promoted floating dtype."""
  if not (
      mx.issubdtype(input_dtype, mx.floating)
      or mx.issubdtype(input_dtype, mx.integer)
  ):
    raise ValueError(
        f'{layer_name} requires a floating-point or integer input dtype, got'
        f' {input_dtype=}.'
    )
  output_dtype = utils.get_promoted_dtype(
      input_dtype, param_dtype, dtype=compute_dtype
  )
  if not mx.issubdtype(output_dtype, mx.floating):
    raise ValueError(
        f'{layer_name} requires a floating-point output dtype, got'
        f' {output_dtype=}.'
    )
  return output_dtype


@typing.typed
def _project_array(
    values: typing.Shaped[typing.ArrayT, 'b t d_in'],
    weight: typing.Float[typing.ArrayT, 'd_in d_out'],
    bias: typing.Float[typing.ArrayT, 'd_out'] | None,
    *,
    dtype: types.DType,
) -> typing.Float[typing.ArrayT, 'b t d_out']:
  """Projects rank-3 `values` by `weight` and optional `bias` in `dtype`."""
  out = mx.matmul(values.astype(dtype), weight.astype(dtype))
  if bias is not None:
    out = out + bias.astype(dtype)
  return out


def _get_source(
    layer: object,
    source_name: str,
    constants: types.Constants | None,
) -> types.Sequence:
  """Extracts and validates a rank-3 source `Sequence` from `constants`."""
  if constants is None:
    raise ValueError(
        f'{layer} requires the source to be provided via constants, got:'
        f' {constants}'
    )
  source = constants.get(source_name)
  if source is None:
    raise ValueError(
        f'{layer} expected {source_name} to be present in constants, got:'
        f' {constants}'
    )
  if not isinstance(source, types.Sequence):
    raise ValueError(
        f'{layer} expected a Sequence for {source_name}, got: {source}'
    )
  if len(source.values.shape) != 3:
    raise ValueError(f'{layer} requires a rank 3 source, got: {source}')
  return source


@typing.typed
def _query_scale_vector(
    per_dim_scale: typing.Float[typing.ArrayT, 'h'] | None,
    query_scale: float | typing.ScalarFloat | None,
    units_per_head: int,
    dtype: types.DType,
    *,
    legacy: bool = False,
) -> typing.Float[typing.ArrayT, 'h'] | typing.Float[typing.ArrayT, '']:
  """Computes the per-dimension query scale vector with single bf16 rounding.

  Multiplies `r_softplus_0 * float(query_scale)` in Python `float` before
  multiplying by the `dtype` softplus array so `bfloat16` rounds once, matching
  JAX `_scale_query`.

  Args:
    per_dim_scale: Optional `[units_per_head]` learned parameter.
    query_scale: Explicit float scale or `None` (`1 / sqrt(units_per_head)`).
    units_per_head: Per-head feature dimension.
    dtype: Target compute dtype of `queries`.
    legacy: If true, computes `log1p(exp(per_dim_scale))` times a Python `float`
      scale, matching pre-0.3 MLX numerics.

  Returns:
    A `[units_per_head]` `mx.array` in `dtype`, or a scalar `mx.array` in
    `dtype` when `per_dim_scale` is `None`.
  """
  q_scale = (
      1.0 / math.sqrt(units_per_head)
      if query_scale is None
      else float(query_scale)
  )
  if per_dim_scale is not None:
    r_softplus_0 = 1.442695041
    pds = per_dim_scale.astype(dtype)
    if legacy:
      return (r_softplus_0 * q_scale) * mx.log1p(mx.exp(pds))
    scale = mx.array(r_softplus_0 * q_scale, dtype=dtype)
    softplus = mx.logaddexp(mx.zeros_like(pds), pds)
    return scale * softplus
  return mx.array(q_scale, dtype=dtype)


@typing.typed
def _scale_queries(
    queries: typing.Float[typing.ArrayT, 'b nq q h'],
    per_dim_scale: typing.Float[typing.ArrayT, 'h'] | None,
    query_scale: float | typing.ScalarFloat | None,
    units_per_head: int,
    *,
    legacy: bool = False,
) -> typing.Float[typing.ArrayT, 'b nq q h']:
  """Scales `[batch, num_heads, q_time, units_per_head]` queries."""
  return queries * _query_scale_vector(
      per_dim_scale, query_scale, units_per_head, queries.dtype, legacy=legacy
  )


@typing.typed
def _banded_mask(
    q_len: int, kv_len: int, num_lower: int, num_upper: int
) -> typing.Bool[typing.ArrayT, '1 1 q k']:
  """Builds a `[1, 1, q_len, kv_len]` banded boolean visibility mask."""
  row = mx.expand_dims(mx.arange(q_len), axis=1)
  col = mx.expand_dims(mx.arange(kv_len), axis=0)
  mask = (col >= row - num_lower) & (col <= row + num_upper)
  return mask.reshape(1, 1, q_len, kv_len)


@typing.typed
def _step_visibility_mask(
    max_past_horizon: int,
    max_future_horizon: int,
    query_time: int,
    key_time: int,
) -> typing.Bool[typing.ArrayT, '1 1 q k'] | None:
  """Computes the step-wise banded visibility mask (`None` for 1-frame step)."""
  if query_time == 1:
    return None
  return _banded_mask(
      query_time,
      key_time,
      num_lower=0,
      num_upper=max_past_horizon + max_future_horizon,
  )


def _convert_to_block(x: mx.array, block_size: int) -> mx.array:
  """Pads axis 1 of `x` to a multiple of `block_size` and reshapes to blocks."""
  batch_size, time = x.shape[:2]
  num_blocks = (time + block_size - 1) // block_size
  pad_right = num_blocks * block_size - time
  if pad_right > 0:
    paddings = [(0, 0)] * x.ndim
    paddings[1] = (0, pad_right)
    x = mx.pad(x, paddings)
  return x.reshape(batch_size, num_blocks, block_size, *x.shape[2:])


def _extract_block_context(
    x: mx.array,
    block_size: int,
    left_context: int,
    right_context: int,
    padding_val: float | bool = 0.0,
) -> mx.array:
  """Extracts `num_blocks` overlapping windows of width `W` along axis 1."""
  batch_size, time = x.shape[:2]
  window_size = block_size + left_context + right_context
  num_blocks = (time + block_size - 1) // block_size
  if num_blocks == 0:
    return mx.zeros((batch_size, 0, window_size, *x.shape[2:]), dtype=x.dtype)
  pad_right = num_blocks * block_size - time + right_context
  if left_context > 0 or pad_right > 0:
    paddings = [(0, 0)] * x.ndim
    paddings[1] = (left_context, pad_right)
    x = mx.pad(
        x, paddings, constant_values=mx.array(padding_val, dtype=x.dtype)
    )
  indices = (
      mx.arange(num_blocks, dtype=mx.int32)[:, None] * block_size
      + mx.arange(window_size, dtype=mx.int32)[None, :]
  )
  return mx.take(x, indices, axis=1)


class _BaseAttention(types.Emitting, abc.ABC):
  """Shared attention math, KV-cache helpers, and entry points for MLX."""

  per_dim_scale: typing.Float[typing.ArrayT, 'h'] | None
  sink_key_embeddings: typing.Float[typing.ArrayT, 's nq h'] | None
  sink_value_embeddings: typing.Float[typing.ArrayT, 's nk h'] | None
  sink_scalars: typing.Float[typing.ArrayT, 'nq'] | None
  attention_probabilities_dropout: simple.Dropout | None
  _has_custom_dropout: bool
  query_network: types.SequenceLayer | None
  key_network: types.SequenceLayer | None
  value_network: types.SequenceLayer | None
  config: Any

  def _init_subnetworks(self) -> None:
    """Builds and validates the optional Q/K/V networks from the config."""
    config = self.config
    self.query_network = (
        config.query_network.make()
        if config.query_network is not None
        else None
    )
    _validate_subnetwork(self.query_network, 'Query')
    self.key_network = (
        config.key_network.make() if config.key_network is not None else None
    )
    _validate_subnetwork(self.key_network, 'Key')
    self.value_network = (
        config.value_network.make()
        if config.value_network is not None
        else None
    )
    _validate_subnetwork(self.value_network, 'Value')

  def _init_dropout(
      self,
      *,
      rate: float,
      broadcast_across_queries: bool,
      experimental_config: simple.Dropout.Config | None = None,
  ) -> None:
    """Initializes `attention_probabilities_dropout` and fast-path flag."""
    if not 0.0 <= rate <= 1.0:
      raise ValueError(f'Dropout rate must be in [0, 1], got {rate=}.')
    if experimental_config is not None:
      self.attention_probabilities_dropout = experimental_config.make()
      self._has_custom_dropout = True
    elif rate > 0.0:
      broadcast_dims = (2,) if broadcast_across_queries else ()
      self.attention_probabilities_dropout = simple.Dropout.Config(
          rate=rate,
          broadcast_dims=broadcast_dims,
          name='attention_probabilities_dropout',
      ).make()
      self._has_custom_dropout = False
    else:
      self.attention_probabilities_dropout = None
      self._has_custom_dropout = False

  def _init_sinks_and_scale(self) -> None:
    """Allocates learned sink and `per_dim_scale` parameters at `__init__`."""
    param_dtype = self.config.param_dtype
    num_heads = self.config.num_heads
    units_per_head = self.config.units_per_head
    num_kv_heads = get_num_kv_heads(self.config)
    num_sinks = getattr(self.config, 'num_sink_embeddings', 0)
    use_scalars = getattr(self.config, 'use_sink_scalars', False)
    if num_sinks < 0:
      raise ValueError(f'Expected num_sink_embeddings >= 0, got {num_sinks}.')
    if num_sinks > 0 and use_scalars:
      raise ValueError('Cannot use both sink embeddings and sink scalars.')

    if num_sinks > 0:
      sink_emb_init = self.config.sink_embeddings_init
      self.sink_key_embeddings = types.asarray(
          sink_emb_init(
              None,
              (num_sinks, num_heads, units_per_head),
              param_dtype,
          )
      )
      self.sink_value_embeddings = types.asarray(
          sink_emb_init(
              None,
              (num_sinks, num_kv_heads, units_per_head),
              param_dtype,
          )
      )
      self.sink_scalars = None
    elif use_scalars:
      sink_scal_init = self.config.sink_scalars_init
      self.sink_key_embeddings = None
      self.sink_value_embeddings = None
      self.sink_scalars = types.asarray(
          sink_scal_init(None, (num_heads,), param_dtype)
      )
    else:
      self.sink_key_embeddings = None
      self.sink_value_embeddings = None
      self.sink_scalars = None

    if self.config.per_dim_scale:
      self.per_dim_scale = mx.zeros((units_per_head,), dtype=param_dtype)
    else:
      self.per_dim_scale = None

  def _num_sinks(self) -> int:
    """Returns the number of sink logits prepended to each attention row."""
    if self.sink_key_embeddings is not None:
      return self.sink_key_embeddings.shape[0]
    if self.sink_scalars is not None:
      return 1
    return 0

  @typing.typed
  def _compute_attention(
      self,
      queries: typing.Float[typing.ArrayT, 'b q nq h'],
      keys: typing.Float[typing.ArrayT, 'b k nk h'],
      values: typing.Float[typing.ArrayT, 'b k nk h'],
      mask: typing.Bool[typing.ArrayT, '#b #nq #q k'] | None,
      *,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None = None,
      num_query_blocks: int | None = None,
      get_logits_fn: Callable[[mx.array, mx.array], mx.array] | None = None,
  ) -> tuple[
      typing.Float[typing.ArrayT, 'b q nq h'],
      typing.Float[typing.ArrayT, 'b q nq p'] | tuple[()],
  ]:
    """Computes scaled dot-product attention via SDPA or manual softmax."""
    num_heads = self.config.num_heads
    units_per_head = self.config.units_per_head
    num_kv_heads = get_num_kv_heads(self.config)
    has_sink_embeddings = self.sink_key_embeddings is not None
    has_sink_scalars = self.sink_scalars is not None
    num_sinks = self._num_sinks()
    zero_fully_masked = bool(self.config.zero_fully_masked)
    if zero_fully_masked and num_sinks > 0:
      raise ValueError(
          'zero_fully_masked and sink_key_logits are incompatible.'
      )

    attn_dtype = utils.get_promoted_dtype(
        queries.dtype,
        keys.dtype,
        values.dtype,
        dtype=self.config.compute_dtype,
    )
    queries = queries.astype(attn_dtype)
    keys = keys.astype(attn_dtype)
    values = values.astype(attn_dtype)

    batch_size, q_t = queries.shape[:2]
    kv_t = keys.shape[1]
    if q_t == 0 or (kv_t + num_sinks) == 0:
      empty_ctx = mx.zeros(
          (batch_size, q_t, num_heads, units_per_head),
          dtype=attn_dtype,
      )
      if emit_attention_weights:
        empty_probs = mx.zeros(
            (batch_size, q_t, num_heads, kv_t + num_sinks),
            dtype=attn_dtype,
        )
        return empty_ctx, empty_probs
      return empty_ctx, ()

    legacy = self.config._legacy_numerics  # pylint: disable=protected-access
    soft_cap = self.config.attention_logits_soft_cap
    dropout_active = self._has_custom_dropout or (
        self.attention_probabilities_dropout is not None and training
    )
    can_use_sdpa = (
        not soft_cap
        and not dropout_active
        and get_logits_fn is None
        and not (legacy and has_sink_scalars)
    )

    if can_use_sdpa and not emit_attention_weights:
      q = mx.transpose(queries, (0, 2, 1, 3))
      k = mx.transpose(keys, (0, 2, 1, 3))
      v = mx.transpose(values, (0, 2, 1, 3))
      sdpa_mask = mask
      if has_sink_embeddings:
        assert self.sink_key_embeddings is not None
        assert self.sink_value_embeddings is not None
        scale_vec = _query_scale_vector(
            self.per_dim_scale,
            self.config.query_scale,
            units_per_head,
            k.dtype,
            legacy=legacy,
        )
        sink_k = self.sink_key_embeddings.astype(q.dtype)
        if legacy:
          q = q * scale_vec
          sink_k = sink_k / scale_vec
        else:
          # Scale k instead of q so q @ (k * scale).T applies the query scale
          # while q @ sink_k.T stays unscaled without dividing by scale.
          k = k * scale_vec
        sink_v = self.sink_value_embeddings.astype(v.dtype)
        num_groups = num_heads // num_kv_heads
        if num_groups > 1:
          sink_v = mx.repeat(sink_v, num_groups, axis=1)
          k = mx.repeat(k, num_groups, axis=1)
          v = mx.repeat(v, num_groups, axis=1)
        sink_k_b = mx.broadcast_to(
            mx.transpose(sink_k, (1, 0, 2))[None],
            (batch_size, num_heads, num_sinks, units_per_head),
        )
        sink_v_b = mx.broadcast_to(
            mx.transpose(sink_v, (1, 0, 2))[None],
            (batch_size, num_heads, num_sinks, units_per_head),
        )
        k = mx.concatenate([sink_k_b, k], axis=2)
        v = mx.concatenate([sink_v_b, v], axis=2)
        if sdpa_mask is not None:
          sink_mask = mx.ones(
              (
                  sdpa_mask.shape[0],
                  sdpa_mask.shape[1],
                  sdpa_mask.shape[2],
                  num_sinks,
              ),
              dtype=mx.bool_,
          )
          sdpa_mask = mx.concatenate([sink_mask, sdpa_mask], axis=-1)
      else:
        q = _scale_queries(
            q,
            self.per_dim_scale,
            self.config.query_scale,
            units_per_head,
            legacy=legacy,
        )

      sdpa_sinks = (
          self.sink_scalars.astype(q.dtype)
          if has_sink_scalars and self.sink_scalars is not None
          else None
      )
      context = mx.fast.scaled_dot_product_attention(
          q, k, v, scale=1.0, mask=sdpa_mask, sinks=sdpa_sinks
      )
      context = mx.transpose(context, (0, 2, 1, 3))
      if zero_fully_masked and mask is not None:
        any_valid = mx.transpose(
            mx.any(mask, axis=-1, keepdims=True), (0, 2, 1, 3)
        )
        context = mx.where(any_valid, context, mx.zeros_like(context))
      return context, ()

    if can_use_sdpa and emit_attention_weights:
      warn_key = (self.config.name, 'emit_attention_weights')
      if warn_key not in _WARNED_EMITS_SDPA:
        _WARNED_EMITS_SDPA.add(warn_key)
        _LOG.warning(
            'Materializing attention weights in layer_with_emits or'
            ' step_with_emits bypasses fused'
            ' mx.fast.scaled_dot_product_attention; call layer() or step()'
            ' when attention weights are not needed.'
        )

    num_groups = num_heads // num_kv_heads
    k_rep = mx.repeat(keys, num_groups, axis=2) if num_groups > 1 else keys
    v_rep = mx.repeat(values, num_groups, axis=2) if num_groups > 1 else values

    q = mx.transpose(queries, (0, 2, 1, 3))
    k = mx.transpose(k_rep, (0, 2, 1, 3))
    v = mx.transpose(v_rep, (0, 2, 1, 3))

    sink_logits: mx.array | None = None
    if has_sink_embeddings:
      assert self.sink_key_embeddings is not None
      sink_k = self.sink_key_embeddings.astype(q.dtype)
      sink_logits = mx.matmul(q, mx.transpose(sink_k, (1, 2, 0)))

    q = _scale_queries(
        q,
        self.per_dim_scale,
        self.config.query_scale,
        units_per_head,
        legacy=legacy,
    )
    if get_logits_fn is not None:
      assert num_query_blocks is not None
      orig_b = batch_size // num_query_blocks
      q_5d = mx.transpose(
          q.reshape(orig_b, num_query_blocks, num_heads, q_t, units_per_head),
          (0, 1, 3, 2, 4),
      )
      k_5d = mx.transpose(
          k.reshape(orig_b, num_query_blocks, num_heads, kv_t, units_per_head),
          (0, 1, 3, 2, 4),
      )
      logits = mx.transpose(
          get_logits_fn(q_5d, k_5d).astype(attn_dtype), (0, 2, 1, 3, 4)
      ).reshape(batch_size, num_heads, q_t, kv_t)
    else:
      logits = mx.matmul(q, mx.transpose(k, (0, 1, 3, 2)))

    full_mask = mask
    if has_sink_embeddings:
      assert self.sink_value_embeddings is not None
      assert sink_logits is not None
      sink_v = self.sink_value_embeddings.astype(v.dtype)
      if num_groups > 1:
        sink_v = mx.repeat(sink_v, num_groups, axis=1)
      sink_v_t = mx.transpose(sink_v, (1, 0, 2))
      sink_v_b = mx.broadcast_to(sink_v_t[None], (batch_size,) + sink_v_t.shape)
      v = mx.concatenate([sink_v_b, v], axis=2)
      logits = mx.concatenate([sink_logits, logits], axis=-1)
      if full_mask is not None:
        sink_mask = mx.ones(
            (
                full_mask.shape[0],
                full_mask.shape[1],
                full_mask.shape[2],
                num_sinks,
            ),
            dtype=mx.bool_,
        )
        full_mask = mx.concatenate([sink_mask, full_mask], axis=-1)
    elif has_sink_scalars:
      assert self.sink_scalars is not None
      sink_logit = mx.broadcast_to(
          self.sink_scalars.astype(logits.dtype)[None, :, None, None],
          (batch_size, num_heads, q_t, 1),
      )
      logits = mx.concatenate([sink_logit, logits], axis=-1)
      if legacy:
        sink_v = mx.zeros((batch_size, num_heads, 1, units_per_head), v.dtype)
        v = mx.concatenate([sink_v, v], axis=2)
      if full_mask is not None:
        sink_mask = mx.ones(
            (full_mask.shape[0], full_mask.shape[1], full_mask.shape[2], 1),
            dtype=mx.bool_,
        )
        full_mask = mx.concatenate([sink_mask, full_mask], axis=-1)

    if soft_cap:
      cap = float(soft_cap)
      logits = mx.tanh(logits / cap) * cap

    if full_mask is not None:
      fill = max(-1e9, -float(mx.finfo(logits.dtype).max))
      large_neg = mx.array(fill, dtype=logits.dtype)
      logits = mx.where(full_mask, logits, large_neg)

    if legacy:
      weights = mx.softmax(logits.astype(mx.float32), axis=-1)
    else:
      weights = mx.softmax(logits, axis=-1, precise=True)
    weights = weights.astype(v.dtype)
    if dropout_active and self.attention_probabilities_dropout is not None:
      if num_query_blocks is not None:
        orig_b = batch_size // num_query_blocks
        p_dim = weights.shape[-1]
        weights_5d = mx.transpose(
            weights.reshape(orig_b, num_query_blocks, num_heads, q_t, p_dim),
            (0, 2, 1, 3, 4),
        )
        if self._has_custom_dropout:
          weights_5d = self.attention_probabilities_dropout.apply_dropout(
              weights_5d, training=training, constants=constants
          )
        else:
          weights_4d = weights_5d.reshape(
              orig_b, num_heads, num_query_blocks * q_t, p_dim
          )
          weights_4d = self.attention_probabilities_dropout.apply_dropout(
              weights_4d, training=training, constants=constants
          )
          weights_5d = weights_4d.reshape(
              orig_b, num_heads, num_query_blocks, q_t, p_dim
          )
        weights = mx.transpose(weights_5d, (0, 2, 1, 3, 4)).reshape(
            batch_size, num_heads, q_t, p_dim
        )
      else:
        weights = self.attention_probabilities_dropout.apply_dropout(
            weights, training=training, constants=constants
        )
    if zero_fully_masked and mask is not None:
      any_valid = mx.any(mask, axis=-1, keepdims=True)
      weights = mx.where(any_valid, weights, mx.zeros_like(weights))

    attn_weights = (
        weights[..., 1:] if has_sink_scalars and not legacy else weights
    )
    context = mx.matmul(attn_weights, v)
    context = mx.transpose(context, (0, 2, 1, 3))
    if emit_attention_weights:
      return context, mx.transpose(weights, (0, 2, 1, 3))
    return context, ()

  @typing.typed
  def _compute_local_attention(
      self,
      queries: typing.Float[typing.ArrayT, 'b q nq h'],
      keys: typing.Float[typing.ArrayT, 'b k nk h'],
      values: typing.Float[typing.ArrayT, 'b k nk h'],
      keys_mask: typing.Bool[typing.ArrayT, 'b k'],
      *,
      block_size: int,
      max_past_horizon: int,
      max_future_horizon: int,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None = None,
      get_logits_fn: Callable[[mx.array, mx.array], mx.array] | None = None,
  ) -> tuple[
      typing.Float[typing.ArrayT, 'b q nq h'],
      typing.Float[typing.ArrayT, 'b q nq p'] | tuple[()],
  ]:
    """Computes `O(T * W)` block-local sliding-window attention."""
    if queries.shape[1] != keys.shape[1]:
      raise ValueError(
          f'Expected {queries.shape[1]=} to match {keys.shape[1]=}'
      )
    num_heads = self.config.num_heads
    units_per_head = self.config.units_per_head
    num_kv_heads = get_num_kv_heads(self.config)
    if get_logits_fn is not None and num_heads != num_kv_heads:
      raise NotImplementedError(
          f'get_logits_fn is incompatible with {num_heads=} != {num_kv_heads=}.'
      )

    num_sinks = self._num_sinks()
    if self.config.zero_fully_masked and num_sinks > 0:
      raise ValueError(
          'zero_fully_masked and sink_key_logits are incompatible.'
      )

    attn_dtype = utils.get_promoted_dtype(
        queries.dtype,
        keys.dtype,
        values.dtype,
        dtype=self.config.compute_dtype,
    )
    batch_size, orig_t = queries.shape[:2]
    window_size = max_past_horizon + block_size + max_future_horizon
    if orig_t == 0:
      empty_ctx = mx.zeros(
          (batch_size, 0, num_heads, units_per_head), dtype=attn_dtype
      )
      if emit_attention_weights:
        empty_probs = mx.zeros(
            (batch_size, 0, num_heads, window_size + num_sinks),
            dtype=attn_dtype,
        )
        return empty_ctx, empty_probs
      return empty_ctx, ()

    queries = queries.astype(attn_dtype)
    keys = keys.astype(attn_dtype)
    values = values.astype(attn_dtype)
    q_blocks = _convert_to_block(queries, block_size)
    num_blocks = q_blocks.shape[1]
    k_windows = _extract_block_context(
        keys, block_size, max_past_horizon, max_future_horizon, padding_val=0.0
    )
    v_windows = _extract_block_context(
        values,
        block_size,
        max_past_horizon,
        max_future_horizon,
        padding_val=0.0,
    )
    mask_windows = _extract_block_context(
        keys_mask,
        block_size,
        max_past_horizon,
        max_future_horizon,
        padding_val=False,
    )
    local_mask = _banded_mask(
        block_size,
        window_size,
        num_lower=0,
        num_upper=max_past_horizon + max_future_horizon,
    )
    folded_batch = batch_size * num_blocks
    valid_mask = mask_windows.reshape(folded_batch, 1, 1, window_size) & (
        local_mask
    )
    ctx_folded, probs_folded = self._compute_attention(
        q_blocks.reshape(folded_batch, block_size, num_heads, units_per_head),
        k_windows.reshape(
            folded_batch, window_size, num_kv_heads, units_per_head
        ),
        v_windows.reshape(
            folded_batch, window_size, num_kv_heads, units_per_head
        ),
        valid_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
        num_query_blocks=num_blocks,
        get_logits_fn=get_logits_fn,
    )
    context = ctx_folded.reshape(
        batch_size, num_blocks * block_size, num_heads, units_per_head
    )[:, :orig_t]
    if emit_attention_weights:
      assert isinstance(probs_folded, mx.array)
      probs = probs_folded.reshape(
          batch_size, num_blocks * block_size, num_heads, probs_folded.shape[-1]
      )[:, :orig_t]
      return context, probs
    return context, ()

  @typing.typed
  def _step_windowed_kv_cache(
      self,
      queries: types.Sequence,
      keys: types.Sequence,
      values: types.Sequence,
      step_kv_mask: typing.Bool[typing.ArrayT, 'b s'],
      kv_buf_k: typing.Float[typing.ArrayT, 'b c nk h'],
      kv_buf_v: typing.Float[typing.ArrayT, 'b c nk h'],
      kv_buf_mask: typing.Bool[typing.ArrayT, 'b c'],
      time_step: typing.Int[typing.ArrayT, 'b'],
      *,
      max_past_horizon: int,
      max_future_horizon: int,
      use_kv_cache_ringbuffer: bool,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[
      typing.Float[typing.ArrayT, 'b q nq h'],
      typing.Float[typing.ArrayT, 'b q nq p'] | tuple[()],
      typing.Float[typing.ArrayT, 'b c nk h'],
      typing.Float[typing.ArrayT, 'b c nk h'],
      typing.Bool[typing.ArrayT, 'b c'],
  ]:
    """Runs one FIFO or ring-buffer step (supporting multi-frame chunks)."""
    x_time = queries.shape[1]
    kv_buffer_size = kv_buf_k.shape[1]
    combined_k = mx.concatenate([kv_buf_k, keys.values], axis=1)
    combined_v = mx.concatenate([kv_buf_v, values.values], axis=1)
    combined_mask = mx.concatenate([kv_buf_mask, step_kv_mask], axis=1)

    if use_kv_cache_ringbuffer:
      # Each batch item has its own write cursor, so all timing arrays carry a
      # leading batch axis.
      t0 = time_step[:, None]
      newest_time_old = t0 - 1
      newest_pos_old = newest_time_old % kv_buffer_size
      phys_old = mx.arange(kv_buffer_size)
      dist_old = (newest_pos_old - phys_old + kv_buffer_size) % kv_buffer_size
      temporal_old = newest_time_old - dist_old
      temporal_new = t0 + mx.arange(x_time)
      temporal = mx.concatenate([temporal_old, temporal_new], axis=1)

      q_times = t0 - max_future_horizon + mx.arange(x_time)
      kv_times = temporal[:, None, :]
      causal = kv_times <= (q_times[:, :, None] + max_future_horizon)
      finite = kv_times >= (q_times[:, :, None] - max_past_horizon)
      kv_valid = combined_mask[:, None, None, :] & (causal & finite)[:, None]

      context, probs = self._compute_attention(
          queries.values,
          combined_k,
          combined_v,
          kv_valid,
          emit_attention_weights=emit_attention_weights,
          training=training,
          constants=constants,
      )

      if emit_attention_weights and isinstance(probs, mx.array):
        order = mx.argsort(temporal, axis=1)[:, None, None, :]
        probs = mx.take_along_axis(probs, order, axis=-1)

      if x_time > 0:
        w = min(x_time, kv_buffer_size)
        offset = x_time - w
        positions = (t0 + offset + mx.arange(w)) % kv_buffer_size
        k_write = keys.values[:, offset:]
        v_write = values.values[:, offset:]
        m_write = step_kv_mask[:, offset:]
        idx_4d = mx.broadcast_to(positions[:, :, None, None], k_write.shape)
        kv_buf_k = mx.put_along_axis(kv_buf_k, idx_4d, k_write, axis=1)
        kv_buf_v = mx.put_along_axis(kv_buf_v, idx_4d, v_write, axis=1)
        kv_buf_mask = mx.put_along_axis(kv_buf_mask, positions, m_write, axis=1)
    else:
      kv_valid = combined_mask[:, None, None, :]
      vis_mask = _step_visibility_mask(
          max_past_horizon, max_future_horizon, x_time, combined_k.shape[1]
      )
      if vis_mask is not None:
        kv_valid = kv_valid & vis_mask
      context, probs = self._compute_attention(
          queries.values,
          combined_k,
          combined_v,
          kv_valid,
          emit_attention_weights=emit_attention_weights,
          training=training,
          constants=constants,
      )
      kv_buf_k = combined_k[:, -kv_buffer_size:]
      kv_buf_v = combined_v[:, -kv_buffer_size:]
      kv_buf_mask = combined_mask[:, -kv_buffer_size:]

    return context, probs, kv_buf_k, kv_buf_v, kv_buf_mask

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    if len(input_shape) != 1:
      raise ValueError(
          f'{type(self).__name__} requires rank 3 input got:'
          f' {(None, None) + tuple(input_shape)}'
      )
    return (self.config.num_heads, self.config.units_per_head)

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _get_attention_output_dtype(
        type(self).__name__,
        input_dtype,
        self.config.param_dtype,
        self.config.compute_dtype,
    )

  @abc.abstractmethod
  def _layer_impl(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.Emits]:
    """Applies attention over `x`, emitting probabilities if requested."""

  @abc.abstractmethod
  def _step_impl(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    """Steps attention on `x`, emitting probabilities if requested."""

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    output, _ = self._layer_impl(
        x, training=training, constants=constants, emit_attention_weights=False
    )
    return output

  @override
  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    """Applies attention over `x` and emits its attention probabilities.

    Self-attention layers emit `SelfAttentionEmits` and cross-attention layers
    emit `CrossAttentionEmits`. Materializing attention probabilities bypasses
    fused `mx.fast.scaled_dot_product_attention` and logs a one-time warning;
    call `layer()` when attention weights are not needed.
    """
    return self._layer_impl(
        x, training=training, constants=constants, emit_attention_weights=True
    )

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
    output, new_state, _ = self._step_impl(
        x,
        state,
        training=training,
        constants=constants,
        emit_attention_weights=False,
    )
    return output, new_state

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
    """Steps attention on `x` and emits its attention probabilities.

    Self-attention layers emit `SelfAttentionEmits` and cross-attention layers
    emit `CrossAttentionEmits`. Materializing attention probabilities bypasses
    fused `mx.fast.scaled_dot_product_attention` and logs a one-time warning;
    call `step()` when attention weights are not needed.
    """
    return self._step_impl(
        x,
        state,
        training=training,
        constants=constants,
        emit_attention_weights=True,
    )


# =============================================================================
# Self-Attention Layers
# =============================================================================


class _BaseSelfAttention(_BaseAttention):
  """Shared implementation for `DotProductSelfAttention` and `Local`."""

  qkv_proj: typing.Float[typing.ArrayT, 'd_in d_qkv'] | None
  qkv_bias: typing.Float[typing.ArrayT, 'd_qkv'] | None
  q_proj: typing.Float[typing.ArrayT, 'd_in d_q'] | None
  q_bias: typing.Float[typing.ArrayT, 'd_q'] | None
  kv_proj: typing.Float[typing.ArrayT, 'd_in d_kv'] | None
  kv_bias: typing.Float[typing.ArrayT, 'd_kv'] | None

  def _init_self_attention(
      self,
      *,
      min_past_horizon: int,
      experimental_dropout: simple.Dropout.Config | None,
  ) -> None:
    """Shared validation and setup for `DotProductSelfAttention` and `Local`."""
    config = self.config
    _validate_heads(config, self.name)
    num_kv_heads = get_num_kv_heads(config)
    if isinstance(
        config.input_projection, CombinedQueryKeyValueProjection
    ) and (config.num_heads != num_kv_heads):
      raise ValueError(f'num_query_heads={config.num_heads} != {num_kv_heads=}')

    if config.max_past_horizon < min_past_horizon:
      raise ValueError(
          f'Expected max_past_horizon >= {min_past_horizon} for {self.name},'
          f' got {config.max_past_horizon}.'
      )
    min_future = 0 if min_past_horizon >= 1 else -1
    if config.max_future_horizon < min_future:
      raise ValueError(
          f'Expected max_future_horizon >= {min_future} for {self.name},'
          f' got {config.max_future_horizon}.'
      )
    if config.max_past_horizon == 0 and config.max_future_horizon == 0:
      raise ValueError(
          'Both max_past_horizon and max_future_horizon are 0, which is'
          f' invalid for {self.name}.'
      )
    if (
        config.attention_logits_soft_cap is not None
        and config.attention_logits_soft_cap < 0.0
    ):
      raise ValueError(
          f'{config.attention_logits_soft_cap=} should be None or non-neg.'
      )
    if config.use_kv_cache_ringbuffer and (
        config.num_sink_embeddings > 0 or config.use_sink_scalars
    ):
      raise NotImplementedError(
          'Sinks are not supported with use_kv_cache_ringbuffer.'
      )

    self._init_sinks_and_scale()
    self._init_dropout(
        rate=config.attention_probabilities_dropout_rate,
        broadcast_across_queries=config.broadcast_dropout_across_queries,
        experimental_config=experimental_dropout,
    )
    self._init_subnetworks()

    self.qkv_proj = None
    self.qkv_bias = None
    self.q_proj = None
    self.q_bias = None
    self.kv_proj = None
    self.kv_bias = None

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Allocates QKV projection weights on first input."""
    del constants
    in_features = input_spec.shape[-1]
    if self.qkv_proj is not None or self.q_proj is not None:
      built_proj = self.qkv_proj if self.qkv_proj is not None else self.q_proj
      assert built_proj is not None
      expected_in = built_proj.shape[0]
      if in_features != expected_in:
        raise ValueError(
            f'{type(self).__name__} expected input feature dimension'
            f' {expected_in}, got {in_features}.'
        )
      return
    config = self.config
    proj = config.input_projection
    param_dtype = config.param_dtype
    q_dim = config.num_heads * config.units_per_head
    kv_dim = get_num_kv_heads(config) * config.units_per_head

    if isinstance(proj, CombinedQueryKeyValueProjection):
      num_stacked = 2 if proj.share_kv_projection else 3
      qkv_w = types.asarray(
          proj.qkv_kernel_init(
              None, (in_features, num_stacked, q_dim), param_dtype
          )
      )
      self.qkv_proj = qkv_w.reshape(in_features, num_stacked * q_dim)
      if config.use_bias:
        self.qkv_bias = types.asarray(
            proj.bias_init(None, (num_stacked * q_dim,), param_dtype)
        )
    elif isinstance(proj, SeparateQueryKeyValueProjection):
      self.q_proj = types.asarray(
          proj.q_kernel_init(None, (in_features, q_dim), param_dtype)
      )
      k_w = types.asarray(
          proj.k_kernel_init(None, (in_features, kv_dim), param_dtype)
      )
      v_w = types.asarray(
          proj.v_kernel_init(None, (in_features, kv_dim), param_dtype)
      )
      self.kv_proj = mx.concatenate([k_w, v_w], axis=-1)
      if config.use_bias:
        self.q_bias = types.asarray(proj.bias_init(None, (q_dim,), param_dtype))
        k_b = types.asarray(proj.bias_init(None, (kv_dim,), param_dtype))
        v_b = types.asarray(proj.bias_init(None, (kv_dim,), param_dtype))
        self.kv_bias = mx.concatenate([k_b, v_b], axis=-1)
    elif isinstance(proj, QueryAndKeyValueProjection):
      self.q_proj = types.asarray(
          proj.q_kernel_init(None, (in_features, q_dim), param_dtype)
      )
      kv_w = types.asarray(
          proj.kv_kernel_init(None, (in_features, 2, kv_dim), param_dtype)
      )
      self.kv_proj = kv_w.reshape(in_features, 2 * kv_dim)
      if config.use_bias:
        self.q_bias = types.asarray(
            proj.q_bias_init(None, (q_dim,), param_dtype)
        )
        self.kv_bias = types.asarray(
            proj.kv_bias_init(None, (2 * kv_dim,), param_dtype)
        )
    elif isinstance(proj, QueryAndSharedKeyValueProjection):
      self.q_proj = types.asarray(
          proj.q_kernel_init(None, (in_features, q_dim), param_dtype)
      )
      self.kv_proj = types.asarray(
          proj.kv_kernel_init(None, (in_features, kv_dim), param_dtype)
      )
      if config.use_bias:
        self.q_bias = types.asarray(
            proj.q_bias_init(None, (q_dim,), param_dtype)
        )
        self.kv_bias = types.asarray(
            proj.kv_bias_init(None, (kv_dim,), param_dtype)
        )
    else:
      raise ValueError(f'Unsupported input_projection: {proj!r}')

  def _project_qkv(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence, types.Sequence]:
    """Projects rank-3 input `x` to `(queries, keys, values)` sequences."""
    b, t = x.shape[:2]
    config = self.config
    q_shape = (b, t, config.num_heads, config.units_per_head)
    kv_shape = (b, t, get_num_kv_heads(config), config.units_per_head)
    proj_dtype = self.get_output_dtype(x.dtype)

    if self.qkv_proj is not None:
      qkv = _project_array(
          x.values, self.qkv_proj, self.qkv_bias, dtype=proj_dtype
      )
      proj = config.input_projection
      if isinstance(proj, CombinedQueryKeyValueProjection) and (
          proj.share_kv_projection
      ):
        q, k = mx.split(qkv, 2, axis=-1)
        q = q.reshape(q_shape)
        k = k.reshape(kv_shape)
        val = k
      else:
        q, k, val = mx.split(qkv, 3, axis=-1)
        q = q.reshape(q_shape)
        k = k.reshape(kv_shape)
        val = val.reshape(kv_shape)
    else:
      assert self.q_proj is not None and self.kv_proj is not None
      q = _project_array(x.values, self.q_proj, self.q_bias, dtype=proj_dtype)
      q = q.reshape(q_shape)

      kv = _project_array(
          x.values, self.kv_proj, self.kv_bias, dtype=proj_dtype
      )
      if isinstance(config.input_projection, QueryAndSharedKeyValueProjection):
        k = kv.reshape(kv_shape)
        val = k
      else:
        k, val = mx.split(kv, 2, axis=-1)
        k = k.reshape(kv_shape)
        val = val.reshape(kv_shape)

    return (
        types.Sequence(q, x.mask),
        types.Sequence(k, x.mask),
        types.Sequence(val, x.mask),
    )

  @property
  @override
  def supports_step(self) -> bool:
    config = self.config
    return (
        config.max_past_horizon >= 0
        and config.max_future_horizon >= 0
        and (self.query_network is None or self.query_network.supports_step)
        and (self.key_network is None or self.key_network.supports_step)
        and (self.value_network is None or self.value_network.supports_step)
    )

  @property
  @override
  def input_latency(self) -> int:
    return max(0, self.config.max_future_horizon)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    past = (
        -math.inf
        if self.config.max_past_horizon == -1
        else -self.config.max_past_horizon
    )
    future = (
        math.inf
        if self.config.max_future_horizon == -1
        else self.config.max_future_horizon
    )
    return {0: (past, future)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if len(input_spec.shape) != 1:
      raise ValueError(
          f'{type(self).__name__} requires rank 3 input got:'
          f' {(None, None) + tuple(input_spec.shape)}'
      )
    compute_dtype = self.get_output_dtype(input_spec.dtype)
    num_heads = self.config.num_heads
    units_per_head = self.config.units_per_head
    num_kv_heads = get_num_kv_heads(self.config)
    max_past = max(0, self.config.max_past_horizon)
    max_future = max(0, self.config.max_future_horizon)
    kv_buffer_size = max_past + max_future

    kv_shape = (
        batch_size,
        kv_buffer_size,
        num_kv_heads,
        units_per_head,
    )
    kv_buffer_keys = mx.zeros(kv_shape, dtype=compute_dtype)
    kv_buffer_values = mx.zeros(kv_shape, dtype=compute_dtype)
    kv_buffer_mask = mx.zeros((batch_size, kv_buffer_size), dtype=mx.bool_)
    time_step = mx.zeros((batch_size,), dtype=mx.int32)

    q_spec = types.ShapeDType((num_heads, units_per_head), compute_dtype)
    kv_spec = types.ShapeDType((num_kv_heads, units_per_head), compute_dtype)
    q_net_state: types.State = ()
    if self.query_network is not None:
      q_net_state = self.query_network.get_initial_state(
          batch_size, q_spec, training=training, constants=constants
      )
    k_net_state: types.State = ()
    if self.key_network is not None:
      k_net_state = self.key_network.get_initial_state(
          batch_size, kv_spec, training=training, constants=constants
      )
    v_net_state: types.State = ()
    if self.value_network is not None:
      v_net_state = self.value_network.get_initial_state(
          batch_size, kv_spec, training=training, constants=constants
      )

    if max_future > 0:
      q_delay_values = mx.zeros(
          (batch_size, max_future, num_heads, units_per_head),
          dtype=compute_dtype,
      )
      q_delay_mask = mx.zeros((batch_size, max_future), dtype=mx.bool_)
    else:
      q_delay_values = ()
      q_delay_mask = ()

    return (
        kv_buffer_keys,
        kv_buffer_values,
        kv_buffer_mask,
        time_step,
        q_net_state,
        k_net_state,
        v_net_state,
        q_delay_values,
        q_delay_mask,
    )

  def _attend_self_layer(
      self,
      queries: mx.array,
      keys: mx.array,
      values: mx.array,
      keys_mask: mx.array,
      *,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[mx.array, mx.array | tuple[()]]:
    t = queries.shape[1]
    valid_mask = keys_mask[:, None, None, :]
    if self.config.max_past_horizon >= 0 or self.config.max_future_horizon >= 0:
      past = (
          max(0, t - 1)
          if self.config.max_past_horizon == -1
          else self.config.max_past_horizon
      )
      future = (
          max(0, t - 1)
          if self.config.max_future_horizon == -1
          else self.config.max_future_horizon
      )
      valid_mask = valid_mask & _banded_mask(t, t, past, future)
    return self._compute_attention(
        queries,
        keys,
        values,
        valid_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )

  @override
  def _layer_impl(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.Emits]:
    self._build(x.channel_spec, constants=constants)
    queries, keys, values = self._project_qkv(x)
    if self.query_network is not None:
      queries = self.query_network.layer(
          queries, training=training, constants=constants
      )
    if self.key_network is not None:
      keys = self.key_network.layer(
          keys, training=training, constants=constants
      )
    if self.value_network is not None:
      values = self.value_network.layer(
          values, training=training, constants=constants
      )

    values = values.mask_invalid()
    keys_mask = utils.combine_mask(keys.mask, values.mask)
    context, probs = self._attend_self_layer(
        queries.values,
        keys.values,
        values.values,
        keys_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )
    emits: types.Emits = ()
    if emit_attention_weights:
      assert isinstance(probs, mx.array)
      emits = SelfAttentionEmits(types.Sequence(probs, queries.mask))
    return types.Sequence(context, queries.mask), emits

  @override
  def _step_impl(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    if not self.supports_step:
      raise ValueError(f'{self} is not steppable.')
    self._build(x.channel_spec, constants=constants)
    queries, keys, values = self._project_qkv(x)
    (
        kv_buf_k,
        kv_buf_v,
        kv_buf_mask,
        time_step,
        q_net_state,
        k_net_state,
        v_net_state,
        q_delay_values,
        q_delay_mask,
    ) = state

    if self.query_network is not None:
      queries, q_net_state = self.query_network.step(
          queries, q_net_state, training=training, constants=constants
      )
    if self.key_network is not None:
      keys, k_net_state = self.key_network.step(
          keys, k_net_state, training=training, constants=constants
      )
    if self.value_network is not None:
      values, v_net_state = self.value_network.step(
          values, v_net_state, training=training, constants=constants
      )

    values = values.mask_invalid()
    step_kv_mask = utils.combine_mask(keys.mask, values.mask)
    x_time = x.shape[1]

    if self.config.max_future_horizon > 0:
      q_delay_values = mx.concatenate([q_delay_values, queries.values], axis=1)
      q_delay_mask = mx.concatenate([q_delay_mask, queries.mask], axis=1)
      queries = types.Sequence(
          q_delay_values[:, :x_time], q_delay_mask[:, :x_time]
      )
      q_delay_values = q_delay_values[:, x_time:]
      q_delay_mask = q_delay_mask[:, x_time:]

    context, probs, kv_buf_k, kv_buf_v, kv_buf_mask = (
        self._step_windowed_kv_cache(
            queries,
            keys,
            values,
            step_kv_mask,
            kv_buf_k,
            kv_buf_v,
            kv_buf_mask,
            time_step,
            max_past_horizon=self.config.max_past_horizon,
            max_future_horizon=self.config.max_future_horizon,
            use_kv_cache_ringbuffer=self.config.use_kv_cache_ringbuffer,
            emit_attention_weights=emit_attention_weights,
            training=training,
            constants=constants,
        )
    )

    new_state = (
        kv_buf_k,
        kv_buf_v,
        kv_buf_mask,
        time_step + x_time,
        q_net_state,
        k_net_state,
        v_net_state,
        q_delay_values,
        q_delay_mask,
    )
    emits: types.Emits = ()
    if emit_attention_weights:
      assert isinstance(probs, mx.array)
      emits = SelfAttentionEmits(types.Sequence(probs, queries.mask))
    return types.Sequence(context, queries.mask), new_state, emits


class DotProductSelfAttention(
    _BaseSelfAttention,
    spec.DotProductSelfAttention[types.Sequence, types.ChannelSpec],
):
  """Multi-headed dot-product self-attention layer for MLX."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.DotProductSelfAttention.Config):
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
    query_network: types.SequenceLayerConfig | None = None
    key_network: types.SequenceLayerConfig | None = None
    value_network: types.SequenceLayerConfig | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types.Initializer = _DEFAULT_SINK_EMBEDDINGS_INIT
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types.Initializer = _DEFAULT_SINK_SCALARS_INIT
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Reproduces pre-0.3 MLX attention numerics for exported-graph
    # compatibility. Has no JAX equivalent; may be removed in a future release.
    _legacy_numerics: bool = False
    name: str | None = None

    @override
    def make(self) -> 'DotProductSelfAttention':
      return DotProductSelfAttention(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self._init_self_attention(min_past_horizon=-1, experimental_dropout=None)


class LocalDotProductSelfAttention(
    _BaseSelfAttention,
    spec.LocalDotProductSelfAttention[types.Sequence, types.ChannelSpec],
):
  """Block-local multi-headed dot-product self-attention layer for MLX."""

  @dataclasses.dataclass(frozen=True)
  class Config(
      types.SequenceLayerConfig, spec.LocalDotProductSelfAttention.Config
  ):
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
        simple.Dropout.Config | None
    ) = None
    # Whether to broadcast attention dropout across the query time dimension.
    broadcast_dropout_across_queries: bool = False
    use_bias: bool = False
    input_projection: QueryKeyValueProjectionConfig = dataclasses.field(
        default_factory=CombinedQueryKeyValueProjection
    )
    query_network: types.SequenceLayerConfig | None = None
    key_network: types.SequenceLayerConfig | None = None
    value_network: types.SequenceLayerConfig | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types.Initializer = _DEFAULT_SINK_EMBEDDINGS_INIT
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types.Initializer = _DEFAULT_SINK_SCALARS_INIT
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Optional number of key/value heads for Grouped Query Attention.
    num_kv_heads: int | None = None
    # Reproduces pre-0.3 MLX attention numerics for exported-graph
    # compatibility. Has no JAX equivalent; may be removed in a future release.
    _legacy_numerics: bool = False
    name: str | None = None

    @override
    def make(self) -> 'LocalDotProductSelfAttention':
      return LocalDotProductSelfAttention(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    if config.block_size < 1:
      raise ValueError(f'Expected {config.block_size=} >= 1 for {self.name}.')
    self._init_self_attention(
        min_past_horizon=1,
        experimental_dropout=(
            config.experimental_attention_probabilities_dropout_config
        ),
    )

  @override
  def _attend_self_layer(
      self,
      queries: mx.array,
      keys: mx.array,
      values: mx.array,
      keys_mask: mx.array,
      *,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[mx.array, mx.array | tuple[()]]:
    return self._compute_local_attention(
        queries,
        keys,
        values,
        keys_mask,
        block_size=self.config.block_size,
        max_past_horizon=self.config.max_past_horizon,
        max_future_horizon=self.config.max_future_horizon,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )


# =============================================================================
# Cross-Attention Layers
# =============================================================================


class _BaseCrossAttention(_BaseAttention, abc.ABC):
  """Shared separate Q + KV projections for MLX cross-attention layers."""

  q_proj: typing.Float[typing.ArrayT, 'd_in d_q'] | None
  q_bias: typing.Float[typing.ArrayT, 'd_q'] | None
  kv_proj: typing.Float[typing.ArrayT, 'd_src d_kv'] | None
  kv_bias: typing.Float[typing.ArrayT, 'd_kv'] | None

  def _validate_cross_projection_config(self) -> None:
    if isinstance(
        self.config.input_projection, CombinedQueryKeyValueProjection
    ):
      raise ValueError(
          'CombinedQueryKeyValueProjection is unsupported for cross-attention.'
          ' Use SeparateQueryKeyValueProjection,'
          ' QueryAndKeyValueProjection, or QueryAndSharedKeyValueProjection.'
      )

  def _init_cross_proj_attrs(self) -> None:
    self.q_proj = None
    self.q_bias = None
    self.kv_proj = None
    self.kv_bias = None

  def _projection_dtype(self, input_dtype: types.DType) -> types.DType:
    """Returns the dtype of Q or KV projections of `input_dtype` inputs."""
    return _get_attention_output_dtype(
        type(self).__name__,
        input_dtype,
        self.config.param_dtype,
        self.config.compute_dtype,
    )

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Allocates query and key/value projection weights on first input."""
    in_features = input_spec.shape[-1]
    if self.q_proj is not None:
      assert self.kv_proj is not None
      expected_in = self.q_proj.shape[0]
      if in_features != expected_in:
        raise ValueError(
            f'{type(self).__name__} expected input feature dimension'
            f' {expected_in}, got {in_features}.'
        )
      if constants is not None and self.config.source_name in constants:
        source = _get_source(self, self.config.source_name, constants)
        expected_src = self.kv_proj.shape[0]
        if source.shape[-1] != expected_src:
          raise ValueError(
              f'{type(self).__name__} expected source feature dimension'
              f' {expected_src}, got {source.shape[-1]}.'
          )
      return
    source = _get_source(self, self.config.source_name, constants)
    source_features = source.shape[-1]
    config = self.config
    proj = config.input_projection
    param_dtype = config.param_dtype
    q_dim = config.num_heads * config.units_per_head
    kv_dim = get_num_kv_heads(config) * config.units_per_head

    if isinstance(proj, SeparateQueryKeyValueProjection):
      q_init = proj.q_kernel_init
      qb_init = proj.bias_init
    elif isinstance(
        proj, (QueryAndKeyValueProjection, QueryAndSharedKeyValueProjection)
    ):
      q_init = proj.q_kernel_init
      qb_init = proj.q_bias_init
    else:
      raise ValueError(f'Unsupported input_projection: {proj!r}')

    self.q_proj = types.asarray(q_init(None, (in_features, q_dim), param_dtype))
    if config.use_bias:
      self.q_bias = types.asarray(qb_init(None, (q_dim,), param_dtype))

    if isinstance(proj, SeparateQueryKeyValueProjection):
      k_w = types.asarray(
          proj.k_kernel_init(None, (source_features, kv_dim), param_dtype)
      )
      v_w = types.asarray(
          proj.v_kernel_init(None, (source_features, kv_dim), param_dtype)
      )
      self.kv_proj = mx.concatenate([k_w, v_w], axis=-1)
      if config.use_bias:
        k_b = types.asarray(proj.bias_init(None, (kv_dim,), param_dtype))
        v_b = types.asarray(proj.bias_init(None, (kv_dim,), param_dtype))
        self.kv_bias = mx.concatenate([k_b, v_b], axis=-1)
    elif isinstance(proj, QueryAndKeyValueProjection):
      kv_w = types.asarray(
          proj.kv_kernel_init(None, (source_features, 2, kv_dim), param_dtype)
      )
      self.kv_proj = kv_w.reshape(source_features, 2 * kv_dim)
      if config.use_bias:
        self.kv_bias = types.asarray(
            proj.kv_bias_init(None, (2 * kv_dim,), param_dtype)
        )
    elif isinstance(proj, QueryAndSharedKeyValueProjection):
      self.kv_proj = types.asarray(
          proj.kv_kernel_init(None, (source_features, kv_dim), param_dtype)
      )
      if config.use_bias:
        self.kv_bias = types.asarray(
            proj.kv_bias_init(None, (kv_dim,), param_dtype)
        )

  def _project_q(self, x: types.Sequence) -> types.Sequence:
    """Projects `x` into a `queries` sequence."""
    assert self.q_proj is not None
    b, t = x.shape[:2]
    proj_dtype = self._projection_dtype(x.dtype)
    q = _project_array(x.values, self.q_proj, self.q_bias, dtype=proj_dtype)
    q = q.reshape(b, t, self.config.num_heads, self.config.units_per_head)
    return types.Sequence(q, x.mask)

  def _project_kv(
      self, source: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence]:
    """Projects `source` into `(keys, values)` sequences."""
    assert self.kv_proj is not None
    b, s = source.shape[:2]
    config = self.config
    kv_shape = (b, s, get_num_kv_heads(config), config.units_per_head)
    proj_dtype = self._projection_dtype(source.dtype)
    kv = _project_array(
        source.values, self.kv_proj, self.kv_bias, dtype=proj_dtype
    )
    if isinstance(config.input_projection, QueryAndSharedKeyValueProjection):
      k = kv.reshape(kv_shape)
      val = k
    else:
      k, val = mx.split(kv, 2, axis=-1)
      k = k.reshape(kv_shape)
      val = val.reshape(kv_shape)
    return types.Sequence(k, source.mask), types.Sequence(val, source.mask)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.query_network is not None:
      return self.query_network.receptive_field_per_step
    return {0: (0, 0)}


class DotProductAttention(
    _BaseCrossAttention,
    spec.DotProductAttention[types.Sequence, types.ChannelSpec],
):
  """Multi-headed dot-product cross-attention layer for MLX."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.DotProductAttention.Config):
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
    query_network: types.SequenceLayerConfig | None = None
    key_network: types.SequenceLayerConfig | None = None
    value_network: types.SequenceLayerConfig | None = None
    # Whether to learn a [units_per_head] query scale vector.
    per_dim_scale: bool = False
    # Manual query scale factor; defaults to 1 / sqrt(units_per_head).
    query_scale: float | None = None
    # Optional tanh soft cap tanh(logits / cap) * cap on attention logits.
    attention_logits_soft_cap: float | None = None
    # If true, outputs all-zero context vectors when all keys are masked.
    zero_fully_masked: bool = False
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    # Reproduces pre-0.3 MLX attention numerics for exported-graph
    # compatibility. Has no JAX equivalent; may be removed in a future release.
    _legacy_numerics: bool = False
    name: str | None = None

    @override
    def make(self) -> 'DotProductAttention':
      return DotProductAttention(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    if not config.source_name:
      raise ValueError(f'Expected non-empty source_name for {self.name}.')
    _validate_heads(config, self.name)
    self._validate_cross_projection_config()
    if (
        config.attention_logits_soft_cap is not None
        and config.attention_logits_soft_cap < 0.0
    ):
      raise ValueError(
          f'{config.attention_logits_soft_cap=} should be None or non-neg.'
      )

    self._init_sinks_and_scale()
    self._init_dropout(
        rate=config.attention_probabilities_dropout_rate,
        broadcast_across_queries=config.broadcast_dropout_across_queries,
    )
    self._init_cross_proj_attrs()
    self._init_subnetworks()

  @property
  @override
  def supports_step(self) -> bool:
    return self.query_network is None or self.query_network.supports_step

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    query_dtype = self._projection_dtype(input_dtype)
    if self.query_network is not None:
      query_dtype = self.query_network.get_output_dtype(
          query_dtype, constants=constants
      )
    key_dtype = None
    value_dtype = None
    # _compute_attention promotes queries, keys, and values together, so the
    # source dtype contributes to the output dtype when it is known.
    if constants is not None and self.config.source_name in constants:
      source = _get_source(self, self.config.source_name, constants)
      kv_dtype = self._projection_dtype(source.dtype)
      key_dtype = (
          self.key_network.get_output_dtype(kv_dtype, constants=constants)
          if self.key_network is not None
          else kv_dtype
      )
      value_dtype = (
          self.value_network.get_output_dtype(kv_dtype, constants=constants)
          if self.value_network is not None
          else kv_dtype
      )
    output_dtype = utils.get_promoted_dtype(
        query_dtype, key_dtype, value_dtype, dtype=self.config.compute_dtype
    )
    if not mx.issubdtype(output_dtype, mx.floating):
      raise ValueError(
          f'{type(self).__name__} requires a floating-point output dtype, got'
          f' {output_dtype=}.'
      )
    return output_dtype

  def _compute_source_kv(
      self,
      *,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[types.Sequence, types.Sequence]:
    source = _get_source(self, self.config.source_name, constants)
    keys, values = self._project_kv(source)
    if self.key_network is not None:
      keys = self.key_network.layer(
          keys, training=training, constants=constants
      )
    if self.value_network is not None:
      values = self.value_network.layer(
          values, training=training, constants=constants
      )
    return keys, values

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if len(input_spec.shape) != 1:
      raise ValueError(
          'DotProductAttention requires rank 3 input got:'
          f' {(None, None) + tuple(input_spec.shape)}'
      )
    self._build(input_spec, constants=constants)
    q_dtype = self._projection_dtype(input_spec.dtype)
    q_state: types.State = ()
    if self.query_network is not None:
      q_state = self.query_network.get_initial_state(
          batch_size,
          types.ShapeDType(
              (self.config.num_heads, self.config.units_per_head), q_dtype
          ),
          training=training,
          constants=constants,
      )
    keys, values = self._compute_source_kv(
        training=training, constants=constants
    )
    keys = keys.mask_invalid()
    values = values.mask_invalid()
    mask = utils.combine_mask(keys.mask, values.mask)
    time_step = mx.zeros((batch_size,), dtype=mx.int32)
    return (keys.values, values.values, mask, q_state, time_step)

  @override
  def _layer_impl(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.Emits]:
    self._build(x.channel_spec, constants=constants)
    keys, values = self._compute_source_kv(
        training=training, constants=constants
    )
    queries = self._project_q(x)
    if self.query_network is not None:
      queries = self.query_network.layer(
          queries, training=training, constants=constants
      )
    values = values.mask_invalid()
    valid_mask = utils.combine_mask(keys.mask, values.mask)[:, None, None, :]
    context, probs = self._compute_attention(
        queries.values,
        keys.values,
        values.values,
        valid_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )
    emits: types.Emits = ()
    if emit_attention_weights:
      assert isinstance(probs, mx.array)
      emits = CrossAttentionEmits(
          {self.config.source_name: types.Sequence(probs, queries.mask)}
      )
    return types.Sequence(context, queries.mask), emits

  @override
  def _step_impl(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    if not self.supports_step:
      raise ValueError(f'{self} is not steppable.')
    self._build(x.channel_spec, constants=constants)
    keys_val, values_val, kv_mask, q_state, time_step = state
    queries = self._project_q(x)
    if self.query_network is not None:
      queries, q_state = self.query_network.step(
          queries, q_state, training=training, constants=constants
      )
    valid_mask = kv_mask[:, None, None, :]
    context, probs = self._compute_attention(
        queries.values,
        keys_val,
        values_val,
        valid_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )
    new_state = (
        keys_val,
        values_val,
        kv_mask,
        q_state,
        time_step + x.shape[1],
    )
    emits: types.Emits = ()
    if emit_attention_weights:
      assert isinstance(probs, mx.array)
      emits = CrossAttentionEmits(
          {self.config.source_name: types.Sequence(probs, queries.mask)}
      )
    return types.Sequence(context, queries.mask), new_state, emits


class _BaseStreamingAttention(_BaseCrossAttention):
  """Shared implementation for `StreamingDotProductAttention` and `Local`."""

  def _init_streaming_attention(self) -> None:
    config = self.config
    if not config.source_name:
      raise ValueError(f'Expected non-empty source_name for {self.name}.')
    _validate_heads(config, self.name)
    self._validate_cross_projection_config()

    if config.max_past_horizon < 1:
      raise ValueError(
          f'Expected {config.max_past_horizon=} >= 1 for {self.name}.'
      )
    if config.max_future_horizon < 0:
      raise ValueError(
          f'Expected {config.max_future_horizon=} >= 0 for {self.name}.'
      )
    if (
        config.attention_logits_soft_cap is not None
        and config.attention_logits_soft_cap < 0.0
    ):
      raise ValueError(
          f'{config.attention_logits_soft_cap=} should be None or non-neg.'
      )
    if config.use_kv_cache_ringbuffer and (
        config.num_sink_embeddings > 0 or config.use_sink_scalars
    ):
      raise NotImplementedError(
          'Sinks are not supported with use_kv_cache_ringbuffer.'
      )

    self._init_sinks_and_scale()
    self._init_dropout(
        rate=config.attention_probabilities_dropout_rate,
        broadcast_across_queries=config.broadcast_dropout_across_queries,
    )
    self._init_cross_proj_attrs()
    self._init_subnetworks()

  @property
  @override
  def supports_step(self) -> bool:
    config = self.config
    return (
        config.max_past_horizon >= 0
        and config.max_future_horizon >= 0
        and (self.query_network is None or self.query_network.supports_step)
        and (self.key_network is None or self.key_network.supports_step)
        and (self.value_network is None or self.value_network.supports_step)
    )

  @property
  @override
  def input_latency(self) -> int:
    if self.config.use_query_delay_buffer:
      return max(0, self.config.max_future_horizon)
    return 0

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if len(input_spec.shape) != 1:
      raise ValueError(
          f'{type(self).__name__} requires rank 3 input got:'
          f' {(None, None) + tuple(input_spec.shape)}'
      )
    q_dtype = self.get_output_dtype(input_spec.dtype)
    if constants is not None and self.config.source_name in constants:
      source = _get_source(self, self.config.source_name, constants)
      self.get_output_dtype(source.dtype)
    kv_dtype = q_dtype
    num_heads = self.config.num_heads
    units_per_head = self.config.units_per_head
    num_kv_heads = get_num_kv_heads(self.config)
    max_past = max(0, self.config.max_past_horizon)
    max_future = max(0, self.config.max_future_horizon)
    kv_buffer_size = max_past + max_future

    kv_shape = (
        batch_size,
        kv_buffer_size,
        num_kv_heads,
        units_per_head,
    )
    kv_buf_k = mx.zeros(kv_shape, dtype=kv_dtype)
    kv_buf_v = mx.zeros(kv_shape, dtype=kv_dtype)
    kv_buf_mask = mx.zeros((batch_size, kv_buffer_size), dtype=mx.bool_)
    time_step = mx.zeros((batch_size,), dtype=mx.int32)

    q_spec = types.ShapeDType((num_heads, units_per_head), q_dtype)
    kv_spec = types.ShapeDType((num_kv_heads, units_per_head), kv_dtype)
    q_net_state: types.State = ()
    if self.query_network is not None:
      q_net_state = self.query_network.get_initial_state(
          batch_size, q_spec, training=training, constants=constants
      )
    k_net_state: types.State = ()
    if self.key_network is not None:
      k_net_state = self.key_network.get_initial_state(
          batch_size, kv_spec, training=training, constants=constants
      )
    v_net_state: types.State = ()
    if self.value_network is not None:
      v_net_state = self.value_network.get_initial_state(
          batch_size, kv_spec, training=training, constants=constants
      )

    if max_future > 0 and self.config.use_query_delay_buffer:
      q_delay_values = mx.zeros(
          (batch_size, max_future, num_heads, units_per_head),
          dtype=q_dtype,
      )
      q_delay_mask = mx.zeros((batch_size, max_future), dtype=mx.bool_)
    else:
      q_delay_values = ()
      q_delay_mask = ()

    return (
        kv_buf_k,
        kv_buf_v,
        kv_buf_mask,
        time_step,
        q_net_state,
        k_net_state,
        v_net_state,
        q_delay_values,
        q_delay_mask,
    )

  def _attend_streaming_layer(
      self,
      queries: mx.array,
      keys: mx.array,
      values: mx.array,
      keys_mask: mx.array,
      *,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[mx.array, mx.array | tuple[()]]:
    q_t = queries.shape[1]
    kv_t = keys.shape[1]
    valid_mask = keys_mask[:, None, None, :] & _banded_mask(
        q_t, kv_t, self.config.max_past_horizon, self.config.max_future_horizon
    )
    return self._compute_attention(
        queries,
        keys,
        values,
        valid_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )

  @override
  def _layer_impl(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.Emits]:
    self._build(x.channel_spec, constants=constants)
    source = _get_source(self, self.config.source_name, constants)
    queries = self._project_q(x)
    keys, values = self._project_kv(source)

    if self.query_network is not None:
      queries = self.query_network.layer(
          queries, training=training, constants=constants
      )
    if self.key_network is not None:
      keys = self.key_network.layer(
          keys, training=training, constants=constants
      )
    if self.value_network is not None:
      values = self.value_network.layer(
          values, training=training, constants=constants
      )

    values = values.mask_invalid()
    keys_mask = utils.combine_mask(keys.mask, values.mask)
    compute_dtype = queries.dtype
    context, probs = self._attend_streaming_layer(
        queries.values,
        keys.values.astype(compute_dtype),
        values.values.astype(compute_dtype),
        keys_mask,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )
    emits: types.Emits = ()
    if emit_attention_weights:
      assert isinstance(probs, mx.array)
      emits = CrossAttentionEmits(
          {self.config.source_name: types.Sequence(probs, queries.mask)}
      )
    return types.Sequence(context, queries.mask), emits

  @override
  def _step_impl(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None,
      emit_attention_weights: bool,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    if not self.supports_step:
      raise ValueError(f'{self} is not steppable.')
    source = _get_source(self, self.config.source_name, constants)
    if x.shape[1] != source.shape[1]:
      raise ValueError(f'Expected {x.shape[1]=} to match {source.shape[1]=}')
    self._build(x.channel_spec, constants=constants)

    (
        kv_buf_k,
        kv_buf_v,
        kv_buf_mask,
        time_step,
        q_net_state,
        k_net_state,
        v_net_state,
        q_delay_values,
        q_delay_mask,
    ) = state

    queries = self._project_q(x)
    keys, values = self._project_kv(source)

    if self.query_network is not None:
      queries, q_net_state = self.query_network.step(
          queries, q_net_state, training=training, constants=constants
      )
    if self.key_network is not None:
      keys, k_net_state = self.key_network.step(
          keys, k_net_state, training=training, constants=constants
      )
    if self.value_network is not None:
      values, v_net_state = self.value_network.step(
          values, v_net_state, training=training, constants=constants
      )

    compute_dtype = queries.dtype
    keys = keys.astype(compute_dtype)
    values = values.mask_invalid().astype(compute_dtype)
    step_kv_mask = utils.combine_mask(keys.mask, values.mask)
    x_time = x.shape[1]

    if not isinstance(q_delay_values, tuple):
      q_delay_values = mx.concatenate([q_delay_values, queries.values], axis=1)
      q_delay_mask = mx.concatenate([q_delay_mask, queries.mask], axis=1)
      queries = types.Sequence(
          q_delay_values[:, :x_time], q_delay_mask[:, :x_time]
      )
      q_delay_values = q_delay_values[:, x_time:]
      q_delay_mask = q_delay_mask[:, x_time:]

    context, probs, kv_buf_k, kv_buf_v, kv_buf_mask = (
        self._step_windowed_kv_cache(
            queries,
            keys,
            values,
            step_kv_mask,
            kv_buf_k,
            kv_buf_v,
            kv_buf_mask,
            time_step,
            max_past_horizon=self.config.max_past_horizon,
            max_future_horizon=self.config.max_future_horizon,
            use_kv_cache_ringbuffer=self.config.use_kv_cache_ringbuffer,
            emit_attention_weights=emit_attention_weights,
            training=training,
            constants=constants,
        )
    )

    new_state = (
        kv_buf_k,
        kv_buf_v,
        kv_buf_mask,
        time_step + x_time,
        q_net_state,
        k_net_state,
        v_net_state,
        q_delay_values,
        q_delay_mask,
    )
    emits: types.Emits = ()
    if emit_attention_weights:
      assert isinstance(probs, mx.array)
      emits = CrossAttentionEmits(
          {self.config.source_name: types.Sequence(probs, queries.mask)}
      )
    return types.Sequence(context, queries.mask), new_state, emits


class StreamingDotProductAttention(
    _BaseStreamingAttention,
    spec.StreamingDotProductAttention[types.Sequence, types.ChannelSpec],
):
  """Multi-headed streaming dot-product cross-attention layer for MLX."""

  @dataclasses.dataclass(frozen=True)
  class Config(
      types.SequenceLayerConfig, spec.StreamingDotProductAttention.Config
  ):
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
    query_network: types.SequenceLayerConfig | None = None
    key_network: types.SequenceLayerConfig | None = None
    value_network: types.SequenceLayerConfig | None = None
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
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types.Initializer = _DEFAULT_SINK_EMBEDDINGS_INIT
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types.Initializer = _DEFAULT_SINK_SCALARS_INIT
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Optional number of key/value heads for Grouped Query Attention.
    num_kv_heads: int | None = None
    # Reproduces pre-0.3 MLX attention numerics for exported-graph
    # compatibility. Has no JAX equivalent; may be removed in a future release.
    _legacy_numerics: bool = False
    name: str | None = None

    @override
    def make(self) -> 'StreamingDotProductAttention':
      return StreamingDotProductAttention(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self._init_streaming_attention()


class StreamingLocalDotProductAttention(
    _BaseStreamingAttention,
    spec.StreamingLocalDotProductAttention[types.Sequence, types.ChannelSpec],
):
  """Block-local multi-headed streaming dot-product cross-attention for MLX."""

  @dataclasses.dataclass(frozen=True)
  class Config(
      types.SequenceLayerConfig, spec.StreamingLocalDotProductAttention.Config
  ):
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
    query_network: types.SequenceLayerConfig | None = None
    key_network: types.SequenceLayerConfig | None = None
    value_network: types.SequenceLayerConfig | None = None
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
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    # Number of learned attention sink key/value embeddings.
    num_sink_embeddings: int = 0
    sink_embeddings_init: types.Initializer = _DEFAULT_SINK_EMBEDDINGS_INIT
    # Whether to prepend a learned per-head scalar sink logit to softmax.
    use_sink_scalars: bool = False
    sink_scalars_init: types.Initializer = _DEFAULT_SINK_SCALARS_INIT
    # Whether to maintain a ring buffer instead of a FIFO KV cache in step().
    use_kv_cache_ringbuffer: bool = False
    # Optional number of key/value heads for Grouped Query Attention.
    num_kv_heads: int | None = None
    # Reproduces pre-0.3 MLX attention numerics for exported-graph
    # compatibility. Has no JAX equivalent; may be removed in a future release.
    _legacy_numerics: bool = False
    name: str | None = None

    @override
    def make(self) -> 'StreamingLocalDotProductAttention':
      return StreamingLocalDotProductAttention(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    if config.block_size < 1:
      raise ValueError(f'Expected {config.block_size=} >= 1 for {self.name}.')
    self._init_streaming_attention()

  @override
  def _attend_streaming_layer(
      self,
      queries: mx.array,
      keys: mx.array,
      values: mx.array,
      keys_mask: mx.array,
      *,
      emit_attention_weights: bool,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[mx.array, mx.array | tuple[()]]:
    return self._compute_local_attention(
        queries,
        keys,
        values,
        keys_mask,
        block_size=self.config.block_size,
        max_past_horizon=self.config.max_past_horizon,
        max_future_horizon=self.config.max_future_horizon,
        emit_attention_weights=emit_attention_weights,
        training=training,
        constants=constants,
    )
