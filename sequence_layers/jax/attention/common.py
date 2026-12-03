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
"""Common attention logic."""

import abc
from collections.abc import Callable, Mapping, Sequence as TypingSequence
import dataclasses
import functools
from typing import Any, Literal, Protocol, cast, overload, override

from flax import linen as nn
from flax import struct
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import jaxtyping
import numpy as np
from sequence_layers.jax import meta
from sequence_layers.jax import typing as jt
from sequence_layers.jax import utils
from sequence_layers.jax._src import dataclass_repr
from sequence_layers.jax._src import types
from sequence_layers.specs._src import attention as spec

__all__ = (
    # go/keep-sorted start
    'CombinedQueryKeyValueProjection',
    'CrossAttentionEmits',
    'InputProjectionModule',
    'QueryAndKeyValueProjection',
    'QueryAndSharedKeyValueProjection',
    'QueryKeyValueProjectionConfig',
    'RelativePositionEmbedding',
    'ScatterFreeKVCacheState',
    'SelfAttentionEmits',
    'SeparateQueryKeyValueProjection',
    'get_attention_output_dtype',
    # go/keep-sorted end
)

# A negative enough value such that it underflows to a hard zero in softmax.
_INVALID_LOGIT_VALUE = -1e9

# Input projection from [dimension] to [num_heads, units_per_head].
# Kernel matrix is [dimension, num_heads, units_per_head].
input_projection_default_kernel_init = nn.initializers.lecun_normal(
    in_axis=-3, out_axis=[-2, -1]
)

# Input projection from [dimension] to [num_stacked, num_heads, units_per_head].
# Kernel matrix is [dimension, num_stacked, num_heads, units_per_head].
stacked_input_projection_default_kernel_init = nn.initializers.lecun_normal(
    in_axis=-4, out_axis=[-2, -1], batch_axis=[-3]
)


@overload
def _soft_cap_attention_logits(
    logits: jax.Array, cap: float, *, return_tanh: Literal[False] = ...
) -> jax.Array:
  ...


@overload
def _soft_cap_attention_logits(
    logits: jax.Array, cap: float, *, return_tanh: Literal[True]
) -> tuple[jax.Array, jax.Array]:
  ...


def _soft_cap_attention_logits(
    logits: jax.Array, cap: float, *, return_tanh: bool = False
) -> jax.Array | tuple[jax.Array, jax.Array]:
  cap_arr = jnp.asarray(cap, logits.dtype)
  tanh_logits = jax.nn.tanh(logits / cap_arr)
  capped = cap_arr * tanh_logits
  if return_tanh:
    return capped, tanh_logits
  return capped


def _mask_attention_logits(
    logits: jax.Array,
    valid_mask: jax.Array,
) -> jax.Array:
  utils.assert_has_rank(logits.shape, valid_mask.ndim)
  # Check broadcastable.
  jnp.broadcast_shapes(logits.shape, valid_mask.shape)
  assert valid_mask.dtype == jnp.bool_
  # Mask invalid timesteps, potentially broadcasting.
  # Adding can change the softmax output so replace values with jnp.where.
  return jnp.where(
      valid_mask,
      logits,
      jnp.asarray(_INVALID_LOGIT_VALUE, dtype=logits.dtype),
  )


@jt.typed
def _zero_fully_masked_attention_probabilities(
    probabilities: jt.Float[jt.ArrayT, '*B K'],
    logit_visibility_mask: jt.Bool[jt.ArrayT, '#*B K'],
) -> jt.Float[jt.ArrayT, '*B K']:
  not_fully_masked = jnp.any(logit_visibility_mask, keepdims=True, axis=-1)
  return jnp.where(
      not_fully_masked,
      probabilities,
      jnp.zeros_like(probabilities),
  )


def _sharded_softmax(
    scores: TypingSequence[jax.Array], axis: int, output_dtype: types.DType
) -> TypingSequence[jax.Array]:
  """Compute a softmax across the axis of all arrays in scores."""
  if not scores:
    return scores
  elif len(scores) == 1:
    return [jax.nn.softmax(scores[0], axis=axis).astype(output_dtype)]

  global_maximum = functools.reduce(
      jnp.maximum, [jnp.max(s, axis=axis, keepdims=True) for s in scores]
  )

  # Subtract global maximum for numerical stability.
  numerators = [jnp.exp(s - global_maximum) for s in scores]
  denominators = [
      jnp.sum(numerator, axis=axis, keepdims=True) for numerator in numerators
  ]
  global_denominator = functools.reduce(jnp.add, denominators)

  return [
      (numerator / global_denominator).astype(output_dtype)
      for numerator in numerators
  ]


def validate_heads(num_heads: int, units_per_head: int, name: str | None):
  if num_heads <= 0:
    raise ValueError(f'Expected num_heads > 0 for {name}. Got {num_heads}')
  if units_per_head <= 0:
    raise ValueError(
        f'Expected units_per_head > 0 for {name}. Got {units_per_head}'
    )


def validate_attention(
    source_name: str, num_heads: int, units_per_head: int, name: str | None
):
  if not source_name:
    raise ValueError(f'Expected non-empty source_name for {name}.')
  validate_heads(num_heads, units_per_head, name)


def get_attention_output_dtype(
    layer_name: str,
    input_dtype: types.DType,
    param_dtype: types.DType,
    compute_dtype: types.DType | None,
) -> types.DType:
  """Validates numeric real input dtype and returns promoted floating dtype."""
  if not (utils.is_floating(input_dtype) or utils.is_integral(input_dtype)):
    raise ValueError(
        f'{layer_name} requires a floating-point or integer input dtype, got'
        f' {input_dtype=}.'
    )
  output_dtype = utils.get_promoted_dtype(
      input_dtype, param_dtype, dtype=compute_dtype
  )
  if not utils.is_floating(output_dtype):
    raise ValueError(
        f'{layer_name} requires a floating-point output dtype, got'
        f' {output_dtype=}.'
    )
  return output_dtype


def get_source(
    layer: types.SequenceLayer,
    source_name: str | None,
    constants: types.Constants | None,
    required_rank: int = 3,
) -> types.Sequence:
  """Gets the attention source from constants and does basic validation."""
  if constants is None:
    raise ValueError(
        f'{layer} requires the source to be provided via '
        f'constants, got: {constants}'
    )
  if source_name is None:
    raise ValueError(
        f'{layer} requires source_name to be set, got: {source_name}'
    )
  source = constants.get(source_name)
  if source is None:
    raise ValueError(
        f'{layer} expected {source_name} to be present in '
        f'constants, got: {constants}'
    )
  if not isinstance(source, types.Sequence):
    raise ValueError(
        f'{layer} expected a Sequence for {source_name}, got: {source}'
    )
  if len(source.values.shape) != required_rank:
    raise ValueError(
        f'{layer} requires a rank {required_rank} source, got: {source}'
    )
  if not (utils.is_floating(source.dtype) or utils.is_integral(source.dtype)):
    raise ValueError(
        f'{layer} requires a floating-point or integer source dtype, got:'
        f' {source.dtype}'
    )
  return source


@dataclasses.dataclass(frozen=True)
class QueryKeyValueProjectionConfig(
    dataclass_repr.DataclassReprMixin,
    spec.QueryKeyValueProjectionConfig,
):
  """Configuration for QueryKeyValueProjection."""

  # Optional callable that returns a jnp.einsum-compatible function to use
  # instead of jnp.einsum for the query, key and value projections.
  # For example, to enable quantization aware training.
  einsum_factory: types.EinsumFactoryT | None = None
  # Optional quantization provider for quantization aware training.
  quantization_provider: types.QuantizationProviderT | None = None
  # Whether the projection kernels are projectable by optimizers.
  projectable: bool = dataclasses.field(default=True, kw_only=True)

  def make(
      self,
      num_query_heads: int,
      num_kv_heads: int,
      units_per_head: int,
      use_bias: bool,
      precision: jax.lax.PrecisionLike,
      compute_dtype: types.DType | None,
      param_dtype: types.DType,
      allow_combined_qkv: bool = True,
      name: str | None = None,
  ) -> 'InputProjectionModule':
    """Creates the input projection module."""
    raise NotImplementedError


class InputProjectionModule(nn.Module):
  """Abstract base class for input projection modules."""

  config: QueryKeyValueProjectionConfig
  num_query_heads: int
  num_kv_heads: int
  units_per_head: int
  use_bias: bool
  precision: jax.lax.PrecisionLike
  compute_dtype: types.DType | None
  param_dtype: types.DType
  allow_combined_qkv: bool = True

  def get_input_projection_output_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None = None,
  ) -> types.DType:
    """Returns the output dtype of the QKV projection."""
    raise NotImplementedError

  def get_qkv(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence, types.Sequence]:
    """Project input to query/key/value sequences."""
    raise NotImplementedError

  def get_q(self, x: types.Sequence) -> types.Sequence:
    """Project input to query sequence."""
    raise NotImplementedError

  def get_kv(self, x: types.Sequence) -> tuple[types.Sequence, types.Sequence]:
    """Project input to key/value sequences."""
    raise NotImplementedError


class CombinedQueryKeyValueProjectionModule(InputProjectionModule):
  """Module for CombinedQueryKeyValueProjection."""

  config: 'CombinedQueryKeyValueProjection'

  @override
  def setup(self):
    if not self.allow_combined_qkv:
      raise ValueError(
          'CombinedQueryKeyValueProjection is not supported. Use'
          ' SeparateQueryKeyValueProjection or'
          ' QueryAndSharedKeyValueProjection.'
      )
    if self.num_query_heads != self.num_kv_heads:
      raise ValueError(
          f'num_query_heads={self.num_query_heads} !='
          f' num_kv_heads={self.num_kv_heads}'
      )
    num_stacked = 2 if self.config.share_kv_projection else 3
    self._qkv = utils.FlaxEinsumDense(
        equation='...a,abcd->...bcd',
        output_shape=(num_stacked, self.num_query_heads, self.units_per_head),
        bias_axes='bcd' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.qkv_kernel_init,
            self.config.qkv_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(
                meta.AxisType.FANIN,
                meta.AxisType.STACKED,
                None,
                None,
            ),
        ),
        bias_init=utils.shard_initializer(
            self.config.bias_init, self.config.bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='query_key_value_projection',
    )

  @override
  def get_input_projection_output_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self._qkv.get_output_dtype(input_dtype, constants=constants)

  @override
  def get_qkv(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence, types.Sequence]:
    projection = utils.sequence_unstack(self._qkv.project_sequence(x), axis=2)

    if len(projection) == 2:
      # Shared K and V.
      queries, keys = projection
      values = keys
    else:
      queries, keys, values = projection
    return queries, keys, values

  @override
  def get_q(self, x: types.Sequence) -> types.Sequence:
    raise NotImplementedError(self.config)

  @override
  def get_kv(self, x: types.Sequence) -> tuple[types.Sequence, types.Sequence]:
    raise NotImplementedError(self.config)


@dataclasses.dataclass(frozen=True)
class CombinedQueryKeyValueProjection(
    QueryKeyValueProjectionConfig,
    spec.CombinedQueryKeyValueProjection,
):
  """Use a single projection matrix for query/key/value projection.

  * Incompatible with Grouped Query Attention (num_query_heads != num_kv_heads).
  * Supports shared key and value projection.
  """

  # Kernel initializer and sharding for the combined query/key/value projection.
  # The variable shape is [input_dimension, 3, num_heads, units_per_head].
  # If share_kv_projection is True, the variable shape is [input_dimension, 2,
  # num_heads, units_per_head].
  qkv_kernel_init: nn.initializers.Initializer = (
      stacked_input_projection_default_kernel_init
  )
  qkv_kernel_sharding: types.Sharding | None = None

  # Bias initializer and sharding for the combined query/key/value projection.
  # The variable shape is [3, num_heads, units_per_head].
  bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
  # Optional sharding for the bias.
  bias_sharding: types.Sharding | None = None

  # If true, share the key and value projection matrices.
  share_kv_projection: bool = False

  @override
  def make(
      self,
      num_query_heads: int,
      num_kv_heads: int,
      units_per_head: int,
      use_bias: bool,
      precision: jax.lax.PrecisionLike,
      compute_dtype: types.DType | None,
      param_dtype: types.DType,
      allow_combined_qkv: bool = True,
      name: str | None = None,
  ) -> InputProjectionModule:
    return CombinedQueryKeyValueProjectionModule(
        config=self,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        use_bias=use_bias,
        precision=precision,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        allow_combined_qkv=allow_combined_qkv,
        name=name,
    )


class SeparateQueryKeyValueProjectionModule(InputProjectionModule):
  """Module for SeparateQueryKeyValueProjection."""

  config: 'SeparateQueryKeyValueProjection'

  @override
  def setup(self):
    self._q = utils.FlaxEinsumDense(
        equation='...a,abc->...bc',
        output_shape=(self.num_query_heads, self.units_per_head),
        bias_axes='bc' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.q_kernel_init,
            self.config.q_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(meta.AxisType.FANIN, None, None),
        ),
        bias_init=utils.shard_initializer(
            self.config.bias_init, self.config.bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='query_projection',
    )
    self._k = utils.FlaxEinsumDense(
        equation='...a,abc->...bc',
        output_shape=(self.num_kv_heads, self.units_per_head),
        bias_axes='bc' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.k_kernel_init,
            self.config.k_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(meta.AxisType.FANIN, None, None),
        ),
        bias_init=utils.shard_initializer(
            self.config.bias_init, self.config.bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='key_projection',
    )
    self._v = utils.FlaxEinsumDense(
        equation='...a,abc->...bc',
        output_shape=(self.num_kv_heads, self.units_per_head),
        bias_axes='bc' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.v_kernel_init,
            self.config.v_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(meta.AxisType.FANIN, None, None),
        ),
        bias_init=utils.shard_initializer(
            self.config.bias_init, self.config.bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='value_projection',
    )

  @override
  def get_input_projection_output_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self._q.get_output_dtype(input_dtype, constants=constants)

  @override
  def get_qkv(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence, types.Sequence]:
    queries = self._q.project_sequence(x)
    keys = self._k.project_sequence(x)
    values = self._v.project_sequence(x)
    return queries, keys, values

  @override
  def get_q(self, x: types.Sequence) -> types.Sequence:
    return self._q.project_sequence(x)

  @override
  def get_kv(self, x: types.Sequence) -> tuple[types.Sequence, types.Sequence]:
    keys = self._k.project_sequence(x)
    values = self._v.project_sequence(x)
    return keys, values


@dataclasses.dataclass(frozen=True)
class SeparateQueryKeyValueProjection(
    QueryKeyValueProjectionConfig,
    spec.SeparateQueryKeyValueProjection,
):
  """Use separate projection matrices for query/key/value projection.

  * Supports Grouped Query Attention (num_query_heads != num_kv_heads).
  * Does not support shared key and value projection. Use
    QueryAndSharedKeyValueProjection.
  """

  # Kernel initializers and sharding for the separate query/key/value
  # projections.
  # The variable shape is [input_dimension, num_heads or num_kv_heads, u
  # nits_per_head].
  q_kernel_init: nn.initializers.Initializer = (
      input_projection_default_kernel_init
  )
  k_kernel_init: nn.initializers.Initializer = (
      input_projection_default_kernel_init
  )
  v_kernel_init: nn.initializers.Initializer = (
      input_projection_default_kernel_init
  )
  q_kernel_sharding: types.Sharding | None = None
  k_kernel_sharding: types.Sharding | None = None
  v_kernel_sharding: types.Sharding | None = None

  # Bias initializer and sharding for the separate query/key/value projections.
  # The variable shape is [num_heads or num_kv_heads, units_per_head].
  bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
  # Optional sharding for the bias.
  bias_sharding: types.Sharding | None = None

  @override
  def make(
      self,
      num_query_heads: int,
      num_kv_heads: int,
      units_per_head: int,
      use_bias: bool,
      precision: jax.lax.PrecisionLike,
      compute_dtype: types.DType | None,
      param_dtype: types.DType,
      allow_combined_qkv: bool = True,
      name: str | None = None,
  ) -> InputProjectionModule:
    return SeparateQueryKeyValueProjectionModule(
        config=self,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        use_bias=use_bias,
        precision=precision,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        allow_combined_qkv=allow_combined_qkv,
        name=name,
    )


class QueryAndKeyValueProjectionModule(InputProjectionModule):
  """Module for QueryAndKeyValueProjection."""

  config: 'QueryAndKeyValueProjection'

  @override
  def setup(self):
    self._q = utils.FlaxEinsumDense(
        equation='...a,abc->...bc',
        output_shape=(self.num_query_heads, self.units_per_head),
        bias_axes='bc' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.q_kernel_init,
            self.config.q_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(meta.AxisType.FANIN, None, None),
        ),
        bias_init=utils.shard_initializer(
            self.config.q_bias_init, self.config.q_bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='query_projection',
    )
    self._kv = utils.FlaxEinsumDense(
        equation='...a,abcd->...bcd',
        output_shape=(2, self.num_kv_heads, self.units_per_head),
        bias_axes='bcd' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.kv_kernel_init,
            self.config.kv_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(
                meta.AxisType.FANIN,
                meta.AxisType.STACKED,
                None,
                None,
            ),
        ),
        bias_init=utils.shard_initializer(
            self.config.kv_bias_init, self.config.kv_bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='key_value_projection',
    )

  @override
  def get_input_projection_output_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self._q.get_output_dtype(input_dtype, constants=constants)

  @override
  def get_qkv(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence, types.Sequence]:
    queries = self._q.project_sequence(x)
    keys, values = utils.sequence_unstack(self._kv.project_sequence(x), axis=2)
    return queries, keys, values

  @override
  def get_q(self, x: types.Sequence) -> types.Sequence:
    return self._q.project_sequence(x)

  @override
  def get_kv(self, x: types.Sequence) -> tuple[types.Sequence, types.Sequence]:
    keys, values = utils.sequence_unstack(self._kv.project_sequence(x), axis=2)
    return keys, values


@dataclasses.dataclass(frozen=True)
class QueryAndKeyValueProjection(
    QueryKeyValueProjectionConfig,
    spec.QueryAndKeyValueProjection,
):
  """Use separate query and key/value projection matrices.

  * Supports Grouped Query Attention (num_query_heads != num_kv_heads).
  * Does not support shared key and value projection. Use
    QueryAndSharedKeyValueProjection.
  """

  # Kernel initializer and sharding for the query projection.
  # The variable shape is [input_dimension, num_heads, units_per_head].
  q_kernel_init: nn.initializers.Initializer = (
      input_projection_default_kernel_init
  )
  q_kernel_sharding: types.Sharding | None = None

  # Bias initializer and sharding for the query projection.
  # The variable shape is [num_heads, units_per_head].
  q_bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
  q_bias_sharding: types.Sharding | None = None

  # Kernel initializer and sharding for the key/value projection.
  # The variable shape is [input_dimension, 2, num_kv_heads, units_per_head].
  kv_kernel_init: nn.initializers.Initializer = (
      stacked_input_projection_default_kernel_init
  )
  kv_kernel_sharding: types.Sharding | None = None

  # Bias initializer and sharding for the key/value projection.
  # The variable shape is [2, num_kv_heads, units_per_head].
  kv_bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
  kv_bias_sharding: types.Sharding | None = None

  @override
  def make(
      self,
      num_query_heads: int,
      num_kv_heads: int,
      units_per_head: int,
      use_bias: bool,
      precision: jax.lax.PrecisionLike,
      compute_dtype: types.DType | None,
      param_dtype: types.DType,
      allow_combined_qkv: bool = True,
      name: str | None = None,
  ) -> InputProjectionModule:
    return QueryAndKeyValueProjectionModule(
        config=self,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        use_bias=use_bias,
        precision=precision,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        allow_combined_qkv=allow_combined_qkv,
        name=name,
    )


class QueryAndSharedKeyValueProjectionModule(InputProjectionModule):
  """Module for QueryAndSharedKeyValueProjection."""

  config: 'QueryAndSharedKeyValueProjection'

  @override
  def setup(self):
    self._q = utils.FlaxEinsumDense(
        equation='...a,abc->...bc',
        output_shape=(self.num_query_heads, self.units_per_head),
        bias_axes='bc' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.q_kernel_init,
            self.config.q_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(meta.AxisType.FANIN, None, None),
        ),
        bias_init=utils.shard_initializer(
            self.config.q_bias_init, self.config.q_bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='query_projection',
    )
    self._shared_kv = utils.FlaxEinsumDense(
        equation='...a,abc->...bc',
        output_shape=(self.num_kv_heads, self.units_per_head),
        bias_axes='bc' if self.use_bias else None,
        kernel_init=utils.shard_initializer(
            self.config.kv_kernel_init,
            self.config.kv_kernel_sharding,
            projectable=self.config.projectable,
            axes_types=(
                meta.AxisType.FANIN,
                None,
                None,
            ),
        ),
        bias_init=utils.shard_initializer(
            self.config.kv_bias_init, self.config.kv_bias_sharding
        ),
        precision=self.precision,
        compute_dtype=self.compute_dtype,
        param_dtype=self.param_dtype,
        einsum_factory=self.config.einsum_factory,
        quantization_provider=self.config.quantization_provider,
        name='shared_key_value_projection',
    )

  @override
  def get_input_projection_output_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None = None,
  ) -> types.DType:
    return self._q.get_output_dtype(input_dtype, constants=constants)

  @override
  def get_qkv(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, types.Sequence, types.Sequence]:
    queries = self._q.project_sequence(x)
    keys = values = self._shared_kv.project_sequence(x)
    return queries, keys, values

  @override
  def get_q(self, x: types.Sequence) -> types.Sequence:
    return self._q.project_sequence(x)

  @override
  def get_kv(self, x: types.Sequence) -> tuple[types.Sequence, types.Sequence]:
    keys = values = self._shared_kv.project_sequence(x)
    return keys, values


@dataclasses.dataclass(frozen=True)
class QueryAndSharedKeyValueProjection(
    QueryKeyValueProjectionConfig,
    spec.QueryAndSharedKeyValueProjection,
):
  """Use separate query and shared key/value projection matrices.

  * Supports Grouped Query Attention (num_query_heads != num_kv_heads).
  * Requires shared key and value projection.
  """

  # Kernel initializer and sharding for the query projection.
  # The variable shape is [input_dimension, num_heads, units_per_head].
  q_kernel_init: nn.initializers.Initializer = (
      input_projection_default_kernel_init
  )
  q_kernel_sharding: types.Sharding | None = None
  # Bias initializer and sharding for the query projection.
  # The variable shape is [num_heads, units_per_head].
  q_bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
  q_bias_sharding: types.Sharding | None = None

  # Kernel initializer and sharding for the shared key/value projection.
  # The variable shape is [input_dimension, num_kv_heads, units_per_head].
  kv_kernel_init: nn.initializers.Initializer = (
      input_projection_default_kernel_init
  )
  kv_kernel_sharding: types.Sharding | None = None

  # Bias initializer and sharding for the shared key/value projection.
  # The variable shape is [num_kv_heads, units_per_head].
  kv_bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
  kv_bias_sharding: types.Sharding | None = None

  @override
  def make(
      self,
      num_query_heads: int,
      num_kv_heads: int,
      units_per_head: int,
      use_bias: bool,
      precision: jax.lax.PrecisionLike,
      compute_dtype: types.DType | None,
      param_dtype: types.DType,
      allow_combined_qkv: bool = True,
      name: str | None = None,
  ) -> InputProjectionModule:
    return QueryAndSharedKeyValueProjectionModule(
        config=self,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=units_per_head,
        use_bias=use_bias,
        precision=precision,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        allow_combined_qkv=allow_combined_qkv,
        name=name,
    )


class SelfAttentionEmits(struct.PyTreeNode):
  """A structure for emits produced by self attention layers."""

  # The attention probabilities, generally shaped
  # [batch_size, query_time, num_heads, source_time].
  probabilities: types.Sequence | types.ShapeDType


class CrossAttentionEmits(struct.PyTreeNode):
  """A structure for emits produced by attention layers."""

  # The attention probabilities, generally shaped
  # [batch_size, query_time, num_heads, source_time].
  probabilities_by_source: Mapping[str, types.Sequence | types.ShapeDType]


class RelativePositionEmbedding(nn.Module):
  """Abstract base class for computing relative position biases."""

  @dataclasses.dataclass(frozen=True)
  class Config(dataclass_repr.DataclassReprMixin, abc.ABC):

    @abc.abstractmethod
    def make(self) -> 'RelativePositionEmbedding':
      ...

  @property
  def supports_position_bias(self):
    """Returns whether relative position bias is supported."""
    return False

  @property
  def supports_get_logits(self):
    """Returns whether get_logits is supported."""
    return False

  def get_position_bias(
      self,
      query_positions: jaxtyping.Num[jt.ArrayT, '#b q'],
      key_positions: jaxtyping.Num[jt.ArrayT, '#b k'],
      queries: jt.Float[jt.ArrayT, 'b q nq d'],
      keys: jt.Float[jt.ArrayT, 'b k nk d'] | None,
  ) -> jt.Float[jt.ArrayT, '#b h q k']:
    """Get attention logit biases from position indices.

    Args:
      query_positions: [batch, query_length] int/float Tensor containing query
        position indices.
      key_positions: [batch, key_length] int/float Tensor containing position
        indices.
      queries: Queries of shape [batch, query_length, num_heads,
        units_per_head]. In some cases, is only used to determine the dtype of
        the output.
      keys: Keys of shape [batch, key_length, num_heads, units_per_head], can be
        None for specific relative position embeddings.

    Returns:
      position_biases: [batch, num_heads, query_length, key_length] Tensor
        containing head-wise biases for each query-key pair.
    """
    raise NotImplementedError('get_position_bias is not implemented.')

  def get_logits_streaming(
      self,
      queries: jax.Array,
      keys: jax.Array,
      precision: nn.linear.PrecisionLike,
  ) -> jax.Array:
    """Computes attention logits for streaming queries and keys.

    Args:
      queries: The queries to compute logits for.
      keys: The keys to compute logits for.
      precision: Precision config for einsums.

    Returns:
      logits: Logits for the queries and keys.
    """
    raise NotImplementedError('get_logits_streaming is not implemented.')

  def get_logits(
      self,
      queries: jax.Array,
      keys: jax.Array,
      precision: nn.linear.PrecisionLike,
  ) -> jax.Array:
    """Computes attention logits for queries and keys.

    Args:
      queries: The queries to compute logits for.
      keys: The keys to compute logits for.
      precision: Precision config for einsums.

    Returns:
      logits: Logits for the queries and keys.
    """
    raise NotImplementedError('get_logits is not implemented.')


@jt.typed
def dot_product_attention(
    queries: jt.Float[jt.ArrayT, 'b q nq h'],
    keys: jt.Float[jt.ArrayT, 'b k nk h'],
    values: jt.Float[jt.ArrayT, 'b k nk h'],
    logit_visibility_mask: jt.Bool[jt.ArrayT, 'b #nq #q k'],
    logit_bias: jt.Float[jt.ArrayT, '#b #nq #q #k'] | None,
    attention_logits_soft_cap: float | None,
    attention_probabilities_dropout: Callable[[jax.Array], jax.Array] | None,
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
    per_dim_key_scale: jt.Float[jt.ArrayT, 'h'] | None,
    query_scale: float | jt.ScalarFloat | None,
    precision: nn.linear.PrecisionLike,
    get_logits_fn: (
        Callable[[jax.Array, jax.Array, nn.linear.PrecisionLike], jax.Array]
        | None
    ),
    zero_fully_masked: bool,
    compute_dtype: Any | types.DType | None,
    num_sink_positions: int,
    sink_key_logits: jt.Float[jt.ArrayT, 'b nq q s'] | None,
    sink_value_embeddings: jt.Float[jt.ArrayT, 's nk h'] | None,
    experimental_accumulate_logits_in_float32: bool = False,
) -> tuple[
    jt.Float[jt.ArrayT, 'b q nq h'],
    jt.Float[jt.ArrayT, 'b q nq k+{num_sink_positions}'],
]:
  """Computes standard dot product attention with queries, keys and values.

  Args:
    queries: A [batch, query_time, num_query_heads, units_per_head] tensor of
      queries.
    keys: A [batch, key_time, num_key_value_heads, units_per_head] tensor of
      keys.
    values: A [batch, key_time, num_key_value_heads, units_per_head] tensor of
      values.
    logit_visibility_mask: A tensor broadcastable to [batch, num_heads,
      query_time, key_time] which is True for positions that are valid (i.e.
      should be attended to).
    logit_bias: A tensor broadcastable to [batch, num_heads, query_time,
      key_time] of attention logit biases to apply after computing the logits.
    attention_logits_soft_cap: If non-zero, a soft cap applied to attention
      logits to prevent outliers from dominating the softmax. Empirically, 50.0
      works well across a variety of tasks. Implemented as tanh(logits / cap) *
      cap.
    attention_probabilities_dropout: If provided, a function that applies
      dropout to the attention probabilities; if None, dropout is skipped.
    per_dim_scale: A [units_per_head] query scale factor for all query heads.
      Assuming per_dim_scale is zeros at initialization (or if not specified),
      the scaling applied to each head is query_scale.
    per_dim_key_scale: A [units_per_head] key scale factor for all key heads.
    query_scale: A float query scale factor for all query heads. If None,
      queries are scaled by 1/sqrt(units_per_head).
    precision: Precision config for einsums.
    get_logits_fn: If provided, a function that computes logits given queries,
      keys, and precision. Used to augment logit calculation with relative
      position biases.
    zero_fully_masked: Outputs all-zeros context vectors for queries which have
      nothing to attend to (i.e. all possible keys are masked).
    compute_dtype: The dtype to use for computations.
    num_sink_positions: The number of sink positions (only needed for
      jaxtyping).
    sink_key_logits: Logits used to sink the attention [B, N, T, K].
    sink_value_embeddings: Value embeddings corresponding to the sink keys [K,
      N, H].
    experimental_accumulate_logits_in_float32: If True, accumulate attention
      logits in float32 for improved numerical stability.

  Returns:
    context_vectors: A [batch_size, query_time, num_query_heads, units_per_head]
      tensor of context vectors for the queries.
    probabilities: A [batch_size, query_time, num_query_heads, keys_time] tensor
    of
      attention probabilities (for debugging).
  """
  num_heads = queries.shape[2]
  num_kv_heads = keys.shape[2]

  if zero_fully_masked and sink_key_logits is not None:
    raise ValueError('zero_fully_masked and sink_key_logits are incompatible.')

  if num_heads != num_kv_heads:
    if get_logits_fn is not None:
      raise NotImplementedError(
          f'get_logits_fn is incompatible with {num_heads=} != {num_kv_heads=}.'
      )
    return _dot_product_attention_gqa(
        queries,
        keys,
        values,
        logit_visibility_mask,
        logit_bias,
        attention_logits_soft_cap,
        attention_probabilities_dropout,
        per_dim_scale,
        per_dim_key_scale,
        query_scale,
        precision,
        zero_fully_masked,
        compute_dtype,
        num_sink_positions,
        sink_key_logits,
        sink_value_embeddings,
        experimental_accumulate_logits_in_float32,
    )

  q_dtype = utils.get_promoted_dtype(queries.dtype, dtype=compute_dtype)
  qk_dtype = utils.get_promoted_dtype(q_dtype, keys.dtype, dtype=compute_dtype)
  qkv_dtype = utils.get_promoted_dtype(
      qk_dtype, values.dtype, dtype=compute_dtype
  )
  queries = _scale_query(queries.astype(q_dtype), per_dim_scale, query_scale)
  keys = _scale_key(keys.astype(q_dtype), per_dim_key_scale)
  queries = queries.astype(qk_dtype)
  keys = keys.astype(qk_dtype)
  logit_element_type = (
      jnp.float32 if experimental_accumulate_logits_in_float32 else None
  )
  if get_logits_fn is None:
    logits = jnp.einsum(
        'BiNH,BjNH->BNij',
        queries,
        keys,
        precision=precision,
        preferred_element_type=logit_element_type,
    )
  else:
    logits = get_logits_fn(queries, keys, precision).astype(qk_dtype)

  if logit_bias is not None:
    # Layout matches logits.
    utils.assert_is_compatible_with(
        logit_bias.shape, [None, num_heads, None, None]
    )
    # Check that logit_bias is broadcastable to logits.
    jnp.broadcast_shapes(logit_bias.shape, logits.shape)
    logits += logit_bias.astype(logits.dtype)

  logits = jax.ad_checkpoint.checkpoint_name(logits, 'logits')

  # Cap attention logits before masking.
  if attention_logits_soft_cap:
    logits = _soft_cap_attention_logits(logits, attention_logits_soft_cap)

  if sink_key_logits is not None:
    assert sink_value_embeddings is not None
    if attention_logits_soft_cap:
      sink_key_logits = _soft_cap_attention_logits(
          sink_key_logits, attention_logits_soft_cap
      )
    # [B, K+S, N, H] shape.
    values = jnp.concatenate(
        [
            jnp.tile(
                sink_value_embeddings[jnp.newaxis], [values.shape[0], 1, 1, 1]
            ),
            values,
        ],
        axis=1,
    )

  def mask_and_softmax(
      logits: jax.Array, sink_key_logits: jax.Array | None
  ) -> jax.Array:
    logits = _mask_attention_logits(logits, logit_visibility_mask)

    if sink_key_logits is not None:
      # [B, N, T, K+S] shape.
      logits = jnp.concatenate([sink_key_logits, logits], axis=-1)

    return jax.nn.softmax(logits, axis=-1).astype(qkv_dtype)

  probabilities = utils.run_in_at_least_fp32(
      mask_and_softmax, restore_dtypes=False
  )(logits, sink_key_logits)

  if attention_probabilities_dropout is not None:
    probabilities = attention_probabilities_dropout(probabilities)

  if zero_fully_masked:
    probabilities = _zero_fully_masked_attention_probabilities(
        probabilities, logit_visibility_mask
    )

  # Contract the keys_time dimension into per-head context vectors:
  # [batch, query_time, num_heads, units_per_head].
  context_vectors = jnp.einsum(
      'BNts,BsNH->BtNH',
      probabilities,
      values.astype(qkv_dtype),
      precision=precision,
  )
  context_vectors = jax.ad_checkpoint.checkpoint_name(
      context_vectors, 'context'
  )

  # Transpose [batch, num_heads, query_time, source_time] to
  # [batch, query_time, num_heads, source_time].
  probabilities = jnp.transpose(probabilities, [0, 2, 1, 3])
  return context_vectors, probabilities


@jt.typed
def multi_key_value_dot_product_attention(
    queries: jt.Float[jt.ArrayT, 'b q nq h'],
    kv_buffers: TypingSequence[tuple[jax.Array, jax.Array, jax.Array]],
    logit_bias: jt.Float[jt.ArrayT, '#b #nq #q #k'] | None,
    attention_logits_soft_cap: float | None,
    attention_probabilities_dropout: Callable[[jax.Array], jax.Array] | None,
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
    per_dim_key_scale: jt.Float[jt.ArrayT, 'h'] | None,
    query_scale: float | jt.ScalarFloat | None,
    precision: nn.linear.PrecisionLike,
    get_logits_fn: (
        Callable[[jax.Array, jax.Array, nn.linear.PrecisionLike], jax.Array]
        | None
    ),
    zero_fully_masked: bool,
    compute_dtype: Any | types.DType | None,
    experimental_accumulate_logits_in_float32: bool = False,
) -> tuple[
    jt.Float[jt.ArrayT, 'b q nq h'],
    list[jt.Float[jt.ArrayT, 'b q nq _']],
]:
  """Computes "multi key-value" dot product attention with queries.

  This is equivalent to _dot_product_attention but allows providing the keys and
  values to attend over as a list of multiple arrays, each key/value group
  having its own visibility mask.

  Args:
    queries: A [batch, query_time, num_query_heads, units_per_head] tensor of
      queries.
    kv_buffers: A sequence of (key, values, valid_mask) tuples, where: keys are
      [batch, key_time, num_key_value_heads, units_per_head] values are [batch,
      key_time, num_key_value_heads, units_per_head], with num_query_heads
      divisible by num_key_value_heads (GQA/MQA), and valid_mask is
      broadcastable to [batch, num_heads, query_time, key_time] which is True
      for positions that are valid (i.e. should be attended to).
    logit_bias: A tensor broadcastable to [batch, num_heads, query_time,
      key_time] of attention logit biases to apply after computing the logits.
    attention_logits_soft_cap: If non-zero, a soft cap applied to attention
      logits to prevent outliers from dominating the softmax. Empirically, 50.0
      works well across a variety of tasks. Implemented as tanh(logits / cap) *
      cap.
    attention_probabilities_dropout: If provided, a function that applies
      dropout to the attention probabilities; if None, dropout is skipped.
    per_dim_scale: A [units_per_head] query scale factor for all query heads.
      Assuming per_dim_scale is zeros at initialization (or if not specified),
      the scaling applied to each head is query_scale.
    per_dim_key_scale: A [units_per_head] key scale factor for all key heads.
    query_scale: A float query scale factor for all query heads. If None,
      queries are scaled by 1/sqrt(units_per_head).
    precision: Precision config for einsums.
    get_logits_fn: If provided, a function that computes logits given queries,
      keys, and precision. Used to augment logit calculation with relative
      position biases.
    zero_fully_masked: Outputs all-zeros context vectors for queries which have
      nothing to attend to (i.e. all possible keys are masked).
    compute_dtype: The dtype to use for computations.
    experimental_accumulate_logits_in_float32: If True, accumulate attention
      logits in float32 for improved numerical stability.

  Returns:
    context_vectors: A [batch_size, query_time, num_query_heads, units_per_head]
      tensor of context vectors for the queries.
    probabilities: A list of [batch_size, query_time, num_query_heads,
      keys_time] tensor of attention probabilities (for debugging).
  """
  num_heads = queries.shape[2]

  if not kv_buffers:
    raise ValueError('kv_buffers must be non-empty.')

  if get_logits_fn is not None:
    raise NotImplementedError(
        'get_logits_fn is incompatible with'
        ' multi_key_value_dot_product_attention.'
    )
  if logit_bias is not None:
    raise NotImplementedError(
        'logit_bias is incompatible with multi_key_value_dot_product_attention.'
    )

  keys, values, valid_masks = zip(*kv_buffers, strict=True)
  del kv_buffers

  num_kv_heads = keys[0].shape[2]
  for keys_i, values_i in zip(keys, values, strict=True):
    if keys_i.shape[2] != num_kv_heads or values_i.shape[2] != num_kv_heads:
      raise ValueError(
          'All kv_buffers must have the same number of key/value heads. Got'
          f' keys={[k.shape[2] for k in keys]},'
          f' values={[v.shape[2] for v in values]}.'
      )
  if num_heads % num_kv_heads:
    raise ValueError(f'{num_heads=} must be divisible by {num_kv_heads=}')
  num_query_heads_per_kv_head = num_heads // num_kv_heads

  q_dtype = utils.get_promoted_dtype(queries.dtype, dtype=compute_dtype)
  qk_dtype = utils.get_promoted_dtype(
      q_dtype, keys[0].dtype, dtype=compute_dtype
  )
  qkv_dtype = utils.get_promoted_dtype(
      qk_dtype, values[0].dtype, dtype=compute_dtype
  )
  queries = _scale_query(queries.astype(q_dtype), per_dim_scale, query_scale)

  queries = queries.astype(qk_dtype)
  grouped_queries = None
  if num_query_heads_per_kv_head > 1:
    grouped_queries = utils.split_dimension(
        queries, axis=2, shape=(num_kv_heads, num_query_heads_per_kv_head)
    )
    grouped_valid_masks = []
    for mask_i in valid_masks:
      if mask_i.shape[1] == 1:
        grouped_valid_masks.append(mask_i[:, jnp.newaxis, :, :, :])
      else:
        grouped_valid_masks.append(
            utils.split_dimension(
                mask_i,
                axis=1,
                shape=(num_kv_heads, num_query_heads_per_kv_head),
            )
        )
    valid_masks = grouped_valid_masks

  logit_element_type = (
      jnp.float32 if experimental_accumulate_logits_in_float32 else None
  )
  logit_buffers = []
  for keys_i in keys:
    keys_i = _scale_key(keys_i.astype(qk_dtype), per_dim_key_scale)
    if grouped_queries is None:
      logits_i = jnp.einsum(
          'BiNH,BjNH->BNij',
          queries,
          keys_i,
          precision=precision,
          preferred_element_type=logit_element_type,
      )
    else:
      # [batch, num_kv_heads, num_query_heads_per_kv_head, query_time, key_time]
      logits_i = jnp.einsum(
          'BjKH,BiKQH->BKQij',
          keys_i,
          grouped_queries,
          precision=precision,
          preferred_element_type=logit_element_type,
      )

    # Cap attention logits before masking.
    if attention_logits_soft_cap:
      logits_i = _soft_cap_attention_logits(logits_i, attention_logits_soft_cap)

    logit_buffers.append(logits_i)

  expected_logit_ndim = 4 if grouped_queries is None else 5

  def mask_and_softmax(*scores: jax.Array) -> TypingSequence[jax.Array]:
    common_shape = scores[0].shape[:-1]
    for buffer in scores:
      assert buffer.ndim == expected_logit_ndim, scores
      assert buffer.shape[:-1] == common_shape, scores

    masked_scores = [
        _mask_attention_logits(scores_i, mask_i)
        for scores_i, mask_i in zip(scores, valid_masks, strict=True)
    ]
    return _sharded_softmax(masked_scores, axis=-1, output_dtype=qkv_dtype)

  probabilities = utils.run_in_at_least_fp32(
      mask_and_softmax, restore_dtypes=False
  )(*logit_buffers)

  if attention_probabilities_dropout is not None:
    probabilities = [attention_probabilities_dropout(p) for p in probabilities]

  if zero_fully_masked:
    probabilities = [
        _zero_fully_masked_attention_probabilities(p, v)
        for p, v in zip(probabilities, valid_masks, strict=True)
    ]

  # Contract the keys_time dimension into per-head context vectors:
  # [batch, query_time, num_heads, units_per_head].
  context_vectors = []
  for probabilities_i, values_i in zip(probabilities, values, strict=True):
    if num_query_heads_per_kv_head == 1:
      context_vectors_i = jnp.einsum(
          'BNts,BsNH->BtNH',
          probabilities_i,
          values_i.astype(qkv_dtype),
          precision=precision,
      )
    else:
      context_vectors_i = jnp.einsum(
          'BKQts,BsKH->BtKQH',
          probabilities_i,
          values_i.astype(qkv_dtype),
          precision=precision,
      )
      context_vectors_i = context_vectors_i.reshape((
          probabilities_i.shape[0],
          probabilities_i.shape[3],
          num_heads,
          context_vectors_i.shape[-1],
      ))
    context_vectors.append(context_vectors_i)

  context_vectors = functools.reduce(jnp.add, context_vectors)
  context_vectors = jax.ad_checkpoint.checkpoint_name(
      context_vectors, 'context'
  )

  if num_query_heads_per_kv_head == 1:
    # Transpose [batch, num_heads, query_time, source_time] to
    # [batch, query_time, num_heads, source_time].
    probabilities = [jnp.transpose(p, [0, 2, 1, 3]) for p in probabilities]
  else:
    # Transpose and reshape [batch, num_kv_heads, num_query_heads_per_kv_head,
    # query_time, source_time] to [batch, query_time, num_heads, source_time].
    probabilities = [
        jnp.transpose(p, [0, 3, 1, 2, 4]).reshape(
            p.shape[0], p.shape[3], num_heads, p.shape[4]
        )
        for p in probabilities
    ]
  return context_vectors, probabilities


@jt.typed
def _dot_product_attention_gqa(
    queries: jt.Float[jt.ArrayT, 'b q nq h'],
    keys: jt.Float[jt.ArrayT, 'b k nk h'],
    values: jt.Float[jt.ArrayT, 'b k nk h'],
    logit_visibility_mask: jt.Bool[jt.ArrayT, 'b #nq #q k'],
    logit_bias: jt.Float[jt.ArrayT, '#b #nq #q #k'] | None,
    attention_logits_soft_cap: float | None,
    attention_probabilities_dropout: Callable[[jax.Array], jax.Array] | None,
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
    per_dim_key_scale: jt.Float[jt.ArrayT, 'h'] | None,
    query_scale: float | jt.ScalarFloat | None,
    precision: nn.linear.PrecisionLike,
    zero_fully_masked: bool,
    compute_dtype: Any | types.DType | None,
    num_sink_positions: int,
    sink_key_logits: jt.Float[jt.ArrayT, 'b nq q s'] | None,
    sink_value_embeddings: jt.Float[jt.ArrayT, 's nk h'] | None,
    experimental_accumulate_logits_in_float32: bool = False,
) -> tuple[
    jt.Float[jt.ArrayT, 'b q nq h'],
    jt.Float[jt.ArrayT, 'b q nq k+{num_sink_positions}'],
]:
  """Computes standard dot product attention with queries, keys and values.

  Args:
    queries: A [batch, query_time, num_query_heads, units_per_head] tensor of
      queries.
    keys: A [batch, key_time, num_key_value_heads, units_per_head] tensor of
      keys.
    values: A [batch, key_time, num_key_value_heads, units_per_head] tensor of
      values.
    logit_visibility_mask: A tensor broadcastable to [batch, num_heads,
      query_time, key_time] which is True for positions that are valid (i.e.
      should be attended to).
    logit_bias: A tensor broadcastable to [batch, num_heads, query_time,
      key_time] of attention logit biases to apply after computing the logits.
    attention_logits_soft_cap: If non-zero, a soft cap applied to attention
      logits to prevent outliers from dominating the softmax. Empirically, 50.0
      works well across a variety of tasks. Implemented as tanh(logits / cap) *
      cap.
    attention_probabilities_dropout: If provided, a function that applies
      dropout to the attention probabilities; if None, dropout is skipped.
    per_dim_scale: A [units_per_head] query scale factor for all query heads.
      Assuming per_dim_scale is zeros at initialization (or if not specified),
      the scaling applied to each head is query_scale.
    per_dim_key_scale: A [units_per_head] key scale factor for all key heads.
    query_scale: A float query scale factor for all query heads. If None,
      queries are scaled by 1/sqrt(units_per_head).
    precision: Precision config for einsums.
    zero_fully_masked: Outputs all-zeros context vectors for queries which have
      nothing to attend to (i.e. all possible keys are masked).
    compute_dtype: The dtype to use for computations.
    num_sink_positions: The number of sink positions (only needed for
      jaxtyping).
    sink_key_logits: Logits used to sink the attention [batch, num_query_heads,
      query_time, num_sink_positions].
    sink_value_embeddings: Value embeddings corresponding to the sink keys
      [num_sink_positions, num_key_value_heads, units_per_head].
    experimental_accumulate_logits_in_float32: If True, accumulate attention
      logits in float32 for improved numerical stability.

  Returns:
    context_vectors: A [batch_size, query_time, num_query_heads, units_per_head]
      tensor of context vectors for the queries.
    probabilities: A [batch_size, query_time, num_query_heads, keys_time +
      num_sink_positions] tensor of attention probabilities (for debugging).
  """
  del num_sink_positions
  num_heads, units_per_head = queries.shape[-2:]
  num_kv_heads = keys.shape[2]

  if num_heads % num_kv_heads != 0:
    raise ValueError(f'{num_heads=} must be divisible by {num_kv_heads=}')

  num_query_heads_per_kv_head = num_heads // num_kv_heads

  q_dtype = utils.get_promoted_dtype(queries.dtype, dtype=compute_dtype)
  qk_dtype = utils.get_promoted_dtype(q_dtype, keys.dtype, dtype=compute_dtype)
  qkv_dtype = utils.get_promoted_dtype(
      qk_dtype, values.dtype, dtype=compute_dtype
  )
  queries = _scale_query(queries.astype(q_dtype), per_dim_scale, query_scale)
  keys = _scale_key(keys.astype(qk_dtype), per_dim_key_scale)
  queries = queries.astype(qk_dtype)
  keys = keys.astype(qk_dtype)

  queries = utils.split_dimension(
      queries, axis=2, shape=(num_kv_heads, num_query_heads_per_kv_head)
  )

  logit_element_type = (
      jnp.float32 if experimental_accumulate_logits_in_float32 else None
  )
  logits = jnp.einsum(
      'BjKH,BiKQH->BKQij',
      keys,
      queries,
      precision=precision,
      preferred_element_type=logit_element_type,
  )

  if logit_bias is not None:
    if logit_bias.shape[1] == 1:
      logit_bias = logit_bias[:, :, jnp.newaxis, :, :]
    else:
      logit_bias = utils.split_dimension(
          logit_bias, axis=1, shape=(num_kv_heads, num_query_heads_per_kv_head)
      )

    # Check that logit_bias is broadcastable to logits.
    jnp.broadcast_shapes(logit_bias.shape, logits.shape)
    logits += logit_bias.astype(logits.dtype)

  # Cap attention logits before masking.
  if attention_logits_soft_cap:
    logits = _soft_cap_attention_logits(logits, attention_logits_soft_cap)

  if logit_visibility_mask.shape[1] == 1:
    logit_visibility_mask = logit_visibility_mask[:, jnp.newaxis, :, :, :]
  else:
    logit_visibility_mask = utils.split_dimension(
        logit_visibility_mask,
        axis=1,
        shape=(num_kv_heads, num_query_heads_per_kv_head),
    )

  if sink_key_logits is not None:
    assert sink_value_embeddings is not None
    sink_key_logits = utils.split_dimension(
        sink_key_logits,
        axis=1,
        shape=(num_kv_heads, num_query_heads_per_kv_head),
    )
    if attention_logits_soft_cap:
      sink_key_logits = _soft_cap_attention_logits(
          sink_key_logits, attention_logits_soft_cap
      )
    # [B, K+S, N, H] shape.
    values = jnp.concatenate(
        [
            jnp.tile(
                sink_value_embeddings[jnp.newaxis], [values.shape[0], 1, 1, 1]
            ),
            values,
        ],
        axis=1,
    )

  def mask_and_softmax(
      logits: jax.Array, sink_key_logits: jax.Array | None
  ) -> jax.Array:
    logits = _mask_attention_logits(logits, logit_visibility_mask)

    if sink_key_logits is not None:
      # [B, NK, QPK, T, K+S] shape.
      logits = jnp.concatenate([sink_key_logits, logits], axis=-1)

    return jax.nn.softmax(logits, axis=-1).astype(qkv_dtype)

  probabilities = utils.run_in_at_least_fp32(
      mask_and_softmax, restore_dtypes=False
  )(logits, sink_key_logits)

  if attention_probabilities_dropout is not None:
    probabilities = attention_probabilities_dropout(probabilities)

  if zero_fully_masked:
    probabilities = _zero_fully_masked_attention_probabilities(
        probabilities, logit_visibility_mask
    )

  # Contract the keys_time dimension into per-head context vectors:
  # [batch, query_time, num_heads, units_per_head].
  context_vectors = jnp.einsum(
      'BKQts,BsKH->BtKQH',
      probabilities,
      values.astype(qkv_dtype),
      precision=precision,
  )

  context_vectors = context_vectors.reshape(
      context_vectors.shape[:2] + (num_heads, units_per_head)
  )

  # Transpose and reshape [batch, num_kv_heads, num_query_heads_per_kv_head,
  # query_time, source_time] to [batch, query_time, num_query_heads,
  # source_time].
  probabilities = jnp.transpose(probabilities, [0, 3, 1, 2, 4]).reshape(
      probabilities.shape[0],
      probabilities.shape[3],
      num_heads,
      probabilities.shape[4],
  )
  return context_vectors, probabilities


@struct.dataclass
class QBundle:
  """A bundle of query arrays used for dot product attention."""

  # The queries.
  queries: jt.Float[jt.ArrayT, 'b t n h']
  # The segment ids associated with the queries.
  segment_ids: jt.Float[jt.ArrayT, '#b t'] | None
  # The position of the queries.
  position: jt.Float[jt.ArrayT, '#b t'] | None
  # Optional. The validity mask of the query.
  mask: jt.Float[jt.ArrayT, '#b t'] | None


@struct.dataclass
class KVBundle:
  """A bundle of key and value arrays used for dot product attention."""

  # The keys data array.
  keys: jt.Float[jt.ArrayT, 'b t n h']
  # The values data array.
  values: jt.Float[jt.ArrayT, 'b t n h']
  # The segment ids associated with the keys / values.
  segment_ids: jt.Float[jt.ArrayT, '#b t'] | None
  # The position of the keys / values.
  position: jt.Float[jt.ArrayT, '#b t'] | None
  # The validity mask of the keys / values. Can be None for key/values that
  # don't need masking.
  mask: jt.Float[jt.ArrayT, '#b t'] | None


def _broadcast_metadata(
    name: str,
    value: jax.Array | None,
    expected_shape: tuple[int, int],
) -> jax.Array | None:
  """Broadcasts optional metadata (`position` or `segment_ids`) to 2D shape."""
  if value is None or value.shape == expected_shape:
    return value
  try:
    return jnp.broadcast_to(value, expected_shape)
  except ValueError as exc:
    raise ValueError(
        f'Expected {name} to be broadcastable to {expected_shape}, got'
        f' {value.shape=}.'
    ) from exc


def _validate_kv_cache_state(
    cache: 'KVCacheState',
) -> tuple[int, int, int, int]:
  """Validates unstacked KVCacheState shapes and returns `(b, t, n, h)`."""
  if cache.keys.ndim != 4:
    raise ValueError(
        'Expected 4D [batch_size, capacity, num_kv_heads, units_per_head] keys'
        ' on KVCacheState (methods cannot be called on stacked caches), got'
        f' {cache.keys.shape=}.'
    )
  batch_size, capacity, num_kv_heads, units_per_head = cache.keys.shape
  if cache.values.shape != cache.keys.shape:
    raise ValueError(
        'Expected KVCacheState values shape to match keys shape'
        f' {cache.keys.shape}, got {cache.values.shape=}.'
    )
  expected_mask_shape = (batch_size, capacity)
  if cache.mask.shape != expected_mask_shape:
    raise ValueError(
        f'Expected KVCacheState mask shape {expected_mask_shape}, got'
        f' {cache.mask.shape=}.'
    )
  if cache.position is not None and cache.position.shape != expected_mask_shape:
    raise ValueError(
        f'Expected KVCacheState position shape {expected_mask_shape}, got'
        f' {cache.position.shape=}.'
    )
  if (
      cache.segment_ids is not None
      and cache.segment_ids.shape != expected_mask_shape
  ):
    raise ValueError(
        f'Expected KVCacheState segment_ids shape {expected_mask_shape}, got'
        f' {cache.segment_ids.shape=}.'
    )
  if cache.use_ringbuffer:
    if cache.cache_index is None:
      raise ValueError('Ringbuffer KVCacheState requires cache_index.')
    if cache.cache_index.shape != (batch_size,):
      raise ValueError(
          f'Expected KVCacheState cache_index shape {(batch_size,)}, got'
          f' {cache.cache_index.shape=}.'
      )
  elif cache.cache_index is not None:
    raise ValueError(
        'Non-ringbuffer KVCacheState expected cache_index=None, got'
        f' {cache.cache_index.shape=}.'
    )
  return batch_size, capacity, num_kv_heads, units_per_head


def _validate_kv_cache_step_inputs(
    cache: 'KVCacheState',
    keys: jax.Array,
    values: jax.Array,
    mask: jax.Array,
    position: jax.Array | None,
    segment_ids: jax.Array | None,
) -> tuple[int, jax.Array, jax.Array | None, jax.Array | None]:
  """Validates step array shapes against `cache` and broadcasts metadata."""
  batch_size, _, num_kv_heads, units_per_head = _validate_kv_cache_state(cache)
  if keys.ndim != 4:
    raise ValueError(
        'Expected 4D [batch_size, step_time, num_kv_heads, units_per_head] step'
        f' keys, got {keys.shape=}.'
    )
  step_time = keys.shape[1]
  expected_kv_shape = (batch_size, step_time, num_kv_heads, units_per_head)
  if keys.shape != expected_kv_shape:
    raise ValueError(
        f'Expected step keys shape {expected_kv_shape} compatible with'
        f' KVCacheState keys shape {cache.keys.shape}, got {keys.shape=}.'
    )
  if values.shape != expected_kv_shape:
    raise ValueError(
        f'Expected step values shape {expected_kv_shape} (matching time'
        f' dimension and KVCacheState keys shape {cache.keys.shape}), got'
        f' {values.shape=}.'
    )
  expected_mask_shape = (batch_size, step_time)
  if (
      mask.ndim != 2
      or mask.shape[1] != step_time
      or mask.shape[0] not in (1, batch_size)
  ):
    raise ValueError(
        f'Expected 2D step mask with batch size {batch_size} (or 1) and'
        f' matching time dimension {step_time}, got {mask.shape=}.'
    )
  if mask.shape != expected_mask_shape:
    mask = jnp.broadcast_to(mask, expected_mask_shape)
  if (cache.position is None) != (position is None):
    raise ValueError(
        'Expected position presence to match KVCacheState:'
        f' cache has {cache.position is not None}, got {position is not None}.'
    )
  if (cache.segment_ids is None) != (segment_ids is None):
    raise ValueError(
        'Expected segment_ids presence to match KVCacheState:'
        f' cache has {cache.segment_ids is not None}, got'
        f' {segment_ids is not None}.'
    )
  position = _broadcast_metadata('position', position, expected_mask_shape)
  segment_ids = _broadcast_metadata(
      'segment_ids', segment_ids, expected_mask_shape
  )
  if (
      cache.use_ringbuffer
      and not cache.allow_multi_step_ringbuffer
      and step_time != 1
  ):
    raise ValueError(
        f'use_kv_cache_ringbuffer requires a step size of 1. Got: {keys.shape=}'
    )
  return step_time, mask, position, segment_ids


def _validate_prepared_kv_cache(
    cache: 'KVCacheState', prepared_cache: 'KVCacheState', step_time: int
) -> None:
  """Validates the `prepare_step` result passed back to `finalize_step`."""
  batch_size, capacity, num_kv_heads, units_per_head = _validate_kv_cache_state(
      cache
  )
  _validate_kv_cache_state(prepared_cache)
  expected_prepared_capacity = (
      capacity if cache.use_ringbuffer else capacity + step_time
  )
  expected_prepared_shape = (
      batch_size,
      expected_prepared_capacity,
      num_kv_heads,
      units_per_head,
  )
  if prepared_cache.keys.shape != expected_prepared_shape:
    raise ValueError(
        f'Expected prepared_cache keys shape {expected_prepared_shape}, got'
        f' {prepared_cache.keys.shape=}.'
    )
  if (
      prepared_cache.use_ringbuffer != cache.use_ringbuffer
      or prepared_cache.allow_multi_step_ringbuffer
      != cache.allow_multi_step_ringbuffer
      or (prepared_cache.position is None) != (cache.position is None)
      or (prepared_cache.segment_ids is None) != (cache.segment_ids is None)
  ):
    raise ValueError(
        'Expected prepared_cache configuration and metadata presence to match'
        ' KVCacheState.'
    )


class KVCacheState(struct.PyTreeNode):
  """State for a key-value cache in attention layers.

  Stores projected keys, values, and their shared validity mask (plus optional
  token positions and segment IDs), supporting both concat-and-slice sliding
  windows and ringbuffer updates.
  """

  # [batch_size, capacity, num_kv_heads, units_per_head]
  keys: jax.Array
  # [batch_size, capacity, num_kv_heads, units_per_head]
  values: jax.Array
  # [batch_size, capacity]
  mask: jax.Array
  # Optional [batch_size, capacity] int32 positions.
  position: jax.Array | None = None
  # Optional [batch_size, capacity] int32 segment IDs.
  segment_ids: jax.Array | None = None
  # Optional [batch_size] int32 write cursor when use_ringbuffer is True.
  cache_index: jax.Array | None = None
  # Whether updates write into a ringbuffer instead of concat-and-slice.
  use_ringbuffer: bool = struct.field(pytree_node=False, default=False)
  # Whether ringbuffer updates allow step sizes other than 1.
  allow_multi_step_ringbuffer: bool = struct.field(
      pytree_node=False, default=False
  )

  @classmethod
  def zeros(
      cls,
      batch_size: int,
      capacity: int,
      num_kv_heads: int,
      units_per_head: int,
      dtype: types.DType,
      *,
      use_ringbuffer: bool = False,
      allow_multi_step_ringbuffer: bool = False,
      track_position: bool = False,
      track_segment_ids: bool = False,
  ) -> 'KVCacheState':
    """Creates an empty (all-invalid) KV cache state of the given capacity.

    Args:
      batch_size: Leading batch size of the cache buffers.
      capacity: Maximum number of cached timesteps along axis 1.
      num_kv_heads: Number of key/value attention heads.
      units_per_head: Channel dimension per attention head.
      dtype: Data type for cached keys and values.
      use_ringbuffer: Whether updates write into a circular buffer instead of
        concat-and-slice sliding windows.
      allow_multi_step_ringbuffer: Whether ringbuffer updates allow step sizes
        other than 1.
      track_position: Whether to allocate and track int32 token positions.
      track_segment_ids: Whether to allocate and track int32 segment IDs.

    Returns:
      An all-invalid `KVCacheState` initialized to zeros.

    Raises:
      ValueError: If `capacity` is negative.
    """
    if capacity < 0:
      raise ValueError(f'KV cache capacity must be >= 0, got {capacity}.')
    kv_zeros = jnp.zeros(
        (batch_size, capacity, num_kv_heads, units_per_head),
        dtype=dtype,
    )
    mask_zeros = jnp.zeros((batch_size, capacity), dtype=types.MASK_DTYPE)
    id_zeros = (
        jnp.zeros((batch_size, capacity), dtype=jnp.int32)
        if (track_position or track_segment_ids)
        else None
    )
    cache = cls(
        keys=kv_zeros,
        values=kv_zeros,
        mask=mask_zeros,
        position=id_zeros if track_position else None,
        segment_ids=id_zeros if track_segment_ids else None,
        cache_index=(
            jnp.zeros((batch_size,), dtype=jnp.int32)
            if use_ringbuffer
            else None
        ),
        use_ringbuffer=use_ringbuffer,
        allow_multi_step_ringbuffer=allow_multi_step_ringbuffer,
    )
    _validate_kv_cache_state(cache)
    return cache

  @classmethod
  def from_sequences(
      cls,
      keys: types.Sequence,
      values: types.Sequence,
      *,
      position: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> 'KVCacheState':
    """Creates a static KV cache state from key and value sequences.

    Args:
      keys: Key sequence whose invalid timesteps will be zero-masked.
      values: Value sequence whose invalid timesteps will be zero-masked.
      position: Optional token positions broadcastable to `[batch_size,
        capacity]`.
      segment_ids: Optional segment IDs broadcastable to `[batch_size,
        capacity]`.

    Returns:
      A static `KVCacheState` combining the validity masks of `keys` and
      `values`.

    Raises:
      ValueError: If `keys` or `values` are not 4D, differ in shape, or have
        incompatible metadata shapes.
    """
    if keys.values.ndim != 4:
      raise ValueError(
          'Expected 4D [batch_size, capacity, num_kv_heads, units_per_head]'
          f' keys sequence for KVCacheState, got {keys.values.shape=}.'
      )
    if values.values.shape != keys.values.shape:
      raise ValueError(
          'Expected values sequence shape to match keys sequence shape'
          f' {keys.values.shape}, got {values.values.shape=}.'
      )
    keys = keys.mask_invalid()
    values = values.mask_invalid()
    mask = utils.combine_mask(keys.mask, values.mask)
    expected_meta_shape = (keys.values.shape[0], keys.values.shape[1])
    cache = cls(
        keys=keys.values,
        values=values.values,
        mask=mask,
        position=_broadcast_metadata('position', position, expected_meta_shape),
        segment_ids=_broadcast_metadata(
            'segment_ids', segment_ids, expected_meta_shape
        ),
    )
    _validate_kv_cache_state(cache)
    return cache

  @property
  def capacity(self) -> int:
    """Maximum number of cached timesteps stored in this KV cache."""
    _, capacity, _, _ = _validate_kv_cache_state(self)
    return capacity

  def to_kv_bundle(self) -> KVBundle:
    """Converts this KV cache state into a KVBundle."""
    _validate_kv_cache_state(self)
    return KVBundle(
        keys=self.keys,
        values=self.values,
        segment_ids=self.segment_ids,
        position=self.position,
        mask=self.mask,
    )

  def to_masked_sequences(
      self,
  ) -> tuple[types.MaskedSequence, types.MaskedSequence]:
    """Unpacks cached keys and values as MaskedSequence objects."""
    _validate_kv_cache_state(self)
    return (
        types.MaskedSequence(self.keys, self.mask),
        types.MaskedSequence(self.values, self.mask),
    )

  def prepare_step(
      self,
      keys: jax.Array,
      values: jax.Array,
      mask: jax.Array,
      *,
      position: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> 'KVCacheState':
    """Returns the KV view to attend to for the current step.

    For concat-and-slice caches, concatenates the cached history with the
    current step's keys, values, and mask along the time axis. For ringbuffer
    caches, validates the step size against `self.allow_multi_step_ringbuffer`
    and returns `self` unchanged so attention can attend over the cached buffer
    and current step separately without concatenation.

    Args:
      keys: Step keys of shape `[batch_size, step_time, num_kv_heads, units]`.
      values: Step values of shape `[batch_size, step_time, num_kv_heads,
        units]`.
      mask: Step validity mask of shape `[#batch_size, step_time]`.
      position: Optional step positions broadcastable to `[batch_size,
        step_time]`.
      segment_ids: Optional step segment IDs broadcastable to `[batch_size,
        step_time]`.

    Returns:
      The `KVCacheState` view to attend to during the current step.

    Raises:
      ValueError: If `self` is stacked or malformed, `keys`/`values`/`mask`
        shapes are incompatible, step metadata presence or shapes are invalid,
        `cache_index` is missing in ringbuffer mode, or `step_time != 1` when
        multi-step ringbuffer updates are disallowed.
    """
    _, mask, position, segment_ids = _validate_kv_cache_step_inputs(
        self, keys, values, mask, position, segment_ids
    )
    if self.use_ringbuffer:
      return self
    return self.replace(
        keys=jnp.concatenate([self.keys, keys], axis=1),
        values=jnp.concatenate([self.values, values], axis=1),
        mask=jnp.concatenate([self.mask, mask], axis=1),
        position=(
            jnp.concatenate([self.position, position], axis=1)
            if self.position is not None and position is not None
            else None
        ),
        segment_ids=(
            jnp.concatenate([self.segment_ids, segment_ids], axis=1)
            if self.segment_ids is not None and segment_ids is not None
            else None
        ),
    )

  def finalize_step(
      self,
      prepared_cache: 'KVCacheState',
      keys: jax.Array,
      values: jax.Array,
      mask: jax.Array,
      *,
      position: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> 'KVCacheState':
    """Computes the next step's KVCacheState after attention has executed.

    Args:
      prepared_cache: The `KVCacheState` returned by `prepare_step` for the
        current step.
      keys: Step keys of shape `[batch_size, step_time, num_kv_heads, units]`.
      values: Step values of shape `[batch_size, step_time, num_kv_heads,
        units]`.
      mask: Step validity mask of shape `[#batch_size, step_time]`.
      position: Optional step positions broadcastable to `[batch_size,
        step_time]`.
      segment_ids: Optional step segment IDs broadcastable to `[batch_size,
        step_time]`.

    Returns:
      The updated `KVCacheState` of capacity `self.capacity` for the next step.

    Raises:
      ValueError: If `self` or `prepared_cache` is stacked or incompatible, step
        shapes or metadata are invalid, or `step_time != 1` when multi-step
        ringbuffer updates are disallowed.
    """
    _, capacity, _, _ = _validate_kv_cache_state(self)
    step_time, mask, position, segment_ids = _validate_kv_cache_step_inputs(
        self, keys, values, mask, position, segment_ids
    )
    _validate_prepared_kv_cache(self, prepared_cache, step_time)

    if not self.use_ringbuffer:
      start = prepared_cache.keys.shape[1] - capacity
      return prepared_cache.replace(
          keys=prepared_cache.keys[:, start:],
          values=prepared_cache.values[:, start:],
          mask=prepared_cache.mask[:, start:],
          position=(
              prepared_cache.position[:, start:]
              if prepared_cache.position is not None
              else None
          ),
          segment_ids=(
              prepared_cache.segment_ids[:, start:]
              if prepared_cache.segment_ids is not None
              else None
          ),
      )

    cache_index = self.cache_index
    assert cache_index is not None
    if capacity == 0 or step_time == 0:
      return self

    write_len = min(step_time, capacity)
    skip = step_time - write_len
    write_start = (cache_index + skip) % capacity

    if write_len == 1:
      update_fn = jax.vmap(
          lambda buffer, step_slice, write_index: buffer.at[write_index].set(
              step_slice.squeeze(0)
          )
      )
    else:

      def _write_multi(
          buffer: jax.Array, step_slice: jax.Array, write_index: jax.Array
      ) -> jax.Array:
        indices = (
            write_index + jnp.arange(write_len, dtype=write_index.dtype)
        ) % capacity
        return buffer.at[indices].set(step_slice)

      update_fn = jax.vmap(_write_multi)

    def _apply_update(buffer: jax.Array, step_array: jax.Array) -> jax.Array:
      return update_fn(buffer, step_array[:, skip:], write_start)

    return self.replace(
        keys=_apply_update(self.keys, keys),
        values=_apply_update(self.values, values),
        mask=_apply_update(self.mask, mask),
        position=(
            _apply_update(self.position, position)
            if self.position is not None and position is not None
            else None
        ),
        segment_ids=(
            _apply_update(self.segment_ids, segment_ids)
            if self.segment_ids is not None and segment_ids is not None
            else None
        ),
        cache_index=(cache_index + step_time) % capacity,
    )

  def prepare_bundle_step(
      self,
      step_bundle: KVBundle,
  ) -> tuple[tuple[KVBundle, ...], 'KVCacheState']:
    """Prepares self-attention KVBundle(s) for KVBundle-based attention.

    Args:
      step_bundle: Current step's `KVBundle` with a non-None validity `mask`.

    Returns:
      A `(kv_bundles, prepared_cache)` tuple containing the `KVBundle`s to pass
      to a `KVBundle`-based attention method and the prepared `KVCacheState` for
      `finalize_step`.

    Raises:
      ValueError: If `self` is stacked or malformed, `step_bundle.mask` is
        `None`, or step validation fails.
    """
    _validate_kv_cache_state(self)
    if step_bundle.mask is None:
      raise ValueError('KVCacheState requires a non-None mask in KVBundle.')
    prepared = self.prepare_step(
        step_bundle.keys,
        step_bundle.values,
        step_bundle.mask,
        position=step_bundle.position,
        segment_ids=step_bundle.segment_ids,
    )
    if self.use_ringbuffer:
      return (prepared.to_kv_bundle(), step_bundle), prepared
    return (prepared.to_kv_bundle(),), prepared

  def finalize_bundle_step(
      self,
      prepared_cache: 'KVCacheState',
      step_bundle: KVBundle,
  ) -> 'KVCacheState':
    """Finalizes KVCacheState after a KVBundle-based attention step.

    Args:
      prepared_cache: The `KVCacheState` returned by `prepare_bundle_step`.
      step_bundle: Current step's `KVBundle` with a non-None validity `mask`.

    Returns:
      The updated `KVCacheState` for the next step.

    Raises:
      ValueError: If `self` or `prepared_cache` is stacked or malformed,
        `step_bundle.mask` is `None`, or step validation fails.
    """
    _validate_kv_cache_state(self)
    if step_bundle.mask is None:
      raise ValueError('KVCacheState requires a non-None mask in KVBundle.')
    return self.finalize_step(
        prepared_cache,
        step_bundle.keys,
        step_bundle.values,
        step_bundle.mask,
        position=step_bundle.position,
        segment_ids=step_bundle.segment_ids,
    )

  def update(
      self,
      keys: jax.Array,
      values: jax.Array,
      mask: jax.Array,
      *,
      position: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> 'KVCacheState':
    """Updates the KV cache with a step's keys, values, and mask.

    Args:
      keys: Step keys of shape `[batch_size, step_time, num_kv_heads, units]`.
      values: Step values of shape `[batch_size, step_time, num_kv_heads,
        units]`.
      mask: Step validity mask of shape `[batch_size, step_time]`.
      position: Optional step positions broadcastable to `[batch_size,
        step_time]`.
      segment_ids: Optional step segment IDs broadcastable to `[batch_size,
        step_time]`.

    Returns:
      The updated `KVCacheState` after preparing and finalizing the step.

    Raises:
      ValueError: If step shapes, metadata presence, or ringbuffer step size are
        invalid.
    """
    prepared = self.prepare_step(
        keys,
        values,
        mask,
        position=position,
        segment_ids=segment_ids,
    )
    return self.finalize_step(
        prepared,
        keys,
        values,
        mask,
        position=position,
        segment_ids=segment_ids,
    )


class ScatterFreeKVCacheState(KVCacheState):
  """A `KVCacheState` whose ringbuffer updates use no scatter or integer modulo.

  Ringbuffer updates produce the same state as `KVCacheState`, but write each
  timestep with a select over the buffer slots instead of a scatter, and wrap
  the write cursor with a float32 floor instead of an integer modulo. This is
  for backends that handle scatters and integer modulo poorly (for example
  on-device accelerators), and costs one select over the whole buffer per
  written timestep. The float32 cursor arithmetic is only exact for `capacity +
  step_time <= 2**22`, so ringbuffer updates beyond that raise a `ValueError`.
  Concat-and-slice updates are unchanged.
  """

  def finalize_step(
      self,
      prepared_cache: KVCacheState,
      keys: jax.Array,
      values: jax.Array,
      mask: jax.Array,
      *,
      position: jax.Array | None = None,
      segment_ids: jax.Array | None = None,
  ) -> KVCacheState:
    """Computes the next step's KVCacheState after attention has executed.

    Args:
      prepared_cache: The `KVCacheState` returned by `prepare_step` for the
        current step.
      keys: Step keys of shape `[batch_size, step_time, num_kv_heads, units]`.
      values: Step values of shape `[batch_size, step_time, num_kv_heads,
        units]`.
      mask: Step validity mask of shape `[#batch_size, step_time]`.
      position: Optional step positions broadcastable to `[batch_size,
        step_time]`.
      segment_ids: Optional step segment IDs broadcastable to `[batch_size,
        step_time]`.

    Returns:
      The updated `KVCacheState` of capacity `self.capacity` for the next step.

    Raises:
      ValueError: If `self` or `prepared_cache` is stacked or incompatible, step
        shapes or metadata are invalid, `step_time != 1` when multi-step
        ringbuffer updates are disallowed, or `capacity + step_time > 2**22` in
        a ringbuffer update.
    """
    capacity = self.capacity
    if not self.use_ringbuffer or capacity == 0:
      return super().finalize_step(
          prepared_cache,
          keys,
          values,
          mask,
          position=position,
          segment_ids=segment_ids,
      )
    step_time, mask, position, segment_ids = _validate_kv_cache_step_inputs(
        self, keys, values, mask, position, segment_ids
    )
    _validate_prepared_kv_cache(self, prepared_cache, step_time)
    if capacity + step_time > 2**22:
      raise ValueError(
          'ScatterFreeKVCacheState ringbuffer updates require capacity +'
          f' step_time <= 2**22, got {capacity=} and {step_time=}.'
      )
    cache_index = self.cache_index
    assert cache_index is not None

    def _wrap(index: jax.Array, num_steps: int) -> jax.Array:
      """Returns `(index + num_steps) % capacity`, computed in float32."""
      total = index.astype(jnp.float32) + float(num_steps)
      # The 0.5 offset keeps float rounding from moving a multiple of capacity
      # below the floor boundary.
      quotient = jnp.floor((total + 0.5) * (1.0 / float(capacity)))
      return jnp.round(total - quotient * float(capacity)).astype(index.dtype)

    def _write(buffer: jax.Array, step_array: jax.Array) -> jax.Array:
      slots = jnp.arange(capacity, dtype=jnp.int32)[jnp.newaxis, :]
      # Only the last `capacity` timesteps of the step stay in the buffer.
      for t in range(max(0, step_time - capacity), step_time):
        is_written = slots == _wrap(cache_index, t)[:, jnp.newaxis]
        is_written = jnp.reshape(
            is_written, is_written.shape + (1,) * (buffer.ndim - 2)
        )
        buffer = jnp.where(is_written, step_array[:, t : t + 1], buffer)
      return buffer

    return self.replace(
        keys=_write(self.keys, keys),
        values=_write(self.values, values),
        mask=_write(self.mask, mask),
        position=(
            _write(self.position, position)
            if self.position is not None and position is not None
            else None
        ),
        segment_ids=(
            _write(self.segment_ids, segment_ids)
            if self.segment_ids is not None and segment_ids is not None
            else None
        ),
        cache_index=_wrap(cache_index, step_time),
    )


@struct.dataclass
class _OnlineSoftmaxWeightedSumState:
  """State for an online softmax weighted sum."""

  # TODO(b/394101048): Generalize this to a pytree of parallel weighted sums.
  # [b, q_t, num_query_heads_per_kv_head, num_kv_heads, units_per_head]
  numerator: jax.Array
  # [b, q_t, num_query_heads_per_kv_head, num_kv_heads, 1]
  denominator: jax.Array
  # [b, q_t, num_query_heads_per_kv_head, num_kv_heads, 1]
  max_so_far: jax.Array

  def to_context(self) -> jax.Array:
    return utils.divide_no_nan(self.numerator, self.denominator)


def _online_softmax_weighted_sum_initial_state(
    batch_shape: tuple[int, ...],
    h: int,
    dtype: types.DType,
) -> _OnlineSoftmaxWeightedSumState:
  return _OnlineSoftmaxWeightedSumState(
      numerator=jnp.zeros((*batch_shape, h), dtype),
      denominator=jnp.zeros((*batch_shape, 1), dtype),
      max_so_far=jnp.full(
          (*batch_shape, 1), jnp.array(_INVALID_LOGIT_VALUE, dtype)
      ),
  )


def _online_softmax_weighted_sum_step(
    logits_fn: Callable[[QBundle, KVBundle], tuple[jax.Array, jax.Array]],
    state: _OnlineSoftmaxWeightedSumState,
    query_chunk: QBundle,
    kv_chunk: KVBundle,
    precision: nn.linear.PrecisionLike,
) -> _OnlineSoftmaxWeightedSumState:
  """Computes one step of an online softmax weighted sum."""
  b, q, nq, h = query_chunk.queries.shape
  _, k, nk, _ = kv_chunk.keys.shape

  assert nq % nk == 0
  nqpk = nq // nk

  assert kv_chunk.keys.shape == (b, k, nk, h)
  assert kv_chunk.values.shape == (b, k, nk, h)
  assert state.numerator.shape == (b, q, nqpk, nk, h)
  assert state.denominator.shape == (b, q, nqpk, nk, 1)
  assert state.max_so_far.shape == (b, q, nqpk, nk, 1)

  if k == 0:
    return state

  logits_chunk, any_valid = logits_fn(query_chunk, kv_chunk)
  if logits_chunk.shape != (b, q, nqpk, nk, k):
    raise ValueError(
        f'Expected {logits_chunk.shape=} to be {(b, q, nqpk, nk, k)=} but got'
        f' {logits_chunk.shape=}.'
    )
  if any_valid.ndim != 4:
    raise ValueError(f'Expected {any_valid.shape=} to be {(b, q, nqpk, nk)=}.')

  # Maximum logit for each (batch/head/query) slice.
  chunk_max = logits_chunk.max(axis=-1, keepdims=True)
  assert chunk_max.shape == (b, q, nqpk, nk, 1)

  max_so_far = jnp.maximum(state.max_so_far, chunk_max)
  assert max_so_far.shape == (b, q, nqpk, nk, 1)
  max_so_far = jax.lax.stop_gradient(max_so_far)

  correction = jnp.exp(state.max_so_far - max_so_far)
  assert correction.shape == (b, q, nqpk, nk, 1)

  corrected_weights = jnp.exp(logits_chunk - max_so_far)
  assert corrected_weights.shape == (b, q, nqpk, nk, k)

  # Apply correction to numerator. Broadcast across head dim.
  numerator = state.numerator * correction
  assert numerator.shape == (b, q, nqpk, nk, h)

  # Clear invalid locations in values to make sure corrected_weights does not
  # leak invalid values into the numerator.
  if kv_chunk.mask is not None:
    values = jnp.where(
        kv_chunk.mask[:, :, jnp.newaxis, jnp.newaxis],
        kv_chunk.values,
        0,
    )
  else:
    values = kv_chunk.values

  # Compute weighted values and add them to the numerator.
  numerator += jnp.einsum(
      'BiQNj,BjNH->BiQNH', corrected_weights, values, precision=precision
  )
  assert numerator.shape == (b, q, nqpk, nk, h)

  # Apply correction to denominator.
  denominator = state.denominator * correction
  # Add sum of all weights for keys to the denominator.
  # Invalid locations are zero because e^(-inf - max) = 0.
  denominator += corrected_weights.sum(axis=-1, keepdims=True)
  assert denominator.shape == (b, q, nqpk, nk, 1)

  new_state = _OnlineSoftmaxWeightedSumState(
      numerator=numerator,
      denominator=denominator,
      max_so_far=max_so_far,
  )

  # Don't update state for (b, q, nqpk, nk) slices of state that have no valid
  # keys.
  any_valid = any_valid[:, :, :, :, jnp.newaxis]
  new_state = jax.tree.map(
      lambda a, b: jnp.where(any_valid, a, b), new_state, state
  )

  return new_state


class AttentionMaskFn(Protocol):

  def __call__(
      self, query: QBundle, key: KVBundle
  ) -> jt.Bool[jt.ArrayT, '#b #q #k'] | None:
    ...


@dataclasses.dataclass(frozen=True)
class SegmentMask(dataclass_repr.DataclassReprMixin):
  """Only allow attention within the same segment ID."""

  def __call__(
      self, query: QBundle, key: KVBundle
  ) -> jt.Bool[jt.ArrayT, '#b #q #k'] | None:
    if query.segment_ids is None or key.segment_ids is None:
      raise ValueError(
          'SegmentMask requires segment IDs:'
          f' {query.segment_ids=} {key.segment_ids=}'
      )
    return (
        query.segment_ids[:, :, jnp.newaxis]
        == key.segment_ids[:, jnp.newaxis, :]
    )


@dataclasses.dataclass(frozen=True)
class LocalCausalMask(dataclass_repr.DataclassReprMixin):
  """Only allow attention within a local causal window."""

  # The maximum number of previous timesteps each query can attend to.
  # If zero, no past timesteps are visible.
  # If None, the infinite past is visible.
  max_past_horizon: int | None
  # The maximum number of future timesteps each query can attend to.
  # If zero, no future timesteps are visible.
  # If None, the infinite future is visible.
  max_future_horizon: int | None

  def __post_init__(self):
    if self.max_past_horizon is not None and self.max_past_horizon < 0:
      raise ValueError(f'{self.max_past_horizon=} must be non-negative.')
    if self.max_future_horizon is not None and self.max_future_horizon < 0:
      raise ValueError(f'{self.max_future_horizon=} must be non-negative.')

  def __call__(
      self, query: QBundle, key: KVBundle
  ) -> jt.Bool[jt.ArrayT, '#b #q #k'] | None:

    if self.max_past_horizon is None and self.max_future_horizon is None:
      return None

    if query.position is None or key.position is None:
      raise ValueError(
          'LocalCausalMask requires position:'
          f' {query.position=} {key.position=}'
      )

    distance = (
        query.position[:, :, jnp.newaxis] - key.position[:, jnp.newaxis, :]
    )

    masks = []

    # Positive distance: query is ahead of key by distance timesteps.
    if self.max_past_horizon is not None:
      masks.append(distance <= self.max_past_horizon)

    # Negative distance: query is behind key by distance timesteps.
    if self.max_future_horizon is not None:
      masks.append(distance >= -self.max_future_horizon)

    return functools.reduce(jnp.logical_and, masks)


@dataclasses.dataclass(frozen=True)
class BlockwiseLocalCausalMask(dataclass_repr.DataclassReprMixin):
  """Allow bidirectional attention within blocks of a specified size."""

  # The size of each block.
  block_size: int
  # The number of past blocks the current block can attend to.
  # If None, all past blocks can be attended to.
  max_past_horizon_blocks: int | None
  # The number of future blocks the current block can attend to.
  # If None, all future blocks can be attended to.
  max_future_horizon_blocks: int | None
  # Whether to compute block IDs with a float32 floor instead of an integer
  # floor-divide, for backends that handle integer division poorly. The mask is
  # the same for positions in (-2**22, 2**22).
  float_block_ids: bool = False

  def __post_init__(self):
    if self.block_size <= 0:
      raise ValueError(f'{self.block_size=} must be positive.')
    if (
        self.max_past_horizon_blocks is not None
        and self.max_past_horizon_blocks < 0
    ):
      raise ValueError(f'{self.max_past_horizon_blocks=} must be non-negative.')
    if (
        self.max_future_horizon_blocks is not None
        and self.max_future_horizon_blocks < 0
    ):
      raise ValueError(
          f'{self.max_future_horizon_blocks=} must be non-negative.'
      )

  def __call__(
      self, query: QBundle, key: KVBundle
  ) -> jt.Bool[jt.ArrayT, '#b #q #k'] | None:

    if (
        self.max_past_horizon_blocks is None
        and self.max_future_horizon_blocks is None
    ):
      return None

    if query.position is None or key.position is None:
      raise ValueError(
          'BlockwiseLocalCausalMask requires position:'
          f' {query.position=} {key.position=}'
      )

    if self.float_block_ids:
      # The 0.5 offset keeps float rounding from moving a block's first
      # position below the floor boundary.
      inverse_block_size = 1.0 / float(self.block_size)
      query_blocks_ids = jnp.floor(
          (jnp.asarray(query.position, jnp.float32) + 0.5) * inverse_block_size
      )
      key_blocks_ids = jnp.floor(
          (jnp.asarray(key.position, jnp.float32) + 0.5) * inverse_block_size
      )
    else:
      query_blocks_ids = query.position // self.block_size
      key_blocks_ids = key.position // self.block_size

    distance = (
        query_blocks_ids[:, :, jnp.newaxis] - key_blocks_ids[:, jnp.newaxis, :]
    )

    masks = []

    # Positive distance: query is ahead of key by distance timesteps.
    if self.max_past_horizon_blocks is not None:
      masks.append(distance <= self.max_past_horizon_blocks)

    # Negative distance: query is behind key by distance timesteps.
    if self.max_future_horizon_blocks is not None:
      masks.append(distance >= -self.max_future_horizon_blocks)

    return functools.reduce(jnp.logical_and, masks)


_LOCAL_SLIDING_WINDOW_TILE_SIZE = 128


def _pad_split_and_transpose_for_scan(
    tree: Any,
    *,
    pad_amount: int,
    num_blocks: int,
    block_size: int,
) -> Any:
  """Pads axis 1 of each leaf, splits into blocks, and moves block axis to 0."""
  expected_time = num_blocks * block_size - pad_amount

  def _transform_leaf(v: jax.Array) -> jax.Array:
    if v.shape[1] != expected_time:
      v = jnp.broadcast_to(v, (v.shape[0], expected_time) + v.shape[2:])
    if pad_amount:
      paddings = [(0, 0)] * v.ndim
      paddings[1] = (0, pad_amount)
      v = jnp.pad(v, paddings, mode='constant')
    v = utils.split_dimension(v, axis=1, shape=(num_blocks, block_size))
    return jnp.moveaxis(v, 1, 0)

  return jax.tree.map(_transform_leaf, tree)


def _local_sliding_window_online_softmax_state(
    *,
    queries: QBundle,
    kv_bundle: KVBundle,
    logits_fn: Callable[[QBundle, KVBundle], tuple[jax.Array, jax.Array]],
    local_block_size: int,
    max_past_horizon: int,
    max_future_horizon: int,
    max_block_pairs: int,
    precision: nn.linear.PrecisionLike,
    qk_dtype: types.DType,
    qkv_dtype: types.DType,
) -> _OnlineSoftmaxWeightedSumState:
  """Computes exact O(T * W) blocked sliding-window online softmax state."""
  b, q_time, _, h = queries.queries.shape
  k_time = kv_bundle.keys.shape[1]
  assert k_time == q_time
  nk = kv_bundle.keys.shape[2]
  nqpk = queries.queries.shape[2] // nk
  context_size = local_block_size + max_past_horizon + max_future_horizon
  num_blocks = (q_time + local_block_size - 1) // local_block_size

  def broadcast_batch_and_time(arr: jax.Array, time: int) -> jax.Array:
    target_shape = (b, time) + arr.shape[2:]
    if arr.shape != target_shape:
      return jnp.broadcast_to(arr, target_shape)
    return arr

  @overload
  def block_query(arr: jax.Array, padding_val: float | bool = 0) -> jax.Array:
    ...

  @overload
  def block_query(arr: None, padding_val: float | bool = 0) -> None:
    ...

  def block_query(
      arr: jax.Array | None, padding_val: float | bool = 0
  ) -> jax.Array | None:
    if arr is None:
      return None
    return _convert_to_block(
        broadcast_batch_and_time(arr, q_time),
        block_size=local_block_size,
        padding_val=padding_val,
        axis=1,
    )

  @overload
  def extract_kv(arr: jax.Array, padding_val: float | bool = 0) -> jax.Array:
    ...

  @overload
  def extract_kv(arr: None, padding_val: float | bool = 0) -> None:
    ...

  def extract_kv(
      arr: jax.Array | None, padding_val: float | bool = 0
  ) -> jax.Array | None:
    if arr is None:
      return None
    return _extract_block_context(
        broadcast_batch_and_time(arr, k_time),
        block_size=local_block_size,
        left_context=max_past_horizon,
        right_context=max_future_horizon,
        padding_val=padding_val,
        axis=1,
    )

  raw_k_mask = (
      kv_bundle.mask
      if kv_bundle.mask is not None
      else jnp.ones((b, k_time), dtype=jnp.bool_)
  )
  q_blocks = QBundle(
      queries=block_query(queries.queries),
      segment_ids=block_query(queries.segment_ids, padding_val=0),
      position=block_query(queries.position, padding_val=0),
      mask=block_query(queries.mask, padding_val=False),
  )
  kv_blocks = KVBundle(
      keys=extract_kv(kv_bundle.keys.astype(qk_dtype)),
      values=extract_kv(kv_bundle.values.astype(qkv_dtype)),
      segment_ids=extract_kv(kv_bundle.segment_ids, padding_val=0),
      position=extract_kv(kv_bundle.position, padding_val=0),
      mask=extract_kv(raw_k_mask, padding_val=False),
  )

  def eval_single_block(
      q_blk: QBundle, kv_blk: KVBundle
  ) -> _OnlineSoftmaxWeightedSumState:
    init_state = _online_softmax_weighted_sum_initial_state(
        (b, local_block_size, nqpk, nk), h, jnp.float32
    )
    return _online_softmax_weighted_sum_step(
        logits_fn, init_state, q_blk, kv_blk, precision=precision
    )

  def eval_block_group(
      inputs: tuple[QBundle, KVBundle],
  ) -> _OnlineSoftmaxWeightedSumState:
    q_group, kv_group = inputs
    return jax.vmap(eval_single_block, in_axes=1, out_axes=1)(q_group, kv_group)

  pairs_per_block = local_block_size * context_size
  u_chunk = max(1, max_block_pairs // pairs_per_block)
  all_inputs = (q_blocks, kv_blocks)

  if u_chunk >= num_blocks:
    block_state = jax.checkpoint(eval_block_group, prevent_cse=False)(
        all_inputs
    )
  else:
    num_u_chunks = (num_blocks + u_chunk - 1) // u_chunk
    u_pad = num_u_chunks * u_chunk - num_blocks
    chunked_inputs = _pad_split_and_transpose_for_scan(
        all_inputs,
        pad_amount=u_pad,
        num_blocks=num_u_chunks,
        block_size=u_chunk,
    )

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def scan_body(carry, step_inputs):
      del carry
      return (), eval_block_group(step_inputs)

    _, scanned_state = jax.lax.scan(
        scan_body, (), chunked_inputs, length=num_u_chunks
    )

    def unchunk_u(arr):
      arr = jnp.moveaxis(arr, 0, 1)
      arr = arr.reshape((arr.shape[0], num_u_chunks * u_chunk) + arr.shape[3:])
      return arr[:, :num_blocks]

    block_state = jax.tree.map(unchunk_u, scanned_state)

  padded_time = num_blocks * local_block_size
  return _OnlineSoftmaxWeightedSumState(
      numerator=block_state.numerator.reshape((b, padded_time, nqpk, nk, h))[
          :, :q_time
      ],
      denominator=block_state.denominator.reshape(
          (b, padded_time, nqpk, nk, 1)
      )[:, :q_time],
      max_so_far=block_state.max_so_far.reshape((b, padded_time, nqpk, nk, 1))[
          :, :q_time
      ],
  )


@jt.typed
def multi_key_value_dot_product_flash_attention(
    *,
    queries: QBundle,
    query_block_size: int | None,
    kv_bundles: TypingSequence[KVBundle],
    kv_block_sizes: int | None | TypingSequence[int | None],
    attention_mask_fns: (
        TypingSequence[AttentionMaskFn]
        | TypingSequence[TypingSequence[AttentionMaskFn]]
    ),
    attention_logits_soft_cap: float | None,
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
    query_scale: float | jt.ScalarFloat | None,
    precision: nn.linear.PrecisionLike,
    compute_dtype: Any | types.DType | None,
    experimental_accumulate_logits_in_float32: bool = False,
    local_self_attention_window: tuple[int, int] | None = None,
) -> jt.Float[jt.ArrayT, 'b q nq h']:
  """Computes "multi key-value" dot product flash attention with queries.

  This is equivalent to _dot_product_attention but allows providing the keys and
  values to attend over as a list of multiple arrays, each key/value group
  having its own mask, positions, and segment IDs.

  Unlike _dot_product_attention, this routine uses an online softmax weighted
  sum to compute attention context vectors, which reduces peak memory usage and
  may result in faster execution times at the expense of reduced numerical
  stability due to computing the softmax online (logit outliers in each block
  can cause underflow or overflow in the accumulators).

  Args:
    queries: A [batch, query_time, num_query_heads, units_per_head] tensor of
      queries.
    query_block_size: The block size to use when splitting up the query time
      axis. If None, no query block splitting is performed.
    kv_bundles: A sequence of KVBundle objects containing keys and values to
      attend to, as well as their associated arrays (segment IDs, positions,
      mask). Key/values are shapes [batch, kv_time, num_kv_heads,
      units_per_head]. If num_kv_heads != num_query_heads, the grouped query
      attention (GQA) attention algorithm is used.
    kv_block_sizes: The block sizes to use when splitting up the key/value time
      axis. If a single int is provided, it is used for all key/value groups. If
      None is provided, no key/value block splitting is performed.
    attention_mask_fns: Either a sequence of mask functions applied to every
      key/value bundle, or a per-bundle sequence of mask-function sequences (one
      per entry in kv_bundles). Each mask function takes a query and key bundle
      and returns a boolean mask array broadcastable to [batch, query_time,
      kv_time] or None.
    attention_logits_soft_cap: If non-zero, a soft cap applied to attention
      logits to prevent outliers from dominating the softmax. Empirically, 50.0
      works well across a variety of tasks. Implemented as tanh(logits / cap) *
      cap.
    per_dim_scale: A [units_per_head] query scale factor for all query heads.
      Assuming per_dim_scale is zeros at initialization (or if not specified),
      the scaling applied to each head is query_scale.
    query_scale: A float query scale factor for all query heads. If None,
      queries are scaled by 1/sqrt(units_per_head).
    precision: Precision config for einsums.
    compute_dtype: The dtype to use for logit calculations and outputs. All
      online softmax weighted sum state operations are performed in float32
      regardless of this value for numerical stability.
    experimental_accumulate_logits_in_float32: If True, accumulate attention
      logits in float32 for improved numerical stability.
    local_self_attention_window: Optional `(max_past_horizon,
      max_future_horizon)` tuple with non-negative physical index horizons
      indicating that `kv_bundles[0]` is a frame-synchronous (`k_time ==
      q_time`) bundle whose `attention_mask_fns` mask out all keys outside
      physical offsets `[query_idx - max_past_horizon, query_idx +
      max_future_horizon]`. When the blocked local context window is shorter
      than `q_time`, `kv_bundles[0]` is evaluated in `O(q_time * window)` time
      by applying its `attention_mask_fns` to extracted local context blocks
      instead of `O(q_time^2)` block scanning.

  Returns:
    context_vectors: A [batch_size, query_time, num_query_heads, units_per_head]
      array of context vectors for the queries.
  """
  b, q_time, nq, h = queries.queries.shape

  if not kv_bundles:
    raise ValueError('kv_buffers must be non-empty.')

  nks = {kv_buffer.keys.shape[2] for kv_buffer in kv_bundles}
  if len(nks) != 1:
    raise ValueError(
        f'Expected all key bundles to have the same number of heads, got: {nks}'
    )
  nk = nks.pop()

  if nq % nk != 0:
    raise ValueError(f'Expected {nq=} % {nk=} to be zero.')
  nqpk = nq // nk

  q_dtype = utils.get_promoted_dtype(queries.queries.dtype, dtype=compute_dtype)
  qk_dtype = utils.get_promoted_dtype(
      q_dtype,
      *(k.keys.dtype for k in kv_bundles),
      dtype=compute_dtype,
  )
  qkv_dtype = utils.get_promoted_dtype(
      qk_dtype, *(k.values.dtype for k in kv_bundles), dtype=compute_dtype
  )
  def scale_queries(
      q: jax.Array,
      per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
      query_scale: float | jt.ScalarFloat | None,
  ) -> jax.Array:
    return _scale_query(q.astype(q_dtype), per_dim_scale, query_scale).astype(
        qk_dtype
    )

  if isinstance(kv_block_sizes, int) or kv_block_sizes is None:
    kv_block_sizes = [kv_block_sizes] * len(kv_bundles)
  elif len(kv_block_sizes) != len(kv_bundles):
    raise ValueError(
        f'Expected {len(kv_bundles)=}, key_blocks, got: {kv_block_sizes}'
    )

  if not attention_mask_fns:
    per_kv_attention_mask_fns: TypingSequence[
        TypingSequence[AttentionMaskFn]
    ] = ((),) * len(kv_bundles)
  elif callable(attention_mask_fns[0]):
    per_kv_attention_mask_fns = (
        cast(TypingSequence[AttentionMaskFn], attention_mask_fns),
    ) * len(kv_bundles)
  else:
    if len(attention_mask_fns) != len(kv_bundles):
      raise ValueError(
          f'Expected {len(kv_bundles)=} attention_mask_fns, got:'
          f' {len(attention_mask_fns)}'
      )
    per_kv_attention_mask_fns = cast(
        TypingSequence[TypingSequence[AttentionMaskFn]], attention_mask_fns
    )

  logit_element_type = (
      jnp.float32 if experimental_accumulate_logits_in_float32 else None
  )

  def compute_logits_and_mask(
      query: QBundle,
      key: KVBundle,
      *,
      kv_mask_fns: TypingSequence[AttentionMaskFn],
  ) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    num_query_heads = query.queries.shape[2]
    num_key_heads = key.keys.shape[2]
    assert num_query_heads % num_key_heads == 0
    query_heads_per_kv_head = num_query_heads // num_key_heads

    query_grouped = utils.split_dimension(
        query.queries, axis=2, shape=(query_heads_per_kv_head, num_key_heads)
    )
    logits = jnp.einsum(
        'biqnh,bjnh->biqnj',
        query_grouped,
        key.keys,
        precision=precision,
        preferred_element_type=logit_element_type,
    )

    masks = []
    if key.mask is not None:
      masks.append(key.mask[:, jnp.newaxis, :])
    for mask_fn in kv_mask_fns:
      mask = mask_fn(query, key)
      if mask is not None:
        masks.append(mask)

    if masks:
      valid_mask = functools.reduce(jnp.logical_and, masks)[
          :, :, jnp.newaxis, jnp.newaxis, :
      ]
    else:
      valid_mask = None

    return query_grouped, logits, valid_mask

  def logits_fn(
      query: QBundle,
      key: KVBundle,
      *,
      kv_mask_fns: TypingSequence[AttentionMaskFn],
  ) -> tuple[jax.Array, jax.Array]:
    _, logits, valid_mask = compute_logits_and_mask(
        query, key, kv_mask_fns=kv_mask_fns
    )
    logits = logits.astype(jnp.float32)

    # Cap attention logits before masking.
    if attention_logits_soft_cap:
      logits = _soft_cap_attention_logits(logits, attention_logits_soft_cap)

    if valid_mask is not None:
      logits = jnp.where(valid_mask, logits, _INVALID_LOGIT_VALUE)
      any_valid = jnp.any(valid_mask, axis=-1)
    else:
      any_valid = jnp.ones((1, 1, 1, 1), jnp.bool_)

    return logits, any_valid

  local_initial_state: _OnlineSoftmaxWeightedSumState | None = None
  if local_self_attention_window is not None:
    max_past_horizon, max_future_horizon = local_self_attention_window
    if max_past_horizon < 0 or max_future_horizon < 0:
      raise ValueError(
          'local_self_attention_window horizons must be non-negative, got:'
          f' {local_self_attention_window}'
      )
    first_kv = kv_bundles[0]
    k_time = first_kv.keys.shape[1]
    if k_time != q_time:
      raise ValueError(
          'local_self_attention_window requires kv_bundles[0] length'
          f' ({k_time}) to match query length ({q_time}).'
      )
    first_mask_fns = per_kv_attention_mask_fns[0]
    if not first_mask_fns:
      raise ValueError(
          'local_self_attention_window requires at least one attention_mask_fn'
          ' for kv_bundles[0].'
      )
    tile = _LOCAL_SLIDING_WINDOW_TILE_SIZE
    window_span = max_past_horizon + max_future_horizon
    # Round window_span up to a positive multiple of tile (max(1, ...) handles
    # window_span == 0 when both past and future horizons are 0).
    # TODO(b/582964876): Sub-tile or fall back to the flash-attention scan when
    # local_block_size * context_size exceeds eff_q_block * eff_k_block so
    # large local windows respect the configured logit-tile memory budget.
    local_block_size = max(1, (window_span + tile - 1) // tile) * tile
    # Each local_block_size query tile attends to its own local_block_size keys
    # plus max_past_horizon preceding keys and max_future_horizon following
    # keys, giving local_block_size + window_span keys per tile. Only use the
    # blocked local path when this context slice is strictly smaller than the
    # full sequence length q_time.
    context_size = local_block_size + window_span
    if q_time > 0 and context_size < q_time:
      eff_q_block = (
          q_time if query_block_size is None else min(q_time, query_block_size)
      )
      first_key_block = kv_block_sizes[0]
      eff_k_block = (
          k_time if first_key_block is None else min(k_time, first_key_block)
      )
      scaled_queries = dataclasses.replace(
          queries,
          queries=scale_queries(queries.queries, per_dim_scale, query_scale),
      )
      local_initial_state = _local_sliding_window_online_softmax_state(
          queries=scaled_queries,
          kv_bundle=first_kv,
          logits_fn=functools.partial(logits_fn, kv_mask_fns=first_mask_fns),
          local_block_size=local_block_size,
          max_past_horizon=max_past_horizon,
          max_future_horizon=max_future_horizon,
          # Cap the number of simultaneously materialized (query, key) logit
          # pairs across parallel vmap'd local tiles to match the per-step
          # (eff_q_block, eff_k_block) logit tile memory budget configured for
          # the standard flash-attention scan.
          max_block_pairs=eff_q_block * eff_k_block,
          precision=precision,
          qk_dtype=qk_dtype,
          qkv_dtype=qkv_dtype,
      )
      if len(kv_bundles) == 1:
        return (
            local_initial_state.to_context()
            .astype(qkv_dtype)
            .reshape((b, q_time, nq, h))
        )
      kv_bundles = kv_bundles[1:]
      kv_block_sizes = kv_block_sizes[1:]
      per_kv_attention_mask_fns = per_kv_attention_mask_fns[1:]

  kv_block_sizes = tuple(kv_block_sizes)
  kv_bundles = tuple(
      dataclasses.replace(
          kv_buffer,
          keys=kv_buffer.keys.astype(qk_dtype),
          values=kv_buffer.values.astype(qkv_dtype),
      )
      for kv_buffer in kv_bundles
  )

  def transpose_for_scan(v):
    return jnp.moveaxis(v, 1, 0)

  def prepare_kv_scan_input(
      kv_buffer: KVBundle,
      *,
      k_time: int,
      k_pad: int,
      num_k_blocks: int,
      key_block_size: int,
  ) -> KVBundle:
    # When k_time is not divisible by key_block_size (k_pad > 0),
    # _pad_split_and_transpose_for_scan right-pads keys, values, positions, and
    # segment IDs in the final block with zeros. If kv_buffer.mask is None,
    # materialize an all-True [1, k_time] mask before padding so those k_pad
    # padded frames get False mask entries instead of attending as unmasked
    # zero-key tokens with logit 0 (exp(0) = 1).
    if k_pad > 0 and kv_buffer.mask is None:
      kv_buffer = dataclasses.replace(
          kv_buffer, mask=jnp.ones((1, k_time), dtype=jnp.bool_)
      )
    return _pad_split_and_transpose_for_scan(
        kv_buffer,
        pad_amount=k_pad,
        num_blocks=num_k_blocks,
        block_size=key_block_size,
    )

  if query_block_size is None:
    num_q_blocks = 1
    q_pad = 0
  else:
    num_q_blocks = (q_time + query_block_size - 1) // query_block_size
    q_pad = num_q_blocks * query_block_size - q_time
  use_query_scan = query_block_size is not None and num_q_blocks > 1

  def _flash_scan_impl(
      q_bundle: QBundle,
      kv_bundles: tuple[KVBundle, ...],
      per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
      query_scale: float | jt.ScalarFloat | None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    b, q_time, _, head_dim = q_bundle.queries.shape
    if q_time == 0:
      o_empty = jnp.zeros((b, 0, nqpk, nk, head_dim), dtype=jnp.float32)
      l_empty = jnp.zeros((b, 0, nqpk, nk, 1), dtype=jnp.float32)
      valid_empty = jnp.zeros((b, 0, nqpk, nk, 1), dtype=jnp.bool_)
      return o_empty, l_empty, valid_empty

    q_bundle = dataclasses.replace(
        q_bundle,
        queries=scale_queries(q_bundle.queries, per_dim_scale, query_scale),
    )

    if use_query_scan:
      assert query_block_size is not None
      q_scan_input = _pad_split_and_transpose_for_scan(
          q_bundle,
          pad_amount=q_pad,
          num_blocks=num_q_blocks,
          block_size=query_block_size,
      )
      state_batch_shape: tuple[int, ...] = (
          num_q_blocks,
          b,
          query_block_size,
          nqpk,
          nk,
      )
    else:
      q_scan_input = q_bundle
      state_batch_shape = (b, q_time, nqpk, nk)

    state = _online_softmax_weighted_sum_initial_state(
        state_batch_shape, head_dim, jnp.float32
    )

    for kv_buffer, key_block_size, kv_mask_fns in zip(
        kv_bundles,
        kv_block_sizes,
        per_kv_attention_mask_fns,
        strict=True,
    ):
      k_time = kv_buffer.keys.shape[1]
      if k_time == 0:
        continue
      kv_logits_fn = functools.partial(logits_fn, kv_mask_fns=kv_mask_fns)

      if key_block_size is None:
        num_k_blocks = 1
      else:
        num_k_blocks = (k_time + key_block_size - 1) // key_block_size

      use_key_scan = key_block_size is not None and num_k_blocks > 1
      if use_key_scan:
        assert key_block_size is not None
        k_pad = num_k_blocks * key_block_size - k_time
        kv_buffer = prepare_kv_scan_input(
            kv_buffer,
            k_time=k_time,
            k_pad=k_pad,
            num_k_blocks=num_k_blocks,
            key_block_size=key_block_size,
        )

      def q_body(
          carry,
          slice_bundle: tuple[_OnlineSoftmaxWeightedSumState, QBundle],
          *,
          kv_logits_fn=kv_logits_fn,
          use_key_scan: bool = use_key_scan,
          kv_buffer: KVBundle = kv_buffer,
          num_k_blocks: int = num_k_blocks,
      ):
        del carry
        state_slice, q_slice = slice_bundle

        def kv_scan_fn(
            cur_state: _OnlineSoftmaxWeightedSumState, kv_slice: KVBundle
        ):
          cur_state = _online_softmax_weighted_sum_step(
              kv_logits_fn, cur_state, q_slice, kv_slice, precision=precision
          )
          return cur_state, ()

        if use_key_scan:
          state_slice, _ = jax.lax.scan(
              kv_scan_fn, state_slice, kv_buffer, length=num_k_blocks
          )
        else:
          state_slice, _ = kv_scan_fn(state_slice, kv_buffer)

        return (), state_slice

      if use_query_scan:
        _, state = jax.lax.scan(
            q_body, (), (state, q_scan_input), length=num_q_blocks
        )
      else:
        _, state = q_body((), (state, q_scan_input))

    if use_query_scan:
      assert query_block_size is not None
      padded_q = num_q_blocks * query_block_size
      unblocked_numerator = transpose_for_scan(state.numerator).reshape(
          (b, padded_q, nqpk, nk, head_dim)
      )[:, :q_time]
      unblocked_denominator = transpose_for_scan(state.denominator).reshape(
          (b, padded_q, nqpk, nk, 1)
      )[:, :q_time]
      unblocked_max_so_far = transpose_for_scan(state.max_so_far).reshape(
          (b, padded_q, nqpk, nk, 1)
      )[:, :q_time]
      state = _OnlineSoftmaxWeightedSumState(
          numerator=unblocked_numerator,
          denominator=unblocked_denominator,
          max_so_far=unblocked_max_so_far,
      )

    o = state.to_context()
    # Compute the joint log-sum-exp L_i = log(sum_{j in valid(i)} exp(logits))
    # over all valid keys across kv_bundles from the online-softmax accumulators
    # max_so_far = m_i and denominator = sum_{j in valid(i)} exp(logits - m_i),
    # since m_i + log(sum_j exp(logits - m_i)) = log(sum_j exp(logits)). Query
    # rows with zero valid keys (denominator == 0) record has_valid == False and
    # 0.0 in l to avoid -inf in saved residuals.
    has_valid = state.denominator > 0
    safe_denom = jnp.where(has_valid, state.denominator, 1.0)
    l = jnp.where(
        has_valid,
        state.max_so_far + jnp.log(safe_denom),
        0.0,
    )
    return o, l, has_valid

  @jax.custom_vjp
  def _flash_scan(
      q_bundle: QBundle,
      kv_bundles: tuple[KVBundle, ...],
      per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
      query_scale: float | jt.ScalarFloat | None,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _flash_scan_impl(q_bundle, kv_bundles, per_dim_scale, query_scale)

  def _flash_scan_fwd(
      q_bundle: QBundle,
      kv_bundles: tuple[KVBundle, ...],
      per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
      query_scale: float | jt.ScalarFloat | None,
  ):
    o, l, has_valid = _flash_scan_impl(
        q_bundle, kv_bundles, per_dim_scale, query_scale
    )
    # Forwarded primal inputs (q_bundle, kv_bundles, per_dim_scale, query_scale)
    # are deduplicated by JAX's custom_vjp, so only (o, l, has_valid) are newly
    # saved as residuals, independent of the number of key/value blocks.
    return (o, l, has_valid), (
        q_bundle,
        kv_bundles,
        per_dim_scale,
        query_scale,
        o,
        l,
        has_valid,
    )

  def _flash_scan_bwd(residuals, cotangents):
    (
        q_bundle,
        kv_bundles,
        per_dim_scale,
        query_scale,
        o,
        l,
        has_valid,
    ) = residuals
    do, dl, _ = cotangents
    b, q_time, num_q_heads, head_dim = q_bundle.queries.shape
    if q_time == 0:
      _, empty_scale_vjp = jax.vjp(
          scale_queries, q_bundle.queries, per_dim_scale, query_scale
      )
      dq_queries, d_per_dim_scale, d_query_scale = empty_scale_vjp(
          jnp.zeros_like(q_bundle.queries, dtype=qk_dtype)
      )
      dq_empty = QBundle(
          queries=dq_queries,
          segment_ids=None,
          position=None,
          mask=None,
      )
      dkv_empty = tuple(
          KVBundle(
              keys=jnp.zeros_like(kv.keys),
              values=jnp.zeros_like(kv.values),
              segment_ids=None,
              position=None,
              mask=None,
          )
          for kv in kv_bundles
      )
      return (dq_empty, dkv_empty, d_per_dim_scale, d_query_scale)

    head_has_valid = has_valid.reshape((b, q_time, num_q_heads, 1))
    q_clean = jnp.where(head_has_valid, q_bundle.queries, 0)
    q_scaled, scale_queries_vjp = jax.vjp(
        scale_queries, q_clean, per_dim_scale, query_scale
    )
    q_bundle = dataclasses.replace(q_bundle, queries=q_scaled)

    # Zero invalid or fully-masked query rows before contracting do * o so NaN
    # values at padded Sequence positions cannot poison d or dv via 0 * NaN.
    do = jnp.where(has_valid, do, 0.0)
    dl = jnp.where(has_valid, dl, 0.0)
    safe_o = jnp.where(has_valid, o, 0.0)

    # Precompute the per-query softmax Jacobian contraction term D_i:
    # For O_i = sum_j P_ij V_j and L_i = log(sum_j exp(capped_logits_ij)) with
    # upstream cotangents dO_i and dL_i (dL_i is non-zero when merging with
    # local_initial_state below):
    #   d(capped_logits_ij) = P_ij * (dP_ij - sum_k P_ik dP_ik) + P_ij * dL_i
    # where dP_ij = dO_i . V_j, so sum_k P_ik dP_ik = dO_i . (sum_k P_ik V_k)
    # = dO_i . O_i. Setting D_i = (dO_i . O_i) - dL_i yields
    # d(capped_logits_ij) = P_ij * (dP_ij - D_i) without a second pass over
    # keys.
    d = jnp.sum(do * safe_o, axis=-1, keepdims=True) - dl

    if use_query_scan:
      assert query_block_size is not None
      (
          q_blocked,
          do_blocked,
          l_blocked,
          d_blocked,
          valid_blocked,
      ) = _pad_split_and_transpose_for_scan(
          (q_bundle, do, l, d, has_valid),
          pad_amount=q_pad,
          num_blocks=num_q_blocks,
          block_size=query_block_size,
      )
      dq_acc = jnp.zeros(
          (num_q_blocks, b, query_block_size, nqpk, nk, head_dim),
          dtype=jnp.float32,
      )
    else:
      q_blocked = q_bundle
      do_blocked = do
      l_blocked = l
      d_blocked = d
      valid_blocked = has_valid
      dq_acc = jnp.zeros((b, q_time, nqpk, nk, head_dim), dtype=jnp.float32)

    def bwd_tile(
        q_slice: QBundle,
        do_slice: jax.Array,
        l_slice: jax.Array,
        d_slice: jax.Array,
        valid_slice: jax.Array,
        kv_slice: KVBundle,
        kv_mask_fns: TypingSequence[AttentionMaskFn],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      """Computes float32 (dq, dk, dv) gradients for one (q, kv) tile."""
      q_time = q_slice.queries.shape[1]
      k_time = kv_slice.keys.shape[1]
      q_grouped, logits, valid_mask = compute_logits_and_mask(
          q_slice, kv_slice, kv_mask_fns=kv_mask_fns
      )
      logits_original_dtype = logits.dtype
      logits = logits.astype(jnp.float32)

      active_mask = (
          valid_slice if valid_mask is None else (valid_mask & valid_slice)
      )
      logits = jnp.where(active_mask, logits, 0.0)
      if attention_logits_soft_cap:
        capped_logits, tanh_logits = _soft_cap_attention_logits(
            logits, attention_logits_soft_cap, return_tanh=True
        )
      else:
        capped_logits = logits
        tanh_logits = None

      # Reconstruct exact softmax weights P_ij = exp(S_ij) / sum_k exp(S_ik)
      # = exp(S_ij - L_i) directly from the saved joint log-sum-exp L_i without
      # storing O(Q * K) forward probabilities or re-accumulating the softmax
      # denominator across key blocks.
      safe_exp_arg = jnp.where(active_mask, capped_logits - l_slice, 0.0)
      p_ij = jnp.where(active_mask, jnp.exp(safe_exp_arg), 0.0)
      assert p_ij.shape == (b, q_time, nqpk, nk, k_time)

      q_masked = jnp.where(valid_slice, q_grouped, 0)
      if kv_slice.mask is not None:
        kv_mask = kv_slice.mask[:, :, jnp.newaxis, jnp.newaxis]
        k_masked = jnp.where(kv_mask, kv_slice.keys, 0)
        v_masked = jnp.where(kv_mask, kv_slice.values, 0)
      else:
        kv_mask = None
        k_masked = kv_slice.keys
        v_masked = kv_slice.values
      # Upcast values to float32 to match the forward pass, which implicitly
      # upcasts values in the einsum between float32 corrected_weights and
      # values.
      v_masked = v_masked.astype(jnp.float32)

      dv_tile = jnp.einsum(
          'biqnj,biqnh->bjnh', p_ij, do_slice, precision=precision
      )
      if kv_mask is not None:
        dv_tile = jnp.where(kv_mask, dv_tile, 0.0)

      # Backpropagate through O_i = sum_j P_ij V_j and
      # P_ij = softmax_j(capped_logits):
      #   dP_ij = dO_i . V_j
      #   d(capped_logits)_ij = P_ij * (dP_ij - D_i),  D_i = (dO_i . O_i) - dL_i
      # When soft-capping capped_logits = cap * tanh(logits / cap) is active,
      # apply the chain rule d(capped_logits)/d(logits)
      # = cap * (1 - tanh^2(logits / cap)) / cap = 1 - tanh_logits^2.
      dp_ij = jnp.einsum(
          'biqnh,bjnh->biqnj', do_slice, v_masked, precision=precision
      )
      dlogits = jnp.where(active_mask, p_ij * (dp_ij - d_slice), 0.0)
      if tanh_logits is not None:
        dlogits = dlogits * (1.0 - tanh_logits * tanh_logits)

      # Match JAX's autodiff dtype rules for the forward logits path
      # (einsum(..., preferred_element_type=logit_element_type).astype(fp32))
      # while preserving float32 cross-block accumulation:
      # 1. Backpropagating through .astype(jnp.float32) casts dlogits back to
      #    logits_original_dtype: qk_dtype (e.g. bfloat16) when
      #    experimental_accumulate_logits_in_float32 is False so the backward
      #    einsums execute with qk_dtype x qk_dtype operands on the MXU, or
      #    float32 when True so they execute as float32 x qk_dtype (matching
      #    JAX's dot_general transpose rule).
      # 2. Unlike unblocked attention where a single dot_general reduces over
      #    the full sequence in the MXU's float32 accumulator before rounding
      #    once to qk_dtype, Flash Attention splits that reduction across
      #    key/query blocks. Setting preferred_element_type=jnp.float32 outputs
      #    each tile's float32 accumulator without per-block rounding to
      #    qk_dtype; dq_acc and dk_acc then accumulate across blocks in float32
      #    and cast once to qk_dtype when finished.
      dlogits = dlogits.astype(logits_original_dtype)
      dq_tile = jnp.einsum(
          'biqnj,bjnh->biqnh',
          dlogits,
          k_masked,
          precision=precision,
          preferred_element_type=jnp.float32,
      )
      dq_tile = jnp.where(valid_slice, dq_tile, 0.0)
      dk_tile = jnp.einsum(
          'biqnj,biqnh->bjnh',
          dlogits,
          q_masked,
          precision=precision,
          preferred_element_type=jnp.float32,
      )
      if kv_mask is not None:
        dk_tile = jnp.where(kv_mask, dk_tile, 0.0)
      return dq_tile, dk_tile, dv_tile

    dkv_results = []
    for kv_buffer, key_block_size, kv_mask_fns in zip(
        kv_bundles,
        kv_block_sizes,
        per_kv_attention_mask_fns,
        strict=True,
    ):
      k_time = kv_buffer.keys.shape[1]
      if k_time == 0:
        dkv_results.append(
            KVBundle(
                keys=jnp.zeros_like(kv_buffer.keys),
                values=jnp.zeros_like(kv_buffer.values),
                segment_ids=None,
                position=None,
                mask=None,
            )
        )
        continue

      if key_block_size is None:
        num_k_blocks = 1
      else:
        num_k_blocks = (k_time + key_block_size - 1) // key_block_size
      use_key_scan = key_block_size is not None and num_k_blocks > 1
      k_pad = (
          num_k_blocks * key_block_size - k_time
          if use_key_scan and key_block_size is not None
          else 0
      )

      kv_scan_input = kv_buffer
      if use_key_scan:
        assert key_block_size is not None
        kv_scan_input = prepare_kv_scan_input(
            kv_scan_input,
            k_time=k_time,
            k_pad=k_pad,
            num_k_blocks=num_k_blocks,
            key_block_size=key_block_size,
        )

      def process_kv_block(
          dq_carry: jax.Array,
          kv_slice: KVBundle,
          *,
          kv_mask_fns: TypingSequence[AttentionMaskFn] = kv_mask_fns,
      ):
        k_slice_time = kv_slice.keys.shape[1]
        dk_acc = jnp.zeros((b, k_slice_time, nk, head_dim), dtype=jnp.float32)
        dv_acc = jnp.zeros((b, k_slice_time, nk, head_dim), dtype=jnp.float32)

        if use_query_scan:

          def q_bwd_step(dkv_carry, q_inputs):
            dk_carry, dv_carry = dkv_carry
            (
                q_slice,
                do_slice,
                l_slice,
                d_slice,
                valid_slice,
                dq_slice,
            ) = q_inputs
            dq_tile, dk_tile, dv_tile = bwd_tile(
                q_slice,
                do_slice,
                l_slice,
                d_slice,
                valid_slice,
                kv_slice,
                kv_mask_fns,
            )
            return (dk_carry + dk_tile, dv_carry + dv_tile), dq_slice + dq_tile

          (dk_acc, dv_acc), dq_carry = jax.lax.scan(
              q_bwd_step,
              (dk_acc, dv_acc),
              (
                  q_blocked,
                  do_blocked,
                  l_blocked,
                  d_blocked,
                  valid_blocked,
                  dq_carry,
              ),
              length=num_q_blocks,
          )
        else:
          dq_tile, dk_acc, dv_acc = bwd_tile(
              q_blocked,
              do_blocked,
              l_blocked,
              d_blocked,
              valid_blocked,
              kv_slice,
              kv_mask_fns,
          )
          dq_carry = dq_carry + dq_tile

        # Downcast per-key-block accumulators before returning from the
        # key-block scan so the stacked scan outputs and subsequent
        # transpose/reshape/slice operate in qk_dtype/qkv_dtype rather than
        # materializing and reshaping full-sequence float32 buffers.
        return dq_carry, (dk_acc.astype(qk_dtype), dv_acc.astype(qkv_dtype))

      if use_key_scan:
        assert key_block_size is not None
        dq_acc, (dk_blocks, dv_blocks) = jax.lax.scan(
            process_kv_block, dq_acc, kv_scan_input, length=num_k_blocks
        )
        padded_k = num_k_blocks * key_block_size
        dk = transpose_for_scan(dk_blocks).reshape((b, padded_k, nk, head_dim))[
            :, :k_time
        ]
        dv = transpose_for_scan(dv_blocks).reshape((b, padded_k, nk, head_dim))[
            :, :k_time
        ]
      else:
        dq_acc, (dk, dv) = process_kv_block(dq_acc, kv_scan_input)

      dkv_results.append(
          KVBundle(
              keys=dk,
              values=dv,
              segment_ids=None,
              position=None,
              mask=None,
          )
      )

    if use_query_scan:
      assert query_block_size is not None
      dq = transpose_for_scan(dq_acc).reshape(
          (b, num_q_blocks * query_block_size, num_q_heads, head_dim)
      )[:, :q_time]
    else:
      dq = dq_acc.reshape((b, q_time, num_q_heads, head_dim))

    dq_queries, d_per_dim_scale, d_query_scale = scale_queries_vjp(
        dq.astype(qk_dtype)
    )
    dq_queries = jnp.where(head_has_valid, dq_queries, 0)
    dq_bundle = QBundle(
        queries=dq_queries,
        segment_ids=None,
        position=None,
        mask=None,
    )
    return (dq_bundle, tuple(dkv_results), d_per_dim_scale, d_query_scale)

  _flash_scan.defvjp(_flash_scan_fwd, _flash_scan_bwd)

  o_scan, l_scan, valid_scan = _flash_scan(
      queries, kv_bundles, per_dim_scale, query_scale
  )

  if local_initial_state is not None:
    # Combine the O(T * W) local sliding-window context over kv_bundles[0]
    # (local_initial_state) with the custom-VJP flash-scan context over
    # kv_bundles[1:] (o_scan, l_scan, valid_scan) via log-sum-exp rescaling:
    #   m = max(l_local, l_scan)
    #   w_local = exp(l_local - m),  w_scan = exp(l_scan - m)
    #   c = (w_local * o_local + w_scan * o_scan) / (w_local + w_scan)
    # Since w_local / w_scan equals the ratio of unnormalized partition sums
    # sum_{j in kv_0} exp(logits) / sum_{j in kv_1..} exp(logits), this recovers
    # the exact joint softmax context while allowing standard JAX autodiff to
    # backpropagate (do_scan, dl_scan) into _flash_scan_bwd and back through
    # local_initial_state independently.
    valid_local = local_initial_state.denominator > 0
    safe_local_denom = jnp.where(
        valid_local, local_initial_state.denominator, 1.0
    )
    l_local = jnp.where(
        valid_local,
        local_initial_state.max_so_far + jnp.log(safe_local_denom),
        0.0,
    )
    o_local = jnp.where(valid_local, local_initial_state.to_context(), 0.0)
    o_scan = jnp.where(valid_scan, o_scan, 0.0)
    max_l = jax.lax.stop_gradient(
        jnp.where(
            valid_local & valid_scan,
            jnp.maximum(l_local, l_scan),
            jnp.where(valid_local, l_local, l_scan),
        )
    )
    w_local = jnp.where(
        valid_local,
        jnp.exp(jnp.where(valid_local, l_local - max_l, 0.0)),
        0.0,
    )
    w_scan = jnp.where(
        valid_scan,
        jnp.exp(jnp.where(valid_scan, l_scan - max_l, 0.0)),
        0.0,
    )
    c = utils.divide_no_nan(
        w_local * o_local + w_scan * o_scan,
        w_local + w_scan,
    )
  else:
    c = o_scan

  assert c.shape == (b, q_time, nqpk, nk, h), c.shape
  return c.astype(qkv_dtype).reshape((b, q_time, nq, h))


@jt.typed
def local_dot_product_attention(
    queries: jt.Float[jt.ArrayT, 'b q nq h'],
    keys: jt.Float[jt.ArrayT, 'b k nk h'],
    keys_mask: jt.Bool[jt.ArrayT, 'b k'],
    values: jt.Float[jt.ArrayT, 'b k nk h'],
    block_size: int,
    max_past_horizon: int,
    max_future_horizon: int,
    attention_logits_soft_cap: float | None,
    attention_probabilities_dropout: Callable[[jax.Array], jax.Array] | None,
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
    per_dim_key_scale: jt.Float[jt.ArrayT, 'h'] | None,
    query_scale: float | jt.ScalarFloat | None,
    precision: nn.linear.PrecisionLike | None,
    get_logits_fn: (
        Callable[[jax.Array, jax.Array, nn.linear.PrecisionLike], jax.Array]
        | None
    ),
    zero_fully_masked: bool,
    compute_dtype: Any | types.DType | None,
    num_sink_positions: int,
    sink_key_logits: jt.Float[jt.ArrayT, 'b nq q s'] | None,
    sink_value_embeddings: jt.Float[jt.ArrayT, 's nk h'] | None,
    experimental_accumulate_logits_in_float32: bool = False,
) -> tuple[
    jt.Float[jt.ArrayT, 'b q nq h'],
    jt.Float[
        jt.ArrayT,
        'b q nq'  # pylint: disable=implicit-str-concat
        ' {max_past_horizon+block_size+max_future_horizon+num_sink_positions}',
    ],
]:
  """Computes "local" dot product attention with queries, keys and values.

  Assumes "sliding window attention" is in use, where queries have a limited
  backward and forward receptive field of max_past_horizon and
  max_future_horizon. For efficiency, extracts query blocks of length block_size
  and key blocks of length (max_past_horizon + block_size + max_future_horizon)
  and computes query/key dot products within these pairs of blocks instead of
  materializing the full [query, key] logit matrix (which is highly sparse in
  sliding window attention).

  _local_dot_product_attention is functionally equivalent to
  _dot_product_attention with a valid_mask constructed to respect
  max_past_horizon and max_future_horizon. It is purely a performance
  optimization that can save memory and compute.

  Implementation follows Praxis:
  google3/third_party/py/praxis/layers/attentions.py

  Note that query_time and key_time are equal (i.e. S == T).

  WARNING: Praxis includes the current timestep in the "past_context", while
  this implementation defines max_past_horizon as only past timesteps.

  Args:
    queries: A [batch, query_time, num_query_heads, units_per_head] tensor of
      queries.
    keys: A [batch, key_time, num_key_value_heads, units_per_head] tensor of
      keys.
    keys_mask: A [batch, key_time] mask matrix for the keys.
    values: A [batch, key_time, num_key_value_heads, units_per_head] tensor of
      values.
    block_size: The block size of queries to process at once. Peak memory usage
      scales by block_size * (past_context + block_size + future_context).
    max_past_horizon: The amount of past context that each query can attend to.
    max_future_horizon: The amount of future context that each query can attend
      to.
    attention_logits_soft_cap: If non-zero, a soft cap applied to attention
      logits to prevent outliers from dominating the softmax. Empirically, 50.0
      works well across a variety of tasks. Implemented as tanh(logits / cap) *
      cap.
    attention_probabilities_dropout: If provided, a function that applies
      dropout to the attention probabilities; if None, dropout is skipped.
    per_dim_scale: A [units_per_head] query scale factor for all query heads.
      Assuming per_dim_scale is zeros at initialization (or if not specified),
      the scaling applied to each head is query_scale.
    per_dim_key_scale: A [units_per_head] key scale factor for all key heads.
    query_scale: A float query scale factor for all query heads. If None,
      queries are scaled by 1/sqrt(units_per_head).
    precision: Precision config for einsums.
    get_logits_fn: If provided, a function that computes logits given queries,
      keys, and precision. Used to augment logit calculation with relative
      position biases.
    zero_fully_masked: Outputs all-zeros context vectors for queries which have
      nothing to attend to (i.e. all possible keys are masked).
    compute_dtype: The dtype to use for computations.
    num_sink_positions: The number of sink positions (only needed for
      jaxtyping).
    sink_key_logits: Logits used to sink the attention [B, N, T, K].
    sink_value_embeddings: Value embeddings corresponding to the sink keys [K,
      N, H].
    experimental_accumulate_logits_in_float32: If True, accumulate attention
      logits in float32 for improved numerical stability.

  Returns:
    context_vectors: A [batch_size, query_time, num_heads, units_per_head]
      tensor of context vectors for the queries.
    probabilities: A [batch_size, query_time, num_heads, keys_time] tensor of
      attention probabilities (for debugging).
  """
  del num_sink_positions
  if zero_fully_masked and sink_key_logits is not None:
    raise ValueError('zero_fully_masked and sink_key_logits are incompatible.')

  num_heads, units_per_head = queries.shape[-2:]
  num_kv_heads = keys.shape[2]

  if num_heads % num_kv_heads != 0:
    raise ValueError(f'{num_heads=} must be divisible by {num_kv_heads=}')
  num_query_heads_per_kv_head = num_heads // num_kv_heads
  if num_query_heads_per_kv_head > 1 and get_logits_fn is not None:
    raise NotImplementedError(
        f'get_logits_fn is incompatible with {num_heads=} != {num_kv_heads=}.'
    )

  q_dtype = utils.get_promoted_dtype(queries.dtype, dtype=compute_dtype)
  qk_dtype = utils.get_promoted_dtype(q_dtype, keys.dtype, dtype=compute_dtype)
  qkv_dtype = utils.get_promoted_dtype(
      qk_dtype, values.dtype, dtype=compute_dtype
  )

  assert block_size > 0
  assert max_past_horizon >= 0
  assert max_future_horizon >= 0

  batch_size, original_query_time = queries.shape[:2]
  num_sink_embeddings = (
      0 if sink_key_logits is None else sink_key_logits.shape[-1]
  )
  keys_time = keys.shape[1]

  # We assume self-attention so keys and queries time match.
  assert (
      keys_time == original_query_time
  ), f'{keys_time} != {original_query_time}'
  context_size = block_size + max_past_horizon + max_future_horizon

  # Keep heads (N) major to time (T) so QKV matmul layout {3, 1, 2, 0} maps
  # zero-copy to [B, N, T, H]{3, 2, 1, 0} and block einsums have contiguous
  # batch axes (B, N, U).
  queries = jnp.transpose(queries.astype(q_dtype), [0, 2, 1, 3])
  keys = jnp.transpose(keys.astype(q_dtype), [0, 2, 1, 3])
  values = jnp.transpose(values, [0, 2, 1, 3])

  queries = _scale_query(queries, per_dim_scale, query_scale)
  keys = _scale_key(keys, per_dim_key_scale)

  # [B, N, S, H] -> [B, N, U, C, H]; (U = S/W).
  keys_blocks = _extract_block_context(
      keys,
      block_size=block_size,
      left_context=max_past_horizon,
      right_context=max_future_horizon,
      axis=2,
  )

  # [B, N, T, H] -> [B, N, U, W, H]; (U = T/W).
  queries_blocks = _convert_to_block(queries, block_size=block_size, axis=2)
  num_query_blocks = queries_blocks.shape[2]

  # Squeeze the heads and query time out to get [b, keys_time].
  # valid_mask_blocked is [b, num_blocks, context_size]
  valid_mask_blocked = _extract_block_context(
      keys_mask,
      block_size=block_size,
      left_context=max_past_horizon,
      right_context=max_future_horizon,
      # Valid mask is False for invalid timesteps.
      padding_val=False,
  )

  # Reshape to [b, h=1, num_blocks, block_size=1, context_size].
  valid_mask_blocked = valid_mask_blocked[:, jnp.newaxis, :, jnp.newaxis, :]

  # Make local causal mask [block_size, context_size].
  # For block_size queries, which timesteps in context they can attend to.
  # max_past_horizon = 4, max_future_horizon = 2, block_size = 3
  # Input:
  # 0 1 2 3 a b c 4 5
  # Causal mask:
  # 1 1 1 1 a 1 1 0 0
  # 0 1 1 1 1 b 1 1 0
  # 0 0 1 1 1 1 c 1 1
  local_causal_valid_mask = utils.ones_matrix_band_part(
      block_size,
      context_size,
      num_upper=max_past_horizon + max_future_horizon,
      num_lower=0,
      out_dtype=jnp.bool_,
  )

  # Combine valid timesteps with and.
  valid_mask_blocked = jnp.logical_and(
      valid_mask_blocked,
      local_causal_valid_mask[jnp.newaxis, jnp.newaxis, jnp.newaxis, :, :],
  )

  queries_blocks = queries_blocks.astype(qk_dtype)
  keys_blocks = keys_blocks.astype(qk_dtype)
  if get_logits_fn is not None:
    logits = get_logits_fn(
        jnp.transpose(queries_blocks, [0, 2, 3, 1, 4]),
        jnp.transpose(keys_blocks, [0, 2, 3, 1, 4]),
        precision,
    ).astype(qk_dtype)
  else:
    logit_element_type = (
        jnp.float32 if experimental_accumulate_logits_in_float32 else None
    )
    if num_query_heads_per_kv_head == 1:
      logits = jnp.einsum(
          'BNuwH,BNucH->BNuwc',
          queries_blocks,
          keys_blocks,
          precision=precision,
          preferred_element_type=logit_element_type,
      )
    else:
      grouped_queries_blocks = utils.split_dimension(
          queries_blocks,
          axis=1,
          shape=(num_kv_heads, num_query_heads_per_kv_head),
      )
      logits = jnp.einsum(
          'BKQuwH,BKucH->BKQuwc',
          grouped_queries_blocks,
          keys_blocks,
          precision=precision,
          preferred_element_type=logit_element_type,
      )
      logits = logits.reshape(
          (batch_size, num_heads, num_query_blocks, block_size, context_size)
      )

  # Cap attention logits before masking.
  if attention_logits_soft_cap:
    logits = _soft_cap_attention_logits(logits, attention_logits_soft_cap)

  if sink_key_logits is not None:
    if attention_logits_soft_cap:
      sink_key_logits = _soft_cap_attention_logits(
          sink_key_logits, attention_logits_soft_cap
      )
    # BNTK -> BNUWK
    sink_key_logits = _convert_to_block(
        sink_key_logits, block_size=block_size, axis=2
    )

  def mask_and_softmax(
      logits: jax.Array, sink_key_logits: jax.Array | None
  ) -> jax.Array:
    # [B, N, U, W, C]
    logits = _mask_attention_logits(logits, valid_mask_blocked)

    if sink_key_logits is not None:
      # [B, N, U, W, K+C] shape.
      logits = jnp.concatenate([sink_key_logits, logits], axis=-1)

    return jax.nn.softmax(logits, axis=-1).astype(qkv_dtype)

  probabilities = utils.run_in_at_least_fp32(
      mask_and_softmax, restore_dtypes=False
  )(logits, sink_key_logits)

  if attention_probabilities_dropout is not None:
    probabilities = attention_probabilities_dropout(probabilities)

  if zero_fully_masked:
    probabilities = _zero_fully_masked_attention_probabilities(
        probabilities, valid_mask_blocked
    )

  # [B, N, U, C, H]
  values_blocks = _extract_block_context(
      values,
      block_size=block_size,
      left_context=max_past_horizon,
      right_context=max_future_horizon,
      axis=2,
  )
  if sink_key_logits is not None:
    assert sink_value_embeddings is not None
    # KNH -> 1N1KH -> BNUKH
    sink_value_embeddings = jnp.transpose(sink_value_embeddings, [1, 0, 2])[
        jnp.newaxis, :, jnp.newaxis, :, :
    ]
    sink_value_embeddings = jnp.tile(
        sink_value_embeddings,
        [values_blocks.shape[0], 1, values_blocks.shape[2], 1, 1],
    )

    # [B, N, U, K+C, H] shape.
    values_blocks = jnp.concatenate(
        [sink_value_embeddings, values_blocks], axis=3
    )

  # Contract the context windows dimension (c) into per-head context vectors
  # across each local block: [batch, num_heads, num_query_blocks, block_size,
  # units_per_head].
  if num_query_heads_per_kv_head == 1:
    context_vectors = jnp.einsum(
        'BNuwc,BNucH->BNuwH',
        probabilities,
        values_blocks.astype(qkv_dtype),
        precision=precision,
    )
  else:
    grouped_probabilities = utils.split_dimension(
        probabilities,
        axis=1,
        shape=(num_kv_heads, num_query_heads_per_kv_head),
    )
    context_vectors = jnp.einsum(
        'BKQuwc,BKucH->BKQuwH',
        grouped_probabilities,
        values_blocks.astype(qkv_dtype),
        precision=precision,
    )

  context_vectors = jnp.reshape(
      context_vectors,
      [batch_size, num_heads, num_query_blocks * block_size, units_per_head],
  )

  # Trim off query padding and transpose back to [B, T, N, H].
  context_vectors = jnp.transpose(
      context_vectors[:, :, :original_query_time, :], [0, 2, 1, 3]
  )

  # Transpose [batch, num_heads, num_query_blocks, block_size, context_size]
  # to [batch, query_time, num_heads, num_sink_embeddings+context_size].
  probabilities = jnp.transpose(probabilities, [0, 2, 3, 1, 4])
  probabilities = jnp.reshape(
      probabilities,
      [
          batch_size,
          num_query_blocks * block_size,
          num_heads,
          num_sink_embeddings + context_size,
      ],
  )
  probabilities = probabilities[:, :original_query_time]

  return context_vectors, probabilities


def self_attention_step_visibility_mask(
    max_past_horizon: int,
    max_future_horizon: int,
    query_time: int,
    key_time: int,
) -> jax.Array | None:
  """Compute a step-wise visibility mask for self-attention."""
  if query_time == 1:
    # If queries_time is 1, there is no need for causal masking because our
    # state covers the previous max_past_horizon timesteps, the current query
    # timestep, and the future max_future_horizon timesteps that we
    # concatenated (all of which we can look at). We can simply use the KV
    # cache mask mask, reshaped to [batch_size, 1, 1, keys_time] so it
    # broadcasts across heads and queries_time.
    return None
  else:
    # To obey causality, the output for each of the block_size input timesteps
    # may only depend on itself, the max_past_horizon previous timesteps and
    # the max_future_horizon future timesteps. Earlier timesteps in block_size
    # cannot depend on later timesteps.
    #
    # After the above concatenation, the state tensor is of length
    # max_past_horizon + max_future_horizon + block_size. For example, with
    # max_past_horizon = 5, max_future_horizon=2, and block_size = 3:
    #
    # 1 2 3 4 5 a b c 6 7
    #
    # Note that when max_future_horizon > 0, the above query_cache handling
    # delays the incoming queries so the block of context vectors we produce
    # for each step corresponds to the interior [a, b, c] timesteps, not the
    # final block_size timesteps in the state buffer.
    #
    # Timestep a can look at 1-5 and a-c:
    # 1 1 1 1 1 1 1 1 0 0
    # Timestep b can look at 2-5, a-c, and 6:
    # 0 1 1 1 1 1 1 1 1 0
    # Timestep c can look at 3-5, a-c, and 6-7:
    # 0 0 1 1 1 1 1 1 1 1
    #
    # This matrix corresponds to a 3x10 banded matrix with zero lower-bandwidth
    # and max_past_horizon + max_future_horizon upper-bandwidth.
    return utils.ones_matrix_band_part(
        query_time,
        key_time,
        num_lower=0,
        num_upper=max_past_horizon + max_future_horizon,
        out_shape=[1, 1, query_time, key_time],
        out_dtype=jnp.bool_,
    )


def self_attention_layer_visibility_mask(
    max_past_horizon: int,
    max_future_horizon: int,
    time: int,
) -> jax.Array | None:
  """Compute a layer-wise visibility mask for self-attention."""
  # Compute a connectivity mask indicating which of the [query, key]
  # timesteps can see each other. Since query_time == key_time, this is a
  # banded square matrix with max_past_horizon lower-bandwidth and
  # max_future_horizon upper-bandwidth.
  #
  # For example, for values_time = 5, max_past_horizon = 2,
  # max_future_horizon = 1:
  #
  # a b c d e
  #
  # a can only look at itself and b:
  # 1 1 0 0 0
  # b can look at a, itself and c:
  # 1 1 1 0 0
  # c can look at a, b, itself and d:
  # 1 1 1 1 0
  # d can look at b, c, itself and e.
  # 0 1 1 1 1
  # e can look at c, d and itself:
  # 0 0 1 1 1
  #
  # This corresponds to a 5x5 banded matrix with max_past_horizon
  # lower-bandwidth and max_future_horizon upper-bandwidth.
  if max_past_horizon != -1 or max_future_horizon != -1:
    num_lower = max(0, time - 1)
    if max_past_horizon != -1:
      # Handles the corner case where values_time - 1 is less than
      # max_past_horizon.
      num_lower = min(num_lower, max_past_horizon)

    num_upper = max(0, time - 1)
    if max_future_horizon != -1:
      # Handle the corner case where values_time - 1 is less than
      # max_future_horizon.
      num_upper = min(num_upper, max_future_horizon)
    visibility_mask = utils.ones_matrix_band_part(
        time,
        time,
        num_lower=num_lower,
        num_upper=num_upper,
        # [1, 1, queries_time, keys_time] so it broadcasts across batch size
        # and heads.
        out_shape=[1, 1, time, time],
        out_dtype=jnp.bool_,
    )
    utils.assert_is_compatible_with(visibility_mask.shape, [1, 1, time, time])
  else:
    # If both max_past_horizon and max_future_horizon are -1 then we operate
    # unmasked.
    visibility_mask = None

  return visibility_mask


def _convert_to_block(
    x: jax.Array, block_size: int, padding_val: float = 0.0, axis: int = 1
) -> jax.Array:
  """Turns a sequence to non overlapping blocks.

  Args:
    x: a tensor of [..., time, ...].
    block_size: int. Number of time frames in a block.
    padding_val: float. value on the padded frames.
    axis: int. Axis along which to block.

  Returns:
    A tensor of [..., num_blocks, block_size, ...], with necessary paddings.
  """
  shape = x.shape
  t = shape[axis]
  if block_size < 1:
    raise ValueError(f'{block_size=} must be at least 1.')
  # Pad it to be a multiple of w.
  num_blocks = (t + block_size - 1) // block_size
  pad_length = num_blocks * block_size - t

  if pad_length > 0:
    paddings = [[0, 0]] * len(shape)
    paddings[axis] = [0, pad_length]
    x = jnp.pad(x, paddings, constant_values=jnp.array(padding_val, x.dtype))
  reshaped = jnp.reshape(
      x, shape[:axis] + (num_blocks, block_size) + shape[axis + 1 :]
  )
  return reshaped


def _extract_block_context(
    x: jax.Array,
    block_size: int,
    left_context: int,
    right_context: int,
    padding_val: float | bool | np.bool_ = 0.0,
    axis: int = 1,
) -> jax.Array:
  """Extracts temporal context for every block.

  Args:
    x: a tensor of [..., time, ...].
    block_size: int. Number of time frames in a block.
    left_context: int. Left context size.
    right_context: int. Right context size.
    padding_val: float. value on the padded frames.
    axis: int. Axis along which to extract blocks.

  Returns:
    A tensor of [..., num_blocks, context_size, ...], with necessary paddings,
    where context_size = block_size + left_context + right_context,
    and output[..., i, :, ...] are x[..., start-left_context:end+right_context,
    ...], start = i * block_size, end = (i + 1) * block_size.
  """
  if block_size < 1:
    raise ValueError(f'{block_size=} must be at least 1.')
  if left_context < 0:
    raise ValueError(f'{left_context=} must be >= 0.')
  if right_context < 0:
    raise ValueError(f'{right_context=} must be >= 0.')

  axis = axis % x.ndim
  context_size = block_size + left_context + right_context
  time = x.shape[axis]
  num_blocks = (time + block_size - 1) // block_size
  if num_blocks == 0:
    return jnp.zeros(
        x.shape[:axis] + (0, context_size) + x.shape[axis + 1 :], dtype=x.dtype
    )

  num_context_blocks = (context_size + block_size - 1) // block_size
  padded_time = (num_blocks + num_context_blocks - 1) * block_size
  pad_right = padded_time - time - left_context

  paddings = [(0, 0)] * x.ndim
  paddings[axis] = (left_context, pad_right)
  x = jnp.pad(x, paddings, constant_values=jnp.array(padding_val, x.dtype))

  x = jnp.reshape(
      x,
      x.shape[:axis]
      + (num_blocks + num_context_blocks - 1, block_size)
      + x.shape[axis + 1 :],
  )
  prefix = (slice(None),) * axis
  if num_context_blocks == 1:
    return x[prefix + (slice(None, num_blocks), slice(None, context_size))]

  rem = context_size - (num_context_blocks - 1) * block_size
  window_blocks = [
      x[prefix + (slice(i, i + num_blocks),)]
      for i in range(num_context_blocks - 1)
  ]
  window_blocks.append(
      x[
          prefix
          + (
              slice(
                  num_context_blocks - 1, num_context_blocks - 1 + num_blocks
              ),
              slice(None, rem),
          )
      ]
  )
  return jnp.concatenate(window_blocks, axis=axis + 1)


@jt.typed
def _scale_query(
    queries: jt.Float[jt.ArrayT, 'b q n h'],
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
    query_scale: float | jt.ScalarFloat | None,
) -> jt.Float[jt.ArrayT, 'b q n h']:
  """Scales queries with per_dim_scale or rsqrt(units_per_head)."""
  if query_scale is None:
    units_per_head = queries.shape[3]
    query_scale = 1 / np.sqrt(units_per_head)

  # Attention weights are computed as
  # softmax((queries * keys^T) / sqrt(units_per_head)), but for efficiency we
  # scale the queries before the matmul with keys to get logits.
  if per_dim_scale is not None:
    # Compute initial scale factor so that when per_dim_scale is zero (at
    # initialization) the scale is query_scale.
    # 1.0/jax.nn.softplus(0.0) = 1.442695041. Hard code this number so that we
    # can avoid unnecessary XLA op fusion mess on TPU.
    r_softplus_0 = 1.442695041
    if isinstance(query_scale, (int, float, np.floating)):
      scale = jnp.array(r_softplus_0 * float(query_scale), dtype=queries.dtype)
    else:
      scale = jnp.asarray(
          r_softplus_0 * jnp.asarray(query_scale), dtype=queries.dtype
      )
    queries *= scale * jax.nn.softplus(per_dim_scale.astype(queries.dtype))
  else:
    queries *= jnp.array(query_scale, queries.dtype)
  return queries


def _scale_key(
    keys: jt.Float[jt.ArrayT, 'b q n h'],
    per_dim_scale: jt.Float[jt.ArrayT, 'h'] | None,
) -> jt.Float[jt.ArrayT, 'b q n h']:
  """Scales keys with per_dim_scale or 1.0."""

  if per_dim_scale is not None:
    r_softplus_0 = jnp.array(1.442695041, keys.dtype)
    keys *= r_softplus_0 * jax.nn.softplus(per_dim_scale.astype(keys.dtype))
  return keys
