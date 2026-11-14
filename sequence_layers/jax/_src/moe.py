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
"""Mixture of Experts (MoE) layers."""

import abc
import copy
import dataclasses
import fractions
import functools
import math
from typing import Any, Callable, Literal, Sequence as TypingSequence, override

import flax
from flax import struct
import flax.linen as nn
import jax
import jax.numpy as jnp
from sequence_layers.jax import meta
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import utils
from sequence_layers.jax._src import types

__all__ = (
    # go/keep-sorted start
    'DenseMixtureOfExperts',
    'MixtureOfExperts',
    'MixtureOfExpertsEmits',
    'MixtureOfExpertsMLP',
    # go/keep-sorted end
)


def _copy_constants(
    constants: types.Constants | None,
) -> types.Constants | None:
  if constants is None:
    return None
  return copy.copy(constants)


def _filter_sequence_constants(
    constants: types.Constants | None,
) -> types.Constants | None:
  """Returns a shallow copy of `constants` with `Sequence` entries removed."""
  if constants is None:
    return None
  return {
      k: v for k, v in constants.items() if not isinstance(v, types.Sequence)
  }


def _validate_only_params(layer_name: str | None, tree: Any) -> None:
  extra_collections = set(tree.keys()) - {'params'}
  if extra_collections:
    raise ValueError(
        f'{layer_name}: MixtureOfExperts expert only supports stateless'
        f' params variables, got collections {extra_collections}.'
    )


def _normalize_sharding_spec(
    field_name: str,
    sharding: types.Sharding | None,
    *,
    expected_ndim: int,
) -> tuple[Any, ...] | None:
  """Normalizes sharding sequences to hashable tuples and validates rank."""
  if sharding is None:
    return None
  normalized = tuple(
      tuple(axis)
      if isinstance(axis, TypingSequence) and not isinstance(axis, str)
      else axis
      for axis in sharding
  )
  if len(normalized) != expected_ndim:
    raise ValueError(
        f'{field_name} must have length {expected_ndim}, got'
        f' {len(normalized)} ({normalized!r}).'
    )
  return normalized


def _validate_moe_config_common(
    *,
    num_experts: int,
    top_k: int,
    capacity_factor: float | None,
    jitter_noise: float,
) -> None:
  """Validates shared MoE configuration fields."""
  if num_experts <= 0:
    raise ValueError(f'num_experts must be positive, got {num_experts}.')
  if not 1 <= top_k <= num_experts:
    raise ValueError(
        f'top_k must satisfy 1 <= top_k <= num_experts ({num_experts}), got'
        f' {top_k}.'
    )
  if capacity_factor is not None and capacity_factor <= 0.0:
    raise ValueError(
        f'capacity_factor must be positive when set, got {capacity_factor}.'
    )
  if jitter_noise < 0.0:
    raise ValueError(f'jitter_noise must be non-negative, got {jitter_noise}.')


class _PointwiseExpertLayer(types.PreservesType, types.StatelessPointwise):
  """Unbound pointwise expert placeholder for `MixtureOfExpertsMLP` timing."""

  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    return x


_POINTWISE_EXPERT = _PointwiseExpertLayer(name='expert')


class MixtureOfExpertsEmits(struct.PyTreeNode):
  """Per-token routing outputs and batch-reduced diagnostics for MoE layers.

  Emitted under `emits['routing']` by `MixtureOfExperts`, `MixtureOfExpertsMLP`,
  and `DenseMixtureOfExperts` (where `top_k == len(layers)`). All PyTree leaves
  are `[..., B, T, ...]` (or `[..., B, T]` for `mask`) arrays—supporting
  optional leading scan/`Repeat` axes—so step-by-step execution
  (`utils.step_by_step_static` / `utils.step_by_step_dynamic`) can concatenate
  or scan emits along the time dimension without duplicating `mask` across
  fields, while batch/sequence-level auxiliary losses and routing metrics are
  exposed via differentiable properties.
  """

  # Unnormalized router logits (after multiplicative training `jitter_noise` if
  # enabled), shaped `[..., B, T, num_experts]` in at least `float32` and masked
  # to zero on invalid timesteps.
  router_logits: jax.Array
  # Selected top-k expert indices per token, shaped `[..., B, T, top_k]` with
  # `int32` dtype and masked to zero on invalid timesteps.
  topk_indices: jax.Array
  # Combining weights for the selected top-k experts (either raw top-k softmax
  # probabilities when `renormalize_weights=False` or renormalized to sum to 1
  # when `renormalize_weights=True`), shaped `[..., B, T, top_k]` in at least
  # `float32` and masked to zero on invalid timesteps.
  topk_weights: jax.Array
  # Boolean mask of shape `[..., B, T, top_k]` indicating which selected
  # `(token, expert)` choices were actually dispatched to an expert (always
  # `True` on valid tokens in dropless mode; `False` on choices dropped due to
  # `capacity_factor` / `ep_capacity_factor` overflow or invalid `mask`
  # positions).
  dispatched_mask: jax.Array
  # Shared boolean validity mask of shape `[..., B, T]` (`True` on valid
  # timesteps, `False` on invalid padding timesteps).
  mask: jax.Array

  @property
  def router_probs(self) -> jax.Array:
    """Softmax routing probabilities `[..., B, T, E]` masked to 0 on padding."""
    logits = jnp.where(self.mask[..., jnp.newaxis], self.router_logits, 0.0)
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.where(self.mask[..., jnp.newaxis], probs, 0.0)

  @property
  def expert_load(self) -> jax.Array:
    """Fraction of valid routed choices assigned to each expert, `[..., E]`."""
    dtype = self.router_logits.dtype
    num_experts = self.router_logits.shape[-1]
    top_k = self.topk_indices.shape[-1]
    num_valid = jnp.sum(self.mask.astype(dtype), axis=(-2, -1))[
        ..., jnp.newaxis
    ]

    one_hot = jax.nn.one_hot(self.topk_indices, num_experts, dtype=dtype)
    chosen_per_token = jnp.where(
        self.mask[..., jnp.newaxis], jnp.sum(one_hot, axis=-2), 0.0
    )
    return utils.divide_no_nan(
        jnp.sum(chosen_per_token, axis=(-3, -2)),
        num_valid * float(top_k),
    )

  @property
  def load_balance_loss(self) -> jax.Array:
    """Switch / GShard auxiliary load-balancing loss `E * sum_e(f_e * P_e)`."""
    probs = self.router_probs
    num_experts = probs.shape[-1]
    num_valid = jnp.sum(self.mask.astype(probs.dtype), axis=(-2, -1))[
        ..., jnp.newaxis
    ]

    mean_prob = utils.divide_no_nan(
        jnp.sum(probs, axis=(-3, -2)),
        num_valid,
    )
    per_layer_loss = float(num_experts) * jnp.sum(
        self.expert_load * mean_prob, axis=-1
    )
    return utils.divide_no_nan(
        jnp.sum(per_layer_loss), float(per_layer_loss.size)
    )

  @property
  def z_loss(self) -> jax.Array:
    """ST-MoE router z-loss `mean(logsumexp(router_logits)^2)` over valid tokens."""
    logits = jnp.where(self.mask[..., jnp.newaxis], self.router_logits, 0.0)
    num_valid = jnp.sum(self.mask.astype(logits.dtype), axis=(-2, -1))

    lse = jax.nn.logsumexp(logits, axis=-1)
    lse_sq = jnp.where(self.mask, jnp.square(lse), 0.0)
    per_layer_z = utils.divide_no_nan(jnp.sum(lse_sq, axis=(-2, -1)), num_valid)
    return utils.divide_no_nan(jnp.sum(per_layer_z), float(per_layer_z.size))

  @property
  def router_entropy(self) -> jax.Array:
    """Mean Shannon entropy `-sum_e(p_e * log(p_e))` over valid tokens."""
    probs = self.router_probs
    num_valid = jnp.sum(self.mask.astype(probs.dtype), axis=(-2, -1))

    safe_probs = jnp.where(probs > 0, probs, 1.0)
    token_entropy = -jnp.sum(
        jnp.where(probs > 0, probs * jnp.log(safe_probs), 0.0),
        axis=-1,
    )
    per_layer_entropy = utils.divide_no_nan(
        jnp.sum(token_entropy, axis=(-2, -1)), num_valid
    )
    return utils.divide_no_nan(
        jnp.sum(per_layer_entropy), float(per_layer_entropy.size)
    )

  @property
  def max_expert_load(self) -> jax.Array:
    """Maximum fraction of routed tokens assigned to any single expert."""
    return jnp.max(self.expert_load)

  @property
  def active_expert_fraction(self) -> jax.Array:
    """Fraction of experts receiving at least one valid token."""
    load = self.expert_load
    return jnp.mean((load > 0).astype(load.dtype))

  @property
  def dropped_token_fraction(self) -> jax.Array:
    """Fraction of valid `(token, top_k)` choices dropped due to capacity."""
    dtype = self.router_logits.dtype
    top_k = self.dispatched_mask.shape[-1]
    num_valid = jnp.sum(self.mask.astype(dtype), axis=(-2, -1))

    dropped = jnp.logical_and(
        self.mask[..., jnp.newaxis], jnp.logical_not(self.dispatched_mask)
    )
    per_layer_dropped = utils.divide_no_nan(
        jnp.sum(dropped.astype(dtype), axis=(-3, -2, -1)),
        num_valid * float(top_k),
    )
    return utils.divide_no_nan(
        jnp.sum(per_layer_dropped), float(per_layer_dropped.size)
    )


def _select_topk(
    logits_clean: jax.Array,
    router_probs: jax.Array,
    valid_mask: jax.Array,
    *,
    top_k: int,
    renormalize_weights: bool,
) -> tuple[jax.Array, jax.Array]:
  """Selects `top_k` expert indices and combining weights from `>= fp32` logits."""
  _, topk_indices = jax.lax.top_k(logits_clean, top_k)
  topk_indices = topk_indices.astype(jnp.int32)
  topk_probs = jnp.take_along_axis(router_probs, topk_indices, axis=-1)
  if renormalize_weights:
    denom = jnp.sum(topk_probs, axis=-1, keepdims=True)
    topk_weights = utils.divide_no_nan(topk_probs, denom)
  else:
    topk_weights = topk_probs

  topk_indices = jnp.where(valid_mask[..., jnp.newaxis], topk_indices, 0)
  topk_weights = jnp.where(valid_mask[..., jnp.newaxis], topk_weights, 0.0)
  return topk_indices, topk_weights


class _MoEBase(types.Emitting, abc.ABC):
  """Shared lifecycle, timing, validation, routing, and execution for MoEs."""

  config: Any

  @property
  def _num_experts(self) -> int:
    return self.config.num_experts

  @abc.abstractmethod
  def _run_with_experts(
      self, fn: Callable[[tuple[types.SequenceLayer, ...]], Any]
  ) -> Any:
    """Evaluates `fn` on a tuple of representative expert layer instances."""

  def _setup_moe(self) -> None:
    """Instantiates `self.router` and validates expert/router timing parity."""
    self.router = self.config.router.make()

    def _validate_timing_parity(
        experts: tuple[types.SequenceLayer, ...],
    ) -> fractions.Fraction:
      cls_name = type(self).__name__
      first, *rest = (*experts, self.router)
      output_ratio = first.output_ratio
      for child_layer in rest:
        if child_layer.output_ratio != output_ratio:
          raise ValueError(
              f'{self.name}: {cls_name} experts and router must have equal'
              f' output ratios: {output_ratio} != {child_layer.output_ratio}'
              f' for {child_layer}.'
          )

      input_latency = first.input_latency
      for child_layer in rest:
        if (child_input_latency := child_layer.input_latency) != input_latency:
          raise ValueError(
              f'{self.name}: {cls_name} experts and router must have the same'
              f' input latency. Child layer {child_layer.name} has'
              f' input_latency={child_input_latency} which is not equal to the'
              f" first layer's input latency ({input_latency=})."
          )

      if all(child.supports_step for child in (first, *rest)):
        output_latency = first.output_latency
        for child_layer in rest:
          if (
              child_output_latency := child_layer.output_latency
          ) != output_latency:
            raise ValueError(
                f'{self.name}: {cls_name} experts and router must have the same'
                f' output latency. Child layer {child_layer.name} has'
                f' output_latency={child_output_latency} which is not equal to'
                f" the first layer's output latency ({output_latency=})."
            )
      return output_ratio

    self._output_ratio = self._run_with_experts(_validate_timing_parity)

  def _validate_pointwise_experts(self) -> None:
    """Enforces unit-rate, zero-latency, steppable pointwise routed experts."""

    def _check(experts: tuple[types.SequenceLayer, ...]) -> None:
      cls_name = type(self).__name__
      for expert in experts:
        if not expert.supports_step:
          raise ValueError(
              f'{self.name}: {cls_name} expert must support step, got {expert}.'
          )
        if expert.output_ratio != 1:
          raise ValueError(
              f'{self.name}: {cls_name} expert must have output_ratio == 1, got'
              f' {expert.output_ratio}.'
          )
        if expert.block_size != 1:
          raise ValueError(
              f'{self.name}: {cls_name} expert must have block_size == 1, got'
              f' {expert.block_size}.'
          )
        if expert.input_latency != 0 or expert.output_latency != 0:
          raise ValueError(
              f'{self.name}: {cls_name} expert must have zero latency, got'
              f' input_latency={expert.input_latency},'
              f' output_latency={expert.output_latency}.'
          )
        if expert.receptive_field not in ((0, 0), None):
          raise ValueError(
              f'{self.name}: {cls_name} expert must be pointwise in time'
              ' (receptive_field == (0, 0)), got'
              f' receptive_field={expert.receptive_field}.'
          )

    self._run_with_experts(_check)

  @property
  @override
  def supports_step(self) -> bool:
    return self.router.supports_step and self._run_with_experts(
        lambda experts: all(e.supports_step for e in experts)
    )

  @property
  @override
  def input_latency(self) -> int:
    return self.get_accumulated_input_latency(0)

  @property
  @override
  def output_latency(self) -> int:
    return self.get_accumulated_output_latency(0)

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return self._output_ratio

  @property
  @override
  def block_size(self) -> int:
    router_block_size = self.router.block_size
    return self._run_with_experts(
        lambda experts: math.lcm(
            router_block_size, *(e.block_size for e in experts)
        )
    )

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    """Returns per-step receptive field across router and routed experts."""
    router = self.router

    def _compute(
        experts: tuple[types.SequenceLayer, ...],
    ) -> dict[int, types.ReceptiveField]:
      all_layers = (*experts, router)
      for layer in all_layers:
        types.validate_receptive_field_per_step(layer.receptive_field_per_step)
      num_steps = math.lcm(
          *(len(layer.receptive_field_per_step) for layer in all_layers)
      )
      rf_per_step: dict[int, types.ReceptiveField] = {}
      for step in range(num_steps):
        rf_abs = None
        for layer in all_layers:
          rf_abs = utils.receptive_field_union(
              rf_abs,
              utils.layer_receptive_field_at(layer, step),
          )
        if rf_abs is not None:
          offset = step // self.output_ratio
          rf_per_step[step] = (rf_abs[0] - offset, rf_abs[1] - offset)
        else:
          rf_per_step[step] = None
      types.validate_receptive_field_per_step(rf_per_step)
      return rf_per_step

    return self._run_with_experts(_compute)

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    """Returns accumulated input latency across experts and router."""
    router = self.router
    latencies = self._run_with_experts(
        lambda experts: [
            layer.get_accumulated_input_latency(input_latency)
            for layer in (*experts, router)
        ]
    )
    if len(set(latencies)) > 1:
      raise ValueError(
          f'{self.name}: {type(self).__name__} experts and router must have the'
          f' same accumulated input latency. Got: {latencies} for'
          f' {input_latency=}.'
      )
    return latencies[0]

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    """Returns accumulated output latency across experts and router."""
    router = self.router
    latencies = self._run_with_experts(
        lambda experts: [
            layer.get_accumulated_output_latency(output_latency)
            for layer in (*experts, router)
        ]
    )
    if len(set(latencies)) > 1:
      raise ValueError(
          f'{self.name}: {type(self).__name__} experts and router must have the'
          f' same accumulated output latency. Got: {latencies} for'
          f' {output_latency=}.'
      )
    return latencies[0]

  @abc.abstractmethod
  def _get_expert_output_shape(
      self,
      input_shape: types.Shape,
      *,
      constants: types.Constants | None,
  ) -> types.Shape:
    """Returns the output channel shape of the routed experts."""

  @abc.abstractmethod
  def _get_expert_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None,
  ) -> types.DType:
    """Returns the promoted output dtype of the routed experts."""

  @nn.nowrap
  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    expert_shape = self._get_expert_output_shape(
        input_shape, constants=constants
    )
    router_shape = self.router.get_output_shape(
        input_shape, constants=_copy_constants(constants)
    )
    if router_shape != (self._num_experts,):
      raise ValueError(
          f'{self.name}: Router output channel shape {router_shape} does not'
          f' match expected shape ({self._num_experts},).'
      )
    return expert_shape

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    router_dtype = self.router.get_output_dtype(
        input_dtype, constants=_copy_constants(constants)
    )
    if not utils.is_floating(jnp.dtype(router_dtype)):
      raise ValueError(
          f'{self.name}: Router output dtype must be floating-point, got'
          f' {router_dtype}.'
      )
    dtype = self._get_expert_output_dtype(input_dtype, constants=constants)
    if not (
        utils.is_floating(jnp.dtype(dtype))
        or jnp.issubdtype(jnp.dtype(dtype), jnp.complexfloating)
    ):
      raise ValueError(
          f'{self.name}: Expert output dtype must be floating-point or'
          f' complex, got {dtype}.'
      )
    return dtype

  def _get_experts_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None,
  ) -> types.State:
    del batch_size, input_spec, training, constants
    return ()

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if self.router.supports_step:
      router_state = self.router.get_initial_state(
          batch_size,
          input_spec,
          training=training,
          constants=_copy_constants(constants),
      )
    else:
      router_state = ()
    experts_state = self._get_experts_initial_state(
        batch_size,
        input_spec,
        training=training,
        constants=constants,
    )
    return (router_state, experts_state)

  def _validate_experts_step_state(self, experts_state: types.State) -> None:
    if not isinstance(experts_state, tuple) or experts_state:
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' expected empty experts_state (), got {experts_state=}.'
      )

  def _unpack_step_state(
      self, state: types.State
  ) -> tuple[types.State, types.State]:
    if not isinstance(state, tuple) or len(state) != 2:
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' expected (router_state, experts_state), got {state=}.'
      )
    router_state, experts_state = state
    self._validate_experts_step_state(experts_state)
    return router_state, experts_state

  def _validate_batch_time_shapes(
      self,
      x: types.Sequence,
      router_logits: types.Sequence,
  ) -> None:
    if router_logits.shape[:2] != x.shape[:2]:
      raise ValueError(
          f'{self.name}: Router output batch/time shape'
          f' {router_logits.shape[:2]} does not match input {x.shape[:2]}.'
      )

  def _prepare_router_logits(
      self,
      router_logits: types.Sequence,
      valid_mask: jax.Array,
      *,
      training: bool,
  ) -> tuple[jax.Array, jax.Array]:
    """Validates router logits and returns `(logits_clean, router_probs)`."""
    num_experts = self._num_experts
    if router_logits.channel_shape != (num_experts,):
      raise ValueError(
          f'{self.name}: Router output channel shape'
          f' {router_logits.channel_shape} does not match expected shape'
          f' ({num_experts},).'
      )
    if not utils.is_floating(jnp.dtype(router_logits.dtype)):
      raise ValueError(
          f'{self.name}: Router output dtype must be floating-point, got'
          f' {router_logits.dtype}.'
      )

    promote_to_fp32 = utils.run_in_at_least_fp32(
        lambda v: v, restore_dtypes=False
    )
    logits_fp32 = promote_to_fp32(router_logits.values)
    logits_clean = jnp.where(valid_mask[..., jnp.newaxis], logits_fp32, 0.0)

    if (
        training
        and self.config.jitter_noise > 0.0
        and not self.is_initializing()
    ):
      rng = self.make_rng(self.config.rng_collection)
      noise = jax.random.uniform(
          rng,
          logits_clean.shape,
          dtype=logits_clean.dtype,
          minval=1.0 - self.config.jitter_noise,
          maxval=1.0 + self.config.jitter_noise,
      )
      logits_clean = logits_clean * noise

    router_probs = jax.nn.softmax(logits_clean, axis=-1)
    router_probs = jnp.where(valid_mask[..., jnp.newaxis], router_probs, 0.0)
    return logits_clean, router_probs

  def _compute_topk_routing(
      self,
      router_logits: types.Sequence,
      valid_mask: jax.Array,
      *,
      training: bool,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Computes `>= fp32` router logits, top-k expert indices, and weights."""
    logits_clean, router_probs = self._prepare_router_logits(
        router_logits, valid_mask, training=training
    )
    topk_indices, topk_weights = _select_topk(
        logits_clean,
        router_probs,
        valid_mask,
        top_k=self.config.top_k,
        renormalize_weights=self.config.renormalize_weights,
    )
    return logits_clean, topk_indices, topk_weights

  @abc.abstractmethod
  def _apply_experts_and_combine(
      self,
      x: types.Sequence,
      router_logits: types.Sequence,
      *,
      experts_state: types.State,
      training: bool,
      is_step: bool = False,
      with_emits: bool = False,
      constants: types.Constants | None,
  ) -> tuple[types.Sequence, types.State, types.Emits, types.Emits]:
    """Evaluates active experts and returns `(y, state, routing, experts)`."""

  def _validate_step_jitter(self, *, training: bool) -> None:
    if training and self.config.jitter_noise > 0.0:
      raise ValueError(
          f'{self.name}: step does not support training=True when'
          f' jitter_noise > 0 ({self.config.jitter_noise=}), as per-step RNG'
          ' draws differ from layer-wise execution.'
      )

  @types.check_layer
  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    router_logits = self.router.layer(
        x, training=training, constants=_copy_constants(constants)
    )
    y, _, _, _ = self._apply_experts_and_combine(
        x,
        router_logits,
        experts_state=(),
        training=training,
        with_emits=False,
        constants=constants,
    )
    return y

  @types.check_layer_with_emits
  @override
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    router_logits, router_emits = self.router.layer_with_emits(
        x, training=training, constants=_copy_constants(constants)
    )
    y, _, routing_emits, expert_emits = self._apply_experts_and_combine(
        x,
        router_logits,
        experts_state=(),
        training=training,
        with_emits=True,
        constants=constants,
    )
    return (
        y,
        {
            'routing': routing_emits,
            'router': router_emits,
            'experts': expert_emits,
        },
    )

  @types.check_step
  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    self._validate_step_jitter(training=training)
    router_state, experts_state = self._unpack_step_state(state)
    router_logits, new_router_state = self.router.step(
        x,
        router_state,
        training=training,
        constants=_copy_constants(constants),
    )
    y, new_experts_state, _, _ = self._apply_experts_and_combine(
        x,
        router_logits,
        experts_state=experts_state,
        training=training,
        is_step=True,
        with_emits=False,
        constants=constants,
    )
    return y, (new_router_state, new_experts_state)

  @types.check_step_with_emits
  @override
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    self._validate_step_jitter(training=training)
    router_state, experts_state = self._unpack_step_state(state)
    router_logits, new_router_state, router_emits = self.router.step_with_emits(
        x,
        router_state,
        training=training,
        constants=_copy_constants(constants),
    )
    y, new_experts_state, routing_emits, expert_emits = (
        self._apply_experts_and_combine(
            x,
            router_logits,
            experts_state=experts_state,
            training=training,
            is_step=True,
            with_emits=True,
            constants=constants,
        )
    )
    return (
        y,
        (new_router_state, new_experts_state),
        {
            'routing': routing_emits,
            'router': router_emits,
            'experts': expert_emits,
        },
    )


def _run_experts_capacity(
    expert: types.SequenceLayer,
    flat_x: jax.Array,
    valid_flat: jax.Array,
    topk_indices_flat: jax.Array,
    topk_weights_flat: jax.Array,
    *,
    num_experts: int,
    capacity: int,
    output_channel_shape: types.Shape,
    acc_dtype: types.DType,
    training: bool,
    expert_mesh_axis: str | None = None,
    expert_constants: types.Constants | None = None,
    layer_name: str | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Evaluates `expert` across `num_experts` bounded-capacity buffers via `nn.vmap`."""
  num_tokens = flat_x.shape[0]
  in_channel_shape = flat_x.shape[1:]
  top_k = topk_indices_flat.shape[1]
  error_name = layer_name if layer_name is not None else expert.name
  initializing = expert.is_initializing()

  one_hot = jax.nn.one_hot(topk_indices_flat, num_experts, dtype=jnp.int32)
  one_hot = one_hot * valid_flat[:, jnp.newaxis, jnp.newaxis].astype(jnp.int32)
  token_expert_mask = jnp.sum(one_hot, axis=1)
  slot_pos = jnp.cumsum(token_expert_mask, axis=0) - 1

  choice_slot_pos = jnp.take_along_axis(slot_pos, topk_indices_flat, axis=1)
  choice_dispatched = jnp.logical_and(
      valid_flat[:, jnp.newaxis], choice_slot_pos < capacity
  )

  num_pairs = num_tokens * top_k
  gather_token_idx = jnp.zeros((num_experts, capacity), dtype=jnp.int32)
  slot_valid = jnp.zeros((num_experts, capacity), dtype=jnp.bool_)
  if num_pairs > 0:
    choice_token_idx = jnp.repeat(
        jnp.arange(num_tokens, dtype=jnp.int32), top_k
    )
    choice_expert_idx = topk_indices_flat.reshape(num_pairs)
    choice_slot_idx = choice_slot_pos.reshape(num_pairs)
    choice_ok = choice_dispatched.reshape(num_pairs)

    target_e = jnp.where(choice_ok, choice_expert_idx, num_experts)
    target_c = jnp.where(choice_ok, choice_slot_idx, 0)
    gather_token_idx = gather_token_idx.at[target_e, target_c].set(
        choice_token_idx, mode='drop'
    )
    slot_valid = slot_valid.at[target_e, target_c].set(True, mode='drop')

  if num_tokens > 0:
    expert_in_vals = flat_x[gather_token_idx]
    expert_in_vals = jnp.where(
        slot_valid.reshape(
            (num_experts, capacity) + (1,) * len(in_channel_shape)
        ),
        expert_in_vals,
        0,
    )
  else:
    expert_in_vals = jnp.zeros(
        (num_experts, capacity) + in_channel_shape, dtype=flat_x.dtype
    )

  stacked_in = types.Sequence(
      expert_in_vals[:, jnp.newaxis, ...],
      slot_valid[:, jnp.newaxis, :],
  )

  def _eval_single(
      expert_layer: types.SequenceLayer,
      seq_in: types.Sequence,
  ) -> types.Sequence:
    return expert_layer.layer(
        seq_in, training=training, constants=_copy_constants(expert_constants)
    )

  metadata_params = {
      meta.MESH_AXIS: expert_mesh_axis,
      meta.AXIS_TYPE: meta.AxisType.STACKED,
  }
  vmapped = nn.vmap(
      _eval_single,
      variable_axes={True: 0},
      split_rngs={
          'params': initializing,
          nn.DenyList(('params',)): True,
      },
      in_axes=0,
      out_axes=0,
      axis_size=num_experts,
      spmd_axis_name=expert_mesh_axis,
      metadata_params=metadata_params,
  )

  def _check_params_only(tree: Any) -> Any:
    _validate_only_params(error_name, tree)
    return tree

  stacked_out = nn.map_variables(
      vmapped,
      mapped_collections=True,
      trans_in_fn=_check_params_only,
      trans_out_fn=_check_params_only,
      mutable=initializing,
  )(expert, stacked_in)
  expected_stacked_shape = (num_experts, 1, capacity) + output_channel_shape
  if stacked_out.shape != expected_stacked_shape:
    raise ValueError(
        f'{error_name}: Expert output shape {stacked_out.shape} does not match'
        f' expected {expected_stacked_shape}.'
    )

  if num_tokens == 0:
    return (
        jnp.zeros((0,) + output_channel_shape, dtype=jnp.dtype(acc_dtype)),
        valid_flat,
        choice_dispatched,
    )

  expert_out_vals = jnp.squeeze(stacked_out.values, axis=1)
  expert_out_mask = jnp.squeeze(stacked_out.mask, axis=1)
  safe_c = jnp.clip(choice_slot_pos, 0, capacity - 1)
  gathered_y = expert_out_vals[topk_indices_flat, safe_c]
  gathered_mask = expert_out_mask[topk_indices_flat, safe_c]

  choice_valid = jnp.logical_and(choice_dispatched, gathered_mask)
  # Choices dropped due to `capacity_factor` overflow (`choice_dispatched ==
  # False`) were never evaluated by an expert (their `gathered_mask` comes from
  # a clamped slot `safe_c` that may be an unused `False`-masked padding slot),
  # so default undispatched choices to `True` (the identity element of
  # `jnp.all`) rather than invalidating the token's output mask.
  out_valid_flat = jnp.logical_and(
      valid_flat,
      jnp.all(jnp.where(choice_dispatched, gathered_mask, True), axis=1),
  )

  out_rank = len(output_channel_shape)
  safe_y = jnp.where(
      choice_valid.reshape((num_tokens, top_k) + (1,) * out_rank),
      gathered_y.astype(acc_dtype),
      0,
  )
  safe_w = jnp.where(
      choice_valid, topk_weights_flat.astype(acc_dtype), 0
  ).reshape((num_tokens, top_k) + (1,) * out_rank)
  combined = jnp.sum(safe_y * safe_w, axis=1)
  return combined, out_valid_flat, choice_dispatched


def _run_experts_selected(
    expert: types.SequenceLayer,
    flat_x: jax.Array,
    valid_flat: jax.Array,
    topk_indices_flat: jax.Array,
    topk_weights_flat: jax.Array,
    *,
    output_channel_shape: types.Shape,
    acc_dtype: types.DType,
    training: bool,
    is_step: bool = False,
    expert_mesh_axis: str | None = None,
    expert_constants: types.Constants | None = None,
    layer_name: str | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Evaluates `expert` only on active `(token, expert)` pairs via parameter gather."""
  num_tokens = flat_x.shape[0]
  top_k = topk_indices_flat.shape[1]
  error_name = layer_name if layer_name is not None else expert.name
  choice_dispatched = jnp.broadcast_to(
      valid_flat[:, jnp.newaxis], (num_tokens, top_k)
  )
  if num_tokens == 0:
    return (
        jnp.zeros((0,) + output_channel_shape, dtype=jnp.dtype(acc_dtype)),
        valid_flat,
        choice_dispatched,
    )

  num_pairs = num_tokens * top_k
  pair_x = jnp.repeat(flat_x, top_k, axis=0)
  pair_valid = jnp.repeat(valid_flat, top_k, axis=0)
  pair_expert_idx = jnp.where(
      pair_valid, topk_indices_flat.reshape(num_pairs), 0
  )

  expert_metadata_params = {
      meta.MESH_AXIS: expert_mesh_axis,
      meta.AXIS_TYPE: meta.AxisType.STACKED,
  }
  gather_metadata_params = {
      meta.MESH_AXIS: None,
      meta.AXIS_TYPE: meta.AxisType.STACKED,
  }

  pair_in = types.Sequence(
      pair_x[:, jnp.newaxis, jnp.newaxis, ...],
      pair_valid[:, jnp.newaxis, jnp.newaxis],
  )

  def _eval_single(
      expert_layer: types.SequenceLayer,
      seq_in: types.Sequence,
  ) -> types.Sequence:
    constants = _copy_constants(expert_constants)
    if is_step:
      state = expert_layer.get_initial_state(
          seq_in.shape[0],
          seq_in.channel_spec,
          training=training,
          constants=_copy_constants(expert_constants),
      )
      assert not jax.tree.leaves(state)
      seq_out, state = expert_layer.step(
          seq_in, state, training=training, constants=constants
      )
      assert not jax.tree.leaves(state)
      return seq_out
    return expert_layer.layer(seq_in, training=training, constants=constants)

  vmapped_pairs = nn.vmap(
      _eval_single,
      variable_axes={'params': 0},
      split_rngs={nn.DenyList(('params',)): True},
      in_axes=0,
      out_axes=0,
      axis_size=num_pairs,
      metadata_params=gather_metadata_params,
  )

  def _trans_in_fn(tree: Any) -> Any:
    _validate_only_params(error_name, tree)
    if 'params' not in tree:
      return tree
    # Unbox before removing axis 0 so `AxisMetadata` (`CMSMeta` / `Partitioned`)
    # emits sharding constraints along `expert_mesh_axis` on the stacked
    # `[num_experts, ...]` weights prior to gathering.
    constrained = flax.core.meta.map_axis_meta(
        lambda m: m.replace_boxed(m.unbox()), tree['params']
    )
    removed = flax.core.meta.remove_axis(constrained, 0, expert_metadata_params)
    gathered = jax.tree.map(lambda a: a[pair_expert_idx], removed)
    return {
        'params': flax.core.meta.add_axis(gathered, 0, gather_metadata_params)
    }

  pair_out = nn.map_variables(
      vmapped_pairs,
      mapped_collections=True,
      trans_in_fn=_trans_in_fn,
  )(expert, pair_in)

  expected_pair_shape = (num_pairs, 1, 1) + output_channel_shape
  if pair_out.shape != expected_pair_shape:
    raise ValueError(
        f'{error_name}: Expert output shape {pair_out.shape} does not match'
        f' expected {expected_pair_shape}.'
    )

  out_rank = len(output_channel_shape)
  y_pairs = pair_out.values.reshape((num_tokens, top_k) + output_channel_shape)
  mask_pairs = pair_out.mask.reshape((num_tokens, top_k))
  choice_valid = jnp.logical_and(choice_dispatched, mask_pairs)
  out_valid_flat = jnp.logical_and(valid_flat, jnp.all(mask_pairs, axis=1))

  safe_y = jnp.where(
      choice_valid.reshape((num_tokens, top_k) + (1,) * out_rank),
      y_pairs.astype(acc_dtype),
      0,
  )
  safe_w = jnp.where(
      choice_valid, topk_weights_flat.astype(acc_dtype), 0
  ).reshape((num_tokens, top_k) + (1,) * out_rank)
  combined = jnp.sum(safe_y * safe_w, axis=1)
  return combined, out_valid_flat, choice_dispatched


class MixtureOfExperts(_MoEBase):
  """Sparse top-k Mixture of Experts combinator over a stateless pointwise layer.

  Lifts a single homogeneous `expert` `SequenceLayerConfig` across `num_experts`
  via `nn.vmap` (with `AxisType.STACKED` metadata and optional
  `expert_mesh_axis` SPMD sharding) without evaluating unselected experts
  densely:
  - When `capacity_factor` is `None` (default, dropless), gathers the
    `B * T * top_k` selected expert parameter slices and evaluates only the
    active `(token, expert)` pairs via `nn.vmap`, preserving exact
    `layer`/`step`, batching, and padding invariance (`verify_contract`).
  - When `capacity_factor` is set (e.g. `1.25`), scatters up to
    `ceil((B * T * top_k / num_experts) * capacity_factor)` tokens per expert
    into an in-place `[num_experts, capacity, ...]` buffer and evaluates
    `nn.vmap` without duplicating expert weights. Because capacity is sized and
    assigned across the flattened `[B, T]` batch, capacity-bounded mode is
    layer-only (`supports_step == False`, `receptive_field == (-inf, inf)`).

  Comparison with Other MoE Layers:
  - Use `MixtureOfExpertsMLP` when the routed experts are standard two-layer
    MLPs or gated MLP blocks on rank-3 `[B, T, D]` inputs: it avoids
    materializing per-token gathered weights by executing grouped matmuls
    directly via `jax.lax.ragged_dot`.
  - Use `MixtureOfExperts` when you need sparse top-k routing over an arbitrary
    stateless pointwise `SequenceLayer` (e.g., custom `Serial` blocks,
    `DenseShaped`, `Repeat`, or multi-axis channel shapes).
  - Use `DenseMixtureOfExperts` when experts are heterogeneous (different
    architectures per expert), stateful, causal/temporal, rate-changing
    (`output_ratio != 1`), or have non-zero latency, and evaluating all experts
    densely on every sequence is desired.

  Always-active shared experts (as in DeepSeekMoE / Qwen-MoE) can be composed
  by wrapping this layer alongside one or more shared expert layers in
  `sl.Parallel([moe_config, shared_config],
  combination=sl.CombinationMode.ADD)`.

  Emits are returned as
  `{'routing': MixtureOfExpertsEmits, 'router': router_emits, 'experts': ()}`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for MixtureOfExperts."""

    # Homogeneous `SequenceLayerConfig` template replicated across `num_experts`
    # independent parameter sets via `nn.vmap` (with axis 0 tagged
    # `AxisType.STACKED`). Must be stateless (`params`-only, empty initial
    # state), steppable (`supports_step == True`), pointwise in time
    # (`receptive_field == (0, 0)` or `None`), unit-rate (`output_ratio == 1`,
    # `block_size == 1`), and zero-latency.
    expert: types.SequenceLayerConfig
    # Total number of replicated routed experts (`>= 1`), corresponding to
    # leading axis 0 of each stacked expert parameter tensor.
    num_experts: int
    # Number of routed experts selected per valid timestep
    # (`1 <= top_k <= num_experts`).
    top_k: int
    # `SequenceLayerConfig` producing unnormalized floating-point routing logits
    # of channel shape `(num_experts,)` with `output_ratio == 1` and zero
    # latency (may be stateful or causal). Softmax is applied in at least
    # `float32`.
    router: types.SequenceLayerConfig
    # If `True`, divides the `top_k` selected softmax probabilities by their
    # per-token sum so active combining weights sum to 1 (note: when
    # `top_k == 1`, renormalized weights are constant `1.0`, so router
    # gradients require `renormalize_weights=False` or an auxiliary loss from
    # `emits['routing']`). If `False`, uses the raw softmax probabilities of
    # the selected experts (Switch Transformer gating).
    renormalize_weights: bool = False
    # Optional positive buffer scaling factor for bounded-capacity dispatch.
    # When `None` (default), uses dropless sparse dispatch over active
    # `(token, expert)` pairs (`supports_step == True`). When set, scatters up
    # to `max(1, ceil((B * T * top_k / num_experts) * capacity_factor))` tokens
    # per expert into a fixed `[num_experts, capacity, ...]` buffer without
    # duplicating expert weights, dropping overflow choices in flattened
    # `[B, T]` order (layer-only: `supports_step == False`,
    # `receptive_field == (-inf, inf)`).
    capacity_factor: float | None = None
    # Non-negative multiplicative uniform jitter amplitude `eps` applied to
    # router logits during training (`training=True` and not initializing),
    # multiplying logits by `Uniform(1 - eps, 1 + eps)` drawn from
    # `rng_collection`. Must be `0.0` when calling `step` with `training=True`.
    jitter_noise: float = 0.0
    # Name of the Flax RNG stream used to sample multiplicative router
    # `jitter_noise` when `training=True` and `jitter_noise > 0`.
    rng_collection: str = 'dropout'
    # Optional SPMD mesh axis name along which the leading `num_experts`
    # dimension (axis 0) of partitioned expert parameters is sharded.
    expert_mesh_axis: str | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      _validate_moe_config_common(
          num_experts=self.num_experts,
          top_k=self.top_k,
          capacity_factor=self.capacity_factor,
          jitter_noise=self.jitter_noise,
      )

    @override
    def make(self) -> 'MixtureOfExperts':
      return MixtureOfExperts(self, name=self.name)

  config: Config

  def _call_on_single_expert(
      self, fn: Callable[[types.SequenceLayer], Any]
  ) -> Any:
    """Evaluates `fn` on `self.expert` inside `nn.vmap` over `num_experts`."""
    initializing = self.is_initializing()
    results: list[Any] = []

    def _eval(expert_layer: types.SequenceLayer) -> tuple[()]:
      results.append(fn(expert_layer))
      return ()

    vmapped = nn.vmap(
        _eval,
        variable_axes={True: 0},
        split_rngs={
            'params': initializing,
            nn.DenyList(('params',)): True,
        },
        in_axes=None,
        out_axes=None,
        axis_size=self.config.num_experts,
        spmd_axis_name=self.config.expert_mesh_axis,
        metadata_params={
            meta.MESH_AXIS: self.config.expert_mesh_axis,
            meta.AXIS_TYPE: meta.AxisType.STACKED,
        },
    )

    def _check_params_only(tree: Any) -> Any:
      _validate_only_params(self.name, tree)
      return tree

    nn.map_variables(
        vmapped,
        mapped_collections=True,
        trans_in_fn=_check_params_only,
        trans_out_fn=_check_params_only,
        mutable=initializing,
    )(self.expert)
    return results[-1]

  @override
  def _run_with_experts(
      self, fn: Callable[[tuple[types.SequenceLayer, ...]], Any]
  ) -> Any:
    return self._call_on_single_expert(lambda e: fn((e,)))

  @override
  def setup(self) -> None:
    self.expert = self.config.expert.make()
    self._validate_pointwise_experts()
    self._setup_moe()

  @property
  @override
  def supports_step(self) -> bool:
    return self.config.capacity_factor is None and super().supports_step

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.capacity_factor is not None:
      return {0: (-math.inf, math.inf)}
    return super().receptive_field_per_step

  def _validate_expert_stateless(
      self,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None,
  ) -> None:
    expert_constants = _filter_sequence_constants(constants)

    def _check_stateless(expert_layer: types.SequenceLayer) -> None:
      expert_state = expert_layer.get_initial_state(
          1,
          input_spec,
          training=training,
          constants=_copy_constants(expert_constants),
      )
      if jax.tree.leaves(expert_state):
        raise ValueError(
            f'{self.name}: MixtureOfExperts expert must be stateless, got'
            f' non-empty initial state {expert_state!r}.'
        )

    self._call_on_single_expert(_check_stateless)

  @override
  def _get_expert_output_shape(
      self,
      input_shape: types.Shape,
      *,
      constants: types.Constants | None,
  ) -> types.Shape:
    expert_constants = _filter_sequence_constants(constants)
    return self._call_on_single_expert(
        lambda e: e.get_output_shape(input_shape, constants=expert_constants)
    )

  @override
  def _get_expert_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None,
  ) -> types.DType:
    expert_constants = _filter_sequence_constants(constants)
    return self._call_on_single_expert(
        lambda e: e.get_output_dtype(input_dtype, constants=expert_constants)
    )

  @override
  def _apply_experts_and_combine(
      self,
      x: types.Sequence,
      router_logits: types.Sequence,
      *,
      experts_state: types.State,
      training: bool,
      is_step: bool = False,
      with_emits: bool = False,
      constants: types.Constants | None,
  ) -> tuple[types.Sequence, types.State, types.Emits, types.Emits]:
    del experts_state
    self._validate_expert_stateless(
        x.channel_spec, training=training, constants=constants
    )
    output_channel_shape = self.get_output_shape(
        x.channel_shape, constants=constants
    )
    output_dtype = self.get_output_dtype(x.dtype, constants=constants)
    self._validate_batch_time_shapes(x, router_logits)

    valid_mask = utils.combine_mask(x.mask, router_logits.mask)
    logits_clean, topk_indices, topk_weights = self._compute_topk_routing(
        router_logits,
        valid_mask,
        training=training,
    )

    batch_size, time = x.shape[:2]
    num_tokens = batch_size * time
    in_channel_shape = x.channel_shape
    valid_flat = valid_mask.reshape(num_tokens)
    flat_x = jnp.where(
        valid_flat.reshape((num_tokens,) + (1,) * len(in_channel_shape)),
        x.values.reshape((num_tokens,) + in_channel_shape),
        0,
    )
    topk_indices_flat = topk_indices.reshape(num_tokens, self.config.top_k)
    topk_weights_flat = topk_weights.reshape(num_tokens, self.config.top_k)

    acc_dtype = jnp.result_type(topk_weights.dtype, output_dtype)
    expert_constants = _filter_sequence_constants(constants)

    if self.config.capacity_factor is not None:
      capacity = max(
          1,
          math.ceil(
              (max(1, num_tokens) * self.config.top_k / self.config.num_experts)
              * self.config.capacity_factor
          ),
      )
      routed_flat, out_valid_flat, dispatched_flat = _run_experts_capacity(
          self.expert,
          flat_x,
          valid_flat,
          topk_indices_flat,
          topk_weights_flat,
          num_experts=self.config.num_experts,
          capacity=capacity,
          output_channel_shape=output_channel_shape,
          acc_dtype=acc_dtype,
          training=training,
          expert_mesh_axis=self.config.expert_mesh_axis,
          expert_constants=expert_constants,
          layer_name=self.name,
      )
    elif self.is_initializing():
      routed_flat, out_valid_flat, dispatched_flat = _run_experts_capacity(
          self.expert,
          flat_x,
          valid_flat,
          topk_indices_flat,
          topk_weights_flat,
          num_experts=self.config.num_experts,
          capacity=max(1, num_tokens),
          output_channel_shape=output_channel_shape,
          acc_dtype=acc_dtype,
          training=training,
          expert_mesh_axis=self.config.expert_mesh_axis,
          expert_constants=expert_constants,
          layer_name=self.name,
      )
    else:
      routed_flat, out_valid_flat, dispatched_flat = _run_experts_selected(
          self.expert,
          flat_x,
          valid_flat,
          topk_indices_flat,
          topk_weights_flat,
          output_channel_shape=output_channel_shape,
          acc_dtype=acc_dtype,
          training=training,
          is_step=is_step,
          expert_mesh_axis=self.config.expert_mesh_axis,
          expert_constants=expert_constants,
          layer_name=self.name,
      )

    combined_acc = routed_flat.reshape(
        (batch_size, time) + output_channel_shape
    )
    output_mask = out_valid_flat.reshape(batch_size, time)
    output_seq = types.Sequence(combined_acc.astype(output_dtype), output_mask)
    if not with_emits:
      return output_seq, (), (), ()

    dispatched_mask = dispatched_flat.reshape(
        batch_size, time, self.config.top_k
    )
    routing_emits = MixtureOfExpertsEmits(
        router_logits=logits_clean,
        topk_indices=topk_indices,
        topk_weights=topk_weights,
        dispatched_mask=dispatched_mask,
        mask=valid_mask,
    )
    return output_seq, (), routing_emits, ()


def _expert_kernel_init(
    init_fn: nn.initializers.Initializer,
) -> nn.initializers.Initializer:
  """Initializes `[num_experts, fan_in, fan_out]` with 2D per-expert scaling."""

  def _init(
      key: jax.Array,
      shape: TypingSequence[int],
      dtype: Any = jnp.float32,
  ) -> jax.Array:
    num_experts, fan_in, fan_out = shape
    keys = jax.random.split(key, num_experts)
    return jax.vmap(lambda k: init_fn(k, (fan_in, fan_out), dtype))(keys)

  return _init


def _expert_gated_kernel_init(
    init_fn: nn.initializers.Initializer,
) -> nn.initializers.Initializer:
  """Initializes interleaved `[num_experts, fan_in, 2 * hidden]` `(feature, gate)`."""

  def _init(
      key: jax.Array,
      shape: TypingSequence[int],
      dtype: Any = jnp.float32,
  ) -> jax.Array:
    num_experts, fan_in, two_hidden = shape
    hidden = two_hidden // 2
    key_feature, key_gate = jax.random.split(key)
    feature_keys = jax.random.split(key_feature, num_experts)
    gate_keys = jax.random.split(key_gate, num_experts)
    feature = jax.vmap(lambda k: init_fn(k, (fan_in, hidden), dtype))(
        feature_keys
    )
    gate = jax.vmap(lambda k: init_fn(k, (fan_in, hidden), dtype))(gate_keys)
    # Interleave `(feature, gate)` per hidden channel (matching `GatedUnit`'s
    # `(feature, gate)` ordering) so tensor-parallel sharding along the last
    # axis keeps matching `feature` and `gate` slices co-located on every device
    # without cross-shard collectives.
    return jnp.stack([feature, gate], axis=-1).reshape(
        num_experts, fan_in, two_hidden
    )

  return _init


def _ragged_dot(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    precision: nn.linear.PrecisionLike,
    preferred_element_type: types.DType | None,
) -> jax.Array:
  """Executes `jax.lax.ragged_dot` with `vmap` and `jacrev` support."""
  # Unbatched forward and reverse-mode autodiff (`jax.grad`) lower directly to
  # `jax.lax.ragged_dot` and its `ragged_dot_general` transpose. Under
  # `jax.vmap` (including `jax.jacrev`, which `vmap`s the backward pass with
  # unbatched weights and `group_sizes`), `sequential_vmap` maps over the
  # batched axis via `jax.lax.map`, avoiding JAX's `ragged_dot` batching
  # limitation when any operand is unbatched or on TPU.

  def _raw_ragged_dot(l: jax.Array, r: jax.Array, gs: jax.Array) -> jax.Array:
    return jax.lax.ragged_dot(
        l,
        r,
        gs,
        precision=precision,
        preferred_element_type=preferred_element_type,
    )

  fwd_call = jax.custom_batching.sequential_vmap(_raw_ragged_dot)

  @jax.custom_batching.sequential_vmap
  def bwd_call(
      l: jax.Array,
      r: jax.Array,
      gs: jax.Array,
      g: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    _, pullback = jax.vjp(lambda l_, r_: _raw_ragged_dot(l_, r_, gs), l, r)
    return pullback(g)

  @jax.custom_vjp
  def ragged_dot_fn(l: jax.Array, r: jax.Array, gs: jax.Array) -> jax.Array:
    return fwd_call(l, r, gs)

  def ragged_dot_fwd(
      l: jax.Array, r: jax.Array, gs: jax.Array
  ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    return fwd_call(l, r, gs), (l, r, gs)

  def ragged_dot_bwd(
      res: tuple[jax.Array, jax.Array, jax.Array], g: jax.Array
  ) -> tuple[jax.Array, jax.Array, None]:
    l, r, gs = res
    d_l, d_r = bwd_call(l, r, gs, g)
    return d_l, d_r, None

  ragged_dot_fn.defvjp(ragged_dot_fwd, ragged_dot_bwd)
  return ragged_dot_fn(lhs, rhs, group_sizes)


class _ExpertProjection(nn.Module):
  """Parameter scope (`{'kernel', 'bias'}`) for a stacked expert projection."""

  num_experts: int
  in_features: int
  out_features: int
  use_bias: bool
  param_dtype: types.DType
  kernel_init: nn.initializers.Initializer
  bias_init: nn.initializers.Initializer
  kernel_sharding: types.Sharding | None
  bias_sharding: types.Sharding | None
  projectable: bool

  @nn.compact
  def __call__(self) -> tuple[jax.Array, jax.Array | None]:
    kernel_axes_types = (
        meta.AxisType.STACKED,
        meta.AxisType.FANIN,
        None,
    )
    bias_axes_types = (meta.AxisType.STACKED, None)
    k_init = utils.shard_initializer(
        self.kernel_init,
        self.kernel_sharding,
        projectable=self.projectable,
        axes_types=kernel_axes_types,
    )
    kernel = self.param(
        'kernel',
        k_init,
        (self.num_experts, self.in_features, self.out_features),
        self.param_dtype,
    )
    bias = None
    if self.use_bias:
      b_init = utils.shard_initializer(
          self.bias_init,
          self.bias_sharding,
          axes_types=bias_axes_types,
      )
      bias = self.param(
          'bias',
          b_init,
          (self.num_experts, self.out_features),
          self.param_dtype,
      )
    return kernel, bias


def _extract_active_mesh_axes(
    dim_spec: Any,
    abstract_mesh: jax.sharding.AbstractMesh,
) -> tuple[str, ...]:
  """Validates `dim_spec` against `abstract_mesh` and returns `size > 1` axes."""
  if dim_spec is None or dim_spec == jax.sharding.PartitionSpec.UNCONSTRAINED:
    return ()
  if isinstance(dim_spec, str):
    raw_axes: tuple[str, ...] = (dim_spec,)
  elif isinstance(dim_spec, TypingSequence) and all(
      isinstance(ax, str) for ax in dim_spec
  ):
    raw_axes = tuple(dim_spec)
  else:
    raise ValueError(
        'Expected dimension sharding to be str, Sequence[str], None, or'
        f' UNCONSTRAINED, got {dim_spec!r}.'
    )
  if len(set(raw_axes)) != len(raw_axes):
    raise ValueError(f'Duplicate mesh axis in dimension sharding {dim_spec!r}.')
  active: list[str] = []
  for ax in raw_axes:
    if ax not in abstract_mesh.axis_names:
      raise ValueError(
          f'Mesh axis {ax!r} in sharding {dim_spec!r} is not present in'
          f' active mesh {abstract_mesh.axis_names}.'
      )
    if abstract_mesh.shape[ax] > 1:
      active.append(ax)
  return tuple(active)


def _axes_to_spec_entry(axes: tuple[str, ...]) -> str | tuple[str, ...] | None:
  if not axes:
    return None
  if len(axes) == 1:
    return axes[0]
  return axes


def _resolve_batch_and_time_shard_map(
    activation_sharding: types.Sharding | None,
    batch_size: int,
    time: int,
) -> (
    tuple[
        jax.sharding.AbstractMesh,
        str | tuple[str, ...] | None,
        str | tuple[str, ...] | None,
        frozenset[str],
    ]
    | None
):
  """Resolves active `(batch, time)` mesh axes for per-shard MoE dispatch."""
  if activation_sharding is None:
    return None
  abstract_mesh = jax.sharding.get_abstract_mesh()
  if abstract_mesh.empty:
    return None

  batch_axes = _extract_active_mesh_axes(activation_sharding[0], abstract_mesh)
  time_axes = _extract_active_mesh_axes(activation_sharding[1], abstract_mesh)
  hidden_axes = _extract_active_mesh_axes(activation_sharding[2], abstract_mesh)
  all_active = (*batch_axes, *time_axes, *hidden_axes)
  if len(set(all_active)) != len(all_active):
    raise ValueError(
        'activation_sharding dimensions must not share active mesh axes, got'
        f' {activation_sharding!r} on mesh {abstract_mesh.shape}.'
    )
  if not batch_axes and not time_axes:
    return None

  batch_shards = math.prod(abstract_mesh.shape[a] for a in batch_axes)
  time_shards = math.prod(abstract_mesh.shape[a] for a in time_axes)
  if batch_size % batch_shards != 0 or time % time_shards != 0:
    raise ValueError(
        f'Sequence (batch, time) shape ({batch_size}, {time}) must be divisible'
        ' by activation_sharding (batch, time) mesh shards'
        f' ({batch_shards}, {time_shards}) for {activation_sharding=!r}.'
    )

  manual_axes = frozenset((*batch_axes, *time_axes))
  return (
      abstract_mesh,
      _axes_to_spec_entry(batch_axes),
      _axes_to_spec_entry(time_axes),
      manual_axes,
  )


def _constrain_hidden_activations(
    x: jax.Array,
    activation_sharding: types.Sharding | None,
) -> jax.Array:
  """Applies `activation_sharding[2]` along the trailing hidden axis of `x`."""
  if activation_sharding is None:
    return x
  abstract_mesh = jax.sharding.get_abstract_mesh()
  if abstract_mesh.empty:
    return x
  hidden_axes = _extract_active_mesh_axes(activation_sharding[2], abstract_mesh)
  if not hidden_axes:
    return x
  hidden_shards = math.prod(abstract_mesh.shape[a] for a in hidden_axes)
  if x.shape[-1] % hidden_shards != 0:
    raise ValueError(
        f'Intermediate hidden dimension {x.shape[-1]} must be divisible by'
        f' activation_sharding hidden mesh shards ({hidden_shards}) for'
        f' {activation_sharding=!r}.'
    )
  return sharding_lib.shard(x, (None, _axes_to_spec_entry(hidden_axes)))


# Internal hook allowing HLO lowering tests on CPU to trace native
# `jax.lax.ragged_all_to_all` rather than the pure-JAX CPU collective fallback
# (XLA:CPU lowers `@ragged_all_to_all` to StableHLO, though its runtime lacks a
# `kRaggedAllToAll` execution thunk).
_FORCE_NATIVE_RAGGED_ALL_TO_ALL = False


def _ragged_all_to_all(
    operand: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    *,
    axis_name: str | tuple[str, ...],
) -> jax.Array:
  """Executes `jax.lax.ragged_all_to_all` with a pure-JAX CPU fallback."""
  if _FORCE_NATIVE_RAGGED_ALL_TO_ALL:
    return jax.lax.ragged_all_to_all(
        operand,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        axis_name=axis_name,
    )

  num_slices = input_offsets.shape[0]
  ep_size = jax.lax.axis_size(axis_name)
  slices_per_device, rem = divmod(num_slices, ep_size)
  if rem != 0:
    raise ValueError(
        f'ragged_all_to_all slice count ({num_slices}) must be divisible by'
        f' axis_size ({ep_size}) for {axis_name=!r}.'
    )

  def _native_impl(
      op: jax.Array,
      out: jax.Array,
      in_off: jax.Array,
      s_sz: jax.Array,
      out_off: jax.Array,
      r_sz: jax.Array,
  ) -> jax.Array:
    return jax.lax.ragged_all_to_all(
        op,
        out,
        in_off,
        s_sz,
        out_off,
        r_sz,
        axis_name=axis_name,
    )

  def _cpu_impl(
      op: jax.Array,
      out: jax.Array,
      in_off: jax.Array,
      s_sz: jax.Array,
      out_off: jax.Array,
      r_sz: jax.Array,
  ) -> jax.Array:
    del s_sz  # Implied by `r_sz == all_to_all(s_sz)`.
    n_in = op.shape[0]
    m_out = out.shape[0]
    if n_in == 0 or m_out == 0:
      return out

    all_operands = jax.lax.all_gather(
        op, axis_name=axis_name, axis=0, tiled=False
    )
    input_offsets_ = jax.lax.all_to_all(
        in_off,
        axis_name=axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    output_offsets_ = jax.lax.all_to_all(
        out_off,
        axis_name=axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    src_indices = jnp.arange(num_slices, dtype=jnp.int32) // slices_per_device
    row_m = jnp.arange(m_out, dtype=jnp.int32)
    in_off_i32 = input_offsets_.astype(jnp.int32)
    out_off_i32 = output_offsets_.astype(jnp.int32)
    r_sz_i32 = r_sz.astype(jnp.int32)
    trailing_ones = (1,) * (op.ndim - 1)

    # Scan strictly over non-differentiable integer/boolean index maps rather
    # than float activations so `jax.lax.platform_dependent`'s merged branch
    # `_cond_partial_eval` saves zero per-slice scan residuals on TPU/GPU.
    def _update_index_map(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        slice_info: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
      cur_src_idx, cur_src_row, cur_covered = carry
      src_idx, slice_in_off, slice_out_off, sz = slice_info
      rel = row_m - slice_out_off
      in_range = jnp.logical_and(rel >= 0, rel < sz)
      src_row = jnp.clip(slice_in_off + rel, 0, n_in - 1)
      return (
          jnp.where(in_range, src_idx, cur_src_idx),
          jnp.where(in_range, src_row, cur_src_row),
          jnp.logical_or(cur_covered, in_range),
      ), None

    init_map = (
        jnp.zeros((m_out,), dtype=jnp.int32),
        jnp.zeros((m_out,), dtype=jnp.int32),
        jnp.zeros((m_out,), dtype=jnp.bool_),
    )
    (target_src_idx, target_src_row, covered), _ = jax.lax.scan(
        _update_index_map,
        init_map,
        (src_indices, in_off_i32, out_off_i32, r_sz_i32),
    )
    gathered = all_operands[target_src_idx, target_src_row]
    return jnp.where(
        covered.reshape((m_out,) + trailing_ones),
        gathered,
        out,
    )

  return jax.lax.platform_dependent(
      operand,
      output,
      input_offsets,
      send_sizes,
      output_offsets,
      recv_sizes,
      cpu=_cpu_impl,
      default=_native_impl,
  )


def _resolve_ep_axes(
    *,
    dense1_kernel_sharding: types.Sharding | None,
    dense2_kernel_sharding: types.Sharding | None,
    dense1_bias_sharding: types.Sharding | None,
    dense2_bias_sharding: types.Sharding | None,
    activation_sharding: types.Sharding | None,
    use_bias: bool,
    num_experts: int,
) -> tuple[str, ...]:
  """Validates and returns active expert-parallel mesh axes (`size > 1`)."""
  abstract_mesh = jax.sharding.get_abstract_mesh()
  if abstract_mesh.empty:
    return ()

  ep_axes_1 = (
      _extract_active_mesh_axes(dense1_kernel_sharding[0], abstract_mesh)
      if dense1_kernel_sharding is not None
      else ()
  )
  ep_axes_2 = (
      _extract_active_mesh_axes(dense2_kernel_sharding[0], abstract_mesh)
      if dense2_kernel_sharding is not None
      else ()
  )
  if ep_axes_1 != ep_axes_2:
    raise ValueError(
        'dense1_kernel_sharding[0] and dense2_kernel_sharding[0] must have'
        ' matching active expert-parallel mesh axes when'
        f" parallelism_strategy='ragged_all_to_all', got {ep_axes_1!r} vs"
        f' {ep_axes_2!r}.'
    )
  ep_axes = ep_axes_1

  if use_bias:
    for bias_field, bias_sharding in (
        ('dense1_bias_sharding', dense1_bias_sharding),
        ('dense2_bias_sharding', dense2_bias_sharding),
    ):
      if bias_sharding is not None:
        bias_ep_axes = _extract_active_mesh_axes(
            bias_sharding[0], abstract_mesh
        )
        if bias_ep_axes not in ((), ep_axes):
          raise ValueError(
              f'{bias_field}[0] active expert-parallel mesh axes'
              f' {bias_ep_axes!r} must match kernel expert axes {ep_axes!r}'
              ' (or be unsharded) when'
              " parallelism_strategy='ragged_all_to_all'."
          )

  if ep_axes:
    ep_shards = math.prod(abstract_mesh.shape[a] for a in ep_axes)
    if num_experts % ep_shards != 0:
      raise ValueError(
          f'num_experts ({num_experts}) must be divisible by'
          f' expert-parallel mesh shards ({ep_shards}) along {ep_axes!r}.'
      )
    batch_axes = (
        _extract_active_mesh_axes(activation_sharding[0], abstract_mesh)
        if activation_sharding is not None
        else ()
    )
    time_axes = (
        _extract_active_mesh_axes(activation_sharding[1], abstract_mesh)
        if activation_sharding is not None
        else ()
    )
    missing_ep = tuple(a for a in ep_axes if a not in (*batch_axes, *time_axes))
    if missing_ep:
      raise ValueError(
          f'Active expert-parallel mesh axes {ep_axes!r} from'
          ' dense1_kernel_sharding/dense2_kernel_sharding must partition'
          ' batch or time in activation_sharding when'
          " parallelism_strategy='ragged_all_to_all', got"
          f' {activation_sharding=!r} (missing {missing_ep!r}).'
      )

  return ep_axes


def _apply_sorted_expert_mlp(
    x_sorted: jax.Array,
    sorted_local_expert_ids: jax.Array,
    sorted_valid: jax.Array,
    group_sizes: jax.Array,
    kernel1: jax.Array,
    kernel2: jax.Array,
    bias1: jax.Array | None,
    bias2: jax.Array | None,
    *,
    local_num_experts: int,
    hidden_features: int,
    gated: bool,
    feature_activation: Callable[[jax.Array], jax.Array] | None,
    gate_activation: Callable[[jax.Array], jax.Array] | None,
    mlp_dtype: types.DType,
    precision: nn.linear.PrecisionLike,
    activation_sharding: types.Sharding | None,
) -> jax.Array:
  """Evaluates grouped `ragged_dot` MLP on expert-sorted rows."""
  num_rows = x_sorted.shape[0]
  safe_local_ids = jnp.minimum(sorted_local_expert_ids, local_num_experts - 1)

  h_sorted = _ragged_dot(
      x_sorted,
      kernel1,
      group_sizes,
      precision=precision,
      preferred_element_type=mlp_dtype,
  )
  if bias1 is not None:
    h_sorted = h_sorted + bias1[safe_local_ids]
  h_sorted = jnp.where(sorted_valid, h_sorted, 0)
  h_sorted = _constrain_hidden_activations(h_sorted, activation_sharding)

  if gated:
    feature_gate = h_sorted.reshape(num_rows, hidden_features, 2)
    # Use `jnp.split` (`lax.split`, whose VJP is `lax.concatenate`) rather
    # than `[..., 0]` / `[..., 1]` slicing (whose `lax.pad` VJP triggers an
    # LLVM X86 `v8bf16` instruction-selection crash on non-AVX512-BF16 CPUs).
    feature, gate = jnp.split(feature_gate, 2, axis=-1)
    feature = jnp.squeeze(feature, axis=-1)
    gate = jnp.squeeze(gate, axis=-1)
  else:
    feature = h_sorted
    gate = None
  if feature_activation is not None:
    feature = feature_activation(feature)
  if gate is not None:
    if gate_activation is not None:
      gate = gate_activation(gate)
    feature = feature * gate
  hidden = jnp.where(sorted_valid, feature.astype(mlp_dtype), 0)
  hidden = _constrain_hidden_activations(hidden, activation_sharding)

  y_sorted = _ragged_dot(
      hidden,
      kernel2,
      group_sizes,
      precision=precision,
      preferred_element_type=mlp_dtype,
  )
  if bias2 is not None:
    y_sorted = y_sorted + bias2[safe_local_ids]
  return jnp.where(sorted_valid, y_sorted, 0)


def _routed_mlp_forward(
    x_values: jax.Array,
    valid_mask: jax.Array,
    topk_indices: jax.Array,
    topk_weights: jax.Array,
    kernel1: jax.Array,
    kernel2: jax.Array,
    bias1: jax.Array | None,
    bias2: jax.Array | None,
    *,
    num_experts: int,
    top_k: int,
    hidden_features: int,
    features: int,
    gated: bool,
    feature_activation: Callable[[jax.Array], jax.Array] | None,
    gate_activation: Callable[[jax.Array], jax.Array] | None,
    mlp_dtype: types.DType,
    acc_dtype: types.DType,
    precision: nn.linear.PrecisionLike,
    activation_sharding: types.Sharding | None,
    ep_axis_name: str | tuple[str, ...] | None = None,
    ep_capacity_factor: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Executes local or `ragged_all_to_all` expert MLPs on one `(B, T)` shard."""
  batch_size, time, in_features = x_values.shape
  num_tokens = batch_size * time
  valid_flat = valid_mask.reshape(num_tokens)
  x_clean = jnp.where(
      valid_flat[:, jnp.newaxis],
      x_values.reshape(num_tokens, in_features),
      0,
  )
  x_clean, kernel1, kernel2, bias1, bias2 = nn.dtypes.promote_dtype(
      x_clean,
      kernel1,
      kernel2,
      bias1,
      bias2,
      dtype=mlp_dtype,
  )

  num_pairs = num_tokens * top_k
  x_pairs = jnp.repeat(x_clean, top_k, axis=0)
  pair_valid = jnp.repeat(valid_flat, top_k, axis=0)

  # Route invalid padding tokens to sentinel group `num_experts` so they sit
  # after all valid rows and are dropped by `jnp.bincount(..., length=E)`.
  expert_ids = jnp.where(
      pair_valid, topk_indices.reshape(num_pairs), num_experts
  )
  raw_send_sizes = jnp.bincount(expert_ids, length=num_experts).astype(
      jnp.int32
  )

  perm = jnp.argsort(expert_ids)
  x_sorted = x_pairs[perm]
  sorted_expert_ids = expert_ids[perm]
  inv_perm = jnp.argsort(perm)

  if ep_axis_name is None:
    if ep_capacity_factor is None:
      sorted_valid = (sorted_expert_ids < num_experts)[:, jnp.newaxis]
      y_sorted = _apply_sorted_expert_mlp(
          x_sorted,
          sorted_expert_ids,
          sorted_valid,
          raw_send_sizes,
          kernel1,
          kernel2,
          bias1,
          bias2,
          local_num_experts=num_experts,
          hidden_features=hidden_features,
          gated=gated,
          feature_activation=feature_activation,
          gate_activation=gate_activation,
          mlp_dtype=mlp_dtype,
          precision=precision,
          activation_sharding=activation_sharding,
      )
      dispatched_mask = jnp.broadcast_to(
          valid_mask[..., jnp.newaxis], (batch_size, time, top_k)
      )
    else:
      max_recv_tokens = num_tokens * min(top_k, num_experts)
      recv_buffer_size = max(
          1,
          min(max_recv_tokens, math.ceil(ep_capacity_factor * num_pairs)),
      )
      cum_start = jnp.cumsum(raw_send_sizes) - raw_send_sizes
      effective_sizes = jnp.clip(
          recv_buffer_size - cum_start, 0, raw_send_sizes
      )
      total_dispatched = jnp.sum(effective_sizes)
      capped_valid = (
          jnp.arange(recv_buffer_size, dtype=jnp.int32) < total_dispatched
      )[:, jnp.newaxis]
      y_capped = _apply_sorted_expert_mlp(
          x_sorted[:recv_buffer_size],
          sorted_expert_ids[:recv_buffer_size],
          capped_valid,
          effective_sizes,
          kernel1,
          kernel2,
          bias1,
          bias2,
          local_num_experts=num_experts,
          hidden_features=hidden_features,
          gated=gated,
          feature_activation=feature_activation,
          gate_activation=gate_activation,
          mlp_dtype=mlp_dtype,
          precision=precision,
          activation_sharding=activation_sharding,
      )
      y_sorted = jnp.pad(y_capped, ((0, num_pairs - recv_buffer_size), (0, 0)))
      sorted_dispatched = jnp.logical_and(
          sorted_expert_ids < num_experts,
          jnp.arange(num_pairs, dtype=jnp.int32) < total_dispatched,
      )
      dispatched_mask = sorted_dispatched[inv_perm].reshape(
          batch_size, time, top_k
      )
  else:
    ep_shards = jax.lax.axis_size(ep_axis_name)
    local_num_experts = num_experts // ep_shards

    input_offsets = jnp.cumsum(raw_send_sizes) - raw_send_sizes
    raw_send_sizes_2d = raw_send_sizes.reshape(ep_shards, local_num_experts)
    input_offsets_2d = input_offsets.reshape(ep_shards, local_num_experts)

    send_meta = jnp.stack([raw_send_sizes_2d, input_offsets_2d], axis=1)
    recv_meta = jax.lax.all_to_all(
        send_meta,
        axis_name=ep_axis_name,
        split_axis=0,
        concat_axis=0,
        tiled=True,
    )
    raw_recv_sizes_2d = recv_meta[:, 0, :]
    combine_output_offsets_2d = recv_meta[:, 1, :]

    max_recv_tokens = ep_shards * num_tokens * min(top_k, local_num_experts)
    if ep_capacity_factor is None:
      recv_buffer_size = max(1, max_recv_tokens)
      recv_sizes_2d = raw_recv_sizes_2d
    else:
      recv_buffer_size = max(
          1,
          min(max_recv_tokens, math.ceil(ep_capacity_factor * num_pairs)),
      )
      # Prioritize incoming slices starting from `ep_idx` so every EP shard
      # symmetrically prioritizes its own local tokens first under overflow.
      ep_idx = jax.lax.axis_index(ep_axis_name)
      shard_iota = jnp.arange(ep_shards, dtype=jnp.int32)
      rot_idx = (shard_iota + ep_idx) % ep_shards
      inv_rot_idx = (shard_iota + ep_shards - ep_idx) % ep_shards
      rotated = raw_recv_sizes_2d[rot_idx].reshape(-1)
      cum_start = jnp.cumsum(rotated) - rotated
      capped_rotated = jnp.clip(
          recv_buffer_size - cum_start, 0, rotated
      ).reshape(ep_shards, local_num_experts)
      recv_sizes_2d = capped_rotated[inv_rot_idx]

    local_expert_sizes = jnp.sum(recv_sizes_2d, axis=0)
    expert_starts = jnp.cumsum(local_expert_sizes) - local_expert_sizes
    within_expert_offsets = jnp.cumsum(recv_sizes_2d, axis=0) - recv_sizes_2d
    write_offsets_on_d = expert_starts[jnp.newaxis, :] + within_expert_offsets

    if ep_capacity_factor is None:
      output_offsets_2d = jax.lax.all_to_all(
          write_offsets_on_d,
          axis_name=ep_axis_name,
          split_axis=0,
          concat_axis=0,
          tiled=True,
      )
      send_sizes_2d = raw_send_sizes_2d
    else:
      reply_meta = jnp.stack([write_offsets_on_d, recv_sizes_2d], axis=1)
      sender_reply = jax.lax.all_to_all(
          reply_meta,
          axis_name=ep_axis_name,
          split_axis=0,
          concat_axis=0,
          tiled=True,
      )
      output_offsets_2d = sender_reply[:, 0, :]
      send_sizes_2d = sender_reply[:, 1, :]

    send_sizes_1d = send_sizes_2d.reshape(num_experts)
    recv_sizes_1d = recv_sizes_2d.reshape(num_experts)
    dispatch_in_offsets = jnp.where(send_sizes_1d > 0, input_offsets, 0)
    dispatch_out_offsets = jnp.where(
        send_sizes_1d > 0, output_offsets_2d.reshape(num_experts), 0
    )

    x_routed = _ragged_all_to_all(
        x_sorted,
        jnp.zeros((recv_buffer_size, in_features), dtype=x_sorted.dtype),
        dispatch_in_offsets,
        send_sizes_1d,
        dispatch_out_offsets,
        recv_sizes_1d,
        axis_name=ep_axis_name,
    )

    expert_ends = jnp.cumsum(local_expert_sizes)
    total_received = expert_ends[-1]
    row_idx = jnp.arange(recv_buffer_size, dtype=jnp.int32)
    routed_local_expert_ids = jnp.sum(
        row_idx[:, jnp.newaxis] >= expert_ends[jnp.newaxis, :], axis=-1
    )
    routed_valid = (row_idx < total_received)[:, jnp.newaxis]

    y_routed = _apply_sorted_expert_mlp(
        x_routed,
        routed_local_expert_ids,
        routed_valid,
        local_expert_sizes,
        kernel1,
        kernel2,
        bias1,
        bias2,
        local_num_experts=local_num_experts,
        hidden_features=hidden_features,
        gated=gated,
        feature_activation=feature_activation,
        gate_activation=gate_activation,
        mlp_dtype=mlp_dtype,
        precision=precision,
        activation_sharding=activation_sharding,
    )

    combine_in_offsets = jnp.where(
        recv_sizes_1d > 0, write_offsets_on_d.reshape(num_experts), 0
    )
    combine_out_offsets = jnp.where(
        recv_sizes_1d > 0, combine_output_offsets_2d.reshape(num_experts), 0
    )
    y_sorted = _ragged_all_to_all(
        y_routed,
        jnp.zeros((num_pairs, features), dtype=y_routed.dtype),
        combine_in_offsets,
        recv_sizes_1d,
        combine_out_offsets,
        send_sizes_1d,
        axis_name=ep_axis_name,
    )

    if ep_capacity_factor is None:
      dispatched_mask = jnp.broadcast_to(
          valid_mask[..., jnp.newaxis], (batch_size, time, top_k)
      )
    else:
      safe_e = jnp.minimum(sorted_expert_ids, num_experts - 1)
      within_group_pos = (
          jnp.arange(num_pairs, dtype=jnp.int32) - input_offsets[safe_e]
      )
      sorted_dispatched = jnp.logical_and(
          sorted_expert_ids < num_experts,
          within_group_pos < send_sizes_1d[safe_e],
      )
      dispatched_mask = sorted_dispatched[inv_perm].reshape(
          batch_size, time, top_k
      )

  y_pairs = y_sorted[inv_perm].reshape(batch_size, time, top_k, features)
  safe_weights = jnp.where(dispatched_mask, topk_weights.astype(acc_dtype), 0)
  weighted_y = y_pairs.astype(acc_dtype) * safe_weights[..., jnp.newaxis]
  return jnp.sum(weighted_y, axis=-2), dispatched_mask


class MixtureOfExpertsMLP(_MoEBase):
  """Sparse Mixture of Experts MLP layer via `ragged_dot`.

  Sorts the `B * T * top_k` selected `(token, expert)` pairs by expert ID
  (sending masked padding timesteps to a sentinel group excluded from
  `group_sizes`) and executes two grouped matrix multiplications using
  `jax.lax.ragged_dot`. Unlike dense einsum MoEs or parameter-gathering
  combinators, expert compute and activation memory scale as `O(B * T * top_k)`
  without materializing per-token weight copies, preserving exact
  `layer`/`step`,
  batching, and padding invariance by default (`ep_capacity_factor=None`).

  Comparison with Other MoE Layers:
  - Prefer `MixtureOfExpertsMLP` for standard two-layer gated or non-gated MLP
    experts on rank-3 `[B, T, D]` sequences.
  - Use `MixtureOfExperts` to lift an arbitrary stateless pointwise
    `SequenceLayerConfig` (or non-1D channel shape) across `num_experts`, or
    when per-expert `capacity_factor` token-dropping is desired.
  - Use `DenseMixtureOfExperts` when experts have heterogeneous architectures,
    recurrent/convolutional state, `output_ratio != 1`, or non-zero latency,
    and all experts should run densely on every sequence.

  Parallelism (`parallelism_strategy`):
  - `'all_gather_experts'` (default, FSDP + tensor-parallel): when
    `activation_sharding` `(batch_axis, time_axis, hidden_axis)` is set on an
    active mesh, `jax.shard_map` runs token sorting and `jax.lax.ragged_dot`
    locally on each `(batch_axis, time_axis)` shard while constraining
    intermediate activations along `hidden_axis`. Expert weights
    (`dense1_kernel_sharding`, `dense2_kernel_sharding`) enter `shard_map`
    unpartitioned on `(batch_axis, time_axis)`: if sharded across FSDP axes
    (e.g. `('data', None, 'model')` and `('data', 'model', None)`), XLA
    all-gathers a layer's expert weights per forward/remat pass and
    reduce-scatters parameter gradients in backward.
  - `'ragged_all_to_all'` (Megablox-style expert parallelism + optional
  FSDP/TP):
    keeps expert weights partitioned across the active expert-parallel (EP) mesh
    axes on axis 0 of `dense1_kernel_sharding` and `dense2_kernel_sharding`
    (`num_experts // EP` local experts per EP shard, without all-gathering
    expert weights along EP axes) and routes tokens directly to their owning EP
    shard's local expert group and back via `jax.lax.ragged_all_to_all`. Active
    EP axes must partition `batch_axis` or `time_axis` in `activation_sharding`
    (e.g. `activation_sharding=(('data', 'expert'), None, 'model')` with
    `dense1_kernel_sharding=('expert', None, 'model')` and
    `dense2_kernel_sharding=('expert', 'model', None)`). By default
    (`ep_capacity_factor=None`), allocates an exact dropless receive buffer of
    `EP * B_local * T_local * min(top_k, E_local)` rows per shard; setting
    `ep_capacity_factor` caps the receive buffer to
    `ceil(ep_capacity_factor * B_local * T_local * top_k)` rows and records any
    dropped overflow choices in `emits['routing'].dispatched_mask`.

  Always-active shared experts (as in DeepSeekMoE / Qwen-MoE) can be composed
  by wrapping this layer alongside one or more shared expert layers in
  `sl.Parallel([moe_config, shared_config],
  combination=sl.CombinationMode.ADD)`.

  Emits are returned as
  `{'routing': MixtureOfExpertsEmits, 'router': router_emits, 'experts': ()}`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for MixtureOfExpertsMLP."""

    # Total number of routed MLP experts (`>= 1`), corresponding to leading
    # axis 0 of the stacked 3D kernel tensors and 2D bias tensors.
    num_experts: int
    # Intermediate MLP hidden dimension `H` per expert (`>= 1`). When
    # `gated=True`, the first projection `kernel` under `dense1_name` has
    # trailing size `2 * hidden_features` with interleaved `(feature, gate)`
    # channels, reducing to `hidden_features` after gating; when `gated=False`,
    # it has trailing size `hidden_features`.
    hidden_features: int
    # Number of routed MLP experts selected per valid timestep
    # (`1 <= top_k <= num_experts`).
    top_k: int
    # `SequenceLayerConfig` producing unnormalized floating-point routing logits
    # of channel shape `(num_experts,)` with `output_ratio == 1` and zero
    # latency (may be stateful or causal). Softmax is applied in at least
    # `float32`.
    router: types.SequenceLayerConfig
    # Output channel dimension `D_out` (`>= 1`) of each routed MLP expert. If
    # `None`, defaults to the input channel dimension `D_in` (`x.shape[-1]`).
    features: int | None = None
    # If `True`, divides the `top_k` selected softmax probabilities by their
    # per-token sum so active combining weights sum to 1. If `False`, weights
    # selected expert outputs by their raw softmax probabilities.
    renormalize_weights: bool = False
    # Non-negative multiplicative uniform jitter amplitude `eps` applied to
    # router logits during training (`training=True` and not initializing),
    # multiplying logits by `Uniform(1 - eps, 1 + eps)` drawn from
    # `rng_collection`. Must be `0.0` when calling `step` with `training=True`.
    jitter_noise: float = 0.0
    # Name of the Flax RNG stream used to sample multiplicative router
    # `jitter_noise` when `training=True` and `jitter_noise > 0`.
    rng_collection: str = 'dropout'
    # If `True` (default), uses a gated MLP architecture
    # `dense2(feature_activation(feature) * gate_activation(gate))` with fused
    # interleaved `(feature, gate)` weights under `dense1_name` (matching
    # `GatedUnit`'s `(feature, gate)` ordering and activation semantics,
    # interleaved so tensor-parallel sharding along axis `-1` co-locates
    # matching `feature` and `gate` channels without cross-shard collectives).
    # If `False`, uses a standard two-layer MLP
    # `dense2(feature_activation(dense1(x)))` and requires
    # `gate_activation=None`.
    gated: bool = True
    # Optional elementwise activation function applied to the `feature` branch
    # when `gated=True` or to `dense1(x)` when `gated=False` (`None` applies the
    # identity, matching `GatedUnit.Config.feature_activation`).
    feature_activation: Callable[[jax.Array], jax.Array] | None = None
    # Optional elementwise activation function applied to the `gate` branch when
    # `gated=True` (`None` applies the identity for bilinear gating, matching
    # `GatedUnit.Config.gate_activation`). Defaults to `jax.nn.silu`. Must be
    # `None` when `gated=False`.
    gate_activation: Callable[[jax.Array], jax.Array] | None = jax.nn.silu
    # Whether to add per-expert learnable `'bias'` vectors under `dense1_name`
    # and `dense2_name`.
    use_bias: bool = False
    # The dtype of the layer's computations. Controls routed MLP activations
    # and `ragged_dot` preferred element type; if `None`, promotes input and
    # `param_dtype`. Router softmax and final expert accumulation always run in
    # at least `float32` before casting to the output dtype.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations. Forwarded to
    # `jax.lax.ragged_dot` for both `dense1` and `dense2` matmuls.
    precision: nn.linear.PrecisionLike = None
    # 2D `nn.initializers.Initializer` for `params[dense1_name]['kernel']`,
    # applied independently per expert over `(in_features, hidden_features)`
    # slices (and per `(feature, gate)` branch when `gated=True`) via `jax.vmap`
    # so 3D stacked expert kernels preserve 2D fan-in variance scaling rather
    # than shrinking variance by `1 / num_experts`.
    dense1_kernel_init: nn.initializers.Initializer = (
        nn.linear.default_kernel_init
    )
    # 2D `nn.initializers.Initializer` for `params[dense2_name]['kernel']`,
    # applied independently per expert over `(hidden_features, features)` slices
    # via `jax.vmap` so 3D stacked expert kernels preserve 2D fan-in variance
    # scaling rather than shrinking variance by `1 / num_experts`.
    dense2_kernel_init: nn.initializers.Initializer = (
        nn.linear.default_kernel_init
    )
    # Initializer for `params[dense1_name]['bias']` when `use_bias=True`.
    dense1_bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Initializer for `params[dense2_name]['bias']` when `use_bias=True`.
    dense2_bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional length-3 sharding specification `(expert_axis, in_axis,
    # hidden_axis)` for `params[dense1_name]['kernel']` (`[num_experts,
    # in_features, 2 * hidden_features]` when `gated=True`, or `[num_experts,
    # in_features, hidden_features]` when `gated=False`), annotated with
    # `(AxisType.STACKED, AxisType.FANIN, None)`.
    dense1_kernel_sharding: types.Sharding | None = None
    # Optional length-3 sharding specification `(expert_axis, hidden_axis,
    # out_axis)` for `params[dense2_name]['kernel']` (`[num_experts,
    # hidden_features, features]`), annotated with
    # `(AxisType.STACKED, AxisType.FANIN, None)`.
    dense2_kernel_sharding: types.Sharding | None = None
    # Optional length-2 sharding specification `(expert_axis, hidden_axis)` for
    # `params[dense1_name]['bias']` when `use_bias=True`, annotated with
    # `(AxisType.STACKED, None)`.
    dense1_bias_sharding: types.Sharding | None = None
    # Optional length-2 sharding specification `(expert_axis, out_axis)` for
    # `params[dense2_name]['bias']` when `use_bias=True`, annotated with
    # `(AxisType.STACKED, None)`.
    dense2_bias_sharding: types.Sharding | None = None
    # Optional length-3 sharding specification `(batch_axis, time_axis,
    # hidden_axis)` for the intermediate activations in between `dense1_name`
    # and `dense2_name` (input and output sequence shardings should be applied
    # outside this layer). Partitions token sorting and `ragged_dot` execution
    # locally per `(batch_axis, time_axis)` shard via `jax.shard_map` (avoiding
    # a global `B * T * top_k` all-gather across data-parallel devices) and
    # constrains the intermediate hidden dimension along `hidden_axis`.
    activation_sharding: types.Sharding | None = None
    # Distributed execution strategy on an active mesh: `'all_gather_experts'`
    # (default) passes expert weights unpartitioned along `(batch_axis,
    # time_axis)` into `jax.shard_map` for FSDP + TP; `'ragged_all_to_all'`
    # keeps expert weights sharded along active axis-0 mesh axes of
    # `dense1_kernel_sharding` / `dense2_kernel_sharding` (which must partition
    # `batch_axis` or `time_axis` in `activation_sharding`) and routes tokens
    # across expert-parallel shards via `jax.lax.ragged_all_to_all`.
    parallelism_strategy: Literal['all_gather_experts', 'ragged_all_to_all'] = (
        'all_gather_experts'
    )
    # Optional positive finite scaling factor capping the per-shard
    # `ragged_all_to_all` receive buffer to
    # `max(1, min(EP * B_local * T_local * min(top_k, E_local),
    # ceil(ep_capacity_factor * B_local * T_local * top_k)))` rows when
    # `parallelism_strategy == 'ragged_all_to_all'`. When `None` (default),
    # allocates the exact zero-drop worst-case buffer (`supports_step == True`).
    # When set, overflow choices are dropped and reported in
    # `emits['routing'].dispatched_mask` (layer-only: `supports_step == False`,
    # `receptive_field == (-inf, inf)`). On TPU, prefer dyadic factors (e.g.
    # `1.25`, `1.5`) so `ceil(ep_capacity_factor * B_local * T_local * top_k)`
    # stays a multiple of 128 and avoids XLA layout-padding temporaries.
    ep_capacity_factor: float | None = None
    # Whether to mark the stacked expert projection kernels (`dense1_name` and
    # `dense2_name`) as `projectable` in `meta.Partitioned` metadata.
    projectable: bool = True
    # Parameter scope name for the first expert linear projection
    # (`{'kernel', 'bias'}`).
    dense1_name: str = 'dense1'
    # Parameter scope name for the second expert linear projection
    # (`{'kernel', 'bias'}`).
    dense2_name: str = 'dense2'
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      _validate_moe_config_common(
          num_experts=self.num_experts,
          top_k=self.top_k,
          capacity_factor=None,
          jitter_noise=self.jitter_noise,
      )
      if self.hidden_features <= 0:
        raise ValueError(
            f'hidden_features must be positive, got {self.hidden_features}.'
        )
      if self.features is not None and self.features <= 0:
        raise ValueError(
            f'features must be positive when set, got {self.features}.'
        )
      if not self.gated and self.gate_activation is not None:
        raise ValueError(
            'gate_activation must be None when gated=False; set'
            ' feature_activation instead.'
        )
      if not self.dense1_name:
        raise ValueError('dense1_name must be non-empty.')
      if not self.dense2_name:
        raise ValueError('dense2_name must be non-empty.')
      if self.dense1_name == self.dense2_name:
        raise ValueError(
            'dense1_name and dense2_name must be distinct, got'
            f' {self.dense1_name!r}.'
        )
      if self.parallelism_strategy not in (
          'all_gather_experts',
          'ragged_all_to_all',
      ):
        raise ValueError(
            "parallelism_strategy must be 'all_gather_experts' or"
            f" 'ragged_all_to_all', got {self.parallelism_strategy!r}."
        )
      if self.ep_capacity_factor is not None:
        if self.parallelism_strategy != 'ragged_all_to_all':
          raise ValueError(
              'ep_capacity_factor requires parallelism_strategy='
              f"'ragged_all_to_all', got {self.parallelism_strategy!r}."
          )
        if (
            not math.isfinite(self.ep_capacity_factor)
            or self.ep_capacity_factor <= 0.0
        ):
          raise ValueError(
              'ep_capacity_factor must be finite and positive when set, got'
              f' {self.ep_capacity_factor}.'
          )
      for sharding_field, expected_ndim in (
          ('dense1_kernel_sharding', 3),
          ('dense2_kernel_sharding', 3),
          ('dense1_bias_sharding', 2),
          ('dense2_bias_sharding', 2),
          ('activation_sharding', 3),
      ):
        val = getattr(self, sharding_field)
        if val is not None:
          object.__setattr__(
              self,
              sharding_field,
              _normalize_sharding_spec(
                  sharding_field, val, expected_ndim=expected_ndim
              ),
          )

    @override
    def make(self) -> 'MixtureOfExpertsMLP':
      return MixtureOfExpertsMLP(self, name=self.name)

  config: Config

  @override
  def _run_with_experts(
      self, fn: Callable[[tuple[types.SequenceLayer, ...]], Any]
  ) -> Any:
    return fn((_POINTWISE_EXPERT,))

  @override
  def setup(self) -> None:
    self._validate_pointwise_experts()
    self._setup_moe()

  @property
  @override
  def supports_step(self) -> bool:
    return self.config.ep_capacity_factor is None and super().supports_step

  @functools.cached_property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    if self.config.ep_capacity_factor is not None:
      return {0: (-math.inf, math.inf)}
    return super().receptive_field_per_step

  @nn.nowrap
  @override
  def _get_expert_output_shape(
      self,
      input_shape: types.Shape,
      *,
      constants: types.Constants | None,
  ) -> types.Shape:
    del constants
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          f'{self.name}: MixtureOfExpertsMLP requires rank-1 channel shape'
          f' (rank-3 sequence [B, T, D]), got {input_shape=}.'
      )
    features = self.config.features or input_shape[0]
    return (features,)

  @nn.nowrap
  @override
  def _get_expert_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None,
  ) -> types.DType:
    del constants
    if not utils.is_floating(jnp.dtype(input_dtype)):
      raise ValueError(
          f'{self.name}: MixtureOfExpertsMLP requires a floating-point input'
          f' dtype, got {input_dtype=}.'
      )
    dtype = utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )
    if not utils.is_floating(jnp.dtype(dtype)):
      raise ValueError(
          f'{self.name}: MixtureOfExpertsMLP output dtype must be'
          f' floating-point, got {dtype}.'
      )
    return dtype

  @nn.compact
  def _apply_routed_mlp(
      self,
      x_values: jax.Array,
      valid_mask: jax.Array,
      topk_indices: jax.Array,
      topk_weights: jax.Array,
      *,
      acc_dtype: types.DType,
  ) -> tuple[jax.Array, jax.Array]:
    if x_values.ndim != 3:
      raise ValueError(
          f'{self.name}: MixtureOfExpertsMLP requires rank-3 [B, T, D] input,'
          f' got {x_values.shape=}.'
      )
    batch_size, time, in_features = x_values.shape
    features = self.config.features or in_features
    hidden_features = self.config.hidden_features
    num_experts = self.config.num_experts
    top_k = self.config.top_k

    dense1_dim = 2 * hidden_features if self.config.gated else hidden_features
    base_dense1_init = (
        _expert_gated_kernel_init(self.config.dense1_kernel_init)
        if self.config.gated
        else _expert_kernel_init(self.config.dense1_kernel_init)
    )
    kernel1, bias1 = _ExpertProjection(
        num_experts=num_experts,
        in_features=in_features,
        out_features=dense1_dim,
        use_bias=self.config.use_bias,
        param_dtype=self.config.param_dtype,
        kernel_init=base_dense1_init,
        bias_init=self.config.dense1_bias_init,
        kernel_sharding=self.config.dense1_kernel_sharding,
        bias_sharding=self.config.dense1_bias_sharding,
        projectable=self.config.projectable,
        name=self.config.dense1_name,
    )()
    kernel2, bias2 = _ExpertProjection(
        num_experts=num_experts,
        in_features=hidden_features,
        out_features=features,
        use_bias=self.config.use_bias,
        param_dtype=self.config.param_dtype,
        kernel_init=_expert_kernel_init(self.config.dense2_kernel_init),
        bias_init=self.config.dense2_bias_init,
        kernel_sharding=self.config.dense2_kernel_sharding,
        bias_sharding=self.config.dense2_bias_sharding,
        projectable=self.config.projectable,
        name=self.config.dense2_name,
    )()

    ep_axes: tuple[str, ...] = ()
    if self.config.parallelism_strategy == 'ragged_all_to_all':
      ep_axes = _resolve_ep_axes(
          dense1_kernel_sharding=self.config.dense1_kernel_sharding,
          dense2_kernel_sharding=self.config.dense2_kernel_sharding,
          dense1_bias_sharding=self.config.dense1_bias_sharding,
          dense2_bias_sharding=self.config.dense2_bias_sharding,
          activation_sharding=self.config.activation_sharding,
          use_bias=self.config.use_bias,
          num_experts=num_experts,
      )

    if batch_size == 0 or time == 0:
      return (
          jnp.zeros((batch_size, time, features), dtype=jnp.dtype(acc_dtype)),
          jnp.zeros((batch_size, time, top_k), dtype=jnp.bool_),
      )

    ep_axis_name = _axes_to_spec_entry(ep_axes)
    mlp_dtype = utils.get_promoted_dtype(
        x_values.dtype,
        self.config.param_dtype,
        dtype=self.config.compute_dtype,
    )
    forward_fn = functools.partial(
        _routed_mlp_forward,
        num_experts=num_experts,
        top_k=top_k,
        hidden_features=hidden_features,
        features=features,
        gated=self.config.gated,
        feature_activation=self.config.feature_activation,
        gate_activation=self.config.gate_activation,
        mlp_dtype=mlp_dtype,
        acc_dtype=acc_dtype,
        precision=self.config.precision,
        activation_sharding=self.config.activation_sharding,
        ep_axis_name=ep_axis_name,
        ep_capacity_factor=self.config.ep_capacity_factor,
    )

    shard_info = _resolve_batch_and_time_shard_map(
        self.config.activation_sharding,
        batch_size,
        time,
    )
    if shard_info is not None:
      abstract_mesh, batch_spec, time_spec, manual_axes = shard_info
      p = jax.sharding.PartitionSpec
      kernel_spec = (
          p(ep_axis_name, None, None) if ep_axis_name is not None else p()
      )
      bias_spec = p(ep_axis_name, None) if ep_axis_name is not None else p()
      in_specs = (
          p(batch_spec, time_spec, None),
          p(batch_spec, time_spec),
          p(batch_spec, time_spec, None),
          p(batch_spec, time_spec, None),
          kernel_spec,
          kernel_spec,
          bias_spec if bias1 is not None else None,
          bias_spec if bias2 is not None else None,
      )
      return jax.shard_map(
          forward_fn,
          mesh=abstract_mesh,
          in_specs=in_specs,
          out_specs=(
              p(batch_spec, time_spec, None),
              p(batch_spec, time_spec, None),
          ),
          axis_names=manual_axes,
          check_vma=False,
      )(
          x_values,
          valid_mask,
          topk_indices,
          topk_weights,
          kernel1,
          kernel2,
          bias1,
          bias2,
      )

    return forward_fn(
        x_values,
        valid_mask,
        topk_indices,
        topk_weights,
        kernel1,
        kernel2,
        bias1,
        bias2,
    )

  @override
  def _apply_experts_and_combine(
      self,
      x: types.Sequence,
      router_logits: types.Sequence,
      *,
      experts_state: types.State,
      training: bool,
      is_step: bool = False,
      with_emits: bool = False,
      constants: types.Constants | None,
  ) -> tuple[types.Sequence, types.State, types.Emits, types.Emits]:
    del experts_state, is_step
    output_dtype = self.get_output_dtype(x.dtype, constants=constants)
    self._validate_batch_time_shapes(x, router_logits)

    valid_mask = utils.combine_mask(x.mask, router_logits.mask)
    logits_clean, topk_indices, topk_weights = self._compute_topk_routing(
        router_logits,
        valid_mask,
        training=training,
    )

    acc_dtype = jnp.result_type(topk_weights.dtype, output_dtype)
    combined_acc, dispatched_mask = self._apply_routed_mlp(
        x.values,
        valid_mask,
        topk_indices,
        topk_weights,
        acc_dtype=acc_dtype,
    )

    output_seq = types.Sequence(combined_acc.astype(output_dtype), valid_mask)
    if not with_emits:
      return output_seq, (), (), ()

    routing_emits = MixtureOfExpertsEmits(
        router_logits=logits_clean,
        topk_indices=topk_indices,
        topk_weights=topk_weights,
        dispatched_mask=dispatched_mask,
        mask=valid_mask,
    )
    return output_seq, (), routing_emits, ()


class DenseMixtureOfExperts(_MoEBase):
  """Dense soft-routed Mixture of Experts combinator over arbitrary layers.

  Evaluates *every* expert in `layers` on the full input sequence
  (`O(len(layers))` expert compute) and combines their outputs per output
  timestep via a softmax over the router's unnormalized floating-point logits
  (`channel_shape == (len(layers),)`). Both the router softmax and the weighted
  sum of expert outputs run in at least `float32` before casting back to the
  promoted expert output dtype.

  Comparison with Sparse MoE Layers (`MixtureOfExperts` /
  `MixtureOfExpertsMLP`):
  - `DenseMixtureOfExperts` takes an explicit sequence of `layers` that may be
    **heterogeneous** (e.g., mixing `Conv1D`, `LSTM`, `Attention`, and `Dense`
    experts), **stateful / causal / temporal**, **rate-changing**
    (`output_ratio != 1`), or have **non-zero input/output latency** (provided
    all experts and `router` share matching `output_ratio`, `input_latency`,
    `output_latency`, and expert output channel shape), and preserves each
    expert's own parameter scope (or `share_scope`) and `emits['experts']`.
  - `MixtureOfExperts` and `MixtureOfExpertsMLP` instead stack homogeneous,
    stateless, unit-rate, zero-latency pointwise experts along a leading
    `num_experts` parameter axis and evaluate only the `top_k` selected experts
    per token (`O(B * T * top_k)` compute) via `nn.vmap` or
    `jax.lax.ragged_dot`.

  Emits are returned as
  `{'routing': MixtureOfExpertsEmits, 'router': router_emits, 'experts':
  expert_emits}`.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for DenseMixtureOfExperts."""

    # Non-empty sequence of expert `SequenceLayerConfig`s (`len(layers) >= 1`)
    # evaluated densely on every input sequence. Experts may have heterogeneous
    # architectures, recurrent or convolutional state, non-unit `output_ratio`,
    # or non-zero latency, as long as all experts and `router` agree on
    # `output_ratio`, `input_latency`, and `output_latency`, and all experts
    # produce the same output channel shape.
    layers: TypingSequence[types.SequenceLayerConfig]
    # `SequenceLayerConfig` producing unnormalized floating-point routing logits
    # with channel shape `(len(layers),)` and the same `output_ratio` and
    # input/output latency as `layers`. Softmax is applied over the channel
    # dimension in at least `float32`.
    router: types.SequenceLayerConfig
    # If `True`, or a sequence of booleans for each layer in `layers`, shares
    # this `DenseMixtureOfExperts` module's Flax parameter scope with the
    # corresponding child layer so `DenseMixtureOfExperts` does not add an extra
    # nesting level in the parameter tree. Conflicting child parameter names
    # raise `flax.errors.NameInUseError`; no parameter sharing occurs.
    share_scope: bool | TypingSequence[bool] = False
    # Non-negative multiplicative uniform jitter amplitude `eps` applied to
    # router logits during training (`training=True` and not initializing),
    # multiplying logits by `Uniform(1 - eps, 1 + eps)` drawn from
    # `rng_collection`. Must be `0.0` when calling `step` with `training=True`.
    jitter_noise: float = 0.0
    # Name of the Flax RNG stream used to sample multiplicative router
    # `jitter_noise` when `training=True` and `jitter_noise > 0`.
    rng_collection: str = 'dropout'
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      # Use hashable types for sequences.
      object.__setattr__(self, 'layers', tuple(self.layers))
      if not isinstance(self.share_scope, bool):
        object.__setattr__(self, 'share_scope', tuple(self.share_scope))
      _validate_moe_config_common(
          num_experts=len(self.layers),
          top_k=len(self.layers),
          capacity_factor=None,
          jitter_noise=self.jitter_noise,
      )

    @override
    def make(self) -> 'DenseMixtureOfExperts':
      return DenseMixtureOfExperts(self, name=self.name)

  config: Config

  @property
  @override
  def _num_experts(self) -> int:
    return len(self.layers)

  @override
  def _run_with_experts(
      self, fn: Callable[[tuple[types.SequenceLayer, ...]], Any]
  ) -> Any:
    return fn(self.layers)

  @override
  def setup(self) -> None:
    self.layers = tuple(l.make() for l in self.config.layers)
    utils.setup_shared_scope(self, self.layers, self.config.share_scope)
    self._setup_moe()

  @override
  def _get_expert_output_shape(
      self,
      input_shape: types.Shape,
      *,
      constants: types.Constants | None,
  ) -> types.Shape:
    output_shapes = [
        child_layer.get_output_shape(
            input_shape, constants=_copy_constants(constants)
        )
        for child_layer in self.layers
    ]
    if len(set(output_shapes)) != 1:
      raise ValueError(
          f'{self.name}: DenseMixtureOfExperts output shapes must be the same.'
          f' {output_shapes=}'
      )
    return output_shapes[0]

  @override
  def _get_expert_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None,
  ) -> types.DType:
    dtype = self.layers[0].get_output_dtype(
        input_dtype, constants=_copy_constants(constants)
    )
    for child_layer in self.layers[1:]:
      # Output dtype is determined by the experts only, matching Parallel.
      dtype = jnp.result_type(
          dtype,
          child_layer.get_output_dtype(
              input_dtype, constants=_copy_constants(constants)
          ),
      )
    return dtype

  @override
  def _get_experts_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None,
  ) -> tuple[types.State, ...]:
    layer_states: list[types.State] = []
    for child_layer in self.layers:
      if child_layer.supports_step:
        layer_states.append(
            child_layer.get_initial_state(
                batch_size,
                input_spec,
                training=training,
                constants=_copy_constants(constants),
            )
        )
      else:
        layer_states.append(())
    return tuple(layer_states)

  @override
  def _validate_experts_step_state(self, experts_state: types.State) -> None:
    if not isinstance(experts_state, (tuple, list)) or (
        len(self.layers) != len(experts_state)
    ):
      raise ValueError(
          f'{type(self)=} {self.path=} received unexpected state structure:'
          f' {len(self.layers)=} != {len(experts_state)=}: {experts_state=}'
      )

  @override
  def _apply_experts_and_combine(
      self,
      x: types.Sequence,
      router_logits: types.Sequence,
      *,
      experts_state: types.State,
      training: bool,
      is_step: bool = False,
      with_emits: bool = False,
      constants: types.Constants | None,
  ) -> tuple[types.Sequence, types.State, types.Emits, types.Emits]:
    expert_outputs: list[types.Sequence] = []
    new_layer_states: list[types.State] = []
    expert_emits: dict[str, types.Emits] = {}

    if is_step:
      assert isinstance(experts_state, (tuple, list))
      for child_layer, layer_state in zip(
          self.layers, experts_state, strict=True
      ):
        if with_emits:
          y_i, next_state, emits_i = child_layer.step_with_emits(
              x,
              layer_state,
              training=training,
              constants=_copy_constants(constants),
          )
          assert child_layer.name is not None
          utils.insert_with_unique_key(expert_emits, child_layer.name, emits_i)
        else:
          y_i, next_state = child_layer.step(
              x,
              layer_state,
              training=training,
              constants=_copy_constants(constants),
          )
        expert_outputs.append(y_i)
        new_layer_states.append(next_state)
    else:
      for child_layer in self.layers:
        if with_emits:
          y_i, emits_i = child_layer.layer_with_emits(
              x, training=training, constants=_copy_constants(constants)
          )
          assert child_layer.name is not None
          utils.insert_with_unique_key(expert_emits, child_layer.name, emits_i)
        else:
          y_i = child_layer.layer(
              x, training=training, constants=_copy_constants(constants)
          )
        expert_outputs.append(y_i)

    for y_i in expert_outputs:
      if y_i.shape[:2] != router_logits.shape[:2]:
        raise ValueError(
            f'{self.name}: Expert output {y_i.shape=} batch/time dimensions do'
            f' not match router output {router_logits.shape=}.'
        )

    valid_mask = utils.combine_mask(
        router_logits.mask, *(y_i.mask for y_i in expert_outputs)
    )
    logits_clean, router_probs = self._prepare_router_logits(
        router_logits, valid_mask, training=training
    )

    output_shapes = [y_i.channel_shape for y_i in expert_outputs]
    if len(set(output_shapes)) != 1:
      raise ValueError(
          f'{self.name}: DenseMixtureOfExperts output shapes must be the same.'
          f' {output_shapes=}'
      )
    output_dtype = jnp.result_type(*(y_i.dtype for y_i in expert_outputs))
    if not (
        utils.is_floating(output_dtype)
        or jnp.issubdtype(output_dtype, jnp.complexfloating)
    ):
      raise ValueError(
          f'{self.name}: Expert output dtype must be floating-point or'
          f' complex, got {output_dtype}.'
      )

    acc_dtype = jnp.result_type(router_probs.dtype, output_dtype)
    unstacked_weights = jnp.unstack(router_probs.astype(acc_dtype), axis=-1)

    values = None
    for y_i, router_weight in zip(
        expert_outputs, unstacked_weights, strict=True
    ):
      expanded_mask = jnp.reshape(
          valid_mask, valid_mask.shape + (1,) * (y_i.ndim - 2)
      )
      expanded_weight = jnp.reshape(
          router_weight, router_weight.shape + (1,) * (y_i.ndim - 2)
      )
      y_clean = jnp.where(expanded_mask, y_i.values, 0)
      weighted_y = y_clean.astype(acc_dtype) * expanded_weight
      values = weighted_y if values is None else values + weighted_y

    assert values is not None
    output_seq = types.Sequence(values.astype(output_dtype), valid_mask)
    if not with_emits:
      return output_seq, tuple(new_layer_states), (), ()

    num_experts = self._num_experts
    topk_indices, topk_weights = _select_topk(
        logits_clean,
        router_probs,
        valid_mask,
        top_k=num_experts,
        renormalize_weights=False,
    )
    dispatched_mask = jnp.broadcast_to(
        valid_mask[..., jnp.newaxis],
        router_logits.shape[:2] + (num_experts,),
    )
    routing_emits = MixtureOfExpertsEmits(
        router_logits=logits_clean,
        topk_indices=topk_indices,
        topk_weights=topk_weights,
        dispatched_mask=dispatched_mask,
        mask=valid_mask,
    )
    return output_seq, tuple(new_layer_states), routing_emits, expert_emits
