# Copyright 2024 Google LLC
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
"""Normalization layers."""

# pylint: disable=abstract-method,abstract-class-instantiated

import abc
from collections.abc import Sequence
import dataclasses
from typing import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import meta
from sequence_layers.jax import typing as jt
from sequence_layers.jax import utils
from sequence_layers.jax._src import dataclass_repr
from sequence_layers.jax._src import types
from sequence_layers.specs._src import normalization as spec

__all__ = (
    # go/keep-sorted start
    'BatchNormalization',
    'GroupNormalization',
    'InstanceNormalization',
    'L2Normalize',
    'L2WeightNormalization',
    'LayerNormalization',
    'RMSNormalization',
    'SpectralWeightNormalization',
    'WeightNormalization',
    # go/keep-sorted end
)


def _guard_against_excess_precision(x: jax.Array) -> jax.Array:
  """Guards against "excess precision" introduced by XLA fusions."""
  finfo = jnp.finfo(x.dtype)  # jnp important!
  return jax.lax.reduce_precision(x, finfo.nexp, finfo.nmant)


def _validate_floating_dtype(
    input_dtype: types.DType, layer_name: str
) -> types.DType:
  """Validates that input_dtype is a real floating-point dtype."""
  if not utils.is_floating(input_dtype):
    raise ValueError(
        f'{layer_name} requires a floating-point input dtype, got'
        f' {input_dtype=}.'
    )
  return input_dtype


def _validate_and_normalize_axes(
    axes: int | list[int] | tuple[int, ...],
    input_shape: Sequence[int | None],
) -> tuple[int, ...]:
  """Normalizes user-provided axes and checks batch/time are not specified."""
  raw_axes = (axes,) if isinstance(axes, int) else tuple(axes)
  if not raw_axes:
    raise ValueError(f'Normalization axes must not be empty. Got: {axes}')
  normalized_axes = set()
  for axis in raw_axes:
    if axis < 0:
      axis += len(input_shape)
    if axis < 0 or axis > len(input_shape) - 1:
      raise ValueError(
          f'Axis out of range {axis=} for {axes=} with {input_shape=}.'
      )
    if axis in normalized_axes:
      raise ValueError(f'Duplicate normalization axis {axis} in {axes=}.')
    normalized_axes.add(axis)
  resolved = tuple(sorted(normalized_axes))
  for axis in resolved:
    if axis in (0, 1):
      raise ValueError(
          'Normalizing over the batch or time dimension is '
          f'not allowed. Got: {axes}'
      )
    if input_shape[axis] is not None and input_shape[axis] <= 0:
      raise ValueError(
          f'Normalization axis {axis} must have positive size, got'
          f' {input_shape=}.'
      )
  return resolved


def _zero_gradient_helper(
    forward_fn: Callable[..., tuple[jt.AnyPyTree, jt.AnyPyTree]],
    *args: jt.AnyPyTree,
) -> jt.AnyPyTree:
  """Wrap forward_fn's gradient with safety checks that zero gradient.

  Args:
    forward_fn: The function to be wrapped with a custom gradient. The function
      returns a two-tuple of PyTrees (output, should_zero_gradient), where
      should_zero_gradient is a PyTree matching the structure of the *args
      array, indicating whether the pointwise gradient flowing to that argument
      should be zeroed.
    *args: The arguments to pass to forward_fn.

  Returns:
    Returns the first tuple element in the two-tuple return value of
    forward_fn(*args).
  """

  @jax.custom_vjp
  def forward_fn_custom_vjp(*args):
    values, _ = forward_fn(*args)
    return values

  def fwd(*args):
    values, vjp_fn, should_zero_gradients = jax.vjp(
        forward_fn, *args, has_aux=True
    )
    return values, (vjp_fn, should_zero_gradients)

  def bwd(residuals, input_gradients: jt.AnyPyTree) -> jt.AnyPyTree:
    vjp_fn, should_zero_gradients = residuals
    grads = vjp_fn(input_gradients)

    def maybe_zero_gradient(
        grad: jax.Array | types.Sequence, should_zero_gradient: jax.Array
    ):
      jnp.broadcast_shapes(grad.shape, should_zero_gradient.shape)
      if should_zero_gradient.ndim != grad.ndim:
        raise ValueError(
            f'Expected {should_zero_gradient.shape=} to be the same size is'
            f' {grad.shape=}.'
        )
      if isinstance(grad, types.Sequence):
        grad = grad.apply_values_masked(
            lambda g: jnp.where(should_zero_gradient, jnp.zeros_like(g), g)
        )
      else:
        grad = jnp.where(should_zero_gradient, jnp.zeros_like(grad), grad)
      return grad

    return jax.tree.map(
        maybe_zero_gradient,
        grads,
        should_zero_gradients,
        is_leaf=lambda x: isinstance(x, types.Sequence),
    )

  forward_fn_custom_vjp.defvjp(fwd, bwd)

  return forward_fn_custom_vjp(*args)


class L2Normalize(
    types.PreservesType,
    types.StatelessPointwise,
    spec.L2Normalize[types.Sequence, types.ChannelSpec],
):
  """L2 normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.L2Normalize.Config):
    """Config for L2Normalize."""

    axis: int | types.ShapeLike = -1
    epsilon: float = 1e-12
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    def make(self) -> 'L2Normalize':
      return L2Normalize(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    _validate_and_normalize_axes(self.config.axis, (None, None) + input_shape)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    reduction_axes = _validate_and_normalize_axes(self.config.axis, x.shape)

    @utils.maybe_in_at_least_fp32(True)
    def reductions(values: jax.Array) -> jax.Array:
      def forward_fn(values: jax.Array) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
        squared_sum = jnp.sum(
            jnp.square(values), axis=reduction_axes, keepdims=True
        )
        normed = values * jax.lax.rsqrt(squared_sum + self.config.epsilon)

        # Guard against blowup from all-zero inputs.
        should_zero_gradient = squared_sum == 0

        return normed, (should_zero_gradient,)

      return _zero_gradient_helper(forward_fn, values)

    y = reductions(x.values)

    # Normalization leaves padded regions unmasked.
    return types.Sequence(y, x.mask)


class LayerNormalization(
    types.PreservesType,
    types.StatelessPointwise,
    spec.LayerNormalization[types.Sequence, types.ChannelSpec],
):
  """Applies layer normalization to input sequences."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.LayerNormalization.Config):
    """Config for LayerNormalization."""

    axis: int | types.ShapeLike = -1
    epsilon: float = 1e-6
    use_bias: bool = True
    use_scale: bool = True
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    reductions_in_at_least_fp32: bool = True
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, guards against "excess precision" introduced by XLA fusions in
    # the backward pass. Equivalent to --noxla_allow_excess_precision but only
    # for the input to this layer.
    guard_against_excess_precision: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    def make(self) -> 'LayerNormalization':
      return LayerNormalization(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    _validate_and_normalize_axes(self.config.axis, (None, None) + input_shape)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    reduction_axes = _validate_and_normalize_axes(self.config.axis, x.shape)

    if self.config.guard_against_excess_precision:
      x = x.apply_values_masked(_guard_against_excess_precision)

    feature_shape = [1] * x.ndim
    reduced_feature_shape = []
    for ax in reduction_axes:
      feature_shape[ax] = x.shape[ax]
      reduced_feature_shape.append(x.shape[ax])

    @utils.maybe_in_at_least_fp32(self.config.reductions_in_at_least_fp32)
    def reductions(values: jax.Array) -> jax.Array:

      def forward_fn(values: jax.Array) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
        # Since layer normalization does not operate over batch and time, we can
        # skip masking the moment calculation.
        mean = jnp.mean(values, axis=reduction_axes, keepdims=True)
        variance = jnp.mean(
            jnp.square(values - mean), axis=reduction_axes, keepdims=True
        )
        # TODO(rryan): Evaluate the flax approach of applying scale before
        # broadcasting.
        normed = (values - mean) * jax.lax.rsqrt(variance + self.config.epsilon)

        # Guard against blowup from all-zero inputs.
        should_zero_gradient = variance == 0

        return normed, (should_zero_gradient,)

      return _zero_gradient_helper(forward_fn, values)

    y = reductions(x.values)

    # Apply scale and bias.
    if self.config.use_scale:
      scale_init = utils.shard_initializer(
          self.config.scale_init,
          self.config.sharding,
          labels=[meta.IS_NORMALIZER],
      )
      scale = self.param(
          'scale',
          scale_init,
          reduced_feature_shape,
          self.config.param_dtype,
      ).astype(y.dtype)
      y *= jnp.reshape(scale, feature_shape)

    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.sharding
      )
      y += jnp.reshape(
          self.param(
              'bias',
              bias_init,
              reduced_feature_shape,
              self.config.param_dtype,
          ).astype(y.dtype),
          feature_shape,
      )

    # Normalization leaves padded regions unmasked.
    return types.Sequence(y, x.mask)


def rms_normalize(
    values: jax.Array,
    *,
    axes: int | tuple[int, ...] = -1,
    epsilon: float = 1e-6,
    reductions_in_at_least_fp32: bool = True,
    guard_against_excess_precision: bool = False,
) -> jax.Array:
  """RMS-normalizes values over axes, without a scale.

  Args:
    values: The values to normalize.
    axes: The axes to normalize over.
    epsilon: Small constant added to the mean square for numerical stability.
    reductions_in_at_least_fp32: Whether to compute in at least float32. The
      result is cast back to the input dtype.
    guard_against_excess_precision: If true, guards against "excess precision"
      introduced by XLA fusions in the backward pass.

  Returns:
    The normalized values, with the gradient zeroed for all-zero inputs.
  """
  if guard_against_excess_precision:
    values = _guard_against_excess_precision(values)

  @utils.maybe_in_at_least_fp32(reductions_in_at_least_fp32)
  def reductions(values: jax.Array) -> jax.Array:

    def forward_fn(values: jax.Array) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
      mean_square = jnp.mean(jnp.square(values), axis=axes, keepdims=True)
      normed = values * jax.lax.rsqrt(mean_square + epsilon)

      # Guard against blowup from all-zero inputs.
      should_zero_gradient = mean_square == 0

      return normed, (should_zero_gradient,)

    return _zero_gradient_helper(forward_fn, values)

  return reductions(values)


class RMSNormalization(
    types.PreservesType,
    types.StatelessPointwise,
    spec.RMSNormalization[types.Sequence, types.ChannelSpec],
):
  """A simplified version of LayerNormalization used in T5.

  No mean statistics or offset terms are included.

  Implementation follows:
  google3/third_party/tensorflow_models/official/nlp/modeling/models/t5.py

  As in flax.linen.RMSNorm, reductions are performed in at least float32 unless
  reductions_in_at_least_fp32=False. This is a difference with respect to many
  common RMSNorm implementations (e.g. Praxis). If interoperability is required,
  consider turning this off.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.RMSNormalization.Config):
    """Config for RMSNormalization."""

    axis: int | types.ShapeLike = -1
    epsilon: float = 1e-6
    use_scale: bool = True
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    reductions_in_at_least_fp32: bool = True
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, guards against "excess precision" introduced by XLA fusions in
    # the backward pass. Equivalent to --noxla_allow_excess_precision but only
    # for the input to this layer.
    guard_against_excess_precision: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    def make(self) -> 'RMSNormalization':
      return RMSNormalization(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    _validate_and_normalize_axes(self.config.axis, (None, None) + input_shape)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    reduction_axes = _validate_and_normalize_axes(
        self.config.axis, x.values.shape
    )

    feature_shape = [1] * x.values.ndim
    reduced_feature_shape = []
    for ax in reduction_axes:
      feature_shape[ax] = x.values.shape[ax]
      reduced_feature_shape.append(x.values.shape[ax])

    # Since RMS normalization does not operate over batch and time, we can skip
    # masking the moment calculation.
    y = rms_normalize(
        x.values,
        axes=reduction_axes,
        epsilon=self.config.epsilon,
        reductions_in_at_least_fp32=self.config.reductions_in_at_least_fp32,
        guard_against_excess_precision=(
            self.config.guard_against_excess_precision
        ),
    )

    # Apply scale and bias.
    if self.config.use_scale:
      scale_init = utils.shard_initializer(
          self.config.scale_init,
          self.config.sharding,
          labels=[meta.IS_NORMALIZER],
      )
      y *= jnp.reshape(
          self.param(
              'scale',
              scale_init,
              reduced_feature_shape,
              self.config.param_dtype,
          ).astype(y.dtype),
          feature_shape,
      )

    # Normalization leaves padded regions unmasked.
    return types.Sequence(y, x.mask)


class BatchNormalization(
    types.PreservesType,
    types.StatelessPointwise,
    spec.BatchNormalization[types.Sequence, types.ChannelSpec],
):
  """Applies batch normalization to the channels dimensions of input sequences.

  In training mode this layer computes statistics from valid sequence timesteps
  and uses a cross-replica sum when running under pmap.

  Step-wise training is not supported, since it cannot be made identical to
  layer-wise training (it's not causal, since it relies on statistics of future
  timesteps). When not training, the calculation performed by this layer is
  causal, since it only relies on statistics learned in training.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.BatchNormalization.Config):
    """Batch normalization config."""

    axis: int = -1
    momentum: float = 0.99
    epsilon: float = 0.001
    use_bias: bool = True
    use_scale: bool = True
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    use_fast_variance: bool = True
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, guards against "excess precision" introduced by XLA fusions in
    # the backward pass. Equivalent to --noxla_allow_excess_precision but only
    # for the input to this layer.
    guard_against_excess_precision: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    def make(self) -> 'BatchNormalization':
      return BatchNormalization(self, name=self.name)

  config: Config

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    _validate_and_normalize_axes([self.config.axis], (None, None) + input_shape)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    # There are too many caveats that prevent this from being correct. Just
    # disallow it.
    if training:
      raise ValueError(
          'Step-wise training is not supported for BatchNormalization.'
      )
    return self.layer(x, training=training, constants=constants), state

  @nn.compact
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    (axis,) = _validate_and_normalize_axes([self.config.axis], x.shape)

    scale_init = utils.shard_initializer(
        self.config.scale_init,
        self.config.sharding,
        labels=[meta.IS_NORMALIZER],
    )
    bias_init = utils.shard_initializer(
        self.config.bias_init, self.config.sharding
    )

    if self.config.guard_against_excess_precision:
      x = x.apply_values_masked(_guard_against_excess_precision)

    bn = nn.BatchNorm(
        use_running_average=None,
        axis=axis,
        momentum=self.config.momentum,
        epsilon=self.config.epsilon,
        dtype=x.dtype,
        param_dtype=self.config.param_dtype,
        use_bias=self.config.use_bias,
        use_scale=self.config.use_scale,
        bias_init=bias_init,
        scale_init=scale_init,
        use_fast_variance=self.config.use_fast_variance,
        name=self.config.name,
    )
    use_running_average = not training or x.values.size == 0
    is_updating_stats = not use_running_average and not self.is_initializing()
    if is_updating_stats:
      prev_mean = bn.get_variable('batch_stats', 'mean')
      prev_var = bn.get_variable('batch_stats', 'var')
    else:
      prev_mean = None
      prev_var = None

    expanded_mask = x.expanded_mask()
    has_valid = jnp.any(x.mask)
    x_vals = x.values if use_running_average else x.mask_invalid().values
    safe_mask = (
        expanded_mask
        if use_running_average
        else jnp.where(has_valid, expanded_mask, True)
    )
    y = bn(x_vals, use_running_average=use_running_average, mask=safe_mask)
    if prev_mean is not None and prev_var is not None:
      bn.put_variable(
          'batch_stats',
          'mean',
          jnp.where(
              has_valid, bn.get_variable('batch_stats', 'mean'), prev_mean
          ),
      )
      bn.put_variable(
          'batch_stats',
          'var',
          jnp.where(has_valid, bn.get_variable('batch_stats', 'var'), prev_var),
      )
    # Normalization leaves padded regions unmasked.
    return types.Sequence(y, x.mask)


def _cumulative_masked_moments_streaming(
    inputs: types.Sequence,
    reduction_axes: list[int],
    cumulative_axis: int,
    accum_sum_v: jax.Array,
    accum_count_v: jax.Array,
    accum_sum_vv: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Compute the moments of inputs/input_lengths over reduction_axes.

  This implementation follows Babelfish's in:
  google3/third_party/py/lingvo/core/bn_layers.py

  Args:
    inputs: A [batch_size, time, ...] sequence.
    reduction_axes: The axes to reduce over for computing the moments.
    cumulative_axis: If non-None, accumulates moments along this axis. Must not
      be an axis in reduction_axes.
    accum_sum_v: Streaming accumulator for sum_v.
    accum_count_v: Streaming accumulator for count_v.
    accum_sum_vv: Streaming accumulator for sum_vv.

  Returns:
    means: The means of inputs along the axes indicated in
      reduction_axes. For example, if the input is [a, b, c, d] and
      reduction_axes is [0, 1, 3], means's shape is [1, 1, c, 1].
    variances: The variance of inputs along the axes indicated in
      reduction_axes. For example, if the input is [a, b, c, d] and
      reduction_axes is [0, 1, 3], variance's shape is [1, 1, c, 1].
    accum_sum_v: Streaming accumulator for sum_v.
    accum_count_v: Streaming accumulator for count_v.
    accum_sum_vv: Streaming accumulator for sum_vv.
  """
  # Mask input if it isn't already.
  inputs = inputs.mask_invalid()
  mask = inputs.expanded_mask()
  assert accum_sum_v.shape[cumulative_axis] == 1
  assert accum_count_v.shape[cumulative_axis] == 1
  assert accum_sum_vv.shape[cumulative_axis] == 1
  sum_v = jnp.sum(inputs.values, reduction_axes, keepdims=True)
  count_v = jnp.sum(mask, reduction_axes, keepdims=True)

  # Multiply counts by non-batch/time reduction dimensions. This is more
  # efficient than broadcast the count_v sum above to the shape of inputs.
  non_batch_time_axes = [a for a in reduction_axes if a not in (0, 1)]
  if non_batch_time_axes:
    counts_multiplier = np.prod(
        [inputs.shape[ax] for ax in non_batch_time_axes]
    )
    count_v *= jnp.array(counts_multiplier, dtype=count_v.dtype)

  # Broadcast add the accumulators to the cumsum of the input timesteps.
  sum_v = accum_sum_v + jnp.cumsum(sum_v, axis=cumulative_axis)
  count_v = accum_count_v + jnp.cumsum(count_v, axis=cumulative_axis)

  # Keep the total sum/count up to the end of this chunk as the accumulator
  # state.
  accum_sum_v = jax.lax.slice_in_dim(
      sum_v, -1, limit_index=None, axis=cumulative_axis
  )
  accum_count_v = jax.lax.slice_in_dim(
      count_v, -1, limit_index=None, axis=cumulative_axis
  )

  count_v = jnp.maximum(count_v, 1.0)
  mean = sum_v / count_v
  sum_vv = jnp.sum(
      jnp.where(mask, jnp.square(inputs.values - mean), 0),
      reduction_axes,
      keepdims=True,
  )
  # Broadcast add the accumulators to the cumsum of the input timesteps.
  sum_vv = accum_sum_vv + jnp.cumsum(sum_vv, axis=cumulative_axis)

  # Keep the total sum/count up to the end of this chunk as the accumulator
  # state.
  accum_sum_vv = jax.lax.slice_in_dim(
      sum_vv, -1, limit_index=None, axis=cumulative_axis
  )

  variance = sum_vv / count_v
  return mean, variance, accum_sum_v, accum_count_v, accum_sum_vv


def _masked_moments(
    inputs: types.Sequence,
    reduction_axes: list[int],
    cumulative_axis: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Compute the moments of inputs/input_lengths over reduction_axes.

  This implementation follows Babelfish's in:
  google3/third_party/py/lingvo/core/bn_layers.py

  Args:
    inputs: A [batch_size, time, ...] sequence.
    reduction_axes: The axes to reduce over for computing the moments.
    cumulative_axis: If non-None, accumulates moments along this axis. Must not
      be an axis in reduction_axes.

  Returns:
    means: The means of inputs along the axes indicated in
      reduction_axes. For example, if the input is [a, b, c, d] and
      reduction_axes is [0, 1, 3], means's shape is [1, 1, c, 1].
    variances: The variance of inputs along the axes indicated in
      reduction_axes. For example, if the input is [a, b, c, d] and
      reduction_axes is [0, 1, 3], variance's shape is [1, 1, c, 1].
  """
  # Mask input if it isn't already.
  inputs = inputs.mask_invalid()
  mask = inputs.expanded_mask()
  if cumulative_axis is not None:
    assert cumulative_axis not in reduction_axes

  sum_v = jnp.sum(inputs.values, reduction_axes, keepdims=True)
  count_v = jnp.sum(mask, reduction_axes, keepdims=True)

  # Multiply counts by non-batch/time reduction dimensions. This is more
  # efficient than broadcast the count_v sum above to the shape of inputs.
  non_batch_time_axes = [a for a in reduction_axes if a not in (0, 1)]
  if non_batch_time_axes:
    counts_multiplier = np.prod(
        [inputs.shape[ax] for ax in non_batch_time_axes]
    )
    count_v *= jnp.array(counts_multiplier, dtype=count_v.dtype)

  if cumulative_axis is not None:
    sum_v = jnp.cumsum(sum_v, axis=cumulative_axis)
    count_v = jnp.cumsum(count_v, axis=cumulative_axis)

  count_v = jnp.maximum(count_v, 1.0)
  mean = sum_v / count_v
  sum_vv = jnp.sum(
      jnp.where(mask, jnp.square(inputs.values - mean), 0),
      reduction_axes,
      keepdims=True,
  )
  if cumulative_axis is not None:
    sum_vv = jnp.cumsum(sum_vv, axis=cumulative_axis)

  variance = sum_vv / count_v
  return mean, variance


class GroupNormalization(
    types.PreservesType,
    types.StatelessPointwise,
    spec.GroupNormalization[types.Sequence, types.ChannelSpec],
):
  """Applies group normalization to input sequences.

  https://arxiv.org/abs/1803.08494
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GroupNormalization.Config):
    """Config for GroupNormalization."""

    num_groups: int
    axis: int = -1
    epsilon: float = 1e-6
    cumulative: bool = False
    use_bias: bool = True
    use_scale: bool = True
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, guards against "excess precision" introduced by XLA fusions in
    # the backward pass. Equivalent to --noxla_allow_excess_precision but only
    # for the input to this layer.
    guard_against_excess_precision: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.num_groups <= 0:
        raise ValueError(f'{self.num_groups=} must be positive.')
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    def make(self) -> 'GroupNormalization':
      if self.num_groups <= 0:
        raise ValueError(f'{self.num_groups=} must be positive.')
      return GroupNormalization(self, name=self.name)

  config: Config

  @property
  def supports_step(self) -> bool:
    return self.config.cumulative

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (-np.inf, 0 if self.config.cumulative else np.inf)}

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    (axis,) = _validate_and_normalize_axes(
        [self.config.axis], (None, None) + input_shape
    )
    axis_size = input_shape[axis - 2]
    if axis_size % self.config.num_groups != 0:
      raise ValueError(
          f'Input channel shape ({input_shape}) axis={axis} must be'
          f' divisible by {self.config.num_groups}'
      )
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if not self.supports_step:
      raise ValueError(
          'Step-wise processing requires cumulative mode for'
          ' GroupNormalization.'
      )
    assert self.config.cumulative
    (axis,) = _validate_and_normalize_axes(
        [self.config.axis], (None, None) + input_spec.shape
    )

    input_shape = (batch_size, 1) + input_spec.shape
    axis_size = input_shape[axis]
    if axis_size % self.config.num_groups != 0:
      raise ValueError(
          f'Input shape ({input_shape}) axis={axis} must be'
          f' divisible by {self.config.num_groups}'
      )

    group_size = axis_size // self.config.num_groups

    outer_indices, _, inner_indices = np.split(
        input_shape, indices_or_sections=[axis, axis + 1]
    )

    expanded_shape = (
        outer_indices.tolist()
        + [self.config.num_groups, group_size]
        + inner_indices.tolist()
    )

    dtype = jnp.promote_types(input_spec.dtype, jnp.float32)
    moments_shape = [
        expanded_shape[ax] if ax in (0, 1, axis) else 1
        for ax in range(len(expanded_shape))
    ]

    sum_v = jnp.zeros(moments_shape, dtype)
    count_v = jnp.zeros(moments_shape, dtype)
    sum_vv = jnp.zeros(moments_shape, dtype)

    return sum_v, count_v, sum_vv

  @nn.nowrap
  def _group(self, values: jax.Array, normalized_axis: int) -> jax.Array:
    axis_size = values.shape[normalized_axis]
    if axis_size % self.config.num_groups != 0:
      raise ValueError(
          f'Input shape ({values.shape}) axis={normalized_axis} must be'
          f' divisible by {self.config.num_groups}'
      )

    group_size = axis_size // self.config.num_groups

    outer_indices, _, inner_indices = np.split(
        values.shape, indices_or_sections=[normalized_axis, normalized_axis + 1]
    )

    expanded_shape = (
        outer_indices.tolist()
        + [self.config.num_groups, group_size]
        + inner_indices.tolist()
    )
    return jnp.reshape(values, expanded_shape)

  @nn.compact
  def _scale_and_shift(
      self,
      values: jax.Array,
      reduced_feature_shape: list[int],
      feature_shape: list[int],
  ) -> jax.Array:
    # Apply scale and bias.
    if self.config.use_scale:
      scale_init = utils.shard_initializer(
          self.config.scale_init,
          self.config.sharding,
          labels=[meta.IS_NORMALIZER],
      )
      values *= jnp.reshape(
          self.param(
              'scale',
              scale_init,
              reduced_feature_shape,
              self.config.param_dtype,
          ),
          feature_shape,
      )

    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.sharding
      )
      values += jnp.reshape(
          self.param(
              'bias',
              bias_init,
              reduced_feature_shape,
              self.config.param_dtype,
          ),
          feature_shape,
      )

    return values

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    if not self.supports_step:
      raise ValueError(
          'Step-wise processing requires cumulative mode for'
          ' GroupNormalization.'
      )
    assert self.config.cumulative

    (axis,) = _validate_and_normalize_axes([self.config.axis], x.shape)

    axis_size = x.shape[axis]
    feature_shape = [1] * x.ndim
    feature_shape[axis] = axis_size
    reduced_feature_shape = [axis_size]

    if self.config.guard_against_excess_precision:
      x = x.apply_values_masked(_guard_against_excess_precision)

    # GroupNorm's gradients are particularly sensitive, so we do most
    # operations (inc. scale and shift in higher precision).
    @utils.run_in_at_least_fp32
    def reductions(x: types.Sequence) -> jax.Array:
      nonlocal state

      state_sum_v, state_count_v, state_sum_vv = state
      # Grouping leaves the mask status of the input unchanged, since
      # axis > 1.
      grouped_x = x.apply_values_masked(self._group, axis)
      expanded_rank = x.values.ndim + 1

      # Reduce over all dimension but batch, time, and num_groups.
      reduction_axes = [
          ax for ax in range(expanded_rank) if ax not in (0, 1, axis)
      ]

      def forward_fn(
          grouped_x: types.Sequence,
          state_sum_v: jax.Array,
          state_count_v: jax.Array,
          state_sum_vv: jax.Array,
      ) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
        group_mean, group_variance, state_sum_v, state_count_v, state_sum_vv = (
            _cumulative_masked_moments_streaming(
                grouped_x,
                reduction_axes,
                cumulative_axis=1,
                accum_sum_v=state_sum_v,
                accum_count_v=state_count_v,
                accum_sum_vv=state_sum_vv,
            )
        )

        group_stddev_inv = jax.lax.rsqrt(group_variance + self.config.epsilon)
        grouped_values = (grouped_x.values - group_mean) * group_stddev_inv
        should_zero_gradient = (
            group_variance == 0.0,
            jnp.zeros(state_sum_v.shape, jnp.bool_),
            jnp.zeros(state_count_v.shape, jnp.bool_),
            jnp.zeros(state_sum_vv.shape, jnp.bool_),
        )
        return (
            (grouped_values, state_sum_v, state_count_v, state_sum_vv),
            should_zero_gradient,
        )

      grouped_values, state_sum_v, state_count_v, state_sum_vv = (  # pylint: disable=unbalanced-tuple-unpacking
          _zero_gradient_helper(
              forward_fn, grouped_x, state_sum_v, state_count_v, state_sum_vv
          )
      )

      state = (state_sum_v, state_count_v, state_sum_vv)
      # Combine num_groups and group_size.
      values = jnp.reshape(grouped_values, x.values.shape)
      return self._scale_and_shift(values, reduced_feature_shape, feature_shape)

    # Normalization leaves padded regions unmasked.
    return types.Sequence(reductions(x), x.mask), state

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Only one axis in [2, ndim) is supported.
    (axis,) = _validate_and_normalize_axes([self.config.axis], x.shape)

    axis_size = x.shape[axis]
    feature_shape = [1] * x.ndim
    feature_shape[axis] = axis_size
    reduced_feature_shape = [axis_size]

    if self.config.guard_against_excess_precision:
      x = x.apply_values_masked(_guard_against_excess_precision)

    # GroupNorm's gradients are particularly sensitive, so we do most
    # operations (inc. scale and shift in higher precision).
    @utils.run_in_at_least_fp32
    def reductions(x: types.Sequence) -> jax.Array:
      # Grouping leaves the mask status of the input unchanged, since
      # axis > 1.
      grouped_x = x.apply_values_masked(self._group, axis)
      expanded_rank = x.values.ndim + 1

      if self.config.cumulative:
        # Reduce over all dimension but batch, time, and num_groups.
        reduction_axes = [
            ax for ax in range(expanded_rank) if ax not in (0, 1, axis)
        ]
      else:
        # Reduce over all dimension but batch and num_groups.
        reduction_axes = [
            ax for ax in range(expanded_rank) if ax not in (0, axis)
        ]

      def forward_fn(
          grouped_x: types.Sequence,
      ) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
        group_mean, group_variance = _masked_moments(
            # Grouping leaves the mask status of the input unchanged, since axis
            # > 1.
            grouped_x,
            reduction_axes,
            cumulative_axis=1 if self.config.cumulative else None,
        )

        group_stddev_inv = jax.lax.rsqrt(group_variance + self.config.epsilon)
        grouped_values = (grouped_x.values - group_mean) * group_stddev_inv

        # Guard against blowup from all-zero inputs.
        should_zero_gradient = group_variance == 0.0

        return grouped_values, (should_zero_gradient,)

      grouped_values = _zero_gradient_helper(forward_fn, grouped_x)

      # Combine num_groups and group_size.
      values = jnp.reshape(grouped_values, x.values.shape)
      return self._scale_and_shift(values, reduced_feature_shape, feature_shape)

    # Normalization leaves padded regions unmasked.
    return types.Sequence(reductions(x), x.mask)


class InstanceNormalization(types.PreservesType, types.StatelessPointwise):
  """Applies instance normalization to input sequences.

  Normalizes each channel (along `axis`) independently per example across valid
  timesteps and any remaining non-axis dimensions. Equivalent to
  `GroupNormalization` with `num_groups` equal to the channel count when `axis`
  is a single axis, without requiring the channel dimension size at config
  construction time.

  https://arxiv.org/abs/1607.08022
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for InstanceNormalization."""

    # Channel axis or axes to keep distinct (each slice along `axis` is
    # normalized independently over time and any remaining non-batch axes).
    axis: int | types.ShapeLike = -1
    # Small constant added to variance to avoid division by zero.
    epsilon: float = 1e-6
    # If true, accumulates moments causally over time so step-wise execution is
    # supported.
    cumulative: bool = False
    # Whether to add a learnable per-channel bias.
    use_bias: bool = True
    # Whether to multiply by a learnable per-channel scale.
    use_scale: bool = True
    # Initializer for the bias parameter.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Initializer for the scale parameter.
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # If true, guards against "excess precision" introduced by XLA fusions in
    # the backward pass. Equivalent to --noxla_allow_excess_precision but only
    # for the input to this layer.
    guard_against_excess_precision: bool = False
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    def make(self) -> 'InstanceNormalization':
      return InstanceNormalization(self, name=self.name)

  config: Config

  @property
  def supports_step(self) -> bool:
    return self.config.cumulative

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (-np.inf, 0 if self.config.cumulative else np.inf)}

  @nn.nowrap
  def _normalize_axes(
      self, input_shape: Sequence[int | None]
  ) -> tuple[int, ...]:
    axis_arg = (
        [self.config.axis]
        if isinstance(self.config.axis, int)
        else list(self.config.axis)
    )
    axes = _validate_and_normalize_axes(axis_arg, input_shape)
    if not axes:
      raise ValueError(
          f'Expected at least one channel axis for {type(self).__name__},'
          f' got {self.config.axis=}.'
      )
    return axes

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    self._normalize_axes((None, None) + input_shape)
    return input_shape

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)

  @nn.nowrap
  def _prepare_inputs_and_shapes(
      self, x: types.Sequence
  ) -> tuple[types.Sequence, tuple[int, ...], list[int], list[int]]:
    axes = self._normalize_axes(x.shape)
    feature_shape = [1] * x.ndim
    reduced_feature_shape = []
    for ax in axes:
      feature_shape[ax] = x.shape[ax]
      reduced_feature_shape.append(x.shape[ax])

    if self.config.guard_against_excess_precision:
      x = x.apply_values_masked(_guard_against_excess_precision)
    return x, axes, feature_shape, reduced_feature_shape

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ShapeDType,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    if not self.supports_step:
      raise ValueError(
          'Step-wise processing requires cumulative mode for'
          ' InstanceNormalization.'
      )
    assert self.config.cumulative
    axes = self._normalize_axes((None, None) + input_spec.shape)

    expanded_shape = (batch_size, 1) + input_spec.shape + (1,)
    dtype = jnp.promote_types(input_spec.dtype, jnp.float32)
    moments_shape = [
        expanded_shape[ax] if ax in (0, 1, *axes) else 1
        for ax in range(len(expanded_shape))
    ]

    sum_v = jnp.zeros(moments_shape, dtype)
    count_v = jnp.zeros(moments_shape, dtype)
    sum_vv = jnp.zeros(moments_shape, dtype)

    return sum_v, count_v, sum_vv

  @nn.compact
  def _scale_and_shift(
      self,
      values: jax.Array,
      reduced_feature_shape: list[int],
      feature_shape: list[int],
  ) -> jax.Array:
    if self.config.use_scale:
      scale_init = utils.shard_initializer(
          self.config.scale_init,
          self.config.sharding,
          labels=[meta.IS_NORMALIZER],
      )
      values *= jnp.reshape(
          self.param(
              'scale',
              scale_init,
              reduced_feature_shape,
              self.config.param_dtype,
          ),
          feature_shape,
      )

    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.sharding
      )
      values += jnp.reshape(
          self.param(
              'bias',
              bias_init,
              reduced_feature_shape,
              self.config.param_dtype,
          ),
          feature_shape,
      )

    return values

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
    if not self.supports_step:
      raise ValueError(
          'Step-wise processing requires cumulative mode for'
          ' InstanceNormalization.'
      )
    assert self.config.cumulative

    x, axes, feature_shape, reduced_feature_shape = (
        self._prepare_inputs_and_shapes(x)
    )

    # InstanceNorm's gradients are sensitive (like GroupNorm), so perform
    # moment reductions and scale/shift in at least float32.
    @utils.run_in_at_least_fp32
    def reductions(x: types.Sequence) -> jax.Array:
      nonlocal state

      state_sum_v, state_count_v, state_sum_vv = state
      # Ensures reduction_axes is never empty by adding a dummy dimension,
      # which allows reusing standard moment reduction functions even when all
      # input dimensions are preserved as channel axes.
      expanded_x = x.apply_values_masked(lambda v: v[..., jnp.newaxis])
      expanded_rank = x.values.ndim + 1

      reduction_axes = [
          ax for ax in range(expanded_rank) if ax not in (0, 1, *axes)
      ]

      def forward_fn(
          expanded_x: types.Sequence,
          state_sum_v: jax.Array,
          state_count_v: jax.Array,
          state_sum_vv: jax.Array,
      ) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
        mean, variance, state_sum_v, state_count_v, state_sum_vv = (
            _cumulative_masked_moments_streaming(
                expanded_x,
                reduction_axes,
                cumulative_axis=1,
                accum_sum_v=state_sum_v,
                accum_count_v=state_count_v,
                accum_sum_vv=state_sum_vv,
            )
        )

        stddev_inv = jax.lax.rsqrt(variance + self.config.epsilon)
        normed_values = (expanded_x.values - mean) * stddev_inv
        # Zeroing gradients for zero-variance inputs prevents NaN propagation
        # during the backward pass.
        should_zero_gradient = (
            variance == 0.0,
            jnp.zeros(state_sum_v.shape, jnp.bool_),
            jnp.zeros(state_count_v.shape, jnp.bool_),
            jnp.zeros(state_sum_vv.shape, jnp.bool_),
        )
        return (
            (normed_values, state_sum_v, state_count_v, state_sum_vv),
            should_zero_gradient,
        )

      normed_values, state_sum_v, state_count_v, state_sum_vv = (  # pylint: disable=unbalanced-tuple-unpacking
          _zero_gradient_helper(
              forward_fn, expanded_x, state_sum_v, state_count_v, state_sum_vv
          )
      )

      state = (state_sum_v, state_count_v, state_sum_vv)
      values = jnp.reshape(normed_values, x.values.shape)
      return self._scale_and_shift(values, reduced_feature_shape, feature_shape)

    # Normalization leaves padded regions unmasked.
    return types.Sequence(reductions(x), x.mask), state

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    x, axes, feature_shape, reduced_feature_shape = (
        self._prepare_inputs_and_shapes(x)
    )

    # InstanceNorm's gradients are sensitive (like GroupNorm), so perform
    # moment reductions and scale/shift in at least float32.
    @utils.run_in_at_least_fp32
    def reductions(x: types.Sequence) -> jax.Array:
      expanded_x = x.apply_values_masked(lambda v: v[..., jnp.newaxis])
      expanded_rank = x.values.ndim + 1

      if self.config.cumulative:
        reduction_axes = [
            ax for ax in range(expanded_rank) if ax not in (0, 1, *axes)
        ]
      else:
        reduction_axes = [
            ax for ax in range(expanded_rank) if ax not in (0, *axes)
        ]

      def forward_fn(
          expanded_x: types.Sequence,
      ) -> tuple[jt.AnyPyTree, jt.AnyPyTree]:
        mean, variance = _masked_moments(
            expanded_x,
            reduction_axes,
            cumulative_axis=1 if self.config.cumulative else None,
        )

        stddev_inv = jax.lax.rsqrt(variance + self.config.epsilon)
        normed_values = (expanded_x.values - mean) * stddev_inv

        # Guard against blowup from all-zero inputs.
        should_zero_gradient = variance == 0.0

        return normed_values, (should_zero_gradient,)

      normed_values = _zero_gradient_helper(forward_fn, expanded_x)
      values = jnp.reshape(normed_values, x.values.shape)
      return self._scale_and_shift(values, reduced_feature_shape, feature_shape)

    # Normalization leaves padded regions unmasked.
    return types.Sequence(reductions(x), x.mask)


class WeightNormalization(nn.Module):
  """Base class for weight normalization."""

  @dataclasses.dataclass(frozen=True)
  class Config(dataclass_repr.DataclassReprMixin, abc.ABC):
    """Base config for WeightNormalization."""

    @abc.abstractmethod
    def make(self) -> 'WeightNormalization':
      raise NotImplementedError()

  @nn.compact
  def __call__(self, x: jax.Array, training: bool) -> jax.Array:
    raise NotImplementedError()


class L2WeightNormalization(WeightNormalization):
  """L2 weight norm on the last axis https://arxiv.org/abs/1602.07868."""

  @dataclasses.dataclass(frozen=True)
  class Config(WeightNormalization.Config):
    """Config for L2WeightNormalization."""

    epsilon: float = 1e-12
    scale_init: nn.initializers.Initializer = nn.initializers.ones_init()
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    reductions_in_at_least_fp32: bool = False
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'L2WeightNormalization':
      return L2WeightNormalization(self, name=self.name)

  config: Config

  @nn.compact
  def __call__(self, w: jax.Array, training: bool) -> jax.Array:
    del training
    scale_init = utils.shard_initializer(
        self.config.scale_init,
        self.config.sharding,
        labels=[meta.IS_NORMALIZER],
    )
    scale = self.param(
        'scale',
        scale_init,
        [w.shape[-1]],
        self.config.param_dtype,
    ).astype(w.dtype)

    axis = list(range(w.ndim - 1))
    scale = jnp.expand_dims(scale, axis)

    @utils.maybe_in_at_least_fp32(self.config.reductions_in_at_least_fp32)
    def _l2_normalize(x: jax.Array) -> jax.Array:
      return x * jax.lax.rsqrt(
          (x * x).sum(axis=axis, keepdims=True) + self.config.epsilon
      )

    return scale * _l2_normalize(w)


class SpectralWeightNormalization(WeightNormalization):
  """Applies spectral normalization to input sequences."""

  @dataclasses.dataclass(frozen=True)
  class Config(WeightNormalization.Config):
    """Config for SpectralWeightNormalization."""

    n_power_iteration: int = 1
    # Optional sharding for the layer's parameters.
    sharding: types.Sharding | None = None
    u_init: nn.initializers.Initializer = nn.initializers.normal()
    epsilon: float = 1e-12
    reductions_in_at_least_fp32: bool = False
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    error_on_non_matrix: bool = False
    collection_name: str = 'batch_stats'
    # An optional name for the layer.
    name: str | None = None

    def make(self) -> 'SpectralWeightNormalization':
      return SpectralWeightNormalization(self, name=self.name)

  config: Config

  @nn.compact
  def __call__(self, w: jax.Array, training: bool) -> jax.Array:

    if self.config.n_power_iteration < 1:
      raise ValueError(
          f'n_power_iteration must be >= 1, got {self.config.n_power_iteration}'
      )

    u_init = utils.shard_initializer(
        self.config.u_init,
        self.config.sharding,
        labels=[meta.IS_NORMALIZER],
    )

    @utils.maybe_in_at_least_fp32(self.config.reductions_in_at_least_fp32)
    def _l2_normalize(w: jax.Array) -> jax.Array:
      return w * jax.lax.rsqrt(
          (w * w).sum(axis=-1, keepdims=True) + self.config.epsilon
      )

    value_shape = w.shape
    value = w
    # Skip and return value if input is scalar, vector or if number of power
    # iterations is less than 1
    if value.ndim <= 1:
      return value
    # Handle higher-order tensors.
    elif value.ndim > 2:
      if self.config.error_on_non_matrix:
        raise ValueError(
            f'Input is {value.ndim}D but error_on_non_matrix is True'
        )
      else:
        value = jnp.reshape(w, (-1, value.shape[-1]))

    def _maybe_make_rng(variable_name):
      return (
          self.make_rng('params')
          if not self.has_variable(self.config.collection_name, variable_name)
          else None
      )

    u_var = self.variable(
        self.config.collection_name,
        'u',
        u_init,
        _maybe_make_rng('u'),
        (1, value.shape[-1]),
        self.config.param_dtype,
    )
    u0 = u_var.value
    sigma_init = utils.shard_initializer(
        nn.initializers.ones,
        self.config.sharding,
        labels=[meta.IS_NORMALIZER],
    )
    sigma_var = self.variable(
        self.config.collection_name,
        'sigma',
        sigma_init,
        _maybe_make_rng('sigma'),
        (),
        self.config.param_dtype,
    )

    # Power iteration for the weight's singular value.
    v0 = None
    for _ in range(self.config.n_power_iteration):
      v0 = _l2_normalize(
          jnp.matmul(u0, value.transpose([1, 0])),
      )
      u0 = _l2_normalize(jnp.matmul(v0, value))
    assert v0 is not None

    u0 = jax.lax.stop_gradient(u0)
    v0 = jax.lax.stop_gradient(v0)

    sigma = jnp.matmul(jnp.matmul(v0, value), jnp.transpose(u0))[0, 0]

    value /= jnp.where(sigma != 0, sigma, 1)
    value_bar = value.reshape(value_shape)

    if training:
      u_var.value = u0
      sigma_var.value = sigma

    return jnp.asarray(value_bar, w.dtype)
