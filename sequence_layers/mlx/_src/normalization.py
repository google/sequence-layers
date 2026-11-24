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
"""Normalization sequence layers for MLX."""

from collections.abc import Callable, Sequence as TypingSequence
import dataclasses
import logging
from typing import Any, Protocol, override

import mlx.core as mx
import numpy as np
from sequence_layers.mlx import initializers
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import normalization as spec

__all__ = (
    # go/keep-sorted start
    'BatchNormalization',
    'GroupNormalization',
    'L2Normalize',
    'LayerNormalization',
    'RMSNormalization',
    # go/keep-sorted end
)

_LOG = logging.getLogger(__name__)
_WARNED_LAYER_NORM_SLOW_PATH = False
_WARNED_RMS_NORM_SLOW_PATH = False


def _validate_floating_dtype(
    input_dtype: types.DType, layer_name: str
) -> types.DType:
  """Validates that `input_dtype` is a real floating-point dtype."""
  if not mx.issubdtype(input_dtype, mx.floating):
    raise ValueError(
        f'{layer_name} requires a floating-point input dtype, got'
        f' {input_dtype=}.'
    )
  return input_dtype


def _validate_and_normalize_axes(
    axes: int | TypingSequence[int],
    input_shape: TypingSequence[int | None],
) -> tuple[int, ...]:
  """Normalizes user-provided axes to [2, ndim) and rejects batch/time."""
  raw_axes = (axes,) if isinstance(axes, int) else tuple(axes)
  if not raw_axes:
    raise ValueError(f'Normalization axes must not be empty. Got: {axes}')
  ndim = len(input_shape)
  normalized: set[int] = set()
  for raw in raw_axes:
    axis = raw + ndim if raw < 0 else raw
    if axis < 0 or axis >= ndim:
      raise ValueError(
          f'Axis out of range {axis=} for {axes=} with {input_shape=}.'
      )
    if axis in normalized:
      raise ValueError(f'Duplicate normalization axis {axis} in {axes=}.')
    normalized.add(axis)
  resolved = tuple(sorted(normalized))
  for axis in resolved:
    if axis in (0, 1):
      raise ValueError(
          'Normalizing over the batch or time dimension is '
          f'not allowed. Got: {axes}'
      )
    size = input_shape[axis]
    if size is not None and size <= 0:
      raise ValueError(
          f'Normalization axis {axis} must have positive size, got'
          f' {input_shape=}.'
      )
  return resolved


def _zero_safe_rsqrt_mul(
    numerator: typing.Float[typing.ArrayT, 'B T *C'],
    moment: typing.Float[typing.ArrayT, 'B ...'],
    epsilon: float,
) -> typing.Float[typing.ArrayT, 'B T *C']:
  """Computes `numerator * rsqrt(moment + epsilon)` with zero grad at 0."""
  is_zero = moment == 0
  safe_moment = mx.where(is_zero, mx.ones_like(moment), moment)
  return mx.where(
      is_zero,
      mx.zeros_like(numerator),
      numerator * mx.rsqrt(safe_moment + epsilon),
  )


def _fast_norm_training(
    fast_fn: Callable[..., mx.array],
    x: mx.array,
    extra_arrays: tuple[mx.array | None, ...],
    *,
    center: bool,
) -> mx.array:
  """Runs `fast_fn` with zero input gradient where the moment is zero."""
  present = tuple(arr is not None for arr in extra_arrays)

  def _raw(*arrays: mx.array) -> mx.array:
    it = iter(arrays)
    v = next(it)
    rest = (next(it) if has else None for has in present)
    return fast_fn(v, *rest)

  @mx.custom_function
  def _fn(*arrays: mx.array) -> mx.array:
    return _raw(*arrays)

  @_fn.vjp
  def _vjp(primals, cotangent, outputs):
    del outputs
    _, grads = mx.vjp(_raw, list(primals), [cotangent])
    v = primals[0].astype(
        utils.get_promoted_dtype(primals[0].dtype, mx.float32)
    )
    if center:
      v = v - mx.mean(v, axis=-1, keepdims=True)
    moment = mx.mean(mx.square(v), axis=-1, keepdims=True)
    grads[0] = mx.where(moment == 0, mx.zeros_like(grads[0]), grads[0])
    return tuple(grads)

  out = _fn(x, *(arr for arr in extra_arrays if arr is not None))
  assert isinstance(out, mx.array)
  return out


class _AxisNormConfig(Protocol):

  @property
  def axis(self) -> int | TypingSequence[int]:
    ...


class _NormalizationBase(types.PreservesType, types.StatelessPointwise):
  """Shared shape and dtype validation for normalization layers."""

  config: _AxisNormConfig

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    _validate_and_normalize_axes(self.config.axis, (None, None, *input_shape))
    return input_shape

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    return _validate_floating_dtype(input_dtype, type(self).__name__)


class L2Normalize(
    _NormalizationBase,
    spec.L2Normalize[types.Sequence, types.ShapeDType],
):
  """L2 normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.L2Normalize.Config):
    """Configuration for L2Normalize."""

    axis: int | TypingSequence[int] = -1
    epsilon: float = 1e-12
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    @override
    def make(self) -> 'L2Normalize':
      return L2Normalize(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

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
    reduction_axes = _validate_and_normalize_axes(self.config.axis, x.shape)
    work_dtype = utils.get_promoted_dtype(x.dtype, mx.float32)
    v = x.values.astype(work_dtype)
    squared_sum = mx.sum(mx.square(v), axis=reduction_axes, keepdims=True)
    normed = _zero_safe_rsqrt_mul(v, squared_sum, self.config.epsilon)
    return types.Sequence(normed.astype(x.dtype), x.mask)


class LayerNormalization(
    _NormalizationBase,
    spec.LayerNormalization[types.Sequence, types.ShapeDType],
):
  """Applies layer normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.LayerNormalization.Config):
    """Configuration for LayerNormalization."""

    axis: int | TypingSequence[int] = -1
    epsilon: float = 1e-6
    use_bias: bool = True
    use_scale: bool = True
    bias_init: types.Initializer = initializers.zeros_init()
    scale_init: types.Initializer = initializers.ones_init()
    # If true, computes mean and variance reductions in at least float32.
    reductions_in_at_least_fp32: bool = True
    param_dtype: types.DType = mx.float32
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    @override
    def make(self) -> 'LayerNormalization':
      return LayerNormalization(self)

  config: Config
  scale: typing.Float[typing.ArrayT, '*P'] | None
  bias: typing.Float[typing.ArrayT, '*P'] | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.scale = None
    self.bias = None

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes missing `scale` and `bias` from `input_spec`."""
    del constants
    reduction_axes = _validate_and_normalize_axes(
        self.config.axis, (None, None, *input_spec.shape)
    )
    reduced_shape = tuple(
        int(input_spec.shape[ax - 2]) for ax in reduction_axes
    )
    param_dtype = self.config.param_dtype
    if self.config.use_scale and self.scale is None:
      self.scale = types.asarray(
          self.config.scale_init(None, reduced_shape, param_dtype)
      )
    if self.config.use_bias and self.bias is None:
      self.bias = types.asarray(
          self.config.bias_init(None, reduced_shape, param_dtype)
      )

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._build(x.channel_spec, constants=constants)
    reduction_axes = _validate_and_normalize_axes(self.config.axis, x.shape)
    if (
        reduction_axes == (x.ndim - 1,)
        and self.config.epsilon > 0
        and self.config.reductions_in_at_least_fp32
    ):
      weight = None
      if self.config.use_scale:
        assert self.scale is not None
        weight = self.scale.astype(x.dtype)
      bias = None
      if self.config.use_bias:
        assert self.bias is not None
        bias = self.bias.astype(x.dtype)
      if training:
        eps = self.config.epsilon
        y = _fast_norm_training(
            lambda v, w, b: mx.fast.layer_norm(v, w, b, eps),
            x.values,
            (weight, bias),
            center=True,
        )
      else:
        y = mx.fast.layer_norm(x.values, weight, bias, self.config.epsilon)
      return types.Sequence(y, x.mask)

    global _WARNED_LAYER_NORM_SLOW_PATH
    if not _WARNED_LAYER_NORM_SLOW_PATH:
      _WARNED_LAYER_NORM_SLOW_PATH = True
      _LOG.warning(
          'LayerNormalization falling back to manual ops path (axis=%s,'
          ' epsilon=%s, reductions_in_at_least_fp32=%s); fused'
          ' mx.fast.layer_norm requires single last-axis normalization,'
          ' epsilon > 0, and reductions_in_at_least_fp32=True.',
          self.config.axis,
          self.config.epsilon,
          self.config.reductions_in_at_least_fp32,
      )

    feature_shape = [
        x.shape[ax] if ax in reduction_axes else 1 for ax in range(x.ndim)
    ]

    work_dtype = (
        utils.get_promoted_dtype(x.dtype, mx.float32)
        if self.config.reductions_in_at_least_fp32
        else x.dtype
    )
    v = x.values.astype(work_dtype)
    mean = mx.mean(v, axis=reduction_axes, keepdims=True)
    variance = mx.mean(mx.square(v - mean), axis=reduction_axes, keepdims=True)
    y = _zero_safe_rsqrt_mul(v - mean, variance, self.config.epsilon).astype(
        x.dtype
    )

    if self.config.use_scale:
      assert self.scale is not None
      y = y * mx.reshape(self.scale.astype(y.dtype), feature_shape)
    if self.config.use_bias:
      assert self.bias is not None
      y = y + mx.reshape(self.bias.astype(y.dtype), feature_shape)
    return types.Sequence(y, x.mask)


class RMSNormalization(
    _NormalizationBase,
    spec.RMSNormalization[types.Sequence, types.ShapeDType],
):
  """Applies root-mean-square normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.RMSNormalization.Config):
    """Configuration for RMSNormalization."""

    axis: int | TypingSequence[int] = -1
    epsilon: float = 1e-6
    use_scale: bool = True
    scale_init: types.Initializer = initializers.ones_init()
    # If true, computes mean-square reductions in at least float32.
    reductions_in_at_least_fp32: bool = True
    param_dtype: types.DType = mx.float32
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    @override
    def make(self) -> 'RMSNormalization':
      return RMSNormalization(self)

  config: Config
  scale: typing.Float[typing.ArrayT, '*P'] | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.scale = None

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes a missing `scale` from `input_spec`."""
    del constants
    reduction_axes = _validate_and_normalize_axes(
        self.config.axis, (None, None, *input_spec.shape)
    )
    if self.config.use_scale and self.scale is None:
      reduced_shape = tuple(
          int(input_spec.shape[ax - 2]) for ax in reduction_axes
      )
      self.scale = types.asarray(
          self.config.scale_init(None, reduced_shape, self.config.param_dtype)
      )

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._build(x.channel_spec, constants=constants)
    reduction_axes = _validate_and_normalize_axes(self.config.axis, x.shape)
    if (
        reduction_axes == (x.ndim - 1,)
        and self.config.epsilon > 0
        and self.config.reductions_in_at_least_fp32
    ):
      weight = None
      if self.config.use_scale:
        assert self.scale is not None
        weight = self.scale.astype(x.dtype)
      if training:
        eps = self.config.epsilon
        y = _fast_norm_training(
            lambda v, w: mx.fast.rms_norm(v, w, eps),
            x.values,
            (weight,),
            center=False,
        )
      else:
        y = mx.fast.rms_norm(x.values, weight, self.config.epsilon)
      return types.Sequence(y, x.mask)

    global _WARNED_RMS_NORM_SLOW_PATH
    if not _WARNED_RMS_NORM_SLOW_PATH:
      _WARNED_RMS_NORM_SLOW_PATH = True
      _LOG.warning(
          'RMSNormalization falling back to manual ops path (axis=%s,'
          ' epsilon=%s, reductions_in_at_least_fp32=%s); fused'
          ' mx.fast.rms_norm requires single last-axis normalization,'
          ' epsilon > 0, and reductions_in_at_least_fp32=True.',
          self.config.axis,
          self.config.epsilon,
          self.config.reductions_in_at_least_fp32,
      )

    feature_shape = [
        x.shape[ax] if ax in reduction_axes else 1 for ax in range(x.ndim)
    ]

    work_dtype = (
        utils.get_promoted_dtype(x.dtype, mx.float32)
        if self.config.reductions_in_at_least_fp32
        else x.dtype
    )
    v = x.values.astype(work_dtype)
    mean_square = mx.mean(mx.square(v), axis=reduction_axes, keepdims=True)
    y = _zero_safe_rsqrt_mul(v, mean_square, self.config.epsilon).astype(
        x.dtype
    )

    if self.config.use_scale:
      assert self.scale is not None
      y = y * mx.reshape(self.scale.astype(y.dtype), feature_shape)
    return types.Sequence(y, x.mask)


class BatchNormalization(
    _NormalizationBase,
    spec.BatchNormalization[types.Sequence, types.ShapeDType],
):
  """Applies batch normalization to the channel dimension of input sequences."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.BatchNormalization.Config):
    """Configuration for BatchNormalization."""

    axis: int = -1
    # Exponential moving average decay rate for running statistics during
    # training.
    momentum: float = 0.99
    epsilon: float = 0.001
    use_bias: bool = True
    use_scale: bool = True
    bias_init: types.Initializer = initializers.zeros_init()
    scale_init: types.Initializer = initializers.ones_init()
    # If true, estimates batch variance from E[x^2] - (E[x])^2 during training.
    use_fast_variance: bool = True
    param_dtype: types.DType = mx.float32
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    @override
    def make(self) -> 'BatchNormalization':
      return BatchNormalization(self)

  config: Config
  scale: typing.Float[typing.ArrayT, 'C'] | None
  bias: typing.Float[typing.ArrayT, 'C'] | None
  mean: typing.Float[typing.ArrayT, 'C'] | None
  var: typing.Float[typing.ArrayT, 'C'] | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.scale = None
    self.bias = None
    self.mean = None
    self.var = None
    self.freeze(keys=['mean', 'var'], strict=False, recurse=False)

  @override
  def unfreeze(self, *args: Any, **kwargs: Any):
    """Unfreezes parameters while keeping running stats frozen."""
    super().unfreeze(*args, **kwargs)
    return self.freeze(keys=['mean', 'var'], strict=False, recurse=False)

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes missing running `mean`/`var` and optional `scale`/`bias`."""
    del constants
    (axis,) = _validate_and_normalize_axes(
        [self.config.axis], (None, None, *input_spec.shape)
    )
    axis_size = int(input_spec.shape[axis - 2])
    if self.mean is None or self.var is None:
      stats_dtype = utils.get_promoted_dtype(input_spec.dtype, mx.float32)
      self.mean = mx.zeros((axis_size,), dtype=stats_dtype)
      self.var = mx.ones((axis_size,), dtype=stats_dtype)
    param_dtype = self.config.param_dtype
    if self.config.use_scale and self.scale is None:
      self.scale = types.asarray(
          self.config.scale_init(None, (axis_size,), param_dtype)
      )
    if self.config.use_bias and self.bias is None:
      self.bias = types.asarray(
          self.config.bias_init(None, (axis_size,), param_dtype)
      )
    for name in ('mean', 'var', 'scale', 'bias'):
      value = getattr(self, name)
      if value is not None and tuple(value.shape) != (axis_size,):
        raise ValueError(
            f'Expected BatchNormalization {name!r} of shape {(axis_size,)},'
            f' got {tuple(value.shape)}.'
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
    if training:
      raise ValueError(
          'Step-wise training is not supported for BatchNormalization.'
      )
    return self.layer(x, training=training, constants=constants), state

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    self._build(x.channel_spec, constants=constants)
    (axis,) = _validate_and_normalize_axes([self.config.axis], x.shape)
    assert self.mean is not None and self.var is not None
    bcast_shape = [1] * x.ndim
    bcast_shape[axis] = x.shape[axis]

    work_dtype = utils.get_promoted_dtype(x.dtype, mx.float32)
    use_running_average = not training or x.values.size == 0
    if use_running_average:
      v = x.values.astype(work_dtype)
      mean = mx.reshape(self.mean.astype(work_dtype), bcast_shape)
      var = mx.reshape(self.var.astype(work_dtype), bcast_shape)
      y = (v - mean) * mx.rsqrt(var + self.config.epsilon)
    else:
      x_masked = x.mask_invalid()
      v = x_masked.values.astype(work_dtype)
      reduction_axes = tuple(ax for ax in range(x.ndim) if ax != axis)
      if self.config.use_fast_variance:
        mask = x_masked.expanded_mask()
        count = mx.sum(
            mask.astype(work_dtype), axis=reduction_axes, keepdims=True
        )
        non_batch_time_axes = [a for a in reduction_axes if a not in (0, 1)]
        if non_batch_time_axes:
          counts_multiplier = float(
              np.prod([x.shape[ax] for ax in non_batch_time_axes])
          )
          count = count * counts_multiplier
        denom = mx.maximum(count, 1.0)
        mean = mx.sum(v, axis=reduction_axes, keepdims=True) / denom
        mean_sq = (
            mx.sum(mx.square(v), axis=reduction_axes, keepdims=True) / denom
        )
        var = mx.maximum(0.0, mean_sq - mx.square(mean))
      else:
        mean, var, _ = _masked_moments(
            types.Sequence(v, x_masked.mask), reduction_axes
        )

      has_valid = mx.any(x.mask)
      momentum = self.config.momentum
      batch_mean_1d = mx.stop_gradient(
          mx.reshape(mean, (-1,)).astype(self.mean.dtype)
      )
      batch_var_1d = mx.stop_gradient(
          mx.reshape(var, (-1,)).astype(self.var.dtype)
      )
      new_mean = momentum * self.mean + (1.0 - momentum) * batch_mean_1d
      new_var = momentum * self.var + (1.0 - momentum) * batch_var_1d
      self.mean = mx.where(has_valid, new_mean, self.mean)
      self.var = mx.where(has_valid, new_var, self.var)
      y = _zero_safe_rsqrt_mul(v - mean, var, self.config.epsilon)

    if self.config.use_scale:
      assert self.scale is not None
      y = y * mx.reshape(self.scale.astype(work_dtype), bcast_shape)
    if self.config.use_bias:
      assert self.bias is not None
      y = y + mx.reshape(self.bias.astype(work_dtype), bcast_shape)
    return types.Sequence(y.astype(x.dtype), x.mask)


def _masked_moments(
    inputs: types.Sequence,
    reduction_axes: tuple[int, ...],
    cumulative_axis: int | None = None,
    state: types.State | None = None,
) -> tuple[
    typing.Float[typing.ArrayT, 'B T ...'],
    typing.Float[typing.ArrayT, 'B T ...'],
    types.State | None,
]:
  """Computes masked moments matching `jax/normalization.py`.

  Args:
    inputs: The sequence to reduce.
    reduction_axes: The axes to reduce over.
    cumulative_axis: If set, accumulates the moments along this axis.
    state: Running `(sum_v, count_v, sum_vv)` from previous steps. Requires
      `cumulative_axis`.

  Returns:
    The mean, the variance, and the updated `state` (None when `state` is None).
  """
  inputs = inputs.mask_invalid()
  mask = inputs.expanded_mask()
  work_dtype = inputs.values.dtype
  sum_v = mx.sum(inputs.values, axis=reduction_axes, keepdims=True)
  count_v = mx.sum(mask.astype(work_dtype), axis=reduction_axes, keepdims=True)

  non_batch_time_axes = [a for a in reduction_axes if a not in (0, 1)]
  if non_batch_time_axes:
    counts_multiplier = float(
        np.prod([inputs.shape[ax] for ax in non_batch_time_axes])
    )
    count_v = count_v * counts_multiplier

  # `mx.cumsum` does not accept empty inputs, and an empty input leaves the
  # running sums unchanged.
  cumulative = (
      cumulative_axis is not None and inputs.values.shape[cumulative_axis] > 0
  )
  if cumulative:
    sum_v = mx.cumsum(sum_v, axis=cumulative_axis)
    count_v = mx.cumsum(count_v, axis=cumulative_axis)
    if state is not None:
      sum_v = state[0] + sum_v
      count_v = state[1] + count_v

  denom = mx.maximum(count_v, 1.0)
  mean = sum_v / denom
  sum_vv = mx.sum(
      mx.where(mask, mx.square(inputs.values - mean), 0.0),
      axis=reduction_axes,
      keepdims=True,
  )
  if cumulative:
    sum_vv = mx.cumsum(sum_vv, axis=cumulative_axis)
    if state is not None:
      sum_vv = state[2] + sum_vv
      last = tuple(
          slice(-1, None) if ax == cumulative_axis else slice(None)
          for ax in range(sum_v.ndim)
      )
      state = (sum_v[last], count_v[last], sum_vv[last])
  variance = sum_vv / denom
  return mean, variance, state


class GroupNormalization(
    _NormalizationBase,
    spec.GroupNormalization[types.Sequence, types.ShapeDType],
):
  """Applies group normalization across valid timesteps."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.GroupNormalization.Config):
    """Configuration for GroupNormalization."""

    num_groups: int
    axis: int = -1
    epsilon: float = 1e-6
    # If true, normalizes over valid timesteps up to the current step, enabling
    # step-wise execution.
    cumulative: bool = False
    use_bias: bool = True
    use_scale: bool = True
    bias_init: types.Initializer = initializers.zeros_init()
    scale_init: types.Initializer = initializers.ones_init()
    param_dtype: types.DType = mx.float32
    name: str | None = None

    @override
    def __post_init__(self) -> None:
      super().__post_init__()
      if self.num_groups <= 0:
        raise ValueError(f'{self.num_groups=} must be positive.')
      if self.epsilon < 0:
        raise ValueError(f'{self.epsilon=} must be non-negative.')

    @override
    def make(self) -> 'GroupNormalization':
      return GroupNormalization(self)

  config: Config
  scale: typing.Float[typing.ArrayT, 'C'] | None
  bias: typing.Float[typing.ArrayT, 'C'] | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.scale = None
    self.bias = None

  @property
  @override
  def supports_step(self) -> bool:
    return self.config.cumulative

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (-np.inf, 0 if self.config.cumulative else np.inf)}

  def _validate_group_axis(
      self, channel_shape: types.ShapeLike
  ) -> tuple[int, int]:
    full_shape = (None, None, *channel_shape)
    (axis,) = _validate_and_normalize_axes([self.config.axis], full_shape)
    axis_size = int(channel_shape[axis - 2])
    if axis_size % self.config.num_groups != 0:
      raise ValueError(
          f'Input shape ({full_shape}) axis={axis} must be'
          f' divisible by {self.config.num_groups}'
      )
    return axis, axis_size

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    self._validate_group_axis(input_shape)
    return input_shape

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes missing `scale` and `bias` from `input_spec`."""
    del constants
    _, axis_size = self._validate_group_axis(input_spec.shape)
    param_dtype = self.config.param_dtype
    if self.config.use_scale and self.scale is None:
      self.scale = types.asarray(
          self.config.scale_init(None, (axis_size,), param_dtype)
      )
    if self.config.use_bias and self.bias is None:
      self.bias = types.asarray(
          self.config.bias_init(None, (axis_size,), param_dtype)
      )

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training, constants
    if not self.supports_step:
      raise ValueError(
          'Step-wise processing requires cumulative mode for'
          ' GroupNormalization.'
      )
    axis, axis_size = self._validate_group_axis(input_spec.shape)
    group_size = axis_size // self.config.num_groups
    input_shape = (batch_size, 1, *input_spec.shape)
    expanded_shape = (
        *input_shape[:axis],
        self.config.num_groups,
        group_size,
        *input_shape[axis + 1 :],
    )
    dtype = utils.get_promoted_dtype(input_spec.dtype, mx.float32)
    moments_shape = tuple(
        expanded_shape[ax] if ax in (0, 1, axis) else 1
        for ax in range(len(expanded_shape))
    )
    return (
        mx.zeros(moments_shape, dtype=dtype),
        mx.zeros(moments_shape, dtype=dtype),
        mx.zeros(moments_shape, dtype=dtype),
    )

  def _normalize(
      self,
      x: types.Sequence,
      state: types.State | None,
      *,
      constants: types.Constants | None,
  ) -> tuple[types.Sequence, types.State | None]:
    """Normalizes `x` per group, continuing from `state` when given."""
    self._build(x.channel_spec, constants=constants)
    axis, axis_size = self._validate_group_axis(x.channel_shape)
    group_size = axis_size // self.config.num_groups
    grouped_shape = (
        *x.shape[:axis],
        self.config.num_groups,
        group_size,
        *x.shape[axis + 1 :],
    )
    work_dtype = utils.get_promoted_dtype(x.dtype, mx.float32)
    grouped_x = types.Sequence(
        mx.reshape(x.values.astype(work_dtype), grouped_shape), x.mask
    )
    kept_axes = (0, 1, axis) if self.config.cumulative else (0, axis)
    reduction_axes = tuple(
        ax for ax in range(len(grouped_shape)) if ax not in kept_axes
    )
    group_mean, group_var, state = _masked_moments(
        grouped_x,
        reduction_axes,
        cumulative_axis=1 if self.config.cumulative else None,
        state=state,
    )
    grouped_values = _zero_safe_rsqrt_mul(
        grouped_x.values - group_mean, group_var, self.config.epsilon
    )
    values = mx.reshape(grouped_values, x.shape)
    feature_shape = [1] * values.ndim
    feature_shape[axis] = axis_size
    if self.config.use_scale:
      assert self.scale is not None
      values = values * mx.reshape(self.scale.astype(work_dtype), feature_shape)
    if self.config.use_bias:
      assert self.bias is not None
      values = values + mx.reshape(self.bias.astype(work_dtype), feature_shape)
    return types.Sequence(values.astype(x.dtype), x.mask), state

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
    del training
    if not self.supports_step:
      raise ValueError(
          'Step-wise processing requires cumulative mode for'
          ' GroupNormalization.'
      )
    y, state = self._normalize(x, state, constants=constants)
    assert state is not None
    return y, state

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    y, _ = self._normalize(x, None, constants=constants)
    return y
