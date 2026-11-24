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
"""MLX weight initializers implementing `sequence_layers.specs.initializers`."""

from collections.abc import Sequence
import math
from typing import Any

import mlx.core as mx
from sequence_layers.mlx._src import types
from sequence_layers.specs import initializers as spec


def _axes_size(shape: tuple[int, ...], axis: int | Sequence[int]) -> int:
  if isinstance(axis, int):
    return shape[axis]
  return math.prod(shape[i] for i in axis)


def _compute_fans(
    shape: tuple[int, ...],
    in_axis: int | Sequence[int],
    out_axis: int | Sequence[int],
    batch_axis: int | Sequence[int],
) -> tuple[float, float]:
  """Computes (fan_in, fan_out) for a weight shape."""
  if isinstance(in_axis, int) and in_axis == -2 and len(shape) <= 1:
    raise ValueError(
        f"Can't compute input and output sizes of a {len(shape)}-dimensional"
        ' weights tensor with default in_axis. Must be at least 2D or specify'
        ' in_axis explicitly.'
    )
  in_size = _axes_size(shape, in_axis)
  out_size = _axes_size(shape, out_axis)
  batch_size = _axes_size(shape, batch_axis)
  denominator = in_size * out_size * batch_size
  receptive_field_size = (
      math.prod(shape) / denominator if denominator != 0 else 0
  )
  return in_size * receptive_field_size, out_size * receptive_field_size


def zeros(
    key: Any, shape: Sequence[int], dtype: mx.Dtype | None = None
) -> mx.array:
  """Initializer callable that returns an array of zeros (`key` is unused)."""
  del key
  return mx.zeros(tuple(shape), dtype=dtype)


def ones(
    key: Any, shape: Sequence[int], dtype: mx.Dtype | None = None
) -> mx.array:
  """Initializer callable that returns an array of ones (`key` is unused)."""
  del key
  return mx.ones(tuple(shape), dtype=dtype)


def zeros_init() -> types.Initializer:
  """Factory that returns the `zeros` initializer."""
  return zeros


def ones_init() -> types.Initializer:
  """Factory that returns the `ones` initializer."""
  return ones


def normal(
    stddev: float = 1e-2, dtype: mx.Dtype | None = None
) -> types.Initializer:
  """Returns an initializer that samples a normal distribution."""

  def init(
      key: Any, shape: Sequence[int], dtype: mx.Dtype | None = dtype
  ) -> mx.array:
    return mx.random.normal(tuple(shape), dtype=dtype, key=key) * stddev

  return init


def uniform(
    scale: float = 1e-2, dtype: mx.Dtype | None = None
) -> types.Initializer:
  """Returns an initializer that samples uniformly from `[0, scale)`."""

  def init(
      key: Any, shape: Sequence[int], dtype: mx.Dtype | None = dtype
  ) -> mx.array:
    return mx.random.uniform(0.0, scale, tuple(shape), dtype=dtype, key=key)

  return init


def variance_scaling(
    scale: float,
    mode: spec.VarianceScalingMode,
    distribution: spec.VarianceScalingDistribution,
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns an initializer that adapts its scale to the weight shape."""

  def init(
      key: Any, shape: Sequence[int], dtype: mx.Dtype | None = dtype
  ) -> mx.array:
    shape_t = tuple(shape)
    fan_in, fan_out = _compute_fans(shape_t, in_axis, out_axis, batch_axis)
    if mode == 'fan_in':
      denominator = fan_in
    elif mode == 'fan_out':
      denominator = fan_out
    elif mode == 'fan_avg':
      denominator = (fan_in + fan_out) / 2
    elif mode == 'fan_geo_avg':
      denominator = math.sqrt(fan_in * fan_out)
    else:
      raise ValueError(f'Invalid mode argument for variance scaling: {mode}')
    variance = scale / denominator if denominator != 0 else 0.0

    if distribution == 'truncated_normal':
      # Constant from scipy.stats.truncnorm.std(a=-2, b=2, loc=0., scale=1.).
      stddev = math.sqrt(variance) / 0.87962566103423978
      res = mx.random.truncated_normal(-2.0, 2.0, shape_t, dtype=dtype, key=key)
      return res * stddev
    elif distribution == 'normal':
      res = mx.random.normal(shape_t, dtype=dtype, key=key)
      return res * math.sqrt(variance)
    elif distribution == 'uniform':
      limit = math.sqrt(3.0 * variance)
      return mx.random.uniform(-limit, limit, shape_t, dtype=dtype, key=key)
    raise ValueError(
        f'Invalid distribution argument for variance scaling: {distribution}'
    )

  return init


def glorot_uniform(
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns a Glorot (Xavier) uniform initializer."""
  return variance_scaling(
      1.0, 'fan_avg', 'uniform', in_axis, out_axis, batch_axis, dtype
  )


def glorot_normal(
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns a Glorot (Xavier) truncated-normal initializer."""
  return variance_scaling(
      1.0, 'fan_avg', 'truncated_normal', in_axis, out_axis, batch_axis, dtype
  )


def lecun_uniform(
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns a LeCun uniform initializer."""
  return variance_scaling(
      1.0, 'fan_in', 'uniform', in_axis, out_axis, batch_axis, dtype
  )


def lecun_normal(
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns a LeCun truncated-normal initializer."""
  return variance_scaling(
      1.0, 'fan_in', 'truncated_normal', in_axis, out_axis, batch_axis, dtype
  )


def he_uniform(
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns a He (Kaiming) uniform initializer."""
  return variance_scaling(
      2.0, 'fan_in', 'uniform', in_axis, out_axis, batch_axis, dtype
  )


def he_normal(
    in_axis: int | Sequence[int] = -2,
    out_axis: int | Sequence[int] = -1,
    batch_axis: int | Sequence[int] = (),
    dtype: mx.Dtype | None = None,
) -> types.Initializer:
  """Returns a He (Kaiming) truncated-normal initializer."""
  return variance_scaling(
      2.0, 'fan_in', 'truncated_normal', in_axis, out_axis, batch_axis, dtype
  )


def truncated_normal(
    stddev: float = 1e-2,
    dtype: mx.Dtype | None = None,
    lower: float = -2.0,
    upper: float = 2.0,
) -> types.Initializer:
  """Returns an initializer that samples a truncated normal distribution."""

  def init(
      key: Any, shape: Sequence[int], dtype: mx.Dtype | None = dtype
  ) -> mx.array:
    res = mx.random.truncated_normal(
        lower, upper, tuple(shape), dtype=dtype, key=key
    )
    return res * stddev

  return init


__all__ = [
    'zeros',
    'ones',
    'zeros_init',
    'ones_init',
    'normal',
    'uniform',
    'variance_scaling',
    'glorot_uniform',
    'glorot_normal',
    'lecun_uniform',
    'lecun_normal',
    'he_uniform',
    'he_normal',
    'truncated_normal',
]
