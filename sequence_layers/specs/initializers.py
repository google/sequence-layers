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
"""Specification for `sequence_layers.<backend>.initializers`.

An `Initializer` is a callable `init(key, shape, dtype) -> Array` for real and
integer dtypes (complex dtypes are outside this specification). `zeros` and
`ones` are `Initializer` callables directly, while `zeros_init`, `ones_init`,
and the random entry points (`normal`, `uniform`, `variance_scaling`, etc.) are
factories that return an `Initializer`.

Names, parameters, defaults, and fan conventions currently parallel
`jax.nn.initializers`.
"""

import abc
from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec

Array = types_spec.Array
DType = types_spec.DType
VarianceScalingMode = Literal['fan_in', 'fan_out', 'fan_avg', 'fan_geo_avg']
VarianceScalingDistribution = Literal['truncated_normal', 'normal', 'uniform']


@runtime_checkable
class Initializer(Protocol):
  """Protocol for initializer functions."""

  @abc.abstractmethod
  def __call__(
      self,
      key: Any,
      shape: Sequence[int],
      dtype: DType = ...,
  ) -> Array:
    """Returns an array of the given shape and dtype."""


# pylint: disable=missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for `sequence_layers.<backend>.initializers`."""

  @abc.abstractmethod
  def zeros(self, key: Any, shape: Sequence[int], dtype: DType = ...) -> Array:
    ...

  @abc.abstractmethod
  def ones(self, key: Any, shape: Sequence[int], dtype: DType = ...) -> Array:
    ...

  @abc.abstractmethod
  def zeros_init(self) -> Initializer:
    ...

  @abc.abstractmethod
  def ones_init(self) -> Initializer:
    ...

  @abc.abstractmethod
  def normal(self, stddev: float = ..., dtype: DType = ...) -> Initializer:
    ...

  @abc.abstractmethod
  def uniform(self, scale: float = ..., dtype: DType = ...) -> Initializer:
    ...

  @abc.abstractmethod
  def variance_scaling(
      self,
      scale: float,
      mode: VarianceScalingMode,
      distribution: VarianceScalingDistribution,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def glorot_uniform(
      self,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def glorot_normal(
      self,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def lecun_uniform(
      self,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def lecun_normal(
      self,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def he_uniform(
      self,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def he_normal(
      self,
      in_axis: int | Sequence[int] = ...,
      out_axis: int | Sequence[int] = ...,
      batch_axis: int | Sequence[int] = ...,
      dtype: DType = ...,
  ) -> Initializer:
    ...

  @abc.abstractmethod
  def truncated_normal(
      self,
      stddev: float = ...,
      dtype: DType = ...,
      lower: float = ...,
      upper: float = ...,
  ) -> Initializer:
    ...


__all__ = [
    'Initializer',
    'ModuleSpec',
    'VarianceScalingDistribution',
    'VarianceScalingMode',
]
