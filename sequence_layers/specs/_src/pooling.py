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
"""Specifications for pooling sequence layers.

See the corresponding `_behaviors` module for shared behavior tests.
"""

import abc
from collections.abc import Sequence
import dataclasses
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec


class _BasePooling[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Base specification for pooling layers."""


class MinPooling1D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    _BasePooling[SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Specification for `MinPooling1D`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `MinPooling1D`."""

    pool_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types_spec.PaddingModeString = types_spec.PaddingMode.VALID.value
    name: str | None = None


class MaxPooling1D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    _BasePooling[SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Specification for `MaxPooling1D`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `MaxPooling1D`."""

    pool_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types_spec.PaddingModeString = types_spec.PaddingMode.VALID.value
    name: str | None = None


class AveragePooling1D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    _BasePooling[SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Specification for `AveragePooling1D`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `AveragePooling1D`."""

    pool_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types_spec.PaddingModeString = types_spec.PaddingMode.VALID.value
    # If true, divide by the number of valid timesteps in each window instead
    # of pool_size.
    masked_average: bool = False
    name: str | None = None


class MinPooling2D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    _BasePooling[SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Specification for `MinPooling2D`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `MinPooling2D`."""

    pool_size: int | Sequence[int]
    strides: int | Sequence[int] = 1
    dilation_rate: int | Sequence[int] = 1
    # Padding mode along the time axis; streaming requires causal,
    # causal_valid, reverse_causal, reverse_causal_valid, or semicausal.
    time_padding: types_spec.PaddingModeString = (
        types_spec.PaddingMode.VALID.value
    )
    # Padding mode or explicit (left, right) padding along the spatial axis.
    spatial_padding: types_spec.PaddingModeString | tuple[int, int] = (
        types_spec.PaddingMode.SAME.value
    )
    name: str | None = None


class MaxPooling2D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    _BasePooling[SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Specification for `MaxPooling2D`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `MaxPooling2D`."""

    pool_size: int | Sequence[int]
    strides: int | Sequence[int] = 1
    dilation_rate: int | Sequence[int] = 1
    # Padding mode along the time axis; streaming requires causal,
    # causal_valid, reverse_causal, reverse_causal_valid, or semicausal.
    time_padding: types_spec.PaddingModeString = (
        types_spec.PaddingMode.VALID.value
    )
    # Padding mode or explicit (left, right) padding along the spatial axis.
    spatial_padding: types_spec.PaddingModeString | tuple[int, int] = (
        types_spec.PaddingMode.SAME.value
    )
    name: str | None = None


class AveragePooling2D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    _BasePooling[SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Specification for `AveragePooling2D`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for `AveragePooling2D`."""

    pool_size: int | Sequence[int]
    strides: int | Sequence[int] = 1
    dilation_rate: int | Sequence[int] = 1
    # Padding mode along the time axis; streaming requires causal,
    # causal_valid, reverse_causal, reverse_causal_valid, or semicausal.
    time_padding: types_spec.PaddingModeString = (
        types_spec.PaddingMode.VALID.value
    )
    # Padding mode or explicit (left, right) padding along the spatial axis.
    spatial_padding: types_spec.PaddingModeString | tuple[int, int] = (
        types_spec.PaddingMode.SAME.value
    )
    # If true, divide by the number of valid elements in each window instead
    # of the full window size.
    masked_average: bool = False
    name: str | None = None


# pylint: disable=invalid-name,missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for pooling symbols on a `sequence_layers.<backend>` module."""

  @property
  def AveragePooling1D(self) -> type[AveragePooling1D[Any, Any]]:
    ...

  @property
  def AveragePooling2D(self) -> type[AveragePooling2D[Any, Any]]:
    ...

  @property
  def MaxPooling1D(self) -> type[MaxPooling1D[Any, Any]]:
    ...

  @property
  def MaxPooling2D(self) -> type[MaxPooling2D[Any, Any]]:
    ...

  @property
  def MinPooling1D(self) -> type[MinPooling1D[Any, Any]]:
    ...

  @property
  def MinPooling2D(self) -> type[MinPooling2D[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
