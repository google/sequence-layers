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
"""Specification for normalization sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Sequence
import dataclasses
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec


class L2Normalize[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """L2 normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for L2Normalize."""

    axis: int | Sequence[int] = -1
    epsilon: float = 1e-12
    name: str | None = None


class LayerNormalization[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Layer normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for LayerNormalization."""

    axis: int | Sequence[int] = -1
    epsilon: float = 1e-6
    use_bias: bool = True
    use_scale: bool = True
    bias_init: types_spec.Initializer | None = None
    scale_init: types_spec.Initializer | None = None
    # If true, computes mean and variance reductions in at least float32.
    reductions_in_at_least_fp32: bool = True
    param_dtype: types_spec.DType = None
    name: str | None = None


class RMSNormalization[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Root-mean-square normalization over the specified channel axes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for RMSNormalization."""

    axis: int | Sequence[int] = -1
    epsilon: float = 1e-6
    use_scale: bool = True
    scale_init: types_spec.Initializer | None = None
    # If true, computes mean-square reductions in at least float32.
    reductions_in_at_least_fp32: bool = True
    param_dtype: types_spec.DType = None
    name: str | None = None


class BatchNormalization[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Batch normalization over a single channel axis."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for BatchNormalization."""

    axis: int = -1
    # Decay rate for the exponential moving average of batch statistics.
    momentum: float = 0.99
    epsilon: float = 0.001
    use_bias: bool = True
    use_scale: bool = True
    bias_init: types_spec.Initializer | None = None
    scale_init: types_spec.Initializer | None = None
    # If true, estimates batch variance from E[x^2] - (E[x])^2.
    use_fast_variance: bool = True
    param_dtype: types_spec.DType = None
    name: str | None = None


class GroupNormalization[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Group normalization over a single channel axis (and valid time)."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for GroupNormalization."""

    num_groups: int
    axis: int = -1
    epsilon: float = 1e-6
    # If true, normalizes over valid timesteps up to the current step, enabling
    # step-wise execution.
    cumulative: bool = False
    use_bias: bool = True
    use_scale: bool = True
    bias_init: types_spec.Initializer | None = None
    scale_init: types_spec.Initializer | None = None
    param_dtype: types_spec.DType = None
    name: str | None = None


@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for normalization symbols on a SequenceLayers backend module."""

  # pylint: disable=invalid-name,missing-function-docstring

  @property
  def BatchNormalization(self) -> type[BatchNormalization[Any, Any]]:
    ...

  @property
  def GroupNormalization(self) -> type[GroupNormalization[Any, Any]]:
    ...

  @property
  def L2Normalize(self) -> type[L2Normalize[Any, Any]]:
    ...

  @property
  def LayerNormalization(self) -> type[LayerNormalization[Any, Any]]:
    ...

  @property
  def RMSNormalization(self) -> type[RMSNormalization[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
