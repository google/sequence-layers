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
"""Specification for convolution sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec

_SpatialPadding2D = types_spec.PaddingModeString | tuple[int, int]


class Conv1D[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """1D convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Conv1D."""

    filters: int
    kernel_size: int
    strides: int = 1
    dilation_rate: int = 1
    # Padding mode for the time dimension. Streamable when 'causal_valid',
    # 'reverse_causal_valid', 'causal', 'reverse_causal', or 'semicausal'.
    padding: types_spec.PaddingModeString = 'valid'
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[Any], Any] | None = None
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


class Conv2D[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """2D convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Conv2D."""

    filters: int
    # Kernel size as an int or (time, spatial) 2-tuple.
    kernel_size: int | Sequence[int]
    strides: int | Sequence[int] = 1
    dilation_rate: int | Sequence[int] = 1
    # Padding mode for the time dimension. Streamable when 'causal_valid',
    # 'reverse_causal_valid', 'causal', 'reverse_causal', or 'semicausal'.
    time_padding: types_spec.PaddingModeString = 'valid'
    # Padding mode or explicit (pad_left, pad_right) 2-tuple for the spatial
    # dimension.
    spatial_padding: _SpatialPadding2D = 'same'
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[Any], Any] | None = None
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


class DepthwiseConv1D[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """1D depthwise convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for DepthwiseConv1D."""

    kernel_size: int
    strides: int = 1
    # Number of output channels produced per input channel.
    depth_multiplier: int = 1
    dilation_rate: int = 1
    # Padding mode for the time dimension. Streamable when 'causal_valid',
    # 'reverse_causal_valid', 'causal', 'reverse_causal', or 'semicausal'.
    padding: types_spec.PaddingModeString = 'valid'
    use_bias: bool = True
    activation: Callable[[Any], Any] | None = None
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


class Conv1DTranspose[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """1D transposed convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Conv1DTranspose."""

    filters: int
    kernel_size: int
    strides: int = 1
    dilation_rate: int = 1
    # Padding mode for the time dimension ('valid', 'same', 'causal', or
    # 'semicausal_full'). Streamable only when 'causal'.
    padding: types_spec.PaddingModeString = 'valid'
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[Any], Any] | None = None
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


class Conv2DTranspose[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """2D transposed convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Conv2DTranspose."""

    filters: int
    # Kernel size as an int or (time, spatial) 2-tuple.
    kernel_size: int | Sequence[int]
    strides: int | Sequence[int] = 1
    dilation_rate: int | Sequence[int] = 1
    # Padding mode for the time dimension ('valid', 'same', 'causal', or
    # 'semicausal_full'). Streamable only when 'causal'.
    time_padding: types_spec.PaddingModeString = 'valid'
    # Padding mode ('valid', 'same', 'causal', or 'semicausal_full') or
    # explicit (pad_left, pad_right) 2-tuple for the spatial dimension.
    spatial_padding: _SpatialPadding2D = 'same'
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[Any], Any] | None = None
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


# pylint: disable=invalid-name
# pylint: disable=missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for sequence_layers.<backend>.convolution."""

  @property
  def Conv1D(self) -> type[Conv1D[Any, Any]]:
    ...

  @property
  def Conv2D(self) -> type[Conv2D[Any, Any]]:
    ...

  @property
  def DepthwiseConv1D(self) -> type[DepthwiseConv1D[Any, Any]]:
    ...

  @property
  def Conv1DTranspose(self) -> type[Conv1DTranspose[Any, Any]]:
    ...

  @property
  def Conv2DTranspose(self) -> type[Conv2DTranspose[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
