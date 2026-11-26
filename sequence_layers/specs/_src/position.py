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
"""Specification for position and timing sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Sequence
import dataclasses
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec


class AddTimingSignal[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.PreservesShape,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Adds sinusoids at varying frequencies to the input channels dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for AddTimingSignal."""

    # Minimum timescale for the geometric frequency progression.
    min_timescale: float = 1.0
    # Maximum timescale for the geometric frequency progression.
    max_timescale: float = 1.0e4
    # Whether to multiply the timing signal by a learned scalar scale.
    trainable_scale: bool = False
    # Channel axes over which the timing signal's entries vary.
    axes: int | Sequence[int] | None = None
    param_dtype: types_spec.DType = None
    # If true, advances the position counter only on valid timesteps; if false,
    # uses physical timestep indices.
    only_advance_position_for_valid_timesteps: bool = True
    name: str | None = None


class ApplyRotaryPositionalEncoding[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.PreservesShape,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies Rotary Positional Encodings (RoPE) to the sequence.

  RoPE (Su et al., "RoFormer: Enhanced Transformer with Rotary Position
  Embedding", https://arxiv.org/abs/2104.09864) splits the `D` channels along
  `axis` into `D / 2` pairs `(x1_i, x2_i)` and rotates pair `i` by the angle
  `theta_i = pos * max_wavelength**(-2i / D)`:

    y1_i = x1_i * cos(theta_i) - x2_i * sin(theta_i)
    y2_i = x2_i * cos(theta_i) + x1_i * sin(theta_i)

  where `pos = (position + position_offset) * position_scale`. Pair `i` is
  channels `(i, i + D / 2)`, or `(2i, 2i + 1)` when `interleaved=True`. The dot
  product of a query and a key rotated this way depends on their positions only
  through the difference of the positions.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for ApplyRotaryPositionalEncoding."""

    # Maximum wavelength of the geometric frequency progression.
    max_wavelength: float
    # Channel axis (indexing [batch, time, *channels]) along which pairs are
    # rotated. Must refer to an even-sized channel dimension (axis > 1 after
    # resolving negative indices).
    axis: int = -1
    # If true, advances the position counter only on valid timesteps; if false,
    # uses physical timestep indices.
    only_advance_position_for_valid_timesteps: bool = True
    # Whether RoPE computes position angles in at least float32 precision.
    positions_in_at_least_fp32: bool = True
    # Optional key in constants supplying [batch, time] positions instead of
    # tracking position internally. Incompatible with
    # only_advance_position_for_valid_timesteps=True.
    positions_name: str | None = None
    # Additive offset applied to positions before scaling:
    # (positions + position_offset) * position_scale.
    position_offset: float = 0.0
    # Multiplicative scale applied to offset positions before computing angles.
    position_scale: float = 1.0
    # If true, rotates adjacent even/odd pairs (0::2, 1::2) instead of
    # first/second halves (:D//2, D//2:).
    interleaved: bool = False
    name: str | None = None


@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for position symbols on a `sequence_layers.<backend>` module."""

  # pylint: disable=invalid-name,missing-function-docstring

  @property
  def AddTimingSignal(self) -> type[AddTimingSignal[Any, Any]]:
    ...

  @property
  def ApplyRotaryPositionalEncoding(
      self,
  ) -> type[ApplyRotaryPositionalEncoding[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
