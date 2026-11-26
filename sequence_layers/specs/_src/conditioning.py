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
"""Specification for conditioning sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
import dataclasses
import enum
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec


class Conditioning[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Conditions sequence `x` on conditioning signal `c` from `constants`."""

  @enum.unique
  class Projection(enum.Enum):
    """The type of projection to perform before combining conditioning."""

    # Uses the conditioning signal directly without a learned projection.
    IDENTITY = 1
    # Projects every element of c at a timestep to projection_channel_shape (or
    # x.channel_shape when unspecified).
    LINEAR = 2
    # Projects every element of c at a timestep to
    # (2, *projection_channel_shape) for scale and shift.
    LINEAR_AFFINE = 3

  @enum.unique
  class Combination(enum.Enum):
    """The type of combination to perform between x and projected c."""

    # Broadcast-add conditioning.
    ADD = 1
    # Broadcast-concat conditioning at the end of the final channel axis.
    CONCAT = 2
    # Affine conditioning (x * (scale + affine_scale_offset) + shift). Requires
    # LINEAR_AFFINE projection.
    AFFINE = 3
    # Affine shift conditioning. Requires LINEAR projection.
    AFFINE_SHIFT = 4
    # Affine scale conditioning (x * (scale + affine_scale_offset)). Requires
    # LINEAR projection.
    AFFINE_SCALE = 5
    # Broadcast-multiply conditioning.
    MUL = 6
    # Broadcast-concat conditioning prepended on the final channel axis.
    CONCAT_BEFORE = 7

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Conditioning."""

    # Key in constants holding the conditioning Sequence or [batch, ...] array.
    conditioning_name: str
    # Projection applied to the conditioning signal before combination.
    projection: 'Conditioning.Projection'
    # Combination applied between x and the projected conditioning signal.
    combination: 'Conditioning.Combination'
    # Target channel shape when projection is LINEAR or LINEAR_AFFINE. Defaults
    # to x.channel_shape when None.
    projection_channel_shape: types_spec.ShapeLike | None = None
    # If true, expects the conditioning Sequence to be streamed in lockstep with
    # x during step().
    streaming: bool = False
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    # Additive offset applied to the scale in AFFINE and AFFINE_SCALE.
    affine_scale_offset: complex = 1.0
    name: str | None = None


@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for conditioning symbols on a backend `sequence_layers` module."""

  # pylint: disable=invalid-name,missing-function-docstring

  @property
  def Conditioning(self) -> type[Conditioning[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
