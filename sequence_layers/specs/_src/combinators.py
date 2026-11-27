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
"""Specifications for combinator sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Sequence as TypingSequence
import dataclasses
import fractions
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec


class SerialCombinatorMixin[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](metaclass=abc.ABCMeta):
  """Mixin specification for serial processing over child layers."""

  @property
  @abc.abstractmethod
  def supports_step(self) -> bool:
    """Whether all child layers support step-wise execution."""

  @property
  @abc.abstractmethod
  def input_latency(self) -> int:
    """Accumulated input latency across child layers."""

  @property
  @abc.abstractmethod
  def output_latency(self) -> int:
    """Accumulated output latency across child layers."""

  @property
  @abc.abstractmethod
  def receptive_field(self) -> types_spec.ReceptiveField:
    """Union receptive field across output steps."""

  @property
  @abc.abstractmethod
  def receptive_field_per_step(self) -> dict[int, types_spec.ReceptiveField]:
    """Receptive field per output step."""

  @abc.abstractmethod
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    """Propagates `input_latency` backward through child layers."""

  @abc.abstractmethod
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    """Propagates `output_latency` forward through child layers."""

  @property
  @abc.abstractmethod
  def block_size(self) -> int:
    """Accumulated input block size across child layers."""

  @property
  @abc.abstractmethod
  def output_ratio(self) -> fractions.Fraction:
    """Product of child layer output ratios."""

  @abc.abstractmethod
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ShapeDTypeT,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.State:
    """Returns tuple of initial states for child layers."""

  @abc.abstractmethod
  def get_output_dtype(
      self,
      input_dtype: types_spec.DType,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.DType:
    """Returns output dtype after running child layers serially."""

  @abc.abstractmethod
  def get_output_shape(
      self,
      input_shape: types_spec.ShapeLike,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Shape:
    """Returns output channel shape after running child layers serially."""

  @abc.abstractmethod
  def step_with_emits(
      self,
      x: SequenceT,
      state: types_spec.State,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[SequenceT, types_spec.State, types_spec.Emits]:
    """Steps `x` through child layers serially, collecting keyed emits."""

  @abc.abstractmethod
  def layer_with_emits(
      self,
      x: SequenceT,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[SequenceT, types_spec.Emits]:
    """Runs `x` through child layers serially, collecting keyed emits."""


class Serial[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    SerialCombinatorMixin[SequenceT, ShapeDTypeT],
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A combinator that processes child `SequenceLayer`s serially."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Serial."""

    layers: TypingSequence[types_spec.SequenceLayerConfig]
    name: str | None = None


class SerialModules[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    SerialCombinatorMixin[SequenceT, ShapeDTypeT],
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A serial combinator wrapping pre-constructed `SequenceLayer` instances."""


class Parallel[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies child layers in parallel and combines their outputs."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Parallel."""

    layers: TypingSequence[types_spec.SequenceLayerConfig]
    # How branch outputs are broadcast and combined (CombinationMode; defaults
    # to STACK on backends).
    combination: Any = None
    name: str | None = None


class ParallelChannels[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies a shared-parameter layer across `num_groups` channel splits."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for ParallelChannels."""

    child_layer: types_spec.SequenceLayerConfig
    # Number of equal groups to split the final channel dimension into.
    num_groups: int
    # How group outputs are broadcast and combined (CombinationMode; defaults
    # to STACK on backends).
    combination: Any = None
    name: str | None = None


class Residual[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    SerialCombinatorMixin[SequenceT, ShapeDTypeT],
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A residual wrapper computing `residual_function(body(x), shortcut(x))`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Residual."""

    layers: TypingSequence[types_spec.SequenceLayerConfig]
    # Shortcut branch layer configs; defaults to Identity when None.
    shortcut_layers: TypingSequence[types_spec.SequenceLayerConfig] | None = (
        None
    )
    name: str | None = None

  @abc.abstractmethod
  def residual_function(
      self, y_body: SequenceT, y_shortcut: SequenceT
  ) -> SequenceT:
    """Combines the body and shortcut outputs."""


class Repeat[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Emitting[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Repeats a `SequenceLayer` `num_repeats` times sequentially."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Repeat."""

    layer: types_spec.SequenceLayerConfig
    num_repeats: int
    name: str | None = None


class CombinationMode(Protocol):
  """Structural protocol for backend `CombinationMode` enum members."""

  @property
  def name(self) -> str:
    """The enum member's name."""
    ...

  STACK: Any
  CONCAT: Any
  ADD: Any
  MEAN: Any
  PRODUCT: Any


@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for combinator symbols in `sequence_layers.<backend>`."""

  # pylint: disable=invalid-name,missing-function-docstring

  # Enums.

  @property
  def CombinationMode(self) -> type[CombinationMode]:
    ...

  # Mixins.

  @property
  def SerialCombinatorMixin(self) -> type[SerialCombinatorMixin[Any, Any]]:
    ...

  # Layers.

  @property
  def Parallel(self) -> type[Parallel[Any, Any]]:
    ...

  @property
  def ParallelChannels(self) -> type[ParallelChannels[Any, Any]]:
    ...

  @property
  def Repeat(self) -> type[Repeat[Any, Any]]:
    ...

  @property
  def Residual(self) -> type[Residual[Any, Any]]:
    ...

  @property
  def Serial(self) -> type[Serial[Any, Any]]:
    ...

  @property
  def SerialModules(self) -> type[SerialModules[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
