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
"""Specification for sequence_layers backend implementations.

https://typing.python.org/en/latest/spec/protocol.html#modules-as-implementations-of-protocols
"""

from typing import Protocol, runtime_checkable

# Imported as `<name>_module` because `ModuleSpec` below has properties named
# `types`, `backend` and `initializers`, which would shadow the modules in its
# annotations.
from sequence_layers.specs import backend as backend_module
from sequence_layers.specs import initializers as initializers_module
from sequence_layers.specs import types as types_module
from sequence_layers.specs.types import MaskedSequence
from sequence_layers.specs.types import Sequence
from sequence_layers.specs.types import SequenceLayer
from sequence_layers.specs.types import SequenceLayerConfig


@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for a backend-specific SequenceLayers module (sequence_layers.<backend> as sl)."""

  # pylint: disable=missing-function-docstring

  @property
  def __name__(self) -> str:
    ...

  @property
  def types(self) -> types_module.ModuleSpec:
    ...

  @property
  def backend(self) -> backend_module.ModuleSpec:
    ...

  @property
  def initializers(self) -> initializers_module.ModuleSpec:
    ...

  # pylint: disable=invalid-name

  # Identifiers that backend-specific implementations should expose at top
  # level. Demonstrating read-only allows for covariance (subclasses of
  # types_module.Sequence to satisfy the protocol).

  @property
  def Sequence(self) -> type[types_module.Sequence]:
    ...

  @property
  def MaskedSequence(self) -> type[types_module.MaskedSequence]:
    ...

  @property
  def SequenceLayer(self) -> type[types_module.SequenceLayer]:
    ...

  @property
  def SequenceLayerConfig(self) -> type[types_module.SequenceLayerConfig]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property) and name != '__name__'
] + [
    'ModuleSpec',
]
