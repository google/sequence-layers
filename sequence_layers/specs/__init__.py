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

# `backend` and `initializers` below shadow the modules in their annotations.
from sequence_layers.specs import backend as backend_module
from sequence_layers.specs import initializers as initializers_module
from sequence_layers.specs._src import types as types_module
from sequence_layers.specs._src.types import MaskedSequence
from sequence_layers.specs._src.types import Sequence
from sequence_layers.specs._src.types import SequenceLayer
from sequence_layers.specs._src.types import SequenceLayerConfig


@runtime_checkable
class ModuleSpec(types_module.ModuleSpec, Protocol):
  """Protocol for a backend-specific SequenceLayers module (sequence_layers.<backend> as sl)."""

  # pylint: disable=missing-function-docstring

  @property
  def backend(self) -> backend_module.ModuleSpec:
    ...

  @property
  def initializers(self) -> initializers_module.ModuleSpec:
    ...


__all__ = [
    'ModuleSpec',
    'Sequence',
    'MaskedSequence',
    'SequenceLayer',
    'SequenceLayerConfig',
]
