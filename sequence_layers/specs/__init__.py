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

# backend, initializers, and utils below shadow the modules in their
# annotations.
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import initializers as initializers_spec
from sequence_layers.specs import utils as utils_spec
from sequence_layers.specs._src import attention as attention_spec
from sequence_layers.specs._src import combinators as combinators_spec
from sequence_layers.specs._src import conditioning as conditioning_spec
from sequence_layers.specs._src import convolution as convolution_spec
from sequence_layers.specs._src import dense as dense_spec
from sequence_layers.specs._src import dsp as dsp_spec
from sequence_layers.specs._src import normalization as normalization_spec
from sequence_layers.specs._src import pooling as pooling_spec
from sequence_layers.specs._src import position as position_spec
from sequence_layers.specs._src import simple as simple_spec
from sequence_layers.specs._src import types as types_spec


@runtime_checkable
class ModuleSpec(
    types_spec.ModuleSpec,
    simple_spec.ModuleSpec,
    convolution_spec.ModuleSpec,
    dense_spec.ModuleSpec,
    normalization_spec.ModuleSpec,
    position_spec.ModuleSpec,
    conditioning_spec.ModuleSpec,
    combinators_spec.ModuleSpec,
    dsp_spec.ModuleSpec,
    pooling_spec.ModuleSpec,
    attention_spec.ModuleSpec,
    Protocol,
):
  """Protocol for a backend-specific SequenceLayers module (sequence_layers.<backend> as sl)."""

  # pylint: disable=missing-function-docstring

  @property
  def backend(self) -> backend_spec.ModuleSpec:
    ...

  @property
  def initializers(self) -> initializers_spec.ModuleSpec:
    ...

  @property
  def utils(self) -> utils_spec.ModuleSpec:
    ...


__all__ = ['ModuleSpec']
