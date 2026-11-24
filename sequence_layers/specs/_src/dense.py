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
"""Specification for dense sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec


class Dense[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A basic dense layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Dense."""

    features: int
    use_bias: bool = True
    activation: Callable[[Any], Any] | None = None
    # Computation and output dtype; None promotes input and param_dtype.
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    # Called with shape (in_features, features).
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


class EinsumDense[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A dense layer that transforms the channel shape with an einsum equation."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for EinsumDense."""

    # Einsum equation of the form ...X,Y->...Z broadcasting over batch and time.
    equation: str
    # Expected output channel shape; None entries are inferred from the input.
    output_shape: Sequence[int | None]
    # Output axis labels from equation to apply a bias to; empty disables bias.
    bias_axes: str = ''
    activation: Callable[[Any], Any] | None = None
    # Computation and output dtype; None promotes input and param_dtype.
    compute_dtype: types_spec.DType | None = None
    param_dtype: types_spec.DType = None
    kernel_init: types_spec.Initializer | None = None
    bias_init: types_spec.Initializer | None = None
    name: str | None = None


# pylint: disable=invalid-name,missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for dense layers on `sequence_layers.<backend>`."""

  @property
  def Dense(self) -> type[Dense[Any, Any]]:
    ...

  @property
  def EinsumDense(self) -> type[EinsumDense[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
