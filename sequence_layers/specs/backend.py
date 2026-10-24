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
"""Specification for backend-specific helpers."""

import abc
from typing import Any, Protocol, runtime_checkable
from typing import Sequence as TypingSequence

from sequence_layers.specs._src import types as types_spec

Array = types_spec.Array


# pylint: disable=invalid-name
@runtime_checkable
class xp(Protocol):
  """NumPy-compatible interface to enable generic behavior tests.

  https://numpy.org/doc/stable/reference/routines.html#routines
  https://docs.jax.dev/en/latest/jax.numpy.html
  """

  # The backend's own dtypes, for behavior tests to pass to layers. Since
  # 64-bit types (float64, int64, complex128) are rarely used and unavailable
  # by default in certain backends, e.g., JAX, we do not include them in specs
  # for now.
  bool_: Any
  int32: Any
  float16: Any
  bfloat16: Any
  float32: Any
  complex64: Any

  @abc.abstractmethod
  def array(self, a: Any, dtype: Any = None) -> Array:
    """Creates an array."""

  @abc.abstractmethod
  def zeros(self, shape: tuple[int, ...], dtype: Any = None) -> Array:
    """Creates an array of zeros."""

  @abc.abstractmethod
  def concatenate(self, arrays: TypingSequence[Array], axis: int = 0) -> Array:
    """Concatenates a list of arrays."""

  @abc.abstractmethod
  def broadcast_to(self, array: Array, shape: tuple[int, ...]) -> Array:
    """Broadcasts an array to a new shape."""

  @abc.abstractmethod
  def abs(self, x: Array) -> Array:
    """Computes absolute value."""

  @abc.abstractmethod
  def exp(self, x: Array) -> Array:
    """Computes exponential."""

  @abc.abstractmethod
  def log(self, x: Array) -> Array:
    """Computes natural logarithm."""


@runtime_checkable
class nn(Protocol):
  """Protocol for neural network operations (activations)."""

  @abc.abstractmethod
  def relu(self, x: Array) -> Array:
    """Computes ReLU activation."""

  @abc.abstractmethod
  def sigmoid(self, x: Array) -> Array:
    """Computes sigmoid activation."""

  @abc.abstractmethod
  def tanh(self, x: Array) -> Array:
    """Computes tanh activation."""

  @abc.abstractmethod
  def swish(self, x: Array) -> Array:
    """Computes swish activation."""

  @abc.abstractmethod
  def gelu(self, x: Array) -> Array:
    """Computes GeLU activation."""

  @abc.abstractmethod
  def elu(self, x: Array) -> Array:
    """Computes ELU activation."""

  @abc.abstractmethod
  def softplus(self, x: Array) -> Array:
    """Computes softplus activation."""

  @abc.abstractmethod
  def softmax(self, x: Array, axis: int = -1) -> Array:
    """Computes softmax activation."""


# pylint: disable=invalid-name
# pylint: disable=missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for sequence_layers.<backend>.backend."""

  @property
  @abc.abstractmethod
  def xp(self) -> xp:
    ...

  @property
  @abc.abstractmethod
  def nn(self) -> nn:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
]
