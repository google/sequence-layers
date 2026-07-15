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
"""Lightweight typing utilities for MLX sequence layers.

Provides type annotation helpers compatible with the jaxtyping-style API
used in the JAX version, but without JAX dependencies. Since runtime type
checking is disabled, these are purely for documentation and IDE support.
"""

from typing import Any, Callable, TypeVar

import mlx.core as mx
import numpy as np

try:
  from jaxtyping import Float, Int, Shaped, PyTree
except ImportError:
  # Fallback: define no-op type aliases if jaxtyping is not available.
  Float = Any
  Int = Any
  Shaped = Any
  PyTree = Any


class _MetaArrayT(type):
  types = ()

  def __instancecheck__(cls, obj):
    return isinstance(obj, cls.types)


class ArrayT(metaclass=_MetaArrayT):
  types = (mx.array, np.ndarray)


ScalarInt = Any
ScalarFloat = Any
AnyPyTree = Any

_F = TypeVar('_F', bound=Callable)


def typed(function: _F) -> _F:
  """No-op decorator for type-checked functions (runtime checking disabled)."""
  return function
