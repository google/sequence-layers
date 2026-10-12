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
"""Wrappers for making jaxtyping easier to use with MLX.

Mirrors the public names of `sequence_layers.jax.typing`, so annotations such as
`jt.Float[jt.ArrayT, 'B T D']` and `@jt.typed` read the same in both backends.
"""

import typing
from typing import Any, Callable, TypeAlias, override

from jaxtyping import AbstractDtype, Bool, config as jaxtyping_config, Float, Int, PyTree, Shaped, jaxtyped, TypeCheckError
import mlx.core as mx
import numpy as np
import typeguard

if typing.TYPE_CHECKING:
  # Static checkers see the array type MLX layers operate on, so annotations
  # like `Float[ArrayT, 'B T D']` accept `mx.array` and reject other types.
  ArrayT: TypeAlias = mx.array
else:

  class _MetaArrayT(type):
    types = ()

    @override
    def __instancecheck__(cls, obj):
      return isinstance(obj, cls.types)

  class ArrayT(metaclass=_MetaArrayT):
    types = (mx.array, np.ndarray)


Scalar = Shaped[ArrayT, ''] | Shaped[np.generic, '']
ScalarInt = Int[ArrayT, ''] | Int[np.generic, '']
ScalarFloat = Float[ArrayT, ''] | Float[np.generic, '']

AnyArray = Shaped[ArrayT, '...']

AnyPyTree = PyTree[AnyArray]

# Configure jaxtyping for cleaner error messages.
jaxtyping_config.update('jaxtyping_remove_typechecker_stack', True)

# TODO(b/417753029): OSS jaxtyping and typeguard are incompatible.
runtime_type_checking_enabled = False


def typed[F: Callable[..., Any]](function: F) -> F:
  """A decorator that enables runtime type checking."""
  if runtime_type_checking_enabled:
    return jaxtyped(function, typechecker=typeguard.typechecked)  # pyrefly: ignore[bad-return]
  return function
