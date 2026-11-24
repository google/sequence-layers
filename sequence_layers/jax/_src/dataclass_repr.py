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
"""Concise, copy-pastable repr support for dataclasses."""

from collections.abc import Mapping
import contextvars
import dataclasses
import enum
import importlib
import io
import pprint
import reprlib
import sys
from typing import Any

import jax
import numpy as np

__all__ = (
    # go/keep-sorted start
    'DataclassReprMixin',
    'register_config_repr_alias',
    # go/keep-sorted end
)

# Maps a module name (a key of `sys.modules`) to the alias it is conventionally
# imported as. Used to prefix `DataclassReprMixin` constructors and non-literal
# leaf values (functions, dtypes, initializers, enums) in reprs so that they are
# copy-pastable Python, e.g.
# `sl.Dense.Config(features=8, activation=jax.nn.gelu)`.
_CONFIG_REPR_ALIASES: dict[str, str] = {
    'sequence_layers.jax': 'sl',
    'sequence_layers.jax.initializers': 'sl.initializers',
    'jax.numpy': 'jnp',
    'jax.nn': 'jax.nn',
    'jax.lax': 'jax.lax',
    'flax.linen.initializers': 'nn.initializers',
    'numpy': 'np',
}

_OMIT_DEFAULT_REPR_FIELDS: contextvars.ContextVar[bool] = (
    contextvars.ContextVar('_OMIT_DEFAULT_REPR_FIELDS', default=True)
)


class _Verbatim(str):
  """A string whose `repr` is itself, so `!r` and `pprint` emit it unquoted."""

  def __repr__(self) -> str:
    return super().__str__()


def register_config_repr_alias(module_name: str, alias: str) -> None:
  """Registers an import alias used to prefix `DataclassReprMixin` reprs.

  Any `DataclassReprMixin` subclass (such as a `SequenceLayerConfig`) or
  non-literal leaf value (such as a function, dtype, initializer, or `Enum`
  member) whose qualified name is reachable from `module_name` (i.e.
  `getattr`-ing its qualified name from the module yields the exact object) is
  rendered as `{alias}.{qualname}`. For example, if `my_project.layers`
  (conventionally imported as `ml`) exposes `MyLayer` with a nested `Config`:

    sl.register_config_repr_alias('my_project.layers', 'ml')
    repr(ml.MyLayer.Config(x=1))  # -> 'ml.MyLayer.Config(x=1)'

  Pre-registered aliases: `sequence_layers.jax` (`sl`),
  `sequence_layers.jax.initializers` (`sl.initializers`), `jax.numpy` (`jnp`),
  `jax.nn` (`jax.nn`), `jax.lax` (`jax.lax`), `flax.linen.initializers`
  (`nn.initializers`), and `numpy` (`np`).

  Args:
    module_name: The fully qualified module name (a key of `sys.modules`).
    alias: The name the module is conventionally imported as.
  """
  _CONFIG_REPR_ALIASES[module_name] = alias


def _resolve_qualname(module_name: str, qualname: str) -> Any:
  """Returns `module_name.qualname` if it is importable, otherwise None."""
  obj = sys.modules.get(module_name)
  for attr in qualname.split('.'):
    if obj is None:
      return None
    obj = getattr(obj, attr, None)
  return obj


def _config_repr_name(obj: Any) -> Any:
  """Returns a copy-pastable `_Verbatim` name for `obj`, or `obj` unchanged."""
  if isinstance(obj, np.dtype):
    return _Verbatim(f'jnp.dtype({obj.name!r})')
  if (
      repr_name := getattr(obj, '__dict__', {}).get('_sl_config_repr_name')
  ) is not None:
    return _Verbatim(repr_name)

  if isinstance(obj, enum.Enum):
    qualname: str | None = f'{type(obj).__qualname__}.{obj.name}'
  else:
    qualname = getattr(obj, '__qualname__', None)

  if isinstance(qualname, str):
    # `test_fn.<locals>.Layer.Config` -> `Layer.Config`.
    qualname = qualname.rpartition('<locals>.')[2]
    # Only prefix with an alias if the name actually resolves to `obj`.
    for module_name, alias in _CONFIG_REPR_ALIASES.items():
      if _resolve_qualname(module_name, qualname) is obj:
        return _Verbatim(f'{alias}.{qualname}')
    if isinstance(obj, type) and issubclass(obj, DataclassReprMixin):
      return _Verbatim(qualname)
  return obj


def _format_config_value(value: Any) -> Any:
  """Wraps leaf values (including inside plain containers) for config reprs."""
  if isinstance(value, DataclassReprMixin):
    return value
  # Exact type checks preserve NamedTuples (e.g. PartitionSpec, ChannelSpec).
  # pylint: disable=unidiomatic-typecheck
  if type(value) is tuple:
    return tuple(_format_config_value(v) for v in value)
  if type(value) is list:
    return [_format_config_value(v) for v in value]
  # pylint: enable=unidiomatic-typecheck
  if isinstance(value, Mapping):
    return {
        _format_config_value(k): _format_config_value(v)
        for k, v in value.items()
    }
  return _config_repr_name(value)


def _is_default_field_value(field: dataclasses.Field[Any], value: Any) -> bool:
  """Returns whether `value` is equal to `field`'s default value."""
  if field.default is not dataclasses.MISSING:
    default = field.default
  elif field.default_factory is not dataclasses.MISSING:
    default = field.default_factory()
  else:
    return False
  if value is default:
    return True
  if isinstance(value, (np.ndarray, jax.Array)):
    try:
      return bool(np.array_equal(value, default))
    except Exception:  # pylint: disable=broad-exception-caught
      return False
  try:
    return bool(value == default)
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _config_repr_fields(
    obj: 'DataclassReprMixin',
) -> list[dataclasses.Field[Any]]:
  """Returns the fields that should be rendered in `obj`'s repr.

  By default, only constructor arguments with non-default values are rendered,
  so that the repr is concise and evaluating it re-creates an equal instance.
  When called inside `DataclassReprMixin.verbose_repr()`, all
  `init=True, repr=True` fields are returned, including those at their default
  values.

  Args:
    obj: The dataclass instance to render.
  """
  if not dataclasses.is_dataclass(obj):
    return []
  omit_defaults = _OMIT_DEFAULT_REPR_FIELDS.get()
  return [
      field
      for field in dataclasses.fields(obj)
      if field.init
      and field.repr
      and not (
          omit_defaults
          and _is_default_field_value(field, getattr(obj, field.name))
      )
  ]


class DataclassReprMixin:
  """Base class providing concise, copy-pastable reprs for dataclasses.

  The `repr` (and `str`) of a subclass instance is a copy-pastable Python
  expression that re-creates it, e.g.
  `sl.Serial.Config(layers=(sl.Dense.Config(features=8),))`. Fields with default
  values are omitted (use `obj.verbose_repr()` to include them, e.g. when
  logging). The constructor name is derived from the class's `__qualname__` (so
  a `Config` nested in `MyLayer` renders as `MyLayer.Config`), prefixed with an
  alias registered via `register_config_repr_alias` if the class is reachable
  from that module. To override the name, e.g. for a dataclass that is not
  exported from an aliased module, pass `repr_name` as a class keyword:

    @dataclasses.dataclass(frozen=True)
    class MyConfig(sl.DataclassReprMixin, repr_name='ml.MyConfig'):
      ...
  """

  __slots__ = ()

  def __init_subclass__(cls, *, repr_name: str | None = None, **kwargs: Any):
    super().__init_subclass__(**kwargs)
    if repr_name is not None:
      # Read via cls.__dict__ so that subclasses do not inherit the override.
      setattr(cls, '_sl_config_repr_name', repr_name)
    # `@dataclasses.dataclass` (which runs after `__init_subclass__`) only
    # generates a `__repr__` if the class does not define one itself. Setting
    # these here makes every subclass use the base class implementations,
    # unless the subclass explicitly defines its own.
    if '__repr__' not in cls.__dict__:
      cls.__repr__ = DataclassReprMixin.__repr__
    # Guard against mixins defining `__str__` earlier in the MRO.
    if '__str__' not in cls.__dict__:
      cls.__str__ = DataclassReprMixin.__str__

  @reprlib.recursive_repr()
  def __repr__(self) -> str:
    args = ', '.join(
        f'{field.name}={_format_config_value(getattr(self, field.name))!r}'
        for field in _config_repr_fields(self)
    )
    return f'{_config_repr_name(type(self))}({args})'

  def __str__(self) -> str:
    # Delegate (rather than alias) so that custom `__repr__`s are respected.
    return repr(self)

  def verbose_repr(self, *, multiline: bool = False, width: int = 80) -> str:
    """Returns a repr including fields at their default values.

    Unlike `repr(obj)`, which omits default-valued fields for concision,
    `verbose_repr()` renders every `init=True, repr=True` field on this object
    and any nested `DataclassReprMixin` instances. This is useful when logging
    configs so that the recorded values do not depend on future default changes.

    Args:
      multiline: If True, formats with `pprint.pformat` across multiple lines
        when exceeding `width`.
      width: Maximum line width when `multiline=True`.

    Returns:
      The string representation of this dataclass instance including all
      default-valued fields.
    """
    token = _OMIT_DEFAULT_REPR_FIELDS.set(False)
    try:
      if multiline:
        return pprint.pformat(self, width=width)
      return repr(self)
    finally:
      _OMIT_DEFAULT_REPR_FIELDS.reset(token)

  def __treescope_repr__(self, path: str | None, subtree_renderer: Any) -> Any:
    """Renders this object in Treescope with the same name as `__repr__`."""
    # Only called by Treescope, so it has already been imported.
    rendering_parts = importlib.import_module('treescope.rendering_parts')
    children = rendering_parts.build_field_children(
        self,
        path,
        subtree_renderer,
        fields_or_attribute_names=_config_repr_fields(self),
    )
    return rendering_parts.build_foldable_tree_node_from_children(
        prefix=f'{_config_repr_name(type(self))}(',
        children=children,
        suffix=')',
        path=path,
    )


def _pprint_config(
    printer: Any,
    obj: DataclassReprMixin,
    stream: Any,
    indent: int,
    allowance: int,
    context: dict[int, int],
    level: int,
) -> None:
  """Formats a `DataclassReprMixin` across multiple lines for `pprint`.

  Mirrors `pprint`'s built-in dataclass support, which only applies to
  dataclasses using the dataclass-generated `__repr__`. Relies on private
  `pprint` internals, so falls back to the single-line repr if they change.

  Args:
    printer: The pretty printer.
    obj: The dataclass instance to format.
    stream: The stream to write to.
    indent: The current indentation level.
    allowance: The number of characters to reserve after `obj`.
    context: Ids of the objects currently being formatted (for recursion
      detection).
    level: The current nesting depth.
  """
  name = _config_repr_name(type(obj))
  items = [
      (field.name, _format_config_value(getattr(obj, field.name)))
      for field in _config_repr_fields(obj)
  ]
  # Format into a buffer so that a failure doesn't leave partial output.
  buffer = io.StringIO()
  try:
    buffer.write(f'{name}(')
    # No public pprint extension API.
    # pylint: disable=protected-access
    printer._format_namespace_items(
        items,
        buffer,
        indent + len(name) + 1,
        allowance,
        dict(context),  # Copied so that a failure can't corrupt it.
        level,
    )
    # pylint: enable=protected-access
    buffer.write(')')
  except Exception:  # pylint: disable=broad-exception-caught
    stream.write(repr(obj))
  else:
    stream.write(buffer.getvalue())


def _register_pprint_config() -> None:
  """Registers `_pprint_config`, if `pprint`'s internals are as expected."""
  # `pprint` looks up formatters by `type(obj).__repr__`. Every subclass shares
  # `DataclassReprMixin.__repr__` (see `DataclassReprMixin.__init_subclass__`)
  # unless it defines its own, so a single entry covers all of them.
  pretty_printer: Any = pprint.PrettyPrinter
  # pylint: disable=protected-access  # No public pprint extension API.
  try:
    dispatch = pretty_printer._dispatch
    format_items = pretty_printer._format_namespace_items
  except AttributeError:
    return
  # pylint: enable=protected-access
  if isinstance(dispatch, dict) and callable(format_items):
    dispatch[DataclassReprMixin.__repr__] = _pprint_config


_register_pprint_config()
