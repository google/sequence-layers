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
"""Converts JAX SequenceLayers configs and Linen parameters to MLX.

-   `convert_config` returns the MLX config equivalent to a JAX config. It is a
    standalone function so that configs need no `backend=` argument.
-   `load_linen_params` copies Linen-trained parameters into an MLX layer.

Each ported module registers its config converters (`register_config_converter`)
and parameter loaders (`register_converter`) here. Covered modules:
`attention`, `combinators`, `conditioning`, `convolution`, `dense`, `dsp`,
`normalization`, `pooling`, `position`, and `simple`.

Handles the structural differences between Linen (JAX/Flax) and MLX:
  - Flax `Partitioned` boxes -> unboxed NumPy arrays.
  - Linen parameter names -> MLX attributes (e.g. `Embedding`'s
    `embedding_param_name` -> `Embedding.embedding`).
  - Linen convolution kernels `(*spatial, in_per_group, out_features)` ->
    MLX `(out_features, *spatial, in_per_group)` (with spatial axes flipped for
    transposed convolutions).
"""

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
import dataclasses
import functools
import importlib
import inspect
import math
from typing import Any

from flax import linen as flax_nn
import jax
import jax.numpy as jnp
import mlx.core as mx
import mlx.nn as mlx_nn
import numpy as np
from sequence_layers.jax import attention as jax_attention
from sequence_layers.jax import combinators as jax_combinators
from sequence_layers.jax import conditioning as jax_conditioning
from sequence_layers.jax import convolution as jax_convolution
from sequence_layers.jax import dense as jax_dense
from sequence_layers.jax import dsp as jax_dsp
from sequence_layers.jax import normalization as jax_normalization
from sequence_layers.jax import pooling as jax_pooling
from sequence_layers.jax import position as jax_position
from sequence_layers.jax import signal as jax_signal
from sequence_layers.jax import simple as jax_simple
from sequence_layers.jax import utils as jax_utils
from sequence_layers.mlx import initializers as mlx_initializers
from sequence_layers.mlx import signal as mlx_signal
from sequence_layers.mlx._src import attention as mlx_attention
from sequence_layers.mlx._src import combinators as mlx_combinators
from sequence_layers.mlx._src import conditioning as mlx_conditioning
from sequence_layers.mlx._src import convolution as mlx_convolution
from sequence_layers.mlx._src import dense as mlx_dense
from sequence_layers.mlx._src import dsp as mlx_dsp
from sequence_layers.mlx._src import normalization as mlx_normalization
from sequence_layers.mlx._src import pooling as mlx_pooling
from sequence_layers.mlx._src import position as mlx_position
from sequence_layers.mlx._src import simple as mlx_simple
from sequence_layers.mlx._src import types as mlx_types
from sequence_layers.mlx._src import utils as mlx_utils
from sequence_layers.specs._src import types as types_spec

__all__ = (
    # go/keep-sorted start
    'check_unupdated_params',
    'collect_all_params',
    'convert_config',
    'load_linen_params',
    'map_activation',
    'map_initializer',
    'register_config_converter',
    'register_converter',
    'to_mx_dtype',
    # go/keep-sorted end
)

# ---------------------------------------------------------------------------
# Value mappings: dtypes, activations, and initializers.
# ---------------------------------------------------------------------------


def to_mx_dtype(dtype: Any) -> mx.Dtype:
  """Returns the MLX dtype of the arrays that JAX creates for `dtype`.

  This is the only translation of JAX dtypes to MLX dtypes; MLX layers accept
  only `mx.Dtype`s. `jax.dtypes.canonicalize_dtype` applies first, so the
  `jax_enable_x64` setting decides 64-bit dtypes: without it, `jnp.float64`
  maps to `mx.float32`, the dtype of `jnp.zeros(1, jnp.float64)`.

  Args:
    dtype: A dtype that JAX accepts, such as `jnp.bfloat16`, `np.dtype('int8')`
      or `'float32'`, or an `mx.Dtype`, which is returned unchanged.

  Raises:
    ValueError: If MLX has no dtype of the same name.
  """
  if isinstance(dtype, mx.Dtype):
    return dtype
  name = jax.dtypes.canonicalize_dtype(dtype).name
  mx_dtype = getattr(mx, 'bool_' if name == 'bool' else name, None)
  if not isinstance(mx_dtype, mx.Dtype):
    raise ValueError(f'MLX does not support dtype {dtype!r}.')
  return mx_dtype


def _is_dtype_field(name: str) -> bool:
  """Returns whether a config field named `name` holds a dtype."""
  return name == 'dtype' or name.endswith('_dtype')


def _is_dtype(value: Any) -> bool:
  """Returns whether value is a NumPy dtype or a NumPy/JAX scalar type."""
  if isinstance(value, np.dtype):
    return True
  # jnp.float32 is a class whose dtype attribute is np.dtype('float32').
  return isinstance(value, type) and (
      issubclass(value, np.generic)
      or isinstance(getattr(value, 'dtype', None), np.dtype)
  )


# MLX equivalents of JAX activations, each matching the JAX function called
# with its default arguments. Keyed by identity: Flax re-exports these objects
# (e.g. flax.linen.relu is jax.nn.relu), jax.nn.swish is jax.nn.silu, and
# jax.nn.tanh is jnp.tanh.
_JAX_TO_MLX_ACTIVATIONS: Mapping[Callable[..., Any], Callable[..., Any]] = {
    # go/keep-sorted start
    jax.nn.elu: mlx_nn.elu,
    # jax.nn.gelu defaults to the tanh approximation, as gelu_approx uses.
    jax.nn.gelu: mlx_nn.gelu_approx,
    jax.nn.leaky_relu: mlx_nn.leaky_relu,
    jax.nn.log_sigmoid: mlx_nn.log_sigmoid,
    jax.nn.log_softmax: mlx_nn.log_softmax,
    jax.nn.relu6: mlx_nn.relu6,
    jax.nn.relu: mlx_nn.relu,
    jax.nn.sigmoid: mx.sigmoid,
    jax.nn.silu: mlx_nn.silu,
    # mx.softmax defaults to all axes; jax.nn.softmax to the last one.
    jax.nn.softmax: functools.partial(mx.softmax, axis=-1),
    jax.nn.softplus: mlx_nn.softplus,
    jnp.abs: mx.abs,
    jnp.exp: mx.exp,
    jnp.log: mx.log,
    jnp.tanh: mx.tanh,
    # go/keep-sorted end
}

# The jax.nn.initializers factories that return closures, keyed by the
# closure's __qualname__, with the closure variables to read as arguments.
_INITIALIZER_FACTORIES: Mapping[str, tuple[str, tuple[str, ...]]] = {
    'normal.<locals>.init': ('normal', ('stddev',)),
    'truncated_normal.<locals>.init': (
        'truncated_normal',
        ('stddev', 'lower', 'upper'),
    ),
    'uniform.<locals>.init': ('uniform', ('scale',)),
    'variance_scaling.<locals>.init': (
        'variance_scaling',
        ('scale', 'mode', 'distribution', 'in_axis', 'out_axis', 'batch_axis'),
    ),
}


def map_activation(fn: Callable[..., Any] | None) -> Callable[..., Any] | None:
  """Returns the MLX equivalent of a JAX activation.

  Args:
    fn: A callable, e.g. `jax.nn.gelu` or `GatedUnit.Config.gate_activation`.

  Returns:
    The MLX equivalent if `fn` is a supported JAX activation (e.g.
    `jax.nn.gelu` or its Flax re-export); otherwise `fn` unchanged for
    backend-agnostic Python or MLX callables (e.g. `lambda x: 2 * x`).

  Raises:
    ValueError: If `fn` is an unsupported JAX or Flax callable.
  """
  if fn is None:
    return None
  try:
    mlx_fn = _JAX_TO_MLX_ACTIVATIONS.get(fn)
  except TypeError:  # Unhashable callables are not JAX activations.
    mlx_fn = None
  if mlx_fn is not None:
    return mlx_fn
  target = fn
  while isinstance(target, (functools.partial, jax.tree_util.Partial)):
    target = target.func
  module = getattr(target, '__module__', '') or ''
  if module.startswith(('jax.', 'flax.', 'sequence_layers.jax.')):
    raise ValueError(
        f'Unsupported JAX/Flax activation {fn!r}: register a custom config'
        ' converter or use a backend-agnostic callable.'
    )
  return fn


_FLOAT_INITIALIZER_ARGS = frozenset({'stddev', 'lower', 'upper', 'scale'})


def _describe_initializer(
    init: Callable[..., Any],
) -> tuple[str, dict[str, Any]]:
  """Describes a `jax.nn.initializers` initializer as a factory call.

  Glorot, LeCun, and He initializers are `variance_scaling` closures, so they
  are described as `variance_scaling` calls.

  Args:
    init: An initializer from `jax.nn.initializers` (or its re-export,
      `flax.linen.initializers`).

  Returns:
    `(name, kwargs)` such that `mlx_initializers.<name>(**kwargs)` returns an
    equivalent initializer. The initializer's default dtype is not described.

  Raises:
    ValueError: If `init` is not a supported `jax.nn.initializers` initializer.
  """
  if init is jax.nn.initializers.zeros:
    return 'zeros_init', {}
  if init is jax.nn.initializers.ones:
    return 'ones_init', {}
  module = getattr(init, '__module__', '') or ''
  qualname = getattr(init, '__qualname__', '')
  if module.startswith('jax.') and qualname in _INITIALIZER_FACTORIES:
    name, arg_names = _INITIALIZER_FACTORIES[qualname]
    nonlocals = inspect.getclosurevars(init).nonlocals
    if all(arg in nonlocals for arg in arg_names):
      kwargs = {}
      for arg in arg_names:
        val = nonlocals[arg]
        if (
            arg in _FLOAT_INITIALIZER_ARGS
            and isinstance(val, (jax.Array, np.ndarray, np.generic))
            and np.ndim(val) == 0
        ):
          val = float(val)
        kwargs[arg] = val
      return name, kwargs
  raise ValueError(
      f'Unsupported initializer {init!r}: expected zeros, ones, or an'
      ' initializer returned by jax.nn.initializers.normal, uniform,'
      ' truncated_normal, or variance_scaling (including glorot_*, lecun_*,'
      ' and he_*).'
  )


def map_initializer(init: Callable[..., Any]) -> Callable[..., Any]:
  """Returns the `sequence_layers.mlx.initializers` equivalent of `init`.

  A JAX initializer's own default dtype (e.g. `normal(dtype=jnp.bfloat16)`)
  carries over, mapped by `to_mx_dtype`; layers pass their parameter dtype
  explicitly, which overrides it.

  Args:
    init: An initializer from `sequence_layers.mlx.initializers`, which is
      returned unchanged, or one of these `jax.nn.initializers` (or
      `flax.linen.initializers`) initializers: `zeros`, `ones`, or one returned
      by `normal`, `uniform`, `truncated_normal`, or `variance_scaling`
      (including `glorot_*`, `lecun_*`, and `he_*`).

  Raises:
    ValueError: If `init` is an unsupported initializer.
  """
  if getattr(init, '__module__', None) == mlx_initializers.__name__:
    return init
  name, kwargs = _describe_initializer(init)
  factory = getattr(mlx_initializers, name)
  dtype_param = inspect.signature(init).parameters.get('dtype')
  if (
      'dtype' in inspect.signature(factory).parameters
      and dtype_param is not None
      and dtype_param.default not in (None, inspect.Parameter.empty)
  ):
    kwargs['dtype'] = to_mx_dtype(dtype_param.default)
  return factory(**kwargs)


# ---------------------------------------------------------------------------
# Config conversion.
# ---------------------------------------------------------------------------

ConfigConverter = Callable[[Any], Any]
_CONFIG_CONVERTERS: dict[type[Any], ConfigConverter] = {}


def register_config_converter(
    jax_config_cls: type[Any], converter: ConfigConverter
) -> None:
  """Registers how `convert_config` converts configs of type `jax_config_cls`.

  Args:
    jax_config_cls: A JAX config class. Lookup is by exact type.
    converter: Maps a `jax_config_cls` instance to the MLX config.
  """
  _CONFIG_CONVERTERS[jax_config_cls] = converter


def convert_config(config: Any) -> Any:
  """Returns the MLX config equivalent to a JAX `SequenceLayerConfig`.

  Fields of the MLX config take the converted JAX field of the same name:

  -   Fields ending in `_init` map via `map_initializer`.
  -   Fields named `dtype` or ending in `_dtype`, unless None, map via
      `to_mx_dtype`, as do dtypes elsewhere, so the MLX config holds only
      `mx.Dtype`s.
  -   `HashableArray`s become NumPy arrays; `jax.ShapeDtypeStruct`s become
      `mlx.types.ShapeDType`s; nested configs convert recursively; other
      callables map via `map_activation`.

  Fields that only the JAX config declares must keep their defaults, except
  for fields that do not change outputs (e.g. shardings, `rng_collection`,
  `Embedding.embedding_param_name`), which are dropped. Fields that only the
  MLX config declares keep their MLX defaults.

  Args:
    config: A JAX config of a type registered with `register_config_converter`,
      or an MLX config, which is returned unchanged.

  Raises:
    ValueError: If no converter is registered for `type(config)`, or if a
      JAX-only field such as `in_at_least_fp32` differs from its default.
  """
  if isinstance(config, mlx_types.SequenceLayerConfig):
    return config
  converter = _CONFIG_CONVERTERS.get(type(config))
  if converter is None:
    raise ValueError(
        f'No MLX config converter is registered for {type(config).__module__}.'
        f'{type(config).__qualname__}. Register one with'
        ' register_config_converter.'
    )
  return converter(config)


def _convert_value(value: Any) -> Any:
  """Converts a JAX config field value to its MLX equivalent."""
  if value is None or isinstance(value, (bool, int, float, complex, str)):
    return value
  if isinstance(value, jax_utils.CombinationMode):
    return mlx_utils.CombinationMode[value.name]
  if isinstance(value, types_spec.HashableArray):
    # MLX configs rewrap arrays in mlx.types.HashableArray in __post_init__.
    return value.to_array()
  if isinstance(value, jax.ShapeDtypeStruct):
    return mlx_types.ShapeDType(tuple(value.shape), to_mx_dtype(value.dtype))
  if _is_dtype(value):
    return to_mx_dtype(value)
  if isinstance(value, types_spec.SequenceLayerConfig):
    return convert_config(value)
  if isinstance(value, np.ndarray):
    return value
  if isinstance(value, tuple) and hasattr(value, '_fields'):  # namedtuple
    return type(value)(*(_convert_value(v) for v in value))
  if isinstance(value, (list, tuple)):
    return type(value)(_convert_value(v) for v in value)
  if isinstance(value, Mapping):
    return {k: _convert_value(v) for k, v in value.items()}
  if callable(value):
    target_fn = value.func if isinstance(value, functools.partial) else value
    if getattr(target_fn, '__module__', None) == jax_signal.__name__:
      return _map_window_fn(value)
    return map_activation(value)
  return value


# JAX-only config fields that do not change a layer's outputs, so conversion
# drops them whatever their value. Fields named sharding or ending in _sharding
# are also dropped.
_IGNORED_JAX_ONLY_FIELDS = frozenset({
    # go/keep-sorted start
    'embedding_param_name',
    # XLA backward-fusion hint (`jax.lax.reduce_precision` at the array's own
    # dtype) with no MLX counterpart.
    'guard_against_excess_precision',
    'projectable',
    'rng_collection',
    # go/keep-sorted end
})


def _is_ignored_jax_only_field(name: str) -> bool:
  """Returns whether conversion may drop the JAX-only field `name`."""
  return (
      name in _IGNORED_JAX_ONLY_FIELDS
      or name == 'sharding'
      or name.endswith('_sharding')
  )


def _field_default(field: dataclasses.Field[Any]) -> Any:
  """Returns the default value of `field`, or `dataclasses.MISSING`."""
  if field.default is not dataclasses.MISSING:
    return field.default
  if field.default_factory is not dataclasses.MISSING:
    return field.default_factory()
  return dataclasses.MISSING


def _dataclass_converter(
    mlx_config_cls: type[Any], ignored_fields: Collection[str] = ()
) -> ConfigConverter:
  """Returns a converter that copies same-named fields into `mlx_config_cls`.

  A JAX-only field must hold its default value unless it is in
  `_IGNORED_JAX_ONLY_FIELDS`, is a sharding, or is in `ignored_fields`. For
  example, `Gelu.Config(in_at_least_fp32=True)` raises, since the MLX
  `Gelu.Config` has no `in_at_least_fp32` field.

  Args:
    mlx_config_cls: The MLX config class to construct.
    ignored_fields: Further JAX-only fields to drop whatever their value.
  """
  mlx_fields = {f.name for f in dataclasses.fields(mlx_config_cls)}

  def convert(config: Any) -> Any:
    for field in dataclasses.fields(config):
      if (
          field.name in mlx_fields
          or field.name in ignored_fields
          or _is_ignored_jax_only_field(field.name)
      ):
        continue
      value = getattr(config, field.name)
      default = _field_default(field)
      if default is dataclasses.MISSING or value != default:
        raise ValueError(
            f'{type(config).__qualname__}.{field.name}={value!r} has no MLX'
            f' equivalent; {mlx_config_cls.__qualname__} supports only the'
            f' default, {default!r}.'
        )
    jax_fields = {f.name for f in dataclasses.fields(config)}
    kwargs: dict[str, Any] = {}
    for field in dataclasses.fields(mlx_config_cls):
      if not field.init or field.name not in jax_fields:
        continue
      value = getattr(config, field.name)
      if field.name.endswith('_init') and callable(value):
        kwargs[field.name] = map_initializer(value)
      elif _is_dtype_field(field.name) and value is not None:
        # Also maps dtype names, e.g. 'bfloat16', which _convert_value keeps
        # as strings.
        kwargs[field.name] = to_mx_dtype(value)
      else:
        kwargs[field.name] = _convert_value(value)
    return mlx_config_cls(**kwargs)

  return convert


# ---------------------------------------------------------------------------
# Parameter loading.
# ---------------------------------------------------------------------------


def _unbox_params(params: Any) -> Any:
  """Returns `params` with Flax `Partitioned` boxes removed, as NumPy arrays.

  Args:
    params: A Linen parameter dict, possibly with `Partitioned` values.
  """
  params = flax_nn.unbox(params)
  return jax.tree_util.tree_map(
      lambda x: x if isinstance(x, np.ndarray) else np.asarray(x), params
  )


def _set_weight(module: Any, attr_name: str, value: Any) -> None:
  """Sets a weight on an MLX module or on one of its child modules.

  Args:
    module: An MLX nn.Module.
    attr_name: Dot-separated attribute path (e.g. '_linear.weight').
    value: An mx.array value.
  """
  parts = attr_name.split('.')
  obj = module
  for part in parts[:-1]:
    obj = getattr(obj, part)
  setattr(obj, parts[-1], value)


class _SharedScopeParams(Mapping[str, Any]):
  """Linen parameters of a scope that a combinator shares with its children.

  With `share_scope`, Flax stores each shared child's parameters directly in
  the combinator's scope, so a child's loader also sees its siblings'
  parameters. Flax raises `flax.errors.NameInUseError` when two children
  create the same name, so each key belongs to exactly one child. This
  mapping records the keys a loader reads, so that `_load_combinator_children`
  can check that each key was read by exactly one child.

  Attributes:
    params: The parameters of the shared scope.
    read_keys: The keys read through `__getitem__` or `get`.
  """

  def __init__(self, params: Mapping[str, Any]):
    self.params = params
    self.read_keys: set[str] = set()

  def __getitem__(self, key: str) -> Any:
    value = self.params[key]
    self.read_keys.add(key)
    return value

  def __contains__(self, key: object) -> bool:
    return key in self.params

  def __iter__(self) -> Iterator[str]:
    return iter(self.params)

  def __len__(self) -> int:
    return len(self.params)


def _has_unused_param(linen_params: Any, key: str) -> bool:
  """Returns whether `linen_params` holds `key` that its layer does not create.

  Loaders call this for a parameter that the layer's config disables, e.g.
  `bias` when `use_bias=False`. In a `_SharedScopeParams`, `key` may belong to
  a sibling layer, so this returns False and `_load_combinator_children`
  checks instead that some child read `key`.

  Args:
    linen_params: The Linen parameters passed to the loader.
    key: The name of the disabled parameter.
  """
  return key in linen_params and not isinstance(
      linen_params, _SharedScopeParams
  )


def _materialize(
    model: Any,
    input_spec: Any,
    constants: mlx_types.Constants | None,
) -> None:
  """Creates lazily-initialized parameters with a dummy batch-1 call.

  Args:
    model: The MLX layer to materialize.
    input_spec: The channel spec of the dummy input.
    constants: Constants for the call. Sequences are sliced to batch 1 and
      `block_size` timesteps, and other arrays to batch 1.
  """
  spec = mlx_types.ShapeDType(
      tuple(input_spec.shape), to_mx_dtype(input_spec.dtype)
  )
  block_size = model.block_size
  if constants is not None:
    constants = dict(constants)
    for k, v in constants.items():
      if isinstance(v, mlx_types.Sequence):
        constants[k] = mlx_types.Sequence(
            v.values[:1, :block_size], v.mask[:1, :block_size]
        )
      elif isinstance(v, mx.array) and v.ndim >= 1:
        constants[k] = v[:1]
  x = mlx_types.Sequence(
      mx.zeros((1, block_size) + spec.shape, dtype=spec.dtype),
      mx.ones((1, block_size), dtype=mx.bool_),
  )
  if model.supports_step:
    state = model.get_initial_state(
        1, spec, training=False, constants=constants
    )
    model.step(x, state, training=False, constants=constants)
  else:
    model.layer(x, training=False, constants=constants)


def load_linen_params(
    mlx_model: Any,
    linen_params: Any,
    config: Any,
    *,
    input_spec: Any = None,
    batch_stats: Any = None,
    constants: mlx_types.Constants | None = None,
    skip_materialization: bool = False,
) -> None:
  """Loads Linen-trained parameters into an MLX model.

  The config tree selects the registered loader for each layer, which handles
  differences between the Linen and MLX parameter layouts.

  Args:
    mlx_model: An MLX SequenceLayer, e.g. `convert_config(config).make()`.
    linen_params: A Linen param dict from model.init(...)['params'].
    config: The JAX config of the Linen model, or the MLX config of `mlx_model`.
      Pass the JAX config when a combinator sets `share_scope`, which MLX
      configs do not have.
    input_spec: Optional ShapeDType for the input. Defaults to scalar int32 (for
      token models). Every ported layer and combinator loader validates
      parameters against the config and assigns them directly, so standalone
      ported models skip materialization.
    batch_stats: Optional batch_stats dict from model.init(...)['batch_stats'].
    constants: Optional constants dict for layers that need a source sequence
      during materialization. Sequences and arrays are sliced to batch 1, and
      Sequences to `block_size` timesteps, to match the dummy input.
    skip_materialization: If True, skip the dummy step that creates
      lazily-initialized parameters before loading.
  """
  if not skip_materialization:
    if input_spec is None:
      if isinstance(
          mlx_model,
          (
              mlx_convolution.BaseConv,
              mlx_convolution.BaseConvTranspose,
              mlx_dense.Dense,
              mlx_dense.EinsumDense,
              mlx_normalization.L2Normalize,
              mlx_normalization.LayerNormalization,
              mlx_normalization.RMSNormalization,
              mlx_normalization.BatchNormalization,
              mlx_normalization.GroupNormalization,
              mlx_position.AddTimingSignal,
              mlx_position.ApplyRotaryPositionalEncoding,
              mlx_conditioning.Conditioning,
          ),
      ):
        # These loaders validate parameters against `config` and assign them
        # directly, or allocate any parameters in `__init__`.
        input_spec = None
      elif isinstance(
          mlx_model,
          (
              mlx_attention.DotProductSelfAttention,
              mlx_attention.LocalDotProductSelfAttention,
              mlx_attention.DotProductAttention,
              mlx_attention.StreamingDotProductAttention,
              mlx_attention.StreamingLocalDotProductAttention,
          ),
      ):
        # `_set_attention_param` checks each projection against the config.
        input_spec = None
      elif isinstance(
          mlx_model,
          (
              mlx_combinators.Serial,
              mlx_combinators.Parallel,
              mlx_combinators.ParallelChannels,
              mlx_combinators.Residual,
              mlx_combinators.Repeat,
              *(getattr(mlx_dsp, name) for name in mlx_dsp.__all__),
              mlx_pooling.AveragePooling1D,
              mlx_pooling.AveragePooling2D,
              mlx_pooling.MaxPooling1D,
              mlx_pooling.MaxPooling2D,
              mlx_pooling.MinPooling1D,
              mlx_pooling.MinPooling2D,
          ),
      ):
        input_spec = None
      else:
        input_spec = mlx_types.ShapeDType((), mx.int32)
    if input_spec is not None:
      _materialize(mlx_model, input_spec, constants)

  params = _unbox_params(linen_params)
  bs = _unbox_params(batch_stats) if batch_stats is not None else None

  # Walk the config tree and load params.
  _load_config(mlx_model, params, config, batch_stats=bs)
  mx.eval(mlx_model.parameters())


def collect_all_params(module: Any) -> dict[tuple[str, ...], mx.array]:
  """Returns all parameters of `module`, including those in plain lists."""
  params = {}

  def _recurse(obj: Any, path: tuple[str, ...]) -> None:
    if isinstance(obj, mx.array):
      params[path] = obj
    elif isinstance(obj, mlx_nn.Module):
      _recurse(obj.parameters(), path)
    elif isinstance(obj, dict):
      for k, v in obj.items():
        _recurse(v, path + (k,))
    elif isinstance(obj, list):
      for i, v in enumerate(obj):
        _recurse(v, path + (str(i),))

  _recurse(module, ())
  return params


def check_unupdated_params(
    module: Any, params_before: Mapping[tuple[str, ...], mx.array]
) -> list[tuple[str, ...]]:
  """Returns the paths of `params_before` arrays that `module` still holds."""
  params_after = collect_all_params(module)
  unupdated = []
  for k in params_before:
    if k in params_after and id(params_before[k]) == id(params_after[k]):
      unupdated.append(k)
  return unupdated


# A parameter loader called as fn(mlx_layer, linen_params, config,
# batch_stats=...), or a mapping from Linen parameter name to
# (mlx_attribute_path, transpose).
ParamConverter = Callable[..., None] | Mapping[str, tuple[str, bool]]
_MLX_CONVERTERS: dict[Any, ParamConverter] = {}


def register_converter(config_cls: Any, mapping_or_fn: ParamConverter) -> None:
  """Registers a converter for a given Config class."""
  _MLX_CONVERTERS[config_cls] = mapping_or_fn


def _load_config(
    mlx_module: Any, linen_params: Any, config: Any, batch_stats: Any = None
) -> None:
  """Loads parameters into `mlx_module` with the loader for `config`.

  `config` is the JAX config of the Linen layer or the MLX config of
  `mlx_module` (e.g. `convert_config(jax_config)`). An MLX config whose JAX
  counterpart has a registered loader uses that loader. A loader registered
  with `register_converter` is either a mapping from Linen parameter names to
  MLX attributes or a function, which can remap parameters for layers whose
  Linen and MLX structures differ and call `load_linen_params` on sublayers.

  Args:
    mlx_module: The MLX layer to load parameters into.
    linen_params: The unboxed Linen parameters of the matching JAX layer.
    config: The JAX or MLX config of the layer.
    batch_stats: The unboxed Linen batch statistics of the layer, if any.

  Raises:
    ValueError: If no converter is registered for the config.
  """
  config_cls = type(config)
  original_config_cls = config_cls
  if '.mlx.' in config_cls.__module__:
    jax_module_name = config_cls.__module__.replace(
        '.mlx._src.', '.jax.'
    ).replace('.mlx.', '.jax.')
    try:
      jax_module = importlib.import_module(jax_module_name)
      obj = jax_module
      for part in config_cls.__qualname__.split('.'):
        obj = getattr(obj, part)
      config_cls = obj
    except (ImportError, AttributeError):
      pass  # Fall back to the actual class if JAX counterpart not found

  mapping_or_fn = _MLX_CONVERTERS.get(config_cls)

  if mapping_or_fn is None and original_config_cls != config_cls:
    mapping_or_fn = _MLX_CONVERTERS.get(original_config_cls)

  if mapping_or_fn is None:
    raise ValueError(f'No converter registered for config type: {config_cls}')

  if callable(mapping_or_fn):
    # Custom function fallback
    mapping_or_fn(mlx_module, linen_params, config, batch_stats=batch_stats)
  else:
    # Declarative mapping (dict)
    for jax_name, (mlx_path, transpose) in mapping_or_fn.items():
      if jax_name in linen_params:
        val = mx.array(linen_params[jax_name])
        if transpose:
          val = val.T
        _set_weight(mlx_module, mlx_path, val)


# ---------------------------------------------------------------------------
# simple
# ---------------------------------------------------------------------------


def _load_embedding(
    mlx_embedding: mlx_simple.Embedding,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads the `[num_embeddings, dimension]` Embedding table unchanged."""
  del batch_stats
  # Only the JAX config can rename the parameter.
  param_name = (
      config.embedding_param_name
      if isinstance(config, jax_simple.Embedding.Config)
      else 'embedding'
  )
  if param_name not in linen_params:
    raise ValueError(
        f'Expected Embedding parameter {param_name!r}, got'
        f' {sorted(linen_params)}.'
    )
  embedding = linen_params[param_name]
  expected_shape = (config.num_embeddings, config.dimension)
  if tuple(embedding.shape) != expected_shape:
    raise ValueError(
        f'Expected Embedding parameter {param_name!r} of shape'
        f' {expected_shape}, got {embedding.shape}.'
    )
  mlx_embedding.embedding = mx.array(embedding)


def _register_simple() -> None:
  """Registers converters for every layer in `simple`."""
  for name in mlx_simple.__all__:
    jax_config_cls = getattr(jax_simple, name).Config
    mlx_config_cls = getattr(mlx_simple, name).Config
    register_config_converter(
        jax_config_cls, _dataclass_converter(mlx_config_cls)
    )
    loader = _load_embedding if name == 'Embedding' else {}
    register_converter(jax_config_cls, loader)
    register_converter(mlx_config_cls, loader)


_register_simple()


# ---------------------------------------------------------------------------
# convolution
# ---------------------------------------------------------------------------


def _load_conv(
    mlx_layer: mlx_convolution.BaseConv | mlx_convolution.BaseConvTranspose,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen convolution kernel (and optional bias) into an MLX layer."""
  # JAX stores convolution kernels as (*kernel_size, in_per_group, out_features)
  # while MLX stores them as (out_features, *kernel_size, in_per_group).
  # For transposed convolutions, JAX uses lax.conv_general_dilated with
  # lhs_dilation=strides (without flipping the kernel), whereas MLX
  # mx.conv_transpose{1,2}d flips the spatial/time axes of the kernel, so the
  # spatial/time axes are flipped before transposing.
  del batch_stats
  if getattr(config, 'use_weight_norm', False):
    raise NotImplementedError(
        'Converting convolutions with use_weight_norm=True is not supported.'
    )
  if getattr(config, 'kernel_constraint', None) is not None:
    raise NotImplementedError(
        'Converting convolutions with a kernel_constraint is not supported.'
    )
  # A `_SharedScopeParams` also holds sibling layers' parameters, which
  # `_load_combinator_children` checks instead.
  allowed_keys = {'kernel', 'bias'} if config.use_bias else {'kernel'}
  unexpected_keys = set(linen_params) - allowed_keys
  if unexpected_keys and not isinstance(linen_params, _SharedScopeParams):
    raise ValueError(
        f'Unexpected convolution parameters {sorted(unexpected_keys)}; expected'
        f' {sorted(allowed_keys)}.'
    )
  if 'kernel' not in linen_params:
    raise ValueError(
        f"Expected convolution parameter 'kernel', got {sorted(linen_params)}."
    )
  kernel = np.asarray(linen_params['kernel'])
  if isinstance(
      mlx_layer, (mlx_convolution.Conv2D, mlx_convolution.Conv2DTranspose)
  ):
    expected_spatial = mlx_utils.normalize_ntuple(config.kernel_size, 2)
  else:
    expected_spatial = mlx_utils.normalize_ntuple(config.kernel_size, 1)
  expected_ndim = len(expected_spatial) + 2
  if (
      kernel.ndim != expected_ndim
      or tuple(kernel.shape[:-2]) != expected_spatial
  ):
    raise ValueError(
        "Expected convolution parameter 'kernel' with spatial dimensions"
        f' {expected_spatial} (rank {expected_ndim}), got shape'
        f' {kernel.shape}.'
    )
  if isinstance(mlx_layer, mlx_convolution.DepthwiseConv1D):
    if (
        kernel.shape[-2] != 1
        or kernel.shape[-1] <= 0
        or kernel.shape[-1] % config.depth_multiplier != 0
    ):
      raise ValueError(
          "Expected depthwise convolution parameter 'kernel' of shape"
          f' (*{expected_spatial}, 1, channels * {config.depth_multiplier}),'
          f' got {kernel.shape}.'
      )
  elif kernel.shape[-2] <= 0 or kernel.shape[-1] != config.filters:
    raise ValueError(
        "Expected convolution parameter 'kernel' with positive input channels"
        f' and {config.filters} output filters, got shape {kernel.shape}.'
    )

  if isinstance(mlx_layer, mlx_convolution.BaseConvTranspose):
    spatial_axes = tuple(range(kernel.ndim - 2))
    kernel = np.flip(kernel, axis=spatial_axes)
  perm = (kernel.ndim - 1, *range(kernel.ndim - 1))
  mlx_kernel = np.ascontiguousarray(np.transpose(kernel, perm))
  if (
      'kernel' in mlx_layer
      and tuple(mlx_layer.kernel.shape) != mlx_kernel.shape
  ):
    expected_mlx = tuple(mlx_layer.kernel.shape)
    expected_jax = (*expected_mlx[1:], expected_mlx[0])
    raise ValueError(
        f"Expected convolution parameter 'kernel' of shape {expected_jax},"
        f' got {linen_params["kernel"].shape}.'
    )
  mlx_layer.kernel = mx.array(mlx_kernel)

  if config.use_bias:
    if 'bias' not in linen_params:
      raise ValueError(
          f"Expected convolution parameter 'bias', got {sorted(linen_params)}."
      )
    bias = np.asarray(linen_params['bias'])
    expected_bias_shape = (mlx_kernel.shape[0],)
    if bias.shape != expected_bias_shape:
      raise ValueError(
          "Expected convolution parameter 'bias' of shape"
          f' {expected_bias_shape}, got {bias.shape}.'
      )
    mlx_layer.bias = mx.array(bias)


def _register_convolution() -> None:
  """Registers converters for every layer in `convolution`."""
  for name in mlx_convolution.__all__:
    jax_config_cls = getattr(jax_convolution, name).Config
    mlx_config_cls = getattr(mlx_convolution, name).Config
    register_config_converter(
        jax_config_cls, _dataclass_converter(mlx_config_cls)
    )
    register_converter(jax_config_cls, _load_conv)
    register_converter(mlx_config_cls, _load_conv)


_register_convolution()
# ---------------------------------------------------------------------------
# dense
# ---------------------------------------------------------------------------


def _check_unsupported_dense_options(config: Any, layer_name: str) -> None:
  """Raises if `config` sets a JAX option that the MLX dense layers lack."""
  for option in (
      'kernel_constraint',
      'einsum_factory',
      'quantization_provider',
  ):
    if getattr(config, option, None) is not None:
      raise NotImplementedError(
          f'Converting {layer_name} layers with a {option} is not supported.'
      )


def _load_dense(
    mlx_layer: mlx_dense.Dense,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `Dense` kernel (transposed) and optional bias into MLX."""
  del batch_stats
  _check_unsupported_dense_options(config, 'Dense')
  # A `_SharedScopeParams` also holds sibling layers' parameters, which
  # `_load_combinator_children` checks instead.
  allowed_keys = {'kernel', 'bias'} if config.use_bias else {'kernel'}
  unexpected_keys = set(linen_params) - allowed_keys
  if unexpected_keys and not isinstance(linen_params, _SharedScopeParams):
    raise ValueError(
        f'Unexpected Dense parameters {sorted(unexpected_keys)}; expected'
        f' {sorted(allowed_keys)}.'
    )
  if 'kernel' not in linen_params:
    raise ValueError(
        f"Expected Dense parameter 'kernel', got {sorted(linen_params)}."
    )
  kernel = np.asarray(linen_params['kernel'])
  if (
      kernel.ndim != 2
      or kernel.shape[1] != config.features
      or kernel.shape[0] <= 0
  ):
    raise ValueError(
        "Expected Dense parameter 'kernel' of shape"
        f' (in_features, {config.features}), got {kernel.shape}.'
    )
  if mlx_layer.linear is None:
    mlx_layer.linear = mlx_nn.Linear(
        int(kernel.shape[0]), config.features, bias=config.use_bias
    )
  weight = mlx_layer.linear.weight
  assert isinstance(weight, mx.array)
  expected_in = int(weight.shape[1])
  if int(kernel.shape[0]) != expected_in:
    raise ValueError(
        "Expected Dense parameter 'kernel' of shape"
        f' ({expected_in}, {config.features}), got {kernel.shape}.'
    )
  mlx_layer.linear.weight = mx.array(np.ascontiguousarray(kernel.T))

  if config.use_bias:
    if 'bias' not in linen_params:
      raise ValueError(
          f"Expected Dense parameter 'bias', got {sorted(linen_params)}."
      )
    bias = np.asarray(linen_params['bias'])
    if bias.shape != (config.features,):
      raise ValueError(
          f"Expected Dense parameter 'bias' of shape ({config.features},),"
          f' got {bias.shape}.'
      )
    mlx_layer.linear.bias = mx.array(bias)


def _load_einsum_dense(
    mlx_layer: mlx_dense.EinsumDense,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `EinsumDense` kernel and optional bias into MLX."""
  del batch_stats
  _check_unsupported_dense_options(config, 'EinsumDense')
  # A `_SharedScopeParams` also holds sibling layers' parameters, which
  # `_load_combinator_children` checks instead.
  allowed_keys = {'kernel', 'bias'} if config.bias_axes else {'kernel'}
  unexpected_keys = set(linen_params) - allowed_keys
  if unexpected_keys and not isinstance(linen_params, _SharedScopeParams):
    raise ValueError(
        f'Unexpected EinsumDense parameters {sorted(unexpected_keys)};'
        f' expected {sorted(allowed_keys)}.'
    )
  if 'kernel' not in linen_params:
    raise ValueError(
        f"Expected EinsumDense parameter 'kernel', got {sorted(linen_params)}."
    )
  kernel = np.asarray(linen_params['kernel'])
  _, kernel_spec, output_spec = mlx_utils.parse_einsum_equation(config.equation)
  out_spec = output_spec[3:]
  if (
      kernel.ndim != len(kernel_spec)
      or len(config.output_shape) != len(out_spec)
      or any(d <= 0 for d in kernel.shape)
  ):
    raise ValueError(
        f"Invalid EinsumDense parameter 'kernel' shape {kernel.shape} for"
        f' equation {config.equation!r} and output_shape'
        f' {config.output_shape!r}.'
    )
  known_dims: dict[str, int] = {
      c: int(d)
      for c, d in zip(out_spec, config.output_shape, strict=True)
      if d is not None
  }
  for c, d in zip(kernel_spec, kernel.shape, strict=True):
    dim = int(d)
    if c in known_dims and known_dims[c] != dim:
      raise ValueError(
          f"EinsumDense parameter 'kernel' shape {kernel.shape} conflicts with"
          f' equation {config.equation!r} and output_shape'
          f' {config.output_shape!r} on axis {c!r}.'
      )
    known_dims[c] = dim
  if (
      mlx_layer.kernel is not None
      and tuple(mlx_layer.kernel.shape) != kernel.shape
  ):
    raise ValueError(
        "Expected EinsumDense parameter 'kernel' of shape"
        f' {tuple(mlx_layer.kernel.shape)}, got {kernel.shape}.'
    )
  mlx_layer.kernel = mx.array(kernel)

  if config.bias_axes:
    if 'bias' not in linen_params:
      raise ValueError(
          f"Expected EinsumDense parameter 'bias', got {sorted(linen_params)}."
      )
    for c in config.bias_axes:
      if c not in out_spec:
        raise ValueError(
            f"Bias dimension '{c}' was requested, but is not part of the"
            f" output spec '{out_spec}'."
        )
    first_bias_loc = min(out_spec.find(c) for c in config.bias_axes)
    bias_out_spec = out_spec[first_bias_loc:]
    bias = np.asarray(linen_params['bias'])
    if bias.ndim != len(bias_out_spec):
      raise ValueError(
          "Expected EinsumDense parameter 'bias' of rank"
          f' {len(bias_out_spec)}, got {bias.shape}.'
      )
    for c, d in zip(bias_out_spec, bias.shape, strict=True):
      dim = int(d)
      if c not in config.bias_axes:
        if dim != 1:
          raise ValueError(
              "Expected EinsumDense parameter 'bias' size 1 on non-bias axis"
              f' {c!r}, got {bias.shape}.'
          )
      elif dim <= 0 or (c in known_dims and known_dims[c] != dim):
        raise ValueError(
            f"EinsumDense parameter 'bias' shape {bias.shape} conflicts with"
            f' axis {c!r}.'
        )
    if mlx_layer.bias is not None and tuple(mlx_layer.bias.shape) != bias.shape:
      raise ValueError(
          "Expected EinsumDense parameter 'bias' of shape"
          f' {tuple(mlx_layer.bias.shape)}, got {bias.shape}.'
      )
    mlx_layer.bias = mx.array(bias)
  else:
    mlx_layer.bias = None


def _register_dense() -> None:
  """Registers converters for `Dense` and `EinsumDense`."""
  register_config_converter(
      jax_dense.Dense.Config, _dataclass_converter(mlx_dense.Dense.Config)
  )
  register_converter(jax_dense.Dense.Config, _load_dense)
  register_converter(mlx_dense.Dense.Config, _load_dense)

  register_config_converter(
      jax_dense.EinsumDense.Config,
      _dataclass_converter(mlx_dense.EinsumDense.Config),
  )
  register_converter(jax_dense.EinsumDense.Config, _load_einsum_dense)
  register_converter(mlx_dense.EinsumDense.Config, _load_einsum_dense)


_register_dense()


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------


def _load_scale_bias_norm(
    mlx_layer: (
        mlx_normalization.LayerNormalization
        | mlx_normalization.RMSNormalization
        | mlx_normalization.GroupNormalization
    ),
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `scale` and optional `bias` into an MLX normalization layer.

  Each parameter is checked against the materialized MLX weight when present.
  Otherwise (e.g. for a standalone layer), the first parameter is checked
  against `config` (one dimension per normalized axis, and for
  `GroupNormalization` a channel count divisible by `num_groups`), and the
  second must match its shape.

  Args:
    mlx_layer: The MLX normalization layer to load into.
    linen_params: The unboxed Linen parameters of the layer.
    config: The JAX or MLX config of the layer.
    batch_stats: Unused.
  """
  del batch_stats
  is_group_norm = isinstance(mlx_layer, mlx_normalization.GroupNormalization)
  if is_group_norm or isinstance(config.axis, int):
    param_ndim = 1
  else:
    param_ndim = len(config.axis)
  # `RMSNormalization.Config` has no `use_bias` field.
  use_bias = (
      not isinstance(mlx_layer, mlx_normalization.RMSNormalization)
      and config.use_bias
  )

  loaded: dict[str, np.ndarray] = {}
  for name, enabled in (('scale', config.use_scale), ('bias', use_bias)):
    if not enabled:
      if _has_unused_param(linen_params, name):
        raise ValueError(
            f'Unexpected {name!r} parameter when use_{name}=False.'
        )
      continue
    if name not in linen_params:
      raise ValueError(
          f'Expected normalization parameter {name!r}, got'
          f' {sorted(linen_params)}.'
      )
    value = np.asarray(linen_params[name])
    materialized = getattr(mlx_layer, name)
    if materialized is not None:
      expected_shape = tuple(materialized.shape)
    elif loaded:
      expected_shape = next(iter(loaded.values())).shape
    else:
      expected_shape = None
    if expected_shape is not None:
      if value.shape != expected_shape:
        raise ValueError(
            f'Expected normalization parameter {name!r} of shape'
            f' {expected_shape}, got {value.shape}.'
        )
    elif value.ndim != param_ndim or any(d <= 0 for d in value.shape):
      raise ValueError(
          f'Expected normalization parameter {name!r} with {param_ndim}'
          f' positive dimension(s) for axis={config.axis!r}, got'
          f' {value.shape}.'
      )
    elif is_group_norm and value.shape[0] % config.num_groups:
      raise ValueError(
          f'Expected GroupNormalization parameter {name!r} size divisible by'
          f' num_groups={config.num_groups}, got {value.shape}.'
      )
    loaded[name] = value

  for name, value in loaded.items():
    setattr(mlx_layer, name, mx.array(value))


def _load_batch_norm(
    mlx_layer: mlx_normalization.BatchNormalization,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads nested Linen `BatchNorm` `params` and `batch_stats` into MLX."""
  inner_name = config.name or 'BatchNorm_0'
  if not isinstance(batch_stats, Mapping) or inner_name not in batch_stats:
    got = None if batch_stats is None else sorted(batch_stats)
    raise ValueError(
        f'Expected BatchNormalization batch_stats[{inner_name!r}], got {got}.'
    )
  inner_bs = batch_stats[inner_name]
  if (
      not isinstance(inner_bs, Mapping)
      or 'mean' not in inner_bs
      or 'var' not in inner_bs
  ):
    got = sorted(inner_bs) if isinstance(inner_bs, Mapping) else type(inner_bs)
    raise ValueError(
        f'Expected BatchNormalization batch_stats[{inner_name!r}] to contain'
        f" 'mean' and 'var', got {got}."
    )
  mean = np.asarray(inner_bs['mean'])
  var = np.asarray(inner_bs['var'])
  if mean.ndim != 1 or mean.shape[0] == 0 or var.shape != mean.shape:
    raise ValueError(
        "Expected non-empty 1D matching BatchNormalization 'mean' and 'var',"
        f' got {mean.shape} and {var.shape}.'
    )
  if mlx_layer.mean is not None and mean.shape != tuple(mlx_layer.mean.shape):
    raise ValueError(
        "Expected BatchNormalization 'mean' of shape"
        f' {tuple(mlx_layer.mean.shape)}, got {mean.shape}.'
    )
  expected_shape = mean.shape

  if config.use_scale or config.use_bias:
    if not isinstance(linen_params, Mapping) or not isinstance(
        linen_params.get(inner_name), Mapping
    ):
      got = (
          sorted(linen_params)
          if isinstance(linen_params, Mapping)
          else type(linen_params)
      )
      raise ValueError(
          f'Expected BatchNormalization params[{inner_name!r}], got {got}.'
      )
    inner_params = linen_params[inner_name]
  else:
    inner_params = (
        linen_params.get(inner_name, {})
        if isinstance(linen_params, Mapping)
        else {}
    )

  loaded: dict[str, mx.array] = {}
  for attr, enabled in (
      ('scale', config.use_scale),
      ('bias', config.use_bias),
  ):
    if enabled:
      if attr not in inner_params:
        raise ValueError(
            f'Expected BatchNormalization parameter {attr!r} in'
            f' params[{inner_name!r}], got {sorted(inner_params)}.'
        )
      arr = np.asarray(inner_params[attr])
      if arr.shape != expected_shape:
        raise ValueError(
            f'Expected BatchNormalization {attr!r} of shape {expected_shape},'
            f' got {arr.shape}.'
        )
      loaded[attr] = mx.array(arr)
    elif attr in inner_params:
      raise ValueError(f'Unexpected {attr!r} parameter when use_{attr}=False.')

  for attr, arr in loaded.items():
    setattr(mlx_layer, attr, arr)
  mlx_layer.mean = mx.array(mean)
  mlx_layer.var = mx.array(var)


def _register_normalization() -> None:
  """Registers converters for the 5 ported layers in `normalization`."""
  for name in mlx_normalization.__all__:
    jax_config_cls = getattr(jax_normalization, name).Config
    mlx_config_cls = getattr(mlx_normalization, name).Config
    register_config_converter(
        jax_config_cls, _dataclass_converter(mlx_config_cls)
    )
    if name == 'L2Normalize':
      loader: ParamConverter = {}
    elif name == 'BatchNormalization':
      loader = _load_batch_norm
    else:
      loader = _load_scale_bias_norm
    register_converter(jax_config_cls, loader)
    register_converter(mlx_config_cls, loader)


_register_normalization()


# ---------------------------------------------------------------------------
# position
# ---------------------------------------------------------------------------


def _validate_linen_keys(
    linen_params: Any,
    required: Collection[str],
    optional: Collection[str] = (),
    *,
    layer_name: str,
) -> None:
  """Checks that `linen_params` is a mapping with exactly the expected keys.

  A `_SharedScopeParams` also holds sibling layers' parameters, so this skips
  the check for unexpected keys, which `_load_combinator_children` checks
  instead.

  Args:
    linen_params: The Linen parameters passed to a loader.
    required: Keys that `linen_params` must contain.
    optional: Keys that `linen_params` may contain.
    layer_name: The layer name used in error messages.

  Raises:
    ValueError: If `linen_params` is not a `Mapping`, contains a key outside
      `required` and `optional`, or lacks a key in `required`.
  """
  if not isinstance(linen_params, Mapping):
    raise ValueError(
        f'Expected {layer_name} parameters to be a Mapping, got'
        f' {type(linen_params).__name__}.'
    )
  allowed_keys = set(required) | set(optional)
  unexpected_keys = set(linen_params) - allowed_keys
  if unexpected_keys and not isinstance(linen_params, _SharedScopeParams):
    raise ValueError(
        f'Unexpected {layer_name} parameters {sorted(unexpected_keys)};'
        f' expected {sorted(allowed_keys)}.'
    )
  missing_keys = set(required) - set(linen_params)
  if missing_keys:
    raise ValueError(
        f'Missing {layer_name} parameters {sorted(missing_keys)}; got'
        f' {sorted(linen_params)}.'
    )


def _load_add_timing_signal(
    mlx_layer: mlx_position.AddTimingSignal,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `AddTimingSignal` scalar `scale` into MLX."""
  del batch_stats
  _validate_linen_keys(
      linen_params,
      required=('scale',) if config.trainable_scale else (),
      layer_name='AddTimingSignal',
  )
  if not config.trainable_scale:
    return
  scale = np.asarray(linen_params['scale'])
  if scale.shape:
    raise ValueError(
        "Expected scalar AddTimingSignal parameter 'scale' of shape (),"
        f' got {scale.shape}.'
    )
  mlx_layer.scale = mx.array(scale).astype(mlx_layer.config.param_dtype)


def _load_apply_rotary_positional_encoding(
    mlx_layer: mlx_position.ApplyRotaryPositionalEncoding,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Checks that Linen `ApplyRotaryPositionalEncoding` has no parameters."""
  del mlx_layer, config, batch_stats
  _validate_linen_keys(
      linen_params, required=(), layer_name='ApplyRotaryPositionalEncoding'
  )


def _register_position() -> None:
  """Registers converters for `AddTimingSignal` and RoPE."""
  register_config_converter(
      jax_position.AddTimingSignal.Config,
      _dataclass_converter(mlx_position.AddTimingSignal.Config),
  )
  register_converter(
      jax_position.AddTimingSignal.Config, _load_add_timing_signal
  )
  register_converter(
      mlx_position.AddTimingSignal.Config, _load_add_timing_signal
  )

  register_config_converter(
      jax_position.ApplyRotaryPositionalEncoding.Config,
      _dataclass_converter(mlx_position.ApplyRotaryPositionalEncoding.Config),
  )
  register_converter(
      jax_position.ApplyRotaryPositionalEncoding.Config,
      _load_apply_rotary_positional_encoding,
  )
  register_converter(
      mlx_position.ApplyRotaryPositionalEncoding.Config,
      _load_apply_rotary_positional_encoding,
  )


_register_position()


# ---------------------------------------------------------------------------
# conditioning
# ---------------------------------------------------------------------------


def _load_conditioning(
    mlx_layer: mlx_conditioning.Conditioning,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `Conditioning` `dense` `kernel` and `bias` into MLX."""
  del batch_stats
  if config.projection == mlx_conditioning.Conditioning.Projection.IDENTITY:
    _validate_linen_keys(
        linen_params, required=(), layer_name='IDENTITY Conditioning'
    )
    return

  _validate_linen_keys(
      linen_params, required=('dense',), layer_name='Conditioning'
  )
  dense_params = linen_params['dense']
  _validate_linen_keys(
      dense_params, required=('kernel', 'bias'), layer_name='Conditioning dense'
  )

  kernel = np.asarray(dense_params['kernel'])
  bias = np.asarray(dense_params['bias'])
  if 0 in kernel.shape or 0 in bias.shape:
    raise ValueError(
        'Expected nonempty Conditioning dense kernel/bias, got shapes'
        f' {kernel.shape} and {bias.shape}.'
    )
  if (
      bias.ndim < 1
      or kernel.ndim < bias.ndim + 1
      or kernel.shape[-bias.ndim :] != bias.shape
  ):
    raise ValueError(
        'Incompatible Conditioning dense kernel/bias shapes:'
        f' {kernel.shape} vs {bias.shape}.'
    )
  if (
      config.projection
      == mlx_conditioning.Conditioning.Projection.LINEAR_AFFINE
      and bias.shape[0] != 2
  ):
    raise ValueError(
        'Expected LINEAR_AFFINE Conditioning bias leading dim 2, got'
        f' {bias.shape}.'
    )
  if config.projection_channel_shape is not None:
    pcs = tuple(config.projection_channel_shape)
    if (
        config.projection
        == mlx_conditioning.Conditioning.Projection.LINEAR_AFFINE
    ):
      expected_b = (2,) + pcs
    else:
      expected_b = pcs if pcs else (1,)
    if bias.shape != expected_b:
      raise ValueError(
          f'Expected Conditioning bias shape {expected_b}, got {bias.shape}.'
      )
  if (
      mlx_layer.kernel is not None
      and tuple(mlx_layer.kernel.shape) != kernel.shape
  ):
    raise ValueError(
        f'Expected Conditioning kernel shape {tuple(mlx_layer.kernel.shape)},'
        f' got {kernel.shape}.'
    )
  if mlx_layer.bias is not None and tuple(mlx_layer.bias.shape) != bias.shape:
    raise ValueError(
        f'Expected Conditioning bias shape {tuple(mlx_layer.bias.shape)},'
        f' got {bias.shape}.'
    )
  param_dtype = mlx_layer.config.param_dtype
  mlx_layer.kernel = mx.array(kernel).astype(param_dtype)
  mlx_layer.bias = mx.array(bias).astype(param_dtype)


def _register_conditioning() -> None:
  """Registers converters for `Conditioning`."""
  register_config_converter(
      jax_conditioning.Conditioning.Config,
      _dataclass_converter(mlx_conditioning.Conditioning.Config),
  )
  register_converter(jax_conditioning.Conditioning.Config, _load_conditioning)
  register_converter(mlx_conditioning.Conditioning.Config, _load_conditioning)


_register_conditioning()


# ---------------------------------------------------------------------------
# combinators
# ---------------------------------------------------------------------------


def _child_param_key(index: int, child_config: Any) -> str:
  name = getattr(child_config, 'name', None)
  return name if isinstance(name, str) and name else f'layers_{index}'


def _expand_share_scope(num_layers: int, share_scope: Any) -> list[bool]:
  if isinstance(share_scope, bool):
    return [share_scope] * num_layers
  flags = [bool(x) for x in share_scope]
  if len(flags) != num_layers:
    raise ValueError(
        'share_scope must be a bool or a sequence of the same length as'
        f' layers: {len(flags)} != {num_layers}'
    )
  return flags


def _share_scope(config: Any) -> Any:
  """Returns the `share_scope` of a JAX combinator config.

  Only Flax shares parameter scopes, so MLX combinator configs have no
  `share_scope` field and load their children as unshared. Pass the JAX config
  to `load_linen_params` to load a model whose combinators share scopes.

  Args:
    config: The JAX or MLX config of a `Serial`, `Parallel`, or `Residual`.
  """
  if isinstance(config, mlx_types.SequenceLayerConfig):
    return False
  return config.share_scope


def _load_combinator_children(
    mlx_layers: Any,
    layer_configs: Any,
    share_scope: Any,
    linen_params: Mapping[str, Any],
    batch_stats: Any,
    *,
    layer_name: str,
    excluded_keys: frozenset[str] = frozenset(),
) -> None:
  """Loads a sequence of child layers, honoring Flax `share_scope`.

  An unshared child loads from `linen_params[<child name>]`. Each shared child
  loads from a `_SharedScopeParams` view of the remaining keys, which also
  holds its shared siblings' parameters, and afterwards each of those keys
  must have been read by exactly one shared child.

  Args:
    mlx_layers: The MLX child layers.
    layer_configs: The JAX or MLX configs of the child layers.
    share_scope: The combinator's `share_scope`.
    linen_params: The Linen parameters of the combinator's scope.
    batch_stats: The Linen batch statistics of the combinator's scope, if any.
    layer_name: The combinator name used in error messages.
    excluded_keys: Keys of `linen_params` that belong to none of the children,
      e.g. `Residual`'s `shortcut_layer`.

  Raises:
    ValueError: If `linen_params` is not a `Mapping`, if two shared children
      read the same parameter, or if no child reads a key of `linen_params`
      outside `excluded_keys`.
  """
  if not isinstance(linen_params, Mapping):
    raise ValueError(
        f'Expected {layer_name} parameters to be a Mapping, got'
        f' {type(linen_params).__name__}.'
    )
  configs = list(layer_configs)
  flags = _expand_share_scope(len(configs), share_scope)
  params = (
      linen_params.params
      if isinstance(linen_params, _SharedScopeParams)
      else linen_params
  )
  child_keys = [_child_param_key(i, c) for i, c in enumerate(configs)]
  unshared_keys = {
      key for key, shared in zip(child_keys, flags, strict=True) if not shared
  }
  not_shared = unshared_keys | excluded_keys
  shared_params = {k: v for k, v in params.items() if k not in not_shared}
  shared_bs = None
  if isinstance(batch_stats, Mapping):
    shared_bs = {k: v for k, v in batch_stats.items() if k not in not_shared}

  read_keys = set()
  owners: dict[str, int] = {}
  for i, (mlx_child, child_config, key, shared) in enumerate(
      zip(mlx_layers, configs, child_keys, flags, strict=True)
  ):
    if shared:
      view = _SharedScopeParams(shared_params)
      _load_config(mlx_child, view, child_config, batch_stats=shared_bs)
      for k in view.read_keys:
        if k in owners:
          raise ValueError(
              f'Shared-scope parameter {k!r} was loaded by both child'
              f' {owners[k]} and child {i}.'
          )
        owners[k] = i
    else:
      if key in params:
        read_keys.add(key)
      child_bs = (
          batch_stats.get(key, {}) if isinstance(batch_stats, Mapping) else None
      )
      _load_config(
          mlx_child, params.get(key, {}), child_config, batch_stats=child_bs
      )
  read_keys.update(owners)

  if isinstance(linen_params, _SharedScopeParams):
    # The remaining keys may belong to this combinator's own siblings, which
    # the enclosing _load_combinator_children call checks.
    linen_params.read_keys.update(read_keys)
  else:
    unread = sorted(set(shared_params) - set(owners))
    if unread and any(flags):
      raise ValueError(
          f'No shared child layer of {layer_name} loaded the Linen parameters'
          f' {unread}.'
      )
    if unread:
      raise ValueError(
          f'Unexpected {layer_name} parameters {unread}; expected keys in'
          f' {sorted(not_shared)}.'
      )


def _load_serial(
    mlx_serial: mlx_combinators.Serial,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `Serial` parameters into MLX."""
  _load_combinator_children(
      mlx_serial.layers,
      config.layers,
      _share_scope(config),
      linen_params,
      batch_stats,
      layer_name='Serial',
  )


def _load_parallel(
    mlx_parallel: mlx_combinators.Parallel,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `Parallel` parameters into MLX."""
  _load_combinator_children(
      mlx_parallel.layers,
      config.layers,
      _share_scope(config),
      linen_params,
      batch_stats,
      layer_name='Parallel',
  )


def _load_parallel_channels(
    mlx_pc: mlx_combinators.ParallelChannels,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `ParallelChannels` shared-scope child parameters into MLX."""
  _load_config(
      mlx_pc.child_layer,
      linen_params,
      config.child_layer,
      batch_stats=batch_stats,
  )


def _load_residual(
    mlx_residual: mlx_combinators.Residual,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen `Residual` body and optional `shortcut_layer` into MLX."""
  # Without `shortcut_layers`, the shortcut is a parameterless `Identity`, so
  # a `shortcut_layer` key is unexpected.
  has_shortcut = config.shortcut_layers is not None
  _load_combinator_children(
      mlx_residual.layers,
      config.layers,
      _share_scope(config),
      linen_params,
      batch_stats,
      layer_name='Residual',
      excluded_keys=(
          frozenset({'shortcut_layer'}) if has_shortcut else frozenset()
      ),
  )
  if has_shortcut:
    assert isinstance(mlx_residual.shortcut_layer, mlx_combinators.Serial)
    sc_params = linen_params.get('shortcut_layer', {})
    sc_bs = (
        batch_stats.get('shortcut_layer', {})
        if batch_stats is not None
        else None
    )
    _load_combinator_children(
        mlx_residual.shortcut_layer.layers,
        config.shortcut_layers,
        False,
        sc_params,
        sc_bs,
        layer_name='Residual shortcut_layer',
    )


def _slice_stacked_params(params: Any, index: int, num_repeats: int) -> Any:
  """Slices leading scan axis `[num_repeats, ...]` at `index`."""
  if isinstance(params, Mapping):
    return {
        k: _slice_stacked_params(v, index, num_repeats)
        for k, v in params.items()
    }
  arr = np.asarray(params)
  if arr.ndim < 1 or arr.shape[0] != num_repeats:
    raise ValueError(
        f'Expected stacked Repeat parameter leading dim {num_repeats}, got'
        f' shape {arr.shape}.'
    )
  return arr[index]


def _load_repeat(
    mlx_repeat: mlx_combinators.Repeat,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Slices stacked Linen `Repeat` parameters into each MLX copy."""
  child_key = getattr(config.layer, 'name', None) or 'child_layer'
  _validate_linen_keys(
      linen_params, required=(), optional=(child_key,), layer_name='Repeat'
  )
  child_params = linen_params.get(child_key, {})
  if not isinstance(child_params, Mapping):
    raise ValueError(
        f'Expected Repeat parameter scope {child_key!r} to be a Mapping, got'
        f' {type(child_params).__name__}.'
    )
  child_bs = batch_stats.get(child_key, {}) if batch_stats is not None else None
  for i in range(config.num_repeats):
    sliced_params = _slice_stacked_params(child_params, i, config.num_repeats)
    sliced_bs = (
        _slice_stacked_params(child_bs, i, config.num_repeats)
        if child_bs is not None
        else None
    )
    _load_config(
        mlx_repeat.layers[i],
        sliced_params,
        config.layer,
        batch_stats=sliced_bs,
    )


def _register_combinators() -> None:
  """Registers config and parameter converters for `combinators`."""
  entries: list[tuple[type[Any], type[Any], ParamConverter]] = [
      (
          jax_combinators.Serial.Config,
          mlx_combinators.Serial.Config,
          _load_serial,
      ),
      (
          jax_combinators.Parallel.Config,
          mlx_combinators.Parallel.Config,
          _load_parallel,
      ),
      (
          jax_combinators.ParallelChannels.Config,
          mlx_combinators.ParallelChannels.Config,
          _load_parallel_channels,
      ),
      (
          jax_combinators.Residual.Config,
          mlx_combinators.Residual.Config,
          _load_residual,
      ),
      (
          jax_combinators.Repeat.Config,
          mlx_combinators.Repeat.Config,
          _load_repeat,
      ),
  ]
  # `share_scope` changes only the Linen parameter layout, which the loaders
  # handle given the JAX config. The `Repeat` fields `remat`, `prevent_cse`,
  # `policy`, `unroll_layer`, and `unroll_step` change only how JAX compiles
  # the scan and recomputes activations for gradients.
  ignored_fields = (
      'policy',
      'prevent_cse',
      'remat',
      'share_scope',
      'unroll_layer',
      'unroll_step',
  )
  for jax_cls, mlx_cls, loader in entries:
    register_config_converter(
        jax_cls, _dataclass_converter(mlx_cls, ignored_fields)
    )
    register_converter(jax_cls, loader)
    register_converter(mlx_cls, loader)


_register_combinators()


# ---------------------------------------------------------------------------
# dsp
# ---------------------------------------------------------------------------


def _map_window_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
  """Maps a `sequence_layers.jax.signal` window function to `mlx.signal`."""
  if isinstance(fn, functools.partial):
    return functools.partial(
        _map_window_fn(fn.func),
        *(_convert_value(a) for a in fn.args),
        **{
            k: to_mx_dtype(v) if _is_dtype_field(k) else _convert_value(v)
            for k, v in fn.keywords.items()
        },
    )
  if fn is jax_signal.hann_window:
    return mlx_signal.hann_window
  if fn is jax_signal.hamming_window:
    return mlx_signal.hamming_window
  if (
      getattr(fn, '__module__', None) == jax_signal.__name__
      and getattr(fn, '__qualname__', None)
      == 'inverse_stft_window_fn.<locals>.inverse_stft_window_fn_inner'
  ):
    nonlocals = inspect.getclosurevars(fn).nonlocals
    return mlx_signal.inverse_stft_window_fn(
        int(nonlocals['frame_step']),
        _map_window_fn(nonlocals['forward_window_fn']),
    )
  raise ValueError(
      f'Unsupported JAX window_fn {fn!r}: expected hann_window,'
      ' hamming_window, or inverse_stft_window_fn.'
  )


def _register_dsp() -> None:
  """Registers config and parameterless converters for ported DSP layers."""
  entries = (
      (jax_dsp.Delay.Config, mlx_dsp.Delay.Config),
      (jax_dsp.FFT.Config, mlx_dsp.FFT.Config),
      (jax_dsp.Frame.Config, mlx_dsp.Frame.Config),
      (jax_dsp.IFFT.Config, mlx_dsp.IFFT.Config),
      (jax_dsp.IRFFT.Config, mlx_dsp.IRFFT.Config),
      (jax_dsp.InverseSTFT.Config, mlx_dsp.InverseSTFT.Config),
      (
          jax_dsp.LinearToMelSpectrogram.Config,
          mlx_dsp.LinearToMelSpectrogram.Config,
      ),
      (jax_dsp.Lookahead.Config, mlx_dsp.Lookahead.Config),
      (jax_dsp.OverlapAdd.Config, mlx_dsp.OverlapAdd.Config),
      (jax_dsp.RFFT.Config, mlx_dsp.RFFT.Config),
      (jax_dsp.STFT.Config, mlx_dsp.STFT.Config),
      (jax_dsp.Window.Config, mlx_dsp.Window.Config),
  )
  for jax_cls, mlx_cls in entries:
    register_config_converter(jax_cls, _dataclass_converter(mlx_cls))
    register_converter(jax_cls, {})
    register_converter(mlx_cls, {})


_register_dsp()


# ---------------------------------------------------------------------------
# pooling
# ---------------------------------------------------------------------------


def _register_pooling() -> None:
  """Registers config and parameterless converters for pooling layers."""
  entries = (
      (
          jax_pooling.AveragePooling1D.Config,
          mlx_pooling.AveragePooling1D.Config,
      ),
      (
          jax_pooling.AveragePooling2D.Config,
          mlx_pooling.AveragePooling2D.Config,
      ),
      (jax_pooling.MaxPooling1D.Config, mlx_pooling.MaxPooling1D.Config),
      (jax_pooling.MaxPooling2D.Config, mlx_pooling.MaxPooling2D.Config),
      (jax_pooling.MinPooling1D.Config, mlx_pooling.MinPooling1D.Config),
      (jax_pooling.MinPooling2D.Config, mlx_pooling.MinPooling2D.Config),
  )
  for jax_cls, mlx_cls in entries:
    register_config_converter(jax_cls, _dataclass_converter(mlx_cls))
    register_converter(jax_cls, {})
    register_converter(mlx_cls, {})


_register_pooling()


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------


def _normalize_axes(axis: int | Sequence[int], ndim: int) -> tuple[int, ...]:
  """Returns `axis` of a rank-`ndim` array as a tuple of negative axes."""
  axes = (axis,) if isinstance(axis, int) else tuple(axis)
  return tuple(a - ndim if a >= 0 else a for a in axes)


def _map_projection_kernel_init(
    init: Callable[..., Any] | None,
    *,
    stacked: bool = False,
) -> Callable[..., Any]:
  """Maps a JAX 3-D/4-D QKV projection initializer to MLX 2-D/3-D.

  `variance_scaling` initializers whose fan-out spans the JAX
  `(heads, units_per_head)` axes are rewritten to use the flattened MLX output
  axis so fan-in and fan-out match JAX. Other initializers go through
  `map_initializer`.

  Args:
    init: The JAX kernel initializer. `None` selects MLX `lecun_normal`, which
      matches the JAX defaults in `jax/attention/common.py`.
    stacked: Whether the kernel stacks K/V or Q/K/V projections along axis 1
      (JAX `[in, n, heads, units_per_head]` -> MLX `[in, n, heads *
      units_per_head]`, with axis 1 as a batch axis); otherwise JAX `[in, heads,
      units_per_head]` -> MLX `[in, heads * units_per_head]`.

  Returns:
    An MLX initializer with matching fan-in and fan-out.
  """
  if init is None:
    if stacked:
      return mlx_initializers.lecun_normal(
          in_axis=-3, out_axis=-1, batch_axis=(-2,)
      )
    return mlx_initializers.lecun_normal()
  if getattr(init, '__module__', None) == mlx_initializers.__name__:
    return init
  name, kwargs = _describe_initializer(init)
  if name == 'variance_scaling':
    ndim = 4 if stacked else 3
    in_axes = _normalize_axes(kwargs.get('in_axis', -2), ndim)
    out_axes = _normalize_axes(kwargs.get('out_axis', -1), ndim)
    batch_axes = _normalize_axes(kwargs.get('batch_axis', ()), ndim)
    if set(out_axes) == {-2, -1}:
      kwargs = dict(kwargs)
      mapped_in = tuple(a + 1 if a <= -3 else a for a in in_axes)
      mapped_batch = tuple(a + 1 if a <= -3 else a for a in batch_axes)
      kwargs['in_axis'] = mapped_in[0] if len(mapped_in) == 1 else mapped_in
      kwargs['out_axis'] = -1
      kwargs['batch_axis'] = mapped_batch
      dtype_param = inspect.signature(init).parameters.get('dtype')
      if dtype_param is not None and dtype_param.default not in (
          None,
          inspect.Parameter.empty,
      ):
        kwargs['dtype'] = to_mx_dtype(dtype_param.default)
      return mlx_initializers.variance_scaling(**kwargs)
  return map_initializer(init)


def _convert_projection_config(proj_config: Any) -> Any:
  """Converts a JAX `QueryKeyValueProjectionConfig` to MLX."""
  if isinstance(proj_config, mlx_attention.QueryKeyValueProjectionConfig):
    return proj_config
  if not isinstance(proj_config, jax_attention.QueryKeyValueProjectionConfig):
    raise ValueError(f'Unsupported QKV projection config: {proj_config!r}')
  if (
      proj_config.einsum_factory is not None
      or proj_config.quantization_provider is not None
  ):
    raise ValueError(
        f'{type(proj_config).__qualname__} with einsum_factory or'
        ' quantization_provider is unsupported in MLX.'
    )
  if isinstance(proj_config, jax_attention.CombinedQueryKeyValueProjection):
    return mlx_attention.CombinedQueryKeyValueProjection(
        qkv_kernel_init=_map_projection_kernel_init(
            proj_config.qkv_kernel_init, stacked=True
        ),
        bias_init=map_initializer(proj_config.bias_init),
        share_kv_projection=proj_config.share_kv_projection,
    )
  if isinstance(proj_config, jax_attention.SeparateQueryKeyValueProjection):
    return mlx_attention.SeparateQueryKeyValueProjection(
        q_kernel_init=_map_projection_kernel_init(proj_config.q_kernel_init),
        k_kernel_init=_map_projection_kernel_init(proj_config.k_kernel_init),
        v_kernel_init=_map_projection_kernel_init(proj_config.v_kernel_init),
        bias_init=map_initializer(proj_config.bias_init),
    )
  if isinstance(proj_config, jax_attention.QueryAndKeyValueProjection):
    return mlx_attention.QueryAndKeyValueProjection(
        q_kernel_init=_map_projection_kernel_init(proj_config.q_kernel_init),
        q_bias_init=map_initializer(proj_config.q_bias_init),
        kv_kernel_init=_map_projection_kernel_init(
            proj_config.kv_kernel_init, stacked=True
        ),
        kv_bias_init=map_initializer(proj_config.kv_bias_init),
    )
  if isinstance(proj_config, jax_attention.QueryAndSharedKeyValueProjection):
    return mlx_attention.QueryAndSharedKeyValueProjection(
        q_kernel_init=_map_projection_kernel_init(proj_config.q_kernel_init),
        q_bias_init=map_initializer(proj_config.q_bias_init),
        kv_kernel_init=_map_projection_kernel_init(proj_config.kv_kernel_init),
        kv_bias_init=map_initializer(proj_config.kv_bias_init),
    )
  raise ValueError(f'Unsupported QKV projection config: {proj_config!r}')


def _attention_config_converter(
    mlx_config_cls: type[Any], *, is_non_streaming_cross: bool = False
) -> ConfigConverter:
  """Returns a converter for a JAX attention `Config` class.

  `_dataclass_converter` rejects non-default JAX-only fields (e.g. `precision`
  or `relative_position_embedding`).

  Args:
    mlx_config_cls: The MLX config class to construct.
    is_non_streaming_cross: Whether `mlx_config_cls` is the MLX
      `DotProductAttention.Config`, which has no `num_kv_heads` field.
  """
  base_convert = _dataclass_converter(mlx_config_cls)

  def convert(config: Any) -> Any:
    if is_non_streaming_cross and config.num_kv_heads == config.num_heads:
      config = dataclasses.replace(config, num_kv_heads=None)
    return dataclasses.replace(
        base_convert(config),
        input_projection=_convert_projection_config(config.input_projection),
    )

  return convert


def _attention_subnetwork_key(net_config: Any, default_name: str) -> str:
  """Returns the Linen key of `net_config`, falling back to `default_name`.

  Like `_child_param_key`, Flax names the subnetwork after its config's
  non-empty `name` and otherwise after the attribute holding it.

  Args:
    net_config: The JAX or MLX subnetwork config.
    default_name: Attribute name (`query_network`, `key_network`, or
      `value_network`).
  """
  name = getattr(net_config, 'name', None)
  return name if isinstance(name, str) and name else default_name


def _attention_optional_keys(config: Any) -> tuple[str, ...]:
  """Returns optional top-level Linen keys allowed before extra validation."""
  net_keys = tuple(
      _attention_subnetwork_key(net_config, name)
      for name in ('query_network', 'key_network', 'value_network')
      if (net_config := getattr(config, name)) is not None
  )
  return (
      'per_dim_scale',
      'sink_key_embeddings',
      'sink_value_embeddings',
      'sink_scalars',
      *net_keys,
  )


def _set_attention_param(
    mlx_attn: Any,
    name: str,
    value: Any,
    config_shape: tuple[int | None, ...],
) -> None:
  """Sets `mlx_attn.<name>` to `value` after checking its shape.

  Checks `value` against the materialized `mlx_attn.<name>` when present, and
  otherwise against `config_shape`, the shape implied by the layer's config,
  where `None` marks a feature size that only the checkpoint determines.

  Args:
    mlx_attn: The MLX attention layer.
    name: The MLX attribute name, e.g. `q_proj`.
    value: The parameter value in the MLX layout.
    config_shape: The shape implied by the layer's config.
  """
  if isinstance(value, Mapping):
    raise ValueError(
        f'Expected array for attention parameter {name!r}, got'
        f' {type(value).__name__}.'
    )
  value = mx.array(value)
  materialized = getattr(mlx_attn, name)
  if materialized is not None:
    expected = tuple(materialized.shape)
    matches = tuple(value.shape) == expected
  else:
    expected = config_shape
    matches = value.ndim == len(config_shape) and all(
        d > 0 if e is None else d == e
        for d, e in zip(value.shape, config_shape, strict=True)
    )
  if not matches:
    raise ValueError(
        f'Expected attention parameter {name!r} of shape {expected}, got'
        f' {tuple(value.shape)}.'
    )
  setattr(mlx_attn, name, value)


def _extract_projection_kernel(
    scope: Any,
    *,
    scope_name: str,
    output_shape: tuple[int, ...],
) -> mx.array:
  """Validates `scope` and reshapes `scope['kernel']` to 2-D.

  Args:
    scope: The Linen parameters of the projection.
    scope_name: The Linen key of `scope`, e.g. `query_projection`.
    output_shape: The expected kernel shape after the input feature axis, e.g.
      `(num_heads, units_per_head)` or `(2, num_kv_heads, units_per_head)`.

  Returns:
    The kernel reshaped to `[in_features, prod(output_shape)]`.
  """
  _validate_linen_keys(
      scope, required=('kernel',), optional=('bias',), layer_name=scope_name
  )
  raw_kernel = scope['kernel']
  if isinstance(raw_kernel, Mapping):
    raise ValueError(
        f'Expected array kernel in {scope_name!r}, got'
        f' {type(raw_kernel).__name__}.'
    )
  kernel = np.asarray(raw_kernel)
  if kernel.ndim != 1 + len(output_shape):
    raise ValueError(
        f'Expected rank-{1 + len(output_shape)} kernel in {scope_name!r}, got'
        f' shape {kernel.shape}.'
    )
  if kernel.shape[1:] != output_shape:
    expected = ', '.join(map(str, output_shape))
    raise ValueError(
        f'Expected {scope_name!r} kernel of shape (in_features, {expected}),'
        f' got {kernel.shape}.'
    )
  return mx.array(kernel).reshape(int(kernel.shape[0]), -1)


def _load_projection_bias(
    mlx_attn: Any,
    name: str,
    linen_scopes: Sequence[Mapping[str, Any]],
    *,
    bias_shape: tuple[int, ...],
) -> None:
  """Loads the concatenated `bias` of `linen_scopes` into `mlx_attn.<name>`.

  Args:
    mlx_attn: The MLX attention layer.
    name: The MLX attribute name, e.g. `q_bias`.
    linen_scopes: The Linen parameters of the projections, in MLX order.
    bias_shape: The expected `bias` shape in each of `linen_scopes`.
  """
  has_bias = ['bias' in scope for scope in linen_scopes]
  if not mlx_attn.config.use_bias:
    if any(has_bias):
      raise ValueError(
          f'Unexpected attention projection bias for {name!r} when'
          ' use_bias=False.'
      )
    return
  if not all(has_bias):
    raise ValueError(
        f'Expected attention projection bias for {name!r} when use_bias=True.'
    )

  biases = []
  for scope in linen_scopes:
    raw_bias_obj = scope['bias']
    if isinstance(raw_bias_obj, Mapping):
      raise ValueError(
          f'Expected array attention projection bias for {name!r}, got'
          f' {type(raw_bias_obj).__name__}.'
      )
    raw_bias = np.asarray(raw_bias_obj)
    if raw_bias.shape != bias_shape:
      raise ValueError(
          f'Expected attention projection bias for {name!r} of shape'
          f' {bias_shape}, got {raw_bias.shape}.'
      )
    biases.append(mx.array(raw_bias).reshape(-1))
  bias = mx.concatenate(biases, axis=-1)
  dim = len(linen_scopes) * math.prod(bias_shape)
  _set_attention_param(mlx_attn, name, bias, (dim,))


def _load_q_and_kv_projections(
    mlx_attn: Any,
    linen_params: Mapping[str, Any],
    config: Any,
    *,
    self_attention: bool,
) -> None:
  """Loads separate/combined Q and KV projections into `mlx_attn`.

  Args:
    mlx_attn: The MLX attention layer.
    linen_params: The unboxed Linen parameters of the layer.
    config: The JAX or MLX config of the layer.
    self_attention: Whether keys and values project the layer input, so that
      their input feature size must match that of the queries.
  """
  if not isinstance(linen_params, Mapping):
    raise ValueError(
        f'Expected {type(mlx_attn).__name__} parameters to be a Mapping, got'
        f' {type(linen_params).__name__}.'
    )
  mlx_config = mlx_attn.config
  proj = mlx_config.input_projection
  if isinstance(proj, mlx_attention.SeparateQueryKeyValueProjection):
    expected_kv_keys = ('key_projection', 'value_projection')
  elif isinstance(proj, mlx_attention.QueryAndKeyValueProjection):
    expected_kv_keys = ('key_value_projection',)
  elif isinstance(proj, mlx_attention.QueryAndSharedKeyValueProjection):
    expected_kv_keys = ('shared_key_value_projection',)
  else:
    raise ValueError(f'Unsupported QKV projection config: {proj!r}')

  if 'query_projection' not in linen_params:
    raise ValueError(f"Missing 'query_projection' in {sorted(linen_params)}.")
  if not all(k in linen_params for k in expected_kv_keys):
    raise ValueError(
        f'Unrecognized KV projection keys in {sorted(linen_params)}; expected'
        f' {list(expected_kv_keys)}.'
    )
  _validate_linen_keys(
      linen_params,
      required=('query_projection', *expected_kv_keys),
      optional=_attention_optional_keys(config),
      layer_name=type(mlx_attn).__name__,
  )

  units_per_head = mlx_config.units_per_head
  q_shape = (mlx_config.num_heads, units_per_head)
  kv_shape = (mlx_attention.get_num_kv_heads(mlx_config), units_per_head)
  q_params = linen_params['query_projection']
  q_flat = _extract_projection_kernel(
      q_params, scope_name='query_projection', output_shape=q_shape
  )
  _set_attention_param(mlx_attn, 'q_proj', q_flat, (None, math.prod(q_shape)))
  _load_projection_bias(mlx_attn, 'q_bias', [q_params], bias_shape=q_shape)

  if isinstance(proj, mlx_attention.SeparateQueryKeyValueProjection):
    k_scope = linen_params['key_projection']
    v_scope = linen_params['value_projection']
    k_flat = _extract_projection_kernel(
        k_scope, scope_name='key_projection', output_shape=kv_shape
    )
    v_flat = _extract_projection_kernel(
        v_scope, scope_name='value_projection', output_shape=kv_shape
    )
    if k_flat.shape[0] != v_flat.shape[0]:
      raise ValueError(
          'Mismatched key_projection and value_projection input dimensions:'
          f' {k_flat.shape[0]} vs {v_flat.shape[0]}.'
      )
    kv_scopes = [k_scope, v_scope]
    kv_proj = mx.concatenate([k_flat, v_flat], axis=-1)
    kv_out_shape = kv_shape
  elif isinstance(proj, mlx_attention.QueryAndKeyValueProjection):
    kv_scope = linen_params['key_value_projection']
    kv_scopes = [kv_scope]
    kv_out_shape = (2, *kv_shape)
    kv_proj = _extract_projection_kernel(
        kv_scope, scope_name='key_value_projection', output_shape=kv_out_shape
    )
  else:
    skv_scope = linen_params['shared_key_value_projection']
    kv_scopes = [skv_scope]
    kv_proj = _extract_projection_kernel(
        skv_scope,
        scope_name='shared_key_value_projection',
        output_shape=kv_shape,
    )
    kv_out_shape = kv_shape

  kv_in = int(q_flat.shape[0]) if self_attention else None
  kv_proj_dim = len(kv_scopes) * math.prod(kv_out_shape)
  _set_attention_param(mlx_attn, 'kv_proj', kv_proj, (kv_in, kv_proj_dim))
  _load_projection_bias(mlx_attn, 'kv_bias', kv_scopes, bias_shape=kv_out_shape)


def _load_attention_common_extras(
    mlx_attn: Any,
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any,
) -> None:
  """Loads `per_dim_scale`, sinks, and Q/K/V subnetworks into `mlx_attn`.

  MLX allocates `per_dim_scale` and sink parameters at `__init__` when the
  config enables them, so each must be present in `linen_params` exactly when
  the MLX layer holds it, with the same shape.

  Args:
    mlx_attn: The MLX attention layer.
    linen_params: The unboxed Linen parameters of the layer.
    config: The JAX or MLX config of the layer.
    batch_stats: The unboxed Linen batch statistics of the layer, if any.
  """
  if not isinstance(linen_params, Mapping):
    raise ValueError(
        f'Expected {type(mlx_attn).__name__} parameters to be a Mapping, got'
        f' {type(linen_params).__name__}.'
    )
  for name in (
      'per_dim_scale',
      'sink_key_embeddings',
      'sink_value_embeddings',
      'sink_scalars',
  ):
    materialized = getattr(mlx_attn, name)
    if materialized is None:
      if _has_unused_param(linen_params, name):
        raise ValueError(
            f'Unexpected attention parameter {name!r} for this config.'
        )
      continue
    if name not in linen_params:
      raise ValueError(
          f'Expected attention parameter {name!r}, got {sorted(linen_params)}.'
      )
    _set_attention_param(
        mlx_attn, name, linen_params[name], tuple(materialized.shape)
    )

  for net_name in ('query_network', 'key_network', 'value_network'):
    net_config = getattr(config, net_name)
    mlx_net = getattr(mlx_attn, net_name)
    if net_config is None:
      if _has_unused_param(linen_params, net_name):
        raise ValueError(
            f'Unexpected attention subnetwork {net_name!r} when'
            f' {net_name}=None.'
        )
      continue
    if mlx_net is not None:
      net_key = _attention_subnetwork_key(net_config, net_name)
      net_params = linen_params.get(net_key, {})
      if not isinstance(net_params, Mapping):
        raise ValueError(
            f'Expected {net_key} parameters to be a Mapping, got'
            f' {type(net_params).__name__}.'
        )
      net_bs = (
          batch_stats.get(net_key) if isinstance(batch_stats, Mapping) else None
      )
      _load_config(mlx_net, net_params, net_config, batch_stats=net_bs)


def _load_self_attention(
    mlx_attn: (
        mlx_attention.DotProductSelfAttention
        | mlx_attention.LocalDotProductSelfAttention
    ),
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen parameters for `DotProductSelfAttention` / `Local`."""
  if not isinstance(linen_params, Mapping):
    raise ValueError(
        f'Expected {type(mlx_attn).__name__} parameters to be a Mapping, got'
        f' {type(linen_params).__name__}.'
    )
  proj = mlx_attn.config.input_projection
  if isinstance(proj, mlx_attention.CombinedQueryKeyValueProjection):
    _validate_linen_keys(
        linen_params,
        required=('query_key_value_projection',),
        optional=_attention_optional_keys(config),
        layer_name=type(mlx_attn).__name__,
    )
    qkv_shape = (
        2 if proj.share_kv_projection else 3,
        mlx_attn.config.num_heads,
        mlx_attn.config.units_per_head,
    )
    qkv_params = linen_params['query_key_value_projection']
    qkv_flat = _extract_projection_kernel(
        qkv_params,
        scope_name='query_key_value_projection',
        output_shape=qkv_shape,
    )
    _set_attention_param(
        mlx_attn, 'qkv_proj', qkv_flat, (None, math.prod(qkv_shape))
    )
    _load_projection_bias(
        mlx_attn, 'qkv_bias', [qkv_params], bias_shape=qkv_shape
    )
  else:
    if _has_unused_param(linen_params, 'query_key_value_projection'):
      raise ValueError(
          "Unexpected 'query_key_value_projection' for input_projection"
          f' {type(proj).__qualname__}.'
      )
    _load_q_and_kv_projections(
        mlx_attn, linen_params, config, self_attention=True
    )
  _load_attention_common_extras(mlx_attn, linen_params, config, batch_stats)


def _load_cross_attention(
    mlx_attn: (
        mlx_attention.DotProductAttention
        | mlx_attention.StreamingDotProductAttention
        | mlx_attention.StreamingLocalDotProductAttention
    ),
    linen_params: Mapping[str, Any],
    config: Any,
    batch_stats: Any = None,
) -> None:
  """Loads Linen parameters for `DotProductAttention` / `Streaming*`."""
  _load_q_and_kv_projections(
      mlx_attn, linen_params, config, self_attention=False
  )
  _load_attention_common_extras(mlx_attn, linen_params, config, batch_stats)


def _register_attention() -> None:
  """Registers config and parameter converters for attention layers."""
  self_pairs = (
      (
          jax_attention.DotProductSelfAttention.Config,
          mlx_attention.DotProductSelfAttention.Config,
      ),
      (
          jax_attention.LocalDotProductSelfAttention.Config,
          mlx_attention.LocalDotProductSelfAttention.Config,
      ),
  )
  for jax_cls, mlx_cls in self_pairs:
    register_config_converter(jax_cls, _attention_config_converter(mlx_cls))
    register_converter(jax_cls, _load_self_attention)
    register_converter(mlx_cls, _load_self_attention)

  cross_pairs = (
      (
          jax_attention.DotProductAttention.Config,
          mlx_attention.DotProductAttention.Config,
          True,
      ),
      (
          jax_attention.StreamingDotProductAttention.Config,
          mlx_attention.StreamingDotProductAttention.Config,
          False,
      ),
      (
          jax_attention.StreamingLocalDotProductAttention.Config,
          mlx_attention.StreamingLocalDotProductAttention.Config,
          False,
      ),
  )
  for jax_cls, mlx_cls, is_non_streaming in cross_pairs:
    register_config_converter(
        jax_cls,
        _attention_config_converter(
            mlx_cls, is_non_streaming_cross=is_non_streaming
        ),
    )
    register_converter(jax_cls, _load_cross_attention)
    register_converter(mlx_cls, _load_cross_attention)


_register_attention()
