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
"""Utilities for testing sequence layers."""

import abc
from collections.abc import Mapping
import dataclasses
import inspect
import itertools
import math
import sys
import types
from typing import Any, Callable, Iterable, Protocol, TypeAlias, runtime_checkable
from typing import Sequence as TypingSequence
from typing import TypeVar

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs._src import types as types_spec
import typeguard

_T = TypeVar('_T')


# ==============================================================================
# Internal helpers for `specs/test_utils.py`.
# ==============================================================================


class _AbcParameterizedTestCaseMeta(abc.ABCMeta, type(parameterized.TestCase)):
  """Metaclass for abstract parameterized test cases."""


def _module_as_instance(mod: types.ModuleType) -> object:
  """Returns an instance whose class has `mod`'s public functions as methods.

  In typeguard 3+, `check_type(x, protocol)` looks up protocol methods on
  `type(x)` (`types.ModuleType` for a module) and strips each method's leading
  `self` parameter (typeguard 2 checks `isinstance` only). Attaching `mod`'s
  functions to a synthetic class with `self` prepended lets `check_type`
  validate their signatures.

  Args:
    mod: The module to check against a protocol.
  """

  def as_method(fn: Callable[..., Any]) -> Callable[..., Any]:
    def method(self, *args, **kwargs):
      del self
      return fn(*args, **kwargs)

    sig = inspect.signature(fn)
    self_param = inspect.Parameter('self', inspect.Parameter.POSITIONAL_ONLY)
    setattr(
        method,
        '__signature__',
        sig.replace(parameters=[self_param, *sig.parameters.values()]),
    )
    return method

  namespace = {}
  for name, value in vars(mod).items():
    if name.startswith('_'):
      continue
    if callable(value) and not inspect.isclass(value):
      try:
        value = as_method(value)
      except ValueError:
        # A builtin without an inspectable signature; typeguard skips it too.
        pass
    namespace[name] = value
  # typeguard names the subject `<__module__>.<__qualname__>` in its errors.
  package, _, class_name = mod.__name__.rpartition('.')
  namespace['__module__'] = package
  return type(class_name, (), namespace)()


# ==============================================================================
# Public test utilities, re-exported by `<backend>.test_utils` per
# ModuleSpec.
# ==============================================================================

DTypeAccessor: TypeAlias = Callable[[backend_spec.xp], types_spec.DType | None]

_DTYPE_ACCESSORS: dict[str | None, DTypeAccessor] = {
    'fp32': lambda xp: xp.float32,
    'bf16': lambda xp: xp.bfloat16,
    None: lambda xp: None,
}


def standard_dtype_configs(
    param: bool | None = None,
    input: bool | None = None,  # pylint: disable=redefined-builtin
    compute: bool | None = None,
    param_dtype: str = 'param_dtype',
    input_dtype: str = 'input_dtype',
    compute_dtype: str = 'compute_dtype',
    expected: bool = False,
    expected_dtype: str = 'expected_dtype',
    include_default: bool = True,
    named: bool = False,
    *,
    xp: backend_spec.xp | None = None,
) -> list[dict[str, Any]]:
  """Returns a list of standard dtype configurations; restrictable via flags.

  Args:
    param: If any of these three are set, restrict the returned configs to only
      include args set to True (deduplicating if needed).
    input: (see above)
    compute: (see above)
    param_dtype: Key to use for parameter dtypes in the returned configs.
    input_dtype: Key to use for input dtypes in the returned configs.
    compute_dtype: Key to use for compute dtypes in the returned configs.
    expected: Whether to include the expected dtype in the returned configs.
    expected_dtype: Key to use for expected dtypes in the returned configs.
    include_default: Whether to include the default (fp32, fp32, None) dtype
      config.
    named: Whether to include a `testcase_name` in the returned configs.
    xp: Optional backend `xp` namespace. When None (default in shared
      `specs/*_behaviors.py` tests), dtype entries are `DTypeAccessor` callables
      `lambda xp: ...` to be resolved with `self.xp` inside the test body. When
      provided (as in `<backend>.test_utils.standard_dtype_configs`), dtype
      entries are resolved to concrete backend dtypes (or None).

  Returns:
    A list of known configs mapping each class of dtype parameter to a dtype (or
    `DTypeAccessor` when `xp is None`). Each config is ordered
    `(param, input, compute)`, for use in unlabelled parameter tuples. If
    `named=True`, `testcase_name` is included with an abbreviated name for the
    dtype combination.
  """
  if param is None and input is None and compute is None:
    param = True
    input = True
    compute = True

  results: list[Mapping[str, str | None]] = []

  if include_default:
    # Tests W32A32 (this is the default):
    results.append({
        param_dtype: 'fp32',
        input_dtype: 'fp32',
        compute_dtype: None,
    })

  results.extend([
      # W16A16 (typical inference config):
      {
          param_dtype: 'bf16',
          input_dtype: 'bf16',
          compute_dtype: 'bf16',
      },
      # Tests W32A16 (typical training config):
      {
          param_dtype: 'fp32',
          input_dtype: 'bf16',
          compute_dtype: 'bf16',
      },
      # Tests W16A32 w/ automatic promotion:
      {
          param_dtype: 'bf16',
          input_dtype: 'fp32',
          compute_dtype: None,
      },
      # Tests W32A16 when inputs are float32:
      {
          param_dtype: 'fp32',
          input_dtype: 'fp32',
          compute_dtype: 'bf16',
      },
  ])

  keep = {
      param_dtype: param,
      input_dtype: input,
      compute_dtype: compute,
  }
  keep_keys = tuple(k for k, v in keep.items() if v)

  def _resolve(tag: str | None) -> Any:
    accessor = _DTYPE_ACCESSORS[tag]
    return accessor(xp) if xp is not None else accessor

  found: set[tuple[str | None, ...]] = set()
  reduced: list[dict[str, Any]] = []
  for result in results:
    config_keys = tuple(k for k in result if keep[k])
    assert keep_keys == config_keys, (
        'Dtype configs should be ordered params, keys, compute. Expected'
        f' {keep_keys}, got {config_keys}'
    )
    config_vals = tuple(result[k] for k in config_keys)
    if config_vals not in found:
      found.add(config_vals)
      symbolic_config = {k: v for k, v in result.items() if keep[k]}
      config = {k: _resolve(v) for k, v in symbolic_config.items()}
      if named:
        config['testcase_name'] = '_'.join(
            f'{k[0]}-{v}' for k, v in symbolic_config.items()
        )
      if expected:
        compute_tag = symbolic_config.get(compute_dtype)
        if compute_tag is not None:
          expected_tag = compute_tag
        else:
          active_tags = [
              symbolic_config[k]
              for k in (param_dtype, input_dtype)
              if k in symbolic_config and symbolic_config[k] is not None
          ]
          expected_tag = (
              'bf16'
              if active_tags and all(t == 'bf16' for t in active_tags)
              else 'fp32'
          )
        config[expected_dtype] = _resolve(expected_tag)
      reduced.append(config)

  return reduced


def random_sequence(
    *dims: int,
    dtype: Any = None,
    random_mask: bool = False,
    random_lengths: bool | None = None,
    low: int | None = 0,
    high: int | None = 10,
    low_length: int = 0,
    high_length: int | None = None,
) -> types_spec.Sequence[Any, Any]:
  """Generates a random sequence."""
  raise NotImplementedError(
      'Use `<backend>.test_utils.random_sequence` instead.'
  )


def zip_longest(
    targets: Iterable[Iterable[Any]],
    sources: Iterable[_T],
) -> list[_T]:
  """Applies zip_longest, specialized to @parameterized's argument format.

  Args:
    targets: Iterable of parameterized test arguments.
    sources: Iterable of parameterized test arguments. If `targets` is a mapping
      `sources` must be a mapping as well.

  Returns:
    A list of the zipped arguments, of the type of `targets` and with each
    zipped argument internally sorted (target, source). If either input sequence
    was longer, the last element of the shorter input sequence is repeated.
  """
  results: list[Any] = []
  prev_source, prev_target = None, None
  for source, target in itertools.zip_longest(sources, targets):
    if source is None:
      source = prev_source
    if target is None:
      target = prev_target

    if isinstance(target, Mapping):
      assert isinstance(source, Mapping)
      results.append({**target, **source})
    elif isinstance(target, Iterable) and not isinstance(target, (str, bytes)):
      if isinstance(source, Mapping):
        raise ValueError('Cannot zip mapping source with non-mapping target')
      assert isinstance(source, Iterable)
      results.append(tuple(target) + tuple(source))
    else:
      results.append((target, source))

    prev_source, prev_target = source, target

  return results


_TestFnT = Callable[..., None]


def named_product(
    first: Iterable[TypingSequence[Any] | Mapping[str, Any]],
    second: Iterable[TypingSequence[Any] | Mapping[str, Any]],
) -> Callable[[_TestFnT], _TestFnT]:
  """Builds named parameters from the product of iterators of named parameters.

  As in parameterized.named_parameters, if an iterator's items are sequences,
  the first element is interpreted as the name. If an iterator's items are
  mappings, the `testcase_name` key is used.

  Args:
    first: Iterable of named parameters, whose names will be the first part of
      the named product's test names.
    second: Iterable of named parameters, whose names will be the second part of
      the named product's test names.

  Returns:
    A decorator that calls the test function with the cartesian product of the
    given iterators, whose items are named parameters with names of the form
    `{first_item_name}_{second_item_name}`. If both iterators' items are
    mappings, the product's items are mappings; otherwise they are ordered
    tuples.
  """
  results: list[Any] = []

  for p1, p2 in itertools.product(first, second):
    for source, parameters in enumerate([p1, p2]):
      if isinstance(parameters, Mapping):
        if 'testcase_name' not in parameters:
          raise ValueError(
              f'Mapping {parameters} from iterable #{source+1} does not have'
              ' key `testcase_name`.'
          )
      elif not parameters:
        raise ValueError(
            f'An sequence from iterable #{source+1} is empty; the first entry'
            ' is expected to be a testcase name.'
        )

    if isinstance(p1, Mapping) and isinstance(p2, Mapping):
      testcase_name = f'{p1["testcase_name"]}_{p2["testcase_name"]}'
      p1 = {k: v for k, v in p1.items() if k != 'testcase_name'}
      p2 = {k: v for k, v in p2.items() if k != 'testcase_name'}
      results.append({**p1, **p2, 'testcase_name': testcase_name})
    else:
      if isinstance(p1, Mapping):
        p1_name = p1['testcase_name']
        p1 = tuple(v for k, v in p1.items() if k != 'testcase_name')
      else:
        p1_name = p1[0]
        p1 = p1[1:]

      if isinstance(p2, Mapping):
        p2_name = p2['testcase_name']
        p2 = tuple(v for k, v in p2.items() if k != 'testcase_name')
      else:
        p2_name = p2[0]
        p2 = p2[1:]

      testcase_name = f'{p1_name}_{p2_name}'
      results.append((testcase_name, *p1, *p2))

  return parameterized.named_parameters(*results)


def pad_batch_axis_with_garbage(tree: Any) -> Any:
  """Pads the batch dimension of all sequences and arrays in `tree`."""
  raise NotImplementedError(
      'Use `<backend>.test_utils.pad_batch_axis_with_garbage` instead.'
  )


def strip_batch_axis_of_garbage(tree: Any) -> Any:
  """Strips garbage values from the batch dimension of all arrays in `tree`."""
  raise NotImplementedError(
      'Use `<backend>.test_utils.strip_batch_axis_of_garbage` instead.'
  )


class SequenceLayerTest[
    LayerT: types_spec.SequenceLayer[Any, Any, Any],
    SeqT: types_spec.Sequence[Any, Any],
    ConstantsT: types_spec.Constants,
](
    parameterized.TestCase,
    metaclass=_AbcParameterizedTestCaseMeta,
):
  """Base test class providing common sequence testing assertions.

  Binds a backend implementation to tests.
  """

  @property
  @abc.abstractmethod
  def sl(self) -> specs.ModuleSpec:
    """Returns the backend's sequence_layers module."""

  @property
  @abc.abstractmethod
  def test_utils(self) -> 'ModuleSpec':
    """Returns the backend's test_utils module (`<backend>.test_utils`)."""

  @property
  @abc.abstractmethod
  def xp(self) -> backend_spec.xp:
    """Returns the backend's normalized array namespace (`<backend>.backend.xp`)."""

  @property
  @abc.abstractmethod
  def nn(self) -> backend_spec.nn:
    """Returns the backend's normalized nn namespace (`<backend>.backend.nn`)."""

  @abc.abstractmethod
  def random_key(self, seed: int) -> Any:
    """Returns the backend's PRNG key for `seed`."""

  @abc.abstractmethod
  def random_sequence(
      self,
      *dims: int,
      dtype: Any = None,
      random_mask: bool = False,
      random_lengths: bool | None = None,
      low: int | None = 0,
      high: int | None = 10,
      low_length: int = 0,
      high_length: int | None = None,
  ) -> SeqT:
    """Generates a random sequence."""

  # pylint: disable=invalid-name

  @abc.abstractmethod
  def assertAllEqual(self, a: Any, b: Any) -> None:
    """Asserts that all elements are equal."""

  @abc.abstractmethod
  def assertAllClose(
      self, a: Any, b: Any, atol: float = 1e-6, rtol: float = 1e-6
  ) -> None:
    """Asserts that all elements are close."""

  @abc.abstractmethod
  def assertNotAllEqual(self, a: Any, b: Any) -> None:
    """Asserts that not all elements are equal."""

  @abc.abstractmethod
  def assertNotAllClose(
      self, a: Any, b: Any, atol: float = 1e-6, rtol: float = 1e-6
  ) -> None:
    """Asserts that not all elements are close."""

  @abc.abstractmethod
  def assertSequencesEqual(self, a: SeqT, b: SeqT) -> None:
    """After padding, checks sequence values are equal and masks are equal."""

  @abc.abstractmethod
  def assertSequencesNotEqual(self, a: SeqT, b: SeqT) -> None:
    """After padding, checks sequence values aren't equal, masks are equal."""

  @abc.abstractmethod
  def assertSequencesClose(
      self, a: SeqT, b: SeqT, atol: float = 1e-6, rtol: float = 1e-6
  ) -> None:
    """After padding, checks sequence values are close and masks are equal."""

  @abc.abstractmethod
  def assertSequencesNotClose(
      self, a: SeqT, b: SeqT, atol: float = 1e-6, rtol: float = 1e-6
  ) -> None:
    """After padding, checks sequence values aren't close, masks are equal."""

  # pylint: enable=invalid-name

  @abc.abstractmethod
  def get_variables(self, layer: LayerT) -> Mapping[str, Any]:
    """Returns the variables or parameters of the layer."""

  @abc.abstractmethod
  def init_layer(
      self,
      layer: LayerT,
      x: SeqT,
      bind_only: bool = False,
      constants: ConstantsT | None = None,
  ) -> LayerT:
    """Initializes and binds a SequenceLayer for testing.

    Args:
      layer: Layer to initialize and bind.
      x: Example input sequence to use for initialization.
      bind_only: If True, skip initialization and only bind the layer (if
        applicable to the backend).
      constants: Optional constants for initialization.
    """

  @abc.abstractmethod
  def verify_masked(self, x: SeqT) -> None:
    """Asserts all invalid timesteps in `x` have values masked to zero."""

  @abc.abstractmethod
  def verify_contract(
      self,
      l: LayerT,
      x: SeqT,
      *,
      training: bool = False,
      constants: ConstantsT | None = None,
      stream_constants: bool = False,
      stream_constants_list: list[ConstantsT] | None = None,
      atol: float = 1e-5,
      rtol: float = 1e-5,
      test_gradients: bool = True,
      grad_rtol: float | None = None,
      grad_atol: float | None = None,
      padding_invariance_pad_value: float = float('nan'),
      pad_constants: bool = False,
      pad_constants_ratio: int = 1,
      test_2x_step: bool = True,
      test_batching: bool = True,
      test_padding_invariance: bool = True,
      test_receptive_field: bool = True,
      test_receptive_field_relaxed: bool = False,
      **kwargs: Any,
  ) -> SeqT:
    """Verifies that a layer satisfies the contract."""

  # Concrete helper, called only from `specs/*_behaviors.py`.
  def assertConfigDefaults(  # pylint: disable=invalid-name
      self, config_cls: type[Any], expected_defaults: dict[str, Any], **kwargs
  ) -> None:
    """Helper to verify that a config class has the expected defaults."""
    config = config_cls(**kwargs)
    for field_name, expected_val in expected_defaults.items():
      actual_val = getattr(config, field_name)
      if hasattr(actual_val, 'data'):
        actual_val = actual_val.data
      if hasattr(expected_val, 'data'):
        expected_val = expected_val.data

      if isinstance(actual_val, (int, float, complex, np.ndarray)):
        np.testing.assert_equal(
            np.asarray(actual_val),
            np.asarray(expected_val),
            err_msg=(
                f'Default for {field_name} in {config_cls.__name__} does not'
                ' match!'
            ),
        )
      else:
        self.assertEqual(
            actual_val,
            expected_val,
            f'Default for {field_name} in {config_cls.__name__} does not'
            ' match!',
        )

  def _public_config_classes(
      self, *, include_non_layer_configs: bool = False
  ) -> list[type[Any]]:
    """Returns all public concrete Config classes loaded under `self.sl`.

    Scans the already-imported `self.sl` submodules (skipping tests, examples,
    and `test_utils`), including `Config` classes nested in layers.

    Args:
      include_non_layer_configs: When True, also include concrete dataclass
        classes named `Config` that do not subclass `SequenceLayerConfig`.
    """
    sl_module: Any = self.sl
    prefix = f'{sl_module.__name__}.'
    excluded = {f'{prefix}test_utils', f'{prefix}attention.test_utils'}
    modules = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith(prefix)
        and not name.endswith('_test')
        and not name.startswith(f'{prefix}examples')
        and name not in excluded
        and isinstance(module, types.ModuleType)
    ]
    configs: set[type[Any]] = set()
    for module in modules:
      pending = [
          cls
          for name, cls in vars(module).items()
          if inspect.isclass(cls)
          and cls.__module__ == module.__name__
          and not name.startswith('_')
      ]
      while pending:
        cls = pending.pop()
        if issubclass(
            cls, sl_module.SequenceLayerConfig
        ) and not inspect.isabstract(cls):
          configs.add(cls)
        elif (
            include_non_layer_configs
            and cls.__name__ == 'Config'
            and hasattr(cls, '__dataclass_fields__')
            and not inspect.isabstract(cls)
        ):
          configs.add(cls)
        pending.extend(
            nested
            for name, nested in vars(cls).items()
            if inspect.isclass(nested)
            and not name.startswith('_')
            and nested.__qualname__ == f'{cls.__qualname__}.{name}'
        )
    return sorted(configs, key=lambda c: f'{c.__module__}.{c.__qualname__}')

  def assertConfigCopyEqual(self, config: Any) -> None:  # pylint: disable=invalid-name
    """Asserts `config.copy()` equals `config`, treating matching NaNs equal."""
    copied = config.copy()
    if not _configs_equal(copied, config):
      self.assertEqual(copied, config)


def _configs_equal(a: Any, b: Any) -> bool:
  """Returns whether `a` and `b` are equal, treating matching NaNs as equal."""
  if isinstance(a, (float, np.floating)) and isinstance(
      b, (float, np.floating)
  ):
    return (math.isnan(a) and math.isnan(b)) or bool(a == b)
  if isinstance(a, (complex, np.complexfloating)) and isinstance(
      b, (complex, np.complexfloating)
  ):
    return _configs_equal(a.real, b.real) and _configs_equal(a.imag, b.imag)
  if (
      dataclasses.is_dataclass(a)
      and not isinstance(a, type)
      and type(a) is type(b)
  ):
    return all(
        _configs_equal(getattr(a, f.name), getattr(b, f.name))
        for f in dataclasses.fields(a)
        if f.compare
    )
  if isinstance(a, tuple) and type(a) is type(b):
    return len(a) == len(b) and all(
        _configs_equal(x, y) for x, y in zip(a, b, strict=True)
    )
  if isinstance(a, Mapping) and isinstance(b, Mapping):
    return a.keys() == b.keys() and all(_configs_equal(a[k], b[k]) for k in a)
  return bool(a == b)


class NonSteppableLayer[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A test layer that does not support stepping."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for NonSteppableLayer."""

    name: str | None = None


# ==============================================================================
# Shared test bases for `specs/*_behaviors.py`, intentionally omitted
# from ModuleSpec.
# ==============================================================================


class ModuleSpecTest(SequenceLayerTest):
  """Test that a backend-specific module implements the ModuleSpec protocol."""

  @abc.abstractmethod
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    """Returns a mapping of module to protocol to be verified."""

  def test_backend_specific_module_has_interface(self) -> None:
    pairs = self.module_spec_pairs(self.sl)
    for mod, protocol in pairs.items():
      self.assertIsInstance(mod, protocol)

  def test_module_spec_with_typeguard(self) -> None:
    pairs = self.module_spec_pairs(self.sl)
    sig = inspect.signature(typeguard.check_type)
    check_fn = getattr(typeguard, 'check_type')
    for mod, protocol in pairs.items():
      subject = _module_as_instance(mod) if inspect.ismodule(mod) else mod
      if 'argname' in sig.parameters:
        check_fn('mod', subject, protocol)
      else:
        check_fn(subject, protocol)  # pylint: disable=no-value-for-parameter


# ==============================================================================
# Protected helpers for downstream `<backend>.test_utils` implementations,
# intentionally omitted from ModuleSpec.
# ==============================================================================


def _mask_and_pad_to_max_length(
    a: types_spec.Sequence, b: types_spec.Sequence
) -> tuple[types_spec.Sequence, types_spec.Sequence]:
  """Masks invalid timesteps and pads both sequences to the same length.

  Backends call this in `SequenceLayerTest.assertSequences*` so that only
  values in valid timesteps are compared.

  Args:
    a: The first sequence.
    b: The second sequence.

  Returns:
    `(a, b)` with invalid timesteps zeroed and the shorter sequence padded at
    the end with invalid timesteps to the length of the longer one.
  """
  a = a.mask_invalid()
  b = b.mask_invalid()
  a_time = a.values.shape[1]
  b_time = b.values.shape[1]
  max_time = max(a_time, b_time)
  a = a.pad_time(0, max_time - a_time, valid=False)
  b = b.pad_time(0, max_time - b_time, valid=False)
  return a, b


def _shear_2d(x: np.ndarray) -> np.ndarray:
  """Shears a 2D NumPy array to produce a diagonal padding effect.

  Example:
  x:
  [[1, 2, 3],
   [4, 5, 6],
   [7, 8, 9]]

  output:
  [[0, 0, 1, 2, 3],
   [0, 4, 5, 6, 0],
   [7, 8, 9, 0, 0]]

  Args:
    x: The input 2D NumPy array of shape `(r, c)`.

  Returns:
    A 2D NumPy array of shape `(r, max(0, c + r - 1))`.
  """
  arr = np.asarray(x)
  r, c = arr.shape
  if r == 0 or c == 0:
    return np.zeros((r, max(0, c + r - 1)), dtype=arr.dtype)
  arr = arr[:, ::-1]
  arr = np.pad(arr, [[0, 0], [0, r]], constant_values=0)
  arr = arr.reshape(-1)[:-r]
  arr = arr.reshape([r, c + r - 1])
  return arr[:, ::-1]


def _random_sequence_arrays(
    *dims: int,
    dtype: Any = np.float32,
    random_mask: bool = False,
    random_lengths: bool | None = None,
    low: int | None = 0,
    high: int | None = 10,
    low_length: int = 0,
    high_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Generates the NumPy values and mask of a random Sequence.

  Backends implement `SequenceLayerTest.random_sequence` by wrapping these
  arrays in their Sequence type and masking invalid timesteps, so every backend
  draws the same values and mask for the same NumPy seed.

  Unless `random_mask` is set, each batch item gets a random length in
  `[low_length, high_length)` (by default `[0, dims[1]]`), from which the mask
  is computed.

  Args:
    *dims: The dimensions of the sequence.
    dtype: The NumPy-compatible dtype of the values.
    random_mask: Whether to generate a random, non-contiguous mask.
    random_lengths: Whether to generate random lengths (i.e. a random,
      contiguous mask).
    low: For integer dtypes, the minimum value to generate.
    high: For integer dtypes, one above the maximum value to generate.
    low_length: For random_lengths, the minimum length to generate.
    high_length: For random lengths, one above the maximum length to generate.

  Returns:
    A `(values, mask)` tuple of NumPy arrays with shapes `dims` and `dims[:2]`.
    Values at invalid timesteps are not zeroed.
  """
  # If random_mask is disabled, default to random_lengths.
  if random_lengths is None:
    random_lengths = not random_mask
  if random_mask and random_lengths:
    raise ValueError('Must not specify random_mask and random_lengths.')
  if len(dims) < 2:
    raise ValueError(
        f'random_sequence expects at least 2 dimensions, got: {dims}'
    )

  is_complex = dtype in (np.complex64, np.complex128)
  is_integer = np.issubdtype(dtype, np.integer)

  if is_complex:
    np_values = np.random.normal(size=dims) + 1j * np.random.normal(size=dims)
  elif is_integer:
    np_values = np.random.randint(low, high, size=dims)  # pyrefly: ignore[no-matching-overload]
  else:
    np_values = np.random.normal(size=dims)

  batch_size, time = dims[0], dims[1]
  values = np_values.astype(dtype)
  if random_mask:
    mask = np.random.uniform(size=(batch_size, time)) > 0.5
  else:
    if time > 0:
      if random_lengths:
        if high_length is None:
          high_length = time + 1
        lengths = np.random.randint(
            low_length, high_length, size=[batch_size]
        ).astype(np.int32)
      else:
        lengths = np.full([batch_size], time).astype(np.int32)
    else:
      lengths = np.full([batch_size], 0).astype(np.int32)

    mask = np.arange(time)[np.newaxis, :] < lengths[:, np.newaxis]
  return values, mask


# ==============================================================================
# Specification for `<backend>.test_utils`.
# ==============================================================================


@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for sequence_layers.<backend>.test_utils."""

  def standard_dtype_configs(
      self,
      param: bool | None = None,
      input: bool | None = None,  # pylint: disable=redefined-builtin
      compute: bool | None = None,
      param_dtype: str = 'param_dtype',
      input_dtype: str = 'input_dtype',
      compute_dtype: str = 'compute_dtype',
      expected: bool = False,
      expected_dtype: str = 'expected_dtype',
      include_default: bool = True,
      named: bool = False,
  ) -> list[dict[str, Any]]:
    """Returns a list of standard dtype configurations."""

  def random_sequence(
      self,
      *dims: int,
      dtype: Any = None,
      random_mask: bool = False,
      random_lengths: bool | None = None,
      low: int | None = 0,
      high: int | None = 10,
      low_length: int = 0,
      high_length: int | None = None,
  ) -> types_spec.Sequence[Any, Any]:
    """Generates a random sequence."""

  def zip_longest(
      self,
      targets: Iterable[Iterable[Any]],
      sources: Iterable[Any],
  ) -> list[Any]:
    """Zips targets and sources."""

  def named_product(
      self,
      first: Iterable[Any],
      second: Iterable[Any],
  ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Creates a named product."""

  def pad_batch_axis_with_garbage(self, tree: Any) -> Any:
    """Pads the batch dimension of all sequences and arrays in `tree`."""

  def strip_batch_axis_of_garbage(self, tree: Any) -> Any:
    """Strips garbage values from the batch dimension of all arrays in `tree`."""

  @property
  def SequenceLayerTest(self) -> type[Any]:  # pylint: disable=invalid-name,missing-function-docstring
    ...

  @property
  def NonSteppableLayer(self) -> type[NonSteppableLayer[Any, Any]]:  # pylint: disable=invalid-name,missing-function-docstring
    ...


__all__ = [
    *(k for k in ModuleSpec.__dict__ if not k.startswith('_')),
    'ModuleSpec',
]
