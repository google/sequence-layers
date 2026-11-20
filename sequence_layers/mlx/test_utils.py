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
"""Test utilities for MLX sequence layers."""

import dataclasses
import sys
from typing import Any, Callable, Iterable, Mapping, cast, override
from typing import Sequence as TypingSequence
from typing import TypeVar

from absl.testing import absltest
import mlx.core as mx
import mlx.utils
import numpy as np
from sequence_layers import specs
import sequence_layers.mlx as sl
from sequence_layers.mlx import backend
from sequence_layers.mlx._src import types
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import test_utils as spec

Sequence = types.Sequence
MaskedSequence = types.MaskedSequence
ShapeDType = types.ShapeDType

_T = TypeVar('_T')
_TestFnT = Callable[..., None]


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
) -> list[dict[str, types.DType | None | str]]:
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

  Returns:
    A list of known configs mapping each class of dtype parameter to a dtype.
    Each config is ordered `(param, input, compute)`, for use in unlabelled
    parameter tuples. If `named=True`, `testcase_name` is included with an
    abbreviated name for the dtype combination.
  """
  return spec.standard_dtype_configs(
      param=param,
      input=input,
      compute=compute,
      param_dtype=param_dtype,
      input_dtype=input_dtype,
      compute_dtype=compute_dtype,
      expected=expected,
      expected_dtype=expected_dtype,
      include_default=include_default,
      named=named,
      xp=backend.xp,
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
  return spec.zip_longest(targets, sources)


_NP_TO_MX_DTYPE = {
    np.float32: mx.float32,
    np.float16: mx.float16,
    np.int64: mx.int64,
    np.int32: mx.int32,
    np.int16: mx.int16,
    np.int8: mx.int8,
    np.uint32: mx.uint32,
    np.uint16: mx.uint16,
    np.uint8: mx.uint8,
    np.bool_: mx.bool_,
    np.complex64: mx.complex64,
}
_MX_TO_NP_DTYPE = {v: k for k, v in _NP_TO_MX_DTYPE.items()}


def _np_and_mx_dtype(dtype: Any) -> tuple[Any, mx.Dtype]:
  """Returns the NumPy dtype to draw random values in and the MLX dtype to use.

  bfloat16 has no NumPy equivalent, so its values are drawn as float32.

  Args:
    dtype: An MLX or NumPy dtype, or None for float32.
  """
  if dtype is None:
    return np.float32, mx.float32
  if isinstance(dtype, mx.Dtype):
    if dtype == mx.bfloat16:
      return np.float32, mx.bfloat16
    return _MX_TO_NP_DTYPE[dtype], dtype
  np_type = np.dtype(dtype).type
  return np_type, _NP_TO_MX_DTYPE[np_type]


def random_sequence(
    *dims: int | TypingSequence[int],
    dtype=None,
    random_mask: bool = False,
    random_lengths: bool | None = None,
    low: int | None = 0,
    high: int | None = 10,
    low_length: int = 0,
    high_length: int | None = None,
) -> types.Sequence:
  """Generates a random MLX Sequence; see `spec._random_sequence_arrays`."""
  # Tuple or list dims are flattened: (2, 3, (4,)) is the same as (2, 3, 4).
  flat_dims: list[int] = []
  for d in dims:
    if isinstance(d, TypingSequence):
      flat_dims.extend(d)
    else:
      flat_dims.append(d)
  np_dtype, mx_dtype = _np_and_mx_dtype(dtype)
  values, mask = spec._random_sequence_arrays(  # pylint: disable=protected-access
      *flat_dims,
      dtype=np_dtype,
      random_mask=random_mask,
      random_lengths=random_lengths,
      low=low,
      high=high,
      low_length=low_length,
      high_length=high_length,
  )
  mx_values = mx.array(values)
  if mx_values.dtype != mx_dtype:
    mx_values = mx_values.astype(mx_dtype)
  return types.Sequence(mx_values, mx.array(mask)).mask_invalid()


def _step_by_step(
    layer: types.SequenceLayer,
    x: types.Sequence,
    *,
    block_size: int = 1,
    constants=None,
    stream_constants=None,
    stream_constants_list: list[Any] | None = None,
) -> tuple[types.Sequence, Any]:
  """Applies step-by-step processing to the sequence using MLX step functions."""
  batch, time = x.shape[:2]
  remainder = time % block_size
  if remainder != 0:
    x = x.pad_time(0, block_size - remainder, valid=False)
    time = x.shape[1]

  input_spec = types.ShapeDType(x.channel_shape, x.dtype)

  # Handle JAX-style stream_constants (dict of sequences or bool)
  if isinstance(stream_constants, bool) and stream_constants:
    stream_source = constants
  elif isinstance(stream_constants, dict):
    stream_source = stream_constants
  else:
    stream_source = None

  if stream_source and stream_constants_list is None:
    padded_stream_source = {}
    for name, seq in stream_source.items():
      if isinstance(seq, types.Sequence):
        pad_back = max(0, time - seq.shape[1])
        padded_stream_source[name] = seq.pad_time(0, pad_back, valid=False)
      else:
        padded_stream_source[name] = seq
    stream_source = padded_stream_source

    stream_constants_list = []
    for t in range(0, time, block_size):
      step_dict = {}
      for name, seq in stream_source.items():
        if isinstance(seq, types.Sequence):
          step_dict[name] = seq[:, t : t + block_size]
      stream_constants_list.append(step_dict)

  init_constants = dict(constants) if constants else {}
  if isinstance(stream_constants, dict):
    init_constants.update(stream_constants)

  state = layer.get_initial_state(
      batch, input_spec, constants=init_constants or None, training=False
  )
  out_spec = layer.get_output_spec(input_spec, constants=init_constants or None)

  output_blocks: list[types.Sequence] = [
      types.MaskedSequence(
          mx.zeros((batch, 0, *out_spec.shape), out_spec.dtype),
          mx.zeros((batch, 0), mx.bool_),
      )
  ]

  for t in range(0, time, block_size):
    x_block = x[:, t : t + block_size]

    step_constants = dict(constants) if constants else {}
    if stream_constants_list:
      step_idx = t // block_size
      if step_idx < len(stream_constants_list):
        step_constants.update(stream_constants_list[step_idx])

    y_block, state = layer.step(
        x_block, state, constants=step_constants or None, training=False
    )
    output_blocks.append(y_block)

  return types.Sequence.concatenate_sequences(output_blocks), state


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
  return spec.named_product(first, second)


def _to_numpy(v: Any) -> np.ndarray:
  """Converts `v` to NumPy, evaluating MLX arrays and upcasting bfloat16."""
  if isinstance(v, mx.array):
    mx.eval(v)
    if v.dtype == mx.bfloat16:
      v = v.astype(mx.float32)
    return np.array(v)
  return np.asarray(v)


class SequenceLayerTest(
    spec.SequenceLayerTest[types.SequenceLayer, types.Sequence, types.Constants]
):
  """Base class for MLX SequenceLayer tests."""

  @property
  @override
  def sl(self) -> specs.ModuleSpec:
    """Returns the MLX sequence_layers module."""
    return sl

  @property
  @override
  def test_utils(self) -> spec.ModuleSpec:
    """Returns the MLX test_utils module."""
    return cast(spec.ModuleSpec, sys.modules[__name__])

  @property
  @override
  def xp(self) -> backend_spec.xp:
    """Returns the normalized MLX array namespace."""
    return backend.xp

  @property
  @override
  def nn(self) -> backend_spec.nn:
    """Returns the normalized MLX nn namespace."""
    return backend.nn

  @override
  def random_key(self, seed: int) -> mx.array:
    return mx.random.key(seed)

  @override
  def setUp(self):
    super().setUp()
    # To avoid flakes, fix random seeds.
    # MLX doesn't have a global seed, but we can set numpy seed.
    np.random.seed(123456789)

  @override
  def get_variables(self, layer: types.SequenceLayer) -> Mapping[str, Any]:
    return layer.parameters()

  @override
  def init_layer[SubLayerT: types.SequenceLayer](
      self,
      layer: SubLayerT,
      x: types.Sequence,
      bind_only: bool = False,
      constants: types.Constants | None = None,
  ) -> SubLayerT:
    if not bind_only:
      _ = layer.layer(x, training=False, constants=constants)
    return layer

  @override
  def random_sequence(
      self,
      *dims: int,
      dtype=None,
      random_mask: bool = False,
      random_lengths: bool | None = None,
      low: int | None = 0,
      high: int | None = 10,
      low_length: int = 0,
      high_length: int | None = None,
  ) -> types.Sequence:
    return random_sequence(
        *dims,
        dtype=dtype,
        random_mask=random_mask,
        random_lengths=random_lengths,
        low=low,
        high=high,
        low_length=low_length,
        high_length=high_length,
    )

  @override
  def assertAllEqual(self, a, b):  # pylint: disable=invalid-name
    """Asserts that two arrays are exactly equal."""
    np.testing.assert_array_equal(_to_numpy(a), _to_numpy(b))

  @override
  def assertAllClose(self, a, b, atol: float = 1e-6, rtol: float = 1e-6):  # pylint: disable=invalid-name
    """Asserts that two arrays are close, loosening tolerances for f16/bf16."""
    if isinstance(a, mx.array):
      if a.dtype == mx.float16:
        atol = max(atol, 2e-3)
        rtol = max(rtol, 2e-3)
      elif a.dtype == mx.bfloat16:
        atol = max(atol, 1e-2)
        rtol = max(rtol, 1e-2)
    np.testing.assert_allclose(_to_numpy(a), _to_numpy(b), atol=atol, rtol=rtol)

  @override
  def assertNotAllEqual(self, a, b):  # pylint: disable=invalid-name
    """Asserts that two arrays do not have equal values."""
    try:
      self.assertAllEqual(a, b)
    except AssertionError:
      return
    raise AssertionError(
        'The two values are equal at all elements. %s %s' % (a, b)
    )

  @override
  def assertNotAllClose(self, a, b, atol: float = 1e-6, rtol: float = 1e-6):  # pylint: disable=invalid-name
    """Asserts that two arrays do not have close values."""
    try:
      self.assertAllClose(a, b, atol=atol, rtol=rtol)
    except AssertionError:
      return
    raise AssertionError(
        'The two values are close at all elements. %s %s' % (a, b)
    )

  @override
  def assertSequencesEqual(self, a: types.Sequence, b: types.Sequence):  # pylint: disable=invalid-name
    """After padding, checks sequence values are equal and masks are equal."""
    x, y = spec._mask_and_pad_to_max_length(a, b)  # pylint: disable=protected-access
    self.assertAllEqual(x.values, y.values)
    self.assertAllEqual(x.mask, y.mask)

  @override
  def assertSequencesNotEqual(self, a: types.Sequence, b: types.Sequence):  # pylint: disable=invalid-name
    """After padding, checks sequence values aren't equal, masks are equal."""
    x, y = spec._mask_and_pad_to_max_length(a, b)  # pylint: disable=protected-access
    self.assertNotAllEqual(x.values, y.values)
    self.assertAllEqual(x.mask, y.mask)

  @override
  def assertSequencesClose(  # pylint: disable=invalid-name
      self,
      a: types.Sequence,
      b: types.Sequence,
      atol: float = 1e-6,
      rtol: float = 1e-6,
  ):
    """After padding, checks sequence values are close and masks are equal."""
    x, y = spec._mask_and_pad_to_max_length(a, b)  # pylint: disable=protected-access
    self.assertAllClose(x.values, y.values, atol=atol, rtol=rtol)
    self.assertAllEqual(x.mask, y.mask)

  @override
  def assertSequencesNotClose(  # pylint: disable=invalid-name
      self,
      a: types.Sequence,
      b: types.Sequence,
      atol: float = 1e-6,
      rtol: float = 1e-6,
  ):
    """After padding, checks sequence values aren't close, masks are equal."""
    x, y = spec._mask_and_pad_to_max_length(a, b)  # pylint: disable=protected-access
    self.assertNotAllClose(x.values, y.values, atol=atol, rtol=rtol)
    self.assertAllEqual(x.mask, y.mask)

  @override
  def verify_contract(
      self,
      l: types.SequenceLayer,
      x: types.Sequence | tuple[int, ...],
      *,
      training: bool = False,
      constants: types.Constants | None = None,
      stream_constants: bool = False,
      stream_constants_list: list[types.Constants] | None = None,
      atol: float = 1e-5,
      rtol: float = 1e-5,
      **kwargs,
  ) -> types.Sequence:
    if isinstance(x, tuple):
      x = self.random_sequence(2, 5, *x)

    if hasattr(x, 'channel_shape'):
      input_shape = x.channel_shape
    elif hasattr(x, 'shape'):
      input_shape = x.shape[2:]
    else:
      raise ValueError(f'Cannot determine input shape from {x}')
    dtype = x.dtype if hasattr(x, 'dtype') else self.xp.float32

    y_layer = l.layer(x, training=training, constants=constants)

    expected_shape = l.get_output_shape(input_shape, constants=constants)
    self.assertEqual(y_layer.channel_shape, expected_shape)

    expected_dtype = l.get_output_dtype(dtype, constants=constants)
    self.assertEqual(y_layer.dtype, expected_dtype)

    if not l.supports_step or not kwargs.get('test_step', True):
      return y_layer

    block_size = l.block_size
    x_padded = x.pad_time(0, l.input_latency, valid=False)
    y_step, _ = _step_by_step(
        l,
        x_padded,
        block_size=block_size,
        constants=constants,
        stream_constants=stream_constants,
        stream_constants_list=stream_constants_list,
    )
    y_step = y_step[:, l.output_latency :]

    self.assertSequencesClose(y_layer, y_step, atol=atol, rtol=rtol)

    # layer() ran first above, so a layer that allocates parameters in layer()
    # but not in step() (or with different shapes/dtypes) would pass. Step one
    # block of a fresh layer and check it allocates the same parameter shapes
    # and dtypes.
    config = getattr(l, 'config', None)
    if config is not None and x_padded.values.shape[1] > 0:
      fresh = config.make()
      _step_by_step(
          fresh,
          x_padded[:, :block_size],
          block_size=block_size,
          constants=constants,
          stream_constants=stream_constants,
          stream_constants_list=(stream_constants_list or [])[:1] or None,
      )
      self.assertEqual(
          mlx.utils.tree_map(lambda a: (a.shape, a.dtype), fresh.parameters()),
          mlx.utils.tree_map(lambda a: (a.shape, a.dtype), l.parameters()),
      )

    return y_layer


# pylint: disable=abstract-method
# pylint: disable=abstract-class-instantiated
class NonSteppableLayer(types.PreservesType, types.StatelessPointwise):
  """A test layer that does not support stepping."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for NonSteppableLayer."""

    name: str | None = None

    @override
    def make(self) -> 'NonSteppableLayer':
      return NonSteppableLayer(self, name=self.name)

  def __init__(self, config: Config, *, name: str | None = None):
    super().__init__()
    self.config = config
    del name

  @property
  @override
  def supports_step(self):
    return False

  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    del constants
    return x


main = absltest.main
