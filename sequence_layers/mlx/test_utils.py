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
import functools
import logging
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


def _state_tree_spec(tree: Any) -> Any:
  """Returns a nested `(type, shape, dtype)` specification of `tree`."""
  if isinstance(tree, types.Sequence):
    return (
        type(tree),
        _state_tree_spec(tree.values),
        _state_tree_spec(tree.mask),
    )
  if isinstance(tree, (mx.array, np.ndarray)):
    return (type(tree), tuple(tree.shape), tree.dtype)
  if isinstance(tree, tuple):
    if hasattr(tree, '_fields'):
      return (type(tree), tuple(_state_tree_spec(v) for v in tree))
    return (tuple, tuple(_state_tree_spec(v) for v in tree))
  if isinstance(tree, list):
    return (list, [_state_tree_spec(v) for v in tree])
  if isinstance(tree, Mapping):
    return (type(tree), {k: _state_tree_spec(v) for k, v in tree.items()})
  if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
    return (
        type(tree),
        tuple(
            (f.name, _state_tree_spec(getattr(tree, f.name)))
            for f in dataclasses.fields(tree)
        ),
    )
  if tree is None:
    return None
  return (type(tree),)


def _step_by_step(
    layer: types.SequenceLayer,
    x: types.Sequence,
    *,
    block_size: int = 1,
    training: bool = False,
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
        else:
          step_dict[name] = seq
      stream_constants_list.append(step_dict)

  init_constants = dict(constants) if constants else {}
  if isinstance(stream_constants, dict):
    init_constants.update(stream_constants)

  state = layer.get_initial_state(
      batch, input_spec, constants=init_constants or None, training=training
  )
  initial_state_spec = _state_tree_spec(state)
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
        x_block, state, constants=step_constants or None, training=training
    )
    new_state_spec = _state_tree_spec(state)
    if new_state_spec != initial_state_spec:
      raise AssertionError(
          'State structure, shape, or dtype changed across step(): '
          f'got {new_state_spec}, expected {initial_state_spec}.'
      )
    output_blocks.append(y_block)

  return types.Sequence.concatenate_sequences(output_blocks), state


def _coerce_pad_value(
    dtype: mx.Dtype, pad_value: complex
) -> complex | bool | int | float:
  """Coerces `pad_value` to a Python scalar preserving `dtype` in `mx.full`."""
  is_nan = bool(np.isnan(pad_value).any())
  if dtype == mx.bool_:
    return False if is_nan else bool(pad_value)
  if mx.issubdtype(dtype, mx.integer):
    return 0 if is_nan else int(np.real(pad_value))
  if mx.issubdtype(dtype, mx.complexfloating):
    return complex(pad_value)
  return float(np.real(pad_value))


def pad_batch_axis_with_garbage(tree: Any) -> Any:
  """Pads the batch dimension of all sequences and arrays in `tree`."""

  def _pad_array(arr: Any) -> Any:
    paddings = [(1, 1)] + [(0, 0)] * (arr.ndim - 1)
    mod: Any = mx if isinstance(arr, mx.array) else np
    if mod.issubdtype(arr.dtype, mod.inexact):
      val = float('nan')
    else:
      # Unlike XLA gather, mx.take does not clamp out-of-bounds indices on CPU,
      # so integer and boolean batch padding use 0 / False instead of iinfo.max.
      val = False if arr.dtype == mod.bool_ else 0
    pad_val = mx.array(val, dtype=arr.dtype) if mod is mx else val
    return mod.pad(arr, paddings, constant_values=pad_val)

  def _pad_leaf(leaf: Any) -> Any:
    if isinstance(leaf, types.Sequence):
      return type(leaf)(
          _pad_array(leaf.values),
          mx.pad(leaf.mask, [(1, 1), (0, 0)], constant_values=True),
      )
    if isinstance(leaf, (mx.array, np.ndarray)) and leaf.ndim >= 1:
      return _pad_array(leaf)
    return leaf

  return mlx.utils.tree_map(_pad_leaf, tree)


def strip_batch_axis_of_garbage(tree: Any) -> Any:
  """Strips garbage values from the batch dimension of all arrays in `tree`."""

  def _strip_leaf(leaf: Any) -> Any:
    if isinstance(leaf, types.Sequence):
      return leaf[1:-1]
    if isinstance(leaf, (mx.array, np.ndarray)) and leaf.ndim >= 1:
      return leaf[1:-1]
    return leaf

  return mlx.utils.tree_map(_strip_leaf, tree)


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


def _clone_params(params: Any) -> Any:
  """Copies a parameter tree with fresh `mx.array` handles.

  Slice assignment (`arr[i] = v`) mutates an `mx.array` wrapper in place, so
  cloning leaves via `mx.array(a)` isolates saved snapshots from in-place edits
  as well as module attribute rebinding.

  Args:
    params: Nested parameter tree from `Module.parameters()` or
      `Module.trainable_parameters()`.

  Returns:
    A matching tree whose `mx.array` leaves are independent copies.
  """
  return mlx.utils.tree_map(
      lambda a: mx.array(a) if isinstance(a, mx.array) else a, params
  )


def _to_numpy(v: Any) -> np.ndarray:
  """Converts `v` to NumPy, evaluating MLX arrays and upcasting bfloat16."""
  if isinstance(v, mx.array):
    mx.eval(v)
    if v.dtype == mx.bfloat16:
      v = v.astype(mx.float32)
    return np.array(v)
  return np.asarray(v)


def _prep_input_for_receptive_field(
    l: types.SequenceLayer,
    x: types.Sequence,
    constants: types.Constants | None,
    pad_constants: bool,
    pad_constants_ratio: int,
) -> tuple[types.Sequence, types.Constants | None]:
  """Pads the input to twice the layer's finite receptive field."""
  values = x.values
  mask = mx.ones_like(x.mask)
  x_len = values.shape[1]
  if l.receptive_field is not None:
    start, end = l.receptive_field
    if start == -np.inf and end == np.inf:
      rf_len = 1
    elif start == -np.inf:
      rf_len = int(abs(end)) + 1
    elif end == np.inf:
      rf_len = int(abs(start)) + 1
    else:
      rf_len = int(end - start) + 1
    assert rf_len > 0
    required_len = rf_len * 2
  else:
    required_len = x_len
  if x_len < required_len:
    pad_amount = required_len - x_len
    pad_shape = (values.shape[0], pad_amount) + values.shape[2:]
    if mx.issubdtype(values.dtype, mx.complexfloating):
      pad_np = np.random.normal(size=pad_shape) + 1j * np.random.normal(
          size=pad_shape
      )
      pad_vals = mx.array(pad_np.astype(np.complex64)).astype(values.dtype)
    else:
      pad_vals = mx.array(
          np.random.normal(size=pad_shape).astype(np.float32)
      ).astype(values.dtype)
    values = mx.concatenate([pad_vals, values], axis=1)
    mask = mx.ones((values.shape[0], x_len + pad_amount), dtype=mx.bool_)
    if constants is not None and pad_constants:
      constant_pad_amount = pad_amount * pad_constants_ratio
      padded_constants: types.Constants = {}
      for k, v in constants.items():
        if isinstance(v, types.Sequence):
          v = v.pad_time(0, constant_pad_amount, valid=False)
          # Mark all as valid to avoid blocking grads in receptive field
          # calculations.
          v = types.Sequence(v.values, mx.ones_like(v.mask))
        padded_constants[k] = v
      constants = padded_constants
  return types.Sequence(values, mask), constants


def _jacrev(fn: Callable[[mx.array], mx.array], x: mx.array) -> np.ndarray:
  """Computes reverse-mode Jacobian `[By, Ty, Bx, Tx, *I]` of `[By, Ty]` `fn`."""
  y0 = fn(x)
  mx.eval(y0)
  by, ty = y0.shape
  if by * ty == 0 or x.size == 0:
    return np.zeros((by, ty, *x.shape), dtype=np.float32)
  eye = mx.eye(by * ty, dtype=y0.dtype).reshape(by * ty, by, ty)
  try:
    grads = mx.vmap(lambda cot: mx.vjp(fn, [x], [cot])[1][0])(eye)
    mx.eval(grads)
  except (NotImplementedError, ValueError, RuntimeError):
    grads = mx.stack(
        [mx.vjp(fn, [x], [eye[i]])[1][0] for i in range(by * ty)], axis=0
    )
    mx.eval(grads)
  return _to_numpy(grads.reshape(by, ty, *x.shape))


def _has_nonzero_finite_grad(grads: np.ndarray) -> np.ndarray:
  """Returns boolean mask of finite non-zero entries in `grads`."""
  return np.isfinite(grads) & (grads != 0)


def _gradient_receptive_field(
    l: types.SequenceLayer,
    layer_fn: Callable[
        [types.SequenceLayer, types.Sequence, types.Constants | None],
        types.Sequence,
    ],
    x: types.Sequence,
    constants: types.Constants | None = None,
) -> types.ReceptiveField:
  """Computes the gradient receptive field of a layer."""

  def fn(
      x_part: mx.array,
      *,
      x_fn: Callable[[mx.array], types.Sequence],
      y_fn: Callable[[mx.array], mx.array],
  ) -> mx.array:
    y = y_fn(layer_fn(l, x_fn(x_part), constants).mask_invalid().values)
    # Match JAX's d/dy jnp.abs(y) = +1 at y == 0 (mx.abs has derivative 0 at 0).
    y_abs = mx.where(y >= 0, y, -y)
    if y_abs.ndim > 2:
      return mx.sum(y_abs, axis=tuple(range(2, y_abs.ndim)))
    return y_abs

  x_dtype = x.values.dtype
  y_dtype = l.get_output_dtype(x_dtype, constants=constants)
  x_is_complex = mx.issubdtype(x_dtype, mx.complexfloating)
  y_is_complex = mx.issubdtype(y_dtype, mx.complexfloating)
  if not (
      (x_is_complex or mx.issubdtype(x_dtype, mx.floating))
      and (y_is_complex or mx.issubdtype(y_dtype, mx.floating))
  ):
    raise ValueError(f'Unsupported dtypes: {x_dtype=}, {y_dtype=}.')

  if x_is_complex:
    x_parts = [
        (
            mx.real(x.values),
            lambda x_: types.Sequence(x_ + 1j * mx.imag(x.values), x.mask),
        ),
        (
            mx.imag(x.values),
            lambda x_: types.Sequence(mx.real(x.values) + 1j * x_, x.mask),
        ),
    ]
  else:
    x_parts = [(x.values, lambda x_: types.Sequence(x_, x.mask))]
  y_fns = (mx.real, mx.imag) if y_is_complex else (mx.real,)

  has_grad = None
  for x_val, x_fn in x_parts:
    for y_fn in y_fns:
      part = _has_nonzero_finite_grad(
          _jacrev(functools.partial(fn, x_fn=x_fn, y_fn=y_fn), x_val)
      )
      has_grad = part if has_grad is None else (has_grad | part)
  assert has_grad is not None

  # From [By, Ty, Bx, Tx, *I] reduce over batch and channel axes to [Ty, Tx].
  y_batch_channel_axes = (0,)
  x_batch_channel_axes = (2,) + tuple(range(4, 4 + x.ndim - 2))
  has_grad = has_grad.any(axis=x_batch_channel_axes + y_batch_channel_axes)
  ty, tx = has_grad.shape
  if ty == 0 or tx == 0:
    return None

  if l.output_ratio.denominator != 1:
    zeros = np.zeros(
        (ty, l.output_ratio.denominator - 1, tx), dtype=has_grad.dtype
    )
    has_grad = np.concatenate([has_grad[:, None, :], zeros], axis=1)
    has_grad = has_grad.reshape(-1, tx)
  if l.output_ratio.numerator != 1:
    n = l.output_ratio.numerator
    if has_grad.shape[0] % n != 0:
      pad_width = ((0, n - has_grad.shape[0] % n), (0, 0))
      has_grad = np.pad(has_grad, pad_width)
    has_grad = np.reshape(has_grad, [-1, n, tx]).any(axis=1)

  has_grad_sheared = spec._shear_2d(has_grad)  # pylint: disable=protected-access
  has_grad_sheared_any = has_grad_sheared.any(axis=0)
  shift = -has_grad.shape[0] + 1
  receptive_field_indices = np.where(has_grad_sheared_any)[0] + shift
  if receptive_field_indices.shape[0] == 0:
    return None
  return int(receptive_field_indices[0]), int(receptive_field_indices[-1])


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
  def verify_masked(self, x: types.Sequence) -> None:
    """Asserts all invalid timesteps in `x` have values masked to zero."""
    # Manually mask even if x is a MaskedSequence.
    expected = types.Sequence(x.values, x.mask).mask_invalid()
    self.assertAllEqual(x.values, expected.values)

  def _verify_receptive_field(
      self,
      receptive_field: types.ReceptiveField,
      expected_receptive_field: types.ReceptiveField,
      *,
      relaxed: bool,
  ) -> None:
    """Checks `expected_receptive_field` against declared `receptive_field`."""
    if receptive_field is None:
      self.assertIsNone(expected_receptive_field)
      return
    self.assertIsNotNone(expected_receptive_field)
    assert expected_receptive_field is not None
    start, end = receptive_field
    exp_start, exp_end = expected_receptive_field
    if not relaxed and start != -np.inf and end != np.inf:
      self.assertEqual(receptive_field, expected_receptive_field)
      return
    if start != -np.inf:
      (self.assertLessEqual if relaxed else self.assertEqual)(start, exp_start)
    if end != np.inf:
      (self.assertGreaterEqual if relaxed else self.assertEqual)(end, exp_end)

  @override
  def verify_contract(
      self,
      l: types.SequenceLayer,
      x: types.Sequence | tuple[int, ...],
      *,
      training: bool = False,
      constants: types.Constants | None = None,
      stream_constants: bool | types.Constants = False,
      stream_constants_list: list[types.Constants] | None = None,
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
  ) -> types.Sequence:
    """Verifies that `l` obeys the SequenceLayer contract on `x`."""
    if isinstance(x, tuple):
      x = self.random_sequence(2, 5, *x)

    config = getattr(l, 'config', None)
    if isinstance(config, types.SequenceLayerConfig):
      self.assertConfigCopyEqual(config)

    if grad_rtol is None:
      grad_rtol = rtol
    if grad_atol is None:
      grad_atol = atol
    if stream_constants_list is not None and not stream_constants:
      raise ValueError(
          'stream_constants must be True when stream_constants_list is'
          ' provided.'
      )

    self.verify_masked(x)

    def layer_fn(
        layer: types.SequenceLayer,
        seq: types.Sequence,
        consts: types.Constants | None,
    ) -> types.Sequence:
      return layer.layer(
          seq, training=training, constants=consts
      ).mask_invalid()

    y_layer = layer_fn(l, x, constants)

    expected_shape = l.get_output_shape(x.channel_shape, constants=constants)
    self.assertEqual(y_layer.channel_shape, expected_shape)

    expected_dtype = l.get_output_dtype(x.dtype, constants=constants)
    self.assertEqual(y_layer.dtype, expected_dtype)

    if x.values.size and not y_layer.values.size:
      raise ValueError(
          f'Layer output is empty, probably unintended: {y_layer=}.'
      )

    pad_amount = 4 * l.block_size

    def _pad(seq: types.Sequence, pad_back: int) -> types.Sequence:
      pad_val = _coerce_pad_value(seq.dtype, padding_invariance_pad_value)
      return seq.pad_time(0, pad_back, valid=False).mask_invalid(pad_val)

    def _invalidate(seq: types.Sequence) -> types.Sequence:
      pad_val = _coerce_pad_value(seq.dtype, padding_invariance_pad_value)
      return types.Sequence(seq.values, mx.zeros_like(seq.mask)).mask_invalid(
          pad_val
      )

    def _pad_constants(consts: types.Constants) -> types.Constants:
      return {
          k: (
              _pad(v, pad_amount * pad_constants_ratio)
              if isinstance(v, types.Sequence)
              else v
          )
          for k, v in consts.items()
      }

    x_pad_inv = x
    constants_padded = constants
    stream_constants_padded = stream_constants
    stream_constants_padded_list = stream_constants_list
    if test_padding_invariance:
      x_pad_inv = _pad(x, pad_amount)
      if pad_constants and constants is not None:
        constants_padded = _pad_constants(constants)
      if pad_constants and isinstance(stream_constants, dict):
        stream_constants_padded = _pad_constants(stream_constants)
      if pad_constants and stream_constants_list:
        padded_step_constants = mlx.utils.tree_map(
            lambda v: _invalidate(v) if isinstance(v, types.Sequence) else v,
            stream_constants_list[-1],
        )
        stream_constants_padded_list = list(stream_constants_list) + [
            padded_step_constants
        ] * (pad_amount // l.block_size)
      y_layer_padded = layer_fn(l, x_pad_inv, constants_padded)
      self.assertSequencesClose(y_layer, y_layer_padded, atol=atol, rtol=rtol)

    x_batch = None
    constants_batch = None
    stream_constants_batch = stream_constants
    stream_constants_list_batch = None
    if test_batching:
      x_batch, constants_batch, stream_constants_list_batch = (
          pad_batch_axis_with_garbage((x, constants, stream_constants_list))
      )
      if isinstance(stream_constants, dict):
        stream_constants_batch = pad_batch_axis_with_garbage(stream_constants)
      y_layer_batch = layer_fn(l, x_batch, constants_batch)
      y_layer_batch = strip_batch_axis_of_garbage(y_layer_batch)
      self.assertSequencesClose(y_layer, y_layer_batch, atol=atol, rtol=rtol)

    original_x = x
    should_step = l.supports_step and kwargs.get('test_step', True)
    block_size = l.block_size
    if should_step:
      x_padded = x.pad_time(0, l.input_latency, valid=False)
      y_step, _ = _step_by_step(
          l,
          x_padded,
          block_size=block_size,
          training=training,
          constants=constants,
          stream_constants=stream_constants,
          stream_constants_list=stream_constants_list,
      )
      y_step = y_step[:, l.output_latency :]

      self.assertSequencesClose(y_layer, y_step, atol=atol, rtol=rtol)

      if test_2x_step:
        y_step_2x, _ = _step_by_step(
            l,
            x_padded,
            block_size=2 * block_size,
            training=training,
            constants=constants,
            stream_constants=stream_constants,
            stream_constants_list=stream_constants_list,
        )
        y_step_2x = y_step_2x[:, l.output_latency :]
        self.assertSequencesClose(y_layer, y_step_2x, atol=atol, rtol=rtol)

      if test_padding_invariance:
        x_step_padded = x_pad_inv.pad_time(0, l.input_latency, valid=False)
        y_step_padded, _ = _step_by_step(
            l,
            x_step_padded,
            block_size=block_size,
            training=training,
            constants=constants_padded,
            stream_constants=stream_constants_padded,
            stream_constants_list=stream_constants_padded_list,
        )
        y_step_padded = y_step_padded[:, l.output_latency :]
        self.assertSequencesClose(y_step, y_step_padded, atol=atol, rtol=rtol)

      if test_batching:
        assert x_batch is not None
        x_step_batch = x_batch.pad_time(0, l.input_latency, valid=False)
        y_step_batch, _ = _step_by_step(
            l,
            x_step_batch,
            block_size=block_size,
            training=training,
            constants=constants_batch,
            stream_constants=stream_constants_batch,
            stream_constants_list=stream_constants_list_batch,
        )
        y_step_batch = strip_batch_axis_of_garbage(
            y_step_batch[:, l.output_latency :]
        )
        self.assertSequencesClose(y_step, y_step_batch, atol=atol, rtol=rtol)

      # layer() ran first above, so a layer that allocates parameters in layer()
      # but not in step() (or with different shapes/dtypes) would pass. Step one
      # block of a fresh layer and check it allocates the same parameter shapes
      # and dtypes.
      if (
          isinstance(config, types.SequenceLayerConfig)
          and x_padded.values.shape[1] > 0
      ):
        fresh = config.make()
        _step_by_step(
            fresh,
            x_padded[:, :block_size],
            block_size=block_size,
            training=training,
            constants=constants,
            stream_constants=stream_constants,
            stream_constants_list=(stream_constants_list or [])[:1] or None,
        )
        self.assertEqual(
            mlx.utils.tree_map(
                lambda a: (a.shape, a.dtype), fresh.parameters()
            ),
            mlx.utils.tree_map(lambda a: (a.shape, a.dtype), l.parameters()),
        )

    if test_gradients and mx.issubdtype(y_layer.dtype, mx.inexact):
      orig_all_params = _clone_params(l.parameters())
      orig_trainable_params = _clone_params(l.trainable_parameters())
      has_trainable_params = bool(mlx.utils.tree_flatten(orig_trainable_params))
      x_is_inexact = mx.issubdtype(x.dtype, mx.inexact)

      def _layer_loss(params: Any, x_vals: mx.array) -> mx.array:
        l.update(_clone_params(orig_all_params))
        l.update(params)
        y = l.layer(
            type(x)(x_vals, x.mask), training=training, constants=constants
        )
        return mx.sum(y.mask_invalid().values)

      def _step_loss(params: Any, x_vals: mx.array) -> mx.array:
        l.update(_clone_params(orig_all_params))
        l.update(params)
        x_seq = type(x)(x_vals, x.mask).pad_time(
            0, l.input_latency, valid=False
        )
        y, _ = _step_by_step(
            l,
            x_seq,
            block_size=block_size,
            training=training,
            constants=constants,
            stream_constants=stream_constants,
            stream_constants_list=stream_constants_list,
        )
        y = y[:, l.output_latency :]
        return mx.sum(y.mask_invalid().values)

      try:
        masked_layer_x_grad = None
        masked_step_x_grad = None
        step_params_grad = None
        if x_is_inexact:
          _, (layer_params_grad, layer_x_grad) = mx.value_and_grad(
              _layer_loss, argnums=(0, 1)
          )(orig_trainable_params, x.values)
          masked_layer_x_grad = types.Sequence(
              layer_x_grad, x.mask
          ).mask_invalid()
          if should_step:
            _, (step_params_grad, step_x_grad) = mx.value_and_grad(
                _step_loss, argnums=(0, 1)
            )(orig_trainable_params, x.values)
            masked_step_x_grad = types.Sequence(
                step_x_grad, x.mask
            ).mask_invalid()
        elif has_trainable_params:
          _, layer_params_grad = mx.value_and_grad(_layer_loss, argnums=0)(
              orig_trainable_params, x.values
          )
          if should_step:
            _, step_params_grad = mx.value_and_grad(_step_loss, argnums=0)(
                orig_trainable_params, x.values
            )
        else:
          layer_params_grad = orig_trainable_params
          if should_step:
            step_params_grad = orig_trainable_params

        if masked_layer_x_grad is not None:
          self.assertTrue(
              np.all(np.isfinite(_to_numpy(masked_layer_x_grad.values))),
              'Non-finite input gradient in layer().',
          )
        flat_layer_grads = mlx.utils.tree_flatten(layer_params_grad)
        for k, g_layer in flat_layer_grads:
          self.assertTrue(
              np.all(np.isfinite(_to_numpy(g_layer))),
              f'Non-finite parameter gradient for {k!r} in layer().',
          )

        if should_step:
          if masked_layer_x_grad is not None:
            assert masked_step_x_grad is not None
            self.assertSequencesClose(
                masked_layer_x_grad,
                masked_step_x_grad,
                atol=grad_atol,
                rtol=grad_rtol,
            )
          flat_step_grads = mlx.utils.tree_flatten(step_params_grad)
          self.assertEqual(
              [k for k, _ in flat_layer_grads],
              [k for k, _ in flat_step_grads],
          )
          for (_, g_layer), (_, g_step) in zip(
              flat_layer_grads, flat_step_grads, strict=True
          ):
            self.assertAllClose(g_layer, g_step, atol=grad_atol, rtol=grad_rtol)
      finally:
        l.update(_clone_params(orig_all_params))

    if test_receptive_field:
      x_is_inexact = mx.issubdtype(original_x.dtype, mx.inexact)
      y_is_inexact = mx.issubdtype(y_layer.dtype, mx.inexact)
      receptive_field = l.receptive_field
      if receptive_field == (-np.inf, np.inf):
        logging.warning(
            'Skipping receptive field test since layer has infinite receptive'
            ' field.'
        )
      elif not x_is_inexact or not y_is_inexact:
        raise NotImplementedError(
            'Receptive field test with non-float/complex input/output types is'
            ' not supported.'
        )
      else:
        rf_x, rf_constants = _prep_input_for_receptive_field(
            l, original_x, constants, pad_constants, pad_constants_ratio
        )
        expected_receptive_field = _gradient_receptive_field(
            l, layer_fn, rf_x, rf_constants
        )
        self._verify_receptive_field(
            receptive_field,
            expected_receptive_field,
            relaxed=test_receptive_field_relaxed,
        )

    return y_layer


# pylint: disable=abstract-method
# pylint: disable=abstract-class-instantiated
class NonSteppableLayer(
    types.PreservesType,
    types.StatelessPointwise,
    spec.NonSteppableLayer[types.Sequence, types.ShapeDType],
):
  """A test layer that does not support stepping."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.NonSteppableLayer.Config):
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
