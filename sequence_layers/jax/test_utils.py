# Copyright 2024 Google LLC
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
"""Test utilities."""

import dataclasses
import functools
import logging
import random
import sys
from typing import Any, Callable, Iterable, Mapping, TypedDict, cast, override
from typing import Sequence as TypingSequence
from typing import TypeVar

from absl.testing import absltest
import chex
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers import specs
from sequence_layers.jax import backend
from sequence_layers.jax import typing as jt
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import test_utils as spec

_SequenceLayerT = TypeVar('_SequenceLayerT', bound=types.SequenceLayer)
_T = TypeVar('_T')
_TestFnT = Callable[..., None]


def random_sequence(
    *dims: int,
    dtype=jnp.float32,
    random_mask: bool = False,
    random_lengths: bool | None = None,
    low: int | None = 0,
    high: int | None = 10,
    low_length: int = 0,
    high_length: int | None = None,
) -> types.Sequence:
  """Generates a random Sequence with dims dimension.

  Each batch item has a randomly generated length in [0, dims[1]) which is used
  to compute the mask.

  Args:
    *dims: The dimensions of the sequence.
    dtype: The dtype of the sequence.
    random_mask: Whether to generate a random, non-contiguous mask.
    random_lengths: Whether to generate random lengths (i.e. a random,
      contiguous mask).
    low: For integer dtypes, the minimum value to generate.
    high: For integer dtypes, one above the maximum value to generate.
    low_length: For random_lengths, the minimum length to generate.
    high_length: For random lengths, one above the maximum length to generate.

  Returns:
    A Sequence with the specified dimensions and type. Invalid values timesteps
    are masked.
  """
  values, mask = spec._random_sequence_arrays(  # pylint: disable=protected-access
      *dims,
      dtype=dtype,
      random_mask=random_mask,
      random_lengths=random_lengths,
      low=low,
      high=high,
      low_length=low_length,
      high_length=high_length,
  )
  # We cast to jax.Array to avoid being surprised by NumPy promotion rules.
  return types.Sequence(jnp.asarray(values), jnp.asarray(mask)).mask_invalid()


def cast_from_to(tree, from_dtype: types.DType, to_dtype: types.DType):
  """Casts arrays with dtype from_dtype to to_dtype."""
  return jax.tree.map(
      lambda a: a.astype(to_dtype) if a.dtype == from_dtype else a, tree
  )


def standard_dtype_configs(
    param: bool | None = None,
    input: bool | None = None,  # pylint: disable=redefined-builtin
    compute: bool | None = None,
    param_dtype: str = 'param_dtype',
    input_dtype: str = 'input_dtype',
    compute_dtype: str = 'compute_dtype',
    expected: bool = False,
    expected_dtype: str = 'expected_dtype',
    praxis_only: bool = False,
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
    compute_dtype:  Key to use for compute dtypes in the returned configs.
    expected: Whether to include the expected dtype in the returned configs.
    expected_dtype:  Key to use for expected dtypes in the returned configs.
    praxis_only: Whether to only include Praxis-like configs (e.g., for
      conversion/equivalence).
    include_default: Whether to include the default (fp32, fp32, None) dtype
      config.
    named: Whether to include a `testcase_name` in the returned configs.

  Returns:
    A list of known configs mapping each class of dtype parameter to a dtype.
    Each config will be ordered (param, input, compute), for use in unlabelled
    parameter tuples. If named=True, the `testcase_name` will be prepended to
    the config dictionary, with an abbreviated name for the dtype combination.
  """
  if param is None and input is None and compute is None:
    param = True
    input = True
    compute = True

  results = []

  if include_default:
    results += [
        # Tests W32A32 (this is the default):
        {
            param_dtype: jnp.float32,
            input_dtype: jnp.float32,
            compute_dtype: None,
        },
    ]

  # Subset of configurations that we care about matching with Praxis.
  results += [
      # W16A16 (typical inference config):
      {
          param_dtype: jnp.bfloat16,
          input_dtype: jnp.bfloat16,
          compute_dtype: jnp.bfloat16,
      },
  ]

  if not praxis_only:
    results += [
        # Tests W32A16 (typical training config):
        {
            param_dtype: jnp.float32,
            input_dtype: jnp.bfloat16,
            compute_dtype: jnp.bfloat16,
        },
        # Tests W16A32 w/ automatic promotion:
        {
            param_dtype: jnp.bfloat16,
            input_dtype: jnp.float32,
            compute_dtype: None,
        },
        # Tests W32A16 when inputs are float32:
        {
            param_dtype: jnp.float32,
            input_dtype: jnp.float32,
            compute_dtype: jnp.bfloat16,
        },
    ]

  # Remove unneeded keys, deduplicate, then return:
  keep = {
      param_dtype: param,
      input_dtype: input,
      compute_dtype: compute,
  }
  keep_keys = tuple(k for k, v in keep.items() if v)

  shorthands = {
      jnp.float32: 'fp32',
      jnp.bfloat16: 'bf16',
      None: 'None',
  }

  found = set()
  reduced = []
  for result in results:
    config_keys = tuple(k for k in result if keep[k])
    assert keep_keys == config_keys, (
        'Dtype configs should be ordered params, keys, compute. Expected'
        f' {keep_keys}, got {config_keys}'
    )
    config_vals = tuple(result[k] for k in config_keys)
    if config_vals not in found:
      found.add(config_vals)
      # We still want to return the dictionary form:
      config = {k: v for k, v in result.items() if keep[k]}
      # If named=True, we want to add the testcase name first:
      if named:
        config |= {
            'testcase_name': '_'.join(
                f'{k[0]}-{shorthands[v]}' for k, v in config.items()
            )
        }

      # We still want to return the dictionary form:
      reduced.append(config)

  if expected:
    for reduced_config in reduced:
      args = []
      if param_dtype in reduced_config:
        args.append(reduced_config[param_dtype])
      if input_dtype in reduced_config:
        args.append(reduced_config[input_dtype])
      reduced_config[expected_dtype] = utils.get_promoted_dtype(
          *args,
          dtype=reduced_config.get(compute_dtype),
      )

  return reduced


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


class GradTols(TypedDict, total=False):
  grad_rtol: float
  grad_atol: float


def get_grad_tols(
    l: types.SequenceLayer,
    x: types.Sequence,
    param_dtype: types.DType | None,
    compute_dtype: types.DType | None,
) -> GradTols:
  """Estimate reasonable tolerances given the layer, inputs, and dtypes."""
  del l, x
  supported_param_dtypes = {jnp.float32, jnp.bfloat16, jnp.float16, None}
  supported_compute_dtypes = {jnp.float32, jnp.bfloat16, jnp.float16, None}
  if param_dtype not in supported_param_dtypes:
    raise ValueError(f'Unsupported param_dtype: {param_dtype}')
  if compute_dtype not in supported_compute_dtypes:
    raise ValueError(f'Unsupported compute_dtype: {compute_dtype}')
  # If no param_dtype is specified, defer to the callee's defaults.
  if param_dtype is None:
    return {}

  if param_dtype == jnp.float32 and (
      compute_dtype is None or compute_dtype == jnp.float32
  ):
    return {'grad_rtol': 1e-5, 'grad_atol': 1e-5}
  else:
    return {'grad_rtol': 1e-1, 'grad_atol': 1e-1}


def flax_init(layer: nn.Module, *args, **kwargs):
  """Initialize a Flax Module with optional jax.jit wrapping it."""
  method = kwargs.pop('method', '__call__')
  should_jit = kwargs.pop('jit', False)

  def init_layer(*args, **kwargs):
    return layer.init(*args, **kwargs, method=method)

  if should_jit:
    init_layer = jax.jit(init_layer)
  return init_layer(*args, **kwargs)


def flax_apply(layer: nn.Module, params, *args, **kwargs):
  method = kwargs.pop('method', '__call__')
  should_jit = kwargs.pop('jit', True)

  def layer_fn(params, *args, **kwargs):
    return layer.apply(params, *args, **kwargs, method=method)

  if should_jit:
    layer_fn = jax.jit(layer_fn)
  return layer_fn(params, *args, **kwargs)


def sl_init(layer: types.SequenceLayer, *args, **kwargs):
  training = kwargs.pop('training', False)
  method = kwargs.pop('method', '__call__')
  should_jit = kwargs.pop('jit', True)

  def init_layer(*args, **kwargs):
    return layer.init(*args, **kwargs, training=training, method=method)

  if should_jit:
    init_layer = jax.jit(init_layer)
  return init_layer(*args, **kwargs)


def sl_layer(
    layer: types.SequenceLayer, params, *args, **kwargs
) -> types.MaskedSequence:
  """Runs layer, masking the output with optional jax.jit wrapping."""
  training = kwargs.pop('training', False)
  method = kwargs.pop('method', 'layer')
  should_jit = kwargs.pop('jit', True)

  def layer_fn(params, *args, **kwargs):
    output = cast(
        types.Sequence,
        layer.apply(params, *args, **kwargs, training=training, method=method),
    )
    return cast(types.MaskedSequence, output.mask_invalid())

  if should_jit:
    layer_fn = jax.jit(layer_fn)
  return layer_fn(params, *args, **kwargs)


def sl_layer_with_emits(
    layer: types.SequenceLayer, params, *args, **kwargs
) -> tuple[types.MaskedSequence, types.Emits]:
  """Runs layer_with_emits masking the output with optional jax.jit wrapping."""
  training = kwargs.pop('training', False)
  method = kwargs.pop('method', 'layer_with_emits')
  should_jit = kwargs.pop('jit', True)

  def layer_fn(params, *args, **kwargs):
    output, emits = layer.apply(
        params, *args, **kwargs, training=training, method=method
    )
    return output.mask_invalid(), emits

  if should_jit:
    layer_fn = jax.jit(layer_fn)
  return layer_fn(params, *args, **kwargs)


def pad_batch_axis_with_garbage(tree):
  """Pads the batch dimension of all arrays in tree with garbage values."""

  def pad_with_garbage(
      x: types.Sequence | jax.Array,
  ) -> types.Sequence | jax.Array:
    paddings = [(0, 0)] * x.ndim
    paddings[0] = (1, 1)

    if issubclass(x.dtype.type, (jnp.floating, jnp.complexfloating)):
      pad_value = jnp.nan
    elif issubclass(x.dtype.type, jnp.integer):
      pad_value = jnp.iinfo(x.dtype).max
    else:
      pad_value = 0

    if isinstance(x, jax.Array):
      return jnp.pad(x, paddings, constant_values=pad_value)
    else:
      return type(x)(
          jnp.pad(x.values, paddings, constant_values=pad_value),
          jnp.pad(x.mask, [(1, 1), (0, 0)], constant_values=True),
      )

  return jax.tree.map(
      pad_with_garbage, tree, is_leaf=lambda x: isinstance(x, types.Sequence)
  )


def strip_batch_axis_of_garbage(tree):
  """Strips garbage values from the batch dimension of all arrays in tree."""
  return jax.tree.map(
      lambda a: a[1:-1], tree, is_leaf=lambda x: isinstance(x, types.Sequence)
  )


@jax.jit
def _shear_2d(x: jt.Shaped[jt.ArrayT, 'r c']) -> jt.Shaped[jt.ArrayT, 'r d']:
  """Shears a 2D JAX array to produce a diagonal padding effect.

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
      x: The input 2D JAX array of shape (r, c).

  Returns:
      A 2D JAX array of shape (r, d), where d = c + r - 1.
  """
  r, c = x.shape
  # [r, c].
  x = x[:, ::-1]
  # [r, c + r].
  x = jnp.pad(x, [[0, 0], [0, r]], constant_values=0.0)
  # [r * (c + r)].
  x = x.reshape(-1)
  # [r * (c + r - 1)].
  x = x[:-r]
  # [r, c + r - 1].
  x = x.reshape([r, c + r - 1])
  # [r, c + r - 1].
  x = x[:, ::-1]
  return x


def _prep_input_for_receptive_field(
    l: types.SequenceLayer,
    x: types.Sequence,
    constants: types.Constants | None,
    pad_constants: bool,
    pad_constants_ratio: int,
) -> tuple[types.Sequence, types.Constants | None]:
  """Pads the input to the maximum receptive field."""
  values = x.values
  mask = jnp.ones_like(x.mask)
  x_len = values.shape[1]
  if l.receptive_field is not None:
    start, end = l.receptive_field
    rf_len = (
        (end if end != np.inf else 0) - (start if start != -np.inf else 0) + 1
    )
    assert rf_len > 0
    required_len = rf_len * 2
  else:
    # RF is None, so any length is fine.
    required_len = x_len
  if x_len < required_len:
    pad_amount = required_len - x_len
    pad_shape = (values.shape[0], pad_amount) + values.shape[2:]
    values = jnp.concatenate(
        [np.random.normal(size=pad_shape).astype(values.dtype), values],
        axis=1,
    )
    batch_size, _ = mask.shape
    mask = jnp.full([batch_size, x_len + pad_amount], True)
    if constants is not None and pad_constants:
      constant_pad_amount = pad_amount * pad_constants_ratio
      padded_constants = {}
      for k, v in constants.items():
        if isinstance(v, types.Sequence):
          v = v.pad_time(0, constant_pad_amount, valid=False)
          # Mark all as valid to avoid blocking grads in receptive field
          # calculations.
          v = types.Sequence(v.values, jnp.ones_like(v.mask))
        padded_constants[k] = v
      constants = padded_constants
  x = types.Sequence(values, mask)
  return x, constants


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
      x: jt.Float[jt.ArrayT, 'b t *'],
      x_fn: Callable[[jt.Float[jt.ArrayT, 'b t *']], types.Sequence],
      y_fn: Callable[[jax.Array], jt.Float[jt.ArrayT, 'b t *']],
  ):
    y = y_fn(layer_fn(l, x_fn(x), constants).mask_invalid().values)
    # Reduce y to sum of absolute values of individual y channel values to
    # avoid large gradient matrices.
    return jax.lax.reduce_sum(jnp.abs(y), axes=list(range(2, y.ndim)))

  x_real_fn = lambda x_: types.Sequence(x_ + 1j * jnp.imag(x.values), x.mask)
  x_imag_fn = lambda x_: types.Sequence(jnp.real(x.values) + 1j * x_, x.mask)
  jac_fn_real_y = functools.partial(
      fn, x_fn=lambda x_: types.Sequence(x_, x.mask), y_fn=jnp.real
  )
  jac_fn_imag_y = functools.partial(
      fn, x_fn=lambda x_: types.Sequence(x_, x.mask), y_fn=jnp.imag
  )
  jac_fn_real_x_real_y = functools.partial(fn, x_fn=x_real_fn, y_fn=jnp.real)
  jac_fn_imag_x_real_y = functools.partial(fn, x_fn=x_imag_fn, y_fn=jnp.real)
  jac_fn_real_x_imag_y = functools.partial(fn, x_fn=x_real_fn, y_fn=jnp.imag)
  jac_fn_imag_x_imag_y = functools.partial(fn, x_fn=x_imag_fn, y_fn=jnp.imag)

  x_dtype = x.values.dtype
  y_dtype = l.get_output_dtype(x_dtype, constants=constants)
  x_is_complex = jnp.issubdtype(x_dtype, jnp.complexfloating)
  y_is_complex = jnp.issubdtype(y_dtype, jnp.complexfloating)
  x_is_floating = jnp.issubdtype(x_dtype, jnp.floating)
  y_is_floating = jnp.issubdtype(y_dtype, jnp.floating)

  if x_is_floating and y_is_floating:
    # [By, Ty, Bx, Tx, *I].
    grads = jax.jacrev(jac_fn_real_y)(x.values)
    grads = jnp.where(jnp.isfinite(grads), grads, 0.0)
    has_grad = jnp.logical_not(jnp.equal(grads, 0))
  elif x_is_floating and y_is_complex:
    # [By, Ty, Bx, Tx, *I].
    grads_real = jax.jacrev(jac_fn_real_y)(x.values)
    grads_imag = jax.jacrev(jac_fn_imag_y)(x.values)
    grads_real = jnp.where(jnp.isfinite(grads_real), grads_real, 0.0)
    grads_imag = jnp.where(jnp.isfinite(grads_imag), grads_imag, 0.0)
    has_grad = jnp.logical_not(
        jnp.logical_and(jnp.equal(grads_real, 0), jnp.equal(grads_imag, 0))
    )
  elif x_is_complex and y_is_floating:
    # [By, Ty, Bx, Tx, *I].
    grads_real = jax.jacrev(jac_fn_real_x_real_y)(jnp.real(x.values))
    grads_imag = jax.jacrev(jac_fn_imag_x_real_y)(jnp.imag(x.values))
    grads_real = jnp.where(jnp.isfinite(grads_real), grads_real, 0.0)
    grads_imag = jnp.where(jnp.isfinite(grads_imag), grads_imag, 0.0)
    has_grad = jnp.logical_not(
        jnp.logical_and(jnp.equal(grads_real, 0), jnp.equal(grads_imag, 0))
    )
  elif x_is_complex and y_is_complex:
    # [By, Ty, Bx, Tx, *I].
    grads_real_x_real_y = jax.jacrev(jac_fn_real_x_real_y)(jnp.real(x.values))
    grads_imag_x_real_y = jax.jacrev(jac_fn_imag_x_real_y)(jnp.imag(x.values))
    grads_real_x_imag_y = jax.jacrev(jac_fn_real_x_imag_y)(jnp.real(x.values))
    grads_imag_x_imag_y = jax.jacrev(jac_fn_imag_x_imag_y)(jnp.imag(x.values))
    grads_real_x_real_y = jnp.where(
        jnp.isfinite(grads_real_x_real_y), grads_real_x_real_y, 0.0
    )
    grads_imag_x_real_y = jnp.where(
        jnp.isfinite(grads_imag_x_real_y), grads_imag_x_real_y, 0.0
    )
    grads_real_x_imag_y = jnp.where(
        jnp.isfinite(grads_real_x_imag_y), grads_real_x_imag_y, 0.0
    )
    grads_imag_x_imag_y = jnp.where(
        jnp.isfinite(grads_imag_x_imag_y), grads_imag_x_imag_y, 0.0
    )

    has_grad = jnp.logical_not(
        jnp.all(
            jnp.stack(
                [
                    jnp.equal(grads_real_x_real_y, 0),
                    jnp.equal(grads_imag_x_real_y, 0),
                    jnp.equal(grads_real_x_imag_y, 0),
                    jnp.equal(grads_imag_x_imag_y, 0),
                ],
                axis=-1,
            ),
            axis=-1,
        )
    )
  else:
    raise ValueError(f'Unsupported dtypes: {x_dtype=}, {y_dtype=}.')

  # From [By, Ty, Bx, Tx, *I] choose [By, Bx, *I]
  y_batch_channel_axes = (0,)
  x_batch_channel_axes = (2,) + tuple(range(4, 4 + x.ndim - 2))

  # Reduce over batch and channel to get input/output timesteps grad presence.
  # [Ty, Tx].
  has_grad = has_grad.any(axis=x_batch_channel_axes + y_batch_channel_axes)
  ty, tx = has_grad.shape

  # Adjust the has_grad array to account for output ratio.
  # E.g., with output_ratio = 3/2, we have.
  # (3 x 2)   -->  (3 * 2 x 2) --->   (2 x 2)
  # [[1, 0]  insert [[1, 0]   reduce [[1, 1] => Overall receptive field: [0, 1].
  #  [1, 1]  zeros   [0, 0]           [0, 1]]
  #  [0, 1]]         [1, 1]
  #                  [0, 0]
  #                  [0, 1]
  #                  [0, 0]]
  if l.output_ratio.denominator != 1:
    # Insert output ratio denominator - 1 zeros between every output time step.
    zeros = jnp.zeros(
        (ty, l.output_ratio.denominator - 1, tx), dtype=has_grad.dtype
    )
    has_grad = jnp.concatenate([has_grad[:, None, :], zeros], axis=1)
    has_grad = has_grad.reshape(-1, tx)
  if l.output_ratio.numerator != 1:
    n = l.output_ratio.numerator
    # Reduce every output ratio numerator steps.
    if has_grad.shape[0] % n != 0:
      pad_width = (
          (0, n - has_grad.shape[0] % n),
          (0, 0),
      )
      has_grad = jnp.pad(has_grad, pad_width)

    has_grad = jnp.reshape(has_grad, [-1, l.output_ratio.numerator, tx]).any(
        axis=1
    )

  # After adjustments above has_grad should be shaped as [Tx, Tx] and each row
  # i indicates the receptive field for the ith time step. To compute the
  # aggregate union of the receptive fields, we shear it.
  # Example:                                          (relative indices)
  #                                                   -3               5
  # [[1 1 0 0 0]        [[0 0 0 0 1 1 0 0 0]          |      ....      |
  #  [1 1 1 0 0]  shear  [0 0 0 1 1 1 0 0 0]  reduce  v                v
  #  [0 1 1 1 0]   -->   [0 0 0 1 1 1 0 0 0]   -->    [0 0 0 1 1 1 0 0 0]
  #  [0 0 1 1 1]         [0 0 0 1 1 1 0 0 0]                 |   |
  #  [0 0 0 1 1]]        [0 0 0 1 1 0 0 0 0]]                v   v
  #                                         receptive field:[0,  2]
  # ---------------------------------------------------------------------------
  has_grad_sheared = _shear_2d(has_grad)
  has_grad_sheared_any = has_grad_sheared.any(axis=0)
  shift = -has_grad.shape[0] + 1

  # Shift the array indices to account for past time steps.
  receptive_field_indices = jnp.where(has_grad_sheared_any)[0] + shift
  if receptive_field_indices.shape[0] == 0:
    return None
  start = receptive_field_indices[0].item()
  end = receptive_field_indices[-1].item()
  return start, end


def _mask_and_pad_to_max_length(
    a: types.Sequence, b: types.Sequence
) -> tuple[types.Sequence, types.Sequence]:
  # Only compare values in non-masked regions.
  a = a.mask_invalid()
  b = b.mask_invalid()
  a_time = a.values.shape[1]
  b_time = b.values.shape[1]
  max_time = max(a_time, b_time)
  a = a.pad_time(0, max_time - a_time, valid=False)
  b = b.pad_time(0, max_time - b_time, valid=False)
  return a, b


class SequenceLayerTest(
    spec.SequenceLayerTest[types.SequenceLayer, types.Sequence, types.Constants]
):
  """Base class for SequenceLayer tests."""

  @property
  @override
  def sl(self) -> specs.ModuleSpec:
    import sequence_layers.jax as sl

    return cast(specs.ModuleSpec, sl)

  @property
  @override
  def test_utils(self) -> spec.ModuleSpec:
    return cast(spec.ModuleSpec, sys.modules[__name__])

  @property
  @override
  def xp(self) -> backend_spec.xp:
    return backend.xp

  @property
  @override
  def nn(self) -> backend_spec.nn:
    return backend.nn

  @override
  def random_key(self, seed: int) -> jax.Array:
    return jax.random.key(seed)

  @override
  def setUp(self):
    super().setUp()
    # To avoid flakes, fix random seeds.
    random.seed(123456789)
    np.random.seed(123456789)

  @override
  def get_variables(self, layer: types.SequenceLayer) -> Mapping[str, Any]:
    return layer.variables

  @override
  def random_sequence(
      self,
      *dims: int,
      dtype=jnp.float32,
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

  def init_and_bind_layer(
      self,
      key: jax.Array,
      layer: _SequenceLayerT,
      x: types.Sequence,
      randomize_weights: bool = False,
      constants: types.Constants | None = None,
      jit: bool = False,
      rngs: Mapping[str, jax.Array] | None = None,
  ) -> _SequenceLayerT:
    """Initializes and binds a SequenceLayer for testing.

    Args:
      key: Random key for generating weights.
      layer: Layer to initialize and bind.
      x: Example input sequence to use for initialization.
      randomize_weights: Whether to replace all variables with random normal
        generations of the same shape and dtype.
      constants: Constants to provide to layer, if needed.
      jit: Whether to jit the initialization function.
      rngs: Optional additional RNG collections to pass during init and bind.

    Returns:
      The provided layer, bound with initialized weights and RNGs.
    """
    dropout_key = jax.random.fold_in(key, 0)
    init_rngs: dict[str, jax.Array] = {'params': key, 'dropout': dropout_key}
    if rngs is not None:
      init_rngs.update(rngs)

    def init_fn(x: types.Sequence, constants: types.Constants | None):
      return layer.init(init_rngs, x, training=False, constants=constants)

    if jit:
      init_fn = jax.jit(init_fn)

    variables = init_fn(x, constants)

    if randomize_weights:

      @jax.jit
      def randomize_weights_fn(variables):
        variables, variables_pytree = jax.tree.flatten(variables)
        # TODO(rryan): Use jax.random.split here.
        keys = [key] * len(variables)
        variables = [
            jax.random.normal(k, v.shape, v.dtype)
            for k, v in zip(keys, variables)
        ]
        return jax.tree.unflatten(variables_pytree, variables)

      variables = randomize_weights_fn(variables)

    bind_rngs: dict[str, jax.Array] = {'dropout': dropout_key}
    if rngs is not None:
      bind_rngs.update(rngs)
    return layer.bind(variables, rngs=bind_rngs)

  @override
  def init_layer(
      self,
      layer: _SequenceLayerT,
      x: types.Sequence,
      bind_only: bool = False,
      constants: types.Constants | None = None,
  ) -> _SequenceLayerT:
    """Initialize and bind variables for JAX."""
    if bind_only:
      return layer.bind({})
    key = jax.random.PRNGKey(1234)
    return self.init_and_bind_layer(key, layer, x, constants=constants)

  def verify_masked(self, x: types.Sequence):
    """Asserts all invalid timesteps in x have values masked to zero."""
    # Manually mask even if x is a MaskedSequence.
    expected = types.Sequence(x.values, x.mask).mask_invalid()
    self.assertAllEqual(x.values, expected.values)

  @override
  def verify_contract(
      self,
      l: types.SequenceLayer,
      x: types.Sequence,
      *,
      training: bool = False,
      constants: types.Constants | None = None,
      stream_constants: bool = False,
      stream_constants_list: list[types.Constants] | None = None,
      rtol: float = 1e-6,
      atol: float = 1e-6,
      test_gradients: bool = True,
      grad_rtol=None,
      grad_atol=None,
      padding_invariance_pad_value: float = jnp.nan,
      pad_constants: bool = False,
      pad_constants_ratio: int = 1,
      test_2x_step: bool = True,
      jit: bool = False,
      test_batching: bool = True,
      test_padding_invariance: bool = True,
      test_receptive_field: bool = True,
      test_receptive_field_relaxed: bool = False,
      **kwargs,
  ) -> types.Sequence:
    """Verifies that the provided layer obeys the SequenceLayer contract.

    The contract has three main requirements:
    1. Layer-wise and step-wise equivalence of outputs and gradients.
    2. Step must support any multiple of block size.
    3. Padding invariance.

    This function tests l for all three using the provided input x, training
    mode, and constants.

    To test layer-wise and step-wise equivalence, the layer is executed
    layer-wise and step-wise on x and the valid regions are compared for
    equivalence up to rtol/atol. If test_gradients is True, the gradient of the
    input x with respect to the output y and the gradient of the layer
    parameters with respect to y are measured and checked for equivalence up to
    grad_rtol/grad_atol.

    To test that step supports sequences whose length is any multiple of its
    block size, the layer is run on step-wise on inputs of length 2 *
    l.block_size and the output is compared to the step-wise output on inputs of
    length l.block_size.

    To test padding invariance, all invalid values in the sequence are replaced
    with padding_invariance_pad_value and the sequence and constants are
    extended by 4 block_sizes worth of padding. The layer-wise output is checked
    for equivalence on this padded sequence.

    If the provided layer is not steppable, only padding invariance is tested.

    Args:
      l: The layer to test.
      x: The sequence to use as input.
      training: Whether to verify the contract in training mode.
      constants: Optional constants to provide to the layer.
      stream_constants: If True, stream Sequences present in constants at the
        same block size as x.
      stream_constants_list: An optional list of constants, one for each step,
        used when `stream_constants` is enabled.
      rtol: The relative tolerance to test equality with.
      atol: The absolute tolerance to test equality with.
      test_gradients: Whether to compute and compare the gradients for l applied
        to x in step-wise and layer-wise mode.
      grad_rtol: Optional relative tolerance to test layer/step gradient
        equivalence to. Uses rtol if not specified.
      grad_atol: Optional absolute tolerance to test layer/step gradient
        equivalence to. Uses atol if not specified.
      padding_invariance_pad_value: The value to use for testing padding
        invariance. By default, use NaN to show that NaNs do not leak into valid
        regions of the sequence.
      pad_constants: Whether to pad types.Sequence instances in constants along
        with padding x with padding_invariance_pad_value, when testing padding
        invariance.
      pad_constants_ratio: The ratio between the time dimension of x and
        sequences in constants.
      test_2x_step: Whether to test that the layer can be run in step-wise mode
        on sequences whose length is twice the block size.
      jit: If true, jits all functions associated with the model.
      test_batching: Whether to increase the batch size to verify batching
        works.
      test_padding_invariance: Whether to test the layer for padding invariance.
      test_receptive_field: Whether to test the layer for receptive field.
      test_receptive_field_relaxed: Whether to test the layer for receptive
        field with relaxed conditions, i.e., allowing the layer to report a
        receptive field that is larger than the actual receptive field.
      **kwargs: Additional keyword arguments passed to the verifier.

    Returns:
      The output of
        l.layer(x, training=training, constants=constants).mask_invalid().
      This is a convenience for tests that want to do correctness testing after
      verifying the contract, without repeating the work of the layer method.
    """
    if l.scope is None:
      raise ValueError(f'Expected {l=} to be bound to variables for testing.')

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

    x_spec = x.channel_spec
    y_spec = l.get_output_spec(x_spec, constants=constants)
    output_latency = l.output_latency
    input_latency = l.input_latency

    def get_initial_state_fn(
        l: types.SequenceLayer,
        batch_size: int,
        constants: types.Constants | None,
    ) -> types.State:
      return l.get_initial_state(
          batch_size, x_spec, training=training, constants=constants
      )

    def get_dy(y: types.Sequence) -> types.Sequence:
      # Do not flow gradient through masked regions by masking dy.
      dy = types.Sequence(jnp.ones_like(y.values), y.mask).mask_invalid().values
      dmask = jnp.zeros_like(y.mask)
      return type(y)(dy, dmask)

    def layer_fn(
        l: types.SequenceLayer,
        x: types.Sequence,
        constants: types.Constants | None,
    ) -> types.Sequence:
      return l.layer(x, training=training, constants=constants).mask_invalid()

    def layer_vjp_fn(
        l: types.SequenceLayer,
        x: types.Sequence,
        constants: types.Constants | None,
    ):
      y, layer_vjp_fn = nn.vjp(layer_fn, l, x, constants)
      params_grad, x_grad, unused_constants_grad = layer_vjp_fn(get_dy(y))
      x_grad = types.Sequence(x_grad.values, x.mask).mask_invalid()
      return y, x_grad, params_grad

    def step_fn(
        l: types.SequenceLayer,
        x: types.Sequence,
        constants: types.Constants | None,
        stream_constants_list: list[types.Constants] | None = None,
        *,
        blocks_per_step: int = 1,
    ) -> tuple[types.Sequence, types.State]:
      state = get_initial_state_fn(l, x.shape[0], constants)
      y, new_state, _ = utils.step_by_step_static(
          l,
          x,
          training=training,
          initial_state=state,
          constants=constants,
          stream_constants=stream_constants,
          stream_constants_list=stream_constants_list,
          blocks_per_step=blocks_per_step,
      )
      chex.assert_trees_all_equal_shapes_and_dtypes(new_state, state)
      # Trim output latency. Doing so here avoids awkwardness with vjp.
      y = y[:, output_latency:]
      return y.mask_invalid(), new_state

    def step_vjp_fn(
        l: types.SequenceLayer,
        x: types.Sequence,
        constants: types.Constants | None,
    ):
      (y, new_state), step_vjp_fn = nn.vjp(
          step_fn, l, x, constants, stream_constants_list
      )
      dy = get_dy(y)
      dstate = jax.tree_util.tree_map(jnp.zeros_like, new_state)
      params_grad, x_grad, unused_constants_grad, _ = step_vjp_fn((dy, dstate))
      x_grad = types.Sequence(x_grad.values, x.mask).mask_invalid()
      return y, new_state, x_grad, params_grad

    if jit:
      layer_fn = nn.jit(layer_fn)
      layer_vjp_fn = nn.jit(layer_vjp_fn)
      step_fn = nn.jit(step_fn, static_argnames=('blocks_per_step',))
      step_vjp_fn = nn.jit(step_vjp_fn)

    if test_gradients:
      y_layer, y_layer_x_grad, y_layer_params_grad = layer_vjp_fn(
          l, x, constants
      )
    else:
      y_layer = layer_fn(l, x, constants)
      y_layer_x_grad = None
      y_layer_params_grad = None

    chex.assert_equal(y_layer.channel_shape, y_spec.shape)
    if y_layer.dtype != y_spec.dtype:
      raise ValueError(
          f'{y_layer.dtype=} does not match the output spec {y_spec.dtype=}.'
      )

    if not y_layer.values.size:
      raise ValueError(
          f'Layer output is empty, probably unintended: {y_layer=}.'
      )

    # Pad with 4 blocks of invalid garbage data.
    pad_amount = 4 * l.block_size

    def _pad(x: types.Sequence, pad_back: int) -> types.Sequence:
      """Pad pad_back steps and masks with padding_invariance_pad_value."""
      pad_val = padding_invariance_pad_value
      if not jnp.issubdtype(x.dtype, jnp.inexact) and jnp.isnan(pad_val):
        pad_val = 0
      return x.pad_time(0, pad_back, valid=False).mask_invalid(pad_val)

    def _invalidate(x: types.Sequence) -> types.Sequence:
      """Replaces a step constant Sequence with invalid padded garbage."""
      pad_val = padding_invariance_pad_value
      if not jnp.issubdtype(x.dtype, jnp.inexact) and jnp.isnan(pad_val):
        pad_val = 0
      return types.Sequence(x.values, jnp.zeros_like(x.mask)).mask_invalid(
          pad_val
      )

    x_padded, constants_padded, stream_constants_padded_list = (
        x,
        constants,
        stream_constants_list,
    )
    if test_padding_invariance:
      x_padded = _pad(x, pad_amount)
      if pad_constants and constants is not None:
        constants_padded = {
            k: (
                _pad(v, pad_amount * pad_constants_ratio)
                if isinstance(v, types.Sequence)
                else v
            )
            for k, v in constants.items()
        }
      if pad_constants and stream_constants_list:
        padded_step_constants = jax.tree.map(
            lambda v: (_invalidate(v) if isinstance(v, types.Sequence) else v),
            stream_constants_list[-1],
            is_leaf=lambda v: isinstance(v, types.Sequence),
        )
        stream_constants_padded_list = list(stream_constants_list) + [
            padded_step_constants
        ] * (pad_amount // l.block_size)
      y_layer_padded = layer_fn(l, x_padded, constants_padded)
      self.assertSequencesClose(y_layer, y_layer_padded, rtol=rtol, atol=atol)

    x_batch = None
    constants_batch = None
    stream_constants_list_batch = None
    if test_batching:
      x_batch, constants_batch, stream_constants_list_batch = (
          pad_batch_axis_with_garbage((x, constants, stream_constants_list))
      )
      y_layer_batch = layer_fn(l, x_batch, constants_batch)
      y_layer_batch = strip_batch_axis_of_garbage(y_layer_batch)
      self.assertSequencesClose(y_layer, y_layer_batch, rtol=rtol, atol=atol)

    original_x = x
    if l.supports_step:
      # Extend x by the input latency so we run the layer until all outputs are
      # flushed.
      x = x.pad_time(0, input_latency, valid=False)
      if test_padding_invariance:
        x_padded = x_padded.pad_time(0, input_latency, valid=False)

      if test_gradients:
        y_step, _, y_step_x_grad, y_step_params_grad = step_vjp_fn(
            l, x, constants
        )
      else:
        y_step, _ = step_fn(l, x, constants, stream_constants_list)
        y_step_x_grad = None
        y_step_params_grad = None

      if test_2x_step:
        y_step_2x, _ = step_fn(
            l, x, constants, stream_constants_list, blocks_per_step=2
        )
      else:
        y_step_2x = None

      if test_batching:
        assert x_batch is not None
        x_batch = x_batch.pad_time(0, input_latency, valid=False)
        y_step_batch, _ = step_fn(
            l, x_batch, constants_batch, stream_constants_list_batch
        )
        y_step_batch = strip_batch_axis_of_garbage(y_step_batch)
        self.assertSequencesClose(y_step, y_step_batch, rtol=rtol, atol=atol)

      # Property 1: Check layer-wise and step-wise equivalence.
      self.assertSequencesClose(y_layer, y_step, rtol=rtol, atol=atol)
      if y_step_2x is not None:
        self.assertSequencesClose(y_layer, y_step_2x, rtol=rtol, atol=atol)

      # Property 2: Padding invariance.
      if test_padding_invariance:
        y_step_padded, _ = step_fn(
            l, x_padded, constants_padded, stream_constants_padded_list
        )
        self.assertSequencesClose(y_step, y_step_padded, rtol=rtol, atol=atol)

      if test_gradients:
        # Property 1: Check layer-wise and step-wise equivalence of gradients.
        # Skip comparison of JAX float0 types, which are used in
        # jvp/linearization of integers / booleans. This likely means the input
        # is an integer type. go/jax-integer-autodiff
        assert y_layer_x_grad is not None and y_step_x_grad is not None
        if y_layer_x_grad.dtype != jax.dtypes.float0:
          self.assertSequencesClose(
              y_layer_x_grad, y_step_x_grad, rtol=grad_rtol, atol=grad_atol
          )
        chex.assert_trees_all_close(
            y_layer_params_grad,
            y_step_params_grad,
            rtol=grad_rtol,
            atol=grad_atol,
        )

    if test_receptive_field:
      x_is_inexact = jnp.issubdtype(x.dtype, jnp.inexact)
      y_is_inexact = jnp.issubdtype(y_layer.dtype, jnp.inexact)
      receptive_field = l.receptive_field
      if receptive_field == (-np.inf, np.inf):
        logging.warning(
            'Skipping receptive field test since layer has infinite receptive'
            ' field.'
        )
      elif not x_is_inexact or not y_is_inexact:
        # With integer types we cannot test with gradients. We can only verify
        # that changing values outside receptive field does not change the
        # output, which is not implemented yet.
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

        if receptive_field is None:
          self.assertIsNone(expected_receptive_field)
        else:
          self.assertIsNotNone(expected_receptive_field)
          assert expected_receptive_field is not None
          if receptive_field[0] == -np.inf:
            if test_receptive_field_relaxed:
              self.assertGreaterEqual(
                  receptive_field[1], expected_receptive_field[1]
              )
            else:
              self.assertEqual(receptive_field[1], expected_receptive_field[1])
          elif receptive_field[1] == np.inf:
            if test_receptive_field_relaxed:
              self.assertLessEqual(
                  receptive_field[0], expected_receptive_field[0]
              )
            else:
              self.assertEqual(receptive_field[0], expected_receptive_field[0])
          else:
            if test_receptive_field_relaxed:
              self.assertLessEqual(
                  receptive_field[0], expected_receptive_field[0]
              )
              self.assertGreaterEqual(
                  receptive_field[1], expected_receptive_field[1]
              )
            else:
              self.assertEqual(receptive_field, expected_receptive_field)
    return y_layer

  @override
  def assertSequencesClose(  # pylint: disable=invalid-name
      self,
      a: types.Sequence,
      b: types.Sequence,
      atol: float = 1e-6,
      rtol: float = 1e-6,
  ):
    """After padding, checks sequence values are close and masks are equal."""
    a, b = _mask_and_pad_to_max_length(a, b)
    self.assertAllClose(a.values, b.values, atol=atol, rtol=rtol)
    self.assertAllEqual(a.mask, b.mask)

  @override
  def assertSequencesNotClose(  # pylint: disable=invalid-name
      self,
      a: types.Sequence,
      b: types.Sequence,
      atol: float = 1e-6,
      rtol: float = 1e-6,
  ):
    """After padding, checks sequence values aren't close, masks are equal."""
    a, b = _mask_and_pad_to_max_length(a, b)
    self.assertNotAllClose(a.values, b.values, atol=atol, rtol=rtol)
    self.assertAllEqual(a.mask, b.mask)

  @override
  def assertSequencesEqual(  # pylint: disable=invalid-name
      self,
      a: types.Sequence,
      b: types.Sequence,
  ):
    """After padding, checks sequence values are equal and masks are equal."""
    a, b = _mask_and_pad_to_max_length(a, b)
    self.assertAllEqual(a.values, b.values)
    self.assertAllEqual(a.mask, b.mask)

  @override
  def assertSequencesNotEqual(  # pylint: disable=invalid-name
      self,
      a: types.Sequence,
      b: types.Sequence,
  ):
    """After padding, checks sequence values aren't equal, masks are equal."""
    a, b = _mask_and_pad_to_max_length(a, b)
    self.assertNotAllEqual(a.values, b.values)
    self.assertAllEqual(a.mask, b.mask)

  @override
  def assertAllEqual(self, a, b):  # pylint: disable=invalid-name
    """Asserts that two arrays are equal."""
    if jnp.iscomplexobj(a) or jnp.iscomplexobj(b):
      a_real, a_imag = jnp.real(a), jnp.imag(a)
      b_real, b_imag = jnp.real(b), jnp.imag(b)
      chex.assert_trees_all_equal(a_real, b_real)
      chex.assert_trees_all_equal(a_imag, b_imag)
    else:
      chex.assert_trees_all_equal(a, b)

  @override
  def assertAllClose(self, a, b, atol: float = 1e-6, rtol: float = 1e-6):  # pylint: disable=invalid-name
    """Asserts that two arrays have close values."""
    if jnp.iscomplexobj(a) or jnp.iscomplexobj(b):
      a_real, a_imag = jnp.real(a), jnp.imag(a)
      b_real, b_imag = jnp.real(b), jnp.imag(b)
      chex.assert_trees_all_close(a_real, b_real, atol=atol, rtol=rtol)
      chex.assert_trees_all_close(a_imag, b_imag, atol=atol, rtol=rtol)
    else:
      chex.assert_trees_all_close(a, b, atol=atol, rtol=rtol)

  @override
  def assertNotAllEqual(self, a, b):  # pylint: disable=invalid-name
    """Asserts that two arrays do not have equal values."""
    try:
      chex.assert_trees_all_equal(a, b)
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


class AssertConstantsLayer(types.PreservesType, types.StatelessPointwise):
  """Identity layer that raises ValueError if 'test' is not in constants."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    expected_constant: str = 'test'
    name: str | None = None

    def make(self) -> 'AssertConstantsLayer':
      return AssertConstantsLayer(self, name=self.name)

  config: Config

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if constants is None or self.config.expected_constant not in constants:
      raise ValueError(f'{self.config.expected_constant=} not present')
    return super().get_initial_state(
        batch_size, input_spec, training=training, constants=constants
    )

  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    if constants is None or self.config.expected_constant not in constants:
      raise ValueError(f'{self.config.expected_constant=} not present')
    return super().get_output_shape(input_shape, constants=constants)

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    if constants is None or self.config.expected_constant not in constants:
      raise ValueError(f'{self.config.expected_constant=} not present')
    return x


class NonSteppableLayer(types.PreservesType, types.StatelessPointwise):
  """A test layer that does not support stepping."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    name: str | None = None

    def make(self) -> 'NonSteppableLayer':
      return NonSteppableLayer(self, name=self.name)

  config: Config

  @property
  def supports_step(self):
    return False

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


class MaskTimestepsLayer(
    types.PreservesShape, types.PreservesType, types.SequenceLayer
):
  """Test helper layer that periodically invalidates timesteps in layer and step."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    # Period of the recurring timestep validity pattern.
    period: int = 2
    # Remainder mod `period` whose timesteps are marked invalid.
    invalid_remainder: int = 1
    # Optional layer name.
    name: str | None = None

    def make(self) -> 'MaskTimestepsLayer':
      return MaskTimestepsLayer(self, name=self.name)

  config: Config

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (0, 0)}

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del input_spec, training, constants
    return jnp.zeros((batch_size, 1), dtype=jnp.int32)

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training, constants
    t = state + jnp.arange(x.shape[1], dtype=jnp.int32)[jnp.newaxis, :]
    mask = jnp.logical_and(
        x.mask, (t % self.config.period) != self.config.invalid_remainder
    )
    return types.Sequence(x.values, mask), state + x.shape[1]

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    t = jnp.arange(x.shape[1], dtype=jnp.int32)[jnp.newaxis, :]
    mask = jnp.logical_and(
        x.mask, (t % self.config.period) != self.config.invalid_remainder
    )
    return types.Sequence(x.values, mask)


class ScaleByConstantLayer(types.PreservesType, types.StatelessPointwise):
  """Test helper layer that scales sequence values by an entry in constants."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    # Key in `constants` holding the scale factor.
    constant_name: str = 'value_scale'
    # Optional layer name.
    name: str | None = None

    def make(self) -> 'ScaleByConstantLayer':
      return ScaleByConstantLayer(self, name=self.name)

  config: Config

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    if constants is None or self.config.constant_name not in constants:
      raise ValueError(f'Missing constant {self.config.constant_name!r}.')
    scale = constants[self.config.constant_name]
    return types.Sequence(x.values * jnp.asarray(scale, x.dtype), x.mask)


# Forward main for convenience.
main = absltest.main
