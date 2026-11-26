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
"""Internal utilities shared across MLX sequence layer modules."""

from collections.abc import Callable, Sequence as TypingSequence
import functools
import operator
from typing import cast

import mlx.core as mx
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import types

PaddingMode = types.PaddingMode


def normalize_ntuple(x: int | TypingSequence[int], n: int) -> tuple[int, ...]:
  """Normalizes an integer or sequence of `n` integers to an `n`-tuple."""
  if isinstance(x, int):
    return (x,) * n
  if len(x) != n:
    raise ValueError(f'Expected an int or a sequence of {n} ints, got {x}.')
  return tuple(int(v) for v in x)


def normalize_2tuple(x: int | TypingSequence[int]) -> tuple[int, int]:
  """Normalizes an integer or sequence of 2 integers to a 2-tuple."""
  return cast(tuple[int, int], normalize_ntuple(x, 2))


def convolution_effective_kernel_size(
    kernel_size: int, dilation_rate: int
) -> int:
  """Returns `kernel_size` with `dilation_rate` holes inserted."""
  return (kernel_size - 1) * dilation_rate + 1


def convolution_explicit_padding(
    padding: types.PaddingModeString | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> tuple[int, int]:
  """Returns explicit `(pad_left, pad_right)` for `padding`."""
  if not isinstance(padding, str):
    return padding

  ek = convolution_effective_kernel_size(kernel_size, dilation_rate)

  match padding:
    case PaddingMode.CAUSAL_VALID.value | PaddingMode.CAUSAL.value:
      return (ek - 1, 0)
    case PaddingMode.SEMICAUSAL.value:
      pad_left = max(ek - stride, 0)
      return (pad_left, ek - 1 - pad_left)
    case (
        PaddingMode.REVERSE_CAUSAL_VALID.value
        | PaddingMode.REVERSE_CAUSAL.value
    ):
      return (0, ek - 1)
    case PaddingMode.SAME.value:
      pad_amount = ek - 1
      pad_left = pad_amount // 2
      return (pad_left, pad_amount - pad_left)
    case PaddingMode.VALID.value:
      return (0, 0)
    case PaddingMode.SEMICAUSAL_FULL.value:
      return (max(ek - stride, 0), ek - 1)
    case _:
      raise ValueError(f'Unsupported padding: {padding}')


def convolution_padding_output_size(
    input_size: int,
    padding: types.PaddingModeString | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> int:
  """Returns the output size for a convolution over `input_size`."""
  pad_l, pad_r = convolution_explicit_padding(
      padding, kernel_size, stride, dilation_rate
  )
  ek = convolution_effective_kernel_size(kernel_size, dilation_rate)
  output_size = max(0, input_size + pad_l + pad_r - (ek - 1))
  return (output_size + stride - 1) // stride


def get_promoted_dtype(
    *args: types.DType | None,
    dtype: types.DType | None = None,
    inexact: bool = True,
) -> types.DType:
  """Returns the promoted MLX dtype for `args`, optionally requiring inexact."""
  if dtype is None:
    non_none = [x for x in args if x is not None]
    if not non_none:
      raise ValueError('At least one dtype argument must be non-None.')
    promoted = non_none[0]
    for x in non_none[1:]:
      promoted = mx.result_type(promoted, x)
    dtype = promoted
    if inexact and not mx.issubdtype(dtype, mx.inexact):
      dtype = mx.result_type(mx.float32, dtype)
  if inexact and not mx.issubdtype(dtype, mx.inexact):
    raise ValueError(f'Dtype must be inexact: {dtype}')
  return dtype


def parse_einsum_equation(equation: str) -> tuple[str, str, str]:
  """Parses and validates an `...X,Y->...Z` einsum equation."""
  if '->' not in equation:
    raise ValueError(f'equation is not valid for EinsumDense: {equation}')
  parts = equation.split('->')
  if len(parts) != 2 or ',' not in parts[0]:
    raise ValueError(f'equation is not valid for EinsumDense: {equation}')
  left, output_spec = parts
  lhs_parts = left.split(',')
  if len(lhs_parts) != 2:
    raise ValueError(f'equation is not valid for EinsumDense: {equation}')
  input_spec, kernel_spec = lhs_parts
  if not input_spec.startswith('...') or not output_spec.startswith('...'):
    raise ValueError('Equation must be of the form "...X,Y->...Z".')
  if 3 + len(set(input_spec[3:])) != len(input_spec):
    raise ValueError(
        f'Equation {input_spec=} must not contain duplicate variables.'
    )
  if 3 + len(set(output_spec[3:])) != len(output_spec):
    raise ValueError(
        f'Equation {output_spec=} must not contain duplicate variables.'
    )
  return input_spec, kernel_spec, output_spec


def get_einsum_output_shape(
    equation: str,
    channel_shape: types.ShapeLike,
    output_shape_spec: TypingSequence[int | None],
) -> types.Shape:
  """Computes and validates output channel shape matching JAX `EinsumDense`."""
  input_spec, _, output_spec = parse_einsum_equation(equation)
  in_spec = input_spec[3:]
  out_spec = output_spec[3:]

  if len(in_spec) != len(channel_shape):
    raise ValueError(
        f'Equation {in_spec=} does not match {channel_shape=} rank.'
    )

  input_dims = {d: int(channel_shape[i]) for i, d in enumerate(in_spec)}
  raw_output_shape = list(output_shape_spec)
  if len(out_spec) != len(raw_output_shape):
    raise ValueError(
        f'Equation {out_spec=} does not match {raw_output_shape=}.'
    )

  resolved_output: list[int] = []
  for i, d in enumerate(out_spec):
    dim_val = raw_output_shape[i]
    if dim_val is None:
      if d not in input_dims:
        raise ValueError(
            f"Output dimension '{d}' is None in {raw_output_shape=} and not"
            f" present in input spec '{in_spec}'."
        )
      resolved_output.append(input_dims[d])
    else:
      if d in input_dims and dim_val != input_dims[d]:
        raise ValueError(
            'Input shape and output shape inconsistent for dimension '
            f'{d=}. {raw_output_shape=} {channel_shape=}'
        )
      resolved_output.append(int(dim_val))
  return tuple(resolved_output)


def analyze_einsum(
    equation: str,
    bias_axes: str,
    channel_shape: types.ShapeLike,
    output_shape_spec: TypingSequence[int | None],
) -> tuple[types.Shape, types.Shape | None, types.Shape]:
  """Returns `(kernel_shape, bias_shape, output_shape)` for `EinsumDense`."""
  resolved_output = get_einsum_output_shape(
      equation, channel_shape, output_shape_spec
  )
  input_spec, kernel_spec, output_spec = parse_einsum_equation(equation)
  in_spec = input_spec[3:]
  out_spec = output_spec[3:]
  input_dims = {d: int(channel_shape[i]) for i, d in enumerate(in_spec)}

  for d in out_spec:
    if d not in in_spec and d not in kernel_spec:
      raise ValueError(
          f"Dimension '{d}' was specified in the output '{out_spec}' but has"
          f" no corresponding dim in the input spec '{in_spec}' or weight"
          f" spec '{kernel_spec}'."
      )

  output_dims = {d: resolved_output[i] for i, d in enumerate(out_spec)}

  kernel_shape: list[int] = []
  for d in kernel_spec:
    if d in input_dims:
      kernel_shape.append(input_dims[d])
    elif d in output_dims:
      kernel_shape.append(output_dims[d])
    else:
      raise ValueError(
          f"Weight dimension '{d}' did not have a match in either the input"
          f" spec '{in_spec}' or the output spec '{out_spec}'."
      )

  bias_shape: types.Shape | None
  if bias_axes:
    for c in bias_axes:
      if c not in out_spec:
        raise ValueError(
            f"Bias dimension '{c}' was requested, but is not part of the"
            f" output spec '{out_spec}'."
        )
    first_bias_loc = min(out_spec.find(c) for c in bias_axes)
    bias_out_spec = out_spec[first_bias_loc:]
    bias_shape = tuple(
        output_dims[c] if c in bias_axes else 1 for c in bias_out_spec
    )
  else:
    bias_shape = None

  return tuple(kernel_shape), bias_shape, tuple(resolved_output)


def einsum_project(
    values: mx.array,
    kernel: mx.array,
    bias: mx.array | None,
    *,
    equation: str,
    dtype: types.DType,
    activation: Callable[[mx.array], mx.array] | None = None,
) -> mx.array:
  """Projects `values` via `mx.einsum` in `dtype`, plus bias or activation."""
  y = mx.einsum(equation, values.astype(dtype), kernel.astype(dtype))
  if bias is not None:
    b = bias.astype(dtype)
    mx.broadcast_shapes(y.shape, b.shape)
    y = y + b.reshape((1,) * (y.ndim - b.ndim) + b.shape)
  if activation is not None:
    y = activation(y)
  return y


def assert_is_compatible_with(
    a: TypingSequence[int | None],
    b: TypingSequence[int | None],
) -> None:
  """Raises `ValueError` unless `a` matches `b` in rank and non-1/None dims."""
  a_t, b_t = tuple(a), tuple(b)
  if len(a_t) != len(b_t):
    raise ValueError(f'Shapes differ in rank: {a_t=} vs. {b_t=}')
  for i, (d1, d2) in enumerate(zip(a_t, b_t, strict=True)):
    if d2 is None or d2 == 1:
      continue
    if d1 != d2:
      raise ValueError(f'Incompatible dimension {i} {a_t=} {b_t=}.')


def combine_mask(
    *masks: typing.Bool[typing.ArrayT, '#B #T'],
) -> typing.Bool[typing.ArrayT, '#B #T']:
  """Logical-ANDs sequence masks with broadcasting."""
  result = masks[0]
  for m in masks[1:]:
    if m is not result:
      result = mx.logical_and(result, m)
  return result


def _reshape_for_broadcast(
    *seqs: types.Sequence,
) -> tuple[types.Sequence, ...]:
  """Right-aligns channel dimensions of sequences by inserting size-1 axes."""
  max_dims = max(x.ndim for x in seqs)

  def _maybe_reshape(values: mx.array) -> mx.array:
    extra_dims = max_dims - values.ndim
    if extra_dims == 0:
      return values
    batch_size, time = values.shape[:2]
    shape = (batch_size, time) + (1,) * extra_dims + values.shape[2:]
    return mx.reshape(values, shape)

  return tuple(x.apply_values(_maybe_reshape) for x in seqs)


def sequence_broadcast_add(*seqs: types.Sequence) -> types.Sequence:
  """Broadcast-adds sequences with right-aligned channel dimensions."""
  reshaped = _reshape_for_broadcast(*seqs)
  values = functools.reduce(operator.add, (x.values for x in reshaped))
  return types.Sequence(values, combine_mask(*(x.mask for x in reshaped)))


def sequence_broadcast_product(*seqs: types.Sequence) -> types.Sequence:
  """Broadcast-multiplies sequences with right-aligned channel dimensions."""
  reshaped = _reshape_for_broadcast(*seqs)
  values = functools.reduce(operator.mul, (x.values for x in reshaped))
  return types.Sequence(values, combine_mask(*(x.mask for x in reshaped)))


def sequence_broadcast_concat(*seqs: types.Sequence) -> types.Sequence:
  """Broadcasts outer channel axes and concatenates on `axis=-1`."""
  reshaped = _reshape_for_broadcast(*seqs)
  channel_outer_bcast = tuple(
      mx.broadcast_shapes(*(x.channel_shape[:-1] for x in reshaped))
  )
  batch_time = tuple(mx.broadcast_shapes(*(x.shape[:2] for x in reshaped)))

  def _broadcast_outer(values: mx.array) -> mx.array:
    if values.ndim == 2 and not channel_outer_bcast:
      values = values[..., None]
    shape = batch_time + channel_outer_bcast + values.shape[-1:]
    return mx.broadcast_to(values, shape)

  return types.Sequence(
      mx.concatenate([_broadcast_outer(x.values) for x in reshaped], axis=-1),
      combine_mask(*(x.mask for x in reshaped)),
  )


def sequence_broadcast_affine(
    x: types.Sequence, scale: types.Sequence, shift: types.Sequence
) -> types.Sequence:
  """Computes `x * scale + shift` with right-aligned channel broadcasting."""
  x_s, scale_s, shift_s = _reshape_for_broadcast(x, scale, shift)
  values = x_s.values * scale_s.values + shift_s.values
  mask = combine_mask(x.mask, scale.mask, shift.mask)
  return types.Sequence(values, mask)
