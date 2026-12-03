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
import fractions
import functools
import math
import operator
from typing import Any, cast

import mlx.core as mx
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import types
from sequence_layers.specs import utils as utils_spec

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
    values: typing.Shaped[typing.ArrayT, 'B T *D'],
    kernel: typing.Shaped[typing.ArrayT, '...'],
    bias: typing.Shaped[typing.ArrayT, '...'] | None,
    *,
    equation: str,
    dtype: types.DType,
    activation: Callable[[mx.array], mx.array] | None = None,
) -> typing.Shaped[typing.ArrayT, 'B T *E']:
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
  """Broadcasts outer channel axes and concatenates sequences on `axis=-1`."""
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


CombinationMode = utils_spec.CombinationMode


def insert_with_unique_key(
    emits: dict[str, types.Emits], key: str, value: types.Emits
) -> str:
  """Inserts `value` into `emits` with a unique key prefixed by `key`."""
  if key not in emits:
    emits[key] = value
    return key
  i = 1
  while True:
    unique_key = f'{key}_{i}'
    if unique_key not in emits:
      emits[unique_key] = value
      return unique_key
    i += 1


def sequence_broadcast_mean(*seqs: types.Sequence) -> types.Sequence:
  """Broadcast-averages sequences with right-aligned channel dimensions."""
  return sequence_broadcast_add(*seqs).apply_values_masked(
      lambda v: v / len(seqs)
  )


def _broadcast_shapes(*shapes: types.ShapeLike) -> types.Shape:
  if not shapes:
    return ()
  return tuple(mx.broadcast_shapes(*(tuple(s) for s in shapes)))


def sequence_broadcast_stack(*seqs: types.Sequence) -> types.Sequence:
  """Broadcast-stacks sequences into a new leading channel axis (`axis=2`)."""
  reshaped = _reshape_for_broadcast(*seqs)
  broadcasted_channel_shape = _broadcast_shapes(
      *(x.channel_shape for x in reshaped)
  )
  batch_time = tuple(mx.broadcast_shapes(*(x.shape[:2] for x in reshaped)))

  def _broadcast_channel_shape(values: mx.array) -> mx.array:
    return mx.broadcast_to(values, batch_time + broadcasted_channel_shape)

  return types.Sequence(
      mx.stack([_broadcast_channel_shape(x.values) for x in reshaped], axis=2),
      combine_mask(*(x.mask for x in reshaped)),
  )


def sequence_broadcast_combine(
    mode: CombinationMode, *seqs: types.Sequence
) -> types.Sequence:
  """Combines sequences according to `mode`."""
  match mode:
    case CombinationMode.STACK:
      return sequence_broadcast_stack(*seqs)
    case CombinationMode.CONCAT:
      return sequence_broadcast_concat(*seqs)
    case CombinationMode.ADD:
      return sequence_broadcast_add(*seqs)
    case CombinationMode.MEAN:
      return sequence_broadcast_mean(*seqs)
    case CombinationMode.PRODUCT:
      return sequence_broadcast_product(*seqs)
    case _:
      raise NotImplementedError(
          f'Unknown combination: {mode}; expected one of'
          f' {[m.name for m in CombinationMode]}.'
      )


def sequence_broadcast_combine_output_channel_shape(
    mode: CombinationMode, *channel_shapes: types.ShapeLike
) -> types.Shape:
  """Computes the output channel shape for `mode` and `channel_shapes`."""
  tuples = tuple(tuple(x) for x in channel_shapes)
  max_dims = max(len(x) for x in tuples)
  padded = tuple((1,) * (max_dims - len(x)) + x for x in tuples)

  match mode:
    case CombinationMode.STACK:
      return (len(padded),) + _broadcast_shapes(*padded)
    case CombinationMode.CONCAT:
      outer = _broadcast_shapes(*(x[:-1] for x in padded))
      if not outer:
        padded = tuple(x if x else (1,) for x in padded)
      final_dim = sum(x[-1] for x in padded)
      return outer + (final_dim,)
    case CombinationMode.ADD | CombinationMode.MEAN | CombinationMode.PRODUCT:
      return _broadcast_shapes(*padded)
    case _:
      raise NotImplementedError(
          f'Unknown combination: {mode}; expected one of'
          f' {[m.name for m in CombinationMode]}.'
      )


def sequence_split(
    seq: types.Sequence,
    indices_or_sections: int | TypingSequence[int],
    axis: int = 0,
) -> list[types.Sequence]:
  """Splits `seq` along `axis`, preserving the concrete `Sequence` subclass."""
  resolved = axis + seq.ndim if (-seq.ndim <= axis < 0) else axis
  if resolved < 0 or resolved >= seq.ndim:
    raise ValueError(f'Invalid axis for sequence_split: {axis=} {seq.ndim=}')
  sections: Any = (
      indices_or_sections
      if isinstance(indices_or_sections, int)
      else list(indices_or_sections)
  )
  x_values = mx.split(seq.values, sections, axis=resolved)
  x_masks = (
      mx.split(seq.mask, sections, axis=resolved)
      if resolved < 2
      else [seq.mask] * len(x_values)
  )
  return [type(seq)(v, m) for v, m in zip(x_values, x_masks, strict=True)]


def serial_block_size(layers: TypingSequence[types.SequenceLayer]) -> int:
  """Returns the block size of a serial combination of layers."""
  block_size = fractions.Fraction(1)
  output_ratio = fractions.Fraction(1)

  for child_layer in layers:
    layer_output_ratio = child_layer.output_ratio
    layer_block_size = child_layer.block_size
    block_size = (
        fractions.Fraction(
            math.lcm((block_size * output_ratio).numerator, layer_block_size)
        )
        / output_ratio
    )
    assert block_size.denominator == 1
    output_ratio *= layer_output_ratio

  return block_size.numerator


def serial_output_ratio(
    layers: TypingSequence[types.SequenceLayer],
) -> fractions.Fraction:
  """Returns the output ratio of a serial combination of layers."""
  output_ratio = fractions.Fraction(1)
  for child_layer in layers:
    output_ratio *= child_layer.output_ratio
  return output_ratio


def serial_input_latency(
    layers: TypingSequence[types.SequenceLayer],
    input_latency: int = 0,
) -> int:
  """Returns the input latency of a serial combination of layers."""
  for child_layer in reversed(layers):
    input_latency = child_layer.get_accumulated_input_latency(input_latency)
  return input_latency


def serial_output_latency(
    layers: TypingSequence[types.SequenceLayer], output_latency: int = 0
) -> int:
  """Returns the output latency of a serial combination of layers."""
  for child_layer in layers:
    output_latency = child_layer.get_accumulated_output_latency(output_latency)
  return output_latency


def receptive_field_union(
    rf_a: types.ReceptiveField, rf_b: types.ReceptiveField
) -> types.ReceptiveField:
  """Returns the union of two receptive fields."""
  if rf_a is None:
    return rf_b
  if rf_b is None:
    return rf_a
  return min(rf_a[0], rf_b[0]), max(rf_a[1], rf_b[1])


def receptive_field_at(
    layer_receptive_field_per_step: dict[int, types.ReceptiveField],
    layer_output_ratio: fractions.Fraction,
    output_step: int,
) -> types.ReceptiveField:
  """Returns the absolute receptive field of a layer at `output_step`."""
  rf_per_step = layer_receptive_field_per_step
  types.validate_receptive_field_per_step(rf_per_step)
  normalized_step = output_step % len(rf_per_step)
  shift = output_step // layer_output_ratio
  rf = rf_per_step[normalized_step]
  if rf is None:
    return None
  return rf[0] + shift, rf[1] + shift


def reduce_receptive_field_per_step(
    rf_per_step: dict[int, types.ReceptiveField],
) -> types.ReceptiveField:
  """Returns the union of receptive fields across all steps in `rf_per_step`."""
  types.validate_receptive_field_per_step(rf_per_step)
  valid = {k: v for k, v in rf_per_step.items() if v is not None}
  if not valid:
    return None
  min_start: float | int = math.inf
  max_end: float | int = -math.inf
  for start, end in valid.values():
    min_start = min(min_start, start)
    max_end = max(max_end, end)
  return min_start, max_end


def aggregate_receptive_field_per_steps(
    receptive_field_per_step_list: TypingSequence[
        dict[int, types.ReceptiveField]
    ],
) -> dict[int, types.ReceptiveField]:
  """Aggregates a sequence of `receptive_field_per_step` dicts via union."""
  agg_rf_per_step: dict[int, types.ReceptiveField] = {}
  for rf_per_step in receptive_field_per_step_list:
    types.validate_receptive_field_per_step(rf_per_step)
    for step, rf in rf_per_step.items():
      agg_rf_per_step[step] = receptive_field_union(
          rf, agg_rf_per_step.get(step)
      )
  types.validate_receptive_field_per_step(agg_rf_per_step)
  return agg_rf_per_step


def aggregate_layers_receptive_field_per_steps(
    layers: TypingSequence[types.SequenceLayer],
) -> dict[int, types.ReceptiveField]:
  """Aggregates `receptive_field_per_step` across parallel `layers`."""
  return aggregate_receptive_field_per_steps(
      [layer.receptive_field_per_step for layer in layers]
  )


def propagate_receptive_field_to_prev_layer(
    layer_rf_per_step_next: dict[int, types.ReceptiveField],
    layer_rf_per_step_prev: dict[int, types.ReceptiveField],
    layer_output_ratio_prev: fractions.Fraction,
    layer_output_ratio_next: fractions.Fraction = fractions.Fraction(1),
) -> dict[int, types.ReceptiveField]:
  """Propagates `layer_rf_per_step_next` backward through `prev`."""
  composed_ratio = layer_output_ratio_prev * layer_output_ratio_next
  expanded_rf_per_step: dict[int, types.ReceptiveField] = {}
  for step_next, rf_next in layer_rf_per_step_next.items():
    if rf_next is None:
      expanded_rf_per_step[step_next] = None
      continue
    types.validate_receptive_field(rf_next)
    start, end = rf_next

    next_input_offset = step_next // layer_output_ratio_next
    start += next_input_offset
    end += next_input_offset

    rf_prev_list: list[types.ReceptiveField] = []
    if start == -math.inf and end == math.inf:
      rf_prev_list.append((-math.inf, math.inf))
    else:
      if start == -math.inf:
        rf_prev_list.append((-math.inf, -math.inf))
      if end == math.inf:
        rf_prev_list.append((math.inf, math.inf))

      iter_start = start if start != -math.inf else end
      iter_end = end + 1 if end != math.inf else iter_start + 1
      rf_prev_list.extend([
          receptive_field_at(layer_rf_per_step_prev, layer_output_ratio_prev, i)
          for i in range(int(iter_start), int(iter_end))
      ])
      rf_prev_list = [rf for rf in rf_prev_list if rf is not None]
    if not rf_prev_list:
      expanded_rf_per_step[step_next] = None
      continue

    min_start: float | int = math.inf
    max_end: float | int = -math.inf
    for rf_prev in rf_prev_list:
      assert rf_prev is not None
      types.validate_receptive_field(rf_prev)
      start_prev, end_prev = rf_prev
      min_start = min(min_start, start_prev)
      max_end = max(max_end, end_prev)

    composed_offset = step_next // composed_ratio
    expanded_rf_per_step[step_next] = (
        min_start - composed_offset,
        max_end - composed_offset,
    )
  return expanded_rf_per_step


def receptive_field_per_step_of_serial_layers(
    layers: TypingSequence[types.SequenceLayer],
) -> dict[int, types.ReceptiveField]:
  """Returns `receptive_field_per_step` of `Serial(layers)`."""
  if not layers:
    return {0: (0, 0)}
  receptive_field_per_step_list = [
      layer.receptive_field_per_step for layer in layers
  ]
  output_ratio_list = [layer.output_ratio for layer in layers]
  num_steps = math.lcm(*[len(r) for r in receptive_field_per_step_list])
  rf_per_step: dict[int, types.ReceptiveField] = {
      k: (0, 0) for k in range(num_steps)
  }
  accumulated_ratio = fractions.Fraction(1)
  for output_ratio_i, rf_per_step_i in zip(
      reversed(output_ratio_list),
      reversed(receptive_field_per_step_list),
      strict=True,
  ):
    rf_per_step = propagate_receptive_field_to_prev_layer(
        rf_per_step, rf_per_step_i, output_ratio_i, accumulated_ratio
    )
    accumulated_ratio *= output_ratio_i
  return rf_per_step
