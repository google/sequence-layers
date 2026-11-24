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

from collections.abc import Sequence as TypingSequence
from typing import cast

import mlx.core as mx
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
