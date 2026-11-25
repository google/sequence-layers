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
"""Convolution sequence layers for MLX."""

import abc
from collections.abc import Callable
from collections.abc import Sequence as TypingSequence
import dataclasses
import fractions
from typing import Any, cast, override

import mlx.core as mx
import numpy as np
from sequence_layers.mlx import initializers
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import convolution as spec

__all__ = (
    # go/keep-sorted start
    'Conv1D',
    'Conv1DTranspose',
    'Conv2D',
    'Conv2DTranspose',
    'DepthwiseConv1D',
    # go/keep-sorted end
)

PaddingMode = types.PaddingMode


def _validate_positive_tuple(
    values: int | TypingSequence[int], name: str
) -> None:
  vals = (values,) if isinstance(values, int) else tuple(values)
  if any(v <= 0 for v in vals):
    raise ValueError(f'Expected positive {name}, got {vals}.')


def _validate_conv_groups(filters: int, groups: int) -> None:
  if filters <= 0:
    raise ValueError(f'Expected positive filters, got {filters=}.')
  if groups <= 0:
    raise ValueError(f'Expected positive groups, got {groups=}.')
  if filters % groups != 0:
    raise ValueError(
        f'filters ({filters}) must be divisible by groups ({groups}).'
    )


def _validate_floating_dtype(
    input_dtype: types.DType,
    layer_name: str,
    param_dtype: types.DType | None = None,
    compute_dtype: types.DType | None = None,
) -> None:
  """Checks that MLX convolutions support the input, param and compute dtypes.

  MLX convolutions accept only real floating-point inputs; `mx.conv_general`
  rejects complex, integer and boolean dtypes. A complex `param_dtype` or
  `compute_dtype` is also rejected, since it would make the convolution complex.

  Args:
    input_dtype: The input dtype.
    layer_name: The layer name to use in error messages.
    param_dtype: The layer's parameter dtype.
    compute_dtype: The layer's compute dtype, if any.
  """
  if not mx.issubdtype(input_dtype, mx.floating):
    raise ValueError(
        f'{layer_name} requires a floating-point input dtype, got'
        f' {input_dtype=}.'
    )
  for name, dtype in (
      ('param_dtype', param_dtype),
      ('compute_dtype', compute_dtype),
  ):
    if dtype is not None and mx.issubdtype(dtype, mx.complexfloating):
      raise ValueError(
          f'{layer_name} does not support complex {name}, got {dtype}.'
      )


def _promote_dtype(
    x: mx.array,
    kernel: mx.array,
    bias: mx.array | None,
    dtype: types.DType | None = None,
) -> tuple[mx.array, mx.array, mx.array | None]:
  """Promotes `x`, `kernel`, and `bias` to a common MLX dtype."""
  target_dtype = utils.get_promoted_dtype(
      x.dtype,
      kernel.dtype,
      bias.dtype if bias is not None else None,
      dtype=dtype,
  )
  if x.dtype != target_dtype:
    x = x.astype(target_dtype)
  if kernel.dtype != target_dtype:
    kernel = kernel.astype(target_dtype)
  if bias is not None and bias.dtype != target_dtype:
    bias = bias.astype(target_dtype)
  return x, kernel, bias


def validate_padding(padding: str) -> types.PaddingModeString:
  """Checks that the provided padding string matches the PaddingMode enum."""
  valid = [mode.value for mode in PaddingMode]
  if padding not in valid:
    valid_str = ', '.join(f'"{v}"' for v in valid)
    raise ValueError(f'Expected padding of {valid_str}. Got {padding}')
  return cast(types.PaddingModeString, padding)


def validate_explicit_padding(
    padding: TypingSequence[int],
) -> tuple[int, int]:
  """Checks that padding is a 2-element sequence of non-negative numbers."""
  padding_tuple = tuple(padding)
  if len(padding_tuple) != 2:
    raise ValueError(
        'Expected explicit padding to be a 2 element sequence. Got:'
        f' {padding_tuple}.'
    )
  if padding_tuple[0] < 0 or padding_tuple[1] < 0:
    raise ValueError(
        f'Expected explicit padding to be non-negative. Got: {padding_tuple}.'
    )
  return (int(padding_tuple[0]), int(padding_tuple[1]))


def conv_buffer_width(
    padding: str | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> int:
  """Returns the state buffer width in timesteps for streaming convolution."""
  ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
  if isinstance(padding, str):
    match padding:
      case PaddingMode.SEMICAUSAL.value:
        return max(ek - stride, 0)
      case (
          PaddingMode.REVERSE_CAUSAL.value
          | PaddingMode.REVERSE_CAUSAL_VALID.value
      ):
        return (ek - 1) // stride * stride
      case PaddingMode.CAUSAL.value | PaddingMode.CAUSAL_VALID.value:
        return ek - 1
  return 0


def _supports_step(padding: Any) -> bool:
  if not isinstance(padding, str):
    return False
  return padding in (
      PaddingMode.CAUSAL_VALID.value,
      PaddingMode.REVERSE_CAUSAL_VALID.value,
      PaddingMode.CAUSAL.value,
      PaddingMode.REVERSE_CAUSAL.value,
      PaddingMode.SEMICAUSAL.value,
  )


def _compute_conv_mask_logical(
    mask: typing.Bool[typing.ArrayT, 'B T'],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    use_logical_or: bool = False,
) -> typing.Bool[typing.ArrayT, 'B T_out']:
  """Computes the mask resulting from applying a logical AND/OR window rule."""
  batch_size, time_steps = mask.shape
  ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
  out_time = (time_steps - ek) // stride + 1
  if out_time <= 0:
    return mx.zeros((batch_size, 0), dtype=mx.bool_)

  indices = (
      mx.arange(out_time)[:, None] * stride
      + mx.arange(0, ek, dilation_rate)[None, :]
  )
  gathered = mask[:, indices]
  if use_logical_or:
    return mx.any(gathered, axis=-1)
  return mx.all(gathered, axis=-1)


def compute_conv_mask(
    mask: typing.Bool[typing.ArrayT, 'B T'],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: tuple[int, int] | types.PaddingModeString | str,
    is_step: bool,
) -> typing.Bool[typing.ArrayT, 'B T_out']:
  """Computes the output mask for a convolution-like operation."""
  assert kernel_size >= 1
  assert stride >= 1
  assert dilation_rate >= 1

  explicit_padding = not isinstance(padding, str)
  if explicit_padding:
    if dilation_rate != 1:
      raise ValueError('Dilation and explicit padding is not supported.')
  else:
    padding = validate_padding(padding)

  if is_step:
    if explicit_padding or padding in (
        PaddingMode.SAME.value,
        PaddingMode.CAUSAL.value,
        PaddingMode.REVERSE_CAUSAL.value,
        PaddingMode.SEMICAUSAL.value,
    ):
      ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
      pad_left, pad_right = utils.convolution_explicit_padding(
          padding, kernel_size, stride, dilation_rate
      )
      if pad_left + pad_right != ek - 1:
        raise ValueError(f'Padding {padding=} must sum to {kernel_size - 1}.')
      # A VALID convolution of the mask with the one-hot kernel
      # [0] * pad_left + [1] + [0] * pad_right and stride `stride` selects
      # mask[:, pad_left + i * stride] for each output frame i, which this
      # strided slice computes directly.
      stop = max(0, mask.shape[1] - pad_right)
      return mask[:, pad_left:stop:stride]
    return _compute_conv_mask_logical(
        mask, kernel_size, stride, dilation_rate, use_logical_or=False
    )

  if explicit_padding or padding in (
      PaddingMode.SAME.value,
      PaddingMode.CAUSAL.value,
      PaddingMode.REVERSE_CAUSAL.value,
      PaddingMode.SEMICAUSAL.value,
  ):
    if stride > 1:
      mask = mask[:, ::stride]
    return mask

  pad_left, pad_right = utils.convolution_explicit_padding(
      padding, kernel_size, stride, dilation_rate
  )
  is_causal_valid = padding == PaddingMode.CAUSAL_VALID.value
  if pad_left > 0 or pad_right > 0:
    pad_width = [(0, 0), (pad_left, pad_right)]
    mask = mx.pad(mask, pad_width, constant_values=is_causal_valid)

  return _compute_conv_mask_logical(
      mask,
      kernel_size,
      stride,
      dilation_rate,
      use_logical_or=(padding == PaddingMode.SEMICAUSAL_FULL.value),
  )


def compute_conv_initial_state(
    batch_size: int,
    input_spec: types.ChannelSpec,
    buffer_width: int,
    padding: types.PaddingModeString,
    pad_value: complex | None = None,
) -> types.MaskedSequence:
  """Returns the initial state for a convolution layer."""
  match padding:
    case (
        PaddingMode.CAUSAL_VALID.value
        | PaddingMode.REVERSE_CAUSAL_VALID.value
        | PaddingMode.SEMICAUSAL_FULL.value
    ):
      mask = mx.ones((batch_size, buffer_width), dtype=types.MASK_DTYPE)
    case (
        PaddingMode.CAUSAL.value
        | PaddingMode.REVERSE_CAUSAL.value
        | PaddingMode.SEMICAUSAL.value
    ):
      mask = mx.zeros((batch_size, buffer_width), dtype=types.MASK_DTYPE)
    case _:
      raise ValueError(
          f'Stepwise processing is not supported with padding: {padding}'
      )
  # Cast the fill value first: `mx.full` with a Python float fill returns
  # float32 for integer, boolean and complex dtypes.
  fill_value = mx.array(
      0 if pad_value is None else pad_value, dtype=input_spec.dtype
  )
  values = mx.full(
      (batch_size, buffer_width) + tuple(input_spec.shape), fill_value
  )
  return types.MaskedSequence(values, mask)


def _validate_transpose_time_padding(padding: str) -> types.PaddingModeString:
  """Validates a transpose-convolution string padding mode."""
  if not isinstance(padding, str):
    raise ValueError(f'Unsupported padding mode: {padding}')
  validated = validate_padding(padding)
  if validated in (
      PaddingMode.REVERSE_CAUSAL.value,
      PaddingMode.REVERSE_CAUSAL_VALID.value,
      PaddingMode.CAUSAL_VALID.value,
  ):
    raise ValueError(f'Unsupported padding mode: {validated}')
  return validated


def _validate_transpose_padding(padding: Any) -> Any:
  """Validates a transpose-convolution padding mode or explicit 2-tuple."""
  if isinstance(padding, str):
    return _validate_transpose_time_padding(padding)
  return validate_explicit_padding(padding)


def _compute_conv_transpose_output_length(
    length: int,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: Any,
) -> int:
  """Returns the output length for a transpose convolution, matching Keras."""
  padding = _validate_transpose_padding(padding)
  ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
  if isinstance(padding, tuple):
    pad_left, pad_right = padding
    dilated_length = max(0, (length - 1) * stride + 1)
    return max(0, dilated_length + pad_left + pad_right - ek + 1)
  match padding:
    case (
        PaddingMode.SAME.value
        | PaddingMode.CAUSAL.value
        | PaddingMode.SEMICAUSAL_FULL.value
    ):
      return length * stride
    case PaddingMode.VALID.value:
      return length * stride + max(ek - stride, 0)
    case _:
      raise ValueError(f'Unsupported padding mode: {padding}')


def transpose_conv_explicit_padding(
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: types.PaddingModeString | tuple[int, int],
) -> tuple[int, int]:
  """Returns the explicit padding for the desired transpose convolution mode."""
  if not isinstance(padding, str):
    return validate_explicit_padding(padding)
  ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
  match padding:
    case PaddingMode.VALID.value:
      pad_amount = ek + stride - 2 + max(ek - stride, 0)
      pad_left = ek - 1
      return pad_left, pad_amount - pad_left
    case PaddingMode.CAUSAL.value:
      pad_amount = ek + stride - 2
      pad_left = ek - 1
      return pad_left, pad_amount - pad_left
    case PaddingMode.SAME.value:
      pad_amount = ek + stride - 2
      if stride > ek - 1:
        pad_left = ek - 1
      else:
        pad_left = int(np.ceil(pad_amount / 2))
      return pad_left, pad_amount - pad_left
    case PaddingMode.SEMICAUSAL_FULL.value:
      # Forward `semicausal_full` framing prepends `trim = max(K - S, 0)` zeros
      # on the left so `x[0]` sits at offset `K - S` of frame 0. An uncropped
      # transpose conv (`pad_left = K - 1`) starts `trim` samples earlier, so
      # subtracting `trim` from `K - 1` crops those front-padded samples while
      # `pad_amount = K + S - 2` produces `T * S` output timesteps.
      pad_amount = ek + stride - 2
      pad_left = min(stride - 1, ek - 1)
      return pad_left, pad_amount - pad_left
    case _:
      raise ValueError(f'Unsupported padding: {padding}')


def transpose_conv_receptive_field_per_step(
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: Any,
) -> dict[int, types.ReceptiveField]:
  """Returns the receptive field per step for a transpose convolution."""
  explicit_padding = transpose_conv_explicit_padding(
      kernel_size,
      stride,
      dilation_rate,
      padding,
  )
  effective_kernel_size = utils.convolution_effective_kernel_size(
      kernel_size, dilation_rate
  )
  shift_left = effective_kernel_size - explicit_padding[0] - 1
  taps = np.arange(kernel_size, dtype=np.int64) * dilation_rate
  rf_per_step: dict[int, types.ReceptiveField] = {}
  for i in range(stride):
    numerators = i + shift_left - taps
    valid = (numerators % stride) == 0
    if np.any(valid):
      offsets = numerators[valid] // stride
      rf_per_step[i] = (int(offsets.min()), int(offsets.max()))
    else:
      rf_per_step[i] = None
  return rf_per_step


def conv_receptive_field_per_step(
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: Any,
) -> dict[int, types.ReceptiveField]:
  """Returns the receptive field per step for a convolution."""
  effective_kernel_size = utils.convolution_effective_kernel_size(
      kernel_size, dilation_rate
  )
  start = -utils.convolution_explicit_padding(
      padding, kernel_size, stride, dilation_rate
  )[0]
  end = start + effective_kernel_size - 1
  return {0: (start, end)}


def _apply_transpose_conv_padding(
    y: mx.array,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: Any,
    axis: int,
) -> mx.array:
  """Adjusts raw `mx.conv_transpose*` output to match explicit padding."""
  ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
  pad_l, pad_r = transpose_conv_explicit_padding(
      kernel_size, stride, dilation_rate, padding
  )
  diff_l = pad_l - (ek - 1)
  diff_r = pad_r - (ek - 1)
  if diff_l < 0 or diff_r < 0:
    start = -diff_l if diff_l < 0 else 0
    end = y.shape[axis] + diff_r if diff_r < 0 else y.shape[axis]
    slices = [slice(None)] * y.ndim
    slices[axis] = slice(start, max(start, end))
    y = y[tuple(slices)]
  if diff_l > 0 or diff_r > 0:
    pad_width = [(0, 0)] * y.ndim
    pad_width[axis] = (max(0, diff_l), max(0, diff_r))
    y = mx.pad(y, pad_width, constant_values=0.0)
  return y


def compute_conv_transpose_mask(
    mask: typing.Bool[typing.ArrayT, 'B T'],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: Any,
) -> typing.Bool[typing.ArrayT, 'B T_out']:
  """Computes the output mask for a transpose convolution from `mask`."""
  padding = _validate_transpose_padding(padding)
  ek = utils.convolution_effective_kernel_size(kernel_size, dilation_rate)
  if ek <= stride or padding in (
      PaddingMode.SAME.value,
      PaddingMode.CAUSAL.value,
  ):
    return mx.repeat(mask, stride, axis=1)

  if mask.shape[1] == 0:
    return mx.zeros((mask.shape[0], 0), dtype=mx.bool_)

  if padding == PaddingMode.SEMICAUSAL_FULL.value:
    test_signal = mask.astype(mx.float32)
    pad_frames = 0
  else:
    pad_frames = (ek - 1) // stride
    if pad_frames:
      padded_mask = mx.pad(
          mask, [(0, 0), (0, pad_frames)], constant_values=False
      )
    else:
      padded_mask = mask
    test_signal = mx.where(
        padded_mask,
        mx.array(1.0, dtype=mx.float32),
        mx.array(-float(kernel_size), dtype=mx.float32),
    )
  out = mx.conv_transpose1d(
      test_signal[:, :, None],
      mx.ones((1, kernel_size, 1), dtype=mx.float32),
      stride=stride,
      dilation=dilation_rate,
      padding=0,
  )
  out = _apply_transpose_conv_padding(
      out, kernel_size, stride, dilation_rate, padding, axis=1
  )
  if pad_frames:
    out = out[:, : -pad_frames * stride, :]
  return mx.squeeze(mx.greater(out, 0.0), axis=-1)


def _conv(
    values: typing.Float[typing.ArrayT, 'B T *S D'],
    kernel: typing.Float[typing.ArrayT, 'F K *KS D_g'],
    strides: tuple[int, ...],
    dilation_rate: tuple[int, ...],
    groups: int,
) -> typing.Float[typing.ArrayT, 'B T_out *S_out F']:
  """Runs `mx.conv1d` or `mx.conv2d` on explicitly padded `values`.

  Returns an empty output without calling MLX when a time or spatial axis of
  `values` is shorter than the effective kernel size.

  Args:
    values: The padded input, with 1 or 2 time/spatial axes.
    kernel: The MLX kernel, of shape `(filters, *kernel_size, in_per_group)`.
    strides: The stride for each time/spatial axis.
    dilation_rate: The dilation rate for each time/spatial axis.
    groups: The number of feature groups.

  Returns:
    The convolution output, of shape `(batch, *output_size, filters)`.
  """
  filters, *kernel_size, _ = kernel.shape
  effective_kernel_size = [
      utils.convolution_effective_kernel_size(k, d)
      for k, d in zip(kernel_size, dilation_rate, strict=True)
  ]
  input_size = values.shape[1:-1]
  if any(n < ek for n, ek in zip(input_size, effective_kernel_size)):
    output_size = [
        max(0, (n - ek) // s + 1)
        for n, ek, s in zip(input_size, effective_kernel_size, strides)
    ]
    return mx.zeros(
        (values.shape[0], *output_size, filters), dtype=values.dtype
    )
  if len(strides) == 1:
    return mx.conv1d(
        values,
        kernel,
        stride=strides[0],
        dilation=dilation_rate[0],
        groups=groups,
    )
  return mx.conv2d(
      values,
      kernel,
      stride=cast(tuple[int, int], strides),
      dilation=cast(tuple[int, int], dilation_rate),
      groups=groups,
  )


def _validate_spatial_padding_2d(
    spatial_padding: Any,
) -> types.PaddingModeString | tuple[int, int]:
  if isinstance(spatial_padding, str):
    return validate_padding(spatial_padding)
  return validate_explicit_padding(spatial_padding)


def _to_tuple(values: int | TypingSequence[int]) -> tuple[int, ...]:
  return (values,) if isinstance(values, int) else tuple(values)


def _pad_conv_input(
    values: typing.Float[typing.ArrayT, 'B T *S D'],
    padding: tuple[tuple[int, int], ...],
) -> typing.Float[typing.ArrayT, 'B T_pad *S_pad D']:
  """Zero-pads the time and spatial axes of `values` by `padding`."""
  if any(l > 0 or r > 0 for l, r in padding):
    values = mx.pad(values, [(0, 0), *padding, (0, 0)], constant_values=0.0)
  return values


# ---------------------------------------------------------------------------
# BaseConv
# ---------------------------------------------------------------------------


class _ConvLayer(types.SequenceLayer, metaclass=abc.ABCMeta):
  """Shared parameters and dtype handling of convolution layers."""

  config: Any
  kernel: mx.array
  bias: mx.array

  @property
  @abc.abstractmethod
  def _paddings(
      self,
  ) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    pass

  @property
  def _kernel_size(self) -> tuple[int, ...]:
    return _to_tuple(self.config.kernel_size)

  @property
  def _strides(self) -> tuple[int, ...]:
    return _to_tuple(self.config.strides)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    return _to_tuple(self.config.dilation_rate)

  def _groups(self, in_features: int) -> int:
    """Returns the number of feature groups for `in_features` input channels."""
    del in_features
    return self.config.groups

  def _build(self, in_features: int, out_features: int) -> None:
    """Initializes `kernel` and `bias` on the first call."""
    if 'kernel' in self:
      return
    param_dtype = self.config.param_dtype
    init_shape = (
        *self._kernel_size,
        in_features // self._groups(in_features),
        out_features,
    )
    k = types.asarray(self.config.kernel_init(None, init_shape, param_dtype))
    self.kernel = mx.transpose(k, (k.ndim - 1, *range(k.ndim - 1)))
    if self.config.use_bias:
      self.bias = types.asarray(
          self.config.bias_init(None, (out_features,), param_dtype)
      )

  def _promote_params(
      self, x: mx.array
  ) -> tuple[mx.array, mx.array, mx.array | None]:
    """Returns `x`, `kernel` and `bias` (if used) promoted to one dtype."""
    bias = self.bias if self.config.use_bias else None
    return _promote_dtype(x, self.kernel, bias, dtype=self.config.compute_dtype)

  def _add_bias_and_activate(
      self, values: mx.array, bias: mx.array | None
  ) -> mx.array:
    if bias is not None:
      values = values + bias
    if self.config.activation is not None:
      values = self.config.activation(values)
    return values

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_floating_dtype(
        input_dtype,
        type(self).__name__,
        param_dtype=self.config.param_dtype,
        compute_dtype=self.config.compute_dtype,
    )
    return utils.get_promoted_dtype(
        input_dtype,
        self.config.param_dtype,
        dtype=self.config.compute_dtype,
    )


class BaseConv(_ConvLayer):
  """Shared base logic for standard and depthwise convolution layers."""

  @property
  @override
  def supports_step(self) -> bool:
    return _supports_step(self._paddings[0])

  @property
  @override
  def block_size(self) -> int:
    return self._strides[0]

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self._strides[0])

  @property
  @override
  def input_latency(self) -> int:
    ek = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )
    match self._paddings[0]:
      case (
          PaddingMode.CAUSAL_VALID.value
          | PaddingMode.CAUSAL.value
          | PaddingMode.SEMICAUSAL.value
      ):
        return 0
      case (
          PaddingMode.REVERSE_CAUSAL_VALID.value
          | PaddingMode.REVERSE_CAUSAL.value
          | PaddingMode.SEMICAUSAL_FULL.value
      ):
        return ek - 1
      case _:
        return 0

  @property
  @override
  def output_latency(self) -> int:
    if self._paddings[0] == PaddingMode.SEMICAUSAL_FULL.value:
      return 0
    return super().output_latency

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return conv_receptive_field_per_step(
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
    )

  @property
  def _preserves_zero_mask(self) -> bool:
    return (
        self._kernel_size[0] == 1
        and not self.config.use_bias
        and self.config.activation is None
    )

  @property
  def _buffer_width(self) -> int:
    if not self.supports_step:
      raise NotImplementedError(
          f'Unsupported padding mode: {self._paddings[0]}'
      )
    return conv_buffer_width(
        self._paddings[0],
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
    )

  def _layer(
      self,
      x: typing.Float[typing.ArrayT, 'B T *S D'],
      padding: tuple[tuple[int, int], ...],
  ) -> typing.Float[typing.ArrayT, 'B T_out *S_out F']:
    groups = self._groups(x.shape[-1])
    x, kernel, bias = self._promote_params(x)
    x = _pad_conv_input(x, padding)
    y = _conv(x, kernel, self._strides, self._dilation_rate, groups)
    return self._add_bias_and_activate(y, bias)

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training
    self.get_output_spec(input_spec, constants=constants)
    if not (buffer_width := self._buffer_width):
      return ()

    return compute_conv_initial_state(
        batch_size,
        input_spec,
        buffer_width,
        cast(types.PaddingModeString, self._paddings[0]),
    )

  @override
  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training
    output_shape = self.get_output_shape(x.channel_shape, constants=constants)
    self._build(x.channel_shape[-1], output_shape[-1])
    explicit_paddings = ((0, 0),) + tuple(
        utils.convolution_explicit_padding(
            padding, kernel_size, stride, dilation_rate
        )
        for padding, kernel_size, stride, dilation_rate in zip(
            self._paddings[1:],
            self._kernel_size[1:],
            self._strides[1:],
            self._dilation_rate[1:],
            strict=True,
        )
    )

    effective_kernel_size = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )
    if effective_kernel_size > 1:
      x = x.mask_invalid()

    if buffer_width := self._buffer_width:
      state_seq = cast(types.Sequence, state).concatenate(x)
    else:
      state_seq = x

    values = self._layer(state_seq.values, explicit_paddings)
    mask = compute_conv_mask(
        state_seq.mask,
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
        is_step=True,
    )

    if buffer_width:
      state = state_seq[:, -buffer_width:]
    else:
      state = ()

    result_type = type(x) if self._preserves_zero_mask else types.Sequence
    return result_type(values, mask), state

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    output_shape = self.get_output_shape(x.channel_shape, constants=constants)
    self._build(x.channel_shape[-1], output_shape[-1])
    if self._kernel_size[0] > 1:
      x = x.mask_invalid()

    explicit_paddings = tuple(
        utils.convolution_explicit_padding(p, k, s, d)
        for p, k, s, d in zip(
            self._paddings,
            self._kernel_size,
            self._strides,
            self._dilation_rate,
            strict=True,
        )
    )
    values = self._layer(x.values, explicit_paddings)
    mask = compute_conv_mask(
        x.mask,
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
        is_step=False,
    )
    result_type = type(x) if self._preserves_zero_mask else types.Sequence
    return result_type(values, mask)


# ---------------------------------------------------------------------------
# Conv1D, DepthwiseConv1D
# ---------------------------------------------------------------------------


class Conv1D(BaseConv, spec.Conv1D[types.Sequence, types.ShapeDType]):
  """A 1D strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv1D.Config):
    """Configuration for Conv1D."""

    filters: int
    kernel_size: int
    strides: int = 1
    dilation_rate: int = 1
    # Padding mode for the time dimension. Streamable when 'causal_valid',
    # 'reverse_causal_valid', 'causal', 'reverse_causal', or 'semicausal'.
    padding: types.PaddingModeString = PaddingMode.VALID.value
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[mx.array], mx.array] | None = None
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'padding', validate_padding(self.padding))
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')

    @override
    def make(self) -> 'Conv1D':
      return Conv1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def _paddings(
      self,
  ) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          'Conv1D requires rank 3 input got:'
          f' {[None, None] + list(input_shape)}'
      )
    if input_shape[0] % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_shape[0]}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    return (self.config.filters,)


class DepthwiseConv1D(
    BaseConv, spec.DepthwiseConv1D[types.Sequence, types.ShapeDType]
):
  """A 1D depthwise strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.DepthwiseConv1D.Config):
    """Configuration for DepthwiseConv1D."""

    kernel_size: int
    strides: int = 1
    # Number of output channels produced per input channel.
    depth_multiplier: int = 1
    dilation_rate: int = 1
    # Padding mode for the time dimension. Streamable when 'causal_valid',
    # 'reverse_causal_valid', 'causal', 'reverse_causal', or 'semicausal'.
    padding: types.PaddingModeString = PaddingMode.VALID.value
    use_bias: bool = True
    activation: Callable[[mx.array], mx.array] | None = None
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'padding', validate_padding(self.padding))
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.depth_multiplier,), 'depth_multiplier')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')

    @override
    def make(self) -> 'DepthwiseConv1D':
      return DepthwiseConv1D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def _paddings(
      self,
  ) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @override
  def _groups(self, in_features: int) -> int:
    return in_features

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          'DepthwiseConv1D requires rank 3 input got:'
          f' {[None, None] + list(input_shape)}'
      )
    return (input_shape[0] * self.config.depth_multiplier,)


# ---------------------------------------------------------------------------
# Conv2D
# ---------------------------------------------------------------------------


class Conv2D(BaseConv, spec.Conv2D[types.Sequence, types.ShapeDType]):
  """A 2D strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv2D.Config):
    """Configuration for Conv2D."""

    filters: int
    # Kernel size as an int or (time, spatial) 2-tuple.
    kernel_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # Padding mode for the time dimension. Streamable when 'causal_valid',
    # 'reverse_causal_valid', 'causal', 'reverse_causal', or 'semicausal'.
    time_padding: types.PaddingModeString = PaddingMode.VALID.value
    # Padding mode or explicit (pad_left, pad_right) 2-tuple for the spatial
    # dimension.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        PaddingMode.SAME.value
    )
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[mx.array], mx.array] | None = None
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(
          self, 'time_padding', validate_padding(self.time_padding)
      )
      object.__setattr__(
          self,
          'spatial_padding',
          _validate_spatial_padding_2d(self.spatial_padding),
      )
      object.__setattr__(
          self, 'kernel_size', utils.normalize_2tuple(self.kernel_size)
      )
      object.__setattr__(self, 'strides', utils.normalize_2tuple(self.strides))
      object.__setattr__(
          self, 'dilation_rate', utils.normalize_2tuple(self.dilation_rate)
      )
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple(self.kernel_size, 'kernel_size')
      _validate_positive_tuple(self.strides, 'strides')
      _validate_positive_tuple(self.dilation_rate, 'dilation_rate')

    @override
    def make(self) -> 'Conv2D':
      return Conv2D(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def _paddings(
      self,
  ) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.time_padding, self.config.spatial_padding)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if len(input_shape) != 2 or input_shape[0] < 0 or input_shape[1] <= 0:
      raise ValueError(
          f'Conv2D requires rank 4 input got: {(None, None) + input_shape}'
      )
    if input_shape[1] % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_shape[1]}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    spatial_output_size = utils.convolution_padding_output_size(
        input_shape[0],
        self.config.spatial_padding,
        kernel_size=self._kernel_size[1],
        stride=self._strides[1],
        dilation_rate=self._dilation_rate[1],
    )
    return (spatial_output_size, self.config.filters)


# ---------------------------------------------------------------------------
# BaseConvTranspose & Conv{1,2}DTranspose
# ---------------------------------------------------------------------------


class BaseConvTranspose(_ConvLayer):
  """Shared base logic for transposed convolution layers."""

  @property
  @override
  def supports_step(self) -> bool:
    return self._paddings[0] == PaddingMode.CAUSAL.value

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self._strides[0], 1)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return transpose_conv_receptive_field_per_step(
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
    )

  @property
  def _buffer_width(self) -> int:
    ek = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )
    return max(0, ek - self._strides[0])

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del training
    output_spec = self.get_output_spec(input_spec, constants=constants)
    if buffer_width := self._buffer_width:
      return mx.zeros(
          (batch_size, buffer_width) + output_spec.shape,
          dtype=output_spec.dtype,
      )
    return ()

  def _layer(
      self,
      x: typing.Float[typing.ArrayT, 'B T *S D'],
      paddings: tuple[types.PaddingModeString | tuple[int, int], ...],
  ) -> tuple[
      typing.Float[typing.ArrayT, 'B T *S D'],
      typing.Float[typing.ArrayT, 'D'] | None,
  ]:
    expected_ndim = len(self._kernel_size) + 2
    if x.ndim != expected_ndim:
      raise ValueError(
          f'Expected {expected_ndim} dimension input. Got: {x.shape}'
      )
    x, kernel, bias = self._promote_params(x)

    if any(s == 0 for s in x.shape[1:-1]):
      out_spatial = [
          max(
              0,
              _compute_conv_transpose_output_length(
                  x.shape[1 + i],
                  self._kernel_size[i],
                  self._strides[i],
                  self._dilation_rate[i],
                  paddings[i],
              ),
          )
          for i in range(len(self._kernel_size))
      ]
      return (
          mx.zeros(
              (x.shape[0], *out_spatial, self.config.filters), dtype=x.dtype
          ),
          bias,
      )

    if len(self._strides) == 1:
      y = mx.conv_transpose1d(
          x,
          kernel,
          stride=self._strides[0],
          padding=0,
          dilation=self._dilation_rate[0],
          groups=self.config.groups,
      )
    else:
      y = mx.conv_transpose2d(
          x,
          kernel,
          stride=cast(tuple[int, int], self._strides),
          padding=0,
          dilation=cast(tuple[int, int], self._dilation_rate),
          groups=self.config.groups,
      )
    for i, (k, s, d, p) in enumerate(
        zip(
            self._kernel_size,
            self._strides,
            self._dilation_rate,
            paddings,
            strict=True,
        )
    ):
      y = _apply_transpose_conv_padding(y, k, s, d, p, axis=1 + i)
    return y, bias

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    output_shape = self.get_output_shape(x.channel_shape, constants=constants)
    self._build(x.channel_shape[-1], output_shape[-1])
    if self._kernel_size[0] > 1:
      x = x.mask_invalid()

    values, bias = self._layer(x.values, self._paddings)
    if x.shape[1] == 0:
      values = values[:, :0]
      mask = mx.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE)
    else:
      mask = compute_conv_transpose_mask(
          x.mask,
          self._kernel_size[0],
          self._strides[0],
          self._dilation_rate[0],
          self._paddings[0],
      )
    return types.Sequence(self._add_bias_and_activate(values, bias), mask)

  @override
  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training
    output_shape = self.get_output_shape(x.channel_shape, constants=constants)
    self._build(x.channel_shape[-1], output_shape[-1])
    if self._kernel_size[0] > 1:
      x = x.mask_invalid()

    step_paddings = (PaddingMode.VALID.value,) + self._paddings[1:]
    values, bias = self._layer(x.values, step_paddings)
    mask = compute_conv_transpose_mask(
        x.mask,
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
    )

    if buf_w := self._buffer_width:
      time = x.shape[1]
      pad_width = [(0, 0)] * values.ndim
      pad_width[1] = (0, values.shape[1] - buf_w)
      state_padded = mx.pad(
          cast(mx.array, state), pad_width, constant_values=0.0
      )
      values = values + state_padded
      output_samples = self._strides[0] * time
      state = values[:, output_samples:]
      values = values[:, :output_samples]

    return (
        types.Sequence(self._add_bias_and_activate(values, bias), mask),
        state,
    )


class Conv1DTranspose(
    BaseConvTranspose, spec.Conv1DTranspose[types.Sequence, types.ShapeDType]
):
  """A 1D transpose convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv1DTranspose.Config):
    """Configuration for Conv1DTranspose."""

    filters: int
    kernel_size: int
    strides: int = 1
    dilation_rate: int = 1
    # Padding mode for the time dimension ('valid', 'same', 'causal', or
    # 'semicausal_full'). Streamable only when 'causal'.
    padding: types.PaddingModeString = PaddingMode.VALID.value
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[mx.array], mx.array] | None = None
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(
          self, 'padding', _validate_transpose_time_padding(self.padding)
      )
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')

    @override
    def make(self) -> 'Conv1DTranspose':
      return Conv1DTranspose(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def _paddings(
      self,
  ) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          'Conv1DTranspose requires rank 3 input got:'
          f' {(None, None) + input_shape}'
      )
    if input_shape[0] % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_shape[0]}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    return (self.config.filters,)


class Conv2DTranspose(
    BaseConvTranspose, spec.Conv2DTranspose[types.Sequence, types.ShapeDType]
):
  """A 2D transpose convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv2DTranspose.Config):
    """Configuration for Conv2DTranspose."""

    filters: int
    # Kernel size as an int or (time, spatial) 2-tuple.
    kernel_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # Padding mode for the time dimension ('valid', 'same', 'causal', or
    # 'semicausal_full'). Streamable only when 'causal'.
    time_padding: types.PaddingModeString = PaddingMode.VALID.value
    # Padding mode ('valid', 'same', 'causal', or 'semicausal_full') or
    # explicit (pad_left, pad_right) 2-tuple for the spatial dimension.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        PaddingMode.SAME.value
    )
    groups: int = 1
    use_bias: bool = True
    activation: Callable[[mx.array], mx.array] | None = None
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(
          self,
          'time_padding',
          _validate_transpose_time_padding(self.time_padding),
      )
      object.__setattr__(
          self,
          'spatial_padding',
          _validate_transpose_padding(self.spatial_padding),
      )
      object.__setattr__(
          self, 'kernel_size', utils.normalize_2tuple(self.kernel_size)
      )
      object.__setattr__(self, 'strides', utils.normalize_2tuple(self.strides))
      object.__setattr__(
          self, 'dilation_rate', utils.normalize_2tuple(self.dilation_rate)
      )
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple(self.kernel_size, 'kernel_size')
      _validate_positive_tuple(self.strides, 'strides')
      _validate_positive_tuple(self.dilation_rate, 'dilation_rate')

    @override
    def make(self) -> 'Conv2DTranspose':
      return Conv2DTranspose(self)

  config: Config

  def __init__(self, config: Config):
    super().__init__()
    self.config = config

  @property
  @override
  def _paddings(
      self,
  ) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.time_padding, self.config.spatial_padding)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    del constants
    input_shape = tuple(input_shape)
    if len(input_shape) != 2 or input_shape[0] < 0 or input_shape[1] <= 0:
      raise ValueError(
          'Conv2DTranspose requires rank 4 input got:'
          f' {(None, None) + input_shape}'
      )
    if input_shape[1] % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_shape[1]}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    spatial_output_size = _compute_conv_transpose_output_length(
        input_shape[0],
        self._kernel_size[1],
        self._strides[1],
        dilation_rate=self._dilation_rate[1],
        padding=self.config.spatial_padding,
    )
    return (spatial_output_size, self.config.filters)
