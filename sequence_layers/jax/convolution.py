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
"""Convolution layers."""

import abc
import dataclasses
import fractions
import math
import typing
from typing import Callable, Protocol, Sequence as TypingSequence, override

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import meta
from sequence_layers.jax import normalization
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import typing as jt
from sequence_layers.jax import utils
from sequence_layers.jax._src import dataclass_repr
from sequence_layers.jax._src import types
from sequence_layers.specs._src import convolution as spec

__all__ = (
    # go/keep-sorted start
    'Conv1D',
    'Conv1DTranspose',
    'Conv2D',
    'Conv2DTranspose',
    'Conv3D',
    'ConvArrayConstraintFactory',
    'DepthwiseConv1D',
    'DynamicDepthwiseConv1D',
    'MakeableArrayConstraintModule',
    'SeparableConv1D',
    'SincFilter1D',
    'SincFilter1DTranspose',
    # go/keep-sorted end
)


class MakeableArrayConstraintModule(Protocol):
  """A Makeable nn.Module for applying array constraints.

  The nn.Module that is returned should have a
  `def __call__(x: jax.Array, axis: Sequence[int] | None = None) -> jax.Array`
   method which applies the array constraints to the provided axes.
  """

  def make(self, name: str | None = None) -> nn.Module:
    raise NotImplementedError()


@dataclasses.dataclass(frozen=True)
class ConvArrayConstraintFactory(dataclass_repr.DataclassReprMixin):
  """Factory for array constraints for convolution.

  For example, these constraints can support quantization of inputs,
  the convolution kernel, and the output of the convolution.
  """

  weight_factory: MakeableArrayConstraintModule | None = None
  input_factory: MakeableArrayConstraintModule | None = None
  output_factory: MakeableArrayConstraintModule | None = None


def _compute_conv_mask_logical(
    mask: types.MaskT,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    use_logical_or: bool,
) -> types.MaskT:
  """Computes the mask resulting from applying a "logical AND" masking rule.

  Args:
    mask: The input mask.
    kernel_size: The kernel size in the time dimension.
    stride: The stride in the time dimension.
    dilation_rate: The dilation rate in the time dimension.
    use_logical_or: When False (default), an AND mask is computed. When True, an
      OR mask is used instead.

  Returns:
    The mask resulting from applying a VALID-like "logical AND" rule. If any
    input timestep in the receptive field of the convolution is invalid, then
    the output is considered invalid.
  """
  # TODO(b/273591446): Workaround for VMEM OOMs when applying convolutions or
  # framing to long mask sequences. Remove when fixed.
  # Discussion: https://chat.google.com/room/AAAAfoV82X8/o2AWMjKjdwY
  if dilation_rate == 1 and kernel_size % stride == 0:
    num_frames = mask.shape[1] // stride
    mask = mask[:, : num_frames * stride]
    mask_frames = jnp.reshape(mask, [mask.shape[0], num_frames, stride])

    if use_logical_or:
      mask = typing.cast(types.MaskT, jnp.max(mask_frames, axis=-1))
    else:
      mask = typing.cast(types.MaskT, jnp.min(mask_frames, axis=-1))

    kernel_size = kernel_size // stride
    stride = 1

  if use_logical_or:
    # Compute an OR operation over windows so any window overlapping with at
    # least some valid samples is considered valid.
    computation_fn = jax.lax.max
    init_value = False
  else:
    # Compute an AND operation over windows so any window with invalid samples
    # is considered invalid.
    computation_fn = jax.lax.min
    init_value = True

  mask = jax.lax.reduce_window(
      mask,
      init_value=init_value,
      computation=computation_fn,
      window_dimensions=(1, kernel_size),
      base_dilation=(1, 1),
      window_dilation=(1, dilation_rate),
      window_strides=(1, stride),
      padding='VALID',
  )
  return mask


def compute_conv_mask(
    mask: types.MaskT,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: tuple[int, int] | types.PaddingModeString,
    is_step: bool,
) -> types.MaskT:
  """Computes the output mask for a convolution-like operation.

  The formula for the output time dimension for a [b, t] mask is:

    effective_kernel_size = (kernel_size - 1) * dilation_rate + 1
    output_frames = ceil((t - effective_kernel_size + 1) / stride)

  If padding is 'causal_valid' or 'reverse_causal_valid', we assume that the
  mask has padding of `effective_kernel_size - 1` applied which ensures that the
  above formula is at least zero, because `t >= effective_kernel_size - 1`.

  Args:
    mask: The input [b, t] mask.
    kernel_size: The kernel size in the time dimension.
    stride: The stride in the time dimension.
    dilation_rate: The dilation rate in the time dimension.
    padding: The padding mode or a tuple of explicit padding amounts.
    is_step: If true, we assume effective_kernel_size - 1 timesteps of padding
      have been prepended to the mask.

  Returns:
    The output mask. [b, ceil((t - effective_kernel_size + 1) / stride)]
  """
  assert kernel_size >= 1
  assert stride >= 1
  assert dilation_rate >= 1

  explicit_padding = not isinstance(padding, str)
  if explicit_padding:
    if dilation_rate != 1:
      raise ValueError('Dilation and explicit padding is not supported.')
  else:
    padding = types.validate_padding(padding)

  # If we are stepping, the caller has prepended buffer_size frames of padding
  # to the mask.
  #
  # TODO(rryan): How does stride offset factor into this?
  #
  # To simulate the convolution this mask is associated with, we perform a valid
  # convolution on the mask with a kernel that selects the correct starting
  # timestep.
  if is_step:
    if explicit_padding or padding in (
        types.PaddingMode.SAME.value,
        types.PaddingMode.CAUSAL.value,
        types.PaddingMode.REVERSE_CAUSAL.value,
        types.PaddingMode.SEMICAUSAL.value,
    ):
      effective_kernel_size = utils.convolution_effective_kernel_size(
          kernel_size, dilation_rate
      )
      past_pad, future_pad = utils.convolution_explicit_padding(
          padding,
          kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
      )
      if past_pad + future_pad != effective_kernel_size - 1:
        raise ValueError(f'Padding {padding=} must sum to {kernel_size - 1}.')

      # A VALID convolution of the mask with the one-hot kernel
      # [0] * past_pad + [1] + [0] * future_pad and stride `stride` selects
      # mask[:, past_pad + i * stride] for each output frame i. Compute it with
      # a strided slice instead of a convolution, which avoids lowering to a
      # (depthwise) convolution on backends such as TFLite.
      stop = max(0, mask.shape[1] - future_pad)
      return mask[:, past_pad:stop:stride]
    else:
      assert padding in (
          types.PaddingMode.VALID.value,
          types.PaddingMode.CAUSAL_VALID.value,
          types.PaddingMode.REVERSE_CAUSAL_VALID.value,
      ), padding
      return _compute_conv_mask_logical(
          mask, kernel_size, stride, dilation_rate, use_logical_or=False
      )

  # All logic below concerns layer-wise mask calculation.
  assert not is_step

  if explicit_padding or padding in (
      types.PaddingMode.SAME.value,
      types.PaddingMode.CAUSAL.value,
      types.PaddingMode.REVERSE_CAUSAL.value,
      types.PaddingMode.SEMICAUSAL.value,
  ):
    if stride > 1:
      mask = mask[:, ::stride]
    return mask

  assert padding in (
      types.PaddingMode.VALID.value,
      types.PaddingMode.CAUSAL_VALID.value,
      types.PaddingMode.REVERSE_CAUSAL_VALID.value,
      types.PaddingMode.SEMICAUSAL_FULL.value,
  ), padding

  past_pad, future_pad = utils.convolution_explicit_padding(
      padding, kernel_size, stride, dilation_rate
  )
  # TODO(rryan): Fold this padding into the below reduce_window. Not sure if
  # this would introduce a bug in the workaround for b/273591446 below.
  mask = typing.cast(
      types.MaskT,
      jnp.pad(
          mask,
          [(0, 0), (past_pad, future_pad)],
          mode='constant',
          constant_values=padding == types.PaddingMode.CAUSAL_VALID.value,
      ),
  )

  return _compute_conv_mask_logical(
      mask,
      kernel_size,
      stride,
      dilation_rate,
      use_logical_or=(padding == types.PaddingMode.SEMICAUSAL_FULL.value),
  )


def compute_conv_initial_state(
    batch_size: int,
    input_spec: types.ShapeDType,
    buffer_width: int,
    padding: types.PaddingModeString | tuple[int, int],
    pad_value: complex | None = None,
) -> types.MaskedSequence:
  """Returns the initial state for a convolution layer."""
  match padding:
    case (
        types.PaddingMode.CAUSAL_VALID.value
        | types.PaddingMode.REVERSE_CAUSAL_VALID.value
        | types.PaddingMode.SEMICAUSAL_FULL.value
    ):
      mask = jnp.ones((batch_size, buffer_width), dtype=types.MASK_DTYPE)
    case (
        types.PaddingMode.CAUSAL.value
        | types.PaddingMode.REVERSE_CAUSAL.value
        | types.PaddingMode.SEMICAUSAL.value
    ):
      mask = jnp.zeros((batch_size, buffer_width), dtype=types.MASK_DTYPE)
    case _:
      raise ValueError(
          f'Stepwise processing is not supported with padding: {padding}'
      )
  values = jnp.full(
      (batch_size, buffer_width) + input_spec.shape,
      pad_value if pad_value is not None else 0.0,
      dtype=input_spec.dtype,
  )

  return types.MaskedSequence(values, mask)


def _compute_conv_transpose_output_length(
    time: int,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: types.PaddingModeString | tuple[int, int],
):
  """Returns the output time for a transpose convolution, matching Keras."""
  # Based on google3/third_party/py/tf_keras/utils/conv_utils.py.
  effective_kernel_size = utils.convolution_effective_kernel_size(
      kernel_size, dilation_rate
  )
  if not isinstance(padding, str):
    pad_left, pad_right = types.validate_explicit_padding(padding)
    dilated_time = max(0, (time - 1) * stride + 1)
    return max(
        0, dilated_time + pad_left + pad_right - effective_kernel_size + 1
    )

  padding = types.validate_padding(padding)

  match padding:
    case (
        types.PaddingMode.SAME.value
        | types.PaddingMode.CAUSAL.value
        | types.PaddingMode.SEMICAUSAL_FULL.value
    ):
      output_time = time * stride
    case types.PaddingMode.VALID.value:
      output_time = time * stride + max(effective_kernel_size - stride, 0)
    case _:
      raise ValueError(f'Unsupported padding mode: {padding}')

  return output_time


def transpose_conv_explicit_padding(
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: types.PaddingModeString | tuple[int, int],
) -> tuple[int, int]:
  """Returns the explicit padding for the desired transpose convolution mode."""
  if not isinstance(padding, str):
    return types.validate_explicit_padding(padding)

  effective_kernel_size = utils.convolution_effective_kernel_size(
      kernel_size, dilation_rate
  )

  match padding:
    case types.PaddingMode.VALID.value:
      pad_amount = (
          effective_kernel_size
          + stride
          - 2
          + max(effective_kernel_size - stride, 0)
      )
      pad_left = effective_kernel_size - 1
      pad_right = pad_amount - pad_left
    case types.PaddingMode.CAUSAL.value:
      pad_amount = effective_kernel_size + stride - 2
      pad_left = effective_kernel_size - 1
      pad_right = pad_amount - pad_left
    case types.PaddingMode.SAME.value:
      pad_amount = effective_kernel_size + stride - 2
      if stride > effective_kernel_size - 1:
        pad_left = effective_kernel_size - 1
      else:
        pad_left = int(np.ceil(pad_amount / 2))
      pad_right = pad_amount - pad_left
    case types.PaddingMode.SEMICAUSAL_FULL.value:
      # Forward `semicausal_full` framing prepends `trim = max(K - S, 0)` zeros
      # on the left so `x[0]` sits at offset `K - S` of frame 0. An uncropped
      # transpose conv (`pad_left = K - 1`) starts `trim` samples earlier, so
      # subtracting `trim` from `K - 1` crops those front-padded samples while
      # `pad_amount = K + S - 2` produces `T * S` output timesteps.
      pad_amount = effective_kernel_size + stride - 2
      pad_left = min(stride - 1, effective_kernel_size - 1)
      pad_right = pad_amount - pad_left
    case _:
      raise ValueError(f'Unsupported padding: {padding}')

  return pad_left, pad_right


def transpose_conv_receptive_field_per_step(
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: types.PaddingModeString | tuple[int, int],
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
  # Shift in transposed conv kernel in the first step, i.e., the number of
  # kernel items are unused in the first step.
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
    padding: types.PaddingModeString | tuple[int, int],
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


def compute_conv_transpose_mask(
    mask: jax.Array,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: types.PaddingModeString,
) -> jax.Array:
  """Given an input mask, computes the output mask for a transpose convolution.

  Args:
    mask: The input [b, t] mask.
    kernel_size: The kernel size in the time dimension.
    stride: The stride in the time dimension.
    dilation_rate: The dilation rate of the transpose convolution.
    padding: The padding mode. One of 'valid', 'same', or 'causal'.

  Returns:
    The output mask. [b, t * stride + max(kernel_size - stride, 0)].
  """
  padding = types.validate_padding(padding)

  if padding in (
      types.PaddingMode.REVERSE_CAUSAL.value,
      types.PaddingMode.REVERSE_CAUSAL_VALID.value,
      types.PaddingMode.CAUSAL_VALID.value,
  ):
    raise ValueError(f'Unsupported padding mode: {padding}')

  if mask.shape[1] == 0:
    return mask

  effective_kernel_size = utils.convolution_effective_kernel_size(
      kernel_size, dilation_rate
  )

  if effective_kernel_size <= stride or padding in (
      types.PaddingMode.SAME.value,
      types.PaddingMode.CAUSAL.value,
  ):
    return jnp.repeat(mask, stride, axis=1)

  # If effective_kernel_size > stride, use an actual transpose convolution to
  # compute the mask.
  explicit_padding = transpose_conv_explicit_padding(
      kernel_size,
      stride,
      dilation_rate,
      padding,
  )

  # Convolve test_signal with an all-ones kernel of size kernel_size and mark
  # output positions with sum > 0.0 as valid:
  # - SEMICAUSAL_FULL (OR-mask): valid=1.0, invalid=0.0, so sum > 0.0 holds iff
  #   at least one valid input tap touches that output position.
  # - VALID (AND-mask): conv_general_dilated zero-pads past the right tensor
  #   boundary, so right-pad pad_frames = (effective_kernel_size - 1) // stride
  #   invalid frames first (and slice off pad_frames * stride trailing outputs)
  #   so physical array ends match explicit end-padding. Scoring valid taps as
  #   +1.0 and invalid taps as -kernel_size makes sum > 0.0 hold iff at least
  #   one valid tap and zero invalid taps touch that output position, ruling out
  #   both invalid-corrupted positions and 0-tap dilation holes.
  if padding == types.PaddingMode.SEMICAUSAL_FULL.value:
    test_signal = mask.astype(jnp.float32)
    pad_frames = 0
  else:
    pad_frames = (effective_kernel_size - 1) // stride
    padded_mask = jnp.pad(
        mask, [(0, 0), (0, pad_frames)], constant_values=False
    )
    test_signal = jnp.where(
        padded_mask,
        jnp.float32(1.0),
        jnp.float32(-kernel_size),
    )

  mask = jax.lax.conv_general_dilated(
      test_signal[:, :, jnp.newaxis],
      jnp.ones((kernel_size, 1, 1), dtype=jnp.float32),
      window_strides=(1,),
      padding=(explicit_padding,),
      lhs_dilation=(stride,),
      rhs_dilation=(dilation_rate,),
      dimension_numbers=('NHC', 'HIO', 'NHC'),
      feature_group_count=1,
      batch_group_count=1,
      precision=jax.lax.Precision.HIGHEST,
  )
  if pad_frames:
    mask = mask[:, : -pad_frames * stride]
  return jnp.squeeze(jnp.greater(mask, 0.0), -1)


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


def _validate_inexact_dtype(input_dtype: types.DType, layer_name: str) -> None:
  if not utils.is_inexact(input_dtype):
    raise ValueError(
        f'{layer_name} requires floating-point or complex input dtype, got'
        f' {input_dtype=}.'
    )


class BaseConv(types.SequenceLayer, metaclass=abc.ABCMeta):
  """Shared base logic for convolution layers."""

  @property
  @abc.abstractmethod
  def _kernel_size(self) -> tuple[int, ...]:
    pass

  @property
  @abc.abstractmethod
  def _strides(self) -> tuple[int, ...]:
    pass

  @property
  @abc.abstractmethod
  def _dilation_rate(self) -> tuple[int, ...]:
    pass

  @property
  @abc.abstractmethod
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    pass

  @property
  @abc.abstractmethod
  def _use_bias(self) -> bool:
    pass

  @property
  @abc.abstractmethod
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    pass

  @property
  @abc.abstractmethod
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    pass

  @property
  def _preserves_zero_mask(self) -> bool:
    return (
        self._kernel_size[0] == 1
        and not self._use_bias
        and self._activation is None
        and (
            self._array_factory is None
            or (
                self._array_factory.input_factory is None
                and self._array_factory.output_factory is None
            )
        )
    )

  @property
  def supports_step(self) -> bool:
    return self._paddings[0] in (
        types.PaddingMode.CAUSAL_VALID.value,
        types.PaddingMode.REVERSE_CAUSAL_VALID.value,
        types.PaddingMode.CAUSAL.value,
        types.PaddingMode.REVERSE_CAUSAL.value,
        types.PaddingMode.SEMICAUSAL.value,
    )

  @property
  def block_size(self) -> int:
    return self._strides[0]

  @property
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self._strides[0])

  @property
  def input_latency(self) -> int:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )

    match self._paddings[0]:
      case (
          types.PaddingMode.CAUSAL_VALID.value
          | types.PaddingMode.CAUSAL.value
          | types.PaddingMode.SEMICAUSAL.value
      ):
        # Causal padding eliminates latency.
        return 0
      case (
          types.PaddingMode.REVERSE_CAUSAL_VALID.value
          | types.PaddingMode.REVERSE_CAUSAL.value
          | types.PaddingMode.SEMICAUSAL_FULL.value
      ):
        # Reverse causal introduces no past padding in layer-wise mode, so we
        # need a full effective_kernel_size kernel to compute the first output
        # layer-wise processing would produce. Since we do not count the current
        # input as part of the latency, the input latency is one smaller than
        # the effective kernel size.
        # Semicausal-full will pad zeros at the end of the sequence until the
        # kernel no longer overlaps with the sequence. This results in at most
        # the effective kernel size minus 1 zeros padded.
        return effective_kernel_size - 1
      case _:
        # Unsupported.
        return 0

  @property
  def output_latency(self) -> int:
    """Returns the output latency of this layer.

    Output latency is defined as the number of output timesteps before the
    step-wise output of the layer matches its layer-wise output.
    """
    match self._paddings[0]:
      case types.PaddingMode.SEMICAUSAL_FULL.value:
        # The semicausal-full padding has both left and right padding, which
        # requires a different output_latency for correct operations.
        # It only requires to wait for strides[0] - 1 samples, and the
        # output_ratio is also strides[0], which means the latency is 0.
        return 0
      case _:
        # Other cases are handled in the parent class.
        return super().output_latency

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )
    start = -utils.convolution_explicit_padding(
        self._paddings[0],
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
    )[0]
    end = start + effective_kernel_size - 1
    return {0: (start, end)}

  @property
  def _buffer_width(self) -> int:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )

    match self._paddings[0]:
      case types.PaddingMode.SEMICAUSAL.value:
        return max(effective_kernel_size - self._strides[0], 0)
      case (
          types.PaddingMode.REVERSE_CAUSAL.value
          | types.PaddingMode.REVERSE_CAUSAL_VALID.value
      ):
        return (
            (effective_kernel_size - 1) // self._strides[0] * self._strides[0]
        )
      case (
          types.PaddingMode.CAUSAL.value | types.PaddingMode.CAUSAL_VALID.value
      ):
        return effective_kernel_size - 1
      case _:
        raise NotImplementedError(
            f'Unsupported padding mode: {self._paddings[0]}'
        )

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    # Special case kernel_size 1 since it is stateless.
    if not (buffer_width := self._buffer_width):
      return ()

    # Input spec should be the non-time conv dimensions plus a channels
    # dimension.
    if len(input_spec.shape) != len(self._kernel_size):
      raise ValueError(
          f'{type(self).__name__} requires a rank 2 input spec, got:'
          f' {input_spec}.'
      )

    return compute_conv_initial_state(
        batch_size,
        input_spec,
        buffer_width,
        self._paddings[0],
    )

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    # In step mode, causal padding is handled by the state that is concatenated
    # below.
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
    # Mask the input if the effective kernel size is greater than 1.
    if effective_kernel_size > 1:
      x = x.mask_invalid()

    if buffer_width := self._buffer_width:
      # Concatenate the new frames with the previous buffer_width frames.
      state = state.concatenate(x)
    else:
      state = x

    # Compute the output for the current timestep.
    values = self._layer(
        state.values, padding=explicit_paddings, training=training
    )
    mask = compute_conv_mask(
        state.mask,
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
        is_step=True,
    )

    # Keep the trailing buffer_width samples for the next step.
    if buffer_width:
      state = state[:, -buffer_width:]
    else:
      state = ()

    # If the convolution has a time kernel size of 1 and preserves zero on
    # invalid frames then the output preserves the input mask state.
    result_type = type(x) if self._preserves_zero_mask else types.Sequence
    return result_type(values, mask), state

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      training: bool,
      constants: types.Constants | None = None,
  ):
    # Mask inputs if receptive field is greater than 1.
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
    values = self._layer(x.values, padding=explicit_paddings, training=training)
    mask = compute_conv_mask(
        x.mask,
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self._paddings[0],
        is_step=False,
    )
    # If the convolution has a time kernel size of 1 and preserves zero on
    # invalid frames then the output preserves the input mask state.
    result_type = type(x) if self._preserves_zero_mask else types.Sequence
    return result_type(values, mask)

  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T *S D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T *S D']:
    raise NotImplementedError()


def _weight_norm(module: nn.Module, weight: jax.Array, name: str) -> jax.Array:
  """Normalizes weight along the last dim https://arxiv.org/abs/1602.07868."""
  # TODO: b/330719129 - EMA(WN(w)) support similar to TF2 seanet.
  # http://google3/audio/ears/minimodal/seanet/layers/wrappers.py;l=36;rcl=530722248
  if module.is_initializing():
    # Based on tensorflow addon, which preserves the original scale.
    # http://google3/third_party/py/tensorflow_addons/layers/wrappers.py;l=181;rcl=509843210
    # FYI: in praxis this scale is initalized to 1.0.
    scale = module.param(
        name,
        lambda unused_key: jnp.linalg.norm(
            weight.reshape([-1, weight.shape[-1]]), axis=0
        ),
    )
  else:
    # Dummy initializer to avoid flax's eval_shape cost.
    scale = module.param(
        name, nn.initializers.zeros_init(), [weight.shape[-1]], weight.dtype
    )
  axis = list(range(weight.ndim - 1))
  scale = jnp.expand_dims(scale, axis)
  return scale * _l2_normalize(weight, axis)


def _l2_normalize(
    x: jax.Array, axis: int | TypingSequence[int] | None, eps: float = 1e-12
) -> jax.Array:
  """L2-normalize a Jax tensor along certain dimension."""
  return x * jax.lax.rsqrt((x * x).sum(axis=axis, keepdims=True) + eps)


def _apply_kernel_weight_constraints(
    module: nn.Module,
    kernel: jax.Array,
    use_weight_norm: bool,
    kernel_constraint: nn.Module | None,
    training: bool,
) -> jax.Array:
  """Applies weight normalization and kernel constraints."""
  if use_weight_norm and kernel_constraint is not None:
    raise ValueError('`use_weight_norm` and `kernel_constraint` are both set.')

  if use_weight_norm:
    kernel = _weight_norm(module, kernel, 'scale')
  elif kernel_constraint is not None:
    kernel = kernel_constraint(kernel, training=training)
  return kernel


class Conv1D(BaseConv, spec.Conv1D[types.Sequence, types.ShapeDType]):
  """A 1D strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv1D.Config):
    """Config for Conv1D."""

    filters: int
    kernel_size: int
    strides: int = 1
    dilation_rate: int = 1
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    groups: int = 1
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'padding', types.validate_padding(self.padding))
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')

    @override
    def make(self) -> 'Conv1D':
      return Conv1D(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @property
  @override
  def _kernel_size(self) -> tuple[int, ...]:
    return (self.config.kernel_size,)

  @property
  @override
  def _strides(self) -> tuple[int, ...]:
    return (self.config.strides,)

  @property
  @override
  def _dilation_rate(self) -> tuple[int, ...]:
    return (self.config.dilation_rate,)

  @property
  @override
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @property
  @override
  def _use_bias(self) -> bool:
    return self.config.use_bias

  @property
  @override
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    return self.config.activation

  @property
  @override
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    return None

  @nn.nowrap
  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          'Conv1D requires rank 3 input got: %s'
          % ([None, None] + list(input_shape))
      )
    if input_shape[0] % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_shape[0]}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    return (self.config.filters,)

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @nn.compact
  @override
  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T D']:
    assert len(padding) == 1, padding
    in_features = jnp.shape(x)[-1]
    if in_features % self.config.groups != 0:
      raise ValueError(
          f'Input features ({in_features}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    kernel_shape = (
        self.config.kernel_size,
        in_features // self.config.groups,
        self.config.filters,
    )
    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        projectable=True,
        axes_types=(meta.AxisType.FANIN, meta.AxisType.FANIN, None),
    )
    kernel = self.param(
        'kernel', kernel_init, kernel_shape, self.config.param_dtype
    )
    kernel = _apply_kernel_weight_constraints(
        self,
        kernel,
        self.config.use_weight_norm,
        self.kernel_constraint if self.config.kernel_constraint else None,
        training,
    )
    # One bias weight per output channel, shared between pixels.
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.config.filters,),
          self.config.param_dtype,
      )
    else:
      bias = None

    x, kernel, bias = nn.dtypes.promote_dtype(
        x, kernel, bias, dtype=self.config.compute_dtype
    )

    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=(self.config.strides,),
        padding=padding,
        lhs_dilation=(1,),
        rhs_dilation=(self.config.dilation_rate,),
        dimension_numbers=('NHC', 'HIO', 'NHC'),
        feature_group_count=self.config.groups,
        precision=self.config.precision,
    )

    if bias is not None:
      y = utils.bias_add(y, bias)

    if self.config.activation:
      y = self.config.activation(y)

    return y


class DepthwiseConv1D(
    BaseConv, spec.DepthwiseConv1D[types.Sequence, types.ShapeDType]
):
  """A 1D depthwise strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.DepthwiseConv1D.Config):
    """Config for DepthwiseConv1D."""

    kernel_size: int
    strides: int = 1
    depth_multiplier: int = 1
    dilation_rate: int = 1
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None
    array_factory: ConvArrayConstraintFactory = ConvArrayConstraintFactory()

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'padding', types.validate_padding(self.padding))
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.depth_multiplier,), 'depth_multiplier')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')

    @override
    def make(self) -> 'DepthwiseConv1D':
      return DepthwiseConv1D(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @property
  @override
  def _kernel_size(self) -> tuple[int, ...]:
    return (self.config.kernel_size,)

  @property
  @override
  def _strides(self) -> tuple[int, ...]:
    return (self.config.strides,)

  @property
  @override
  def _dilation_rate(self) -> tuple[int, ...]:
    return (self.config.dilation_rate,)

  @property
  @override
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @property
  @override
  def _use_bias(self) -> bool:
    return self.config.use_bias

  @property
  @override
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    return self.config.activation

  @property
  @override
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    return self.config.array_factory

  @nn.nowrap
  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          'Conv1D requires rank 3 input got: %s'
          % ([None, None] + list(input_shape))
      )
    return (input_shape[0] * self.config.depth_multiplier,)

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @nn.compact
  @override
  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T D']:
    assert len(padding) == 1, padding
    in_features = jnp.shape(x)[-1]
    out_features = in_features * self.config.depth_multiplier
    kernel_shape = (self.config.kernel_size, 1, out_features)
    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        projectable=True,
        axes_types=(meta.AxisType.FANIN, meta.AxisType.FANIN, None),
    )
    kernel = self.param(
        'kernel', kernel_init, kernel_shape, self.config.param_dtype
    )
    if self.config.array_factory.weight_factory is not None:
      weight_compression_algorithm = (
          self.config.array_factory.weight_factory.make()
      )
      kernel = weight_compression_algorithm(kernel, (0, 1))
    kernel = _apply_kernel_weight_constraints(
        self,
        kernel,
        self.config.use_weight_norm,
        self.kernel_constraint if self.config.kernel_constraint else None,
        training,
    )
    # One bias weight per output channel, shared between pixels.
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (out_features,),
          self.config.param_dtype,
      )
    else:
      bias = None

    x, kernel, bias = nn.dtypes.promote_dtype(
        x, kernel, bias, dtype=self.config.compute_dtype
    )

    if self.config.array_factory.input_factory is not None:
      activation_compression_algorithm = (
          self.config.array_factory.input_factory.make(self.name)
      )
      x = activation_compression_algorithm(x)

    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=(self.config.strides,),
        padding=padding,
        lhs_dilation=(1,),
        rhs_dilation=(self.config.dilation_rate,),
        dimension_numbers=('NHC', 'HIO', 'NHC'),
        feature_group_count=in_features,
        precision=self.config.precision,
    )
    if self.config.array_factory.output_factory is not None:
      output_compression_algorithm = (
          self.config.array_factory.output_factory.make(
              (self.name or '') + 'output'
          )
      )
      y = output_compression_algorithm(y)

    if bias is not None:
      y = utils.bias_add(y, bias)

    if self.config.activation:
      y = self.config.activation(y)

    return y


class DynamicDepthwiseConv1D(types.Emitting):
  """A 1D depthwise convolution layer with time-varying, input-conditioned kernels.

  Applies a per-timestep depthwise (or grouped depthwise) 1D convolution over
  an input sequence `x` of shape `[B, T_in, C]` using a time-aligned kernel
  sequence of shape `[B, T_out, K, G]`, where `C % G == 0` (`G` groups, e.g.
  `G = num_heads` or `G = C`).

  Kernel taps are ordered chronologically matching `DepthwiseConv1D`: tap `0`
  corresponds to the oldest input timestep in the receptive field
  (`t_out * strides - (K - 1) * dilation_rate` for causal padding) and tap
  `K - 1` corresponds to the newest (`t_out * strides`).

  The kernel sequence is supplied either externally via `constants[kernel_name]`
  or computed from `x` by `kernel_layer`. Exactly one of `kernel_name` or
  `kernel_layer` must be set.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for DynamicDepthwiseConv1D."""

    # The width of the convolution kernel in the time dimension.
    kernel_size: int
    # A padding mode string or explicit (pad_left, pad_right) tuple.
    padding: types.PaddingModeString | tuple[int, int] = (
        types.PaddingMode.CAUSAL.value
    )
    # The stride of the convolution in the time dimension.
    strides: int = 1
    # The dilation rate of the convolution in the time dimension.
    dilation_rate: int = 1
    # Optional key in `constants` supplying a time-aligned `[B, T_out, K, G]`
    # kernel `Sequence`.
    kernel_name: str | None = None
    # Optional `SequenceLayerConfig` that computes the `[B, T_out, K, G]` kernel
    # `Sequence` directly from `x`.
    kernel_layer: types.SequenceLayerConfig | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # Optional sharding for the step state buffer.
    state_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')
      if isinstance(self.padding, str):
        object.__setattr__(
            self, 'padding', types.validate_padding(self.padding)
        )
      else:
        explicit_padding = types.validate_explicit_padding(self.padding)
        object.__setattr__(self, 'padding', explicit_padding)
        if self.dilation_rate != 1:
          raise ValueError('Dilation and explicit padding is not supported.')
        if sum(explicit_padding) != self.kernel_size - 1:
          raise ValueError(
              f'Explicit padding {explicit_padding} must sum to'
              f' {self.kernel_size - 1}.'
          )
      if (self.kernel_name is None) == (self.kernel_layer is None):
        raise ValueError(
            'Exactly one of `kernel_name` or `kernel_layer` must be set,'
            f' got {self.kernel_name=} and {self.kernel_layer=}.'
        )

    @override
    def make(self) -> 'DynamicDepthwiseConv1D':
      return DynamicDepthwiseConv1D(self, name=self.name)

  config: Config

  def setup(self):
    if (self.config.kernel_name is None) == (self.config.kernel_layer is None):
      raise ValueError(
          'Exactly one of `kernel_name` or `kernel_layer` must be set,'
          f' got {self.config.kernel_name=} and {self.config.kernel_layer=}.'
      )
    if self.config.kernel_layer is not None:
      self.kernel_layer = self.config.kernel_layer.make()

  @property
  def _conv_supports_step(self) -> bool:
    return self.config.padding in (
        types.PaddingMode.CAUSAL_VALID.value,
        types.PaddingMode.REVERSE_CAUSAL_VALID.value,
        types.PaddingMode.CAUSAL.value,
        types.PaddingMode.REVERSE_CAUSAL.value,
        types.PaddingMode.SEMICAUSAL.value,
    )

  @property
  def _conv_input_latency(self) -> int:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self.config.kernel_size, self.config.dilation_rate
    )
    match self.config.padding:
      case (
          types.PaddingMode.CAUSAL_VALID.value
          | types.PaddingMode.CAUSAL.value
          | types.PaddingMode.SEMICAUSAL.value
      ):
        return 0
      case (
          types.PaddingMode.REVERSE_CAUSAL_VALID.value
          | types.PaddingMode.REVERSE_CAUSAL.value
          | types.PaddingMode.SEMICAUSAL_FULL.value
      ):
        return effective_kernel_size - 1
      case _:
        return 0

  @property
  @override
  def supports_step(self) -> bool:
    if not self._conv_supports_step:
      return False
    if self.config.kernel_layer is not None:
      return (
          self.kernel_layer.supports_step
          and self.kernel_layer.input_latency == self._conv_input_latency
          and self.kernel_layer.output_ratio == self.output_ratio
      )
    return True

  @property
  @override
  def block_size(self) -> int:
    if self.config.kernel_layer is not None:
      return math.lcm(self.config.strides, self.kernel_layer.block_size)
    return self.config.strides

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1, self.config.strides)

  @property
  @override
  def input_latency(self) -> int:
    return self._conv_input_latency

  @property
  @override
  def output_latency(self) -> int:
    match self.config.padding:
      case types.PaddingMode.SEMICAUSAL_FULL.value:
        return 0
      case _:
        return super().output_latency

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    conv_rf = conv_receptive_field_per_step(
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
        self.config.padding,
    )
    if self.config.kernel_layer is None:
      return conv_rf

    kl_rf = self.kernel_layer.receptive_field_per_step
    conv_output_ratio = self.output_ratio
    kl_output_ratio = self.kernel_layer.output_ratio
    types.validate_receptive_field_per_step(conv_rf)
    types.validate_receptive_field_per_step(kl_rf)
    steps = range(math.lcm(len(conv_rf), len(kl_rf)))
    rf_per_step: dict[int, types.ReceptiveField] = {}
    for step in steps:
      rf_abs = utils.receptive_field_union(
          utils.receptive_field_at(conv_rf, conv_output_ratio, step),
          utils.receptive_field_at(kl_rf, kl_output_ratio, step),
      )
      if rf_abs is not None:
        offset = step // conv_output_ratio
        rf_per_step[step] = (rf_abs[0] - offset, rf_abs[1] - offset)
      else:
        rf_per_step[step] = None
    types.validate_receptive_field_per_step(rf_per_step)
    return rf_per_step

  @property
  def _buffer_width(self) -> int:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self.config.kernel_size, self.config.dilation_rate
    )
    match self.config.padding:
      case types.PaddingMode.SEMICAUSAL.value:
        return max(effective_kernel_size - self.config.strides, 0)
      case (
          types.PaddingMode.REVERSE_CAUSAL.value
          | types.PaddingMode.REVERSE_CAUSAL_VALID.value
      ):
        return (
            (effective_kernel_size - 1)
            // self.config.strides
            * self.config.strides
        )
      case (
          types.PaddingMode.CAUSAL.value | types.PaddingMode.CAUSAL_VALID.value
      ):
        return effective_kernel_size - 1
      case _:
        raise NotImplementedError(
            f'Unsupported padding mode: {self.config.padding}'
        )

  def _get_kernel_from_constants(
      self, constants: types.Constants | None
  ) -> types.Sequence:
    assert self.config.kernel_name is not None
    if constants is None:
      raise ValueError(
          f'{self} requires kernel {self.config.kernel_name!r} to be provided'
          ' via `constants`, got `constants=None`.'
      )
    kernel_seq = constants.get(self.config.kernel_name)
    if kernel_seq is None:
      raise ValueError(
          f'{self} expected {self.config.kernel_name!r} to be present in'
          f' `constants`, got keys: {list(constants.keys())}.'
      )
    if not isinstance(kernel_seq, types.Sequence):
      raise ValueError(
          f'{self} expected `constants[{self.config.kernel_name!r}]` to be a'
          f' `types.Sequence`, got {type(kernel_seq)}.'
      )
    return kernel_seq

  def _validate_kernel_channel_shape(
      self, input_channels: int, kernel_channel_shape: types.Shape
  ) -> None:
    if len(kernel_channel_shape) != 2:
      raise ValueError(
          f'{type(self).__name__} requires kernel Sequence with channel shape'
          ' (K, G) (rank 4 [B, T_out, K, G]), got channel_shape='
          f'{kernel_channel_shape}.'
      )
    k_dim, num_groups = kernel_channel_shape
    if k_dim != self.config.kernel_size:
      raise ValueError(
          f'{type(self).__name__} expected kernel size'
          f' {self.config.kernel_size}, got {k_dim}.'
      )
    if num_groups <= 0 or input_channels % num_groups != 0:
      raise ValueError(
          f'{type(self).__name__} requires input channels ({input_channels}) to'
          f' be divisible by kernel groups ({num_groups}).'
      )

  @nn.nowrap
  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          f'{type(self).__name__} requires rank 3 input [B, T, C], got:'
          f' {[None, None] + list(input_shape)}.'
      )
    if self.config.kernel_layer is not None:
      kernel_channel_shape = self.kernel_layer.get_output_shape(
          input_shape, constants=constants
      )
      self._validate_kernel_channel_shape(input_shape[0], kernel_channel_shape)
    elif constants is not None and self.config.kernel_name in constants:
      kernel_seq = self._get_kernel_from_constants(constants)
      self._validate_kernel_channel_shape(
          input_shape[0], kernel_seq.channel_shape
      )
    return input_shape

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    if self.config.kernel_layer is not None:
      kernel_dtype = self.kernel_layer.get_output_dtype(
          input_dtype, constants=constants
      )
    elif constants is not None and self.config.kernel_name in constants:
      kernel_dtype = self._get_kernel_from_constants(constants).dtype
    else:
      kernel_dtype = None
    if kernel_dtype is not None:
      _validate_inexact_dtype(kernel_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, kernel_dtype, dtype=self.config.compute_dtype
    )

  def _shard_conv_state(self, conv_state: types.Sequence) -> types.Sequence:
    if self.config.state_sharding is None:
      return conv_state
    return type(conv_state)(
        sharding_lib.shard(conv_state.values, self.config.state_sharding),
        conv_state.mask,
    )

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if len(input_spec.shape) != 1:
      raise ValueError(
          f'{type(self).__name__} requires a rank 1 channel spec, got:'
          f' {input_spec}.'
      )
    if buffer_width := self._buffer_width:
      conv_state = self._shard_conv_state(
          compute_conv_initial_state(
              batch_size,
              input_spec,
              buffer_width,
              self.config.padding,
          )
      )
    else:
      conv_state = ()

    if self.config.kernel_layer is not None:
      kl_state = self.kernel_layer.get_initial_state(
          batch_size, input_spec, training=training, constants=constants
      )
      return (conv_state, kl_state)
    return conv_state

  def _apply_dynamic_conv(
      self,
      x_buf: jax.Array,
      kernel_values: jax.Array,
      conv_mask: types.MaskT,
  ) -> jax.Array:
    """Computes dynamic depthwise conv via unrolled K-slice accumulation."""
    batch_size, buf_time, channels = x_buf.shape
    t_out = conv_mask.shape[1]
    k_size = self.config.kernel_size
    stride = self.config.strides
    dilation = self.config.dilation_rate

    if kernel_values.ndim != 4:
      raise ValueError(
          f'{type(self).__name__} requires rank 4 kernel [B, T_out, K, G], got'
          f' shape {kernel_values.shape}.'
      )
    if kernel_values.shape[0] != batch_size:
      raise ValueError(
          f'{type(self).__name__} kernel batch size ({kernel_values.shape[0]})'
          f' does not match input batch size ({batch_size}).'
      )
    if kernel_values.shape[1] != t_out:
      raise ValueError(
          f'{type(self).__name__} kernel time dimension'
          f' ({kernel_values.shape[1]}) does not match output time dimension'
          f' ({t_out}).'
      )
    self._validate_kernel_channel_shape(channels, kernel_values.shape[2:])

    x_buf, kernel_values = nn.dtypes.promote_dtype(
        x_buf, kernel_values, dtype=self.config.compute_dtype
    )
    if t_out == 0:
      return jnp.zeros((batch_size, 0, channels), dtype=x_buf.dtype)

    num_groups = kernel_values.shape[3]
    group_size = channels // num_groups
    x_grouped = jnp.reshape(
        x_buf, (batch_size, buf_time, num_groups, group_size)
    )
    acc: jax.Array | None = None
    for k in range(k_size):
      start = k * dilation
      stop = start + (t_out - 1) * stride + 1
      x_slice = x_grouped[:, start:stop:stride, :, :]
      w_k = kernel_values[:, :, k, :, jnp.newaxis]
      term = x_slice * w_k
      acc = term if acc is None else acc + term
    assert acc is not None
    return jnp.reshape(acc, (batch_size, t_out, channels))

  @types.check_step_with_emits
  @override
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    if self.config.kernel_layer is not None:
      conv_state, kl_state = state
      kernel_seq, kl_state, emits = self.kernel_layer.step_with_emits(
          x, kl_state, training=training, constants=constants
      )
    else:
      conv_state = state
      kl_state = ()
      kernel_seq = self._get_kernel_from_constants(constants)
      emits = ()

    effective_kernel_size = utils.convolution_effective_kernel_size(
        self.config.kernel_size, self.config.dilation_rate
    )
    if effective_kernel_size > 1:
      x = x.mask_invalid()

    if buffer_width := self._buffer_width:
      buf = conv_state.concatenate(x)
    else:
      buf = x

    conv_mask = compute_conv_mask(
        buf.mask,
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
        self.config.padding,
        is_step=True,
    )
    kernel_seq = kernel_seq.mask_invalid()
    y_values = self._apply_dynamic_conv(
        buf.values, kernel_seq.values, conv_mask
    )
    y_mask = utils.combine_mask(conv_mask, kernel_seq.mask)

    if buffer_width:
      new_conv_state = self._shard_conv_state(buf[:, -buffer_width:])
    else:
      new_conv_state = ()

    new_state = (
        (new_conv_state, kl_state)
        if self.config.kernel_layer is not None
        else new_conv_state
    )
    return types.Sequence(y_values, y_mask), new_state, emits

  @types.check_layer_with_emits
  @override
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    if self.config.kernel_layer is not None:
      kernel_seq, emits = self.kernel_layer.layer_with_emits(
          x, training=training, constants=constants
      )
    else:
      kernel_seq = self._get_kernel_from_constants(constants)
      emits = ()

    effective_kernel_size = utils.convolution_effective_kernel_size(
        self.config.kernel_size, self.config.dilation_rate
    )
    if effective_kernel_size > 1:
      x = x.mask_invalid()

    pad_left, pad_right = utils.convolution_explicit_padding(
        self.config.padding,
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
    )
    if pad_left or pad_right:
      x_values = jnp.pad(
          x.values,
          ((0, 0), (pad_left, pad_right), (0, 0)),
          mode='constant',
          constant_values=0,
      )
    else:
      x_values = x.values

    conv_mask = compute_conv_mask(
        x.mask,
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
        self.config.padding,
        is_step=False,
    )
    kernel_seq = kernel_seq.mask_invalid()
    y_values = self._apply_dynamic_conv(x_values, kernel_seq.values, conv_mask)
    y_mask = utils.combine_mask(conv_mask, kernel_seq.mask)
    return types.Sequence(y_values, y_mask), emits


class SeparableConv1D(BaseConv):
  """A 1D depthwise separable convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for SeparableConv1D."""

    filters: int
    kernel_size: int
    strides: int = 1
    depth_multiplier: int = 1
    dilation_rate: int = 1
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    depthwise_kernel_init: nn.initializers.Initializer = (
        nn.linear.default_kernel_init
    )
    pointwise_kernel_init: nn.initializers.Initializer = (
        nn.linear.default_kernel_init
    )
    depthwise_kernel_sharding: types.Sharding | None = None
    pointwise_kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    array_factory: ConvArrayConstraintFactory = ConvArrayConstraintFactory()

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'padding', types.validate_padding(self.padding))
      _validate_positive_tuple((self.filters,), 'filters')
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')
      if self.depth_multiplier < 1:
        # A depth_multiplier < 1 would otherwise silently build a zero-width
        # depthwise stage whose output is just the broadcast bias.
        raise ValueError(
            f'`depth_multiplier` must be >= 1, got {self.depth_multiplier}.'
        )
      if self.use_weight_norm and self.kernel_constraint is not None:
        raise ValueError(
            '`use_weight_norm` and `kernel_constraint` are both set.'
        )

    def make(self) -> 'SeparableConv1D':
      return SeparableConv1D(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.depthwise_constraint = self.config.kernel_constraint.make()
      self.pointwise_constraint = self.config.kernel_constraint.make()

  @property
  def _kernel_size(self) -> tuple[int, ...]:
    return (self.config.kernel_size,)

  @property
  def _strides(self) -> tuple[int, ...]:
    return (self.config.strides,)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    return (self.config.dilation_rate,)

  @property
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @property
  def _use_bias(self) -> bool:
    return self.config.use_bias

  @property
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    return self.config.activation

  @property
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    return self.config.array_factory

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if len(input_shape) != 1 or input_shape[0] <= 0:
      raise ValueError(
          'SeparableConv1D requires rank 1 spatial input (got input_shape=%s)'
          % (input_shape,)
      )
    return (self.config.filters,)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @nn.compact
  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T D']:
    assert len(padding) == 1, padding
    in_features = jnp.shape(x)[-1]

    # 1. Depthwise
    depthwise_out_features = in_features * self.config.depth_multiplier
    depthwise_kernel_shape = (
        self.config.kernel_size,
        1,
        depthwise_out_features,
    )
    depthwise_kernel_init = utils.shard_initializer(
        self.config.depthwise_kernel_init,
        self.config.depthwise_kernel_sharding,
        projectable=True,
        axes_types=(meta.AxisType.FANIN, meta.AxisType.FANIN, None),
    )
    depthwise_kernel = self.param(
        'depthwise_kernel',
        depthwise_kernel_init,
        depthwise_kernel_shape,
        self.config.param_dtype,
    )

    # 2. Pointwise
    pointwise_kernel_shape = (1, depthwise_out_features, self.config.filters)
    pointwise_kernel_init = utils.shard_initializer(
        self.config.pointwise_kernel_init,
        self.config.pointwise_kernel_sharding,
        projectable=True,
        axes_types=(meta.AxisType.FANIN, meta.AxisType.FANIN, None),
    )
    pointwise_kernel = self.param(
        'pointwise_kernel',
        pointwise_kernel_init,
        pointwise_kernel_shape,
        self.config.param_dtype,
    )

    # Array Factory Constraints on Weights
    if self.config.array_factory.weight_factory is not None:
      depthwise_weight_compression = (
          self.config.array_factory.weight_factory.make(
              name='depthwise_weight_compression'
          )
      )
      depthwise_kernel = depthwise_weight_compression(
          depthwise_kernel, tuple(range(depthwise_kernel.ndim - 1))
      )
      pointwise_weight_compression = (
          self.config.array_factory.weight_factory.make(
              name='pointwise_weight_compression'
          )
      )
      pointwise_kernel = pointwise_weight_compression(
          pointwise_kernel, tuple(range(pointwise_kernel.ndim - 1))
      )

    # Weight Normalization / Constraints
    if self.config.use_weight_norm:
      depthwise_kernel = _weight_norm(self, depthwise_kernel, 'depthwise_scale')
      pointwise_kernel = _weight_norm(self, pointwise_kernel, 'pointwise_scale')
    elif self.config.kernel_constraint is not None:
      depthwise_kernel = self.depthwise_constraint(
          depthwise_kernel, training=training
      )
      pointwise_kernel = self.pointwise_constraint(
          pointwise_kernel, training=training
      )

    # Bias
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.config.filters,),
          self.config.param_dtype,
      )
    else:
      bias = None

    # Promote dtypes
    x, depthwise_kernel, pointwise_kernel, bias = nn.dtypes.promote_dtype(
        x,
        depthwise_kernel,
        pointwise_kernel,
        bias,
        dtype=self.config.compute_dtype,
    )

    # Array Factory Constraints on Inputs
    if self.config.array_factory.input_factory is not None:
      input_compression_algorithm = (
          self.config.array_factory.input_factory.make(self.name)
      )
      x = input_compression_algorithm(x)

    # Depthwise Conv
    y_depthwise = jax.lax.conv_general_dilated(
        x,
        depthwise_kernel,
        window_strides=(self.config.strides,),
        padding=padding,
        lhs_dilation=(1,),
        rhs_dilation=(self.config.dilation_rate,),
        dimension_numbers=('NHC', 'HIO', 'NHC'),
        feature_group_count=in_features,
        precision=self.config.precision,
    )

    # Pointwise Conv
    y = jax.lax.conv_general_dilated(
        y_depthwise,
        pointwise_kernel,
        window_strides=(1,),
        padding='VALID',
        lhs_dilation=(1,),
        rhs_dilation=(1,),
        dimension_numbers=('NHC', 'HIO', 'NHC'),
        feature_group_count=1,
        precision=self.config.precision,
    )

    # Array Factory Constraints on Outputs
    if self.config.array_factory.output_factory is not None:
      output_compression_algorithm = (
          self.config.array_factory.output_factory.make(
              (self.name or '') + 'output'
          )
      )
      y = output_compression_algorithm(y)

    if bias is not None:
      y = utils.bias_add(y, bias)

    if self.config.activation:
      y = self.config.activation(y)

    return y


class Conv2D(BaseConv, spec.Conv2D[types.Sequence, types.ShapeDType]):
  """A 2D strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv2D.Config):
    """Config for Conv2D."""

    filters: int
    kernel_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # A padding mode string determining how to pad the time dimension of the
    # convolution. Conv2D is only streamable if time_padding is 'causal_valid'
    # 'reverse_causal_valid', 'causal', or 'reverse_causal'.
    time_padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # A padding mode string or explicit padding values determining how to pad
    # the spatial dimension of the convolution.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        types.PaddingMode.SAME.value
    )
    groups: int = 1
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None
    array_factory: ConvArrayConstraintFactory = ConvArrayConstraintFactory()

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(
          self, 'time_padding', types.validate_padding(self.time_padding)
      )
      if isinstance(self.spatial_padding, str):
        object.__setattr__(
            self,
            'spatial_padding',
            types.validate_padding(self.spatial_padding),
        )
      else:
        object.__setattr__(
            self,
            'spatial_padding',
            types.validate_explicit_padding(self.spatial_padding),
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
      return Conv2D(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @property
  @override
  def _kernel_size(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.kernel_size, tuple)
        and len(self.config.kernel_size) == 2
    ), self.config.kernel_size
    return typing.cast(tuple[int, ...], self.config.kernel_size)

  @property
  @override
  def _strides(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.strides, tuple) and len(self.config.strides) == 2
    ), self.config.strides
    return typing.cast(tuple[int, ...], self.config.strides)

  @property
  @override
  def _dilation_rate(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.dilation_rate, tuple)
        and len(self.config.dilation_rate) == 2
    ), self.config.dilation_rate
    return typing.cast(tuple[int, ...], self.config.dilation_rate)

  @property
  @override
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.time_padding, self.config.spatial_padding)

  @property
  @override
  def _use_bias(self) -> bool:
    return self.config.use_bias

  @property
  @override
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    return self.config.activation

  @property
  @override
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    return self.config.array_factory

  @nn.nowrap
  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if len(input_shape) != 2 or input_shape[0] < 0 or input_shape[1] <= 0:
      raise ValueError(
          'Conv2D requires rank 4 input got:'
          f' {(None, None) + tuple(input_shape)}'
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
    return (
        spatial_output_size,
        self.config.filters,
    )

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @nn.compact
  @override
  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T H D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T H D']:
    assert len(padding) == 2, padding
    in_features = jnp.shape(x)[-1]
    if in_features % self.config.groups != 0:
      raise ValueError(
          f'Input features ({in_features}) must be divisible by groups'
          f' ({self.config.groups}).'
      )

    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.kernel_size, tuple)
        and len(self.config.kernel_size) == 2
    )
    assert (
        isinstance(self.config.strides, tuple) and len(self.config.strides) == 2
    )
    assert (
        isinstance(self.config.dilation_rate, tuple)
        and len(self.config.dilation_rate) == 2
    )

    kernel_shape = self.config.kernel_size + (
        in_features // self.config.groups,
        self.config.filters,
    )
    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        projectable=True,
        axes_types=(
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            None,
        ),
    )
    kernel = self.param(
        'kernel', kernel_init, kernel_shape, self.config.param_dtype
    )
    if self.config.array_factory.weight_factory is not None:
      weight_compression_algorithm = (
          self.config.array_factory.weight_factory.make()
      )
      kernel = weight_compression_algorithm(
          kernel, tuple(range(kernel.ndim - 1))
      )
    kernel = _apply_kernel_weight_constraints(
        self,
        kernel,
        self.config.use_weight_norm,
        self.kernel_constraint if self.config.kernel_constraint else None,
        training,
    )
    # One bias weight per output channel, shared between pixels.
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.config.filters,),
          self.config.param_dtype,
      )
    else:
      bias = None

    x, kernel, bias = nn.dtypes.promote_dtype(
        x, kernel, bias, dtype=self.config.compute_dtype
    )

    if self.config.array_factory.input_factory is not None:
      input_compression_algorithm = (
          self.config.array_factory.input_factory.make(self.name)
      )
      x = input_compression_algorithm(x)

    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=self._strides,
        padding=padding,
        lhs_dilation=(1, 1),
        rhs_dilation=self._dilation_rate,
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        feature_group_count=self.config.groups,
        precision=self.config.precision,
    )

    if self.config.array_factory.output_factory is not None:
      output_compression_algorithm = (
          self.config.array_factory.output_factory.make(
              (self.name or '') + 'output'
          )
      )
      y = output_compression_algorithm(y)

    if bias is not None:
      y = utils.bias_add(y, bias)

    if self.config.activation:
      y = self.config.activation(y)

    return y


class Conv3D(BaseConv):
  """A 3D strided or dilated convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for Conv3D."""

    filters: int
    kernel_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # A padding mode string determining how to pad the time dimension of the
    # convolution. Conv3D is only streamable if time_padding is 'causal_valid'
    # 'reverse_causal_valid', 'causal', or 'reverse_causal'.
    time_padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # A padding mode string or explicit padding values determining how to pad
    # the spatial dimensions of the convolution.
    spatial_padding: tuple[
        types.PaddingModeString | tuple[int, int],
        types.PaddingModeString | tuple[int, int],
    ] = (types.PaddingMode.SAME.value, types.PaddingMode.SAME.value)
    groups: int = 1
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(
          self, 'time_padding', types.validate_padding(self.time_padding)
      )
      if len(self.spatial_padding) != 2:
        raise ValueError(
            'Conv3D expects 2 spatial padding modes got:'
            f' {self.spatial_padding}'
        )

      object.__setattr__(
          self,
          'spatial_padding',
          tuple(
              types.validate_padding(s)
              if isinstance(s, str)
              else types.validate_explicit_padding(s)
              for s in self.spatial_padding
          ),
      )
      object.__setattr__(
          self, 'kernel_size', utils.normalize_3tuple(self.kernel_size)
      )
      object.__setattr__(self, 'strides', utils.normalize_3tuple(self.strides))
      object.__setattr__(
          self, 'dilation_rate', utils.normalize_3tuple(self.dilation_rate)
      )
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple(self.kernel_size, 'kernel_size')
      _validate_positive_tuple(self.strides, 'strides')
      _validate_positive_tuple(self.dilation_rate, 'dilation_rate')

    def make(self) -> 'Conv3D':
      return Conv3D(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @property
  def _kernel_size(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.kernel_size, tuple)
        and len(self.config.kernel_size) == 3
    ), self.config.kernel_size
    return typing.cast(tuple[int, ...], self.config.kernel_size)

  @property
  def _strides(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.strides, tuple) and len(self.config.strides) == 3
    ), self.config.strides
    return typing.cast(tuple[int, ...], self.config.strides)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.dilation_rate, tuple)
        and len(self.config.dilation_rate) == 3
    ), self.config.dilation_rate
    return typing.cast(tuple[int, ...], self.config.dilation_rate)

  @property
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.time_padding,) + self.config.spatial_padding

  @property
  def _use_bias(self) -> bool:
    return self.config.use_bias

  @property
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    return self.config.activation

  @property
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    return None

  @nn.nowrap
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if (
        len(input_shape) != 3
        or input_shape[0] < 0
        or input_shape[1] < 0
        or input_shape[2] <= 0
    ):
      raise ValueError(
          'Conv3D requires rank 5 input got:'
          f' {(None, None) + tuple(input_shape)}'
      )
    if input_shape[2] % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_shape[2]}) must be divisible by groups'
          f' ({self.config.groups}).'
      )
    spatial_output_sizes = [
        utils.convolution_padding_output_size(
            input_shape[i],
            self.config.spatial_padding[i],
            kernel_size=self._kernel_size[1 + i],
            stride=self._strides[1 + i],
            dilation_rate=self._dilation_rate[1 + i],
        )
        for i in range(2)
    ]

    return tuple(spatial_output_sizes) + (self.config.filters,)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @nn.compact
  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T H W D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T H W D']:
    assert len(padding) == 3, padding
    in_features = jnp.shape(x)[-1]
    if in_features % self.config.groups != 0:
      raise ValueError(
          f'Input features ({in_features}) must be divisible by groups'
          f' ({self.config.groups}).'
      )

    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.kernel_size, tuple)
        and len(self.config.kernel_size) == 3
    )
    assert (
        isinstance(self.config.strides, tuple) and len(self.config.strides) == 3
    )
    assert (
        isinstance(self.config.dilation_rate, tuple)
        and len(self.config.dilation_rate) == 3
    )

    kernel_shape = self.config.kernel_size + (
        in_features // self.config.groups,
        self.config.filters,
    )
    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        projectable=True,
        axes_types=(
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            None,
        ),
    )
    kernel = self.param(
        'kernel', kernel_init, kernel_shape, self.config.param_dtype
    )
    kernel = _apply_kernel_weight_constraints(
        self,
        kernel,
        self.config.use_weight_norm,
        self.kernel_constraint if self.config.kernel_constraint else None,
        training,
    )
    # One bias weight per output channel, shared between channels.
    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.config.filters,),
          self.config.param_dtype,
      )
    else:
      bias = None

    x, kernel, bias = nn.dtypes.promote_dtype(
        x, kernel, bias, dtype=self.config.compute_dtype
    )

    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=self.config.strides,
        padding=padding,
        lhs_dilation=(1, 1, 1),
        rhs_dilation=self.config.dilation_rate,
        dimension_numbers=('NTHWC', 'THWIO', 'NTHWC'),
        feature_group_count=self.config.groups,
        precision=self.config.precision,
    )

    if bias is not None:
      y = utils.bias_add(y, bias)

    if self.config.activation:
      y = self.config.activation(y)

    return y


class Conv1DTranspose(
    types.SequenceLayer,
    spec.Conv1DTranspose[types.Sequence, types.ShapeDType],
):
  """A 1D transpose convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv1DTranspose.Config):
    """Config for Conv1DTranspose."""

    filters: int
    kernel_size: int
    strides: int = 1
    dilation_rate: int = 1
    # The padding mode for the time dimension. Only 'valid', 'causal', or 'same'
    # is supported. Only streamable when using 'causal'.
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    groups: int = 1
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(self, 'padding', types.validate_padding(self.padding))

      if self.padding in (
          types.PaddingMode.REVERSE_CAUSAL.value,
          types.PaddingMode.REVERSE_CAUSAL_VALID.value,
          types.PaddingMode.CAUSAL_VALID.value,
      ):
        raise ValueError(f'Unsupported padding mode: {self.padding}')
      _validate_conv_groups(self.filters, self.groups)
      _validate_positive_tuple((self.kernel_size,), 'kernel_size')
      _validate_positive_tuple((self.strides,), 'strides')
      _validate_positive_tuple((self.dilation_rate,), 'dilation_rate')

    @override
    def make(self) -> 'Conv1DTranspose':
      return Conv1DTranspose(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @property
  @override
  def supports_step(self) -> bool:
    return self.config.padding == types.PaddingMode.CAUSAL.value

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self.config.strides, 1)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return transpose_conv_receptive_field_per_step(
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
        self.config.padding,
    )

  @nn.nowrap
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

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @property
  def _buffer_width(self) -> int:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self.config.kernel_size, self.config.dilation_rate
    )
    return max(0, effective_kernel_size - self.config.strides)

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if buffer_width := self._buffer_width:
      output_spec = self.get_output_spec(input_spec, constants=constants)
      return jnp.zeros(
          (batch_size, buffer_width) + output_spec.shape,
          dtype=output_spec.dtype,
      )
    else:
      return ()

  @nn.compact
  def _layer(
      self,
      x: jax.Array,
      explicit_padding: tuple[int, int],
      training: bool = False,
  ) -> tuple[jax.Array, jax.Array | None]:
    if x.ndim != 3:
      raise ValueError(f'Expected 3 dimension input. Got: {x.shape}')
    input_channels = x.shape[2]

    if input_channels % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_channels}) must be divisible by groups'
          f' ({self.config.groups}).'
      )

    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        projectable=True,
        axes_types=(meta.AxisType.FANIN, meta.AxisType.FANIN, None),
    )

    kernel_shape = (
        self.config.kernel_size,
        input_channels // self.config.groups,
        self.config.filters,
    )
    kernel = self.param(
        'kernel', kernel_init, kernel_shape, self.config.param_dtype
    )
    kernel = _apply_kernel_weight_constraints(
        self,
        kernel,
        self.config.use_weight_norm,
        self.kernel_constraint if self.config.kernel_constraint else None,
        training=training,
    )

    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.config.filters,),
          self.config.param_dtype,
      )
    else:
      bias = None

    x, kernel, bias = nn.dtypes.promote_dtype(
        x, kernel, bias, dtype=self.config.compute_dtype
    )

    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=(1,),
        padding=(explicit_padding,),
        lhs_dilation=(self.config.strides,),
        rhs_dilation=(self.config.dilation_rate,),
        dimension_numbers=('NHC', 'HIO', 'NHC'),
        feature_group_count=self.config.groups,
        batch_group_count=1,
        precision=self.config.precision,
    )

    # We apply bias and activation after overlap-adding with the state buffer.
    return y, bias

  @nn.nowrap
  @types.check_layer
  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Mask inputs if receptive field is greater than 1.
    if self.config.kernel_size > 1:
      x = x.mask_invalid()

    # Trim the last effective_kernel_size - stride samples since we don't
    # produce these in step mode (we can only produce stride samples at a time
    # in step mode, so we can't produce the final effective_kernel_size - stride
    # samples).

    explicit_padding = transpose_conv_explicit_padding(
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
        self.config.padding,
    )

    values, bias = self._layer(x.values, explicit_padding, training=training)
    if x.shape[1] == 0:
      values = values[:, :0]
      mask = jnp.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE)
    else:
      mask = compute_conv_transpose_mask(
          x.mask,
          self.config.kernel_size,
          self.config.strides,
          self.config.dilation_rate,
          self.config.padding,
      )

    if bias is not None:
      values = utils.bias_add(values, bias)

    if self.config.activation:
      values = self.config.activation(values)

    # Transpose convolution leaves padding with nonzero values.
    y = types.Sequence(values, mask)

    return y

  @types.check_step
  @nn.nowrap
  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    # Mask inputs if receptive field is greater than 1.
    if self.config.kernel_size > 1:
      x = x.mask_invalid()

    # Compute valid padding for step.
    explicit_padding = transpose_conv_explicit_padding(
        self.config.kernel_size,
        self.config.strides,
        self.config.dilation_rate,
        types.PaddingMode.VALID.value,
    )

    values, bias = self._layer(x.values, explicit_padding, training=training)
    if x.shape[1] == 0:
      values = values[:, :0]
      mask = jnp.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE)
    else:
      mask = compute_conv_transpose_mask(
          x.mask,
          self.config.kernel_size,
          self.config.strides,
          self.config.dilation_rate,
          self.config.padding,
      )

      if self._buffer_width:
        time = x.shape[1]

        # Pad the state to extend it to the length of the layer output.
        # output_time is at least kernel_size and buffer_width is at most
        # kernel_size - 1, so output_time - buffer_width is positive.
        state = jnp.pad(
            state, [[0, 0], [0, values.shape[1] - self._buffer_width], [0, 0]]
        )

        # Overlap-add outputs from previous timesteps into values.
        values = values + state

        # Stride samples are "ready" for output after one timestep, so the
        # number of output samples for the block is stride * time.
        output_samples = self.config.strides * time

        # We need to store (effective_kernel_size - stride) samples for future
        # steps, since their value depends on future inputs.
        values, state = jnp.split(values, [output_samples], axis=1)

    if bias is not None:
      values = utils.bias_add(values, bias)

    if self.config.activation:
      values = self.config.activation(values)

    # Transpose convolution leaves padding with nonzero values.
    return types.Sequence(values, mask), state


class Conv2DTranspose(
    types.SequenceLayer,
    spec.Conv2DTranspose[types.Sequence, types.ShapeDType],
):
  """A 2D transpose convolution layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conv2DTranspose.Config):
    """Configuration for Conv2DTranspose."""

    filters: int
    kernel_size: int | TypingSequence[int]
    strides: int | TypingSequence[int] = 1
    dilation_rate: int | TypingSequence[int] = 1
    # The padding mode for the time dimension. Only 'valid', 'causal', or 'same'
    # is supported. Only streamable when using 'causal'.
    time_padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # The padding mode for the spatial dimension. Only 'valid', 'causal',
    # 'same', or explicit padding is supported.
    spatial_padding: types.PaddingModeString | tuple[int, int] = (
        types.PaddingMode.SAME.value
    )
    groups: int = 1
    use_bias: bool = True

    use_weight_norm: bool = False
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional weight constraint to apply to the kernel.
    kernel_constraint: normalization.WeightNormalization.Config | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      object.__setattr__(
          self, 'time_padding', types.validate_padding(self.time_padding)
      )

      if self.time_padding in (
          types.PaddingMode.REVERSE_CAUSAL.value,
          types.PaddingMode.REVERSE_CAUSAL_VALID.value,
          types.PaddingMode.CAUSAL_VALID.value,
      ):
        raise ValueError(f'Unsupported padding mode: {self.time_padding}')
      if isinstance(self.spatial_padding, str):
        object.__setattr__(
            self,
            'spatial_padding',
            types.validate_padding(self.spatial_padding),
        )
        if self.spatial_padding in (
            types.PaddingMode.REVERSE_CAUSAL.value,
            types.PaddingMode.REVERSE_CAUSAL_VALID.value,
            types.PaddingMode.CAUSAL_VALID.value,
        ):
          raise ValueError(f'Unsupported padding mode: {self.spatial_padding}')
      else:
        object.__setattr__(
            self,
            'spatial_padding',
            types.validate_explicit_padding(self.spatial_padding),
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
      return Conv2DTranspose(self, name=self.name)

  config: Config

  def setup(self):
    if self.config.kernel_constraint:
      self.kernel_constraint = self.config.kernel_constraint.make()

  @property
  def _kernel_size(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.kernel_size, tuple)
        and len(self.config.kernel_size) == 2
    ), self.config.kernel_size
    return typing.cast(tuple[int, ...], self.config.kernel_size)

  @property
  def _strides(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.strides, tuple) and len(self.config.strides) == 2
    ), self.config.strides
    return typing.cast(tuple[int, ...], self.config.strides)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    # Config normalizes these for us in __post_init__.
    assert (
        isinstance(self.config.dilation_rate, tuple)
        and len(self.config.dilation_rate) == 2
    ), self.config.dilation_rate
    return typing.cast(tuple[int, ...], self.config.dilation_rate)

  @property
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.time_padding, self.config.spatial_padding)

  @property
  @override
  def supports_step(self) -> bool:
    return self.config.time_padding == types.PaddingMode.CAUSAL.value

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

  @nn.nowrap
  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    input_shape = tuple(input_shape)
    if len(input_shape) != 2 or input_shape[0] < 0 or input_shape[1] <= 0:
      raise ValueError(
          'Conv2DTranspose requires rank 4 input got:'
          f' {(None, None) + tuple(input_shape)}'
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
    return (
        spatial_output_size,
        self.config.filters,
    )

  @nn.nowrap
  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, self.config.param_dtype, dtype=self.config.compute_dtype
    )

  @property
  def _buffer_width(self) -> int:
    effective_kernel_size = utils.convolution_effective_kernel_size(
        self._kernel_size[0], self._dilation_rate[0]
    )
    return max(0, effective_kernel_size - self._strides[0])

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if buffer_width := self._buffer_width:
      output_spec = self.get_output_spec(input_spec, constants=constants)
      return jnp.zeros(
          (batch_size, buffer_width) + output_spec.shape,
          dtype=output_spec.dtype,
      )
    else:
      return ()

  @nn.compact
  def _layer(
      self,
      x: jax.Array,
      explicit_padding: tuple[tuple[int, int], tuple[int, int]],
      training: bool = False,
  ) -> tuple[jax.Array, jax.Array | None]:
    if x.ndim != 4:
      raise ValueError(f'Expected 4 dimension input. Got: {x.shape}')
    input_channels = x.shape[3]

    if input_channels % self.config.groups != 0:
      raise ValueError(
          f'Input features ({input_channels}) must be divisible by groups'
          f' ({self.config.groups}).'
      )

    kernel_init = utils.shard_initializer(
        self.config.kernel_init,
        self.config.kernel_sharding,
        projectable=True,
        axes_types=(
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            meta.AxisType.FANIN,
            None,
        ),
    )

    kernel_shape = self._kernel_size + (
        input_channels // self.config.groups,
        self.config.filters,
    )
    kernel = self.param(
        'kernel', kernel_init, kernel_shape, self.config.param_dtype
    )
    kernel = _apply_kernel_weight_constraints(
        self,
        kernel,
        self.config.use_weight_norm,
        self.kernel_constraint if self.config.kernel_constraint else None,
        training=training,
    )

    if self.config.use_bias:
      bias_init = utils.shard_initializer(
          self.config.bias_init, self.config.bias_sharding
      )
      bias = self.param(
          'bias',
          bias_init,
          (self.config.filters,),
          self.config.param_dtype,
      )
    else:
      bias = None

    x, kernel, bias = nn.dtypes.promote_dtype(
        x, kernel, bias, dtype=self.config.compute_dtype
    )

    y = jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=(1, 1),
        padding=explicit_padding,
        lhs_dilation=self._strides,
        rhs_dilation=self._dilation_rate,
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        feature_group_count=self.config.groups,
        batch_group_count=1,
        precision=self.config.precision,
    )

    # We apply bias and activation after overlap-adding with the state buffer.
    return y, bias

  @nn.nowrap
  @types.check_layer
  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    # Mask inputs if time receptive field is greater than 1.
    if self._kernel_size[0] > 1:
      x = x.mask_invalid()

    explicit_time_padding = transpose_conv_explicit_padding(
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        self.config.time_padding,
    )

    explicit_spatial_padding = transpose_conv_explicit_padding(
        self._kernel_size[1],
        self._strides[1],
        self._dilation_rate[1],
        self.config.spatial_padding,
    )

    # Trim the last effective_kernel_size - stride samples since we don't
    # produce these in step mode (we can only produce stride samples at a time
    # in step mode, so we can't produce the final effective_kernel_size - stride
    # samples).
    values, bias = self._layer(
        x.values,
        (explicit_time_padding, explicit_spatial_padding),
        training=training,
    )
    if x.shape[1] == 0:
      values = values[:, :0]
      mask = jnp.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE)
    else:
      mask = compute_conv_transpose_mask(
          x.mask,
          self._kernel_size[0],
          self._strides[0],
          self._dilation_rate[0],
          self.config.time_padding,
      )

    if bias is not None:
      values = utils.bias_add(values, bias)

    if self.config.activation:
      values = self.config.activation(values)

    # Transpose convolution leaves padding with nonzero values.
    y = types.Sequence(values, mask)

    return y

  @types.check_step
  @nn.nowrap
  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    # Mask inputs if time receptive field is greater than 1.
    if self._kernel_size[0] > 1:
      x = x.mask_invalid()

    # Compute valid padding for step.
    explicit_time_padding = transpose_conv_explicit_padding(
        self._kernel_size[0],
        self._strides[0],
        self._dilation_rate[0],
        types.PaddingMode.VALID.value,
    )

    explicit_spatial_padding = transpose_conv_explicit_padding(
        self._kernel_size[1],
        self._strides[1],
        self._dilation_rate[1],
        self.config.spatial_padding,
    )

    values, bias = self._layer(
        x.values,
        (explicit_time_padding, explicit_spatial_padding),
        training=training,
    )
    if x.shape[1] == 0:
      values = values[:, :0]
      mask = jnp.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE)
    else:
      mask = compute_conv_transpose_mask(
          x.mask,
          self._kernel_size[0],
          self._strides[0],
          self._dilation_rate[0],
          self.config.time_padding,
      )

      if self._buffer_width:
        time = x.shape[1]

        # Pad the state to extend it to the length of the layer output.
        # output_time is at least kernel_size and buffer_width is at most
        # kernel_size - 1, so output_time - buffer_width is positive.
        state = jnp.pad(
            state,
            [[0, 0], [0, values.shape[1] - self._buffer_width], [0, 0], [0, 0]],
        )

        # Overlap-add outputs from previous timesteps into values.
        values = values + state

        # Stride samples are "ready" for output after one timestep, so the
        # number of output samples for the block is stride * time.
        output_samples = self._strides[0] * time

        # We need to store (effective_kernel_size - stride) samples for future
        # steps, since their value depends on future inputs.
        values, state = jnp.split(values, [output_samples], axis=1)

    if bias is not None:
      values = utils.bias_add(values, bias)

    if self.config.activation:
      values = self.config.activation(values)

    # Transpose convolution leaves padding with nonzero values.
    return types.Sequence(values, mask), state


def _kaiser_sinc_filter1d(
    cutoff: float,
    kaiser_beta: float,
    window_length: int,
    dtype: types.DType = jnp.float32,
) -> jax.Array:
  """Creates a 1D Kaiser-windowed sinc filter."""
  if cutoff <= 0.0 or cutoff > 0.5:
    raise ValueError(f'{cutoff=} should be in (0, 0.5].')
  if window_length <= 0:
    raise ValueError(f'{window_length=} must be positive.')

  # The general form of the length M + 1 filter is:
  # h[i] = K * window * sin(2 * pi * cutoff * i) / (i * pi)
  #
  # With a shift of i = t - M/2 to center the length M + 1 filter.
  # Where K is a normalizing constant ensuring the filter sums to 1.
  #
  # https://www.analog.com/media/en/technical-documentation/dsp-book/dsp_book_Ch16.pdf
  #
  # Since np.sinc is sin(pi * x) / (pi * x):
  # h[i] = K * 2 * cutoff * window * np.sinc(2 * cutoff * i)
  window = np.kaiser(window_length, kaiser_beta)
  time = np.arange(window_length, dtype=np.float64) - window_length / 2.0 + 0.5
  f = 2.0 * cutoff * window * np.sinc(2.0 * cutoff * time)

  # Normalize the filter to sum to 1. (K)
  f /= np.sum(f)

  return jnp.asarray(f, dtype=dtype)


class SincFilter1D(BaseConv):
  """Applies a Kaiser-windowed sinc filter as a depthwise 1D convolution."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for SincFilter1D."""

    # Width of the 1D sinc filter kernel in timesteps.
    kernel_size: int
    # Stride along the time dimension.
    strides: int = 1
    # Cutoff frequency as a fraction of the sampling rate, in (0, 0.5].
    cutoff: float = 0.5
    # Shape parameter beta for the Kaiser window.
    kaiser_beta: float = 6.0
    # Temporal padding mode.
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.kernel_size <= 0:
        raise ValueError(f'{self.kernel_size=} must be positive.')
      if self.strides <= 0:
        raise ValueError(f'{self.strides=} must be positive.')
      if self.cutoff <= 0.0 or self.cutoff > 0.5:
        raise ValueError(f'{self.cutoff=} should be in (0, 0.5].')
      object.__setattr__(self, 'padding', types.validate_padding(self.padding))

    def make(self) -> 'SincFilter1D':
      return SincFilter1D(self, name=self.name)

  config: Config

  @property
  def _kernel_size(self) -> tuple[int, ...]:
    return (self.config.kernel_size,)

  @property
  def _strides(self) -> tuple[int, ...]:
    return (self.config.strides,)

  @property
  def _dilation_rate(self) -> tuple[int, ...]:
    return (1,)

  @property
  def _paddings(self) -> tuple[types.PaddingModeString | tuple[int, int], ...]:
    return (self.config.padding,)

  @property
  def _use_bias(self) -> bool:
    return False

  @property
  def _activation(self) -> Callable[[jax.Array], jax.Array] | None:
    return None

  @property
  def _array_factory(self) -> ConvArrayConstraintFactory | None:
    return None

  @nn.nowrap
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
          'SincFilter1D requires rank 3 input got: %s'
          % ([None, None] + list(input_shape))
      )
    return (input_shape[0],)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, dtype=self.config.compute_dtype
    )

  @nn.nowrap
  def _layer(
      self,
      x: jt.Float[jt.ArrayT, 'B T D'],
      padding: tuple[tuple[int, int], ...],
      training: bool,
  ) -> jt.Float[jt.ArrayT, 'B T D']:
    del training
    if x.ndim != 3:
      raise ValueError(f'Expected rank 3 inputs. Got: {x.shape}')
    assert len(padding) == 1, padding
    in_features = jnp.shape(x)[-1]
    compute_dtype = self.get_output_dtype(x.dtype)
    sinc_filter = _kaiser_sinc_filter1d(
        self.config.cutoff,
        self.config.kaiser_beta,
        self.config.kernel_size,
        dtype=compute_dtype,
    )
    kernel = jnp.tile(
        sinc_filter[:, jnp.newaxis, jnp.newaxis], (1, 1, in_features)
    )
    return jax.lax.conv_general_dilated(
        x.astype(compute_dtype),
        kernel,
        window_strides=(self.config.strides,),
        padding=padding,
        lhs_dilation=(1,),
        rhs_dilation=(1,),
        dimension_numbers=('NHC', 'HIO', 'NHC'),
        feature_group_count=in_features,
        precision=self.config.precision,
    )


class SincFilter1DTranspose(types.SequenceLayer):
  """Applies a Kaiser-windowed sinc filter as a depthwise 1D transpose conv."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for SincFilter1DTranspose."""

    # Width of the 1D sinc filter kernel in timesteps.
    kernel_size: int
    # Upsampling stride factor along the time dimension.
    strides: int = 1
    # Cutoff frequency as a fraction of the sampling rate, in (0, 0.5].
    cutoff: float = 0.5
    # Shape parameter beta for the Kaiser window.
    kaiser_beta: float = 6.0
    # The padding mode for the time dimension. Only 'valid', 'causal', or 'same'
    # is supported. Only streamable when using 'causal'.
    padding: types.PaddingModeString = types.PaddingMode.VALID.value
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.kernel_size <= 0:
        raise ValueError(f'{self.kernel_size=} must be positive.')
      if self.strides <= 0:
        raise ValueError(f'{self.strides=} must be positive.')
      if self.cutoff <= 0.0 or self.cutoff > 0.5:
        raise ValueError(f'{self.cutoff=} should be in (0, 0.5].')
      object.__setattr__(self, 'padding', types.validate_padding(self.padding))
      if self.padding not in (
          types.PaddingMode.VALID.value,
          types.PaddingMode.SAME.value,
          types.PaddingMode.CAUSAL.value,
      ):
        raise ValueError(f'Unsupported padding mode: {self.padding}')

    def make(self) -> 'SincFilter1DTranspose':
      return SincFilter1DTranspose(self, name=self.name)

  config: Config

  @property
  def supports_step(self) -> bool:
    return self.config.padding == types.PaddingMode.CAUSAL.value

  @property
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(self.config.strides, 1)

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return transpose_conv_receptive_field_per_step(
        self.config.kernel_size,
        self.config.strides,
        1,
        self.config.padding,
    )

  @nn.nowrap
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
          'SincFilter1DTranspose requires rank 3 input got: %s'
          % ([None, None] + list(input_shape))
      )
    return (input_shape[0],)

  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    del constants
    _validate_inexact_dtype(input_dtype, type(self).__name__)
    return utils.get_promoted_dtype(
        input_dtype, dtype=self.config.compute_dtype
    )

  @property
  def _buffer_width(self) -> int:
    return max(0, self.config.kernel_size - self.config.strides)

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    if buffer_width := self._buffer_width:
      output_spec = self.get_output_spec(input_spec, constants=constants)
      return jnp.zeros(
          (batch_size, buffer_width) + output_spec.shape,
          dtype=output_spec.dtype,
      )
    return ()

  @nn.nowrap
  def _layer(
      self,
      x: jax.Array,
      explicit_padding: tuple[int, int],
  ) -> jax.Array:
    if x.ndim != 3:
      raise ValueError(f'Expected 3 dimension input. Got: {x.shape}')
    compute_dtype = self.get_output_dtype(x.dtype)
    sinc_filter = _kaiser_sinc_filter1d(
        self.config.cutoff,
        self.config.kaiser_beta,
        self.config.kernel_size,
        dtype=compute_dtype,
    )
    # Apply the 1D sinc filter across time independently per channel by treating
    # channels as a width axis with a [kernel_size, 1, 1, 1] HWIO kernel and
    # feature_group_count=1 (compatible with built-in TFLite TRANSPOSE_CONV).
    kernel = sinc_filter[:, jnp.newaxis, jnp.newaxis, jnp.newaxis]
    y = jax.lax.conv_general_dilated(
        x.astype(compute_dtype)[..., jnp.newaxis],
        kernel,
        window_strides=(1, 1),
        padding=(explicit_padding, (0, 0)),
        lhs_dilation=(self.config.strides, 1),
        rhs_dilation=(1, 1),
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        feature_group_count=1,
        batch_group_count=1,
        precision=self.config.precision,
    )
    return y[..., 0]

  @nn.nowrap
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    if self.config.kernel_size > 1:
      x = x.mask_invalid()

    explicit_padding = transpose_conv_explicit_padding(
        self.config.kernel_size,
        self.config.strides,
        1,
        self.config.padding,
    )
    values = self._layer(x.values, explicit_padding)
    if x.shape[1] == 0:
      values = values[:, :0]
      mask = jnp.zeros((x.shape[0], 0), dtype=types.MASK_DTYPE)
    else:
      mask = compute_conv_transpose_mask(
          x.mask,
          self.config.kernel_size,
          self.config.strides,
          1,
          self.config.padding,
      )
    return types.Sequence(values, mask)

  @types.check_step
  @nn.nowrap
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training, constants
    if self.config.kernel_size > 1:
      x = x.mask_invalid()

    explicit_padding = transpose_conv_explicit_padding(
        self.config.kernel_size,
        self.config.strides,
        1,
        types.PaddingMode.VALID.value,
    )
    values = self._layer(x.values, explicit_padding)
    mask = compute_conv_transpose_mask(
        x.mask,
        self.config.kernel_size,
        self.config.strides,
        1,
        self.config.padding,
    )

    if self._buffer_width:
      time = x.shape[1]
      state = jnp.pad(
          state, [[0, 0], [0, values.shape[1] - self._buffer_width], [0, 0]]
      )
      values = values + state
      output_samples = self.config.strides * time
      values, state = jnp.split(values, [output_samples], axis=1)

    return types.Sequence(values, mask), state
