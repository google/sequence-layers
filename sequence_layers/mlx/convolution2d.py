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
"""Legacy 2D pooling and channel layers for MLX, not yet ported."""

# pylint: disable=abstract-method

import dataclasses
import fractions
from typing import Any, override

import mlx.core as mx
from sequence_layers.mlx._src import convolution
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils

bt = types

_SequenceLayerConfig = bt.SequenceLayerConfig

Sequence = bt.Sequence
MaskedSequence = bt.MaskedSequence
PaddingMode = bt.PaddingMode


def _normalize_2tuple(x):
  """Normalizes an int or sequence to a 2-tuple."""
  if isinstance(x, int):
    return (x, x)
  return tuple(x)


def _explicit_padding_2d(padding, kernel_size, stride, dilation_rate):
  """Returns ((pad_time_left, pad_time_right), (pad_spatial_left, pad_spatial_right))."""
  time_pad = utils.convolution_explicit_padding(
      padding[0] if isinstance(padding, (list, tuple)) else padding,
      kernel_size[0],
      stride[0],
      dilation_rate[0],
  )
  spatial_padding = (
      padding[1] if isinstance(padding, (list, tuple)) else padding
  )
  spatial_pad = utils.convolution_explicit_padding(
      spatial_padding,
      kernel_size[1],
      stride[1],
      dilation_rate[1],
  )
  return time_pad, spatial_pad


# ---------------------------------------------------------------------------
# AveragePooling2D
# ---------------------------------------------------------------------------


class AveragePooling2D(types.SequenceLayer):
  """2D average pooling with separate time and spatial padding."""

  @dataclasses.dataclass(frozen=True)
  class Config(_SequenceLayerConfig):
    """Configuration for AveragePooling2D."""

    pool_size: tuple[int, int] = (1, 1)
    strides: tuple[int, int] = (1, 1)
    dilation_rate: tuple[int, int] = (1, 1)
    time_padding: str = 'valid'
    spatial_padding: str | tuple[int, int] = 'same'
    masked_average: bool = False
    name: str | None = None

    def __post_init__(self):
      object.__setattr__(self, 'pool_size', _normalize_2tuple(self.pool_size))
      object.__setattr__(self, 'strides', _normalize_2tuple(self.strides))
      object.__setattr__(
          self, 'dilation_rate', _normalize_2tuple(self.dilation_rate)
      )

    @override
    def make(self) -> types.SequenceLayer:
      return AveragePooling2D.from_config(self)

  def __init__(
      self,
      *,
      pool_size,
      strides=(1, 1),
      dilation_rate=(1, 1),
      time_padding='valid',
      spatial_padding='same',
      masked_average=False,
  ):
    super().__init__()
    self.pool_size = _normalize_2tuple(pool_size)
    self.strides = _normalize_2tuple(strides)
    self.dilation_rate = _normalize_2tuple(dilation_rate)
    self.time_padding = time_padding
    self.spatial_padding = spatial_padding
    self.masked_average = masked_average

  @property
  @override
  def supports_step(self):
    return isinstance(self.time_padding, str) and self.time_padding in (
        PaddingMode.CAUSAL_VALID.value,
        PaddingMode.REVERSE_CAUSAL_VALID.value,
        PaddingMode.CAUSAL.value,
        PaddingMode.REVERSE_CAUSAL.value,
        PaddingMode.SEMICAUSAL.value,
    )

  @property
  @override
  def block_size(self):
    return self.strides[0]

  @property
  @override
  def output_ratio(self):
    return fractions.Fraction(1, self.strides[0])

  @property
  @override
  def input_latency(self):
    ek = utils.convolution_effective_kernel_size(
        self.pool_size[0], self.dilation_rate[0]
    )
    if self.time_padding in (
        PaddingMode.CAUSAL_VALID.value,
        PaddingMode.CAUSAL.value,
        PaddingMode.SEMICAUSAL.value,
    ):
      return 0
    if self.time_padding in (
        PaddingMode.REVERSE_CAUSAL_VALID.value,
        PaddingMode.REVERSE_CAUSAL.value,
    ):
      return ek - 1
    return 0

  @override
  def get_output_shape(self, input_shape, *, constants=None):
    if len(input_shape) != 2:
      raise ValueError(
          'AveragePooling2D requires rank 4 input. Got'
          f' channel_shape={input_shape}'
      )
    freq_dim = input_shape[0]
    if isinstance(self.spatial_padding, str):
      sp_pad = utils.convolution_explicit_padding(
          self.spatial_padding,
          self.pool_size[1],
          self.strides[1],
          self.dilation_rate[1],
      )
    else:
      sp_pad = self.spatial_padding
    ek_sp = utils.convolution_effective_kernel_size(
        self.pool_size[1], self.dilation_rate[1]
    )
    out_freq = (freq_dim + sp_pad[0] + sp_pad[1] - ek_sp) // self.strides[1] + 1
    return (out_freq, input_shape[1])

  @override
  def get_output_dtype(self, input_dtype, *, constants=None):
    return input_dtype

  def _pool(self, values, time_pad, spatial_pad) -> Any:
    """Apply 2D average pooling with explicit padding."""
    if (
        time_pad[0] > 0
        or time_pad[1] > 0
        or spatial_pad[0] > 0
        or spatial_pad[1] > 0
    ):
      values = mx.pad(
          values,
          [
              (0, 0),
              (time_pad[0], time_pad[1]),
              (spatial_pad[0], spatial_pad[1]),
              (0, 0),
          ],
      )
    # Implement average pooling via im2col-style approach.
    # For simplicity, use a strided mean.
    b, t, h, c = values.shape
    pt, ps = self.pool_size
    st, ss = self.strides
    out_t = (t - pt) // st + 1
    out_h = (h - ps) // ss + 1
    # Extract patches and average.
    result = mx.zeros((b, out_t, out_h, c), dtype=values.dtype)
    patches = []
    for dt in range(pt):
      for ds in range(ps):
        patch = values[
            :, dt : dt + out_t * st : st, ds : ds + out_h * ss : ss, :
        ]
        patches.append(patch)
    result = sum(patches) / len(patches)
    return result

  @types.check_layer
  @override
  def layer(self, x, *, training: bool = False, constants=None):
    l_out_time = utils.convolution_padding_output_size(
        x.shape[1],
        self.time_padding,
        self.pool_size[0],
        self.strides[0],
        self.dilation_rate[0],
    )
    if l_out_time == 0:
      output_spec = self.get_output_spec(x.channel_spec, constants=constants)
      empty_values = mx.zeros(
          (x.shape[0], 0, *output_spec.shape), dtype=x.values.dtype
      )
      empty_mask = mx.zeros((x.shape[0], 0), dtype=mx.bool_)
      return Sequence(empty_values, empty_mask)

    time_pad = utils.convolution_explicit_padding(
        self.time_padding,
        self.pool_size[0],
        self.strides[0],
        self.dilation_rate[0],
    )
    if isinstance(self.spatial_padding, str):
      sp_pad = utils.convolution_explicit_padding(
          self.spatial_padding,
          self.pool_size[1],
          self.strides[1],
          self.dilation_rate[1],
      )
    else:
      sp_pad = self.spatial_padding

    values = self._pool(x.values, time_pad, sp_pad)
    mask = convolution.compute_conv_mask(
        x.mask,
        self.pool_size[0],
        self.strides[0],
        self.dilation_rate[0],
        self.time_padding,
        is_step=False,
    )
    return Sequence(values, mask)

  @override
  def get_initial_state(
      self, batch_size, input_spec, *, training: bool = False, constants=None
  ):
    bw = convolution.conv_buffer_width(
        self.time_padding,
        self.pool_size[0],
        self.strides[0],
        self.dilation_rate[0],
    )
    if not bw:
      return ()
    if self.time_padding in (
        PaddingMode.CAUSAL_VALID.value,
        PaddingMode.REVERSE_CAUSAL_VALID.value,
    ):
      mask = mx.ones((batch_size, bw), dtype=bt.MASK_DTYPE)
    else:
      mask = mx.zeros((batch_size, bw), dtype=bt.MASK_DTYPE)
    values = mx.zeros(
        (batch_size, bw) + input_spec.shape,
        dtype=input_spec.dtype,
    )
    return MaskedSequence(values, mask)

  @types.check_step
  @override
  def step(self, x, state: Any, *, training: bool = False, constants=None):
    bw = convolution.conv_buffer_width(
        self.time_padding,
        self.pool_size[0],
        self.strides[0],
        self.dilation_rate[0],
    )
    if bw:
      state = state.concatenate(x)
    else:
      state = x

    if isinstance(self.spatial_padding, str):
      sp_pad = utils.convolution_explicit_padding(
          self.spatial_padding,
          self.pool_size[1],
          self.strides[1],
          self.dilation_rate[1],
      )
    else:
      sp_pad = self.spatial_padding

    values = self._pool(state.values, (0, 0), sp_pad)
    mask = convolution.compute_conv_mask(
        state.mask,
        self.pool_size[0],
        self.strides[0],
        self.dilation_rate[0],
        self.time_padding,
        is_step=True,
    )

    if bw:
      state = state[:, -bw:]
    else:
      state = ()

    return Sequence(values, mask), state

  @classmethod
  def from_config(cls, config):
    """Creates an AveragePooling2D instance from its configuration object."""
    pool_size = _normalize_2tuple(config.pool_size)
    strides = _normalize_2tuple(config.strides)
    dilation_rate = _normalize_2tuple(getattr(config, 'dilation_rate', (1, 1)))
    return cls(
        pool_size=pool_size,
        strides=strides,
        dilation_rate=dilation_rate,
        time_padding=getattr(config, 'time_padding', 'valid'),
        spatial_padding=getattr(config, 'spatial_padding', 'same'),
        masked_average=getattr(config, 'masked_average', False),
    )

