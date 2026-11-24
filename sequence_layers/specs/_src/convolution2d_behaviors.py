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
"""Shared behavior test suite for 2D convolution sequence layers."""

# pylint: disable=abstract-method

from typing import Any
from absl.testing import parameterized
import numpy as np
from sequence_layers.specs._src import convolution_behaviors
from sequence_layers.specs._src import types as types_spec


def _conv_padding_output_size(
    input_size: int,
    padding: str | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> int:
  """Returns the output spatial/time size after padding and convolution."""
  pad_amount = sum(
      convolution_behaviors.conv_explicit_padding(
          padding, kernel_size, stride, dilation_rate
      )
  )
  ek = convolution_behaviors.effective_kernel_size(kernel_size, dilation_rate)
  output_size = max(0, input_size + pad_amount - (ek - 1))
  return (output_size + stride - 1) // stride


def _conv_transpose_output_length(
    time: int,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: str,
) -> int:
  ek = convolution_behaviors.effective_kernel_size(kernel_size, dilation_rate)
  match padding:
    case 'same' | 'causal' | 'semicausal_full':
      return time * stride
    case 'valid':
      return time * stride + max(ek - stride, 0)
    case _:
      raise ValueError(f'Unsupported padding mode: {padding}')


class Conv2DTest(convolution_behaviors.BaseConvolutionTest):
  """Behavior tests for Conv2D."""

  def _check_conv2d_variables(
      self, l: Any, kernel_size: int, channels: int, filters: int
  ) -> None:
    del l, kernel_size, channels, filters

  def _check_conv2d_golden(
      self,
      l: Any,
      x: Any,
      y: Any,
      kernel_size: int,
      strides: int,
      dilation_rate: int,
      time_padding: types_spec.PaddingModeString,
      spatial_padding: types_spec.PaddingModeString | tuple[int, int],
  ) -> None:
    del l, x, y, kernel_size, strides
    del dilation_rate, time_padding, spatial_padding

  @parameterized.product(
      kernel_size_strides_dilation_rate=(
          # 1x1 conv.
          (1, 1, 1),
          # even kernel_size with smaller, equal and larger strides.
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          (3, 2, 1),
          # odd kernel_size with smaller, equal and larger strides.
          (3, 3, 1),
          (3, 4, 1),
          # kernel_size smaller, equal and larger than even dilation_rate.
          (1, 1, 2),
          (2, 1, 2),
          (3, 1, 2),
          # kernel_size smaller, equal and larger than odd dilation_rate.
          (1, 1, 3),
          (2, 1, 3),
          (3, 1, 3),
      ),
      time_padding=(
          'same',
          'valid',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ),
      spatial_padding=(
          'same',
          'valid',
          'causal_valid',
          'reverse_causal_valid',
          'semicausal',
          (2, 3),
      ),
  )
  def test_conv2d(
      self,
      kernel_size_strides_dilation_rate,
      time_padding,
      spatial_padding,
  ):
    kernel_size, strides, dilation_rate = kernel_size_strides_dilation_rate
    filters = 2
    l = self.sl.Conv2D.Config(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        bias_init=self.sl.initializers.normal(),
        name='conv2d',
    ).make()
    self.assertEqual(l.block_size, strides)
    self.assertEqual(1 / l.output_ratio, strides)
    self.assertEqual(l.name, 'conv2d')
    self.assertEqual(
        l.supports_step,
        time_padding in (
            'causal_valid',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
            'semicausal',
        ),
    )

    effective_kernel_size = convolution_behaviors.effective_kernel_size(
        kernel_size, dilation_rate
    )
    expected_input_latency = (
        effective_kernel_size - 1
        if time_padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(l.input_latency, expected_input_latency)
    self.assertEqual(l.output_latency, expected_input_latency // strides)

    batch_size, spatial, channels = 2, 7, 3
    x = self.random_sequence(batch_size, 1, spatial, channels)
    l = self.init_layer(l, x)
    self._check_conv2d_variables(l, kernel_size, channels, filters)

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(batch_size, time, spatial, channels)
        spatial_output = _conv_padding_output_size(
            spatial, spatial_padding, kernel_size, strides, dilation_rate
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            (spatial_output, filters),
        )
        y = self.verify_contract(
            l,
            x,
            training=False,
            grad_rtol=1e-5,
            grad_atol=1e-5,
        )
        self._check_conv2d_golden(
            l,
            x,
            y,
            kernel_size,
            strides,
            dilation_rate,
            time_padding,
            spatial_padding,
        )

  @parameterized.product(
      # (kernel_size, strides, dilation_rate).
      params=[(3, 1, 1), (3, 2, 1), (2, 1, 2)],
      time_padding=['same', 'valid', 'causal', 'semicausal'],
      spatial_padding=['same', (1, 1)],
  )
  def test_conv2d_grouped(self, params, time_padding, spatial_padding):
    kernel_size, strides, dilation_rate = params
    self._verify_grouped_contract(
        self.sl.Conv2D.Config(
            filters=4,
            kernel_size=kernel_size,
            strides=strides,
            dilation_rate=dilation_rate,
            time_padding=time_padding,
            spatial_padding=spatial_padding,
            groups=2,
            bias_init=self.sl.initializers.normal(),
        ),
        (7, 4),
    )

  def test_conv2d_masked_sequence(self):
    xm = self.sl.Sequence(
        self.xp.array(np.ones((1, 4, 3, 2), dtype=np.float32)),
        self.xp.array([[True, True, False, False]]),
    ).mask_invalid()

    self._assert_masked_sequence_behavior(
        self.sl.Conv2D.Config(
            filters=2,
            kernel_size=(1, 3),
            time_padding='causal',
            use_bias=False,
        ),
        xm,
        expects_masked=True,
    )
    self._assert_masked_sequence_behavior(
        self.sl.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=True,
        ),
        xm,
        expects_masked=False,
    )
    self._assert_masked_sequence_behavior(
        self.sl.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=False,
            activation=self.nn.sigmoid,
        ),
        xm,
        expects_masked=False,
    )
    xm_odd = self.sl.Sequence(
        self.xp.array(np.ones((1, 2, 3, 2), dtype=np.float32)),
        self.xp.array([[True, False]]),
    ).mask_invalid()
    self._assert_masked_sequence_behavior(
        self.sl.Conv2D.Config(
            filters=2,
            kernel_size=(2, 1),
            strides=(2, 1),
            time_padding='semicausal',
            use_bias=False,
        ),
        xm_odd,
        expects_masked=False,
    )


class Conv2DTransposeTest(convolution_behaviors.BaseConvolutionTest):
  """Behavior tests for Conv2DTranspose."""

  def _check_conv2d_transpose_variables(
      self, l: Any, kernel_size: int, channels: int, filters: int
  ) -> None:
    del l, kernel_size, channels, filters

  def _check_conv2d_transpose_golden(
      self,
      l: Any,
      x: Any,
      y: Any,
      kernel_size: int,
      strides: int,
      dilation_rate: int,
      time_padding: types_spec.PaddingModeString,
      spatial_padding: types_spec.PaddingModeString,
  ) -> None:
    del l, x, y, kernel_size, strides
    del dilation_rate, time_padding, spatial_padding

  @parameterized.product(
      params=[
          # 1x1 conv.
          (1, 1, 1),
          (1, 2, 1),
          # even kernel_size with smaller, equal and larger strides.
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          # odd kernel_size with smaller, equal and larger strides.
          (3, 2, 1),
          (3, 3, 1),
          (3, 4, 1),
          # dilated kernels without and with stride.
          (2, 1, 2),
          (3, 2, 2),
      ],
      time_padding=['causal', 'valid', 'same'],
      spatial_padding=['causal', 'valid', 'same'],
  )
  def test_conv2d_transpose(self, params, time_padding, spatial_padding):
    kernel_size, strides, dilation_rate = params
    if dilation_rate > 1 and time_padding == 'valid':
      # With dilation, 'valid' transposed convolutions mark output frames that
      # no input frame reaches as valid, so padding the input with invalid
      # frames adds valid output frames and fails `verify_contract`.
      self.skipTest('Dilated valid transposed convolution.')
    filters = 2
    l = self.sl.Conv2DTranspose.Config(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        strides=strides,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        name='transpose_conv2d',
    ).make()

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, strides)
    self.assertEqual(l.name, 'transpose_conv2d')
    self.assertEqual(l.supports_step, time_padding == 'causal')

    batch_size, spatial, channels = 2, 7, 3
    x = self.random_sequence(batch_size, 1, spatial, channels)
    l = self.init_layer(l, x)
    self._check_conv2d_transpose_variables(l, kernel_size, channels, filters)

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(batch_size, time, spatial, channels)
        spatial_output = _conv_transpose_output_length(
            spatial, kernel_size, strides, dilation_rate, spatial_padding
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            (spatial_output, filters),
        )
        y = self.verify_contract(
            l,
            x,
            training=False,
            grad_rtol=1e-5,
            grad_atol=1e-5,
        )
        self._check_conv2d_transpose_golden(
            l,
            x,
            y,
            kernel_size,
            strides,
            dilation_rate,
            time_padding,
            spatial_padding,
        )

  @parameterized.product(
      # (kernel_size, strides, dilation_rate).
      params=[(2, 1, 1), (3, 2, 1), (3, 2, 2)],
      time_padding=['causal', 'valid', 'same'],
  )
  def test_conv2d_transpose_grouped(self, params, time_padding):
    kernel_size, strides, dilation_rate = params
    if dilation_rate > 1 and time_padding == 'valid':
      # With dilation, 'valid' transposed convolutions mark output frames that
      # no input frame reaches as valid, so padding the input with invalid
      # frames adds valid output frames and fails `verify_contract`.
      self.skipTest('Dilated valid transposed convolution.')
    self._verify_grouped_contract(
        self.sl.Conv2DTranspose.Config(
            filters=4,
            kernel_size=kernel_size,
            strides=strides,
            dilation_rate=dilation_rate,
            time_padding=time_padding,
            spatial_padding='same',
            groups=2,
            bias_init=self.sl.initializers.normal(),
        ),
        (5, 4),
    )

  @parameterized.parameters('causal', 'valid', 'same')
  def test_conv2d_transpose_zero_length(self, time_padding):
    l = self.sl.Conv2DTranspose.Config(
        filters=4,
        kernel_size=(3, 2),
        strides=(2, 1),
        time_padding=time_padding,
        spatial_padding='same',
    ).make()
    x_init = self.random_sequence(2, 1, 5, 3)
    l = self.init_layer(l, x_init)
    x_empty = self.random_sequence(2, 0, 5, 3)
    y = l.layer(x_empty, training=False)
    self.assertEqual(y.values.shape, (2, 0, 5, 4))
    self.assertEqual(y.mask.shape, (2, 0))

  def _check_conv2d_transpose_explicit_spatial_padding_golden(
      self,
      l: Any,
      x: Any,
      y: Any,
      spatial_padding: tuple[int, int],
      time_padding: types_spec.PaddingModeString,
  ) -> None:
    del l, x, y, spatial_padding, time_padding

  @parameterized.parameters(
      ((0, 0), 'causal', 7),
      ((1, 1), 'causal', 9),
      ((0, 2), 'causal', 9),
      ((1, 1), 'valid', 9),
  )
  def test_conv2d_transpose_explicit_spatial_padding(
      self, spatial_padding, time_padding, expected_height
  ):
    l = self.sl.Conv2DTranspose.Config(
        filters=2,
        kernel_size=(2, 3),
        strides=(2, 2),
        time_padding=time_padding,
        spatial_padding=spatial_padding,
    ).make()
    self.assertEqual(l.get_output_shape((5, 3)), (expected_height, 2))
    x = self.random_sequence(2, 4, 5, 3, low_length=1)
    l = self.init_layer(l, x)
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.channel_shape, (expected_height, 2))
    self._check_conv2d_transpose_explicit_spatial_padding_golden(
        l, x, y, spatial_padding, time_padding
    )
