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
"""Shared behavior test suite for 1D convolution sequence layers."""

# pylint: disable=abstract-method

from typing import Any
from absl.testing import parameterized
import numpy as np
from sequence_layers.specs._src import convolution_behaviors
from sequence_layers.specs._src import types as types_spec


class Conv1DTest(convolution_behaviors.BaseConvolutionTest):
  """Behavior tests for Conv1D."""

  def _check_conv1d_variables(
      self, l: Any, kernel_size: int, channels: int, filters: int
  ) -> None:
    del l, kernel_size, channels, filters

  def _check_conv1d_golden(
      self,
      l: Any,
      x: Any,
      y: Any,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types_spec.PaddingModeString,
  ) -> None:
    del l, x, y, kernel_size, stride, dilation_rate, padding

  def test_conv1d_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.Conv1D.Config,
        {
            'strides': 1,
            'dilation_rate': 1,
            'groups': 1,
            'use_bias': True,
            'padding': 'valid',
        },
        filters=8,
        kernel_size=3,
    )

  @parameterized.product(
      params=[
          # 1x1 conv.
          (1, 1, 1),
          # even kernel_size with smaller, equal and larger strides.
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          # odd kernel_size with smaller, equal and larger strides.
          (3, 2, 1),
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
      ],
      padding=[
          'same',
          'valid',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
  )
  def test_conv1d(self, params, padding):
    kernel_size, stride, dilation_rate = params
    filters = 2
    l = self.sl.Conv1D.Config(
        filters=filters,
        kernel_size=kernel_size,
        strides=stride,
        dilation_rate=dilation_rate,
        padding=padding,
        bias_init=self.sl.initializers.normal(),
        name='conv1d',
    ).make()
    self.assertEqual(l.block_size, stride)
    self.assertEqual(1 / l.output_ratio, stride)
    self.assertEqual(l.name, 'conv1d')
    self.assertEqual(
        l.supports_step,
        padding in (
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
        if padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(l.input_latency, expected_input_latency)
    self.assertEqual(l.output_latency, expected_input_latency // stride)

    batch_size, channels = 2, 3
    x = self.random_sequence(batch_size, 1, channels)
    l = self.init_layer(l, x)
    self._check_conv1d_variables(l, kernel_size, channels, filters)

    output_spec = l.get_output_spec(x.channel_spec)
    self.assertEqual(output_spec.dtype, self.xp.float32)
    self.assertEqual(output_spec.shape, (filters,))

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      x = self.random_sequence(batch_size, time, channels)
      y = self.verify_contract(l, x, training=False)
      self._check_conv1d_golden(
          l, x, y, kernel_size, stride, dilation_rate, padding
      )

  @parameterized.product(
      # (kernel_size, stride, dilation_rate).
      params=[(3, 1, 1), (3, 2, 1), (2, 1, 2)],
      padding=['same', 'valid', 'causal', 'reverse_causal', 'semicausal'],
  )
  def test_conv1d_grouped(self, params, padding):
    kernel_size, stride, dilation_rate = params
    self._verify_grouped_contract(
        self.sl.Conv1D.Config(
            filters=4,
            kernel_size=kernel_size,
            strides=stride,
            dilation_rate=dilation_rate,
            padding=padding,
            groups=2,
            bias_init=self.sl.initializers.normal(),
        ),
        (4,),
    )

  @parameterized.parameters(
      # (kernel_size, dilation_rate, padding, receptive field).
      (3, 2, 'causal', (-4, 0)),
      (3, 1, 'same', (-1, 1)),
      (3, 1, 'reverse_causal', (0, 2)),
  )
  def test_conv1d_receptive_field(
      self, kernel_size, dilation_rate, padding, expected_receptive_field
  ):
    l = self.sl.Conv1D.Config(
        filters=2,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding=padding,
    ).make()
    self.assertEqual(l.receptive_field_per_step, {0: expected_receptive_field})
    self.assertEqual(l.receptive_field, expected_receptive_field)

  def test_conv1d_masked_sequence(self):
    xm = self.sl.Sequence(
        self.xp.array(np.ones((1, 4, 2), dtype=np.float32)),
        self.xp.array([[True, True, False, False]]),
    ).mask_invalid()

    self._assert_masked_sequence_behavior(
        self.sl.Conv1D.Config(
            filters=2,
            kernel_size=1,
            padding='causal',
            use_bias=False,
            activation=None,
        ),
        xm,
        expects_masked=True,
    )
    self._assert_masked_sequence_behavior(
        self.sl.Conv1D.Config(
            filters=2,
            kernel_size=1,
            padding='causal',
            use_bias=True,
            activation=None,
        ),
        xm,
        expects_masked=False,
    )
    self._assert_masked_sequence_behavior(
        self.sl.Conv1D.Config(
            filters=2,
            kernel_size=1,
            padding='causal',
            use_bias=False,
            activation=self.nn.sigmoid,
        ),
        xm,
        expects_masked=False,
    )
    self._assert_masked_sequence_behavior(
        self.sl.Conv1D.Config(
            filters=2,
            kernel_size=2,
            padding='causal',
            use_bias=False,
            activation=None,
        ),
        xm,
        expects_masked=False,
    )
    # Semicausal kernel_size=2, strides=2 has buffer_width == 0; neither layer
    # nor step may return MaskedSequence since valid frames bleed into invalid
    # windows.
    xm_odd = self.sl.Sequence(
        self.xp.array(np.ones((1, 2, 2), dtype=np.float32)),
        self.xp.array([[True, False]]),
    ).mask_invalid()
    self._assert_masked_sequence_behavior(
        self.sl.Conv1D.Config(
            filters=2,
            kernel_size=2,
            strides=2,
            padding='semicausal',
            use_bias=False,
            activation=None,
        ),
        xm_odd,
        expects_masked=False,
    )
    self._assert_masked_sequence_behavior(
        self.sl.DepthwiseConv1D.Config(
            kernel_size=1, padding='causal', use_bias=False
        ),
        xm,
        expects_masked=True,
    )
    self._assert_masked_sequence_behavior(
        self.sl.DepthwiseConv1D.Config(
            kernel_size=1,
            padding='causal',
            use_bias=False,
            activation=self.nn.sigmoid,
        ),
        xm,
        expects_masked=False,
    )


class DepthwiseConv1DTest(convolution_behaviors.BaseConvolutionTest):
  """Behavior tests for DepthwiseConv1D."""

  def _check_depthwise_conv1d_variables(
      self, l: Any, kernel_size: int, channels: int, depth_multiplier: int
  ) -> None:
    del l, kernel_size, channels, depth_multiplier

  def _check_depthwise_conv1d_golden(
      self,
      l: Any,
      x: Any,
      y: Any,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types_spec.PaddingModeString,
      channels: int,
  ) -> None:
    del l, x, y, kernel_size, stride, dilation_rate, padding, channels

  @parameterized.product(
      params=[
          # 1x1 conv.
          (1, 1, 1),
          # even kernel_size with smaller, equal and larger strides.
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          # odd kernel_size with smaller, equal and larger strides.
          (3, 2, 1),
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
      ],
      padding=[
          'same',
          'valid',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
  )
  def test_depthwise_conv1d(self, params, padding):
    kernel_size, stride, dilation_rate = params
    depth_multiplier = 2
    l = self.sl.DepthwiseConv1D.Config(
        kernel_size=kernel_size,
        strides=stride,
        depth_multiplier=depth_multiplier,
        dilation_rate=dilation_rate,
        bias_init=self.sl.initializers.normal(),
        padding=padding,
        name='depthwise_conv1d',
    ).make()
    self.assertEqual(l.block_size, stride)
    self.assertEqual(1 / l.output_ratio, stride)
    self.assertEqual(l.name, 'depthwise_conv1d')
    self.assertEqual(
        l.supports_step,
        padding in (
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
        if padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(l.input_latency, expected_input_latency)
    self.assertEqual(l.output_latency, expected_input_latency // stride)

    batch_size, channels = 2, 3
    x = self.random_sequence(batch_size, 1, channels)
    l = self.init_layer(l, x)
    self._check_depthwise_conv1d_variables(
        l, kernel_size, channels, depth_multiplier
    )

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x), (channels * depth_multiplier,)
      )
      y = self.verify_contract(
          l,
          x,
          training=False,
          grad_rtol=1e-5,
          grad_atol=1e-5,
      )
      self._check_depthwise_conv1d_golden(
          l, x, y, kernel_size, stride, dilation_rate, padding, channels
      )


class Conv1DTransposeTest(convolution_behaviors.BaseConvolutionTest):
  """Behavior tests for Conv1DTranspose."""

  def _check_conv1d_transpose_variables(
      self, l: Any, kernel_size: int, channels: int, filters: int
  ) -> None:
    del l, kernel_size, channels, filters

  def _check_conv1d_transpose_golden(
      self,
      l: Any,
      x: Any,
      y: Any,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types_spec.PaddingModeString,
  ) -> None:
    del l, x, y, kernel_size, stride, dilation_rate, padding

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
      ],
      padding=['causal', 'valid', 'same'],
  )
  def test_conv1d_transpose(self, params, padding):
    kernel_size, stride, dilation_rate = params
    filters = 2
    l = self.sl.Conv1DTranspose.Config(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        strides=stride,
        padding=padding,
        name='transpose_conv1d',
    ).make()

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, stride)
    self.assertEqual(l.name, 'transpose_conv1d')
    self.assertEqual(l.supports_step, padding == 'causal')

    batch_size, channels = 2, 3
    x = self.random_sequence(batch_size, 1, channels)
    l = self.init_layer(l, x)
    self._check_conv1d_transpose_variables(l, kernel_size, channels, filters)

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(batch_size, time, channels)
        self.assertEqual(l.get_output_shape_for_sequence(x), (filters,))
        y = self.verify_contract(
            l,
            x,
            training=False,
            grad_rtol=1e-5,
            grad_atol=1e-5,
        )
        self._check_conv1d_transpose_golden(
            l, x, y, kernel_size, stride, dilation_rate, padding
        )

  @parameterized.product(
      # (kernel_size, stride, dilation_rate).
      params=[(2, 1, 1), (3, 2, 1), (3, 2, 2)],
      padding=['causal', 'valid', 'same'],
  )
  def test_conv1d_transpose_grouped(self, params, padding):
    kernel_size, stride, dilation_rate = params
    if dilation_rate > 1 and padding == 'valid':
      # With dilation, 'valid' transposed convolutions mark output frames that
      # no input frame reaches as valid, so padding the input with invalid
      # frames adds valid output frames and fails `verify_contract`.
      self.skipTest('Dilated valid transposed convolution.')
    self._verify_grouped_contract(
        self.sl.Conv1DTranspose.Config(
            filters=4,
            kernel_size=kernel_size,
            strides=stride,
            dilation_rate=dilation_rate,
            padding=padding,
            groups=2,
            bias_init=self.sl.initializers.normal(),
        ),
        (4,),
    )

  @parameterized.parameters('causal', 'valid', 'same')
  def test_conv1d_transpose_zero_length(self, padding):
    l = self.sl.Conv1DTranspose.Config(
        filters=4, kernel_size=3, strides=2, padding=padding
    ).make()
    x_init = self.random_sequence(2, 1, 3)
    l = self.init_layer(l, x_init)
    x_empty = self.random_sequence(2, 0, 3)
    y = l.layer(x_empty, training=False)
    self.assertEqual(y.values.shape, (2, 0, 4))
    self.assertEqual(y.mask.shape, (2, 0))

  @parameterized.parameters(
      (2, 2, 3, 'causal', {0: (0, 0), 1: (-1, -1)}),
      (2, 2, 2, 'causal', {0: (-1, 0), 1: None}),
      (3, 3, 2, 'causal', {0: (0, 0), 1: (-1, -1), 2: (0, 0)}),
      (3, 2, 1, 'causal', {0: (-1, 0), 1: (0, 0)}),
  )
  def test_dilated_strided_transpose_conv_receptive_field(
      self, kernel_size, strides, dilation_rate, padding, expected_rf_per_step
  ):
    l = self.sl.Conv1DTranspose.Config(
        filters=2,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        padding=padding,
    ).make()
    x = self.random_sequence(2, 5, 3, low_length=1)
    l = self.init_layer(l, x)
    self.assertEqual(l.receptive_field_per_step, expected_rf_per_step)
    self.verify_contract(l, x, training=False)
