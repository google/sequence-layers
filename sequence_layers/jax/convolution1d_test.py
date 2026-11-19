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
"""Tests for 1D convolution layers."""

import dataclasses
import fractions
from typing import Any

from absl.testing import parameterized
import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import convolution
from sequence_layers.jax import dsp
from sequence_layers.jax import meta
from sequence_layers.jax import normalization
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
import tensorflow as tf


class IdentityArrayConstraint(nn.Module):
  """Identity array constraint."""

  @nn.compact
  def __call__(self, x, *args, **kwargs):
    return x


class MakeableIdentityArrayConstraint(
    convolution.MakeableArrayConstraintModule
):
  """Make-able array constraint."""

  def make(self, *args, **kwargs) -> nn.Module:
    return IdentityArrayConstraint()


@dataclasses.dataclass(frozen=True)
class IdentityArrayFactory(convolution.ConvArrayConstraintFactory):
  """Identity array factory."""

  weight_factory: convolution.MakeableArrayConstraintModule | None = (
      MakeableIdentityArrayConstraint()
  )
  input_factory: convolution.MakeableArrayConstraintModule | None = (
      MakeableIdentityArrayConstraint()
  )
  output_factory: convolution.MakeableArrayConstraintModule | None = (
      MakeableIdentityArrayConstraint()
  )


class AxisSensitiveArrayConstraint(nn.Module):
  """Array constraint that scales by len(axes) or a constant."""

  @nn.compact
  def __call__(
      self, x: jax.Array, axes: tuple[int, ...] | None = None
  ) -> jax.Array:
    if axes is not None and len(axes) != 2:
      raise ValueError(
          f'Expected exactly 2 axes for kernel compression, got {len(axes)}:'
          f' {axes}'
      )
    factor = float(len(axes)) if axes is not None else 10.0
    scale = self.param(
        'scale', lambda key: jnp.full((), factor, dtype=jnp.float32)
    )
    return x * scale


class MakeableAxisSensitiveArrayConstraint(
    convolution.MakeableArrayConstraintModule
):
  """Make-able array constraint that returns AxisSensitiveArrayConstraint."""

  def make(self, name: str | None = None) -> nn.Module:
    return AxisSensitiveArrayConstraint(name=name)


@dataclasses.dataclass(frozen=True)
class AxisSensitiveArrayFactory(convolution.ConvArrayConstraintFactory):
  """Array factory using AxisSensitiveArrayConstraint."""

  weight_factory: convolution.MakeableArrayConstraintModule | None = (
      MakeableAxisSensitiveArrayConstraint()
  )
  input_factory: convolution.MakeableArrayConstraintModule | None = (
      MakeableAxisSensitiveArrayConstraint()
  )
  output_factory: convolution.MakeableArrayConstraintModule | None = (
      MakeableAxisSensitiveArrayConstraint()
  )


class LatencyTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      kernel_size=[1, 2, 3, 4, 7],
      stride=[1, 2, 3, 4],
      padding=['causal', 'semicausal', 'reverse_causal'],
  )
  def test_serial_downsample_delay(
      self, kernel_size: int, stride: int, padding
  ):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=padding,
            name='conv1',
        ),
        dsp.Delay.Config(1, delay_layer_output=False),
    ]).make()

    x = test_utils.random_sequence(1, 64, 1, random_lengths=False)

    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_size=[1, 2, 3, 4, 7],
      stride=[1, 2, 3, 4],
      padding=['causal', 'semicausal'],
  )
  def test_serial_latency_causal(self, kernel_size: int, stride: int, padding):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=padding,
            name='conv1',
        ),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=padding,
            name='conv2',
        ),
    ]).make()

    x = test_utils.random_sequence(1, 64, 1, random_lengths=False)

    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)

    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_size=[1, 2, 3, 4, 7],
      stride=[1, 2, 3, 4],
  )
  def test_serial_latency_reverse_causal(
      self,
      kernel_size: int,
      stride: int,
  ):
    key = jax.random.PRNGKey(1234)

    input_latency = kernel_size - 1
    output_latency = input_latency // stride
    delay_amount = -output_latency % stride

    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        dsp.Delay.Config(delay_amount, delay_layer_output=False),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
    ]).make()

    x = test_utils.random_sequence(1, 32, 1, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_size=[1, 2, 3, 4, 7],
      stride=[1, 2, 3, 4],
      delays=[
          (0, 0),
          (1, 0),
          (0, 1),
          (2, 3),
          (3, 2),
      ],
      conv_transpose_padding=[
          'valid',
          'same',
          'causal',
      ],
      conv_padding=[
          'valid',
          'same',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
  )
  def test_serial_latency_upsample_downsample(
      self,
      kernel_size: int,
      stride: int,
      delays: tuple[int, int],
      conv_transpose_padding,
      conv_padding,
  ):
    if conv_transpose_padding == 'valid':
      self.skipTest('b/423621840')
    if conv_padding == 'causal_valid' and conv_transpose_padding == 'causal':
      self.skipTest('b/423604181')
    key = jax.random.PRNGKey(1234)

    pre_delay, post_delay = delays
    upsample_input_latency = 0
    upsample_output_ratio = fractions.Fraction(stride, 1)
    upsample_output_latency = upsample_input_latency * upsample_output_ratio
    conv_output_ratio = fractions.Fraction(1, stride)

    middle_delay = int(
        -int((pre_delay * upsample_output_ratio + upsample_output_latency))
        % (1 / conv_output_ratio)
    )
    l = combinators.Serial.Config([
        # Input/output latency is pre_delay.
        dsp.Delay.Config(pre_delay, delay_layer_output=False),
        # Input/output latency is 0.
        convolution.Conv1DTranspose.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=conv_transpose_padding,
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        # Input/output latency is middle_delay.
        dsp.Delay.Config(middle_delay, delay_layer_output=False),
        # Input latency is effective_kernel_size - 1.
        # Output latency is input_latency // stride.
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=conv_padding,
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
        # Input/output latency is post_delay.
        dsp.Delay.Config(post_delay, delay_layer_output=False),
    ]).make()

    x = test_utils.random_sequence(1, 32, 1, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)

    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_size=[1, 2, 3, 4, 7],
      stride=[1, 2, 3, 4],
      delays=[
          (0, 0),
          (1, 0),
          (0, 1),
          (2, 3),
          (3, 2),
      ],
      conv_padding=[
          'valid',
          'same',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
      conv_transpose_padding=[
          'valid',
          'same',
          'causal',
      ],
  )
  def test_serial_latency_downsample_upsample(
      self,
      kernel_size: int,
      stride: int,
      delays: tuple[int, int],
      conv_padding,
      conv_transpose_padding,
  ):
    if conv_transpose_padding == 'valid':
      self.skipTest('b/423621840')
    if (
        conv_padding in ('causal_valid', 'reverse_causal_valid')
        and conv_transpose_padding == 'causal'
    ):
      self.skipTest('b/423621841')

    key = jax.random.PRNGKey(1234)

    pre_delay, post_delay = delays
    conv_output_ratio = fractions.Fraction(1, stride)

    # The additional delay on top of pre_delay required to achieve layer/step
    # equivalence.
    extra_pre_delay = int(-int(pre_delay) % (1 / conv_output_ratio))
    middle_delay = 5

    l = combinators.Serial.Config([
        # Input/output latency is pre_delay.
        dsp.Delay.Config(pre_delay, delay_layer_output=False),
        dsp.Delay.Config(extra_pre_delay, delay_layer_output=False),
        # Input latency is effective_kernel_size - 1.
        # Output latency is input_latency // stride.
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=conv_padding,
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        # Input/output latency is middle_delay.
        dsp.Delay.Config(middle_delay, delay_layer_output=False),
        # Input/output latency is 0.
        convolution.Conv1DTranspose.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding=conv_transpose_padding,
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
        # Input/output latency is post_delay.
        dsp.Delay.Config(post_delay, delay_layer_output=False),
    ]).make()

    x = test_utils.random_sequence(1, 32, 1, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_sizes=[
          (1, 2),
          (2, 1),
          (2, 3),
          (3, 2),
          (2, 4),
          (4, 2),
          (2, 5),
          (5, 2),
      ],
      strides=[
          (1, 1),
          (1, 2),
          (2, 1),
          (2, 2),
          (2, 3),
          (3, 2),
          (1, 4),
          (4, 1),
      ],
      conv_transpose_padding=[
          'valid',
          'same',
          'causal',
      ],
      conv_padding=[
          'valid',
          'same',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
  )
  def test_serial_upsample_downsample_non_matching_kernel_size_stride(
      self,
      kernel_sizes: tuple[int, int],
      strides: tuple[int, int],
      conv_transpose_padding,
      conv_padding,
  ):
    if conv_transpose_padding == 'valid':
      self.skipTest('b/423621840')
    if conv_padding == 'causal_valid' and conv_transpose_padding == 'causal':
      self.skipTest('b/423604181')
    key = jax.random.PRNGKey(1234)

    l = combinators.Serial.Config([
        convolution.Conv1DTranspose.Config(
            filters=1,
            kernel_size=kernel_sizes[0],
            strides=strides[0],
            padding=conv_transpose_padding,
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_sizes[1],
            strides=strides[1],
            padding=conv_padding,
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
    ]).make()

    x = test_utils.random_sequence(1, 32, 1, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)

    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_sizes=[
          (1, 2),
          (2, 1),
          (2, 3),
          (3, 2),
          (2, 4),
          (4, 2),
          (2, 5),
          (5, 2),
      ],
      strides=[
          (1, 1),
          (1, 2),
          (2, 1),
          (2, 2),
          (2, 3),
          (3, 2),
          (1, 4),
          (4, 1),
      ],
      conv_padding=[
          'valid',
          'same',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
      conv_transpose_padding=[
          'valid',
          'same',
          'causal',
      ],
  )
  def test_serial_downsample_upsample_non_matching_kernel_size_stride(
      self,
      kernel_sizes: tuple[int, int],
      strides: tuple[int, int],
      conv_padding,
      conv_transpose_padding,
  ):
    if conv_transpose_padding == 'valid':
      self.skipTest('b/423621840')
    if (
        conv_padding in ('causal_valid', 'reverse_causal_valid')
        and conv_transpose_padding == 'causal'
    ):
      self.skipTest('b/423621841')
    key = jax.random.PRNGKey(1234)

    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_sizes[0],
            strides=strides[0],
            padding=conv_padding,
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        convolution.Conv1DTranspose.Config(
            filters=1,
            kernel_size=kernel_sizes[1],
            strides=strides[1],
            padding=conv_transpose_padding,
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
    ]).make()

    x = test_utils.random_sequence(1, 32, 1, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

  @parameterized.product(
      kernel_size=[1, 2, 3, 4, 5],
      stride=[1, 2, 3, 4],
  )
  def test_serial_latency_mixed(
      self,
      kernel_size: int,
      stride: int,
  ):
    key = jax.random.PRNGKey(1234)

    input_latency = kernel_size - 1
    output_latency = input_latency // stride
    delay_amount = -output_latency % stride

    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        dsp.Delay.Config(delay_amount, delay_layer_output=False),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=stride,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=kernel_size,
            strides=1,
            padding='causal',
            use_bias=False,
            precision='highest',
            name='conv3',
        ),
    ]).make()

    x = test_utils.random_sequence(1, 32, 1, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

  @parameterized.product(take_every_n=[2, 3, 4])
  def test_serial_usm(self, take_every_n: int):
    key = jax.random.PRNGKey(1234)

    frame_kernel_size = 513
    frame_stride = 160
    frame_input_latency = frame_kernel_size - 1
    frame_output_latency = frame_input_latency // frame_stride

    conv_kernel_size = 3
    conv_stride = 2

    conv_dilation_rate = 1
    conv1_input_latency = (
        utils.convolution_effective_kernel_size(
            conv_kernel_size, conv_dilation_rate
        )
        - 1
    )
    conv2_input_latency = conv1_input_latency
    conv1_output_latency = conv1_input_latency // conv_stride
    conv2_output_latency = conv2_input_latency // conv_stride
    conv3_output_latency = 0

    pre_conv1_accumulated_latency = frame_output_latency
    pre_conv1_delay = -pre_conv1_accumulated_latency % conv_stride

    assert (pre_conv1_accumulated_latency + pre_conv1_delay) % conv_stride == 0
    pre_conv2_accumulated_latency = (
        pre_conv1_accumulated_latency + pre_conv1_delay
    ) // conv_stride + conv1_output_latency
    pre_conv2_delay = -pre_conv2_accumulated_latency % conv_stride

    assert (pre_conv2_accumulated_latency + pre_conv2_delay) % conv_stride == 0
    pre_conv3_accumulated_latency = (
        pre_conv2_accumulated_latency + pre_conv2_delay
    ) // conv_stride + conv2_output_latency
    pre_conv3_delay = -pre_conv3_accumulated_latency % 1

    assert (pre_conv3_accumulated_latency + pre_conv3_delay) % 1 == 0
    pre_conv4_accumulated_latency = (
        pre_conv3_accumulated_latency + pre_conv3_delay
    ) // 1 + conv3_output_latency
    pre_conv4_delay = -pre_conv4_accumulated_latency % take_every_n

    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=frame_kernel_size,
            strides=frame_stride,
            dilation_rate=conv_dilation_rate,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='frame',
        ),
        dsp.Delay.Config(pre_conv1_delay, delay_layer_output=False),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=conv_kernel_size,
            strides=conv_stride,
            dilation_rate=conv_dilation_rate,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='conv1',
        ),
        dsp.Delay.Config(pre_conv2_delay, delay_layer_output=False),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=conv_kernel_size,
            strides=conv_stride,
            dilation_rate=conv_dilation_rate,
            padding='reverse_causal',
            use_bias=False,
            precision='highest',
            name='conv2',
        ),
        dsp.Delay.Config(pre_conv3_delay, delay_layer_output=False),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=conv_kernel_size,
            strides=1,
            dilation_rate=conv_dilation_rate,
            padding='causal',
            use_bias=False,
            precision='highest',
            name='conv3',
        ),
        # A reducer-like convolution.
        dsp.Delay.Config(pre_conv4_delay, delay_layer_output=False),
        convolution.Conv1D.Config(
            filters=1,
            kernel_size=1,
            strides=take_every_n,
            dilation_rate=1,
            use_bias=False,
            precision='highest',
            padding='causal',
            name='conv4',
        ),
    ]).make()

    x = test_utils.random_sequence(1, 16000, 1, random_lengths=False)

    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)


class Conv1DTest(test_utils.SequenceLayerTest):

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
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = params
    # Initialize the bias randomly so that we can tell it is being applied.
    l = convolution.Conv1D.Config(
        filters=2,
        kernel_size=kernel_size,
        strides=stride,
        dilation_rate=dilation_rate,
        padding=padding,
        bias_init=nn.initializers.normal(),
        name='conv1d',
    ).make()
    self.assertEqual(l.block_size, stride)
    self.assertEqual(1 / l.output_ratio, stride)
    self.assertEqual(l.name, 'conv1d')
    self.assertEqual(
        l.supports_step,
        padding
        in (
            'causal_valid',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
            'semicausal',
        ),
    )

    effective_kernel_size = utils.convolution_effective_kernel_size(
        kernel_size, dilation_rate
    )
    expected_input_latency = (
        effective_kernel_size - 1
        if padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(
        l.input_latency,
        expected_input_latency,
    )
    self.assertEqual(l.output_latency, expected_input_latency // stride)

    batch_size, channels = 2, 3

    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': jnp.zeros((kernel_size, channels, l.config.filters)),
                'bias': jnp.zeros((l.config.filters)),
            }
        },
    )

    output_spec = l.get_output_spec(x.channel_spec)
    self.assertEqual(output_spec.dtype, jnp.float32)
    self.assertEqual(output_spec.shape, (l.config.filters,))

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      x = test_utils.random_sequence(batch_size, time, channels)
      y = self.verify_contract(l, x, training=False)

      # Correctness test: Compare the layer-wise output to manually executing a
      # 1D convolution with the same weights and explicit padding of the input.
      kernel = variables['params']['kernel']
      bias = variables['params']['bias']

      explicit_padding = utils.convolution_explicit_padding(
          padding, kernel_size, stride, dilation_rate
      )

      values_golden = jax.lax.conv_general_dilated(
          x.values,
          kernel,
          window_strides=[stride],
          rhs_dilation=[dilation_rate],
          padding=[explicit_padding],
          dimension_numbers=('NHC', 'HIO', 'NHC'),
      )
      values_golden += jnp.reshape(
          bias, (1,) * (values_golden.ndim - 1) + (-1,)
      )
      mask_golden = convolution.compute_conv_mask(
          x.mask,
          kernel_size,
          stride,
          dilation_rate,
          padding,
          is_step=False,
      )

      # Apply masking.
      values_golden = values_golden * mask_golden[:, :, np.newaxis]

      chex.assert_trees_all_close(y.values, values_golden, atol=1e-5)
      chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      use_weight_norm=[False, True],
  )
  def test_conv1d_dtypes(
      self, input_dtype, param_dtype, compute_dtype, use_weight_norm
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.Conv1D.Config(
        filters=2,
        kernel_size=kernel_size,
        strides=stride,
        dilation_rate=dilation_rate,
        padding=padding,
        use_weight_norm=use_weight_norm,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='conv1d',
    ).make()

    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, channels, l.config.filters), param_dtype
            ),
            'bias': jnp.zeros((l.config.filters), param_dtype),
        }
    }
    if use_weight_norm:
      expected_variables['params']['scale'] = jnp.zeros((2), param_dtype)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      kernel_constraint=[
          normalization.L2WeightNormalization.Config(),
      ],
  )
  def test_conv1d_dtypes_with_kernel_constraint(
      self, input_dtype, param_dtype, compute_dtype, kernel_constraint
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.Conv1D.Config(
        filters=2,
        kernel_size=kernel_size,
        strides=stride,
        dilation_rate=dilation_rate,
        padding=padding,
        kernel_constraint=kernel_constraint,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='conv1d',
    ).make()

    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, channels, l.config.filters), param_dtype
            ),
            'bias': jnp.zeros((l.config.filters), param_dtype),
        }
    }
    if kernel_constraint is not None:
      expected_variables['params']['kernel_constraint'] = {
          'scale': jnp.ones((2), param_dtype)
      }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False)

  def _assert_masked_sequence_behavior(
      self,
      config: types.SequenceLayerConfig,
      xm: types.Sequence,
      *,
      expects_masked: bool,
  ) -> None:
    self.assertIs(type(xm), types.MaskedSequence)
    key = jax.random.PRNGKey(0)
    xu = xm.unmask()
    l = self.init_and_bind_layer(key, config.make(), xm)
    state = l.get_initial_state(xm.shape[0], xm.channel_spec, training=False)

    y_layer = l.layer(xm, training=False)
    y_step, _ = l.step(xm, state, training=False)
    y_unmasked_layer = l.layer(xu, training=False)
    y_unmasked_step, _ = l.step(xu, state, training=False)
    self.assertIs(type(y_unmasked_layer), types.Sequence)
    self.assertIs(type(y_unmasked_step), types.Sequence)

    if expects_masked:
      self.assertIs(type(y_layer), types.MaskedSequence)
      self.assertIs(type(y_step), types.MaskedSequence)
      self.verify_masked(y_layer)
      self.verify_masked(y_step)
    else:
      self.assertIs(type(y_layer), types.Sequence)
      self.assertIs(type(y_step), types.Sequence)
      self.verify_masked(y_layer.mask_invalid())
      self.verify_masked(y_step.mask_invalid())

  def test_conv1d_masked_sequence(self):
    xm = types.Sequence(
        jnp.ones((1, 4, 2), dtype=jnp.float32),
        jnp.array([[True, True, False, False]]),
    ).mask_invalid()

    self._assert_masked_sequence_behavior(
        convolution.Conv1D.Config(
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
        convolution.Conv1D.Config(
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
        convolution.Conv1D.Config(
            filters=2,
            kernel_size=1,
            padding='causal',
            use_bias=False,
            activation=jax.nn.sigmoid,
        ),
        xm,
        expects_masked=False,
    )
    # Semicausal kernel_size=2, strides=2 has buffer_width == 0; neither layer
    # nor step may return MaskedSequence since valid frames bleed into invalid
    # windows.
    xm_odd = types.Sequence(
        jnp.ones((1, 2, 2), dtype=jnp.float32),
        jnp.array([[True, False]]),
    ).mask_invalid()
    self._assert_masked_sequence_behavior(
        convolution.Conv1D.Config(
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

    # DepthwiseConv1D and SeparableConv1D: weight_factory alone preserves zero
    # on invalid frames, whereas input_factory or output_factory may not.
    weight_only_factory = convolution.ConvArrayConstraintFactory(
        weight_factory=MakeableIdentityArrayConstraint()
    )
    input_only_factory = convolution.ConvArrayConstraintFactory(
        input_factory=MakeableIdentityArrayConstraint()
    )
    output_only_factory = convolution.ConvArrayConstraintFactory(
        output_factory=MakeableIdentityArrayConstraint()
    )
    for config_fn in (
        lambda **kw: convolution.DepthwiseConv1D.Config(
            kernel_size=1, padding='causal', use_bias=False, **kw
        ),
        lambda **kw: convolution.SeparableConv1D.Config(
            filters=2, kernel_size=1, padding='causal', use_bias=False, **kw
        ),
    ):
      self._assert_masked_sequence_behavior(
          config_fn(), xm, expects_masked=True
      )
      self._assert_masked_sequence_behavior(
          config_fn(array_factory=weight_only_factory),
          xm,
          expects_masked=True,
      )
      self._assert_masked_sequence_behavior(
          config_fn(array_factory=input_only_factory),
          xm,
          expects_masked=False,
      )
      self._assert_masked_sequence_behavior(
          config_fn(array_factory=output_only_factory),
          xm,
          expects_masked=False,
      )
      self._assert_masked_sequence_behavior(
          config_fn(activation=jax.nn.sigmoid),
          xm,
          expects_masked=False,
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
      array_factory=[
          IdentityArrayFactory(),
          convolution.ConvArrayConstraintFactory(),
      ],
  )
  def test_depthwise_conv1d(self, params, padding, array_factory):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = params
    # Initialize the bias randomly so that we can tell it is being applied.
    l = convolution.DepthwiseConv1D.Config(
        kernel_size=kernel_size,
        strides=stride,
        depth_multiplier=2,
        dilation_rate=dilation_rate,
        bias_init=nn.initializers.normal(),
        padding=padding,
        name='depthwise_conv1d',
        array_factory=array_factory,
    ).make()
    self.assertEqual(l.block_size, stride)
    self.assertEqual(1 / l.output_ratio, stride)
    self.assertEqual(l.name, 'depthwise_conv1d')
    self.assertEqual(
        l.supports_step,
        padding
        in (
            'causal_valid',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
            'semicausal',
        ),
    )

    effective_kernel_size = utils.convolution_effective_kernel_size(
        kernel_size, dilation_rate
    )
    expected_input_latency = (
        effective_kernel_size - 1
        if padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(
        l.input_latency,
        expected_input_latency,
    )
    self.assertEqual(l.output_latency, expected_input_latency // stride)

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': jnp.zeros(
                    (kernel_size, 1, channels * l.config.depth_multiplier)
                ),
                'bias': jnp.zeros((channels * l.config.depth_multiplier)),
            }
        },
    )

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(l.get_output_shape_for_sequence(x), (6,))
      y = self.verify_contract(
          l,
          x,
          training=False,
          grad_rtol=1e-5,
          grad_atol=1e-5,
      )

      # Correctness test: Compare the layer-wise output to manually executing a
      # depthwise 1D convolution with the same weights and explicit padding of
      # the input.
      kernel = variables['params']['kernel']
      bias = variables['params']['bias']

      explicit_padding = utils.convolution_explicit_padding(
          padding, kernel_size, stride, dilation_rate
      )

      values_golden = jax.lax.conv_general_dilated(
          x.values,
          kernel,
          window_strides=[stride],
          rhs_dilation=[dilation_rate],
          padding=[explicit_padding],
          dimension_numbers=('NHC', 'HIO', 'NHC'),
          feature_group_count=channels,
      )
      values_golden += jnp.reshape(
          bias, (1,) * (values_golden.ndim - 1) + (-1,)
      )
      mask_golden = convolution.compute_conv_mask(
          x.mask, kernel_size, stride, dilation_rate, padding, is_step=False
      )

      # Apply masking.
      values_golden = values_golden * mask_golden[:, :, np.newaxis]

      chex.assert_trees_all_close(y.values, values_golden)
      chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      use_weight_norm=[False, True],
  )
  def test_depthwise_conv1d_dtypes(
      self, input_dtype, param_dtype, compute_dtype, use_weight_norm
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.DepthwiseConv1D.Config(
        kernel_size=kernel_size,
        strides=stride,
        depth_multiplier=2,
        dilation_rate=dilation_rate,
        padding=padding,
        use_weight_norm=use_weight_norm,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='depthwise_conv1d',
    ).make()

    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, 1, channels * l.config.depth_multiplier),
                param_dtype,
            ),
            'bias': jnp.zeros(
                (channels * l.config.depth_multiplier), param_dtype
            ),
        }
    }
    if use_weight_norm:
      expected_variables['params']['scale'] = jnp.zeros((6), param_dtype)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      kernel_constraint=[
          normalization.L2WeightNormalization.Config(),
      ],
  )
  def test_depthwise_conv1d_dtypes_with_kernel_constraint(
      self, input_dtype, param_dtype, compute_dtype, kernel_constraint
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.DepthwiseConv1D.Config(
        kernel_size=kernel_size,
        strides=stride,
        depth_multiplier=2,
        dilation_rate=dilation_rate,
        padding=padding,
        kernel_constraint=kernel_constraint,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='depthwise_conv1d',
    ).make()

    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, 1, channels * l.config.depth_multiplier),
                param_dtype,
            ),
            'bias': jnp.zeros(
                (channels * l.config.depth_multiplier), param_dtype
            ),
        }
    }
    if kernel_constraint is not None:
      expected_variables['params']['kernel_constraint'] = {
          'scale': jnp.ones((channels * l.config.depth_multiplier), param_dtype)
      }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)

  def test_tf_equivalence(self):
    key = jax.random.PRNGKey(1234)
    param_dtype = jnp.float32
    filters, kernel_size, stride, dilation_rate, padding = 2, 3, 1, 1, 'same'
    l = convolution.Conv1D.Config(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        use_bias=False,
        strides=stride,
        padding=padding,
        use_weight_norm=False,
    ).make()
    batch_size, time, channels = 2, 20, 5
    x = test_utils.random_sequence(
        batch_size,
        time,
        channels,
    )
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    expected_variables = {
        'params': {
            'kernel': jnp.zeros((kernel_size, channels, filters), param_dtype),
        }
    }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )

    y = l.layer(x, training=False).mask_invalid()

    l_tf = tf.keras.layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        strides=stride,
        padding=padding,
        dilation_rate=dilation_rate,
        use_bias=False,
    )

    x_tf = tf.convert_to_tensor(x.values)
    l_tf.build(x_tf.shape)
    l_tf.kernel.assign(variables['params']['kernel'])
    y_tf = types.Sequence(l_tf(x_tf).numpy(), y.mask).mask_invalid()

    self.assertSequencesClose(y, y_tf)

    for i in range(5):
      x = test_utils.random_sequence(
          batch_size,
          time + i,
          channels,
      )
      y = l.layer(x, training=False).mask_invalid()
      y_tf = types.Sequence(
          l_tf(tf.convert_to_tensor(x.values)).numpy(), y.mask
      ).mask_invalid()
      self.assertSequencesClose(y, y_tf)

  @parameterized.product(
      params=[
          (1, 1, 1),
          (2, 1, 1),
          (3, 1, 1),
          (3, 2, 1),
          (3, 1, 2),
          (3, 2, 2),
          (7, 3, 2),
      ],
      padding=[
          'valid',
          'same',
          'causal_valid',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
      depth_multiplier=[1, 2],
      array_factory=[
          IdentityArrayFactory(),
          convolution.ConvArrayConstraintFactory(),
      ],
  )
  def test_separable_conv1d(
      self, params, padding, depth_multiplier, array_factory
  ):
    key = jax.random.PRNGKey(42)
    kernel_size, stride, dilation_rate = params

    l = convolution.SeparableConv1D.Config(
        filters=4,
        kernel_size=kernel_size,
        strides=stride,
        depth_multiplier=depth_multiplier,
        dilation_rate=dilation_rate,
        padding=padding,
        bias_init=nn.initializers.normal(),
        name='separable_conv1d',
        array_factory=array_factory,
    ).make()

    with self.subTest('Properties'):
      self.assertEqual(l.block_size, stride)
      self.assertEqual(1 / l.output_ratio, stride)
      self.assertEqual(l.name, 'separable_conv1d')

      effective_kernel_size = utils.convolution_effective_kernel_size(
          kernel_size, dilation_rate
      )
      expected_input_latency = (
          effective_kernel_size - 1
          if padding in ('reverse_causal_valid', 'reverse_causal')
          else 0
      )
      self.assertEqual(
          l.input_latency,
          expected_input_latency,
      )
      self.assertEqual(l.output_latency, expected_input_latency // stride)

    batch_size, channels = 2, 3
    x_init = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x_init)
    variables = flax.core.meta.unbox(l.variables)

    with self.subTest('Initialization and Shapes'):
      depthwise_out_features = channels * depth_multiplier
      chex.assert_trees_all_equal_shapes_and_dtypes(
          variables,
          {
              'params': {
                  'depthwise_kernel': jnp.zeros(
                      (kernel_size, 1, depthwise_out_features)
                  ),
                  'pointwise_kernel': jnp.zeros(
                      (1, depthwise_out_features, l.config.filters)
                  ),
                  'bias': jnp.zeros((l.config.filters)),
              }
          },
      )

      output_spec = l.get_output_spec(x_init.channel_spec)
      self.assertEqual(output_spec.dtype, jnp.float32)
      self.assertEqual(output_spec.shape, (l.config.filters,))

    with self.subTest('Golden Comparison'):
      for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
        x = test_utils.random_sequence(batch_size, time, channels)
        y = self.verify_contract(
            l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5
        )

        # Golden comparison
        depthwise_kernel = variables['params']['depthwise_kernel']
        pointwise_kernel = variables['params']['pointwise_kernel']
        bias = variables['params']['bias']

        explicit_padding = utils.convolution_explicit_padding(
            padding, kernel_size, stride, dilation_rate
        )

        # 1. Depthwise
        y_depthwise = jax.lax.conv_general_dilated(
            x.values,
            depthwise_kernel,
            window_strides=[stride],
            rhs_dilation=[dilation_rate],
            padding=[explicit_padding],
            dimension_numbers=('NHC', 'HIO', 'NHC'),
            feature_group_count=channels,
        )

        # 2. Pointwise
        values_golden = jax.lax.conv_general_dilated(
            y_depthwise,
            pointwise_kernel,
            window_strides=[1],
            rhs_dilation=[1],
            padding='VALID',
            dimension_numbers=('NHC', 'HIO', 'NHC'),
            feature_group_count=1,
        )

        values_golden += jnp.reshape(
            bias, (1,) * (values_golden.ndim - 1) + (-1,)
        )

        mask_golden = convolution.compute_conv_mask(
            x.mask,
            kernel_size,
            stride,
            dilation_rate,
            padding,
            is_step=False,
        )

        # Apply masking.
        values_golden = values_golden * mask_golden[:, :, np.newaxis]

        chex.assert_trees_all_close(y.values, values_golden, atol=1e-5)
        chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      use_weight_norm=[False, True],
  )
  def test_separable_conv1d_dtypes(
      self, input_dtype, param_dtype, compute_dtype, use_weight_norm
  ):
    key = jax.random.PRNGKey(0)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.SeparableConv1D.Config(
        filters=4,
        kernel_size=kernel_size,
        strides=stride,
        dilation_rate=dilation_rate,
        padding=padding,
        use_weight_norm=use_weight_norm,
        param_dtype=param_dtype,
        compute_dtype=compute_dtype,
        name='separable_conv1d',
    ).make()

    x = test_utils.random_sequence(2, 10, 3)
    x = x.apply_values(lambda v: v.astype(input_dtype))

    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

  def test_separable_conv1d_array_factory_and_metadata(self):
    key = jax.random.PRNGKey(0)
    l = convolution.SeparableConv1D.Config(
        filters=4,
        kernel_size=3,
        array_factory=AxisSensitiveArrayFactory(),
        name='sep_conv',
    ).make()

    x = test_utils.random_sequence(2, 10, 3)
    variables = l.init(key, x, training=False)

    # Check projectable and axes_types metadata before unboxing variables.
    dw_kernel = variables['params']['depthwise_kernel']
    pw_kernel = variables['params']['pointwise_kernel']
    self.assertIsInstance(dw_kernel, meta.Partitioned)
    self.assertIsInstance(pw_kernel, meta.Partitioned)
    # `projectable` and `axes_types` are only attached by the internal
    # `meta.Partitioned`; the open-source `flax.core.meta.Partitioned` drops
    # them, so only assert on them when present.
    for kernel in (dw_kernel, pw_kernel):
      if hasattr(kernel, 'projectable'):
        self.assertTrue(getattr(kernel, 'projectable'))
      if hasattr(kernel, 'axes_types'):
        self.assertEqual(
            getattr(kernel, 'axes_types'),
            (meta.AxisType.FANIN, meta.AxisType.FANIN, None),
        )

    l = self.init_and_bind_layer(key, l, x)
    unboxed_vars = flax.core.meta.unbox(l.variables)
    self.assertIn('depthwise_weight_compression', unboxed_vars['params'])
    self.assertIn('pointwise_weight_compression', unboxed_vars['params'])

    self.verify_contract(l, x, training=False)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      kernel_constraint=[
          normalization.L2WeightNormalization.Config(),
      ],
  )
  def test_separable_conv1d_dtypes_with_kernel_constraint(
      self, input_dtype, param_dtype, compute_dtype, kernel_constraint
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.SeparableConv1D.Config(
        filters=2,
        kernel_size=kernel_size,
        strides=stride,
        dilation_rate=dilation_rate,
        padding=padding,
        kernel_constraint=kernel_constraint,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='separable_conv1d',
    ).make()

    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'depthwise_kernel': jnp.zeros(
                (kernel_size, 1, channels * l.config.depth_multiplier),
                param_dtype,
            ),
            'pointwise_kernel': jnp.zeros(
                (
                    1,
                    channels * l.config.depth_multiplier,
                    l.config.filters,
                ),
                param_dtype,
            ),
            'bias': jnp.zeros((l.config.filters), param_dtype),
        }
    }
    if kernel_constraint is not None:
      expected_variables['params']['depthwise_constraint'] = {
          'scale': jnp.ones((channels * l.config.depth_multiplier), param_dtype)
      }
      expected_variables['params']['pointwise_constraint'] = {
          'scale': jnp.ones((l.config.filters), param_dtype)
      }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False)

  @parameterized.parameters(0, -1)
  def test_separable_conv1d_rejects_non_positive_depth_multiplier(
      self, depth_multiplier
  ):
    # A depth_multiplier < 1 would silently build a layer with a zero-width
    # depthwise stage whose output is just the (broadcast) bias.
    with self.assertRaisesRegex(ValueError, 'depth_multiplier'):
      convolution.SeparableConv1D.Config(
          filters=2, kernel_size=3, depth_multiplier=depth_multiplier
      )


class Conv1DTransposeTest(test_utils.SequenceLayerTest):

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
          # kernel_size smaller, equal and larger than even dilation_rate.
          # TODO(rryan): Support dilated transpose convolution.
          # (1, 1, 2),
          # (2, 1, 2),
          # (3, 1, 2),
          # kernel_size smaller, equal and larger than odd dilation_rate.
          # TODO(rryan): Support dilated transpose convolution.
          # (1, 1, 3),
          # (2, 1, 3),
          # (3, 1, 3),
      ],
      padding=['causal', 'valid', 'same'],
  )
  def test_conv1d_transpose(self, params, padding):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = params
    l = convolution.Conv1DTranspose.Config(
        filters=2,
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
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': jnp.zeros(
                    (kernel_size, channels, 2),
                ),
                'bias': jnp.zeros((2,)),
            }
        },
    )

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, channels)
        self.assertEqual(l.get_output_shape_for_sequence(x), (2,))
        y = self.verify_contract(
            l,
            x,
            training=False,
            grad_rtol=1e-5,
            grad_atol=1e-5,
        )

        # Correctness test: Compare the layer-wise output to manually executing
        # a transpose 1D convolution with the same weights and explicit padding
        # of the input.
        kernel = variables['params']['kernel']
        bias = variables['params']['bias']

        explicit_padding = convolution.transpose_conv_explicit_padding(
            kernel_size, stride, dilation_rate, padding
        )

        values_golden = jax.lax.conv_transpose(
            x.values,
            kernel,
            strides=(stride,),
            padding=(explicit_padding,),
            rhs_dilation=(dilation_rate,),
            dimension_numbers=('NHC', 'HIO', 'NHC'),
        )
        values_golden += jnp.reshape(
            bias, (1,) * (values_golden.ndim - 1) + (-1,)
        )
        mask_golden = convolution.compute_conv_transpose_mask(
            x.mask, kernel_size, stride, dilation_rate, padding
        )

        # Apply masking.
        values_golden = values_golden * mask_golden[:, :, np.newaxis]

        chex.assert_trees_all_close(
            y.values, values_golden, rtol=1e-6, atol=1e-6
        )
        chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      use_weight_norm=[False, True],
  )
  def test_conv1d_transpose_dtypes(
      self, input_dtype, param_dtype, compute_dtype, use_weight_norm
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, dilation_rate = 3, 2, 1
    padding = 'same'
    l = convolution.Conv1DTranspose.Config(
        filters=2,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        strides=stride,
        padding=padding,
        use_weight_norm=use_weight_norm,
        compute_dtype=compute_dtype,
        name='transpose_conv1d',
    ).make()

    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    expected_variables = {
        'params': {
            'kernel': jnp.zeros((kernel_size, channels, 2), param_dtype),
            'bias': jnp.zeros((2,), param_dtype),
        }
    }
    if use_weight_norm:
      expected_variables['params']['scale'] = jnp.zeros((2), param_dtype)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)

  def test_conv1d_transpose_spectral_weight_norm_updates_in_training(self):
    key = jax.random.PRNGKey(0)
    l = convolution.Conv1DTranspose.Config(
        filters=2,
        kernel_size=2,
        padding='causal',
        kernel_constraint=normalization.SpectralWeightNormalization.Config(),
    ).make()
    x = types.Sequence(
        jnp.arange(1, 9, dtype=jnp.float32).reshape(1, 4, 2),
        jnp.ones((1, 4), dtype=jnp.bool_),
    )
    variables = l.init(key, x, training=True)
    u_init = jax.tree.leaves(
        variables['batch_stats']['kernel_constraint']['u']
    )[0]

    _, mut_layer = l.apply(
        variables, x, training=True, mutable=['batch_stats'], method=l.layer
    )
    u_layer = jax.tree.leaves(
        mut_layer['batch_stats']['kernel_constraint']['u']
    )[0]
    self.assertFalse(bool(jnp.array_equal(u_init, u_layer)))

    state = l.bind(variables).get_initial_state(
        1, x.channel_spec, training=True
    )
    _, mut_step = l.apply(
        variables,
        x[:, :1],
        state,
        training=True,
        mutable=['batch_stats'],
        method=l.step,
    )
    u_step = jax.tree.leaves(mut_step['batch_stats']['kernel_constraint']['u'])[
        0
    ]
    self.assertFalse(bool(jnp.array_equal(u_init, u_step)))

  def test_conv1d_transpose_groups_invalid(self):
    key = jax.random.PRNGKey(1234)
    l = convolution.Conv1DTranspose.Config(
        filters=2,
        kernel_size=3,
        groups=2,
        name='transpose_conv1d',
    ).make()

    # 3 channels is not divisible into 2 groups.
    batch_size, time, channels = 2, 20, 3
    x = test_utils.random_sequence(
        batch_size, time, channels, dtype=jnp.float32
    )
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_tf_equivalence(self):
    key = jax.random.PRNGKey(1234)
    param_dtype = jnp.float32
    filters, kernel_size, stride, dilation_rate, padding = 2, 3, 2, 1, 'same'
    l = convolution.Conv1DTranspose.Config(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        use_bias=False,
        strides=stride,
        padding=padding,
        use_weight_norm=False,
    ).make()
    batch_size, time, channels = 2, 20, 5
    x = test_utils.random_sequence(
        batch_size,
        time,
        channels,
    )
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    expected_variables = {
        'params': {
            'kernel': jnp.zeros((kernel_size, channels, filters), param_dtype),
        }
    }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )

    y = l.layer(x, training=False).mask_invalid()

    l_tf = tf.keras.layers.Conv1DTranspose(
        filters=filters,
        kernel_size=kernel_size,
        strides=stride,
        padding=padding,
        dilation_rate=dilation_rate,
        use_bias=False,
    )

    x_tf = tf.convert_to_tensor(x.values)
    l_tf.build(x_tf.shape)
    l_tf.kernel.assign(
        jnp.flip(
            jnp.transpose(variables['params']['kernel'], [0, 2, 1]), axis=0
        )
    )
    y_tf = l_tf(x_tf)

    y_tf = types.Sequence(y_tf.numpy(), y.mask).mask_invalid()

    self.assertSequencesClose(y, y_tf)

  @parameterized.parameters(
      (2, 2, 3, 'causal', {0: (0, 0), 1: (-1, -1)}),
      (2, 2, 2, 'causal', {0: (-1, 0), 1: None}),
      (3, 3, 2, 'causal', {0: (0, 0), 1: (-1, -1), 2: (0, 0)}),
  )
  def test_dilated_strided_transpose_conv_receptive_field(
      self, kernel_size, strides, dilation_rate, padding, expected_rf_per_step
  ):
    key = jax.random.PRNGKey(0)
    l = convolution.Conv1DTranspose.Config(
        filters=2,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        padding=padding,
    ).make()
    x = test_utils.random_sequence(2, 5, 3, low_length=1)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.receptive_field_per_step, expected_rf_per_step)
    self.verify_contract(l, x, training=False)


class SincFilter1DTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      params=[
          (1, 1),
          (1, 2),
          (2, 1),
          (2, 2),
          (2, 3),
          (3, 2),
          (3, 3),
          (3, 4),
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
  def test_sinc_filter1d(self, params, padding):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride = params
    l = convolution.SincFilter1D.Config(
        kernel_size=kernel_size,
        strides=stride,
        cutoff=0.35,
        kaiser_beta=6.0,
        padding=padding,
        name='sinc_filter1d',
    ).make()
    self.assertEqual(l.block_size, stride)
    self.assertEqual(1 / l.output_ratio, stride)
    self.assertEqual(l.name, 'sinc_filter1d')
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

    expected_input_latency = (
        kernel_size - 1
        if padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(l.input_latency, expected_input_latency)
    self.assertEqual(l.output_latency, expected_input_latency // stride)

    batch_size, channels = 2, 3
    x_init = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x_init)
    self.assertEmpty(l.variables)

    sinc_filter = convolution._kaiser_sinc_filter1d(0.35, 6.0, kernel_size)
    kernel = jnp.tile(
        sinc_filter[:, jnp.newaxis, jnp.newaxis], (1, 1, channels)
    )
    explicit_padding = utils.convolution_explicit_padding(
        padding, kernel_size, stride, 1
    )

    for time in range(10 * l.block_size - 1, 10 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, channels)
        self.assertEqual(l.get_output_shape_for_sequence(x), (channels,))
        y = self.verify_contract(
            l,
            x,
            training=False,
            grad_rtol=1e-5,
            grad_atol=1e-5,
        )
        self.assertEmpty(l.variables)

        x_masked = x.mask_invalid() if kernel_size > 1 else x
        values_golden = jax.lax.conv_general_dilated(
            x_masked.values,
            kernel,
            window_strides=(stride,),
            padding=(explicit_padding,),
            dimension_numbers=('NHC', 'HIO', 'NHC'),
            feature_group_count=channels,
        )
        mask_golden = convolution.compute_conv_mask(
            x.mask, kernel_size, stride, 1, padding, is_step=False
        )
        values_golden = values_golden * mask_golden[:, :, np.newaxis]
        chex.assert_trees_all_close(
            y.values, values_golden, rtol=1e-6, atol=1e-6
        )
        chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
  )
  def test_sinc_filter1d_dtypes(self, input_dtype, compute_dtype):
    key = jax.random.PRNGKey(1234)
    l = convolution.SincFilter1D.Config(
        kernel_size=5,
        strides=2,
        cutoff=0.25,
        padding='causal',
        compute_dtype=compute_dtype,
        name='sinc_filter1d',
    ).make()
    x = test_utils.random_sequence(2, 20, 3, dtype=input_dtype)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEmpty(l.variables)
    expected_dtype = compute_dtype if compute_dtype is not None else input_dtype
    self.assertEqual(l.get_output_dtype(input_dtype), expected_dtype)
    tol = 3e-2 if expected_dtype == jnp.bfloat16 else 1e-6
    grad_tol = 3e-2 if expected_dtype == jnp.bfloat16 else 1e-5
    y = self.verify_contract(
        l,
        x,
        training=False,
        rtol=tol,
        atol=tol,
        grad_rtol=grad_tol,
        grad_atol=grad_tol,
    )
    self.assertEqual(y.dtype, expected_dtype)

  def test_sinc_filter1d_tf_equivalence_and_validation(self):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, cutoff, kaiser_beta = 7, 2, 0.25, 8.0
    l = convolution.SincFilter1D.Config(
        kernel_size=kernel_size,
        strides=stride,
        cutoff=cutoff,
        kaiser_beta=kaiser_beta,
        padding='valid',
    ).make()
    x = test_utils.random_sequence(2, 21, 4, random_lengths=False)
    l = self.init_and_bind_layer(key, l, x)
    y = l.layer(x, training=False).mask_invalid()

    sinc_filter = np.asarray(
        convolution._kaiser_sinc_filter1d(cutoff, kaiser_beta, kernel_size)
    )
    # Unit DC gain check: filter coefficients sum to 1.0 and are symmetric.
    np.testing.assert_allclose(np.sum(sinc_filter), 1.0, atol=1e-6)
    np.testing.assert_allclose(sinc_filter, sinc_filter[::-1], atol=1e-6)

    tf_filter = tf.tile(
        tf.constant(sinc_filter, dtype=tf.float32)[
            :, tf.newaxis, tf.newaxis, tf.newaxis
        ],
        [1, 1, 4, 1],
    )
    y_tf = tf.nn.depthwise_conv2d(
        tf.convert_to_tensor(x.values)[:, :, tf.newaxis, :],
        tf_filter,
        strides=[1, stride, stride, 1],
        padding='VALID',
    )
    y_tf = types.Sequence(tf.squeeze(y_tf, 2).numpy(), y.mask).mask_invalid()
    self.assertSequencesClose(y, y_tf, rtol=1e-6, atol=1e-6)

    with self.assertRaises(ValueError):
      convolution.SincFilter1D.Config(kernel_size=0)
    with self.assertRaises(ValueError):
      convolution.SincFilter1D.Config(kernel_size=3, strides=0)
    with self.assertRaises(ValueError):
      convolution.SincFilter1D.Config(kernel_size=3, cutoff=0.0)
    with self.assertRaises(ValueError):
      convolution.SincFilter1D.Config(kernel_size=3, cutoff=0.6)
    invalid_padding: Any = 'invalid'
    with self.assertRaises(ValueError):
      convolution.SincFilter1D.Config(kernel_size=3, padding=invalid_padding)
    with self.assertRaises(ValueError):
      l.get_output_shape((3, 4))

  def test_sinc_filter1d_masked_sequence(self):
    key = jax.random.PRNGKey(1234)
    x_masked = test_utils.random_sequence(2, 8, 3).mask_invalid()
    x_unmasked = x_masked.unmask()
    self.assertIsInstance(x_masked, types.MaskedSequence)
    self.assertIs(type(x_unmasked), types.Sequence)

    l_pointwise = self.init_and_bind_layer(
        key,
        convolution.SincFilter1D.Config(kernel_size=1, padding='causal').make(),
        x_masked,
    )
    state_pointwise = l_pointwise.get_initial_state(
        x_masked.shape[0], x_masked.channel_spec, training=False
    )
    y_masked = l_pointwise.layer(x_masked, training=False)
    y_masked_step, _ = l_pointwise.step(
        x_masked, state_pointwise, training=False
    )
    self.assertIsInstance(y_masked, types.MaskedSequence)
    self.assertIsInstance(y_masked_step, types.MaskedSequence)
    self.verify_masked(y_masked)
    self.verify_masked(y_masked_step)

    y_unmasked = l_pointwise.layer(x_unmasked, training=False)
    y_unmasked_step, _ = l_pointwise.step(
        x_unmasked, state_pointwise, training=False
    )
    self.assertIs(type(y_unmasked), types.Sequence)
    self.assertIs(type(y_unmasked_step), types.Sequence)

    l_wide = self.init_and_bind_layer(
        key,
        convolution.SincFilter1D.Config(kernel_size=2, padding='causal').make(),
        x_masked,
    )
    state_wide = l_wide.get_initial_state(
        x_masked.shape[0], x_masked.channel_spec, training=False
    )
    y_wide = l_wide.layer(x_masked, training=False)
    y_wide_step, _ = l_wide.step(x_masked, state_wide, training=False)
    self.assertIs(type(y_wide), types.Sequence)
    self.assertIs(type(y_wide_step), types.Sequence)


class SincFilter1DTransposeTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      params=[
          (1, 1),
          (1, 2),
          (2, 1),
          (2, 2),
          (2, 3),
          (3, 2),
          (3, 3),
          (3, 4),
      ],
      padding=['causal', 'valid', 'same'],
  )
  def test_sinc_filter1d_transpose(self, params, padding):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride = params
    l = convolution.SincFilter1DTranspose.Config(
        kernel_size=kernel_size,
        strides=stride,
        cutoff=0.35,
        kaiser_beta=6.0,
        padding=padding,
        name='sinc_filter1d_transpose',
    ).make()
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, stride)
    self.assertEqual(l.name, 'sinc_filter1d_transpose')
    self.assertEqual(l.supports_step, padding == 'causal')

    batch_size, channels = 2, 3
    x_init = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x_init)
    self.assertEmpty(l.variables)

    sinc_filter = convolution._kaiser_sinc_filter1d(0.35, 6.0, kernel_size)
    # Build an explicit block-diagonal [kernel_size, channels, channels] kernel
    # to cross-check against standard ungrouped jax.lax.conv_transpose.
    dense_kernel = (
        sinc_filter[:, jnp.newaxis, jnp.newaxis]
        * jnp.eye(channels, dtype=jnp.float32)[jnp.newaxis, :, :]
    )
    explicit_padding = convolution.transpose_conv_explicit_padding(
        kernel_size, stride, 1, padding
    )

    for time in range(10 * l.block_size - 1, 10 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, channels)
        self.assertEqual(l.get_output_shape_for_sequence(x), (channels,))
        y = self.verify_contract(
            l,
            x,
            training=False,
            grad_rtol=1e-5,
            grad_atol=1e-5,
        )
        self.assertEmpty(l.variables)

        x_masked = x.mask_invalid() if kernel_size > 1 else x
        values_golden = jax.lax.conv_transpose(
            x_masked.values,
            dense_kernel,
            strides=(stride,),
            padding=(explicit_padding,),
            dimension_numbers=('NHC', 'HIO', 'NHC'),
        )
        mask_golden = convolution.compute_conv_transpose_mask(
            x.mask, kernel_size, stride, 1, padding
        )
        values_golden = values_golden * mask_golden[:, :, np.newaxis]
        chex.assert_trees_all_close(
            y.values, values_golden, rtol=1e-6, atol=1e-6
        )
        chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
  )
  def test_sinc_filter1d_transpose_dtypes(self, input_dtype, compute_dtype):
    key = jax.random.PRNGKey(1234)
    l = convolution.SincFilter1DTranspose.Config(
        kernel_size=5,
        strides=2,
        cutoff=0.25,
        padding='causal',
        compute_dtype=compute_dtype,
        name='sinc_filter1d_transpose',
    ).make()
    x = test_utils.random_sequence(2, 20, 3, dtype=input_dtype)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEmpty(l.variables)
    expected_dtype = compute_dtype if compute_dtype is not None else input_dtype
    self.assertEqual(l.get_output_dtype(input_dtype), expected_dtype)
    tol = 3e-2 if expected_dtype == jnp.bfloat16 else 1e-6
    grad_tol = 3e-2 if expected_dtype == jnp.bfloat16 else 1e-5
    y = self.verify_contract(
        l,
        x,
        training=False,
        rtol=tol,
        atol=tol,
        grad_rtol=grad_tol,
        grad_atol=grad_tol,
    )
    self.assertEqual(y.dtype, expected_dtype)

  def test_sinc_filter1d_transpose_tf_equivalence_and_validation(self):
    key = jax.random.PRNGKey(1234)
    kernel_size, stride, cutoff, kaiser_beta = 7, 2, 0.25, 8.0
    l = convolution.SincFilter1DTranspose.Config(
        kernel_size=kernel_size,
        strides=stride,
        cutoff=cutoff,
        kaiser_beta=kaiser_beta,
        padding='same',
    ).make()
    batch_size, time, channels = 2, 15, 4
    x = test_utils.random_sequence(
        batch_size, time, channels, random_lengths=False
    )
    l = self.init_and_bind_layer(key, l, x)
    y = l.layer(x, training=False).mask_invalid()

    sinc_filter = np.asarray(
        convolution._kaiser_sinc_filter1d(cutoff, kaiser_beta, kernel_size)
    )
    tf_filter = tf.tile(
        tf.constant(sinc_filter, dtype=tf.float32)[
            :, tf.newaxis, tf.newaxis, tf.newaxis
        ],
        [1, 1, channels, 1],
    )
    y_tf = tf.nn.depthwise_conv2d_backprop_input(
        input_sizes=[batch_size, time * stride, 1, channels],
        filter=tf_filter,
        out_backprop=tf.convert_to_tensor(x.values)[:, :, tf.newaxis, :],
        strides=[1, stride, stride, 1],
        padding='SAME',
    )
    y_tf = types.Sequence(tf.squeeze(y_tf, 2).numpy(), y.mask).mask_invalid()
    self.assertSequencesClose(y, y_tf, rtol=1e-6, atol=1e-6)

    with self.assertRaises(ValueError):
      convolution.SincFilter1DTranspose.Config(kernel_size=0)
    with self.assertRaises(ValueError):
      convolution.SincFilter1DTranspose.Config(kernel_size=3, strides=0)
    with self.assertRaises(ValueError):
      convolution.SincFilter1DTranspose.Config(kernel_size=3, cutoff=0.0)
    with self.assertRaises(ValueError):
      convolution.SincFilter1DTranspose.Config(kernel_size=3, cutoff=0.6)
    with self.assertRaises(ValueError):
      convolution.SincFilter1DTranspose.Config(
          kernel_size=3, padding='reverse_causal'
      )
    with self.assertRaises(ValueError):
      l.get_output_shape((3, 4))


if __name__ == '__main__':
  test_utils.main()
