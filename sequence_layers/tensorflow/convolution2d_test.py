# Copyright 2023 Google LLC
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
"""Tests for sequence_layers.tensorflow.convolution."""

from absl.testing import parameterized
import sequence_layers.tensorflow as sl
from sequence_layers.tensorflow import test_util
from sequence_layers.tensorflow import utils
import tensorflow.compat.v2 as tf


def _get_conv_output_size(
    padding, input_size, kernel_size, stride, dilation_rate
):
  if padding in ('same', 'causal', 'reverse_causal'):
    # Ceiling division.
    return (input_size + stride - 1) // stride
  else:
    output_size = input_size - (kernel_size - 1) * dilation_rate
    # Ceiling division.
    return (output_size + stride - 1) // stride


class ConvolutionTest(test_util.SequenceLayerTest, parameterized.TestCase):

  @parameterized.product(
      kernel_size_strides_dilation_rate=(
          (1, 1, 1),
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          (3, 2, 1),
          (3, 3, 1),
          (3, 4, 1),
          (1, 1, 2),
          (2, 1, 2),
          (3, 1, 2),
          (1, 1, 3),
          (2, 1, 3),
          (3, 1, 3),
      ),
      time_padding=('same', 'valid', 'causal', 'reverse_causal'),
      spatial_padding=('same', 'valid', 'causal', 'reverse_causal'),
      weight_norm=(False, True),
  )
  def test_conv2d(
      self,
      kernel_size_strides_dilation_rate,
      time_padding,
      spatial_padding,
      weight_norm,
  ):
    kernel_size, strides, dilation_rate = kernel_size_strides_dilation_rate
    with tf.name_scope('test'):
      l = sl.Conv2D(
          filters=2,
          kernel_size=kernel_size,
          strides=strides,
          spatial_padding=spatial_padding,
          dilation_rate=dilation_rate,
          bias_initializer=tf.random_uniform_initializer,
          time_padding=time_padding,
          weight_norm=weight_norm,
      )
    self.assertEqual(l.block_size, strides)
    self.assertEqual(1 / l.output_ratio, strides)

    batch_size, spatial, channels = 2, 11, 3
    for time in range(10 * l.block_size - 1, 10 * l.block_size + 2):
      x = self.random_sequence(batch_size, time, spatial, channels)
      spatial_output = _get_conv_output_size(
          spatial_padding, spatial, kernel_size, strides, dilation_rate
      )
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          tf.TensorShape([spatial_output, 2]),
      )
      x_np, y_np = self.verify_contract(l, x, training=False)
      expected_variables = 3 if weight_norm else 2
      self.assertLen(l.variables, expected_variables)
      self.assertLen(l.trainable_variables, expected_variables)
      if weight_norm:
        self.assertIsInstance(l._layer, utils.WeightNorm)
        self.assertCountEqual(
            [v.name for v in l.variables],
            [
                'test/conv2d/weight_norm/kernel:0',
                'test/conv2d/weight_norm/bias:0',
                'test/conv2d/weight_norm/g:0',
            ],
        )
      else:
        self.assertIsInstance(l._layer, tf.keras.layers.Conv2D)
        self.assertCountEqual(
            [v.name for v in l.variables],
            ['test/conv2d/kernel:0', 'test/conv2d/bias:0'],
        )

      # Correctness test: Compare the layer-wise output to manually executing
      # a 2D convolution with the same weights. We manually pad the
      # input to be causal in time and have same/valid behavior over space.
      if weight_norm:
        v, bias, g = l.trainable_variables
        assert 'kernel' in v.name
        assert 'bias' in bias.name
        kernel = tf.nn.l2_normalize(v, axis=[0, 1, 2]) * g
      else:
        kernel, bias = l.trainable_variables
        assert 'kernel' in kernel.name
        assert 'bias' in bias.name

      explicit_time_padding = test_util.convolution_explicit_padding(
          time_padding, kernel_size, dilation_rate
      )
      explicit_spatial_padding = test_util.convolution_explicit_padding(
          spatial_padding, kernel_size, dilation_rate
      )

      x_np_values = tf.pad(
          x_np.values,
          [(0, 0), explicit_time_padding, explicit_spatial_padding, (0, 0)],
      )
      if time_padding == 'causal':
        x_np_mask = tf.pad(
            x_np.mask, [(0, 0), explicit_time_padding], constant_values=1.0
        )
      else:
        x_np_mask = x_np.mask

      values_golden = tf.nn.conv2d(
          x_np_values,
          kernel,
          strides=strides,
          dilations=dilation_rate,
          padding='VALID',
      )
      values_golden = tf.nn.bias_add(values_golden, bias)
      mask_golden = test_util.conv1d_mask(
          x_np_mask, kernel_size, strides, dilation_rate, time_padding
      )

      # Apply masking.
      values_golden = values_golden * mask_golden[:, :, tf.newaxis, tf.newaxis]
      values_golden, mask_golden = self.evaluate([values_golden, mask_golden])

      self.assertAllClose(y_np.values, values_golden)
      self.assertAllEqual(y_np.mask, mask_golden)
    self.verify_tflite_step(l, x, rtol=1e-6, atol=1e-6)

  @parameterized.product(
      kernel_size_strides_dilation_rate=(
          (1, 1, 1),
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          (3, 2, 1),
          (3, 4, 1),
          (1, 1, 2),
          (2, 1, 2),
          (3, 1, 2),
          (1, 1, 3),
          (2, 1, 3),
          (3, 1, 3),
      ),
      time_padding=('causal', 'valid', 'same', 'reverse_causal'),
      spatial_padding=('causal', 'valid', 'same', 'reverse_causal'),
  )
  def test_depthwise_conv2d(
      self, kernel_size_strides_dilation_rate, time_padding, spatial_padding
  ):
    kernel_size, strides, dilation_rate = kernel_size_strides_dilation_rate
    # Initialize the bias randomly so that we can tell it is being applied.
    with tf.name_scope('test'):
      l = sl.DepthwiseConv2D(
          kernel_size=kernel_size,
          strides=strides,
          spatial_padding=spatial_padding,
          depth_multiplier=2,
          dilation_rate=dilation_rate,
          bias_initializer=tf.random_uniform_initializer,
          time_padding=time_padding,
      )
    self.assertEqual(l.block_size, strides)
    self.assertEqual(1 / l.output_ratio, strides)

    batch_size, spatial, channels = 2, 11, 3
    for time in range(10 * l.block_size - 1, 10 * l.block_size + 2):
      x = self.random_sequence(batch_size, time, spatial, channels)
      spatial_output = _get_conv_output_size(
          spatial_padding, spatial, kernel_size, strides, dilation_rate
      )
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          tf.TensorShape([spatial_output, 6]),
      )
      x_np, y_np = self.verify_contract(l, x, training=False)
      self.assertLen(l.variables, 2)
      self.assertLen(l.trainable_variables, 2)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/depthwise_conv2d/depthwise_kernel:0',
              'test/depthwise_conv2d/bias:0',
          ],
      )

      # Correctness test: Compare the layer-wise output to manually executing
      # a depthwise 2D convolution with the same weights. We manually pad the
      # input to be causal in time and have same/valid behavior over space.
      kernel, bias = l.trainable_variables
      assert 'kernel' in kernel.name
      assert 'bias' in bias.name

      explicit_time_padding = test_util.convolution_explicit_padding(
          time_padding, kernel_size, dilation_rate
      )
      explicit_spatial_padding = test_util.convolution_explicit_padding(
          spatial_padding, kernel_size, dilation_rate
      )

      x_np_values = tf.pad(
          x_np.values,
          [(0, 0), explicit_time_padding, explicit_spatial_padding, (0, 0)],
      )
      if time_padding == 'causal':
        x_np_mask = tf.pad(
            x_np.mask, [(0, 0), explicit_time_padding], constant_values=1.0
        )
      else:
        x_np_mask = x_np.mask

      values_golden = tf.nn.depthwise_conv2d(
          x_np_values,
          kernel,
          strides=(1, strides, strides, 1),
          dilations=(dilation_rate, dilation_rate),
          padding='VALID',
      )
      values_golden = tf.nn.bias_add(values_golden, bias)
      mask_golden = test_util.conv1d_mask(
          x_np_mask, kernel_size, strides, dilation_rate, time_padding
      )

      # Apply masking.
      values_golden = values_golden * mask_golden[:, :, tf.newaxis, tf.newaxis]
      values_golden, mask_golden = self.evaluate([values_golden, mask_golden])

      self.assertAllClose(y_np.values, values_golden)
      self.assertAllEqual(y_np.mask, mask_golden)
    self.verify_tflite_step(l, x)

  @parameterized.product(
      kernel_size_strides_dilation_rate=(
          (1, 1, 1),
          (2, 1, 1),
          (2, 2, 1),
          (2, 3, 1),
          (3, 2, 1),
          (3, 4, 1),
          (1, 1, 2),
          (2, 1, 2),
          (3, 1, 2),
          (1, 1, 3),
          (2, 1, 3),
          (3, 1, 3),
      ),
      time_padding=('causal', 'valid', 'same', 'reverse_causal'),
      spatial_padding=('causal', 'valid', 'same', 'reverse_causal'),
  )
  def test_separable_conv2d(
      self, kernel_size_strides_dilation_rate, time_padding, spatial_padding
  ):
    kernel_size, strides, dilation_rate = kernel_size_strides_dilation_rate
    # Initialize the bias randomly so that we can tell it is being applied.
    with tf.name_scope('test'):
      l = sl.SeparableConv2D(
          filters=3,
          kernel_size=kernel_size,
          strides=strides,
          spatial_padding=spatial_padding,
          depth_multiplier=2,
          dilation_rate=dilation_rate,
          bias_initializer=tf.random_uniform_initializer,
          time_padding=time_padding,
      )
    self.assertEqual(l.block_size, strides)
    self.assertEqual(1 / l.output_ratio, strides)

    batch_size, spatial, channels = 2, 11, 3
    for time in range(10 * l.block_size - 1, 10 * l.block_size + 2):
      x = self.random_sequence(batch_size, time, spatial, channels)
      spatial_output = _get_conv_output_size(
          spatial_padding, spatial, kernel_size, strides, dilation_rate
      )
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          tf.TensorShape([spatial_output, 3]),
      )
      x_np, y_np = self.verify_contract(l, x, training=False)
      self.assertLen(l.variables, 3)
      self.assertLen(l.trainable_variables, 3)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/separable_conv2d/depthwise_kernel:0',
              'test/separable_conv2d/pointwise_kernel:0',
              'test/separable_conv2d/bias:0',
          ],
      )

      # Correctness test: Compare the layer-wise output to manually executing
      # a separable 2D convolution with the same weights. We manually pad the
      # input to be causal in time and have same/valid behavior over space.
      depthwise_kernel, pointwise_kernel, bias = l.trainable_variables
      assert 'depthwise_kernel' in depthwise_kernel.name
      assert 'pointwise_kernel' in pointwise_kernel.name
      assert 'bias' in bias.name

      explicit_time_padding = test_util.convolution_explicit_padding(
          time_padding, kernel_size, dilation_rate
      )
      explicit_spatial_padding = test_util.convolution_explicit_padding(
          spatial_padding, kernel_size, dilation_rate
      )

      x_np_values = tf.pad(
          x_np.values,
          [(0, 0), explicit_time_padding, explicit_spatial_padding, (0, 0)],
      )
      if time_padding == 'causal':
        x_np_mask = tf.pad(
            x_np.mask, [(0, 0), explicit_time_padding], constant_values=1.0
        )
      else:
        x_np_mask = x_np.mask

      values_golden = tf.nn.separable_conv2d(
          x_np_values,
          depthwise_kernel,
          pointwise_kernel,
          strides=(1, strides, strides, 1),
          dilations=(dilation_rate, dilation_rate),
          padding='VALID',
      )
      values_golden = tf.nn.bias_add(values_golden, bias)
      mask_golden = test_util.conv1d_mask(
          x_np_mask, kernel_size, strides, dilation_rate, time_padding
      )

      # Apply masking.
      values_golden = values_golden * mask_golden[:, :, tf.newaxis, tf.newaxis]
      values_golden, mask_golden = self.evaluate([values_golden, mask_golden])

      self.assertAllClose(y_np.values, values_golden)
      self.assertAllEqual(y_np.mask, mask_golden)
    self.verify_tflite_step(l, x)

  @parameterized.product(
      layer_type=(
          'conv2d',
          'conv2d_weight_norm',
          'depthwise_conv2d',
          'separable_conv2d',
      ),
      kernel_size_dilation_rate=(
          ((2, 3), (1, 2)),
          ((3, 2), (2, 1)),
          ((2, 3), (3, 2)),
      ),
      time_padding=('causal', 'valid', 'same', 'reverse_causal'),
      spatial_padding=('causal', 'valid', 'same', 'reverse_causal'),
  )
  def test_asymmetric_dilated_conv2d(
      self,
      layer_type,
      kernel_size_dilation_rate,
      time_padding,
      spatial_padding,
  ):
    kernel_size, dilation_rate = kernel_size_dilation_rate
    strides = (1, 1)
    batch_size, spatial, channels = 2, 11, 3

    with tf.name_scope('test'):
      if layer_type in ('conv2d', 'conv2d_weight_norm'):
        weight_norm = layer_type == 'conv2d_weight_norm'
        out_channels = 2
        l = sl.Conv2D(
            filters=out_channels,
            kernel_size=kernel_size,
            strides=strides,
            spatial_padding=spatial_padding,
            dilation_rate=dilation_rate,
            bias_initializer=tf.random_uniform_initializer,
            time_padding=time_padding,
            weight_norm=weight_norm,
        )
      elif layer_type == 'depthwise_conv2d':
        out_channels = channels * 2
        l = sl.DepthwiseConv2D(
            kernel_size=kernel_size,
            strides=strides,
            spatial_padding=spatial_padding,
            depth_multiplier=2,
            dilation_rate=dilation_rate,
            bias_initializer=tf.random_uniform_initializer,
            time_padding=time_padding,
        )
      else:
        assert layer_type == 'separable_conv2d'
        out_channels = 4
        l = sl.SeparableConv2D(
            filters=out_channels,
            kernel_size=kernel_size,
            strides=strides,
            spatial_padding=spatial_padding,
            depth_multiplier=2,
            dilation_rate=dilation_rate,
            bias_initializer=tf.random_uniform_initializer,
            time_padding=time_padding,
        )

    for time in range(10 * l.block_size - 1, 10 * l.block_size + 2):
      x = self.random_sequence(batch_size, time, spatial, channels)
      spatial_output = _get_conv_output_size(
          spatial_padding,
          spatial,
          kernel_size[1],
          strides[1],
          dilation_rate[1],
      )
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          tf.TensorShape([spatial_output, out_channels]),
      )
      x_np, y_np = self.verify_contract(l, x, training=False)

      explicit_time_padding = test_util.convolution_explicit_padding(
          time_padding, kernel_size[0], dilation_rate[0]
      )
      explicit_spatial_padding = test_util.convolution_explicit_padding(
          spatial_padding, kernel_size[1], dilation_rate[1]
      )
      x_np_values = tf.pad(
          x_np.values,
          [(0, 0), explicit_time_padding, explicit_spatial_padding, (0, 0)],
      )
      if time_padding == 'causal':
        x_np_mask = tf.pad(
            x_np.mask, [(0, 0), explicit_time_padding], constant_values=1.0
        )
      else:
        x_np_mask = x_np.mask

      if layer_type == 'conv2d_weight_norm':
        v, bias, g = l.trainable_variables
        kernel = tf.nn.l2_normalize(v, axis=[0, 1, 2]) * g
        values_golden = tf.nn.conv2d(
            x_np_values,
            kernel,
            strides=strides,
            dilations=dilation_rate,
            padding='VALID',
        )
      elif layer_type == 'conv2d':
        kernel, bias = l.trainable_variables
        values_golden = tf.nn.conv2d(
            x_np_values,
            kernel,
            strides=strides,
            dilations=dilation_rate,
            padding='VALID',
        )
      elif layer_type == 'depthwise_conv2d':
        kernel, bias = l.trainable_variables
        values_golden = tf.nn.depthwise_conv2d(
            x_np_values,
            kernel,
            strides=(1, strides[0], strides[1], 1),
            dilations=dilation_rate,
            padding='VALID',
        )
      else:
        depthwise_kernel, pointwise_kernel, bias = l.trainable_variables
        values_golden = tf.nn.separable_conv2d(
            x_np_values,
            depthwise_kernel,
            pointwise_kernel,
            strides=(1, strides[0], strides[1], 1),
            dilations=dilation_rate,
            padding='VALID',
        )

      values_golden = tf.nn.bias_add(values_golden, bias)
      mask_golden = test_util.conv1d_mask(
          x_np_mask, kernel_size[0], strides[0], dilation_rate[0], time_padding
      )
      values_golden = values_golden * mask_golden[:, :, tf.newaxis, tf.newaxis]
      values_golden, mask_golden = self.evaluate([values_golden, mask_golden])

      self.assertAllClose(y_np.values, values_golden)
      self.assertAllEqual(y_np.mask, mask_golden)
    self.verify_tflite_step(l, x, rtol=1e-6, atol=1e-6)

  def test_dilated_conv2d_tf1_graph_dynamic_time(self):
    sample = self.random_sequence(2, 9, 11, 3)
    sample_values = sample.values.numpy()
    sample_mask = sample.mask.numpy()

    with tf.Graph().as_default():
      values_ph = tf.compat.v1.placeholder(
          tf.float32, shape=[None, None, 11, 3]
      )
      mask_ph = tf.compat.v1.placeholder(tf.float32, shape=[None, None])
      x = sl.Sequence(values_ph, mask_ph)

      layers_and_channels = [
          (
              sl.Conv2D(
                  filters=4,
                  kernel_size=(2, 3),
                  strides=1,
                  spatial_padding='valid',
                  dilation_rate=(2, 3),
                  time_padding='causal',
              ),
              4,
          ),
          (
              sl.DepthwiseConv2D(
                  kernel_size=(2, 3),
                  strides=1,
                  spatial_padding='valid',
                  depth_multiplier=2,
                  dilation_rate=(2, 3),
                  time_padding='causal',
              ),
              6,
          ),
          (
              sl.SeparableConv2D(
                  filters=5,
                  kernel_size=(2, 3),
                  strides=1,
                  spatial_padding='valid',
                  depth_multiplier=2,
                  dilation_rate=(2, 3),
                  time_padding='causal',
              ),
              5,
          ),
      ]

      outputs = []
      for layer, expected_channels in layers_and_channels:
        y = layer.layer(x, training=False)
        self.assertEqual(
            y.channel_shape, tf.TensorShape([5, expected_channels])
        )
        self.assertEqual(
            y.values.shape.as_list(), [None, None, 5, expected_channels]
        )
        s0 = layer.get_initial_state(x)
        y_step, _ = layer.step(x, s0, training=False)
        self.assertEqual(
            y_step.channel_shape, tf.TensorShape([5, expected_channels])
        )
        outputs.append(y.values)

      with tf.compat.v1.Session() as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        evaluated = sess.run(
            outputs, feed_dict={values_ph: sample_values, mask_ph: sample_mask}
        )
        for out_val, (_, expected_channels) in zip(
            evaluated, layers_and_channels
        ):
          self.assertEqual(out_val.shape, (2, 9, 5, expected_channels))


if __name__ == '__main__':
  tf.test.main()
