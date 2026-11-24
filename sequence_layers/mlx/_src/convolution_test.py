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
"""Tests for convolution MLX sequence layers."""

from typing import override

from absl.testing import parameterized
import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import convolution
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import convolution1d_behaviors as convolution1d_spec
from sequence_layers.specs._src import convolution2d_behaviors as convolution2d_spec
from sequence_layers.specs._src import convolution_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class ValidationTest(test_utils.SequenceLayerTest, spec.ValidationTest):
  pass


class ConstructionTest(test_utils.SequenceLayerTest):
  """Tests that `Layer(config)` and `config.make()` agree."""

  @parameterized.parameters(
      (sl.Conv1D, sl.Conv1D.Config(filters=4, kernel_size=3)),
      (sl.Conv1DTranspose, sl.Conv1DTranspose.Config(filters=4, kernel_size=3)),
      (sl.Conv2D, sl.Conv2D.Config(filters=4, kernel_size=(3, 3))),
      (
          sl.Conv2DTranspose,
          sl.Conv2DTranspose.Config(filters=4, kernel_size=(3, 3)),
      ),
      (sl.DepthwiseConv1D, sl.DepthwiseConv1D.Config(kernel_size=3)),
  )
  def test_make(self, layer_cls, config):
    layer = config.make()
    self.assertIsInstance(layer, layer_cls)
    self.assertEqual(layer.config, config)
    self.assertEqual(layer_cls(config).config, config)

  @parameterized.parameters(
      sl.Conv1D.Config(
          filters=4,
          kernel_size=3,
          padding='causal',
          bias_init=sl.initializers.normal(0.1),
      ),
      sl.Conv1DTranspose.Config(
          filters=4,
          kernel_size=3,
          padding='causal',
          bias_init=sl.initializers.normal(0.1),
      ),
  )
  def test_sequential_builds_draw_distinct_weights_unless_reseeded(
      self, config
  ):
    x = sl.Sequence(
        mx.ones((1, 4, 3), dtype=mx.float32),
        mx.ones((1, 4), dtype=mx.bool_),
    )
    mx.random.seed(42)
    layer_a = self.init_layer(config.make(), x)
    layer_b = self.init_layer(config.make(), x)
    self.assertFalse(
        np.array_equal(np.array(layer_a.kernel), np.array(layer_b.kernel))
    )
    self.assertFalse(
        np.array_equal(np.array(layer_a.bias), np.array(layer_b.bias))
    )

    mx.random.seed(42)
    layer_reseeded = self.init_layer(config.make(), x)
    np.testing.assert_array_equal(
        np.array(layer_reseeded.kernel), np.array(layer_a.kernel)
    )
    np.testing.assert_array_equal(
        np.array(layer_reseeded.bias), np.array(layer_a.bias)
    )


class ComputeConvMaskTest(
    test_utils.SequenceLayerTest, spec.ComputeConvMaskTest
):

  @override
  def _compute_conv_mask(
      self,
      mask: mx.array,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types.PaddingModeString,
  ) -> mx.array:
    return convolution.compute_conv_mask(
        mask, kernel_size, stride, dilation_rate, padding, is_step=False
    )


class DTypeTest(test_utils.SequenceLayerTest, spec.DTypeTest):

  @override
  def _check_param_dtype(self, l, param_dtype: mx.Dtype) -> None:
    self.assertEqual(l.kernel.dtype, param_dtype)
    self.assertEqual(l.bias.dtype, param_dtype)

  @override
  def _unsupported_input_dtypes(self) -> tuple[mx.Dtype, ...]:
    # MLX convolutions accept only real floating-point inputs.
    return super()._unsupported_input_dtypes() + (mx.complex64,)

  @parameterized.parameters(*spec.LAYER_NAMES)
  def test_get_initial_state_rejects_unsupported_dtypes(self, layer):
    config, channel_shape = self._make_dtype_test_config(layer)
    l = config.make()
    for bad_dtype in self._unsupported_input_dtypes():
      with self.subTest(dtype=str(bad_dtype)):
        with self.assertRaises(ValueError):
          l.get_initial_state(
              2, types.ChannelSpec(channel_shape, bad_dtype), training=False
          )

  @parameterized.product(
      layer=spec.LAYER_NAMES, field=('param_dtype', 'compute_dtype')
  )
  def test_rejects_complex_param_and_compute_dtypes(self, layer, field):
    config, channel_shape = self._make_dtype_test_config(
        layer, **{field: mx.complex64}
    )
    l = config.make()
    with self.assertRaisesRegex(ValueError, f'complex {field}'):
      l.get_output_dtype(mx.float32)
    with self.assertRaisesRegex(ValueError, f'complex {field}'):
      l.get_output_spec(types.ChannelSpec(channel_shape, mx.float32))


def _assert_conv_params(
    test: test_utils.SequenceLayerTest,
    l: types.SequenceLayer,
    kernel_shape: tuple[int, ...],
    out_features: int,
) -> None:
  """Checks float32 `kernel` of `(out_features, *kernel_shape)` and `bias`."""
  params = l.parameters()
  test.assertEqual(params['kernel'].shape, (out_features, *kernel_shape))
  test.assertEqual(params['kernel'].dtype, mx.float32)
  test.assertEqual(params['bias'].shape, (out_features,))
  test.assertEqual(params['bias'].dtype, mx.float32)


def _assert_masked_golden(
    test: test_utils.SequenceLayerTest,
    y: types.Sequence,
    values_golden: mx.array,
    mask_golden: mx.array,
) -> None:
  mask_shape = mask_golden.shape + (1,) * (values_golden.ndim - 2)
  values_golden = values_golden * mask_golden.reshape(mask_shape)
  test.assertAllClose(
      y.mask_invalid().values, values_golden, atol=1e-5, rtol=1e-5
  )
  test.assertAllEqual(y.mask, mask_golden)


def _assert_conv_golden(
    test: test_utils.SequenceLayerTest,
    l: types.SequenceLayer,
    x: types.Sequence,
    y: types.Sequence,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    paddings: tuple[types.PaddingModeString | tuple[int, int], ...],
    groups: int,
) -> None:
  """Checks `y` against `mx.conv_general` with the same kernel and bias."""
  rank = len(paddings)
  pads = [
      utils.convolution_explicit_padding(p, kernel_size, stride, dilation_rate)
      for p in paddings
  ]
  ek = (kernel_size - 1) * dilation_rate + 1
  padded_sizes = [
      n + pad_l + pad_r
      for n, (pad_l, pad_r) in zip(x.values.shape[1:-1], pads, strict=True)
  ]
  if any(n < ek for n in padded_sizes):
    output_sizes = [max(0, (n - ek) // stride + 1) for n in padded_sizes]
    values_golden = mx.zeros(
        (x.values.shape[0], *output_sizes, l.kernel.shape[0]),
        dtype=x.values.dtype,
    )
  else:
    values_golden = mx.conv_general(
        x.values,
        l.kernel,
        stride=(stride,) * rank,
        padding=([p[0] for p in pads], [p[1] for p in pads]),
        kernel_dilation=(dilation_rate,) * rank,
        groups=groups,
    )
  mask_golden = convolution.compute_conv_mask(
      x.mask, kernel_size, stride, dilation_rate, paddings[0], is_step=False
  )
  _assert_masked_golden(test, y, values_golden + l.bias, mask_golden)


def _assert_conv_transpose_golden(
    test: test_utils.SequenceLayerTest,
    l: types.SequenceLayer,
    x: types.Sequence,
    y: types.Sequence,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    paddings: tuple[types.PaddingModeString, ...],
) -> None:
  """Checks `y` against a flipped, input-dilated `mx.conv_general`."""
  rank = len(paddings)
  pads = [
      convolution.transpose_conv_explicit_padding(
          kernel_size, stride, dilation_rate, p
      )
      for p in paddings
  ]
  values_golden = mx.conv_general(
      x.values,
      l.kernel,
      stride=1,
      padding=([p[0] for p in pads], [p[1] for p in pads]),
      kernel_dilation=(dilation_rate,) * rank,
      input_dilation=(stride,) * rank,
      groups=l.config.groups,
      flip=True,
  )
  mask_golden = convolution.compute_conv_transpose_mask(
      x.mask, kernel_size, stride, dilation_rate, paddings[0]
  )
  _assert_masked_golden(test, y, values_golden + l.bias, mask_golden)


class Conv1DTest(test_utils.SequenceLayerTest, convolution1d_spec.Conv1DTest):

  @override
  def _check_conv1d_variables(
      self, l, kernel_size: int, channels: int, filters: int
  ) -> None:
    _assert_conv_params(self, l, (kernel_size, channels), filters)

  @override
  def _check_conv1d_golden(
      self,
      l,
      x,
      y,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types.PaddingModeString,
  ) -> None:
    _assert_conv_golden(
        self,
        l,
        x,
        y,
        kernel_size,
        stride,
        dilation_rate,
        (padding,),
        l.config.groups,
    )

  def test_lazy_parameters(self):
    layer = convolution.Conv1D.Config(
        filters=4, kernel_size=1, padding='causal', use_bias=False
    ).make()
    self.assertEmpty(layer.parameters())
    x = self.random_sequence(2, 5, 3, random_mask=True)
    layer.layer(x, training=False)
    self.assertEqual(set(layer.parameters()), {'kernel'})
    self.assertEqual(layer.kernel.shape, (4, 1, 3))


class DepthwiseConv1DTest(
    test_utils.SequenceLayerTest, convolution1d_spec.DepthwiseConv1DTest
):

  @override
  def _check_depthwise_conv1d_variables(
      self, l, kernel_size: int, channels: int, depth_multiplier: int
  ) -> None:
    _assert_conv_params(self, l, (kernel_size, 1), channels * depth_multiplier)

  @override
  def _check_depthwise_conv1d_golden(
      self,
      l,
      x,
      y,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types.PaddingModeString,
      channels: int,
  ) -> None:
    _assert_conv_golden(
        self,
        l,
        x,
        y,
        kernel_size,
        stride,
        dilation_rate,
        (padding,),
        channels,
    )


class Conv1DTransposeTest(
    test_utils.SequenceLayerTest, convolution1d_spec.Conv1DTransposeTest
):

  @override
  def _check_conv1d_transpose_variables(
      self, l, kernel_size: int, channels: int, filters: int
  ) -> None:
    _assert_conv_params(self, l, (kernel_size, channels), filters)

  @override
  def _check_conv1d_transpose_golden(
      self,
      l,
      x,
      y,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types.PaddingModeString,
  ) -> None:
    _assert_conv_transpose_golden(
        self, l, x, y, kernel_size, stride, dilation_rate, (padding,)
    )


class Conv2DTest(test_utils.SequenceLayerTest, convolution2d_spec.Conv2DTest):

  @override
  def _check_conv2d_variables(
      self, l, kernel_size: int, channels: int, filters: int
  ) -> None:
    _assert_conv_params(self, l, (kernel_size, kernel_size, channels), filters)

  @override
  def _check_conv2d_golden(
      self,
      l,
      x,
      y,
      kernel_size: int,
      strides: int,
      dilation_rate: int,
      time_padding: types.PaddingModeString,
      spatial_padding: types.PaddingModeString | tuple[int, int],
  ) -> None:
    _assert_conv_golden(
        self,
        l,
        x,
        y,
        kernel_size,
        strides,
        dilation_rate,
        (time_padding, spatial_padding),
        l.config.groups,
    )


class Conv2DTransposeTest(
    test_utils.SequenceLayerTest, convolution2d_spec.Conv2DTransposeTest
):

  @override
  def _check_conv2d_transpose_variables(
      self, l, kernel_size: int, channels: int, filters: int
  ) -> None:
    _assert_conv_params(self, l, (kernel_size, kernel_size, channels), filters)

  @override
  def _check_conv2d_transpose_golden(
      self,
      l,
      x,
      y,
      kernel_size: int,
      strides: int,
      dilation_rate: int,
      time_padding: types.PaddingModeString,
      spatial_padding: types.PaddingModeString,
  ) -> None:
    _assert_conv_transpose_golden(
        self,
        l,
        x,
        y,
        kernel_size,
        strides,
        dilation_rate,
        (time_padding, spatial_padding),
    )


if __name__ == '__main__':
  test_utils.main()
