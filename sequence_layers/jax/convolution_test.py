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
"""Tests for convolution helpers."""

from typing import override

from absl.testing import parameterized
import flax
import jax
import jax.numpy as jnp
from sequence_layers.jax import convolution
from sequence_layers.jax import normalization
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import convolution_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class ValidationTest(test_utils.SequenceLayerTest, spec.ValidationTest):
  pass


class DTypeTest(test_utils.SequenceLayerTest, spec.DTypeTest):

  @override
  def _check_param_dtype(self, l, param_dtype: jnp.dtype) -> None:
    params = flax.core.meta.unbox(l.variables)['params']
    self.assertEqual(params['kernel'].dtype, param_dtype)
    self.assertEqual(params['bias'].dtype, param_dtype)


class ComputeConvMaskTest(
    test_utils.SequenceLayerTest, spec.ComputeConvMaskTest
):

  @override
  def _compute_conv_mask(
      self,
      mask: jax.Array,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types.PaddingModeString,
  ) -> jax.Array:
    return convolution.compute_conv_mask(
        mask, kernel_size, stride, dilation_rate, padding, is_step=False
    )

  @parameterized.product(
      params=[
          (1, 1, 1),
          (1, 2, 1),
          (1, 1, 2),
          (5, 1, 1),
          (5, 2, 1),
          (5, 1, 2),
          (5, 3, 1),
          (2, 2, 1),
          (2, 1, 2),
          (3, 3, 1),
          (4, 4, 1),
          (3, 4, 1),
          (3, 1, 4),
      ],
      padding=[
          'same',
          'causal',
          'reverse_causal',
          'semicausal',
      ],
  )
  def test_step_mask_matches_one_hot_conv(self, params, padding):
    kernel_size, stride, dilation_rate = params
    past_pad, future_pad = utils.convolution_explicit_padding(
        types.validate_padding(padding), kernel_size, stride, dilation_rate
    )
    kernel = jnp.array([0] * past_pad + [1] + [0] * future_pad, jnp.float32)
    key = jax.random.PRNGKey(1234)
    for key, maxlen in zip(jax.random.split(key, 4), [0, 1, 16, 17]):
      mask = jax.random.uniform(key, shape=[3, maxlen]) > 0.5
      if maxlen:
        expected = jax.lax.conv_general_dilated(
            mask[:, :, jnp.newaxis].astype(jnp.float32),
            kernel[:, jnp.newaxis, jnp.newaxis],
            window_strides=[stride],
            padding='VALID',
            dimension_numbers=('NHC', 'HIO', 'NHC'),
        )[:, :, 0].astype(jnp.bool_)
      else:
        expected = jnp.zeros([3, 0], jnp.bool_)
      actual = convolution.compute_conv_mask(
          mask,
          kernel_size,
          stride,
          dilation_rate,
          padding,
          is_step=True,
      )
      self.assertAllEqual(actual, expected)

  def test_valid_padding(self):
    def check(mask, kernel_size, stride, dilation_rate, padding, expected):
      actual = convolution.compute_conv_mask(
          jnp.asarray(mask),
          kernel_size=kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
          padding=padding,
          is_step=False,
      )
      self.assertAllEqual(actual, jnp.asarray(expected))

    # kernel_size > stride
    check(
        mask=[[True, True, True, False]],
        kernel_size=3,
        stride=2,
        dilation_rate=1,
        padding='valid',
        expected=[[
            True,
        ]],
    )

    # kernel_size == stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=3,
        stride=3,
        dilation_rate=1,
        padding='valid',
        expected=[[True, True]],
    )

    # kernel_size < stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=2,
        stride=3,
        dilation_rate=1,
        padding='valid',
        expected=[[True, True]],
    )

    # kernel dilation
    check(
        mask=[[True, False, True, False, True, False, True, False]],
        kernel_size=3,
        stride=1,
        dilation_rate=2,
        padding='valid',
        expected=[[True, False, True, False]],
    )

  def test_causal_valid_padding(self):
    # TODO(rryan): Consider merging with `test_valid_padding` since they are
    # the same except for whether the output length equals the input length.
    def check(mask, kernel_size, stride, dilation_rate, padding, expected):
      actual = convolution.compute_conv_mask(
          jnp.asarray(mask),
          kernel_size=kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
          padding=padding,
          is_step=False,
      )
      self.assertAllEqual(actual, jnp.asarray(expected))

    # kernel_size > stride
    check(
        mask=[[True, True, True, False]],
        kernel_size=3,
        stride=2,
        dilation_rate=1,
        padding='causal_valid',
        expected=[[
            True,
            True,
        ]],
    )

    # kernel_size == stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=3,
        stride=3,
        dilation_rate=1,
        padding='causal_valid',
        expected=[[True, True, False]],
    )

    # kernel_size < stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=2,
        stride=3,
        dilation_rate=1,
        padding='causal_valid',
        expected=[[True, True, False]],
    )

    # kernel dilation
    check(
        mask=[[True, False, True, False, True, False, True, False]],
        kernel_size=3,
        stride=1,
        dilation_rate=2,
        padding='causal_valid',
        expected=[[True, False, True, False, True, False, True, False]],
    )

  def test_reverse_causal_valid_padding(self):
    # TODO(rryan): Consider merging with `test_valid_padding` since they are
    # the same except for whether the output length equals the input length.
    def check(mask, kernel_size, stride, dilation_rate, padding, expected):
      actual = convolution.compute_conv_mask(
          jnp.asarray(mask),
          kernel_size=kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
          padding=padding,
          is_step=False,
      )
      self.assertAllEqual(actual, jnp.asarray(expected))

    # kernel_size > stride
    check(
        mask=[[True, True, True, False]],
        kernel_size=3,
        stride=2,
        dilation_rate=1,
        padding='reverse_causal_valid',
        expected=[[
            True,
            False,
        ]],
    )

    # kernel_size == stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=3,
        stride=3,
        dilation_rate=1,
        padding='reverse_causal_valid',
        expected=[[True, True, False]],
    )

    # kernel_size < stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=2,
        stride=3,
        dilation_rate=1,
        padding='reverse_causal_valid',
        expected=[[True, True, False]],
    )

    # kernel dilation
    check(
        mask=[[True, False, True, False, True, False, True, False]],
        kernel_size=3,
        stride=1,
        dilation_rate=2,
        padding='reverse_causal_valid',
        expected=[[True, False, True, False, False, False, False, False]],
    )

  @parameterized.parameters('same', 'causal', 'reverse_causal')
  def test_same_like_padding(self, padding):
    def check(mask, kernel_size, stride, dilation_rate, padding, expected):
      actual = convolution.compute_conv_mask(
          jnp.asarray(mask),
          kernel_size=kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
          padding=padding,
          is_step=False,
      )
      self.assertAllEqual(actual, jnp.asarray(expected))

    # kernel_size > stride
    check(
        mask=[[True, True, True, False]],
        kernel_size=3,
        stride=2,
        dilation_rate=1,
        padding=padding,
        expected=[[
            True,
            True,
        ]],
    )

    # kernel_size == stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=3,
        stride=3,
        dilation_rate=1,
        padding=padding,
        expected=[[True, True, False]],
    )

    # kernel_size < stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=2,
        stride=3,
        dilation_rate=1,
        padding=padding,
        expected=[[True, True, False]],
    )

    # kernel dilation
    check(
        mask=[[True, False, True, False, True, False, True, False]],
        kernel_size=3,
        stride=1,
        dilation_rate=2,
        padding=padding,
        expected=[[True, False, True, False, True, False, True, False]],
    )

  def test_semicausal(self):
    def check(mask, kernel_size, stride, dilation_rate, padding, expected):
      actual = convolution.compute_conv_mask(
          jnp.asarray(mask),
          kernel_size=kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
          padding=padding,
          is_step=False,
      )
      self.assertAllEqual(actual, jnp.asarray(expected))

    # kernel_size > stride
    check(
        mask=[[True, True, True, False]],
        kernel_size=3,
        stride=2,
        dilation_rate=1,
        padding='semicausal',
        expected=[[
            True,
            True,
        ]],
    )

    # kernel_size == stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=3,
        stride=3,
        dilation_rate=1,
        padding='semicausal',
        expected=[[True, True, False]],
    )

    # kernel_size < stride
    check(
        mask=[[True, True, True, True, True, True, False]],
        kernel_size=2,
        stride=3,
        dilation_rate=1,
        padding='semicausal',
        expected=[[True, True, False]],
    )

    # kernel dilation
    check(
        mask=[[True, False, True, False, True, False, True, False]],
        kernel_size=3,
        stride=1,
        dilation_rate=2,
        padding='semicausal',
        expected=[[True, False, True, False, True, False, True, False]],
    )

  def test_semicausal_full_padding(self):
    def check(mask, kernel_size, stride, dilation_rate, padding, expected):
      actual = convolution.compute_conv_mask(
          jnp.asarray(mask),
          kernel_size=kernel_size,
          stride=stride,
          dilation_rate=dilation_rate,
          padding=padding,
          is_step=False,
      )
      self.assertAllEqual(actual, jnp.asarray(expected))

    # kernel_size > stride
    check(
        mask=[[True, True, True, False]],
        kernel_size=3,
        stride=2,
        dilation_rate=1,
        padding='semicausal_full',
        expected=[[
            True,
            True,
            False,
        ]],
    )

    # kernel_size == stride
    check(
        mask=[[True, True, True, True, True, True, True, False, False]],
        kernel_size=3,
        stride=3,
        dilation_rate=1,
        padding='semicausal_full',
        expected=[[True, True, True]],
    )

    # kernel_size < stride
    check(
        mask=[[True, True, True, True, True, True, True, False, False]],
        kernel_size=2,
        stride=3,
        dilation_rate=1,
        padding='semicausal_full',
        expected=[[True, True, True]],
    )

    # kernel dilation
    check(
        mask=[[True, False, True, False, True, False, True, False]],
        kernel_size=3,
        stride=1,
        dilation_rate=2,
        padding='semicausal_full',
        expected=[[
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
        ]],
    )

if __name__ == '__main__':
  test_utils.main()
