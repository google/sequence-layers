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
"""Tests for 2D convolution layers."""

from typing import Any

from absl.testing import parameterized
import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import convolution
from sequence_layers.jax import normalization
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types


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


class IdentityArrayFactory:
  """Identity array factory."""

  weight_factory = MakeableIdentityArrayConstraint()
  input_factory = MakeableIdentityArrayConstraint()
  output_factory = MakeableIdentityArrayConstraint()


class Conv2DTest(test_utils.SequenceLayerTest):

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
      array_factory=(
          IdentityArrayFactory(),
          convolution.ConvArrayConstraintFactory(),
      ),
  )
  def test_conv2d(
      self,
      kernel_size_strides_dilation_rate,
      time_padding,
      spatial_padding,
      array_factory,
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, strides, dilation_rate = kernel_size_strides_dilation_rate
    filters = 2
    l = convolution.Conv2D.Config(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        bias_init=nn.initializers.normal(),
        name='conv2d',
        array_factory=array_factory,
    ).make()
    self.assertEqual(l.block_size, strides)
    self.assertEqual(1 / l.output_ratio, strides)
    self.assertEqual(l.name, 'conv2d')
    self.assertEqual(
        l.supports_step,
        time_padding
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
        if time_padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(
        l.input_latency,
        expected_input_latency,
    )
    self.assertEqual(l.output_latency, expected_input_latency // strides)

    batch_size, spatial, channels = 2, 7, 3
    x = test_utils.random_sequence(batch_size, 1, spatial, channels)
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': jnp.zeros(
                    (kernel_size, kernel_size, channels, filters)
                ),
                'bias': jnp.zeros((filters)),
            }
        },
    )

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, spatial, channels)
        spatial_output = utils.convolution_padding_output_size(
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

        # Correctness test: Compare the layer-wise output to manually executing
        # a 2D convolution with the same weights. We manually pad the
        # input to be causal in time and have same/valid behavior over space.
        kernel = variables['params']['kernel']
        bias = variables['params']['bias']

        explicit_time_padding = utils.convolution_explicit_padding(
            time_padding, kernel_size, strides, dilation_rate
        )
        explicit_spatial_padding = utils.convolution_explicit_padding(
            spatial_padding, kernel_size, strides, dilation_rate
        )

        values_golden = jax.lax.conv_general_dilated(
            x.values,
            kernel,
            window_strides=[strides, strides],
            rhs_dilation=[dilation_rate, dilation_rate],
            padding=[explicit_time_padding, explicit_spatial_padding],
            dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        )
        values_golden += jnp.reshape(
            bias, (1,) * (values_golden.ndim - 1) + (-1,)
        )
        mask_golden = convolution.compute_conv_mask(
            x.mask,
            kernel_size,
            strides,
            dilation_rate,
            time_padding,
            is_step=False,
        )

        # Apply masking.
        values_golden = (
            values_golden * mask_golden[:, :, np.newaxis, np.newaxis]
        )

        chex.assert_trees_all_close(y.values, values_golden)
        chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      use_weight_norm=[False, True],
  )
  def test_conv2d_dtypes(
      self, input_dtype, param_dtype, compute_dtype, use_weight_norm
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, strides, dilation_rate = 3, 2, 1
    time_padding, spatial_padding = 'same', 'same'
    filters = 2
    l = convolution.Conv2D.Config(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        use_weight_norm=use_weight_norm,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='conv2d',
    ).make()

    batch_size, time, spatial, channels = 2, 20, 7, 3
    x = test_utils.random_sequence(
        batch_size, time, spatial, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, kernel_size, channels, filters), param_dtype
            ),
            'bias': jnp.zeros((filters), param_dtype),
        }
    }
    if use_weight_norm:
      expected_variables['params']['scale'] = jnp.zeros((2), param_dtype)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        expected_variables,
    )
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      kernel_constraint=[normalization.L2WeightNormalization.Config()],
  )
  def test_conv2d_dtypes_with_kernel_constraint(
      self, input_dtype, param_dtype, compute_dtype, kernel_constraint
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, strides, dilation_rate = 3, 2, 1
    time_padding, spatial_padding = 'same', 'same'
    filters = 2
    l = convolution.Conv2D.Config(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        kernel_constraint=kernel_constraint,
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='conv2d',
    ).make()

    batch_size, time, spatial, channels = 2, 20, 7, 3
    x = test_utils.random_sequence(
        batch_size, time, spatial, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, kernel_size, channels, filters), param_dtype
            ),
            'bias': jnp.zeros((filters), param_dtype),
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
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)

  def _assert_conv2d_masked_sequence(
      self,
      config: convolution.Conv2D.Config,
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

  def test_conv2d_masked_sequence(self):
    xm = types.Sequence(
        jnp.ones((1, 4, 3, 2), dtype=jnp.float32),
        jnp.array([[True, True, False, False]]),
    ).mask_invalid()

    weight_only_factory = convolution.ConvArrayConstraintFactory(
        weight_factory=MakeableIdentityArrayConstraint()
    )
    input_only_factory = convolution.ConvArrayConstraintFactory(
        input_factory=MakeableIdentityArrayConstraint()
    )
    output_only_factory = convolution.ConvArrayConstraintFactory(
        output_factory=MakeableIdentityArrayConstraint()
    )

    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=(1, 3),
            time_padding='causal',
            use_bias=False,
        ),
        xm,
        expects_masked=True,
    )
    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=False,
            array_factory=weight_only_factory,
        ),
        xm,
        expects_masked=True,
    )
    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=True,
            bias_init=nn.initializers.ones_init(),
        ),
        xm,
        expects_masked=False,
    )
    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=False,
            activation=jax.nn.sigmoid,
        ),
        xm,
        expects_masked=False,
    )
    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=False,
            array_factory=input_only_factory,
        ),
        xm,
        expects_masked=False,
    )
    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=1,
            time_padding='causal',
            use_bias=False,
            array_factory=output_only_factory,
        ),
        xm,
        expects_masked=False,
    )
    xm_odd = types.Sequence(
        jnp.ones((1, 2, 3, 2), dtype=jnp.float32),
        jnp.array([[True, False]]),
    ).mask_invalid()
    self._assert_conv2d_masked_sequence(
        convolution.Conv2D.Config(
            filters=2,
            kernel_size=(2, 1),
            strides=(2, 1),
            time_padding='semicausal',
            use_bias=False,
        ),
        xm_odd,
        expects_masked=False,
    )


class Conv2DTransposeTest(test_utils.SequenceLayerTest):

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
      time_padding=['causal', 'valid', 'same'],
      spatial_padding=['causal', 'valid', 'same'],
  )
  def test_conv2d_transpose(self, params, time_padding, spatial_padding):
    key = jax.random.PRNGKey(1234)
    kernel_size, strides, dilation_rate = params
    l = convolution.Conv2DTranspose.Config(
        filters=2,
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
    x = test_utils.random_sequence(batch_size, 1, spatial, channels)
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'kernel': jnp.zeros(
                    (kernel_size, kernel_size, channels, 2),
                ),
                'bias': jnp.zeros((2,)),
            }
        },
    )

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = test_utils.random_sequence(batch_size, time, spatial, channels)
        spatial_output = convolution._compute_conv_transpose_output_length(
            spatial, kernel_size, strides, dilation_rate, spatial_padding
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            (
                spatial_output,
                2,
            ),
        )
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

        explicit_time_padding = convolution.transpose_conv_explicit_padding(
            kernel_size,
            strides,
            dilation_rate,
            time_padding,
        )
        explicit_spatial_padding = convolution.transpose_conv_explicit_padding(
            kernel_size,
            strides,
            dilation_rate,
            spatial_padding,
        )

        values_golden = jax.lax.conv_transpose(
            x.values,
            kernel,
            strides=(strides, strides),
            padding=(explicit_time_padding, explicit_spatial_padding),
            rhs_dilation=(dilation_rate, dilation_rate),
            dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        )
        values_golden += jnp.reshape(
            bias, (1,) * (values_golden.ndim - 1) + (-1,)
        )
        mask_golden = convolution.compute_conv_transpose_mask(
            x.mask,
            kernel_size,
            strides,
            dilation_rate,
            time_padding,
        )

        # Apply masking.
        values_golden = (
            values_golden * mask_golden[:, :, np.newaxis, np.newaxis]
        )

        chex.assert_trees_all_close(
            y.values, values_golden, rtol=1e-6, atol=1e-6
        )
        chex.assert_trees_all_equal(y.mask, mask_golden)

  @parameterized.parameters(
      ((1, 1), 'causal'),
      ((0, 2), 'causal'),
      ((1, 1), 'valid'),
  )
  def test_conv2d_transpose_explicit_spatial_padding(
      self, spatial_padding, time_padding
  ):
    key = jax.random.PRNGKey(0)
    l = convolution.Conv2DTranspose.Config(
        filters=2,
        kernel_size=(2, 3),
        strides=(2, 2),
        time_padding=time_padding,
        spatial_padding=spatial_padding,
    ).make()
    x = test_utils.random_sequence(2, 4, 5, 3, low_length=1)
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(l, x, training=False)

    kernel = flax.core.meta.unbox(l.variables['params']['kernel'])
    bias = flax.core.meta.unbox(l.variables['params']['bias'])
    explicit_time_pad = convolution.transpose_conv_explicit_padding(
        2, 2, 1, time_padding
    )
    golden = jax.lax.conv_transpose(
        x.mask_invalid().values,
        kernel,
        strides=(2, 2),
        padding=(explicit_time_pad, spatial_padding),
        rhs_dilation=(1, 1),
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
    )
    golden = golden + bias.reshape((1, 1, 1, -1))
    golden = golden * y.mask[:, :, jnp.newaxis, jnp.newaxis]
    self.assertAllClose(
        y.values,
        golden,
        atol=1e-5,
        rtol=1e-5,
    )

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      use_weight_norm=[False, True],
  )
  def test_conv2d_transpose_dtypes(
      self, input_dtype, param_dtype, compute_dtype, use_weight_norm
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, strides, dilation_rate = 3, 2, 1
    time_padding, spatial_padding = 'same', 'same'
    l = convolution.Conv2DTranspose.Config(
        filters=2,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        strides=strides,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        use_weight_norm=use_weight_norm,
        compute_dtype=compute_dtype,
        name='transpose_conv2d',
    ).make()

    batch_size, time, spatial, channels = 2, 20, 7, 3
    x = test_utils.random_sequence(
        batch_size, time, spatial, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, kernel_size, channels, 2), param_dtype
            ),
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

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      param_dtype=[jnp.float32],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      kernel_constraint=[
          normalization.L2WeightNormalization.Config(),
      ],
  )
  def test_conv2d_transpose_dtypes_with_kernel_constraint(
      self, input_dtype, param_dtype, compute_dtype, kernel_constraint
  ):
    key = jax.random.PRNGKey(1234)
    kernel_size, strides, dilation_rate = 3, 2, 1
    time_padding, spatial_padding = 'same', 'same'
    l = convolution.Conv2DTranspose.Config(
        filters=2,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        strides=strides,
        time_padding=time_padding,
        spatial_padding=spatial_padding,
        kernel_constraint=kernel_constraint,
        compute_dtype=compute_dtype,
        name='transpose_conv2d',
    ).make()

    batch_size, time, spatial, channels = 2, 20, 7, 3
    x = test_utils.random_sequence(
        batch_size, time, spatial, channels, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    expected_variables: dict[str, dict[str, Any]] = {
        'params': {
            'kernel': jnp.zeros(
                (kernel_size, kernel_size, channels, 2), param_dtype
            ),
            'bias': jnp.zeros((2,), param_dtype),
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
    self.verify_contract(l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5)

  def test_conv2d_transpose_spectral_weight_norm_updates_in_training(self):
    key = jax.random.PRNGKey(0)
    l = convolution.Conv2DTranspose.Config(
        filters=2,
        kernel_size=(2, 2),
        time_padding='causal',
        kernel_constraint=normalization.SpectralWeightNormalization.Config(),
    ).make()
    x = test_utils.random_sequence(1, 4, 2, 2, low_length=4, dtype=jnp.float32)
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

  def test_conv2d_transpose_groups_invalid(self):
    key = jax.random.PRNGKey(1234)
    l = convolution.Conv2DTranspose.Config(
        filters=2,
        kernel_size=(3, 2),
        groups=2,
        name='transpose_conv2d',
    ).make()

    # 3 channels is not divisible into 2 groups.
    batch_size, time, space, channels = 2, 20, 10, 3
    x = test_utils.random_sequence(
        batch_size, time, space, channels, dtype=jnp.float32
    )
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)


if __name__ == '__main__':
  test_utils.main()
