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
"""Dense tests."""

from typing import Any, override
from unittest import mock

from absl.testing import parameterized
import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl
from sequence_layers.jax import dense
from sequence_layers.jax import meta
from sequence_layers.jax import normalization
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import dense_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests JAX dense ModuleSpec conformance."""

  def test_exports_conform(self):
    self.assertIs(sl.Dense, dense.Dense)
    self.assertIs(sl.EinsumDense, dense.EinsumDense)


class DenseTest(test_utils.SequenceLayerTest, spec.DenseTest):

  @override
  def dense_params(self, layer: Any) -> dict[str, Any]:
    return dict(flax.core.meta.unbox(layer.variables)['params'])

  def test_use_einsum_factory(self):
    """Check that einsum_factory produces is used for dense einsum."""

    def einsum_factory() -> types.JnpEinsumT:
      def custom_einsum(equation, *args, **kwargs):
        return jnp.multiply(jnp.einsum(equation, *args, **kwargs), 3)

      return custom_einsum

    key = jax.random.PRNGKey(1234)
    l = dense.Dense.Config(3, einsum_factory=einsum_factory).make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)
    self.assertCountEqual(l.variables['params'], ['kernel', 'bias'])

    y = l(x, training=False)
    self.assertEqual(y.shape, (2, 3, 3))
    kernel = flax.core.meta.unbox(l.variables)['params']['kernel']
    y_expected = x.apply_values(
        lambda v: jnp.einsum('abc,cd->abd', v, kernel) * 3
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  def test_kernel_constraint(self):
    key = jax.random.PRNGKey(1234)
    constraint_config = normalization.L2WeightNormalization.Config(
        scale_init=nn.initializers.constant(2.0)
    )
    l = dense.Dense.Config(
        3,
        kernel_constraint=constraint_config,
        name='dense_constrained',
    ).make()
    x = test_utils.random_sequence(2, 5, 4)
    l = self.init_and_bind_layer(key, l, x)

    variables = flax.core.meta.unbox(l.variables)
    self.assertIn('kernel_constraint', variables['params'])
    self.assertIn('scale', variables['params']['kernel_constraint'])
    np.testing.assert_allclose(
        variables['params']['kernel_constraint']['scale'], [2.0, 2.0, 2.0]
    )

  def test_init_kwargs(self):
    key = jax.random.PRNGKey(1234)
    input_dim, output_dim = 128, 256
    config = dense.Dense.Config(
        features=output_dim,
        projectable=False,
        kernel_init_kwargs=flax.core.FrozenDict({
            'tag_k': 'val_k',
        }),
        bias_init_kwargs=flax.core.FrozenDict({
            'tag_b': 'val_b',
        }),
    )
    # Ensure config copy works with FrozenDict init kwargs.
    config.copy()
    layer = config.make()
    x = test_utils.random_sequence(2, 4, input_dim)
    with mock.patch.object(utils, 'shard_initializer') as mock_shard:
      mock_shard.side_effect = lambda init, sharding, **kwargs: init
      layer.init(key, x, training=False)
      self.assertEqual(mock_shard.call_count, 2)
      kernel_call, bias_call = mock_shard.call_args_list
      self.assertFalse(kernel_call.kwargs['projectable'])
      self.assertEqual(kernel_call.kwargs['tag_k'], 'val_k')
      self.assertEqual(bias_call.kwargs['tag_b'], 'val_b')

  def test_init_kwargs_preserves_projectable_default(self):
    key = jax.random.PRNGKey(1234)
    input_dim, output_dim = 128, 256
    config = dense.Dense.Config(
        features=output_dim,
        kernel_init_kwargs=flax.core.FrozenDict({
            'tag_k': 'val_k',
        }),
    )
    config.copy()
    layer = config.make()
    x = test_utils.random_sequence(2, 4, input_dim)
    with mock.patch.object(utils, 'shard_initializer') as mock_shard:
      mock_shard.side_effect = lambda init, sharding, **kwargs: init
      layer.init(key, x, training=False)
      kernel_call = mock_shard.call_args_list[0]
      self.assertTrue(kernel_call.kwargs['projectable'])
      self.assertEqual(kernel_call.kwargs['tag_k'], 'val_k')

  def test_init_kwargs_override_defaults_and_metadata(self):
    key = jax.random.PRNGKey(1234)
    input_dim, output_dim = 8, 16
    config = dense.Dense.Config(
        features=output_dim,
        projectable=True,
        kernel_sharding=('data', 'model'),
        kernel_init_kwargs=flax.core.FrozenDict({
            'projectable': False,
        }),
    )
    layer = config.make()
    x = test_utils.random_sequence(2, 4, input_dim)
    variables = layer.init(key, x, training=False)
    kernel = variables['params']['kernel']
    self.assertIsInstance(kernel, meta.Partitioned)
    self.assertIsInstance(kernel.value, jax.Array)
    self.assertEqual(
        kernel.get_partition_spec(),
        jax.sharding.PartitionSpec('data', 'model'),
    )
    if hasattr(kernel, 'projectable'):
      self.assertFalse(getattr(kernel, 'projectable'))
    if hasattr(kernel, 'axes_types'):
      self.assertEqual(
          getattr(kernel, 'axes_types'), (meta.AxisType.FANIN, None)
      )


class DenseShapedTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      shape=((2, 13), (2, 13, 1), (2, 13, 5), (2, 13, 5, 7)),
      output_shape=((), (1,), (6,), (6, 8)),
  )
  def test_dense_shaped(self, shape, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = dense.DenseShaped.Config(
        output_shape, bias_init=nn.initializers.normal(), name='dense_shaped'
    ).make()

    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dense_shaped')
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)

    self.verify_contract(l, x, training=False)

    input_kernel_shape = shape[2:] if shape[2:] else (1,)
    output_kernel_shape = output_shape if output_shape else (1,)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'kernel': jnp.zeros(input_kernel_shape + output_kernel_shape),
                'bias': jnp.zeros(output_kernel_shape),
            }
        },
    )

  @parameterized.product(shape=((2, 13, 1), (2, 13, 5)), output_shape=((1,),))
  def test_use_einsum_factory(self, shape, output_shape):
    """Check that einsum_factory produces is used for dense einsum."""

    def einsum_factory() -> types.JnpEinsumT:
      def custom_einsum(equation, *args, **kwargs):
        return jnp.multiply(jnp.einsum(equation, *args, **kwargs), 3)

      return custom_einsum

    key = jax.random.PRNGKey(1234)
    l = dense.DenseShaped.Config(
        output_shape, einsum_factory=einsum_factory
    ).make()
    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x)
    self.assertCountEqual(l.variables['params'], ['kernel', 'bias'])

    y = l(x, training=False)
    kernel = flax.core.meta.unbox(l.variables)['params']['kernel']
    y_expected = x.apply_values(
        lambda v: jnp.einsum('abc,cd->abd', v, kernel) * 3
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  @parameterized.parameters(True, False)
  def test_use_bias(self, use_bias):
    """Check that use_bias controls whether a bias is created."""
    key = jax.random.PRNGKey(1234)
    l = dense.DenseShaped.Config([3], use_bias=use_bias).make()
    x = test_utils.random_sequence(2, 13)
    l = self.init_and_bind_layer(key, l, x)
    self.assertCountEqual(
        l.variables['params'], ['kernel', 'bias'] if use_bias else ['kernel']
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(),
      use_bias=(True, False),
  )
  def test_dtypes(self, param_dtype, input_dtype, compute_dtype, use_bias):
    shape = (5, 11)
    output_shape = (2, 7, 13)
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape, random_mask=True, dtype=input_dtype)
    l = dense.DenseShaped.Config(
        output_shape,
        use_bias=use_bias,
        bias_init=nn.initializers.normal(),
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='dense_shaped',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(
        l,
        x,
        training=False,
        **test_utils.get_grad_tols(l, x, param_dtype, compute_dtype),
    )
    if compute_dtype:
      self.assertEqual(y.dtype, compute_dtype)

    input_kernel_shape = shape[2:] if shape[2:] else (1,)
    output_kernel_shape = output_shape if output_shape else (1,)
    params = {
        'kernel': jnp.zeros(
            input_kernel_shape + output_kernel_shape, dtype=param_dtype
        )
    }
    if use_bias:
      params['bias'] = jnp.zeros(output_kernel_shape, dtype=param_dtype)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables), {'params': params}
    )

  def test_init_kwargs(self):
    key = jax.random.PRNGKey(1234)
    config = dense.DenseShaped.Config(
        output_shape=(16, 32),
        projectable=False,
        kernel_init_kwargs=flax.core.FrozenDict({
            'tag_k': 'val_k',
        }),
        bias_init_kwargs=flax.core.FrozenDict({
            'tag_b': 'val_b',
        }),
    )
    config.copy()
    layer = config.make()
    x = test_utils.random_sequence(2, 4, 8)
    with mock.patch.object(utils, 'shard_initializer') as mock_shard:
      mock_shard.side_effect = lambda init, sharding, **kwargs: init
      layer.init(key, x, training=False)
      self.assertEqual(mock_shard.call_count, 2)
      kernel_call, bias_call = mock_shard.call_args_list
      self.assertFalse(kernel_call.kwargs['projectable'])
      self.assertEqual(kernel_call.kwargs['tag_k'], 'val_k')
      self.assertEqual(bias_call.kwargs['tag_b'], 'val_b')


class EinsumDenseTest(test_utils.SequenceLayerTest, spec.EinsumDenseTest):

  @override
  def dense_params(self, layer: Any) -> dict[str, Any]:
    return dict(flax.core.meta.unbox(layer.variables)['params'])

  def test_use_einsum_factory(self):
    """Check that einsum_factory produces is used for dense einsum."""
    shape = (2, 3, 5)
    equation = '...a,ab->...b'
    output_shape = (7,)

    def einsum_factory() -> types.JnpEinsumT:
      def custom_einsum(equation, *args, **kwargs):
        return jnp.multiply(jnp.einsum(equation, *args, **kwargs), 3)

      return custom_einsum

    key = jax.random.PRNGKey(1234)
    l = dense.EinsumDense.Config(
        equation, output_shape, einsum_factory=einsum_factory
    ).make()
    x = test_utils.random_sequence(*shape)
    l = self.init_and_bind_layer(key, l, x)
    self.assertCountEqual(l.variables['params'], ['kernel'])

    y = l(x, training=False)
    self.assertEqual(y.shape, (2, 3, 7))
    kernel = flax.core.meta.unbox(l.variables)['params']['kernel']
    y_expected = x.apply_values(
        lambda v: jnp.einsum('abc,cd->abd', v, kernel) * 3
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  def test_init_kwargs(self):
    key = jax.random.PRNGKey(1234)
    config = dense.EinsumDense.Config(
        equation='...ab,bc->...ac',
        output_shape=[None, 16],
        bias_axes='c',
        projectable=False,
        kernel_init_kwargs=flax.core.FrozenDict({
            'tag_k': 'val_k',
        }),
        bias_init_kwargs=flax.core.FrozenDict({
            'tag_b': 'val_b',
        }),
    )
    config.copy()
    layer = config.make()
    x = test_utils.random_sequence(2, 4, 8, 12)
    with mock.patch.object(utils, 'shard_initializer') as mock_shard:
      mock_shard.side_effect = lambda init, sharding, **kwargs: init
      layer.init(key, x, training=False)
      self.assertEqual(mock_shard.call_count, 2)
      kernel_call, bias_call = mock_shard.call_args_list
      self.assertFalse(kernel_call.kwargs['projectable'])
      self.assertEqual(kernel_call.kwargs['tag_k'], 'val_k')
      self.assertEqual(bias_call.kwargs['tag_b'], 'val_b')


if __name__ == '__main__':
  test_utils.main()
