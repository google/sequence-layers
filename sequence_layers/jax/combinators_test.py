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
"""Combinator tests."""

import dataclasses
import fractions

from absl.testing import parameterized
import chex
import flax
import flax.linen as nn
import jax
import jax._src.ad_checkpoint
import jax.experimental.mesh_utils  # Required for OSS.
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import attention
from sequence_layers.jax import combinators
from sequence_layers.jax import convolution
from sequence_layers.jax import dense
from sequence_layers.jax import dsp
from sequence_layers.jax import normalization
from sequence_layers.jax import recurrent
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types


class SerialTest(test_utils.SequenceLayerTest):

  def test_noop(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config([]).make()

    batch_size, time, channels = 2, 5, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.get_output_shape(x.channel_shape), (1,))
    self.verify_contract(l, x, training=False)
    self.assertEmpty(jax.tree_util.tree_leaves(l.variables))

  @parameterized.named_parameters(
      (
          'upsample_then_downsample',
          [simple.Upsample1D.Config(2), simple.Downsample1D.Config(3)],
          3,
          fractions.Fraction(2, 3),
      ),
      (
          'upsample_then_two_downsamples',
          [
              simple.Upsample1D.Config(3),
              simple.Downsample1D.Config(2),
              simple.Downsample1D.Config(3),
          ],
          2,
          fractions.Fraction(1, 2),
      ),
      (
          'downsample_upsample_downsample',
          [
              simple.Downsample1D.Config(2),
              simple.Upsample1D.Config(3),
              simple.Downsample1D.Config(4),
          ],
          8,
          fractions.Fraction(3, 8),
      ),
      (
          'rate_one_with_internal_downsampling',
          [simple.Downsample1D.Config(3), simple.Upsample1D.Config(3)],
          3,
          fractions.Fraction(1),
      ),
  )
  def test_block_size(
      self,
      layer_configs,
      expected_block_size: int,
      expected_output_ratio: fractions.Fraction,
  ):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config(layer_configs).make()
    x = test_utils.random_sequence(2, 2 * expected_block_size + 1, 3)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, expected_block_size)
    self.assertEqual(l.output_ratio, expected_output_ratio)
    self.verify_contract(l, x, training=False)

  def test_serial(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv2',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv3',
            ),
        ],
        name='serial',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 8)
    self.assertEqual(1 / l.output_ratio, 8)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'serial')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'conv1': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv2': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv3': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
            }
        },
    )

    for i in range(2 * l.block_size):
      time = i + 1
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(l.get_output_shape(x.channel_shape), (1,))
      self.verify_contract(l, x, training=False)

  def test_serial_with_modules(self):
    key = jax.random.PRNGKey(1234)

    class SerialModule(combinators.SerialCombinatorMixin, types.Emitting):

      def setup(self):
        self.conv1 = convolution.Conv1D.Config(
            filters=1,
            kernel_size=2,
            strides=2,
            padding='causal',
        ).make()
        self.conv2 = convolution.Conv1D.Config(
            filters=1,
            kernel_size=2,
            strides=2,
            padding='causal',
        ).make()
        self.conv3 = convolution.Conv1D.Config(
            filters=1,
            kernel_size=2,
            strides=2,
            padding='causal',
        ).make()
        self.layers = (self.conv1, self.conv2, self.conv3)

    l = SerialModule(name='serial')
    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 8)
    self.assertEqual(1 / l.output_ratio, 8)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'serial')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'conv1': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv2': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv3': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
            }
        },
    )

    for i in range(2 * l.block_size):
      time = i + 1
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(l.get_output_shape(x.channel_shape), (1,))
      self.verify_contract(l, x, training=False)

  def test_non_steppable(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=2, padding='causal_valid'
        ),
        test_utils.NonSteppableLayer.Config(),
    ]).make()
    x = test_utils.random_sequence(1, 1, 1)
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

  def test_constants(self):
    """Serial passes constants to its sublayers."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = combinators.Serial.Config(
        [test_utils.AssertConstantsLayer.Config()]
    ).make()
    constants = {'test': jnp.zeros(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    with self.assertRaises(ValueError):
      l.get_initial_state(1, x.channel_spec, training=False)
    state = l.get_initial_state(
        1, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=True)
    with self.assertRaises(ValueError):
      l.step(x, state, training=True)
    l.layer(x, training=True, constants=constants)
    l.step(x, state, training=True, constants=constants)

  def test_emits(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config([
        convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
        simple.Emit.Config(name='emit1'),
        convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
        simple.Emit.Config(name='emit2'),
        convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
        simple.Emit.Config(name='emit3'),
        convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
        simple.Emit.Config(name='emit4'),
    ]).make()
    x = test_utils.random_sequence(2, 16, 1)
    l = self.init_and_bind_layer(key, l, x)

    y, emits = l.layer_with_emits(x, training=False)

    self.assertEqual(
        list(emits.keys()),
        [
            'layers_0',
            'emit1',
            'layers_2',
            'emit2',
            'layers_4',
            'emit3',
            'layers_6',
            'emit4',
        ],
    )
    self.assertEqual(emits['emit1'].values.shape, (2, 8, 1))
    self.assertEqual(emits['emit2'].values.shape, (2, 4, 1))
    self.assertEqual(emits['emit3'].values.shape, (2, 2, 1))
    self.assertEqual(emits['emit4'].values.shape, (2, 1, 1))
    self.assertEqual(y.values.shape, (2, 1, 1))
    self.verify_contract(l, x, training=False)

  def test_changes_shape_and_type(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config([
        dense.DenseShaped.Config([7, 11]),
        simple.Cast.Config(jnp.float16),
    ]).make()

    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

    self.assertEqual(l.get_output_shape_for_sequence(x), (7, 11))
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.float16)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

  def test_share_scope(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv2',
            ),
            combinators.Serial.Config(
                [
                    convolution.Conv1D.Config(
                        filters=1,
                        kernel_size=2,
                        strides=2,
                        padding='causal',
                        name='conv3',
                    ),
                    dense.Dense.Config(1, name='dense'),
                ],
            ),
        ],
        share_scope=(True, False, True),
        name='serial',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 8)
    self.assertEqual(1 / l.output_ratio, 8)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'serial')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((1,)),
                'kernel': jnp.zeros((2, 1, 1)),
                'conv2': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv3': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'dense': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((1, 1)),
                },
            }
        },
    )
    self.verify_contract(l, x, training=False)

  def test_share_scope_wrong_share_scope_length(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv1',
            ),
            simple.Tanh.Config(),
        ],
        share_scope=(True, True, False),
        name='serial',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)

    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_share_scope_param_overlap(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Serial.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=2,
                padding='causal',
                name='conv2',
            ),
        ],
        share_scope=True,
        name='serial',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)

    with self.assertRaises(flax.errors.NameInUseError):
      self.init_and_bind_layer(key, l, x)


class ParallelTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      utils.CombinationMode.STACK,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_noop(self, combination):
    key = jax.random.PRNGKey(1234)
    l = combinators.Parallel.Config([], combination=combination).make()

    batch_size, time, channels = 2, 5, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.get_output_shape_for_sequence(x), (1,))
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

  @parameterized.parameters(
      utils.CombinationMode.STACK,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_steppable(self, combination):
    key = jax.random.PRNGKey(1234)
    is_stack = combination == utils.CombinationMode.STACK
    l = combinators.Parallel.Config(
        [
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal_valid'
            ),
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal_valid'
            ),
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal_valid'
            ),
        ],
        combination=combination,
    ).make()

    batch_size, time, channels = 2, 5, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 2)
    self.assertEqual(1 / l.output_ratio, 2)
    self.assertTrue(l.supports_step)

    for time in range(5, 5 + 2 * l.block_size):
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          (3, 1) if is_stack else (1,),
      )
      self.verify_contract(l, x, training=False)
      self.assertLen(l.variables['params'], 3)

  @parameterized.parameters(
      utils.CombinationMode.STACK,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_not_steppable(self, combination):
    key = jax.random.PRNGKey(1234)
    is_stack = combination == utils.CombinationMode.STACK
    l = combinators.Parallel.Config(
        [
            dense.Dense.Config(1),
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=1, padding='same'
            ),
        ],
        combination=combination,
    ).make()

    batch_size, time, channels = 2, 5, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertFalse(l.supports_step)

    batch_size, channels = 2, 1
    for time in range(5, 5 + 2 * l.block_size):
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          (2, 1) if is_stack else (1,),
      )
      self.verify_contract(l, x, training=False)
      self.assertLen(l.variables['params'], 2)

  @parameterized.parameters(
      utils.CombinationMode.STACK,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_broadcast(self, combination):
    key = jax.random.PRNGKey(1234)
    is_stack = combination == utils.CombinationMode.STACK
    l = combinators.Parallel.Config(
        [
            dense.DenseShaped.Config([1]),
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=1, padding='causal_valid'
            ),
            convolution.Conv1D.Config(
                filters=8, kernel_size=2, strides=1, padding='causal_valid'
            ),
        ],
        combination=combination,
    ).make()

    batch_size, time, channels = 2, 5, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    # [1], [1], and [8] broadcast together to form [3, 8].

    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        (3, 8) if is_stack else (8,),
    )
    self.verify_contract(l, x, training=False)
    self.assertLen(l.variables['params'], 3)

  def test_dimension_change(self):
    # Apply a different layer on every index of the last channel.
    # Then, stack the results to obtain the same shape as the input.
    l = combinators.Parallel.Config(
        [
            simple.Slice.Config(slices=(0,)),
            simple.Slice.Config(slices=(1,)),
        ],
        combination=utils.CombinationMode.STACK,
    ).make()

    batch_size, time, channels = 3, 5, 2
    x = test_utils.random_sequence(batch_size, time, channels)

    key = jax.random.PRNGKey(1234)
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(l, x, training=False)

    self.assertSequencesEqual(x, y)

  def test_invalid(self):
    # Different output ratios.
    l = combinators.Parallel.Config([
        convolution.Conv1D.Config(filters=1, kernel_size=2, strides=2),
        convolution.Conv1D.Config(filters=1, kernel_size=2, strides=1),
    ]).make()
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels = 2, 10, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  @parameterized.parameters(
      utils.CombinationMode.STACK,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_emits(self, combination):
    key = jax.random.PRNGKey(1234)
    is_stack = combination == utils.CombinationMode.STACK
    l = combinators.Parallel.Config(
        [
            combinators.Serial.Config([
                convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit1'),
            ]),
            combinators.Serial.Config([
                convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit2'),
            ]),
            combinators.Serial.Config([
                convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit3'),
            ]),
            combinators.Serial.Config([
                convolution.Conv1D.Config(1, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit4'),
            ]),
        ],
        combination=combination,
    ).make()

    x = types.Sequence(jnp.zeros((2, 16, 1)), jnp.ones((2, 16), jnp.bool_))
    l = self.init_and_bind_layer(key, l, x)

    y, emits = l.layer_with_emits(x, training=False)

    self.assertEqual(
        list(emits.keys()), ['layers_0', 'layers_1', 'layers_2', 'layers_3']
    )
    self.assertEqual(emits['layers_0']['emit1'].values.shape, (2, 8, 1))
    self.assertEqual(emits['layers_1']['emit2'].values.shape, (2, 8, 1))
    self.assertEqual(emits['layers_2']['emit3'].values.shape, (2, 8, 1))
    self.assertEqual(emits['layers_3']['emit4'].values.shape, (2, 8, 1))
    self.assertEqual(y.values.shape, (2, 8, 4, 1) if is_stack else (2, 8, 1))
    self.verify_contract(l, x, training=False)

  def test_share_scope(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Parallel.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv2',
            ),
            combinators.Serial.Config(
                [
                    convolution.Conv1D.Config(
                        filters=1,
                        kernel_size=2,
                        strides=1,
                        padding='causal',
                        name='conv3',
                    ),
                    dense.Dense.Config(1, name='dense'),
                ],
            ),
        ],
        share_scope=(True, False, True),
        name='parallel',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'parallel')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((1,)),
                'kernel': jnp.zeros((2, 1, 1)),
                'conv2': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv3': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'dense': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((1, 1)),
                },
            }
        },
    )
    self.verify_contract(l, x, training=False)

  def test_share_scope_wrong_share_scope_length(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Parallel.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            simple.Tanh.Config(),
        ],
        share_scope=(True, True, False),
        name='parallel',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)

    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_share_scope_param_overlap(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Parallel.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv2',
            ),
        ],
        share_scope=True,
        name='residual',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)

    with self.assertRaises(flax.errors.NameInUseError):
      self.init_and_bind_layer(key, l, x)


class ResidualTest(test_utils.SequenceLayerTest):

  def test_noop(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config([]).make()

    batch_size, time, channels = 2, 5, 1
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.get_output_shape(x.channel_shape), (1,))
    self.verify_contract(l, x, training=False)
    self.assertEmpty(jax.tree_util.tree_leaves(l.variables))

  def test_residual(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal_valid',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal_valid',
                name='conv2',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal_valid',
                name='conv3',
            ),
        ],
        shortcut_layers=[
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal_valid',
                name='shortcut_conv1',
            ),
        ],
        name='residual',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(1 / l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'residual')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'conv1': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv2': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv3': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'shortcut_layer': {
                    'shortcut_conv1': {
                        'bias': jnp.zeros((1,)),
                        'kernel': jnp.zeros((2, 1, 1)),
                    },
                },
            },
        },
    )

    for i in range(2 * l.block_size):
      time = i + 1
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(l.get_output_shape(x.channel_shape), (1,))
      self.verify_contract(l, x, training=False)

  def test_residual_function(self):
    key = jax.random.PRNGKey(1234)

    class ResidualFunction(combinators.Residual):

      @dataclasses.dataclass(frozen=True)
      class Config(combinators.Residual.Config):

        def make(self):
          return ResidualFunction(self)

      def residual_function(
          self, y_body: types.Sequence, y_shortcut: types.Sequence
      ) -> types.Sequence:
        return types.Sequence(
            y_body.values - y_shortcut.values,
            utils.combine_mask(y_body.mask, y_shortcut.mask),
        )

    l = ResidualFunction.Config(
        [simple.Scale.Config(5)],
        shortcut_layers=[simple.Scale.Config(3)],
        name='residual',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(l, x, training=False)

    self.assertSequencesClose(y, x.apply_values(lambda v: 2 * v).mask_invalid())

  def test_non_steppable(self):
    l = combinators.Residual.Config([
        convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=1, padding='causal_valid'
        ),
        test_utils.NonSteppableLayer.Config(),
    ]).make()
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(1, 1, 1)
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

  def test_output_ratio_mismatch(self):

    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(1, 1, 1)

    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal_valid'
            ),
        ],
        shortcut_layers=[
            convolution.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal_valid'
            ),
        ],
    ).make()
    self.init_and_bind_layer(key, l, x)

    l = combinators.Residual.Config([
        convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=2, padding='causal_valid'
        ),
    ]).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_shortcut_latency(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(1, 1, 1)
    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
        ],
        shortcut_layers=[
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
        ],
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.input_latency, 4)
    self.assertEqual(l.output_latency, 1)

    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
        ],
        shortcut_layers=[
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=3,
                strides=3,
                padding='reverse_causal_valid',
            )
        ],
    ).make()

    # Input latency of shortcut and body do not match.
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_constants(self):
    """Residual passes constants to its sublayers."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = combinators.Residual.Config(
        [test_utils.AssertConstantsLayer.Config()],
        shortcut_layers=[test_utils.AssertConstantsLayer.Config()],
    ).make()
    constants = {'test': jnp.zeros(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    with self.assertRaises(ValueError):
      l.get_initial_state(1, x.channel_spec, training=False)
    state = l.get_initial_state(
        1, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=True)
    with self.assertRaises(ValueError):
      l.step(x, state, training=True)
    l.layer(x, training=True, constants=constants)
    l.step(x, state, training=True, constants=constants)

  def test_emits(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config(
        [simple.Emit.Config(name='emit')],
        shortcut_layers=[simple.Emit.Config(name='shortcut_emit')],
    ).make()
    x = test_utils.random_sequence(2, 16, 1)
    l = self.init_and_bind_layer(key, l, x)
    y, emits = l.layer_with_emits(x, training=False)

    body_emits, shortcut_emits = emits
    self.assertEqual(body_emits['emit'].values.shape, (2, 16, 1))
    self.assertEqual(shortcut_emits['shortcut_emit'].values.shape, (2, 16, 1))
    chex.assert_trees_all_equal(y.values, 2.0 * body_emits['emit'].values)
    self.verify_contract(l, x, training=False)

  def test_changes_shape_and_type(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config(
        [
            dense.DenseShaped.Config([7, 11]),
            simple.Cast.Config(jnp.float16),
        ],
        shortcut_layers=[
            dense.DenseShaped.Config([7, 11]),
            simple.Cast.Config(jnp.float16),
        ],
    ).make()

    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

    self.assertEqual(l.get_output_shape_for_sequence(x), (7, 11))
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.float16)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

  @parameterized.parameters(
      (jnp.float32, jnp.float32, jnp.float32, jnp.float32),
      (jnp.float32, jnp.bfloat16, jnp.float32, jnp.float32),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.int8, jnp.int32, jnp.int8, jnp.int32),
      (jnp.int8, jnp.float32, jnp.int8, jnp.float32),
  )
  def test_dtype_promotion(
      self, input_dtype, residual_dtype, shortcut_dtype, expected_output_dtype
  ):
    l = (
        combinators.Residual.Config(
            [
                simple.Cast.Config(residual_dtype),
            ],
            shortcut_layers=[
                simple.Cast.Config(shortcut_dtype),
            ],
        )
        .make()
        .bind({})
    )

    x = test_utils.random_sequence(2, 3, 5, dtype=input_dtype)
    y = l.layer(x, training=False)

    self.assertEqual(l.get_output_dtype(x.dtype), expected_output_dtype)
    self.assertEqual(y.dtype, expected_output_dtype)
    test_receptive_field = (
        jnp.issubdtype(input_dtype, jnp.inexact)
        and jnp.issubdtype(residual_dtype, jnp.inexact)
        and jnp.issubdtype(shortcut_dtype, jnp.inexact)
    )
    self.verify_contract(
        l, x, training=False, test_receptive_field=test_receptive_field
    )

  def test_share_scope(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv2',
            ),
            combinators.Serial.Config(
                [
                    convolution.Conv1D.Config(
                        filters=1,
                        kernel_size=2,
                        strides=1,
                        padding='causal',
                        name='conv3',
                    ),
                    dense.Dense.Config(1, name='dense'),
                ],
            ),
        ],
        share_scope=(True, False, True),
        name='residual',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'residual')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((1,)),
                'kernel': jnp.zeros((2, 1, 1)),
                'conv2': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'conv3': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((2, 1, 1)),
                },
                'dense': {
                    'bias': jnp.zeros((1,)),
                    'kernel': jnp.zeros((1, 1)),
                },
            }
        },
    )
    self.verify_contract(l, x, training=False)

  def test_share_scope_wrong_share_scope_length(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            simple.Tanh.Config(),
        ],
        share_scope=(True, True, False),
        name='residual',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)

    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_share_scope_param_overlap(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Residual.Config(
        [
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=1,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv2',
            ),
        ],
        share_scope=True,
        name='residual',
    ).make()

    batch_size, channels = 2, 1
    x = test_utils.random_sequence(batch_size, 1, channels)

    with self.assertRaises(flax.errors.NameInUseError):
      self.init_and_bind_layer(key, l, x)


class _InvalidateLastTimestep(
    types.PreservesType, types.PreservesShape, types.Stateless
):
  """Identity layer that marks the last timestep invalid (layer-wise only)."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    name: str | None = None

    def make(self) -> '_InvalidateLastTimestep':
      return _InvalidateLastTimestep(self, name=self.name)

  config: Config

  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    return types.Sequence(x.values, x.mask.at[:, -1].set(False))


class HyperConnectionTest(test_utils.SequenceLayerTest):

  def test_sinkhorn_produces_doubly_stochastic(self):
    logits = jax.random.normal(jax.random.PRNGKey(0), (4, 4))
    ds_matrix = combinators._sinkhorn_knopp(logits, num_iterations=20)

    row_sums = jnp.sum(ds_matrix, axis=-1)
    col_sums = jnp.sum(ds_matrix, axis=-2)
    np.testing.assert_allclose(row_sums, jnp.ones(4), atol=1e-5)
    np.testing.assert_allclose(col_sums, jnp.ones(4), atol=1e-5)
    self.assertTrue(jnp.all(ds_matrix >= 0))

  def test_basic_mhc_mode(self):
    key = jax.random.PRNGKey(1234)
    num_streams = 4
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=num_streams,
        use_sinkhorn=True,
        dynamic=False,
        name='hyper_conn',
    ).make()

    batch_size, time, channels = 2, 5, 8
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.get_output_shape(x.channel_shape), (8,))
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_dynamic_mhc_mode(self):
    key = jax.random.PRNGKey(1234)
    num_streams = 4
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=num_streams,
        use_sinkhorn=True,
        dynamic=True,
        name='hyper_conn',
    ).make()

    batch_size, time, channels = 2, 5, 8
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.get_output_shape(x.channel_shape), (8,))
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_basic_hc_mode(self):
    key = jax.random.PRNGKey(1234)
    num_streams = 4
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=num_streams,
        use_sinkhorn=False,
        dynamic=False,
        name='hyper_conn',
    ).make()

    batch_size, time, channels = 2, 5, 8
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.verify_contract(l, x, training=False)

  def test_with_conv_layers(self):
    key = jax.random.PRNGKey(1234)
    num_streams = 2
    l = combinators.HyperConnection.Config(
        layers=[
            convolution.Conv1D.Config(
                filters=4,
                kernel_size=3,
                strides=1,
                padding='causal',
            ),
        ],
        num_streams=num_streams,
        use_sinkhorn=True,
    ).make()

    batch_size, time, channels = 2, 8, 8
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertTrue(l.supports_step)
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_different_num_streams(self):
    key = jax.random.PRNGKey(1234)
    for num_streams in [2, 4, 8]:
      l = combinators.HyperConnection.Config(
          layers=[simple.Identity.Config()],
          num_streams=num_streams,
      ).make()

      batch_size, time = 2, 5
      channels = num_streams * 4
      x = test_utils.random_sequence(batch_size, time, channels)
      l = self.init_and_bind_layer(key, l, x)
      self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_emits(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.HyperConnection.Config(
        layers=[simple.Emit.Config(name='emit')],
        num_streams=4,
    ).make()

    batch_size, time, channels = 2, 8, 16
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)
    y, emits = l.layer_with_emits(x, training=False)

    self.assertEqual(emits['emit'].values.shape, (2, 8, 4))
    self.assertEqual(y.values.shape, x.values.shape)
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_sinkhorn_matches_paper_eq9(self):
    # Eq. (9) of arXiv:2512.24880 applied to logits^T, then transposed back.
    logits = 3.0 * jax.random.normal(jax.random.PRNGKey(0), (3, 4, 4))
    m = jnp.exp(jnp.swapaxes(logits, -1, -2))
    for _ in range(20):
      m = m / jnp.sum(m, axis=-2, keepdims=True)  # T_c
      m = m / jnp.sum(m, axis=-1, keepdims=True)  # T_r
    expected = jnp.swapaxes(m, -1, -2)
    actual = combinators._sinkhorn_knopp(logits, 20, epsilon=0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

  @parameterized.parameters(True, False)
  def test_dynamic_hc_mode(self, use_sinkhorn):
    key = jax.random.PRNGKey(1234)
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=4,
        use_sinkhorn=use_sinkhorn,
        dynamic=True,
        # Non-zero kernels so the dynamic path is exercised for HC too.
        kernel_init=nn.initializers.normal(0.5),
        gating_init=1.0,
        name='hyper_conn',
    ).make()
    x = test_utils.random_sequence(2, 5, 8)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  @parameterized.parameters(True, False)
  def test_parameter_tree_and_init(self, use_sinkhorn):
    n, c = 4, 3
    x = test_utils.random_sequence(2, 5, n * c)
    l = combinators.HyperConnection.Config(
        layers=[simple.Identity.Config()],
        num_streams=n,
        use_sinkhorn=use_sinkhorn,
        dynamic=True,
        layer_index=1,
    ).make()
    l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
    # mHC projects the flattened streams, HC projects each stream separately.
    fan_in, pre_post, residual = (
        (n * c, n, n * n) if use_sinkhorn else (c, 1, n)
    )
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias_pre': jnp.zeros((n,)),
                'bias_residual': jnp.zeros((n, n)),
                'bias_post': jnp.zeros((n,)),
                'kernel_pre': {'kernel': jnp.zeros((fan_in, pre_post))},
                'kernel_post': {'kernel': jnp.zeros((fan_in, pre_post))},
                'kernel_residual': {'kernel': jnp.zeros((fan_in, residual))},
                'gating_pre': jnp.zeros(()),
                'gating_post': jnp.zeros(()),
                'gating_residual': jnp.zeros(()),
            }
        },
    )

    params = flax.core.meta.unbox(l.variables['params'])
    for name in ('gating_pre', 'gating_post', 'gating_residual'):
      np.testing.assert_allclose(params[name], 0.01)
    if use_sinkhorn:
      for name in ('bias_pre', 'bias_residual', 'bias_post'):
        np.testing.assert_array_equal(params[name], 0.0)
    else:
      # Eq. (14) and Algorithm 2 of arXiv:2409.19606.
      np.testing.assert_array_equal(params['bias_pre'], np.eye(n)[1])
      np.testing.assert_array_equal(params['bias_residual'], np.eye(n))
      np.testing.assert_array_equal(params['bias_post'], 1.0)
      for name in ('kernel_pre', 'kernel_post', 'kernel_residual'):
        np.testing.assert_array_equal(params[name]['kernel'], 0.0)

  def test_hc_static_init_is_residual(self):
    # At HC init, stream layer_index feeds F and every stream is kept.
    n, c = 4, 3
    x = test_utils.random_sequence(2, 5, n * c)
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=n,
        use_sinkhorn=False,
        dynamic=False,
        layer_index=2,
    ).make()
    l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
    y = l.layer(x, training=False)
    h = x.values.reshape(2, 5, n, c)
    expected = h + 2.0 * h[:, :, 2:3, :]
    np.testing.assert_allclose(
        y.values, expected.reshape(2, 5, n * c), rtol=1e-6
    )

  def test_mask_is_combined(self):
    # A body that invalidates the last timestep must invalidate the output.
    n, c = 2, 3
    x = test_utils.random_sequence(2, 6, n * c, random_lengths=False)
    l = combinators.HyperConnection.Config(
        layers=[_InvalidateLastTimestep.Config()], num_streams=n
    ).make()
    l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
    y = l.layer(x, training=False)
    np.testing.assert_array_equal(y.mask, x.mask.at[:, -1].set(False))

  def test_invalid_timesteps_do_not_leak(self):
    # NaNs in invalid timesteps must not reach valid outputs or gradients.
    n, c = 2, 3
    x = test_utils.random_sequence(2, 6, n * c, random_lengths=False)
    mask = x.mask.at[:, -2:].set(False)
    x = types.Sequence(jnp.where(mask[:, :, None], x.values, jnp.nan), mask)
    l = combinators.HyperConnection.Config(
        layers=[dense.Dense.Config(c)], num_streams=n, gating_init=1.0
    ).make()
    params = flax.core.meta.unbox(
        l.init(jax.random.PRNGKey(0), x, training=False)['params']
    )

    def loss(params):
      y = l.bind({'params': params}).layer(x, training=False)
      return jnp.sum(jnp.where(y.mask[:, :, None], y.values, 0.0))

    self.assertTrue(np.isfinite(loss(params)))
    for g in jax.tree.leaves(jax.grad(loss)(params)):
      self.assertTrue(np.all(np.isfinite(g)))

  def test_invalid_configs(self):
    x = test_utils.random_sequence(2, 5, 8)
    with self.subTest('num_streams'):
      with self.assertRaises(ValueError):
        combinators.HyperConnection.Config(
            layers=[simple.Identity.Config()], num_streams=0
        )
    with self.subTest('sinkhorn_iterations'):
      with self.assertRaises(ValueError):
        combinators.HyperConnection.Config(
            layers=[simple.Identity.Config()], sinkhorn_iterations=0
        )
    with self.subTest('epsilon'):
      with self.assertRaises(ValueError):
        combinators.HyperConnection.Config(
            layers=[simple.Identity.Config()], epsilon=-1.0
        )
      combinators.HyperConnection.Config(
          layers=[simple.Identity.Config()], epsilon=0.0
      )
    with self.subTest('norm_epsilon'):
      with self.assertRaises(ValueError):
        combinators.HyperConnection.Config(
            layers=[simple.Identity.Config()], norm_epsilon=0.0
        )
    with self.subTest('rank'):
      l = combinators.HyperConnection.Config(
          layers=[simple.Identity.Config()], num_streams=2
      ).make()
      with self.assertRaises(ValueError):
        l.init(
            jax.random.PRNGKey(0),
            test_utils.random_sequence(2, 5, 2, 4),
            training=False,
        )
    with self.subTest('output_latency'):
      l = combinators.HyperConnection.Config(
          layers=[dsp.Lookahead.Config(1, preserve_length_in_layer=True)],
          num_streams=4,
      ).make()
      with self.assertRaises(ValueError):
        l.init(jax.random.PRNGKey(0), x, training=False)
    with self.subTest('share_scope_hashable'):
      cfg = combinators.HyperConnection.Config(
          layers=[simple.Identity.Config()], share_scope=[True]
      )
      hash(cfg)
    with self.subTest('channels_not_divisible'):
      l = combinators.HyperConnection.Config(
          layers=[simple.Identity.Config()], num_streams=3
      ).make()
      with self.assertRaises(ValueError):
        l.init(jax.random.PRNGKey(0), x, training=False)

    with self.subTest('shape_changing_layer'):
      l = combinators.HyperConnection.Config(
          layers=[dense.Dense.Config(5)], num_streams=4
      ).make()
      with self.assertRaises(ValueError):
        l.init(jax.random.PRNGKey(0), x, training=False)

    with self.subTest('output_ratio'):
      l = combinators.HyperConnection.Config(
          layers=[
              convolution.Conv1D.Config(
                  filters=2, kernel_size=2, strides=2, padding='causal'
              )
          ],
          num_streams=4,
      ).make()
      with self.assertRaises(ValueError):
        l.init(jax.random.PRNGKey(0), x, training=False)

  @parameterized.parameters(True, False)
  def test_bfloat16(self, dynamic):
    key = jax.random.PRNGKey(1234)
    l = combinators.HyperConnection.Config(
        layers=[dense.Dense.Config(4)],
        num_streams=2,
        dynamic=dynamic,
        gating_init=1.0,
    ).make()
    x = test_utils.random_sequence(2, 5, 8, dtype=jnp.bfloat16)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_dtype(jnp.dtype(jnp.bfloat16)), jnp.bfloat16)
    y = self.verify_contract(
        l,
        x,
        training=False,
        rtol=1e-2,
        atol=1e-2,
        grad_rtol=5e-2,
        grad_atol=5e-2,
    )
    self.assertEqual(y.dtype, jnp.bfloat16)
    # Mapping parameters stay float32 by default.
    for p in jax.tree.leaves(l.variables['params']):
      self.assertEqual(p.dtype, jnp.float32)

  def test_param_dtype(self):
    l = combinators.HyperConnection.Config(
        layers=[simple.Identity.Config()],
        num_streams=2,
        dynamic=True,
        param_dtype=jnp.dtype(jnp.bfloat16),
    ).make()
    x = test_utils.random_sequence(2, 5, 8)
    params = flax.core.meta.unbox(
        l.init(jax.random.PRNGKey(0), x, training=False)['params']
    )
    for p in jax.tree.leaves(params):
      self.assertEqual(p.dtype, jnp.bfloat16)
    y = l.bind({'params': params}).layer(x, training=False)
    self.assertEqual(y.dtype, jnp.float32)

  @parameterized.parameters(True, False)
  def test_dynamic_params_receive_gradients_at_init(self, use_sinkhorn):
    # gating_init != 0 lets the projection kernels learn from step 0.
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=4,
        use_sinkhorn=use_sinkhorn,
        dynamic=True,
        kernel_init=nn.initializers.normal(0.5),
    ).make()
    x = test_utils.random_sequence(2, 5, 8, random_lengths=False)
    params = flax.core.meta.unbox(
        l.init(jax.random.PRNGKey(0), x, training=False)['params']
    )

    def loss(params):
      y = l.bind({'params': params}).layer(x, training=False)
      return jnp.sum(jnp.square(y.values))

    grads = jax.grad(loss)(params)
    for name in (
        'bias_pre',
        'bias_residual',
        'bias_post',
        'gating_pre',
        'gating_post',
        'gating_residual',
    ):
      self.assertGreater(jnp.max(jnp.abs(grads[name])), 0.0, name)
    for name in ('kernel_pre', 'kernel_post', 'kernel_residual'):
      self.assertGreater(jnp.max(jnp.abs(grads[name]['kernel'])), 0.0, name)

  def test_mhc_init_is_mean_residual(self):
    # At mHC init: a_m = 0.5 + eps, beta = 1, a_r = 1/n (uniform mixing).
    n, c, eps = 4, 3, 1e-6
    x = test_utils.random_sequence(2, 5, n * c)
    l = combinators.HyperConnection.Config(
        layers=[simple.Scale.Config(2.0)],
        num_streams=n,
        epsilon=eps,
        dynamic=False,
    ).make()
    l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
    y = l.layer(x, training=False)
    h = x.values.reshape(2, 5, n, c)
    mean = jnp.mean(h, axis=2, keepdims=True)
    expected = mean + 2.0 * (0.5 + eps) * jnp.sum(h, axis=2, keepdims=True)
    np.testing.assert_allclose(
        y.values,
        jnp.broadcast_to(expected, h.shape).reshape(2, 5, n * c),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_single_stream(self):
    # n=1 degenerates to a gated residual: y = h + beta * F(a_m * h).
    x = test_utils.random_sequence(2, 5, 3)
    for use_sinkhorn in (True, False):
      l = combinators.HyperConnection.Config(
          layers=[simple.Scale.Config(2.0)],
          num_streams=1,
          use_sinkhorn=use_sinkhorn,
          epsilon=0.0,
          dynamic=False,
      ).make()
      l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
      y = l.layer(x, training=False)
      a_m = 0.5 if use_sinkhorn else 1.0
      np.testing.assert_allclose(
          y.values, x.values + 2.0 * a_m * x.values, rtol=1e-6
      )
      self.verify_contract(l, x, training=False)

  def test_sinkhorn_batched_and_low_precision(self):
    logits = 3.0 * jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4, 4))
    for dtype in (jnp.float32, jnp.bfloat16):
      # Peaked logits need more than 20 iterations to converge tightly.
      m = combinators._sinkhorn_knopp(logits.astype(dtype), 200)
      self.assertEqual(m.dtype, jnp.float32)
      self.assertEqual(m.shape, logits.shape)
      np.testing.assert_allclose(jnp.sum(m, -1), 1.0, atol=1e-4)
      np.testing.assert_allclose(jnp.sum(m, -2), 1.0, atol=1e-4)
      self.assertTrue(jnp.all(m > 0))
    # More iterations monotonically reduce the doubly-stochastic violation.
    errs = []
    for iters in (1, 5, 20, 100):
      m = combinators._sinkhorn_knopp(logits, iters)
      errs.append(float(jnp.max(jnp.abs(jnp.sum(m, -1) - 1.0))))
    self.assertEqual(errs, sorted(errs, reverse=True))

  def test_receptive_field(self):
    l = combinators.HyperConnection.Config(
        layers=[
            convolution.Conv1D.Config(
                filters=4, kernel_size=3, strides=1, padding='causal'
            ),
        ],
        num_streams=2,
    ).make()
    x = test_utils.random_sequence(2, 8, 8)
    l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
    self.assertEqual(l.receptive_field, (-2, 0))
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)

  def test_stateful_sublayer(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.HyperConnection.Config(
        layers=[recurrent.LSTM.Config(4)],
        num_streams=2,
        dynamic=True,
        gating_init=1.0,
    ).make()
    x = test_utils.random_sequence(2, 7, 8)
    l = self.init_and_bind_layer(key, l, x)
    self.assertTrue(l.supports_step)
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_inside_repeat(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Repeat.Config(
        combinators.HyperConnection.Config(
            layers=[dense.Dense.Config(4), simple.Tanh.Config()],
            num_streams=2,
            dynamic=True,
            gating_init=1.0,
        ),
        num_repeats=3,
    ).make()
    x = test_utils.random_sequence(2, 5, 8)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False, grad_atol=1e-4, grad_rtol=1e-4)

  def test_share_scope(self):
    l = combinators.HyperConnection.Config(
        layers=[dense.Dense.Config(4, name='body')],
        num_streams=2,
        dynamic=True,
        share_scope=True,
        name='hc',
    ).make()
    x = test_utils.random_sequence(2, 5, 8)
    params = flax.core.meta.unbox(
        l.init(jax.random.PRNGKey(0), x, training=False)['params']
    )
    # The body's parameters live directly in the HyperConnection scope.
    self.assertSameElements(
        params.keys(),
        [
            'kernel',
            'bias',
            'bias_pre',
            'bias_residual',
            'bias_post',
            'kernel_pre',
            'kernel_post',
            'kernel_residual',
            'gating_pre',
            'gating_post',
            'gating_residual',
        ],
    )
    l = self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)
    self.verify_contract(l, x, training=False)

  def test_constants(self):
    """HyperConnection passes constants to its sublayers."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 8)
    l = combinators.HyperConnection.Config(
        [test_utils.AssertConstantsLayer.Config()], num_streams=2
    ).make()
    constants = {'test': jnp.zeros(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    with self.assertRaises(ValueError):
      l.get_output_shape(x.channel_shape)
    with self.assertRaises(ValueError):
      l.get_initial_state(1, x.channel_spec, training=False)
    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=True)
    with self.assertRaises(ValueError):
      l.step(x, state, training=True)
    l.layer(x, training=True, constants=constants)
    l.step(x, state, training=True, constants=constants)


class BidirectionalTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      utils.CombinationMode.CONCAT,
      utils.CombinationMode.STACK,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_bidirectional(self, combination):
    key = jax.random.PRNGKey(1234)
    l = combinators.Bidirectional.Config(
        recurrent.LSTM.Config(5, use_bias=False, name='forward'),
        recurrent.LSTM.Config(5, use_bias=False, name='backward'),
        combination=combination,
        name='bidirectional',
    ).make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 1, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(1 / l.output_ratio, 1)
    self.assertFalse(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'bidirectional')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'forward': {
                    'kernel': {'kernel': jnp.zeros((3, 20))},
                    'recurrent_kernel': {'kernel': jnp.zeros((5, 20))},
                },
                'backward': {
                    'kernel': {'kernel': jnp.zeros((3, 20))},
                    'recurrent_kernel': {'kernel': jnp.zeros((5, 20))},
                },
            },
        },
    )

    match combination:
      case utils.CombinationMode.CONCAT:
        expected_output_shape = (10,)
      case utils.CombinationMode.STACK:
        expected_output_shape = (2, 5)
      case utils.CombinationMode.ADD:
        expected_output_shape = (5,)
      case utils.CombinationMode.MEAN:
        expected_output_shape = (5,)
      case _:
        raise NotImplementedError(f'Unsupported combination: {combination}')

    for i in range(2 * l.block_size):
      time = i + 1
      x = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape(x.channel_shape), expected_output_shape
      )
      self.verify_contract(l, x, training=False)

  def test_output_ratio_mismatch(self):

    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(1, 1, 1)

    l = combinators.Bidirectional.Config(
        forward=convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=2, padding='causal_valid'
        ),
        backward=convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=2, padding='causal_valid'
        ),
    ).make()
    self.init_and_bind_layer(key, l, x)

    l = combinators.Bidirectional.Config(
        forward=convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=1, padding='causal_valid'
        ),
        backward=convolution.Conv1D.Config(
            filters=1, kernel_size=2, strides=2, padding='causal_valid'
        ),
    ).make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_constants(self):
    """Bidirectional passes constants to its sublayers."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = combinators.Bidirectional.Config(
        forward=test_utils.AssertConstantsLayer.Config(),
        backward=test_utils.AssertConstantsLayer.Config(),
    ).make()
    constants = {'test': jnp.zeros(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    with self.assertRaises(ValueError):
      l.get_initial_state(1, x.channel_spec, training=False)
    state = l.get_initial_state(
        1, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=True)
    with self.assertRaises(ValueError):
      l.step(x, state, training=True)
    l.layer(x, training=True, constants=constants)

  def test_emits(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Bidirectional.Config(
        forward=simple.Emit.Config(name='forward_emit'),
        backward=simple.Emit.Config(name='backward_emit'),
    ).make()
    x = test_utils.random_sequence(2, 16, 1)
    l = self.init_and_bind_layer(key, l, x)
    _, emits = l.layer_with_emits(x, training=False)

    forward_emits, backward_emits = emits
    self.assertEqual(forward_emits.values.shape, (2, 16, 1))
    self.assertEqual(backward_emits.values.shape, (2, 16, 1))

  def test_changes_shape_and_type(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Bidirectional.Config(
        forward=combinators.Serial.Config([
            dense.DenseShaped.Config([7, 11]),
            simple.Cast.Config(jnp.float16),
        ]),
        backward=combinators.Serial.Config([
            dense.DenseShaped.Config([7, 11]),
            simple.Cast.Config(jnp.float16),
        ]),
    ).make()

    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)
    self.verify_contract(l, x, training=False)

    self.assertEqual(l.get_output_shape_for_sequence(x), (2, 7, 11))
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.float16)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertFalse(l.supports_step)

  @parameterized.parameters(
      (jnp.float32, jnp.float32, jnp.float32, jnp.float32),
      (jnp.float32, jnp.bfloat16, jnp.float32, jnp.float32),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.int8, jnp.int32, jnp.int8, jnp.int32),
      (jnp.int8, jnp.float32, jnp.int8, jnp.float32),
  )
  def test_dtype_promotion(
      self, input_dtype, forward_dtype, backward_dtype, expected_output_dtype
  ):
    l = (
        combinators.Bidirectional.Config(
            forward=simple.Cast.Config(forward_dtype),
            backward=simple.Cast.Config(backward_dtype),
        )
        .make()
        .bind({})
    )

    x = test_utils.random_sequence(2, 3, 5, dtype=input_dtype)
    y = l.layer(x, training=False)

    self.assertEqual(l.get_output_dtype(x.dtype), expected_output_dtype)
    self.assertEqual(y.dtype, expected_output_dtype)


class _ScalarEmitLayer(
    types.PreservesShape, types.PreservesType, types.Emitting
):
  """Test helper layer that emits a 0-D scalar jax.Array."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    name: str | None = None

    def make(self) -> '_ScalarEmitLayer':
      return _ScalarEmitLayer(self, name=self.name)

  config: Config

  def setup(self):
    self._scale = self.param('scale', nn.initializers.normal(), (), jnp.float32)

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del batch_size, input_spec, training, constants
    return ()

  @types.check_step_with_emits
  def step_with_emits(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State, types.Emits]:
    del training, constants
    y = x.mask_invalid()
    return y, state, self._scale * jnp.sum(y.values)

  @types.check_layer_with_emits
  def layer_with_emits(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.Emits]:
    del training, constants
    y = x.mask_invalid()
    return y, self._scale * jnp.sum(y.values)


class RepeatTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(True, False)
  def test_repeat_dense(self, remat):
    key = jax.random.PRNGKey(1234)

    # Repeat a (stateless) dense layer.
    l = combinators.Repeat.Config(
        dense.Dense.Config(5, bias_init=nn.initializers.normal(), name='dense'),
        num_repeats=2,
        remat=remat,
        name='repeat',
    ).make()

    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'repeat')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'dense': {
                    'bias': jnp.zeros((2, 5)),
                    'kernel': jnp.zeros((2, 5, 5)),
                }
            },
        },
    )

    # Check the variables are not close (we use different RNGs for each
    # repeat).
    kernel = variables['params']['dense']['kernel']
    bias = variables['params']['dense']['bias']
    self.assertNotAllClose(kernel[0], kernel[1])
    self.assertNotAllClose(bias[0], bias[1])

    y = self.verify_contract(l, x, training=False)

    # Construct layer manually and verify that execution is the same as running
    # it serially with sliced variables.
    child = l.config.layer.make()
    y_manual = x
    child_params = {'params': l.variables['params']['dense']}
    for i in range(l.config.num_repeats):
      vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
      y_manual = child.apply(
          vars_i, y_manual, training=False, method=child.layer
      )
    self.assertSequencesClose(y, y_manual.mask_invalid())

  @parameterized.parameters(2, 3)
  def test_conv1d(self, num_repeats):
    key = jax.random.PRNGKey(1234)

    # Repeat a (stateful) strided conv layer.
    l = combinators.Repeat.Config(
        convolution.Conv1D.Config(
            5,
            kernel_size=3,
            strides=1,
            padding='reverse_causal_valid',
            bias_init=nn.initializers.normal(),
            name='conv',
        ),
        num_repeats=num_repeats,
        name='repeat',
    ).make()

    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    # Each repeat adds the conv's latency of kernel_size - 1.
    self.assertEqual(l.input_latency, 2 * num_repeats)
    self.assertEqual(l.output_latency, 2 * num_repeats)
    self.assertEqual(l.name, 'repeat')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'conv': {
                    'bias': jnp.zeros((num_repeats, 5)),
                    'kernel': jnp.zeros((num_repeats, 3, 5, 5)),
                }
            },
        },
    )

    # Check the variables are not close (we use different RNGs for each
    # repeat).
    kernel = variables['params']['conv']['kernel']
    bias = variables['params']['conv']['bias']
    self.assertNotAllClose(kernel[0], kernel[1])
    self.assertNotAllClose(bias[0], bias[1])

    y = self.verify_contract(l, x, training=False)

    # Construct layer manually and verify that execution is the same as running
    # it serially with sliced variables.
    child = l.config.layer.make()
    y_manual = x
    child_params = {'params': variables['params']['conv']}
    for i in range(l.config.num_repeats):
      vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
      y_manual = child.apply(
          vars_i, y_manual, training=False, method=child.layer
      )
    self.assertSequencesClose(y, y_manual.mask_invalid())

  @parameterized.product(
      num_repeats=(1, 2, 3, 4),
      # Conv1D (input, output) latencies of (2, 2) and (2, 0).
      padding=('reverse_causal_valid', 'semicausal_full'),
  )
  def test_latency_matches_serial(
      self, num_repeats: int, padding: types.PaddingModeString
  ):
    child = convolution.Conv1D.Config(5, kernel_size=3, padding=padding)
    # Latencies do not depend on variables, so skip initialization.
    repeat = (
        combinators.Repeat.Config(child, num_repeats=num_repeats)
        .make()
        .bind({})
    )
    serial = combinators.Serial.Config([child] * num_repeats).make().bind({})
    self.assertEqual(repeat.input_latency, serial.input_latency)
    self.assertEqual(repeat.output_latency, serial.output_latency)

  @parameterized.named_parameters(
      ('unit_block_size_rate_one', simple.Identity.Config(), (1, 1, 1)),
      (
          'rate_one_downsample_then_upsample',
          combinators.Serial.Config(
              [simple.Downsample1D.Config(3), simple.Upsample1D.Config(3)]
          ),
          (3, 3, 3),
      ),
      (
          'rate_one_upsample_then_downsample',
          combinators.Serial.Config(
              [simple.Upsample1D.Config(3), simple.Downsample1D.Config(3)]
          ),
          (1, 1, 1),
      ),
      ('downsample_rate_2', simple.Downsample1D.Config(2), (2, 4, 8)),
      ('downsample_rate_3', simple.Downsample1D.Config(3), (3, 9, 27)),
      ('upsample_rate_2', simple.Upsample1D.Config(2), (1, 1, 1)),
      (
          'upsample_with_block_size_2',
          combinators.Serial.Config(
              [simple.Downsample1D.Config(2), simple.Upsample1D.Config(4)]
          ),
          (2, 2, 2),
      ),
      (
          'fractional_downsampling_2_over_3',
          combinators.Serial.Config(
              [simple.Upsample1D.Config(2), simple.Downsample1D.Config(3)]
          ),
          (3, 9, 27),
      ),
      (
          'fractional_upsampling_3_over_2',
          combinators.Serial.Config(
              [simple.Upsample1D.Config(3), simple.Downsample1D.Config(2)]
          ),
          (2, 4, 8),
      ),
      (
          'non_steppable_fractional_ratio',
          combinators.Bidirectional.Config(
              forward=combinators.Serial.Config(
                  [simple.Upsample1D.Config(2), simple.Downsample1D.Config(3)]
              ),
              backward=combinators.Serial.Config(
                  [simple.Upsample1D.Config(2), simple.Downsample1D.Config(3)]
              ),
          ),
          (1, 3, 9),
      ),
  )
  def test_block_size_matches_serial(
      self,
      child: types.SequenceLayerConfig,
      expected_block_sizes: tuple[int, ...],
  ):
    for num_repeats, expected_block_size in enumerate(
        expected_block_sizes, start=1
    ):
      with self.subTest(num_repeats=num_repeats):
        repeat = (
            combinators.Repeat.Config(child, num_repeats=num_repeats)
            .make()
            .bind({})
        )
        serial = (
            combinators.Serial.Config([child] * num_repeats).make().bind({})
        )
        self.assertEqual(repeat.block_size, expected_block_size)
        self.assertEqual(repeat.block_size, serial.block_size)
        self.assertEqual(repeat.output_ratio, serial.output_ratio)

  @parameterized.product(
      num_repeats=(1, 2, 3),
      unroll_step=(False, True),
  )
  def test_non_unit_block_size(self, num_repeats: int, unroll_step: bool):
    key = jax.random.PRNGKey(1234)
    l = combinators.Repeat.Config(
        combinators.Serial.Config(
            [
                convolution.Conv1D.Config(
                    5,
                    kernel_size=3,
                    strides=3,
                    padding='causal',
                    bias_init=nn.initializers.normal(),
                    name='conv',
                ),
                simple.Upsample1D.Config(3),
            ],
            name='serial',
        ),
        num_repeats=num_repeats,
        unroll_step=unroll_step,
        name='repeat',
    ).make()

    x = test_utils.random_sequence(2, 24, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 3)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

    y = self.verify_contract(l, x, training=False)

    variables = flax.core.meta.unbox(l.variables)
    child = l.config.layer.make()
    y_manual = x
    child_params = {'params': variables['params']['serial']}
    for i in range(num_repeats):
      vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
      y_manual = child.apply(
          vars_i, y_manual, training=False, method=child.layer
      )
    self.assertSequencesClose(y, y_manual.mask_invalid())

  def test_dot_product_self_attention(self):
    key = jax.random.PRNGKey(1234)

    l = combinators.Repeat.Config(
        combinators.Serial.Config(
            [
                attention.DotProductSelfAttention.Config(
                    num_heads=2,
                    units_per_head=3,
                    max_past_horizon=10,
                    max_future_horizon=0,
                    per_dim_scale=True,
                    name='attention',
                ),
                simple.Flatten.Config(),
            ],
            name='serial',
        ),
        num_repeats=2,
        name='repeat',
    ).make()

    x = test_utils.random_sequence(2, 3, 6)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'repeat')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'serial': {
                    'attention': {
                        'query_key_value_projection': {
                            'kernel': jnp.zeros((2, 6, 3, 2, 3))
                        },
                        'per_dim_scale': jnp.zeros((2, 3)),
                    }
                },
            },
        },
    )

    # Check the variables are not close (we use different RNGs for each
    # repeat).
    qkv_kernel = variables['params']['serial']['attention'][
        'query_key_value_projection'
    ]['kernel']
    per_dim_scale = variables['params']['serial']['attention']['per_dim_scale']
    self.assertNotAllClose(qkv_kernel[0], qkv_kernel[1])
    # per_dim_scale is initialized to zero, so we do not test it.
    self.assertAllEqual(per_dim_scale[0], per_dim_scale[1])

    y = self.verify_contract(l, x, training=False)

    # Construct layer manually and verify that execution is the same as running
    # it serially with sliced variables.
    child = l.config.layer.make()
    y_manual = x
    child_params = {'params': variables['params']['serial']}
    for i in range(l.config.num_repeats):
      vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
      y_manual = child.apply(
          vars_i, y_manual, training=False, method=child.layer
      )
    self.assertSequencesClose(y, y_manual.mask_invalid())

  def test_batch_norm(self):
    """Tests that variable collections other than "params" are scanned."""
    key = jax.random.PRNGKey(1234)

    # Repeat a (stateful) strided conv layer.
    l = combinators.Repeat.Config(
        normalization.BatchNormalization.Config(
            momentum=0.5,
            scale_init=nn.initializers.normal(),
            bias_init=nn.initializers.normal(),
            name='bn',
        ),
        num_repeats=2,
        name='repeat',
    ).make()

    x = test_utils.random_sequence(2, 16, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'repeat')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'bn': {
                    'bn': {
                        'bias': jnp.zeros((2, 5)),
                        'scale': jnp.zeros((2, 5)),
                    }
                }
            },
            'batch_stats': {
                'bn': {
                    'bn': {
                        'mean': jnp.zeros((2, 5)),
                        'var': jnp.zeros((2, 5)),
                    }
                }
            },
        },
    )

    # Check the variables are not close (we use different RNGs for each
    # repeat).
    bias = variables['params']['bn']['bn']['bias']
    scale = variables['params']['bn']['bn']['scale']
    mean = variables['batch_stats']['bn']['bn']['mean']
    var = variables['batch_stats']['bn']['bn']['var']
    self.assertNotAllClose(bias[0], bias[1])
    self.assertNotAllClose(scale[0], scale[1])
    self.assertAllEqual(mean, jnp.zeros_like(mean))
    self.assertAllEqual(var, jnp.ones_like(var))

    self.verify_contract(l, x, training=False)

    y, new_vars = l.apply(
        l.variables, x, training=True, mutable='batch_stats', method=l.layer
    )

    new_mean = new_vars['batch_stats']['bn']['bn']['mean']
    new_var = new_vars['batch_stats']['bn']['bn']['var']

    # Moving moments have updated.
    self.assertNotAllEqual(new_mean, jnp.zeros_like(mean))
    self.assertNotAllEqual(new_var, jnp.ones_like(var))

    # Construct layer manually and verify that execution is the same as running
    # it serially with sliced variables.
    child = l.config.layer.make()
    child_params = {
        'params': {
            'bn': {
                'scale': scale,
                'bias': bias,
            }
        },
        'batch_stats': {'bn': {'mean': mean, 'var': var}},
    }
    y_manual = x
    for i in range(l.config.num_repeats):
      vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
      y_manual, new_vars_i = child.apply(
          vars_i,
          y_manual,
          training=True,
          method=child.layer,
          mutable='batch_stats',
      )
      # Updates when repeated are the same as when manually executed.
      self.assertAllClose(new_vars_i['batch_stats']['bn']['mean'], new_mean[i])
      self.assertAllClose(new_vars_i['batch_stats']['bn']['var'], new_var[i])

    self.assertSequencesClose(y.mask_invalid(), y_manual.mask_invalid())

    # Bind new variables and re-calculate in test mode.
    l, variables = l.unbind()
    variables = {
        'params': variables['params'],
        'batch_stats': new_vars['batch_stats'],
    }
    l = l.bind(variables)

    y_test = l.layer(x, training=False)

    y_manual_test = x
    child_params = {
        'params': {
            'bn': {
                'scale': scale,
                'bias': bias,
            }
        },
        'batch_stats': {'bn': {'mean': new_mean, 'var': new_var}},
    }
    for i in range(l.config.num_repeats):
      vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
      y_manual_test = child.apply(
          vars_i,
          y_manual_test,
          training=False,
          method=child.layer,
      )

    self.assertSequencesClose(
        y_test.mask_invalid(), y_manual_test.mask_invalid()
    )

  def test_rng_splitting(self):
    """Test that RNGs are different for each repeat of a stochastic layer."""
    key = jax.random.PRNGKey(1234)

    # Repeat a stochastic dropout layer followed by Emit to test that the RNG is
    # different for each repeat.
    l = combinators.Repeat.Config(
        combinators.Serial.Config([
            simple.Dropout.Config(0.5, rng_collection='test'),
            simple.Emit.Config(),
        ]),
        num_repeats=2,
        name='repeat',
    ).make()

    # Use a full sequence so we have plenty of valid timesteps for the below
    # test.
    x = types.Sequence(jnp.ones((2, 16, 5)), jnp.ones((2, 16), dtype=jnp.bool_))
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'repeat')
    self.assertEmpty(l.variables)

    _, emits = l.apply(
        l.variables,
        x,
        training=True,
        rngs={'test': jax.random.PRNGKey(0)},
        method=l.layer_with_emits,
    )

    dropout1, dropout2 = jax.tree_util.tree_leaves(
        emits, is_leaf=lambda x: isinstance(x, types.Sequence)
    )
    # We want to test the dropout masks were different same, so un-do the
    # scaling by the dropout rate to compensate for masked values.
    dropout1 = dropout1.apply_values(lambda v: v // 2)
    dropout2 = dropout2.apply_values(lambda v: v // 4)
    np.testing.assert_allclose(np.mean(dropout1.values), 0.5, atol=0.1)
    np.testing.assert_allclose(np.mean(dropout2.values), 0.25, atol=0.1)

    # dropout1 is the result of applying one dropout layer, and dropout2 is the
    # result of both dropout layers.
    self.assertSequencesNotClose(dropout1, dropout2)
    self.verify_contract(l, x, training=False)

  def test_nested_repeat(self):
    key = jax.random.PRNGKey(1234)

    # Repeat a (stateful) strided conv layer.
    conv_config = convolution.Conv1D.Config(
        5,
        kernel_size=3,
        strides=1,
        padding='causal_valid',
        bias_init=nn.initializers.normal(),
        name='conv',
    )
    l = combinators.Repeat.Config(
        combinators.Serial.Config(
            [
                combinators.Repeat.Config(
                    conv_config,
                    num_repeats=3,
                    name='repeat_inner',
                ),
                # One conv outside of a repeat.
                conv_config,
            ],
            name='serial',
        ),
        num_repeats=2,
        name='repeat_outer',
    ).make()

    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'repeat_outer')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'serial': {
                    'repeat_inner': {
                        'conv': {
                            'bias': jnp.zeros((2, 3, 5)),
                            'kernel': jnp.zeros((2, 3, 3, 5, 5)),
                        }
                    },
                    'conv': {
                        'bias': jnp.zeros((2, 5)),
                        'kernel': jnp.zeros((2, 3, 5, 5)),
                    },
                }
            },
        },
    )

    # Check the variables are not close (we use different RNGs for each
    # repeat).
    inner_conv_kernel = variables['params']['serial']['repeat_inner']['conv'][
        'kernel'
    ]
    inner_conv_bias = variables['params']['serial']['repeat_inner']['conv'][
        'bias'
    ]
    self.assertNotAllClose(inner_conv_kernel[0], inner_conv_kernel[1])
    self.assertNotAllClose(inner_conv_kernel[0, 0], inner_conv_kernel[0, 1])
    self.assertNotAllClose(inner_conv_bias[0], inner_conv_bias[1])
    self.assertNotAllClose(inner_conv_bias[0], inner_conv_bias[1])
    self.assertNotAllClose(inner_conv_bias[0, 0], inner_conv_bias[0, 1])
    outer_conv_kernel = variables['params']['serial']['conv']['kernel']
    outer_conv_bias = variables['params']['serial']['conv']['bias']
    self.assertNotAllClose(outer_conv_kernel[0], outer_conv_kernel[1])
    self.assertNotAllClose(outer_conv_bias[0], outer_conv_bias[1])

    y = self.verify_contract(l, x, training=False)

    # Execute the conv manually with sliced variables to verify the output is
    # equivalent.
    child = conv_config.make()
    y_manual = x
    for i in range(2):
      for j in range(3):
        vars_i = {
            'params': {
                'kernel': inner_conv_kernel[i][j],
                'bias': inner_conv_bias[i][j],
            }
        }
        y_manual = child.apply(
            vars_i, y_manual, training=False, method=child.layer
        )
      vars_i = {
          'params': {
              'kernel': outer_conv_kernel[i],
              'bias': outer_conv_bias[i],
          }
      }
      y_manual = child.apply(
          vars_i, y_manual, training=False, method=child.layer
      )

    assert isinstance(y_manual, types.Sequence)
    self.assertSequencesClose(y, y_manual.mask_invalid())

  @parameterized.product(
      unroll_layer=(True, False),
      unroll_step=(True, False),
  )
  def test_unroll(self, unroll_layer: bool, unroll_step: bool):
    key = jax.random.PRNGKey(1234)

    l = combinators.Repeat.Config(
        combinators.Serial.Config(
            [
                attention.DotProductAttention.Config(
                    source_name='source',
                    num_heads=2,
                    units_per_head=3,
                    name='attention',
                ),
                simple.Flatten.Config(),
            ],
            name='serial',
        ),
        num_repeats=2,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='repeat',
    ).make()

    x = test_utils.random_sequence(2, 3, 6, low_length=2)
    source = test_utils.random_sequence(2, 5, 1, low_length=1)
    constants = {'source': source}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'repeat')

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'serial': {
                    'attention': {
                        'query_projection': {'kernel': jnp.zeros((2, 6, 2, 3))},
                        'key_value_projection': {
                            'kernel': jnp.zeros((2, 1, 2, 2, 3))
                        },
                    }
                },
            },
        },
    )

    with self.subTest('with_mesh'):
      # Run with a mesh and under jit to verify that sharding annotations are
      # correctly modified when unrolling.
      mesh = jax.sharding.Mesh(
          jax.experimental.mesh_utils.create_device_mesh(
              (1, 1, 1, 1),
              devices=jax.local_devices(),
          ),
          ('replica', 'data', 'seq', 'model'),
      )
      with sharding_lib.use_mesh(mesh):
        y = self.verify_contract(
            l, x, training=False, constants=constants, jit=True
        )

      # Construct layer manually and verify that execution is the same as
      # running it serially with sliced variables.
      child = l.config.layer.make()
      y_manual = x
      child_params = {'params': variables['params']['serial']}
      for i in range(l.config.num_repeats):
        vars_i = jax.tree_util.tree_map(lambda v: v[i], child_params)  # pylint: disable=cell-var-from-loop
        y_manual = child.apply(
            vars_i,
            y_manual,
            training=False,
            constants=constants,
            method=child.layer,
        )
      self.assertSequencesClose(y, y_manual.mask_invalid())

  @parameterized.product(
      unroll_layer=(True, False),
      unroll_step=(True, False),
  )
  def test_emits_empty_tuple(self, unroll_layer: bool, unroll_step: bool):
    key = jax.random.PRNGKey(1234)
    num_repeats = 3
    l = combinators.Repeat.Config(
        dense.Dense.Config(5, name='dense'),
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='repeat',
    ).make()
    x = test_utils.random_sequence(2, 4, 5)
    l = self.init_and_bind_layer(key, l, x)

    expected = ((),) * num_repeats
    _, layer_emits = l.layer_with_emits(x, training=False)
    self.assertIsInstance(layer_emits, tuple)
    self.assertEqual(layer_emits, expected)

    s0 = l.get_initial_state(x.shape[0], x.channel_spec, training=False)
    _, _, step_emits = l.step_with_emits(x[:, :1], s0, training=False)
    self.assertIsInstance(step_emits, tuple)
    self.assertEqual(step_emits, expected)

    # Nested Repeat preserves the full hierarchical tuple structure of emits.
    nested = combinators.Repeat.Config(
        combinators.Repeat.Config(
            dense.Dense.Config(5, name='dense'),
            num_repeats=2,
            unroll_layer=unroll_layer,
            unroll_step=unroll_step,
            name='inner',
        ),
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='outer',
    ).make()
    nested = self.init_and_bind_layer(key, nested, x)
    expected_nested = (((), ()),) * num_repeats
    _, nested_layer_emits = nested.layer_with_emits(x, training=False)
    self.assertEqual(nested_layer_emits, expected_nested)
    s0_nested = nested.get_initial_state(
        x.shape[0], x.channel_spec, training=False
    )
    _, _, nested_step_emits = nested.step_with_emits(
        x[:, :1], s0_nested, training=False
    )
    self.assertEqual(nested_step_emits, expected_nested)

  @parameterized.product(
      unroll_layer=(True, False),
      unroll_step=(True, False),
  )
  def test_emits_zero_leaf_dict(self, unroll_layer: bool, unroll_step: bool):
    key = jax.random.PRNGKey(1234)
    num_repeats = 3
    l = combinators.Repeat.Config(
        combinators.Serial.Config(
            [simple.Identity.Config(name='identity')],
            name='serial',
        ),
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='repeat',
    ).make()
    x = test_utils.random_sequence(2, 4, 5)
    l = self.init_and_bind_layer(key, l, x)

    expected = ({'identity': ()},) * num_repeats
    _, layer_emits = l.layer_with_emits(x, training=False)
    self.assertIsInstance(layer_emits, tuple)
    self.assertEqual(layer_emits, expected)
    self.assertIsNot(layer_emits[0], layer_emits[1])

    s0 = l.get_initial_state(x.shape[0], x.channel_spec, training=False)
    _, _, step_emits = l.step_with_emits(x[:, :1], s0, training=False)
    self.assertIsInstance(step_emits, tuple)
    self.assertEqual(step_emits, expected)
    self.assertIsNot(step_emits[0], step_emits[1])

  @parameterized.product(
      unroll_layer=(True, False),
      unroll_step=(True, False),
  )
  def test_emits_sequence(self, unroll_layer: bool, unroll_step: bool):
    key = jax.random.PRNGKey(1234)
    num_repeats = 2
    child_cfg = combinators.Serial.Config(
        [
            dense.Dense.Config(5, name='dense'),
            simple.Emit.Config(name='emit'),
        ],
        name='serial',
    )
    l = combinators.Repeat.Config(
        child_cfg,
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='repeat',
    ).make()
    ref = combinators.Repeat.Config(
        child_cfg,
        num_repeats=num_repeats,
        unroll_layer=True,
        unroll_step=True,
        name='repeat',
    ).make()
    x = test_utils.random_sequence(2, 4, 5)
    l = self.init_and_bind_layer(key, l, x)
    ref = ref.bind(l.variables)

    _, layer_emits = l.layer_with_emits(x, training=False)
    _, ref_layer_emits = ref.layer_with_emits(x, training=False)
    self.assertIsInstance(layer_emits, tuple)
    self.assertLen(layer_emits, num_repeats)
    self.assertEqual(
        jax.tree_util.tree_structure(layer_emits),
        jax.tree_util.tree_structure(ref_layer_emits),
    )
    for emit_i, ref_i in zip(layer_emits, ref_layer_emits):
      self.assertIsInstance(emit_i['emit'], types.Sequence)
      self.assertSequencesClose(emit_i['emit'], ref_i['emit'])

    # Also test direct Sequence emits (without a wrapping Serial dict).
    direct = combinators.Repeat.Config(
        simple.Emit.Config(),
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
    ).make()
    direct = self.init_and_bind_layer(key, direct, x)
    _, direct_layer_emits = direct.layer_with_emits(x, training=False)
    s0_direct = direct.get_initial_state(
        x.shape[0], x.channel_spec, training=False
    )
    _, _, direct_step_emits = direct.step_with_emits(
        x[:, :1], s0_direct, training=False
    )
    self.assertIsInstance(direct_layer_emits, tuple)
    self.assertLen(direct_layer_emits, num_repeats)
    self.assertIsInstance(direct_step_emits, tuple)
    self.assertLen(direct_step_emits, num_repeats)
    self.assertEqual(
        jax.tree_util.tree_structure(direct_layer_emits),
        jax.tree_util.tree_structure(direct_step_emits),
    )
    for emit_layer_i, emit_step_i in zip(direct_layer_emits, direct_step_emits):
      self.assertIsInstance(emit_layer_i, types.Sequence)
      self.assertIsInstance(emit_step_i, types.Sequence)
      self.assertSequencesClose(emit_layer_i[:, :1], emit_step_i)

    s0 = l.get_initial_state(x.shape[0], x.channel_spec, training=False)
    s0_ref = ref.get_initial_state(x.shape[0], x.channel_spec, training=False)
    _, _, step_emits = l.step_with_emits(x[:, :1], s0, training=False)
    _, _, ref_step_emits = ref.step_with_emits(x[:, :1], s0_ref, training=False)
    self.assertIsInstance(step_emits, tuple)
    self.assertLen(step_emits, num_repeats)
    self.assertEqual(
        jax.tree_util.tree_structure(step_emits),
        jax.tree_util.tree_structure(ref_step_emits),
    )
    self.assertEqual(
        jax.tree_util.tree_structure(layer_emits),
        jax.tree_util.tree_structure(step_emits),
    )
    for emit_i, ref_i in zip(step_emits, ref_step_emits):
      self.assertIsInstance(emit_i['emit'], types.Sequence)
      self.assertSequencesClose(emit_i['emit'], ref_i['emit'])

  @parameterized.product(
      unroll_layer=(True, False),
      unroll_step=(True, False),
  )
  def test_emits_scalar_0d_array(self, unroll_layer: bool, unroll_step: bool):
    key = jax.random.PRNGKey(1234)
    num_repeats = 3
    l = combinators.Repeat.Config(
        _ScalarEmitLayer.Config(name='scalar_emit'),
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='repeat',
    ).make()
    x = test_utils.random_sequence(2, 4, 5)
    l = self.init_and_bind_layer(key, l, x)
    scales = flax.core.meta.unbox(l.variables)['params']['scalar_emit']['scale']

    _, layer_emits = jax.jit(
        lambda seq: l.layer_with_emits(seq, training=False)
    )(x)
    self.assertIsInstance(layer_emits, tuple)
    self.assertLen(layer_emits, num_repeats)
    expected_layer_sum = jnp.sum(x.mask_invalid().values)
    for i, emit_i in enumerate(layer_emits):
      self.assertEqual(emit_i.shape, ())
      self.assertAllClose(emit_i, scales[i] * expected_layer_sum)

    s0 = l.get_initial_state(x.shape[0], x.channel_spec, training=False)
    x_step = x[:, :1]
    _, _, step_emits = jax.jit(
        lambda seq, st: l.step_with_emits(seq, st, training=False)
    )(x_step, s0)
    self.assertIsInstance(step_emits, tuple)
    self.assertLen(step_emits, num_repeats)
    expected_step_sum = jnp.sum(x_step.mask_invalid().values)
    for i, emit_i in enumerate(step_emits):
      self.assertEqual(emit_i.shape, ())
      self.assertAllClose(emit_i, scales[i] * expected_step_sum)

    # Also test 0-D scalar emits combined with non-empty child state.
    stateful = combinators.Repeat.Config(
        combinators.Serial.Config(
            [
                convolution.Conv1D.Config(
                    5, kernel_size=3, padding='causal', name='conv'
                ),
                _ScalarEmitLayer.Config(name='scalar_emit'),
            ],
            name='serial',
        ),
        num_repeats=num_repeats,
        unroll_layer=unroll_layer,
        unroll_step=unroll_step,
        name='repeat_stateful',
    ).make()
    stateful = self.init_and_bind_layer(key, stateful, x)
    s0_stateful = stateful.get_initial_state(
        x.shape[0], x.channel_spec, training=False
    )
    _, s1_stateful, stateful_step_emits = stateful.step_with_emits(
        x_step, s0_stateful, training=False
    )
    chex.assert_trees_all_equal_shapes_and_dtypes(s1_stateful, s0_stateful)
    self.assertIsInstance(stateful_step_emits, tuple)
    self.assertLen(stateful_step_emits, num_repeats)
    for emit_i in stateful_step_emits:
      self.assertEqual(emit_i['scalar_emit'].shape, ())


class CheckpointGradientTest(test_utils.SequenceLayerTest):
  """Tests for CheckpointGradient.

  TODO(rryan): Test memory usage with statix.
  """

  def test_checkpoint_dense(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.CheckpointGradient.Config(
        convolution.Conv1D.Config(
            7,
            kernel_size=5,
            strides=2,
            padding='reverse_causal_valid',
            name='conv',
        )
    ).make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 4)
    self.assertEqual(l.output_latency, 2)
    self.assertEqual(l.block_size, 2)
    self.assertEqual(l.output_ratio, 1 / 2)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'conv': {
                    'bias': jnp.zeros((7,)),
                    'kernel': jnp.zeros((5, 5, 7)),
                },
            }
        },
    )

    self.verify_contract(l, x, training=False)

  def test_checkpoint_repeat(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.CheckpointGradient.Config(
        combinators.Repeat.Config(
            dense.Dense.Config(5, name='dense'),
            num_repeats=2,
            name='repeat',
        )
    ).make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'repeat': {
                    'dense': {
                        'bias': jnp.zeros((
                            2,
                            5,
                        )),
                        'kernel': jnp.zeros((2, 5, 5)),
                    },
                },
            }
        },
    )

    self.verify_contract(l, x, training=False)

  def test_repeat_checkpoint(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.Repeat.Config(
        combinators.CheckpointGradient.Config(
            dense.Dense.Config(5, name='dense'),
            prevent_cse=False,
            name='checkpoint_gradient',
        ),
        num_repeats=2,
    ).make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'checkpoint_gradient': {
                    'dense': {
                        'bias': jnp.zeros((
                            2,
                            5,
                        )),
                        'kernel': jnp.zeros((2, 5, 5)),
                    },
                },
            }
        },
    )

    self.verify_contract(l, x, training=False)

  def test_checkpoint_policy(self):
    """Test that checkpoint policy is applied to the checkpointed model."""
    key = jax.random.PRNGKey(1234)
    l = combinators.CheckpointGradient.Config(
        combinators.Serial.Config(
            [
                dense.Dense.Config(7, name='dense1'),
                simple.CheckpointName.Config('test'),
                dense.Dense.Config(9, name='dense2'),
            ],
            name='serial',
        ),
        policy=jax.checkpoint_policies.save_only_these_names('test'),
    ).make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'serial': {
                    'dense1': {
                        'bias': jnp.zeros((7,)),
                        'kernel': jnp.zeros((5, 7)),
                    },
                    'dense2': {
                        'bias': jnp.zeros((9,)),
                        'kernel': jnp.zeros((7, 9)),
                    },
                }
            }
        },
    )
    # TODO(rryan): Test that the checkpoint policy was actually used.

  def test_share_scope(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.CheckpointGradient.Config(
        convolution.Conv1D.Config(
            7,
            kernel_size=5,
            strides=2,
            padding='reverse_causal_valid',
            name='conv',
        ),
        share_scope=True,
    ).make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 4)
    self.assertEqual(l.output_latency, 2)
    self.assertEqual(l.block_size, 2)
    self.assertEqual(l.output_ratio, 1 / 2)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((7,)),
                'kernel': jnp.zeros((5, 5, 7)),
            }
        },
    )


class ParallelChannelsTest(
    test_utils.SequenceLayerTest, parameterized.TestCase
):
  """Tests for ParallelChannels."""

  @parameterized.product(
      combination=(
          utils.CombinationMode.STACK,
          utils.CombinationMode.CONCAT,
          utils.CombinationMode.ADD,
          utils.CombinationMode.MEAN,
      ),
      padding=('reverse_causal', 'same'),
  )
  def test_combination(self, combination, padding):
    key = jax.random.PRNGKey(1234)
    l = combinators.ParallelChannels.Config(
        convolution.Conv1D.Config(
            8, kernel_size=3, strides=2, padding=padding, name='conv'
        ),
        num_groups=3,
        combination=combination,
        name='parallel_channels',
    ).make()
    x = test_utils.random_sequence(2, 12, 9, low_length=6)
    l = self.init_and_bind_layer(key, l, x)

    match combination:
      case utils.CombinationMode.STACK:
        expected_shape = (3, 8)
      case utils.CombinationMode.CONCAT:
        expected_shape = (24,)
      case utils.CombinationMode.ADD:
        expected_shape = (8,)
      case utils.CombinationMode.MEAN:
        expected_shape = (8,)
      case _:
        raise ValueError(f'Unsupported combination: {combination}')
    self.assertEqual(l.get_output_shape_for_sequence(x), expected_shape)
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.float32)

    self.assertEqual(l.block_size, 2)
    self.assertEqual(1 / l.output_ratio, 2)
    self.assertEqual(l.supports_step, padding == 'reverse_causal')
    if padding == 'reverse_causal':
      self.assertEqual(l.input_latency, 2)
      self.assertEqual(l.output_latency, 1)
    self.assertEqual(l.name, 'parallel_channels')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((8,)),
                'kernel': jnp.zeros((3, 3, 8)),
            }
        },
    )

    self.verify_contract(l, x, training=False)

  @parameterized.parameters(
      utils.CombinationMode.STACK,
      utils.CombinationMode.CONCAT,
      utils.CombinationMode.ADD,
      utils.CombinationMode.MEAN,
  )
  def test_2d_output(self, combination):
    key = jax.random.PRNGKey(1234)
    l = combinators.ParallelChannels.Config(
        dense.DenseShaped.Config([], name='dense'),
        num_groups=3,
        combination=combination,
        name='parallel_channels',
    ).make()
    x = test_utils.random_sequence(2, 12, 9, low_length=6)
    l = self.init_and_bind_layer(key, l, x)

    match combination:
      case utils.CombinationMode.STACK:
        expected_shape = (3,)
      case utils.CombinationMode.CONCAT:
        expected_shape = (3,)
      case utils.CombinationMode.ADD:
        expected_shape = ()
      case utils.CombinationMode.MEAN:
        expected_shape = ()
      case _:
        raise ValueError(f'Unsupported combination: {combination}')
    self.assertEqual(l.get_output_shape_for_sequence(x), expected_shape)
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.float32)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'parallel_channels')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((1,)),
                'kernel': jnp.zeros((3, 1)),
            }
        },
    )

    self.verify_contract(l, x, training=False)

  def test_wrong_channel_shape(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.ParallelChannels.Config(
        convolution.Conv1D.Config(
            8, kernel_size=3, strides=2, padding='reverse_causal', name='conv'
        ),
        num_groups=3,
        name='parallel_channels',
    ).make()

    with self.assertRaises(ValueError):
      x = test_utils.random_sequence(2, 12)
      self.init_and_bind_layer(key, l, x)

    with self.assertRaises(ValueError):
      x = test_utils.random_sequence(2, 12, 8)
      self.init_and_bind_layer(key, l, x)


class BlockwiseTest(test_utils.SequenceLayerTest):

  def test_basic(self):
    key = jax.random.PRNGKey(1234)
    config = combinators.Blockwise.Config(
        convolution.Conv1D.Config(
            8, kernel_size=3, strides=2, padding='semicausal', name='conv'
        ),
        block_size=10,
        name='blockwise',
    )

    x = test_utils.random_sequence(2, 12, 9, low_length=6)
    l = self.init_and_bind_layer(key, config.make(), x)

    self.assertEqual(l.block_size, 10)
    self.verify_contract(l, x, training=False)

    y, _, _ = utils.step_by_step_dynamic(l, x, training=False)
    y_expected, _, _ = utils.step_by_step_dynamic(
        l.child_layer, x, training=False
    )
    self.assertSequencesClose(y, y_expected)
    self.assertAllEqual(y.lengths(), (x.lengths() + 1) // 2)


class DenseMixtureOfExpertsTest(test_utils.SequenceLayerTest):

  def test_noop(self):
    key = jax.random.PRNGKey(1234)
    config = combinators.DenseMixtureOfExperts.Config(
        layers=[],
        router=test_utils.NonSteppableLayer.Config(),
        name='moe',
    )
    config = config.copy()
    l = config.make()

    batch_size, time, channels = 2, 5, 3
    x = test_utils.random_sequence(batch_size, time, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.get_output_shape_for_sequence(x), (3,))
    self.assertEqual(l.get_output_dtype(x.dtype), x.dtype)
    self.assertEmpty(l.variables)

    y, emits = l.layer_with_emits(x, training=False)
    self.assertEqual(emits, {'router': (), 'layers': {}})
    self.assertSequencesEqual(y, x)
    self.verify_contract(l, x, training=False)

  def test_steppable_and_numerical_equivalence(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.DenseMixtureOfExperts.Config(
        layers=[
            combinators.Blockwise.Config(
                convolution.Conv1D.Config(
                    filters=4,
                    kernel_size=2,
                    strides=2,
                    padding='causal_valid',
                    name='conv0',
                ),
                block_size=4,
                name='expert0',
            ),
            convolution.Conv1D.Config(
                filters=4,
                kernel_size=2,
                strides=2,
                padding='causal_valid',
                name='expert1',
            ),
        ],
        router=combinators.Blockwise.Config(
            convolution.Conv1D.Config(
                filters=2,
                kernel_size=2,
                strides=2,
                padding='causal_valid',
                name='router_conv',
            ),
            block_size=6,
            name='router',
        ),
        name='moe',
    ).make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 6, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 12)
    self.assertEqual(1 / l.output_ratio, 2)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'moe')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'expert0': {
                    'bias': jnp.zeros((4,)),
                    'kernel': jnp.zeros((2, 3, 4)),
                },
                'expert1': {
                    'bias': jnp.zeros((4,)),
                    'kernel': jnp.zeros((2, 3, 4)),
                },
                'router': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 3, 2)),
                },
            }
        },
    )

    y = self.verify_contract(l, x, training=False)

    # Verify numerical equivalence against manual weighted combination.
    router_logits = l.router.layer(x, training=False)
    weights = jax.nn.softmax(router_logits.values.astype(jnp.float32), axis=-1)
    y0 = l.layers[0].layer(x, training=False)
    y1 = l.layers[1].layer(x, training=False)
    expected_values = (
        y0.values * weights[..., 0:1] + y1.values * weights[..., 1:2]
    )
    expected_mask = utils.combine_mask(router_logits.mask, y0.mask, y1.mask)
    self.assertSequencesClose(
        y, types.Sequence(expected_values, expected_mask).mask_invalid()
    )

    for time in (12, 15):
      x_t = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(l.get_output_shape_for_sequence(x_t), (4,))
      self.verify_contract(l, x_t, training=False)

  @parameterized.parameters(
      ((),),
      ((4,),),
      ((3, 5),),
  )
  def test_channel_shapes(self, output_channel_shape):
    key = jax.random.PRNGKey(1234)
    if not output_channel_shape:
      expert_fn = lambda name: combinators.Serial.Config(
          [dense.Dense.Config(1), simple.Squeeze.Config(axis=-1)],
          name=name,
      )
    else:
      expert_fn = lambda name: dense.DenseShaped.Config(
          output_channel_shape, name=name
      )

    l = combinators.DenseMixtureOfExperts.Config(
        layers=[expert_fn('e0'), expert_fn('e1'), expert_fn('e2')],
        router=dense.Dense.Config(3, name='router'),
        name='moe',
    ).make()

    x = test_utils.random_sequence(2, 5, 3)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_channel_shape)
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.channel_shape, output_channel_shape)

  def test_router_softmax_runs_in_fp32(self):
    # Construct bfloat16 router logits where naive bfloat16 softmax differs
    # from float32 softmax cast back to bfloat16.
    offsets = jnp.linspace(0.1, 2.0, 16, dtype=jnp.bfloat16)
    logits_vals = jnp.stack([jnp.zeros_like(offsets), -offsets], axis=-1)[
        jnp.newaxis, :, :
    ]
    bf16_weights = jax.nn.softmax(logits_vals, axis=-1)
    fp32_weights = utils.run_in_at_least_fp32(jax.nn.softmax)(logits_vals)
    self.assertEqual(fp32_weights.dtype, jnp.bfloat16)
    self.assertFalse(jnp.array_equal(bf16_weights, fp32_weights))

    # Expert 0 returns 0, Expert 1 returns 1 -> MoE output equals router
    # weight for Expert 1.
    l = (
        combinators.DenseMixtureOfExperts.Config(
            layers=[
                simple.Scale.Config(0.0, name='e0'),
                combinators.Serial.Config(
                    [
                        simple.Scale.Config(0.0),
                        simple.Add.Config(1.0),
                    ],
                    name='e1',
                ),
            ],
            router=simple.Identity.Config(),
        )
        .make()
        .bind({})
    )

    x = types.Sequence(logits_vals, jnp.ones((1, 16), dtype=jnp.bool_))
    y_layer = l.layer(x, training=False)
    state = l.get_initial_state(1, x.channel_spec, training=False)
    y_step, _ = l.step(x, state, training=False)

    expected_values = jnp.broadcast_to(
        fp32_weights[..., 1:2], logits_vals.shape
    )
    naive_bf16_values = jnp.broadcast_to(
        bf16_weights[..., 1:2], logits_vals.shape
    )

    self.assertEqual(y_layer.dtype, jnp.bfloat16)
    self.assertAllEqual(y_layer.values, expected_values)
    self.assertAllEqual(y_step.values, expected_values)
    self.assertFalse(jnp.array_equal(y_layer.values, naive_bf16_values))

  def test_combine_accumulates_in_fp32(self):
    # With 4 equal-weight experts (weight = 0.25 each) returning bfloat16
    # constants [4.0, 2^-6, 2^-6, 0.0], the weighted terms are
    # [1.0, 2^-8, 2^-8, 0.0]. Left-to-right bfloat16 accumulation rounds each
    # + 2^-8 down to 1.0, whereas float32 accumulation yields 1.0 + 2^-7 =
    # 1.0078125 (which is exact in bfloat16).
    def _const_bf16_expert(val: float, name: str):
      return combinators.Serial.Config(
          [
              simple.Scale.Config(0.0),
              simple.Add.Config(val),
              simple.Cast.Config(jnp.bfloat16),
          ],
          name=name,
      )

    l = (
        combinators.DenseMixtureOfExperts.Config(
            layers=[
                _const_bf16_expert(4.0, 'e0'),
                _const_bf16_expert(2.0**-6, 'e1'),
                _const_bf16_expert(2.0**-6, 'e2'),
                _const_bf16_expert(0.0, 'e3'),
            ],
            router=simple.Scale.Config(0.0),
        )
        .make()
        .bind({})
    )

    x = types.Sequence(
        jnp.zeros((1, 2, 4), dtype=jnp.bfloat16),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )
    y_layer = l.layer(x, training=False)
    state = l.get_initial_state(1, x.channel_spec, training=False)
    y_step, _ = l.step(x, state, training=False)

    expected = jnp.full((1, 2, 4), 1.0 + 2.0**-7, dtype=jnp.bfloat16)
    self.assertEqual(y_layer.dtype, jnp.bfloat16)
    self.assertEqual(y_step.dtype, jnp.bfloat16)
    self.assertAllEqual(y_layer.values, expected)
    self.assertAllEqual(y_step.values, expected)

  @parameterized.parameters(
      (jnp.float32, jnp.float32, jnp.float32, jnp.float32, jnp.float32),
      (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.bfloat16),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.bfloat16),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.float32, jnp.float16, jnp.float16, jnp.bfloat16, jnp.float16),
      (jnp.float32, jnp.float16, jnp.bfloat16, jnp.bfloat16, jnp.float32),
      (jnp.float32, jnp.complex64, jnp.complex64, jnp.float32, jnp.complex64),
  )
  def test_dtype_promotion(
      self,
      input_dtype,
      expert0_dtype,
      expert1_dtype,
      router_dtype,
      expected_output_dtype,
  ):
    l = (
        combinators.DenseMixtureOfExperts.Config(
            layers=[
                simple.Cast.Config(expert0_dtype),
                combinators.Serial.Config([
                    simple.Cast.Config(expert1_dtype),
                    simple.Scale.Config(2.0),
                ]),
            ],
            router=simple.Cast.Config(router_dtype),
        )
        .make()
        .bind({})
    )

    x = test_utils.random_sequence(2, 4, 2, dtype=input_dtype)
    y = l.layer(x, training=False)

    self.assertEqual(l.get_output_dtype(x.dtype), expected_output_dtype)
    self.assertEqual(y.dtype, expected_output_dtype)
    has_bf16 = jnp.bfloat16 in (
        input_dtype,
        expert0_dtype,
        expert1_dtype,
        router_dtype,
    )
    tol = 1e-2 if has_bf16 else 1e-3
    self.verify_contract(l, x, training=False, atol=tol, rtol=tol)

  @parameterized.parameters(('expert',), ('router',))
  def test_non_steppable(self, non_steppable_part):
    key = jax.random.PRNGKey(1234)
    if non_steppable_part == 'expert':
      layers = [
          dense.Dense.Config(3),
          combinators.Serial.Config(
              [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(3)]
          ),
      ]
      router = dense.Dense.Config(2)
    else:
      layers = [dense.Dense.Config(3), dense.Dense.Config(3)]
      router = combinators.Serial.Config(
          [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(2)]
      )

    l = combinators.DenseMixtureOfExperts.Config(
        layers=layers, router=router
    ).make()
    x = test_utils.random_sequence(2, 5, 3)
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)

    state = l.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      l.step(x, state, training=False)

    self.verify_contract(l, x, training=False)

  def test_receptive_field_with_wider_router(self):
    key = jax.random.PRNGKey(1234)
    # Pointwise experts have receptive field (0, 0), while causal Conv1D router
    # has receptive field (-3, 0). Overall receptive field must be (-3, 0).
    l = combinators.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
        router=convolution.Conv1D.Config(
            filters=2, kernel_size=4, strides=1, padding='causal'
        ),
    ).make()

    x = test_utils.random_sequence(2, 8, 3)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.receptive_field, (-3, 0))
    self.verify_contract(l, x, training=False)

  def test_latency_and_serial_composition(self):
    key = jax.random.PRNGKey(1234)
    moe_cfg = combinators.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(
                filters=3,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
            convolution.Conv1D.Config(
                filters=3,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
        ],
        router=convolution.Conv1D.Config(
            filters=2,
            kernel_size=5,
            strides=3,
            padding='reverse_causal_valid',
        ),
    )

    x = test_utils.random_sequence(2, 12, 2)
    moe = self.init_and_bind_layer(key, moe_cfg.make(), x)
    self.assertEqual(moe.input_latency, 4)
    self.assertEqual(moe.output_latency, 1)
    self.verify_contract(moe, x, training=False)

    # Compose inside Serial before and after a layer with nonzero latency to
    # exercise get_accumulated_input_latency / get_accumulated_output_latency.
    # Incoming output_latency=3 (kernel_size=4) is divisible by strides=3.
    serial_l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=2,
            kernel_size=4,
            strides=1,
            padding='reverse_causal_valid',
        ),
        moe_cfg,
        convolution.Conv1D.Config(
            filters=3,
            kernel_size=2,
            strides=1,
            padding='reverse_causal_valid',
        ),
    ]).make()
    serial_l = self.init_and_bind_layer(key, serial_l, x)
    self.assertEqual(serial_l.input_latency, 10)
    self.assertEqual(serial_l.output_latency, 3)
    self.verify_contract(serial_l, x, training=False)

  def test_emits(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.DenseMixtureOfExperts.Config(
        layers=[
            combinators.Serial.Config([
                convolution.Conv1D.Config(3, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit0'),
            ]),
            combinators.Serial.Config([
                convolution.Conv1D.Config(3, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit1'),
            ]),
        ],
        router=combinators.Serial.Config([
            convolution.Conv1D.Config(2, 1, 2, padding='causal_valid'),
            simple.Emit.Config(name='router_emit'),
        ]),
    ).make()

    x = test_utils.random_sequence(2, 8, 2)
    l = self.init_and_bind_layer(key, l, x)

    y, emits = l.layer_with_emits(x, training=False)
    self.assertEqual(set(emits.keys()), {'router', 'layers'})
    self.assertEqual(list(emits['layers'].keys()), ['layers_0', 'layers_1'])
    self.assertEqual(emits['router']['router_emit'].values.shape, (2, 4, 2))
    self.assertEqual(
        emits['layers']['layers_0']['emit0'].values.shape, (2, 4, 3)
    )
    self.assertEqual(
        emits['layers']['layers_1']['emit1'].values.shape, (2, 4, 3)
    )
    self.assertEqual(y.values.shape, (2, 4, 3))

    _, _, step_emits = utils.step_by_step_static(l, x, training=False)
    self.assertSequencesClose(
        emits['router']['router_emit'], step_emits['router']['router_emit']
    )
    self.assertSequencesClose(
        emits['layers']['layers_0']['emit0'],
        step_emits['layers']['layers_0']['emit0'],
    )
    self.verify_contract(l, x, training=False)

  def test_constants(self):
    """DenseMixtureOfExperts passes isolated copies of constants to router & experts."""

    class MutateAndAssertConstantsLayer(
        types.PreservesType, types.StatelessPointwise
    ):
      """Mutates constants to verify sibling and caller constant isolation."""

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        name: str | None = None

        def make(self) -> types.SequenceLayer:
          return MutateAndAssertConstantsLayer(self, name=self.name)

      config: Config

      def _check_and_mark(
          self, constants: types.Constants | None, marker: str
      ) -> None:
        if constants is None or 'shared' not in constants:
          raise ValueError('missing shared constant')
        if marker in constants:
          raise ValueError(f'constant mutation leaked: {marker}')
        constants[marker] = jnp.ones(())

      def get_initial_state(
          self,
          batch_size: int,
          input_spec: types.ChannelSpec,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.State:
        self._check_and_mark(constants, 'seen_init')
        return super().get_initial_state(
            batch_size, input_spec, training=training, constants=constants
        )

      def get_output_shape(
          self,
          input_shape: types.ShapeLike,
          *,
          constants: types.Constants | None = None,
      ) -> types.Shape:
        self._check_and_mark(constants, 'seen_shape')
        return super().get_output_shape(input_shape, constants=constants)

      def get_output_dtype(
          self,
          input_dtype: types.DType,
          *,
          constants: types.Constants | None = None,
      ) -> types.DType:
        self._check_and_mark(constants, 'seen_dtype')
        return super().get_output_dtype(input_dtype, constants=constants)

      def layer(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.Sequence:
        del training
        self._check_and_mark(constants, 'seen_layer')
        return x

    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 2)
    l = combinators.DenseMixtureOfExperts.Config(
        layers=[
            MutateAndAssertConstantsLayer.Config(name='e0'),
            MutateAndAssertConstantsLayer.Config(name='e1'),
        ],
        router=combinators.Serial.Config([
            MutateAndAssertConstantsLayer.Config(),
            test_utils.AssertConstantsLayer.Config(),
        ]),
    ).make()

    constants = {'test': jnp.zeros(()), 'shared': jnp.ones(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    self.assertEqual(set(constants.keys()), {'test', 'shared'})

    with self.assertRaises(ValueError):
      l.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      l.get_output_shape(x.channel_shape)
    with self.assertRaises(ValueError):
      l.get_output_dtype(x.dtype)

    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=True)
    with self.assertRaises(ValueError):
      l.step(x, state, training=True)

    l.layer(x, training=True, constants=constants)
    l.step(x, state, training=True, constants=constants)
    self.assertEqual(set(constants.keys()), {'test', 'shared'})

  def test_share_scope(self):
    key = jax.random.PRNGKey(1234)
    cfg = combinators.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(
                filters=2,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=2,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv2',
            ),
            combinators.Serial.Config([
                convolution.Conv1D.Config(
                    filters=2,
                    kernel_size=2,
                    strides=1,
                    padding='causal',
                    name='conv3',
                ),
                dense.Dense.Config(2, name='dense'),
            ]),
        ],
        router=dense.Dense.Config(3, name='router'),
        share_scope=[True, False, True],
        name='moe',
    )
    cfg = cfg.copy()
    l = cfg.make()

    x = test_utils.random_sequence(2, 4, 1)
    l = self.init_and_bind_layer(key, l, x)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((2,)),
                'kernel': jnp.zeros((2, 1, 2)),
                'conv2': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 1, 2)),
                },
                'conv3': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 1, 2)),
                },
                'dense': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 2)),
                },
                'router': {
                    'bias': jnp.zeros((3,)),
                    'kernel': jnp.zeros((1, 3)),
                },
            }
        },
    )
    self.verify_contract(l, x, training=False)

  @parameterized.parameters(((True, True, False),), ((),))
  def test_share_scope_wrong_length(self, share_scope):
    key = jax.random.PRNGKey(1234)
    l = combinators.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(2), dense.Dense.Config(2)],
        router=dense.Dense.Config(2),
        share_scope=share_scope,
    ).make()
    x = test_utils.random_sequence(2, 3, 1)
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_share_scope_param_overlap(self):
    key = jax.random.PRNGKey(1234)
    l = combinators.DenseMixtureOfExperts.Config(
        layers=[
            dense.Dense.Config(2, name='d1'),
            dense.Dense.Config(2, name='d2'),
        ],
        router=dense.Dense.Config(2, name='router'),
        share_scope=True,
    ).make()
    x = test_utils.random_sequence(2, 3, 1)
    with self.assertRaises(flax.errors.NameInUseError):
      self.init_and_bind_layer(key, l, x)

  def test_validation_errors(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 6, 3)

    # Mismatched expert output ratios.
    with self.assertRaisesRegex(ValueError, 'equal output ratios'):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[
              convolution.Conv1D.Config(2, kernel_size=2, strides=2),
              convolution.Conv1D.Config(2, kernel_size=2, strides=1),
          ],
          router=convolution.Conv1D.Config(2, kernel_size=2, strides=2),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Mismatched router output ratio vs experts.
    with self.assertRaisesRegex(ValueError, 'equal output ratios'):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[
              convolution.Conv1D.Config(2, kernel_size=2, strides=2),
              convolution.Conv1D.Config(2, kernel_size=2, strides=2),
          ],
          router=convolution.Conv1D.Config(2, kernel_size=2, strides=1),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Mismatched expert input latencies.
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[
              convolution.Conv1D.Config(
                  2, kernel_size=5, strides=3, padding='reverse_causal_valid'
              ),
              convolution.Conv1D.Config(
                  2, kernel_size=3, strides=3, padding='reverse_causal_valid'
              ),
          ],
          router=convolution.Conv1D.Config(
              2, kernel_size=5, strides=3, padding='reverse_causal_valid'
          ),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Mismatched router input latency vs experts.
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[
              convolution.Conv1D.Config(
                  2, kernel_size=5, strides=3, padding='reverse_causal_valid'
              ),
              convolution.Conv1D.Config(
                  2, kernel_size=5, strides=3, padding='reverse_causal_valid'
              ),
          ],
          router=convolution.Conv1D.Config(
              2, kernel_size=3, strides=3, padding='reverse_causal_valid'
          ),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Mismatched output latencies despite equal output_ratio=2, input_latency=1.
    def _upsample_branch(filters: int, conv_kernel_size: int):
      return combinators.Serial.Config([
          convolution.Conv1DTranspose.Config(
              filters=filters, kernel_size=1, strides=2, padding='causal'
          ),
          convolution.Conv1D.Config(
              filters=filters,
              kernel_size=conv_kernel_size,
              strides=1,
              padding='reverse_causal_valid',
          ),
      ])

    with self.assertRaisesRegex(ValueError, 'same output latency'):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[_upsample_branch(2, 2), _upsample_branch(2, 3)],
          router=_upsample_branch(2, 2),
      ).make()
      self.init_and_bind_layer(key, l, x)

    with self.assertRaisesRegex(ValueError, 'same output latency'):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[_upsample_branch(2, 2), _upsample_branch(2, 2)],
          router=_upsample_branch(2, 3),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Mismatched expert output shapes.
    with self.assertRaisesRegex(
        ValueError, 'DenseMixtureOfExperts output shapes must be the same'
    ):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[dense.Dense.Config(4), dense.Dense.Config(5)],
          router=dense.Dense.Config(2),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Wrong router output channel count.
    with self.assertRaisesRegex(
        ValueError, 'Router output channel shape .* does not match'
    ):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
          router=dense.Dense.Config(3),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Wrong router output channel rank ([2, 1] instead of [2]).
    with self.assertRaisesRegex(
        ValueError, 'Router output channel shape .* does not match'
    ):
      l = combinators.DenseMixtureOfExperts.Config(
          layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
          router=dense.DenseShaped.Config([2, 1]),
      ).make()
      self.init_and_bind_layer(key, l, x)

    # Non-floating router output dtypes.
    x_2ch = test_utils.random_sequence(2, 4, 2)
    for bad_router_dtype in (jnp.int32, jnp.bool_, jnp.complex64):
      bad_moe = (
          combinators.DenseMixtureOfExperts.Config(
              layers=[
                  simple.Identity.Config(),
                  simple.Scale.Config(2.0),
              ],
              router=simple.Cast.Config(jnp.dtype(bad_router_dtype)),
          )
          .make()
          .bind({})
      )
      with self.assertRaisesRegex(
          ValueError, 'Router output dtype must be floating-point'
      ):
        bad_moe.get_output_dtype(x_2ch.dtype)
      with self.assertRaisesRegex(
          ValueError, 'Router output dtype must be floating-point'
      ):
        bad_moe.layer(x_2ch, training=False)
      bad_state = bad_moe.get_initial_state(
          2, x_2ch.channel_spec, training=False
      )
      with self.assertRaisesRegex(
          ValueError, 'Router output dtype must be floating-point'
      ):
        bad_moe.step(x_2ch, bad_state, training=False)

    # Non-floating/non-complex expert output dtypes.
    for bad_expert_dtype in (jnp.int32, jnp.bool_):
      bad_moe = (
          combinators.DenseMixtureOfExperts.Config(
              layers=[
                  simple.Cast.Config(jnp.dtype(bad_expert_dtype)),
                  simple.Cast.Config(jnp.dtype(bad_expert_dtype)),
              ],
              router=simple.Identity.Config(),
          )
          .make()
          .bind({})
      )
      with self.assertRaisesRegex(
          ValueError, 'Expert output dtype must be floating-point or complex'
      ):
        bad_moe.get_output_dtype(x_2ch.dtype)
      with self.assertRaisesRegex(
          ValueError, 'Expert output dtype must be floating-point or complex'
      ):
        bad_moe.layer(x_2ch, training=False)
      bad_state = bad_moe.get_initial_state(
          2, x_2ch.channel_spec, training=False
      )
      with self.assertRaisesRegex(
          ValueError, 'Expert output dtype must be floating-point or complex'
      ):
        bad_moe.step(x_2ch, bad_state, training=False)

    # Invalid state structure in step.
    valid_moe = self.init_and_bind_layer(
        key,
        combinators.DenseMixtureOfExperts.Config(
            layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
            router=dense.Dense.Config(2),
        ).make(),
        x,
    )
    with self.assertRaisesRegex(ValueError, 'unexpected state structure'):
      valid_moe.step(x, (), training=False)
    with self.assertRaisesRegex(ValueError, 'unexpected state structure'):
      valid_moe.step(x, ((), ((),)), training=False)


if __name__ == '__main__':
  test_utils.main()
