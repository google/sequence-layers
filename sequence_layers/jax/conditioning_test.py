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
"""Conditioning tests."""

from absl.testing import parameterized
import chex
import flax
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import conditioning
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types

IDENTITY = conditioning.Conditioning.Projection.IDENTITY
LINEAR = conditioning.Conditioning.Projection.LINEAR
LINEAR_AFFINE = conditioning.Conditioning.Projection.LINEAR_AFFINE
ADD = conditioning.Conditioning.Combination.ADD
AFFINE_SHIFT = conditioning.Conditioning.Combination.AFFINE_SHIFT
AFFINE_SCALE = conditioning.Conditioning.Combination.AFFINE_SCALE
MUL = conditioning.Conditioning.Combination.MUL
CONCAT = conditioning.Conditioning.Combination.CONCAT
CONCAT_BEFORE = conditioning.Conditioning.Combination.CONCAT_BEFORE
AFFINE = conditioning.Conditioning.Combination.AFFINE


def _float_tensor(values):
  return jnp.asarray(values, dtype=jnp.float32)


class ConditioningTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (IDENTITY, ADD, tuple(), tuple(), tuple()),
      (IDENTITY, ADD, tuple(), (5,), (5,)),
      (IDENTITY, ADD, tuple(), (2, 5), (2, 5)),
      (IDENTITY, ADD, (2,), tuple(), (2,)),
      (IDENTITY, ADD, (2, 5), tuple(), (2, 5)),
      (IDENTITY, ADD, (5,), (5,), (5,)),
      (IDENTITY, ADD, (5,), (2, 5), (2, 5)),
      (IDENTITY, ADD, (2, 5), (5,), (2, 5)),
      (IDENTITY, ADD, (3, 1, 5), (2, 5), (3, 2, 5)),
      (IDENTITY, ADD, (2, 5), (3, 1, 5), (3, 2, 5)),
      (IDENTITY, CONCAT, tuple(), tuple(), (2,)),
      (IDENTITY, CONCAT, tuple(), (5,), (6,)),
      (IDENTITY, CONCAT, tuple(), (2, 5), (2, 6)),
      (IDENTITY, CONCAT, (2,), tuple(), (3,)),
      (IDENTITY, CONCAT, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT, (5,), (7,), (12,)),
      (IDENTITY, CONCAT, (5,), (2, 7), (2, 12)),
      (IDENTITY, CONCAT, (2, 5), (7,), (2, 12)),
      (IDENTITY, CONCAT, (3, 1, 5), (2, 7), (3, 2, 12)),
      (IDENTITY, CONCAT, (2, 5), (3, 1, 7), (3, 2, 12)),
      (IDENTITY, CONCAT_BEFORE, tuple(), tuple(), (2,)),
      (IDENTITY, CONCAT_BEFORE, tuple(), (5,), (6,)),
      (IDENTITY, CONCAT_BEFORE, tuple(), (2, 5), (2, 6)),
      (IDENTITY, CONCAT_BEFORE, (2,), tuple(), (3,)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT_BEFORE, (5,), (7,), (12,)),
      (IDENTITY, CONCAT_BEFORE, (5,), (2, 7), (2, 12)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), (7,), (2, 12)),
      (IDENTITY, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 2, 12)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), (3, 1, 7), (3, 2, 12)),
      (LINEAR, ADD, tuple(), tuple(), tuple()),
      (LINEAR, ADD, tuple(), (5,), tuple()),
      (LINEAR, ADD, tuple(), (2, 5), tuple()),
      (LINEAR, ADD, (2,), tuple(), (2,)),
      (LINEAR, ADD, (2, 5), tuple(), (2, 5)),
      (LINEAR, ADD, (5,), (7,), (5,)),
      (LINEAR, ADD, (7,), (2, 5), (7,)),
      (LINEAR, ADD, (2, 5), (7,), (2, 5)),
      (LINEAR, ADD, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, ADD, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, MUL, tuple(), tuple(), tuple()),
      (LINEAR, MUL, tuple(), (5,), tuple()),
      (LINEAR, MUL, tuple(), (2, 5), tuple()),
      (LINEAR, MUL, (2,), tuple(), (2,)),
      (LINEAR, MUL, (2, 5), tuple(), (2, 5)),
      (LINEAR, MUL, (5,), (7,), (5,)),
      (LINEAR, MUL, (7,), (2, 5), (7,)),
      (LINEAR, MUL, (2, 5), (7,), (2, 5)),
      (LINEAR, MUL, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, MUL, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR_AFFINE, AFFINE, tuple(), tuple(), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (5,), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (2, 5), tuple()),
      (LINEAR_AFFINE, AFFINE, (2,), tuple(), (2,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), tuple(), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (5,), (7,), (5,)),
      (LINEAR_AFFINE, AFFINE, (7,), (2, 5), (7,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), (7,), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR_AFFINE, AFFINE, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, AFFINE_SHIFT, tuple(), tuple(), tuple()),
      (LINEAR, AFFINE_SHIFT, tuple(), (5,), tuple()),
      (LINEAR, AFFINE_SHIFT, tuple(), (2, 5), tuple()),
      (LINEAR, AFFINE_SHIFT, (2,), tuple(), (2,)),
      (LINEAR, AFFINE_SHIFT, (2, 5), tuple(), (2, 5)),
      (LINEAR, AFFINE_SHIFT, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SHIFT, (7,), (2, 5), (7,)),
      (LINEAR, AFFINE_SHIFT, (2, 5), (7,), (2, 5)),
      (LINEAR, AFFINE_SHIFT, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, AFFINE_SHIFT, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, AFFINE_SCALE, tuple(), tuple(), tuple()),
      (LINEAR, AFFINE_SCALE, tuple(), (5,), tuple()),
      (LINEAR, AFFINE_SCALE, tuple(), (2, 5), tuple()),
      (LINEAR, AFFINE_SCALE, (2,), tuple(), (2,)),
      (LINEAR, AFFINE_SCALE, (2, 5), tuple(), (2, 5)),
      (LINEAR, AFFINE_SCALE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SCALE, (7,), (2, 5), (7,)),
      (LINEAR, AFFINE_SCALE, (2, 5), (7,), (2, 5)),
      (LINEAR, AFFINE_SCALE, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, AFFINE_SCALE, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, CONCAT, tuple(), tuple(), (2,)),
      (LINEAR, CONCAT, tuple(), (5,), (2,)),
      (LINEAR, CONCAT, tuple(), (2, 5), (2,)),
      (LINEAR, CONCAT, (2,), tuple(), (4,)),
      (LINEAR, CONCAT, (2, 5), tuple(), (2, 10)),
      (LINEAR, CONCAT, (5,), (7,), (10,)),
      (LINEAR, CONCAT, (7,), (2, 5), (14,)),
      (LINEAR, CONCAT, (2, 5), (7,), (2, 10)),
      (LINEAR, CONCAT, (3, 1, 5), (2, 7), (3, 1, 10)),
      (LINEAR, CONCAT, (2, 7), (3, 1, 5), (2, 14)),
      (LINEAR, CONCAT_BEFORE, tuple(), tuple(), (2,)),
      (LINEAR, CONCAT_BEFORE, tuple(), (5,), (2,)),
      (LINEAR, CONCAT_BEFORE, tuple(), (2, 5), (2,)),
      (LINEAR, CONCAT_BEFORE, (2,), tuple(), (4,)),
      (LINEAR, CONCAT_BEFORE, (2, 5), tuple(), (2, 10)),
      (LINEAR, CONCAT_BEFORE, (5,), (7,), (10,)),
      (LINEAR, CONCAT_BEFORE, (7,), (2, 5), (14,)),
      (LINEAR, CONCAT_BEFORE, (2, 5), (7,), (2, 10)),
      (LINEAR, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 1, 10)),
      (LINEAR, CONCAT_BEFORE, (2, 7), (3, 1, 5), (2, 14)),
  )
  def test_conditioning_sequence(
      self,
      projection,
      combination,
      x_channel_shape,
      c_channel_shape,
      expected_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 16
    x = test_utils.random_sequence(
        batch_size, time, *x_channel_shape, low_length=8
    )
    c = test_utils.random_sequence(
        batch_size, time, *c_channel_shape, low_length=8
    )
    l = conditioning.Conditioning.Config(
        'test', projection, combination, name='conditioning'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'conditioning')
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        expected_channel_shape,
    )
    self.verify_contract(
        l, x, training=False, pad_constants=True, constants=constants
    )

    # If either channel shape is scalar, use (1,).
    param_c_shape = c_channel_shape if c_channel_shape else (1,)
    if projection == conditioning.Conditioning.Projection.LINEAR_AFFINE:
      param_x_shape = (2,) + x_channel_shape
    else:
      param_x_shape = x_channel_shape if x_channel_shape else (1,)

    match projection:
      case conditioning.Conditioning.Projection.IDENTITY:
        expected_params = {}
      case (
          conditioning.Conditioning.Projection.LINEAR
          | conditioning.Conditioning.Projection.LINEAR_AFFINE
      ):
        expected_params = {
            'params': {
                'dense': {
                    'kernel': jnp.zeros(param_c_shape + param_x_shape),
                    'bias': jnp.zeros(param_x_shape),
                }
            }
        }
      case _:
        raise NotImplementedError(f'Unsupported projection: {projection}')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables), expected_params
    )

  @parameterized.parameters(
      (IDENTITY, CONCAT, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), tuple(), (2, 6)),
      (LINEAR, ADD, (5,), (7,), (5,)),
      (LINEAR_AFFINE, AFFINE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SCALE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SHIFT, (5,), (7,), (5,)),
  )
  def test_conditioning_sequence_streaming(
      self,
      projection,
      combination,
      x_channel_shape,
      c_channel_shape,
      expected_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 16
    x = test_utils.random_sequence(
        batch_size, time, *x_channel_shape, low_length=8
    )
    c = test_utils.random_sequence(
        batch_size, time, *c_channel_shape, low_length=8
    )
    l = conditioning.Conditioning.Config(
        'test', projection, combination, streaming=True, name='conditioning'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'conditioning')
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        expected_channel_shape,
    )
    self.verify_contract(
        l,
        x,
        training=False,
        stream_constants=True,
        pad_constants=True,
        constants=constants,
    )

    # If either channel shape is scalar, use (1,).
    param_c_shape = c_channel_shape if c_channel_shape else (1,)
    if projection == conditioning.Conditioning.Projection.LINEAR_AFFINE:
      param_x_shape = (2,) + x_channel_shape
    else:
      param_x_shape = x_channel_shape if x_channel_shape else (1,)

    match projection:
      case conditioning.Conditioning.Projection.IDENTITY:
        expected_params = {}
      case (
          conditioning.Conditioning.Projection.LINEAR
          | conditioning.Conditioning.Projection.LINEAR_AFFINE
      ):
        expected_params = {
            'params': {
                'dense': {
                    'kernel': jnp.zeros(param_c_shape + param_x_shape),
                    'bias': jnp.zeros(param_x_shape),
                }
            }
        }
      case _:
        raise NotImplementedError(f'Unsupported projection: {projection}')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables), expected_params
    )

  @parameterized.parameters(
      (LINEAR, ADD, tuple(), tuple(), tuple(), tuple()),
      (LINEAR, ADD, tuple(), (5,), tuple(), tuple()),
      (LINEAR, ADD, tuple(), (2, 5), tuple(), tuple()),
      (LINEAR, ADD, (2,), tuple(), (1,), (2,)),
      (LINEAR, ADD, (2, 5), tuple(), (5,), (2, 5)),
      (LINEAR, ADD, (5,), (7,), (1,), (5,)),
      (LINEAR, ADD, (7,), (2, 5), (1,), (7,)),
      (LINEAR, ADD, (2, 5), (7,), (2, 1), (2, 5)),
      (LINEAR, ADD, (3, 1, 5), (2, 7), (1, 1, 1), (3, 1, 5)),
      (LINEAR, ADD, (2, 7), (3, 1, 5), (1, 1), (2, 7)),
      (LINEAR_AFFINE, AFFINE, tuple(), tuple(), tuple(), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (5,), tuple(), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (2, 5), tuple(), tuple()),
      (LINEAR_AFFINE, AFFINE, (2,), tuple(), (1,), (2,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), tuple(), (1, 1), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (5,), (7,), (1,), (5,)),
      (LINEAR_AFFINE, AFFINE, (7,), (2, 5), (1,), (7,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), (7,), (1, 1), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (3, 1, 5), (2, 7), (1, 1, 1), (3, 1, 5)),
      (LINEAR_AFFINE, AFFINE, (2, 7), (3, 1, 5), (1, 1), (2, 7)),
      (LINEAR, CONCAT, tuple(), tuple(), (2,), (3,)),
      (LINEAR, CONCAT, tuple(), (5,), (2,), (3,)),
      (LINEAR, CONCAT, tuple(), (2, 5), (2,), (3,)),
      (LINEAR, CONCAT, (2,), tuple(), (1,), (3,)),
      (LINEAR, CONCAT, (2, 5), tuple(), (2, 1), (2, 6)),
      (LINEAR, CONCAT, (5,), (7,), (1,), (6,)),
      (LINEAR, CONCAT, (7,), (2, 5), (1,), (8,)),
      (LINEAR, CONCAT, (2, 5), (7,), (2, 1), (2, 6)),
      (LINEAR, CONCAT, (3, 1, 5), (2, 7), (3, 1, 1), (3, 1, 6)),
      (LINEAR, CONCAT, (2, 7), (3, 1, 5), (2, 1), (2, 8)),
      (LINEAR, CONCAT_BEFORE, tuple(), tuple(), (2,), (3,)),
      (LINEAR, CONCAT_BEFORE, tuple(), (5,), (2,), (3,)),
      (LINEAR, CONCAT_BEFORE, tuple(), (2, 5), (2,), (3,)),
      (LINEAR, CONCAT_BEFORE, (2,), tuple(), (1,), (3,)),
      (LINEAR, CONCAT_BEFORE, (2, 5), tuple(), (2, 1), (2, 6)),
      (LINEAR, CONCAT_BEFORE, (5,), (7,), (1,), (6,)),
      (LINEAR, CONCAT_BEFORE, (7,), (2, 5), (1,), (8,)),
      (LINEAR, CONCAT_BEFORE, (2, 5), (7,), (2, 1), (2, 6)),
      (LINEAR, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 1, 1), (3, 1, 6)),
      (LINEAR, CONCAT_BEFORE, (2, 7), (3, 1, 5), (2, 1), (2, 8)),
      (LINEAR, AFFINE_SHIFT, tuple(), tuple(), tuple(), tuple()),
      (LINEAR, AFFINE_SHIFT, tuple(), (5,), tuple(), tuple()),
      (LINEAR, AFFINE_SHIFT, tuple(), (2, 5), tuple(), tuple()),
      (LINEAR, AFFINE_SHIFT, (2,), tuple(), (1,), (2,)),
      (LINEAR, AFFINE_SHIFT, (2, 5), tuple(), (1, 1), (2, 5)),
      (LINEAR, AFFINE_SHIFT, (5,), (7,), (1,), (5,)),
      (LINEAR, AFFINE_SHIFT, (7,), (2, 5), (1,), (7,)),
      (LINEAR, AFFINE_SHIFT, (2, 5), (7,), (1, 1), (2, 5)),
      (LINEAR, AFFINE_SHIFT, (3, 1, 5), (2, 7), (1, 1, 1), (3, 1, 5)),
      (LINEAR, AFFINE_SHIFT, (2, 7), (3, 1, 5), (1, 1), (2, 7)),
      (LINEAR, AFFINE_SCALE, tuple(), tuple(), tuple(), tuple()),
      (LINEAR, AFFINE_SCALE, tuple(), (5,), tuple(), tuple()),
      (LINEAR, AFFINE_SCALE, tuple(), (2, 5), tuple(), tuple()),
      (LINEAR, AFFINE_SCALE, (2,), tuple(), (1,), (2,)),
      (LINEAR, AFFINE_SCALE, (2, 5), tuple(), (1, 1), (2, 5)),
      (LINEAR, AFFINE_SCALE, (5,), (7,), (1,), (5,)),
      (LINEAR, AFFINE_SCALE, (7,), (2, 5), (1,), (7,)),
      (LINEAR, AFFINE_SCALE, (2, 5), (7,), (1, 1), (2, 5)),
      (LINEAR, AFFINE_SCALE, (3, 1, 5), (2, 7), (1, 1, 1), (3, 1, 5)),
      (LINEAR, AFFINE_SCALE, (2, 7), (3, 1, 5), (1, 1), (2, 7)),
  )
  def test_projection_channel_shape(
      self,
      projection,
      combination,
      x_channel_shape,
      c_channel_shape,
      projection_channel_shape,
      expected_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 16
    x = test_utils.random_sequence(
        batch_size, time, *x_channel_shape, low_length=8
    )
    c = test_utils.random_sequence(
        batch_size, time, *c_channel_shape, low_length=8
    )
    l = conditioning.Conditioning.Config(
        'test',
        projection,
        combination,
        name='conditioning',
        projection_channel_shape=projection_channel_shape,
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'conditioning')
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        expected_channel_shape,
    )
    self.verify_contract(
        l,
        x,
        training=False,
        pad_constants=True,
        constants=constants,
        atol=1e-5,
    )

    # If either channel shape is scalar, use (1,).
    param_c_shape = c_channel_shape if c_channel_shape else (1,)
    if projection == conditioning.Conditioning.Projection.LINEAR_AFFINE:
      param_x_shape = (2,) + projection_channel_shape
    else:
      param_x_shape = (
          projection_channel_shape if projection_channel_shape else (1,)
      )

    match projection:
      case conditioning.Conditioning.Projection.IDENTITY:
        expected_params = {}
      case (
          conditioning.Conditioning.Projection.LINEAR
          | conditioning.Conditioning.Projection.LINEAR_AFFINE
      ):
        expected_params = {
            'params': {
                'dense': {
                    'kernel': jnp.zeros(param_c_shape + param_x_shape),
                    'bias': jnp.zeros(param_x_shape),
                }
            }
        }
      case _:
        raise NotImplementedError(f'Unsupported projection: {projection}')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables), expected_params
    )

  @parameterized.parameters(
      (IDENTITY, ADD, tuple(), tuple(), tuple()),
      (IDENTITY, ADD, tuple(), (5,), (5,)),
      (IDENTITY, ADD, tuple(), (2, 5), (2, 5)),
      (IDENTITY, ADD, (2,), tuple(), (2,)),
      (IDENTITY, ADD, (2, 5), tuple(), (2, 5)),
      (IDENTITY, ADD, (5,), (5,), (5,)),
      (IDENTITY, ADD, (5,), (2, 5), (2, 5)),
      (IDENTITY, ADD, (2, 5), (5,), (2, 5)),
      (IDENTITY, ADD, (3, 1, 5), (2, 5), (3, 2, 5)),
      (IDENTITY, ADD, (2, 5), (3, 1, 5), (3, 2, 5)),
      (IDENTITY, CONCAT, tuple(), tuple(), (2,)),
      (IDENTITY, CONCAT, tuple(), (5,), (6,)),
      (IDENTITY, CONCAT, tuple(), (2, 5), (2, 6)),
      (IDENTITY, CONCAT, (2,), tuple(), (3,)),
      (IDENTITY, CONCAT, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT, (5,), (7,), (12,)),
      (IDENTITY, CONCAT, (5,), (2, 7), (2, 12)),
      (IDENTITY, CONCAT, (2, 5), (7,), (2, 12)),
      (IDENTITY, CONCAT, (3, 1, 5), (2, 7), (3, 2, 12)),
      (IDENTITY, CONCAT, (2, 5), (3, 1, 7), (3, 2, 12)),
      (IDENTITY, CONCAT_BEFORE, tuple(), tuple(), (2,)),
      (IDENTITY, CONCAT_BEFORE, tuple(), (5,), (6,)),
      (IDENTITY, CONCAT_BEFORE, tuple(), (2, 5), (2, 6)),
      (IDENTITY, CONCAT_BEFORE, (2,), tuple(), (3,)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT_BEFORE, (5,), (7,), (12,)),
      (IDENTITY, CONCAT_BEFORE, (5,), (2, 7), (2, 12)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), (7,), (2, 12)),
      (IDENTITY, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 2, 12)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), (3, 1, 7), (3, 2, 12)),
      (LINEAR, ADD, tuple(), tuple(), tuple()),
      (LINEAR, ADD, tuple(), (5,), tuple()),
      (LINEAR, ADD, tuple(), (2, 5), tuple()),
      (LINEAR, ADD, (2,), tuple(), (2,)),
      (LINEAR, ADD, (2, 5), tuple(), (2, 5)),
      (LINEAR, ADD, (5,), (7,), (5,)),
      (LINEAR, ADD, (7,), (2, 5), (7,)),
      (LINEAR, ADD, (2, 5), (7,), (2, 5)),
      (LINEAR, ADD, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, ADD, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR_AFFINE, AFFINE, tuple(), tuple(), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (5,), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (2, 5), tuple()),
      (LINEAR_AFFINE, AFFINE, (2,), tuple(), (2,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), tuple(), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (5,), (7,), (5,)),
      (LINEAR_AFFINE, AFFINE, (7,), (2, 5), (7,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), (7,), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR_AFFINE, AFFINE, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, CONCAT, tuple(), tuple(), (2,)),
      (LINEAR, CONCAT, tuple(), (5,), (2,)),
      (LINEAR, CONCAT, tuple(), (2, 5), (2,)),
      (LINEAR, CONCAT, (2,), tuple(), (4,)),
      (LINEAR, CONCAT, (2, 5), tuple(), (2, 10)),
      (LINEAR, CONCAT, (5,), (7,), (10,)),
      (LINEAR, CONCAT, (7,), (2, 5), (14,)),
      (LINEAR, CONCAT, (2, 5), (7,), (2, 10)),
      (LINEAR, CONCAT, (3, 1, 5), (2, 7), (3, 1, 10)),
      (LINEAR, CONCAT, (2, 7), (3, 1, 5), (2, 14)),
      (LINEAR, CONCAT_BEFORE, tuple(), tuple(), (2,)),
      (LINEAR, CONCAT_BEFORE, tuple(), (5,), (2,)),
      (LINEAR, CONCAT_BEFORE, tuple(), (2, 5), (2,)),
      (LINEAR, CONCAT_BEFORE, (2,), tuple(), (4,)),
      (LINEAR, CONCAT_BEFORE, (2, 5), tuple(), (2, 10)),
      (LINEAR, CONCAT_BEFORE, (5,), (7,), (10,)),
      (LINEAR, CONCAT_BEFORE, (7,), (2, 5), (14,)),
      (LINEAR, CONCAT_BEFORE, (2, 5), (7,), (2, 10)),
      (LINEAR, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 1, 10)),
      (LINEAR, CONCAT_BEFORE, (2, 7), (3, 1, 5), (2, 14)),
      (LINEAR, AFFINE_SHIFT, tuple(), tuple(), tuple()),
      (LINEAR, AFFINE_SHIFT, tuple(), (5,), tuple()),
      (LINEAR, AFFINE_SHIFT, tuple(), (2, 5), tuple()),
      (LINEAR, AFFINE_SHIFT, (2,), tuple(), (2,)),
      (LINEAR, AFFINE_SHIFT, (2, 5), tuple(), (2, 5)),
      (LINEAR, AFFINE_SHIFT, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SHIFT, (7,), (2, 5), (7,)),
      (LINEAR, AFFINE_SHIFT, (2, 5), (7,), (2, 5)),
      (LINEAR, AFFINE_SHIFT, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, AFFINE_SHIFT, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, AFFINE_SCALE, tuple(), tuple(), tuple()),
      (LINEAR, AFFINE_SCALE, tuple(), (5,), tuple()),
      (LINEAR, AFFINE_SCALE, tuple(), (2, 5), tuple()),
      (LINEAR, AFFINE_SCALE, (2,), tuple(), (2,)),
      (LINEAR, AFFINE_SCALE, (2, 5), tuple(), (2, 5)),
      (LINEAR, AFFINE_SCALE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SCALE, (7,), (2, 5), (7,)),
      (LINEAR, AFFINE_SCALE, (2, 5), (7,), (2, 5)),
      (LINEAR, AFFINE_SCALE, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, AFFINE_SCALE, (2, 7), (3, 1, 5), (2, 7)),
  )
  def test_conditioning_tensor(
      self,
      projection,
      combination,
      x_channel_shape,
      c_channel_shape,
      expected_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 16
    x = test_utils.random_sequence(
        batch_size, time, *x_channel_shape, low_length=8
    )
    c = jnp.asarray(
        np.random.normal(size=(batch_size,) + c_channel_shape).astype(
            np.float32
        )
    )
    l = conditioning.Conditioning.Config(
        'test', projection, combination, name='conditioning'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'conditioning')
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants=constants),
        expected_channel_shape,
    )
    self.verify_contract(
        l, x, training=False, pad_constants=True, constants=constants
    )

    # If either channel shape is scalar, use (1,).
    param_c_shape = c_channel_shape if c_channel_shape else (1,)
    if projection == conditioning.Conditioning.Projection.LINEAR_AFFINE:
      param_x_shape = (2,) + x_channel_shape
    else:
      param_x_shape = x_channel_shape if x_channel_shape else (1,)

    match projection:
      case conditioning.Conditioning.Projection.IDENTITY:
        expected_params = {}
      case (
          conditioning.Conditioning.Projection.LINEAR
          | conditioning.Conditioning.Projection.LINEAR_AFFINE
      ):
        expected_params = {
            'params': {
                'dense': {
                    'kernel': jnp.zeros(param_c_shape + param_x_shape),
                    'bias': jnp.zeros(param_x_shape),
                }
            }
        }
      case _:
        raise NotImplementedError(f'Unsupported projection: {projection}')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables), expected_params
    )

  @parameterized.parameters(
      (IDENTITY, ADD, (5,), (6,)),
      (IDENTITY, ADD, (3, 4, 5), (2, 5)),
      (IDENTITY, CONCAT, (2, 5), (3, 7)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), (3, 7)),
  )
  def test_conditioning_invalid_shapes(
      self, projection, combination, x_channel_shape, c_channel_shape
  ):
    batch_size, time = 2, 16
    x = test_utils.random_sequence(
        batch_size, time, *x_channel_shape, low_length=8
    )
    c = test_utils.random_sequence(
        batch_size, time, *c_channel_shape, low_length=8
    )
    l = conditioning.Conditioning.Config(
        'test', projection, combination, name='conditioning_layer'
    ).make()
    constants = {'test': c}

    l = l.bind({})
    s0 = l.get_initial_state(
        x.shape[0], x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x, constants=constants)
    with self.assertRaises((ValueError, TypeError)):
      l.layer(x, training=False, constants=constants)
    with self.assertRaises((ValueError, TypeError)):
      l.step(x, s0, training=False, constants=constants)

  def test_condition_sequence_add_combination(self):
    # [2, 3, 3]
    x = types.Sequence(
        _float_tensor([
            [[1, 2, 3], [4, 5, 6], [0, 0, 0]],
            [[0, 0, 0], [2, 4, 6], [3, 5, 7]],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 3, 2, 3]
    c = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0], [0, 0, 0]],
                [[-1, -2, -3], [-5, -6, -7]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            [
                [[-4, -3, -2], [-8, -7, -6]],
                [[0, 0, 0], [0, 0, 0]],
                [[-2, -4, -6], [-1, -3, -5]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 3, 2, 3]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0], [0, 0, 0]],
                [[4 - 1, 5 - 2, 6 - 3], [4 - 5, 5 - 6, 6 - 7]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            [
                [[0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0]],
                [[3 - 2, 5 - 4, 7 - 6], [3 - 1, 5 - 3, 7 - 5]],
            ],
        ]),
        jnp.asarray([[False, True, False], [False, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, ADD, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()

    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_condition_tensor_add_combination(self):
    # [2, 3, 3]
    x = types.Sequence(
        _float_tensor([
            [[1, 2, 3], [4, 5, 6], [0, 0, 0]],
            [[0, 0, 0], [2, 4, 6], [3, 5, 7]],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 2, 3]
    c = _float_tensor(
        [[[-1, -2, -3], [-5, -6, -7]], [[-4, -3, -2], [-8, -7, -6]]]
    )

    # [2, 3, 2, 3]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [
                [[1 - 1, 2 - 2, 3 - 3], [1 - 5, 2 - 6, 3 - 7]],
                [[4 - 1, 5 - 2, 6 - 3], [4 - 5, 5 - 6, 6 - 7]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            [
                [[0, 0, 0], [0, 0, 0]],
                [[2 - 4, 4 - 3, 6 - 2], [2 - 8, 4 - 7, 6 - 6]],
                [[3 - 4, 5 - 3, 7 - 2], [3 - 8, 5 - 7, 7 - 6]],
            ],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, ADD, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()

    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_condition_sequence_concat_combination(self):
    # [2, 3, 2, 4]
    x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1], [8, 7, 6, 5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[2, 4, 6, 8], [1, 3, 5, 7]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 3, 2]
    c = types.Sequence(
        _float_tensor([
            [[-1, -2], [-3, -4], [-5, -6]],
            [[-1, -3], [-3, -5], [-7, -9]],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 3, 2, 6]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[1, 2, 3, 4, -3, -4], [5, 6, 7, 8, -3, -4]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            [
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[2, 4, 6, 8, -7, -9], [1, 3, 5, 7, -7, -9]],
            ],
        ]),
        jnp.asarray([[False, True, False], [False, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, CONCAT, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()

    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_condition_sequence_concat_before_combination(self):
    # [2, 3, 2, 4]
    x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1], [8, 7, 6, 5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[2, 4, 6, 8], [1, 3, 5, 7]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 3, 2]
    c = types.Sequence(
        _float_tensor([
            [[-1, -2], [-3, -4], [-5, -6]],
            [[-1, -3], [-3, -5], [-7, -9]],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 3, 2, 6]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[-3, -4, 1, 2, 3, 4], [-3, -4, 5, 6, 7, 8]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            [
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[-7, -9, 2, 4, 6, 8], [-7, -9, 1, 3, 5, 7]],
            ],
        ]),
        jnp.asarray([[False, True, False], [False, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, CONCAT_BEFORE, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()

    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_condition_tensor_concat_combination(self):
    # [2, 3, 2, 4]
    x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1], [8, 7, 6, 5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[2, 4, 6, 8], [1, 3, 5, 7]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 2]
    c = _float_tensor([[-1, -2], [-3, -4]])

    # [2, 3, 2, 6]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[1, 2, 3, 4, -1, -2], [5, 6, 7, 8, -1, -2]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1, -3, -4], [8, 7, 6, 5, -3, -4]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[2, 4, 6, 8, -3, -4], [1, 3, 5, 7, -3, -4]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, CONCAT, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()

    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_condition_tensor_concat_before_combination(self):
    # [2, 3, 2, 4]
    x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1], [8, 7, 6, 5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[2, 4, 6, 8], [1, 3, 5, 7]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 2]
    c = _float_tensor([[-1, -2], [-3, -4]])

    # [2, 3, 2, 6]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[-1, -2, 1, 2, 3, 4], [-1, -2, 5, 6, 7, 8]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            [
                [[-3, -4, 4, 3, 2, 1], [-3, -4, 8, 7, 6, 5]],
                [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[-3, -4, 2, 4, 6, 8], [-3, -4, 1, 3, 5, 7]],
            ],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, CONCAT_BEFORE, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()

    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  @parameterized.parameters(
      (ADD, (5,), (2, 5)),
      (CONCAT, (2,), (2, 7)),
      (CONCAT_BEFORE, (2,), (2, 7)),
  )
  def test_condition_tensor_zero_length_sequence(
      self, combination, c_channel_shape, expected_channel_shape
  ):
    """A tensor condition broadcasts over a physically empty time axis."""
    batch_size = 2
    x = test_utils.random_sequence(batch_size, 4, 2, 5)
    constants = {'test': jnp.ones((batch_size,) + c_channel_shape)}
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, combination, name='conditioning_layer'
    ).make()
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(1234), l, x, constants=constants
    )

    x_empty = x[:, :0]
    y_layer = l.layer(x_empty, training=False, constants=constants)
    state = l.get_initial_state(
        batch_size, x_empty.channel_spec, training=False, constants=constants
    )
    y_step, _ = l.step(x_empty, state, training=False, constants=constants)
    for y in (y_layer, y_step):
      self.assertEqual(y.shape, (batch_size, 0) + expected_channel_shape)
      self.assertEqual(y.mask.shape, (batch_size, 0))

  def test_conditioned_values_add_combination_2d_sequences(self):
    # [2, 3]
    x = types.Sequence(
        _float_tensor([
            [1, 2, 3],
            [4, 5, 6],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 3]
    c = types.Sequence(
        _float_tensor([
            [2, 4, 6],
            [3, 5, 7],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 3]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [0, 2 + 4, 0],
            [0, 0, 6 + 7],
        ]),
        jnp.asarray([[False, True, False], [False, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, ADD, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()
    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_conditioned_values_concat_combination_2d_sequences(self):
    # [2, 3]
    x = types.Sequence(
        _float_tensor([
            [1, 2, 3],
            [4, 5, 6],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 3]
    c = types.Sequence(
        _float_tensor([
            [2, 4, 6],
            [3, 5, 7],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 3, 2]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [[0, 0], [2, 4], [0, 0]],
            [[0, 0], [0, 0], [6, 7]],
        ]),
        jnp.asarray([[False, True, False], [False, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, CONCAT, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()
    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_conditioned_values_concat_before_combination_2d_sequences(self):
    # [2, 3]
    x = types.Sequence(
        _float_tensor([
            [1, 2, 3],
            [4, 5, 6],
        ]),
        jnp.asarray([[False, True, False], [True, False, True]]),
    )

    # [2, 3]
    c = types.Sequence(
        _float_tensor([
            [2, 4, 6],
            [3, 5, 7],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )

    # [2, 3, 2]
    expected_conditioned_x = types.Sequence(
        _float_tensor([
            [[0, 0], [4, 2], [0, 0]],
            [[0, 0], [0, 0], [7, 6]],
        ]),
        jnp.asarray([[False, True, False], [False, False, True]]),
    )

    key = jax.random.PRNGKey(1234)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, CONCAT_BEFORE, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    l = self.init_and_bind_layer(key, l, x, constants=constants)

    conditioned_x = l.layer(
        x, training=False, constants=constants
    ).mask_invalid()
    self.assertSequencesClose(conditioned_x, expected_conditioned_x)

  def test_subclass_custom_constants_key_output_dtype(self):
    class CustomKeyConditioning(conditioning.Conditioning):

      def _get_conditioning_channel_shape(self, constants):
        table_key = f'__{self._conditioning_name}_table__'
        if constants is None or table_key not in constants:
          raise ValueError(f'Missing {table_key}')
        return constants[table_key].channel_shape

    table = test_utils.random_sequence(4, 1, 6, dtype=jnp.float32)
    constants = {'__cleanliness_table__': table}
    input_spec = types.ChannelSpec((4,), jnp.bfloat16)

    identity_layer = CustomKeyConditioning(
        conditioning.Conditioning.Config('cleanliness', IDENTITY, CONCAT)
    ).bind({})
    self.assertEqual(
        identity_layer.get_output_spec(input_spec, constants=constants),
        types.ChannelSpec((10,), jnp.bfloat16),
    )
    self.assertEqual(
        identity_layer.get_output_spec(
            input_spec, constants={'cleanliness': table, **constants}
        ),
        types.ChannelSpec((10,), jnp.float32),
    )

    direct_layer = (
        conditioning.Conditioning.Config('cleanliness', IDENTITY, CONCAT)
        .make()
        .bind({})
    )
    self.assertEqual(direct_layer.get_output_dtype(jnp.bfloat16), jnp.bfloat16)
    self.assertEqual(
        direct_layer.get_output_dtype(jnp.bfloat16, constants=constants),
        jnp.bfloat16,
    )
    self.assertEqual(
        direct_layer.get_output_dtype(
            jnp.bfloat16, constants={'cleanliness': table}
        ),
        jnp.float32,
    )
    with self.assertRaises(ValueError):
      direct_layer.get_output_spec(input_spec, constants=constants)

    linear_layer = CustomKeyConditioning(
        conditioning.Conditioning.Config(
            'cleanliness', LINEAR, ADD, param_dtype=jnp.float32
        )
    ).bind({})
    self.assertEqual(
        linear_layer.get_output_spec(input_spec, constants=constants),
        types.ChannelSpec((4,), jnp.float32),
    )

    bfloat16_layer = CustomKeyConditioning(
        conditioning.Conditioning.Config(
            'cleanliness',
            LINEAR_AFFINE,
            AFFINE,
            param_dtype=jnp.float32,
            compute_dtype=jnp.bfloat16,
        )
    ).bind({})
    self.assertEqual(
        bfloat16_layer.get_output_spec(input_spec, constants=constants),
        types.ChannelSpec((4,), jnp.bfloat16),
    )

  def test_get_output_dtype_validation_and_affine_scale_offset(self):
    invalid_layer = (
        conditioning.Conditioning.Config('test', LINEAR, AFFINE).make().bind({})
    )
    with self.assertRaises(ValueError):
      invalid_layer.get_output_dtype(jnp.float32)

    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 4, 3, dtype=jnp.float32)
    c = test_utils.random_sequence(2, 4, 3, dtype=jnp.float32)
    constants = {'test': c}
    for projection, combination, expected_dtype in (
        (LINEAR_AFFINE, AFFINE, jnp.dtype(jnp.complex64)),
        (LINEAR, AFFINE_SCALE, jnp.dtype(jnp.complex64)),
        (LINEAR, ADD, jnp.dtype(jnp.float32)),
    ):
      l = conditioning.Conditioning.Config(
          'test',
          projection,
          combination,
          affine_scale_offset=1.0 + 0.5j,
      ).make()
      l = self.init_and_bind_layer(key, l, x, constants=constants)
      self.assertEqual(
          l.get_output_dtype(jnp.float32, constants=constants), expected_dtype
      )
      y = l.layer(x, training=False, constants=constants)
      self.assertEqual(y.dtype, expected_dtype)

  @parameterized.product(
      tuple(test_utils.standard_dtype_configs())
      + (
          {
              'param_dtype': jnp.float32,
              'input_dtype': jnp.bfloat16,
              'compute_dtype': None,
          },
      ),
      projection_and_combination=(
          (IDENTITY, ADD),
          (LINEAR, ADD),
          (LINEAR_AFFINE, AFFINE),
      ),
  )
  def test_dtypes(
      self,
      param_dtype,
      input_dtype,
      compute_dtype,
      projection_and_combination,
  ):
    projection, combination = projection_and_combination
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 6, 4, low_length=3, dtype=input_dtype)
    c = test_utils.random_sequence(2, 6, 4, low_length=3, dtype=input_dtype)
    constants = {'test': c}
    l = conditioning.Conditioning.Config(
        'test',
        projection,
        combination,
        param_dtype=param_dtype,
        compute_dtype=compute_dtype,
        name='conditioning',
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    if projection == IDENTITY:
      expected_dtype = jnp.dtype(input_dtype)
    else:
      expected_dtype = jnp.result_type(
          input_dtype,
          compute_dtype
          if compute_dtype is not None
          else jnp.result_type(input_dtype, param_dtype),
      )
    self.assertEqual(
        l.get_output_dtype(input_dtype, constants=constants), expected_dtype
    )
    self.assertEqual(l.get_output_dtype(input_dtype), expected_dtype)
    low_precision_grad = (
        jnp.dtype(param_dtype) != jnp.float32
        or jnp.dtype(input_dtype) != jnp.float32
        or (
            compute_dtype is not None
            and jnp.dtype(compute_dtype) != jnp.float32
        )
    )
    y = self.verify_contract(
        l,
        x,
        training=False,
        pad_constants=True,
        constants=constants,
        atol=1e-2 if expected_dtype != jnp.float32 else 1e-5,
        rtol=1e-2 if expected_dtype != jnp.float32 else 1e-5,
        grad_atol=1e-1 if low_precision_grad else 1e-5,
        grad_rtol=1e-1 if low_precision_grad else 1e-5,
    )
    self.assertEqual(y.dtype, expected_dtype)


class NoiseConditioningTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (IDENTITY, ADD, tuple(), tuple(), tuple()),
      (IDENTITY, ADD, tuple(), (5,), (5,)),
      (IDENTITY, ADD, tuple(), (2, 5), (2, 5)),
      (IDENTITY, ADD, (2,), tuple(), (2,)),
      (IDENTITY, ADD, (2, 5), tuple(), (2, 5)),
      (IDENTITY, ADD, (5,), (5,), (5,)),
      (IDENTITY, ADD, (5,), (2, 5), (2, 5)),
      (IDENTITY, ADD, (2, 5), (5,), (2, 5)),
      (IDENTITY, ADD, (3, 1, 5), (2, 5), (3, 2, 5)),
      (IDENTITY, ADD, (2, 5), (3, 1, 5), (3, 2, 5)),
      (IDENTITY, MUL, (5,), (5,), (5,)),
      (IDENTITY, MUL, (3, 1, 5), (2, 5), (3, 2, 5)),
      (IDENTITY, CONCAT, tuple(), tuple(), (2,)),
      (IDENTITY, CONCAT, tuple(), (5,), (6,)),
      (IDENTITY, CONCAT, tuple(), (2, 5), (2, 6)),
      (IDENTITY, CONCAT, (2,), tuple(), (3,)),
      (IDENTITY, CONCAT, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT, (5,), (7,), (12,)),
      (IDENTITY, CONCAT, (5,), (2, 7), (2, 12)),
      (IDENTITY, CONCAT, (2, 5), (7,), (2, 12)),
      (IDENTITY, CONCAT, (3, 1, 5), (2, 7), (3, 2, 12)),
      (IDENTITY, CONCAT, (2, 5), (3, 1, 7), (3, 2, 12)),
      (IDENTITY, CONCAT_BEFORE, tuple(), tuple(), (2,)),
      (IDENTITY, CONCAT_BEFORE, (5,), (7,), (12,)),
      (IDENTITY, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 2, 12)),
      (LINEAR, ADD, tuple(), tuple(), tuple()),
      (LINEAR, ADD, tuple(), (5,), tuple()),
      (LINEAR, ADD, tuple(), (2, 5), tuple()),
      (LINEAR, ADD, (2,), tuple(), (2,)),
      (LINEAR, ADD, (2, 5), tuple(), (2, 5)),
      (LINEAR, ADD, (5,), (7,), (5,)),
      (LINEAR, ADD, (7,), (2, 5), (7,)),
      (LINEAR, ADD, (2, 5), (7,), (2, 5)),
      (LINEAR, ADD, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, ADD, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, MUL, (5,), (7,), (5,)),
      (LINEAR, MUL, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, AFFINE_SHIFT, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SHIFT, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR, AFFINE_SCALE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SCALE, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR_AFFINE, AFFINE, tuple(), tuple(), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (5,), tuple()),
      (LINEAR_AFFINE, AFFINE, tuple(), (2, 5), tuple()),
      (LINEAR_AFFINE, AFFINE, (2,), tuple(), (2,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), tuple(), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (5,), (7,), (5,)),
      (LINEAR_AFFINE, AFFINE, (7,), (2, 5), (7,)),
      (LINEAR_AFFINE, AFFINE, (2, 5), (7,), (2, 5)),
      (LINEAR_AFFINE, AFFINE, (3, 1, 5), (2, 7), (3, 1, 5)),
      (LINEAR_AFFINE, AFFINE, (2, 7), (3, 1, 5), (2, 7)),
      (LINEAR, CONCAT, tuple(), tuple(), (2,)),
      (LINEAR, CONCAT, tuple(), (5,), (2,)),
      (LINEAR, CONCAT, tuple(), (2, 5), (2,)),
      (LINEAR, CONCAT, (2,), tuple(), (4,)),
      (LINEAR, CONCAT, (2, 5), tuple(), (2, 10)),
      (LINEAR, CONCAT, (5,), (7,), (10,)),
      (LINEAR, CONCAT, (7,), (2, 5), (14,)),
      (LINEAR, CONCAT, (2, 5), (7,), (2, 10)),
      (LINEAR, CONCAT, (3, 1, 5), (2, 7), (3, 1, 10)),
      (LINEAR, CONCAT, (2, 7), (3, 1, 5), (2, 14)),
      (LINEAR, CONCAT_BEFORE, (5,), (7,), (10,)),
      (LINEAR, CONCAT_BEFORE, (3, 1, 5), (2, 7), (3, 1, 10)),
  )
  def test_noise_conditioning(
      self,
      projection,
      combination,
      x_channel_shape,
      noise_channel_shape,
      expected_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 8
    x = test_utils.random_sequence(
        batch_size, time, *x_channel_shape, low_length=4
    )
    # Zero stddev with non-zero mean exercises deterministic non-zero
    # conditioning values across layer-vs-step, padding, and gradient checks.
    noise_sampler = simple.NormalSampler(0.5, 0.0)
    l = conditioning.NoiseConditioning.Config(
        noise_channel_shape,
        noise_sampler,
        projection,
        combination,
        name='noise_conditioning',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'noise_conditioning')
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        expected_channel_shape,
    )
    self.verify_contract(l, x, training=False, atol=1e-5, rtol=1e-5)

    param_c_shape = noise_channel_shape if noise_channel_shape else (1,)
    if projection == LINEAR_AFFINE:
      param_x_shape = (2,) + x_channel_shape
    else:
      param_x_shape = x_channel_shape if x_channel_shape else (1,)

    match projection:
      case conditioning.BaseConditioning.Projection.IDENTITY:
        expected_params = {}
      case (
          conditioning.BaseConditioning.Projection.LINEAR
          | conditioning.BaseConditioning.Projection.LINEAR_AFFINE
      ):
        expected_params = {
            'params': {
                'dense': {
                    'kernel': jnp.zeros(param_c_shape + param_x_shape),
                    'bias': jnp.zeros(param_x_shape),
                }
            }
        }
      case _:
        raise NotImplementedError(f'Unsupported projection: {projection}')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables), expected_params
    )

  def test_noise_conditioning_projection_channel_shape(self):
    config = conditioning.NoiseConditioning.Config(
        noise_channel_shape=[4],
        noise_sampler=simple.NormalSampler(0.0, 1.0),
        projection=LINEAR,
        combination=ADD,
        projection_channel_shape=[6],
    )
    self.assertEqual(config.noise_channel_shape, (4,))
    self.assertEqual(config.projection_channel_shape, (6,))
    self.assertEqual(config.rng_collection, 'dropout')
    self.assertIsInstance(hash(config), int)

    config_none = conditioning.NoiseConditioning.Config(
        noise_channel_shape=[4],
        noise_sampler=simple.NormalSampler(0.0, 1.0),
        projection=IDENTITY,
        combination=ADD,
    )
    self.assertEqual(config_none.noise_channel_shape, (4,))
    self.assertIsNone(config_none.projection_channel_shape)
    self.assertIsInstance(hash(config_none), int)

    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 8, 2, 5, low_length=4)
    l = conditioning.NoiseConditioning.Config(
        [7],
        simple.NormalSampler(0.0, 1.0),
        LINEAR,
        CONCAT,
        projection_channel_shape=[2, 1],
        name='noise_conditioning',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), (2, 6))
    y = l.layer(x, training=False)
    self.assertEqual(y.channel_shape, (2, 6))

  @parameterized.parameters(
      simple.UniformSampler(-1.0, 1.0),
      simple.NormalSampler(0.0, 1.0),
      simple.TruncatedNormalSampler(0.0, 1.0),
  )
  def test_noise_conditioning_stochastic_samplers_and_rng(self, sampler):
    key = jax.random.PRNGKey(1234)
    x = types.Sequence(
        _float_tensor([
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [9.0, 9.0, 9.0]],
            [[7.0, 8.0, 9.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
        ]),
        jnp.asarray([[True, True, False], [False, True, True]]),
    )
    l = conditioning.NoiseConditioning.Config(
        noise_channel_shape=(3,),
        noise_sampler=sampler,
        projection=IDENTITY,
        combination=ADD,
        rng_collection='noise',
        name='noise_conditioning',
    ).make()
    init_key, rng1, rng2 = jax.random.split(key, 3)
    variables = l.init({'params': init_key, 'noise': rng1}, x, training=False)

    y1 = l.bind(variables, rngs={'noise': rng1}).layer(x, training=False)
    y1_repeat = l.bind(variables, rngs={'noise': rng1}).layer(x, training=False)
    y2 = l.bind(variables, rngs={'noise': rng2}).layer(x, training=False)

    # Identical PRNG key produces identical outputs; distinct keys differ.
    self.assertSequencesEqual(y1.mask_invalid(), y1_repeat.mask_invalid())
    self.assertSequencesNotEqual(y1.mask_invalid(), y2.mask_invalid())
    self.assertSequencesNotEqual(y1.mask_invalid(), x.mask_invalid())

    # Invalid timesteps are masked to zero.
    y1_masked = y1.mask_invalid()
    np.testing.assert_array_equal(y1_masked.values[0, 2], np.zeros((3,)))
    np.testing.assert_array_equal(y1_masked.values[1, 0], np.zeros((3,)))

    # Zero-length sequence preserves shape and mask cleanly.
    x_empty = x[:, :0]
    y_empty = l.bind(variables, rngs={'noise': rng1}).layer(
        x_empty, training=False
    )
    self.assertEqual(y_empty.shape, (2, 0, 3))
    self.assertEqual(y_empty.mask.shape, (2, 0))

    # Step tracks per-batch PRNG key data in state and evolves it on each step.
    s0 = jnp.asarray(
        l.bind(variables, rngs={'noise': rng1}).get_initial_state(
            x.shape[0], x.channel_spec, training=False
        )
    )
    self.assertEqual(s0.shape, (2, 2))
    self.assertEqual(s0.dtype, jnp.uint32)
    # No rngs bound when calling step: state alone drives stochastic sampling.
    y_step, s1 = l.bind(variables).step(x[:, :1], s0, training=False)
    s1 = jnp.asarray(s1)
    self.assertEqual(s1.shape, (2, 2))
    self.assertEqual(s1.dtype, jnp.uint32)
    self.assertNotAllEqual(s0, s1)
    self.assertEqual(y_step.shape, (2, 1, 3))
    np.testing.assert_array_equal(y_step.mask, x.mask[:, :1])

  @parameterized.product(
      sampler=[
          simple.UniformSampler(-1.0, 1.0),
          simple.NormalSampler(0.0, 1.0),
          simple.TruncatedNormalSampler(0.0, 1.0),
      ],
      rng_collection=['dropout', 'noise'],
      step_size=[1, 3],
      use_typed_key=[False, True],
  )
  def test_noise_conditioning_step_varies_across_steps_and_batch(
      self, sampler, rng_collection, step_size, use_typed_key
  ):
    base_key = jax.random.key(42) if use_typed_key else jax.random.PRNGKey(42)
    init_key, state_key = jax.random.split(base_key)
    batch_size, channels = 3, 4
    # Constant input across all batch items and timesteps so any variation in
    # outputs comes strictly from the sampled conditioning noise.
    x_step = types.Sequence.from_values(
        jnp.ones((batch_size, step_size, channels), dtype=jnp.float32)
    )
    l = conditioning.NoiseConditioning.Config(
        noise_channel_shape=(channels,),
        noise_sampler=sampler,
        projection=IDENTITY,
        combination=ADD,
        rng_collection=rng_collection,
        name='noise_conditioning',
    ).make()
    variables = l.init(
        {'params': init_key, rng_collection: state_key},
        x_step,
        training=False,
    )
    s0 = jnp.asarray(
        l.bind(variables, rngs={rng_collection: state_key}).get_initial_state(
            batch_size, x_step.channel_spec, training=False
        )
    )
    self.assertEqual(s0.shape, (batch_size, 2))
    self.assertEqual(s0.dtype, jnp.uint32)
    # Initial per-example PRNG keys are distinct across batch elements.
    self.assertNotAllEqual(s0[0], s0[1])
    self.assertNotAllEqual(s0[1], s0[2])
    self.assertNotAllEqual(s0[0], s0[2])

    @jax.jit
    def jit_step(variables, sequence, state):
      # Deliberately bind no rngs to verify step relies solely on state.
      y, next_state = l.bind(variables).step(sequence, state, training=False)
      return y.mask_invalid(), jnp.asarray(next_state)

    y0, s1 = jit_step(variables, x_step, s0)
    y1, s2 = jit_step(variables, x_step, s1)
    y2, s3 = jit_step(variables, x_step, s2)

    # State advances on every step.
    self.assertNotAllEqual(s0, s1)
    self.assertNotAllEqual(s1, s2)
    self.assertNotAllEqual(s2, s3)
    self.assertNotAllEqual(s0, s2)

    # Noise varies across consecutive steps.
    self.assertSequencesNotEqual(y0, y1)
    self.assertSequencesNotEqual(y1, y2)
    self.assertSequencesNotEqual(y0, y2)

    # Noise varies across batch elements within the same step.
    self.assertSequencesNotEqual(y0[0:1], y0[1:2])
    self.assertSequencesNotEqual(y0[1:2], y0[2:3])
    self.assertSequencesNotEqual(y0[0:1], y0[2:3])

    # Within a multi-frame step, noise also varies across frames.
    if step_size > 1:
      self.assertSequencesNotEqual(y0[:, 0:1], y0[:, 1:2])
      self.assertSequencesNotEqual(y0[:, 1:2], y0[:, 2:3])
      self.assertSequencesNotEqual(y0[:, 0:1], y0[:, 2:3])

    # Physical zero-length step is a no-op on state and preserves future steps.
    x_empty = x_step[:, :0]
    y_empty, s1_after_empty = l.bind(variables).step(
        x_empty, s1, training=False
    )
    self.assertEqual(y_empty.shape, (batch_size, 0, channels))
    self.assertAllEqual(s1_after_empty, s1)
    y1_after_empty, s2_after_empty = jit_step(
        variables, x_step, jnp.asarray(s1_after_empty)
    )
    self.assertSequencesEqual(y1_after_empty, y1)
    self.assertAllEqual(s2_after_empty, s2)

    # Re-running from the same initial state is bit-exact deterministic.
    y0_again, s1_again = jit_step(variables, x_step, s0)
    self.assertSequencesEqual(y0, y0_again)
    self.assertAllEqual(s1, s1_again)

    # step_by_step_static and step_by_step_dynamic match and vary across steps
    # using state alone without binding any RNG collections on step.
    x_full = types.Sequence.from_values(
        jnp.ones((batch_size, step_size * 3, channels), dtype=jnp.float32)
    )
    bound_no_rng = l.bind(variables)
    y_static, s_static, _ = utils.step_by_step_static(
        bound_no_rng,
        x_full,
        training=False,
        initial_state=s0,
        blocks_per_step=step_size,
    )
    y_dynamic, s_dynamic, _ = utils.step_by_step_dynamic(
        bound_no_rng,
        x_full,
        training=False,
        initial_state=s0,
        blocks_per_step=step_size,
    )
    self.assertSequencesClose(y_static, y_dynamic, atol=1e-6, rtol=1e-6)
    self.assertAllEqual(s_static, s_dynamic)
    self.assertAllEqual(s_static, s3)
    expected_y = types.Sequence.concatenate_sequences([y0, y1, y2])
    self.assertSequencesClose(y_static, expected_y, atol=1e-6, rtol=1e-6)

  def test_noise_conditioning_step_continuous_batching_and_contract(self):
    key = jax.random.key(2026)
    init_key, state1_key, state2_key = jax.random.split(key, 3)
    batch_size, time, input_channels, noise_channels = 3, 8, 4, 5
    x1 = test_utils.random_sequence(
        batch_size, time, input_channels, low_length=4, high_length=time + 1
    )
    x2 = test_utils.random_sequence(
        batch_size, time, input_channels, low_length=4, high_length=time + 1
    )
    l = conditioning.NoiseConditioning.Config(
        noise_channel_shape=(noise_channels,),
        noise_sampler=simple.NormalSampler(0.0, 1.0),
        projection=LINEAR_AFFINE,
        combination=AFFINE,
        rng_collection='noise',
        name='noise_conditioning',
    ).make()
    variables = l.init(
        {'params': init_key, 'noise': state1_key}, x1, training=False
    )

    initial_state1 = jnp.asarray(
        l.bind(variables, rngs={'noise': state1_key}).get_initial_state(
            batch_size, x1.channel_spec, training=False
        )
    )
    initial_state2 = jnp.asarray(
        l.bind(variables, rngs={'noise': state2_key}).get_initial_state(
            batch_size, x2.channel_spec, training=False
        )
    )

    @jax.jit
    def run_dynamic(variables, sequence, state):
      bound = l.bind(variables)
      y, next_state, _ = utils.step_by_step_dynamic(
          bound, sequence, training=False, initial_state=state, with_emits=False
      )
      return y.mask_invalid(), jnp.asarray(next_state)

    # 1. Per-item stepping matches batched stepping bit-for-bit.
    y1_batched, final_state1 = run_dynamic(variables, x1, initial_state1)
    y_items = []
    state_items = []
    for i in range(batch_size):
      y_i, state_i = run_dynamic(
          variables, x1[i : i + 1], initial_state1[i : i + 1]
      )
      y_items.append(y_i)
      state_items.append(state_i)
    y_from_items = types.Sequence(
        jnp.concatenate([y_i.values for y_i in y_items], axis=0),
        jnp.concatenate([y_i.mask for y_i in y_items], axis=0),
    )
    state_from_items = jnp.concatenate(state_items, axis=0)
    self.assertSequencesClose(y1_batched, y_from_items, atol=1e-6, rtol=1e-6)
    self.assertAllEqual(final_state1, state_from_items)

    # 2. Garbage-padded batching invariance in step mode with non-zero noise.
    x1_garbage = test_utils.pad_batch_axis_with_garbage(x1)
    initial_state1_garbage = jnp.pad(
        initial_state1, [(1, 1), (0, 0)], constant_values=jnp.uint32(0xFFFFFFFF)
    )
    y1_garbage, final_state1_garbage = run_dynamic(
        variables, x1_garbage, initial_state1_garbage
    )
    self.assertSequencesClose(
        y1_batched,
        test_utils.strip_batch_axis_of_garbage(y1_garbage),
        atol=1e-6,
        rtol=1e-6,
    )
    self.assertAllEqual(
        final_state1,
        test_utils.strip_batch_axis_of_garbage(final_state1_garbage),
    )

    # 3. Continuous batching: step x1 partially, stitch x2 into the batch, and
    # verify both trajectories match running x1 and x2 independently.
    y2_batched, _ = run_dynamic(variables, x2, initial_state2)
    split_point = 3
    y1_part1, state1_part1 = run_dynamic(
        variables, x1[:, :split_point], initial_state1
    )
    x1_rest = x1[:, split_point:].pad_time(0, split_point, valid=False)
    x_stitched = types.Sequence(
        jnp.concatenate([x1_rest.values, x2.values], axis=0),
        jnp.concatenate([x1_rest.mask, x2.mask], axis=0),
    )
    state_stitched = jnp.concatenate([state1_part1, initial_state2], axis=0)
    y_stitched, _ = run_dynamic(variables, x_stitched, state_stitched)
    y1_continuous = types.Sequence.concatenate_sequences(
        [y1_part1, y_stitched[:batch_size]]
    )[:, :-split_point]
    y2_continuous = y_stitched[batch_size:]
    self.assertSequencesClose(y1_batched, y1_continuous, atol=1e-6, rtol=1e-6)
    self.assertSequencesClose(y2_batched, y2_continuous, atol=1e-6, rtol=1e-6)

    # 4. Step padding invariance with non-zero noise and NaN invalid frames.
    x1_padded = x1.pad_time(0, 4, valid=False).mask_invalid(jnp.nan)
    y1_padded, _ = run_dynamic(variables, x1_padded, initial_state1)
    self.assertSequencesClose(y1_batched, y1_padded, atol=1e-6, rtol=1e-6)

    # 5. Step gradients with non-zero stochastic noise match between static and
    # dynamic stepping and do not leak through invalid timesteps.
    def loss_static(variables, x_values):
      x_sequence = types.Sequence(x_values, x1.mask)
      y, _, _ = utils.step_by_step_static(
          l.bind(variables),
          x_sequence,
          training=True,
          initial_state=initial_state1,
          with_emits=False,
      )
      return jnp.sum(y.mask_invalid().values)

    def loss_dynamic(variables, x_values):
      x_sequence = types.Sequence(x_values, x1.mask)
      y, _, _ = utils.step_by_step_dynamic(
          l.bind(variables),
          x_sequence,
          training=True,
          initial_state=initial_state1,
          with_emits=False,
      )
      return jnp.sum(y.mask_invalid().values)

    value_static, (param_grad_static, x_grad_static) = jax.value_and_grad(
        loss_static, argnums=(0, 1)
    )(variables, x1.values)
    value_dynamic, (param_grad_dynamic, x_grad_dynamic) = jax.value_and_grad(
        loss_dynamic, argnums=(0, 1)
    )(variables, x1.values)
    self.assertAllClose(value_static, value_dynamic, atol=1e-5, rtol=1e-5)
    chex.assert_trees_all_close(
        param_grad_static, param_grad_dynamic, atol=1e-5, rtol=1e-5
    )
    self.assertAllClose(x_grad_static, x_grad_dynamic, atol=1e-5, rtol=1e-5)
    self.assertTrue(bool(jnp.all(jnp.isfinite(x_grad_static))))
    # Invalid input timesteps must receive zero gradient.
    self.assertAllEqual(
        types.Sequence(x_grad_static, x1.mask).mask_invalid().values,
        x_grad_static,
    )

  def test_noise_conditioning_in_repeat_combinator(self):
    key = jax.random.key(99)
    init_key, state_key = jax.random.split(key)
    batch_size, channels, num_repeats = 2, 4, 3
    x_step = types.Sequence.from_values(
        jnp.ones((batch_size, 1, channels), dtype=jnp.float32)
    )
    repeated = combinators.Repeat.Config(
        conditioning.NoiseConditioning.Config(
            noise_channel_shape=(channels,),
            noise_sampler=simple.NormalSampler(0.0, 1.0),
            projection=LINEAR,
            combination=ADD,
            rng_collection='noise',
        ),
        num_repeats=num_repeats,
    ).make()
    variables = repeated.init(
        {'params': init_key, 'noise': state_key}, x_step, training=False
    )
    s0 = jnp.asarray(
        repeated.bind(variables, rngs={'noise': state_key}).get_initial_state(
            batch_size, x_step.channel_spec, training=False
        )
    )
    self.assertEqual(s0.shape, (batch_size, num_repeats, 2))
    self.assertEqual(s0.dtype, jnp.uint32)
    # Each repeat layer gets a distinct initial PRNG key.
    self.assertNotAllEqual(s0[:, 0, :], s0[:, 1, :])
    self.assertNotAllEqual(s0[:, 1, :], s0[:, 2, :])

    y0, s1 = repeated.bind(variables).step(x_step, s0, training=False)
    y1, s2 = repeated.bind(variables).step(x_step, s1, training=False)
    self.assertSequencesNotEqual(y0.mask_invalid(), y1.mask_invalid())
    self.assertNotAllEqual(s0, s1)
    self.assertNotAllEqual(s1, s2)

  @parameterized.product(
      input_dtype=[jnp.float32, jnp.bfloat16],
      compute_dtype=[None, jnp.float32, jnp.bfloat16],
      projection_and_combination=[
          (IDENTITY, ADD),
          (LINEAR, ADD),
          (LINEAR_AFFINE, AFFINE),
      ],
  )
  def test_noise_conditioning_dtypes(
      self, input_dtype, compute_dtype, projection_and_combination
  ):
    projection, combination = projection_and_combination
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 6, 4, dtype=input_dtype, low_length=3)
    l = conditioning.NoiseConditioning.Config(
        noise_channel_shape=(4,),
        noise_sampler=simple.NormalSampler(0.25, 0.0),
        projection=projection,
        combination=combination,
        compute_dtype=compute_dtype,
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    expected_dtype = l.get_output_dtype(input_dtype)
    tolerance = 3e-2 if jnp.bfloat16 in (input_dtype, compute_dtype) else 1e-5
    y = self.verify_contract(
        l,
        x,
        training=False,
        rtol=tolerance,
        atol=tolerance,
        grad_rtol=tolerance,
        grad_atol=tolerance,
    )
    self.assertEqual(y.dtype, expected_dtype)

  def test_noise_conditioning_invalid_configs_and_shapes(self):
    sampler = simple.NormalSampler(0.0, 1.0)
    with self.assertRaises(ValueError):
      conditioning.NoiseConditioning.Config((0,), sampler, IDENTITY, ADD)
    with self.assertRaises(ValueError):
      conditioning.NoiseConditioning.Config((-3,), sampler, IDENTITY, ADD)

    x = test_utils.random_sequence(2, 4, 5)
    for projection, combination in (
        (LINEAR, AFFINE),
        (LINEAR_AFFINE, ADD),
        (IDENTITY, AFFINE_SHIFT),
        (IDENTITY, AFFINE_SCALE),
    ):
      l = conditioning.NoiseConditioning.Config(
          (5,), sampler, projection, combination
      ).make()
      with self.assertRaises(ValueError):
        l.get_output_shape_for_sequence(x)

    bad_broadcast_layer = conditioning.NoiseConditioning.Config(
        (6,), sampler, IDENTITY, ADD
    ).make()
    with self.assertRaises(ValueError):
      bad_broadcast_layer.get_output_shape_for_sequence(x)

    valid_layer = (
        conditioning.NoiseConditioning.Config((5,), sampler, IDENTITY, ADD)
        .make()
        .bind({})
    )
    for bad_state in (
        (),
        jnp.zeros((2,), dtype=jnp.uint32),
        jnp.zeros((3, 2), dtype=jnp.uint32),
    ):
      with self.assertRaises(ValueError):
        valid_layer.step(x[:, :1], bad_state, training=False)


if __name__ == '__main__':
  test_utils.main()
