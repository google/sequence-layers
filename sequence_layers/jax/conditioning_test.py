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
from sequence_layers.jax import conditioning
from sequence_layers.jax import test_utils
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


if __name__ == '__main__':
  test_utils.main()
