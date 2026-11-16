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
"""Simple tests."""

import dataclasses
import functools
import itertools
import math
from unittest import mock

from absl import logging
from absl.testing import parameterized
import chex
import einops
import flax
import flax.linen as nn
import jax
import jax._src.ad_checkpoint
import jax.experimental.mesh_utils  # Required for OSS.
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import dense
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types


class ScaleTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 5, 9),))
  def test_basic(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Scale.Config(scale=2.0, name='scale').make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'scale')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(lambda v: v * 2.0)
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 9, 5),))
  def test_ndarray(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Scale.Config(
        scale=np.arange(5, dtype=np.float32), name='scale'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'scale')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(lambda v: v * np.arange(5, dtype=np.float32))
    self.assertSequencesEqual(y, y_expected)

  def test_broadcast(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Scale.Config(scale=np.ones((5, 9))).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 9))

  def test_too_many_dims(self):
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Scale.Config(scale=np.ones((5, 5, 5))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = test_utils.random_sequence(2, 3, 5, 9)
    l = simple.Scale.Config(scale=np.ones((5,))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class AddTest(test_utils.SequenceLayerTest):

  @parameterized.parameters((((2, 13, 5)),), (((2, 13, 5, 9)),))
  def test_add(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Add.Config(-2.0, name='add').make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'add')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(lambda v: v - 2.0).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 9, 5),))
  def test_ndarray(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Add.Config(
        shift=np.arange(5, dtype=np.float32), name='add'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'add')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(
        lambda v: v + np.arange(5, dtype=np.float32)
    ).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  def test_broadcast(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Add.Config(shift=np.ones((5, 9))).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 9))

  def test_too_many_dims(self):
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Add.Config(shift=np.ones((5, 5, 5))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = test_utils.random_sequence(2, 3, 5, 9)
    l = simple.Add.Config(shift=np.ones((5,))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class MinimumTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 5, 9),))
  def test_basic(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Minimum.Config(minimum=0.0, name='minimum').make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'minimum')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(lambda v: jnp.minimum(v, 0.0)).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 9, 5),))
  def test_ndarray(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Minimum.Config(
        minimum=np.arange(5, dtype=np.float32), name='minimum'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'minimum')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(
        lambda v: jnp.minimum(v, np.arange(5, dtype=np.float32))
    ).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  def test_broadcast(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Minimum.Config(minimum=np.ones((5, 9))).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 9))

  def test_too_many_dims(self):
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Minimum.Config(minimum=np.ones((5, 5, 5))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = test_utils.random_sequence(2, 3, 5, 9)
    l = simple.Minimum.Config(minimum=np.ones((5,))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class MaximumTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 5, 9),))
  def test_basic(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Maximum.Config(maximum=0.0, name='maximum').make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'maximum')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(lambda v: jnp.maximum(v, 0.0)).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 9, 5),))
  def test_ndarray(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Maximum.Config(
        maximum=np.arange(5, dtype=np.float32), name='maximum'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'maximum')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(
        lambda v: jnp.maximum(v, np.arange(5, dtype=np.float32))
    ).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  def test_broadcast(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Maximum.Config(maximum=np.ones((5, 9))).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 9))

  def test_too_many_dims(self):
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Maximum.Config(maximum=np.ones((5, 5, 5))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = test_utils.random_sequence(2, 3, 5, 9)
    l = simple.Maximum.Config(maximum=np.ones((5,))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class ModTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 5, 9),))
  def test_basic(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Mod.Config(divisor=5, name='mod').make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'mod')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(lambda v: jnp.mod(v, 5)).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 9, 5),))
  def test_ndarray(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Mod.Config(
        divisor=np.arange(1, 6, dtype=np.float32), name='mod'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'mod')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    y_expected = x.apply_values(
        lambda v: jnp.mod(v, np.arange(1, 6, dtype=np.float32))
    ).mask_invalid()
    self.assertSequencesEqual(y, y_expected)

  def test_broadcast(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Mod.Config(divisor=np.ones((5, 9))).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 9))

  def test_too_many_dims(self):
    x = test_utils.random_sequence(2, 3, 5, 1)
    l = simple.Mod.Config(divisor=np.ones((5, 5, 5))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = test_utils.random_sequence(2, 3, 5, 9)
    l = simple.Mod.Config(divisor=np.ones((5,))).make().bind({})
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class GatedUnitTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      itertools.product(
          (
              simple.GatedUnit.Config(None, None),  # Bilinear
              simple.GatedUnit.Config(None, jax.nn.swish),  # SwiGLU
              simple.GatedUnit.Config(None, jax.nn.gelu),  # GeGLU
              simple.GatedUnit.Config(lambda x: x, None),  # Bilinear
              simple.GatedUnit.Config(jax.nn.swish, jax.nn.tanh),
              simple.GatedUnit.Config(None, None, interleave=True),
              simple.GatedUnit.Config(None, jax.nn.swish, interleave=True),
              simple.GatedUnit.Config(
                  jax.nn.swish, jax.nn.tanh, interleave=True
              ),
              simple.GatedTanhUnit.Config(),
              simple.GatedTanhUnit.Config(in_at_least_fp32=True),
              simple.GatedLinearUnit.Config(),
              simple.GatedLinearUnit.Config(in_at_least_fp32=True),
          ),
          ((2, 13, 6), (2, 13, 5, 10)),
      )
  )  # pyformat: disable
  def test_gated_activation(self, layer_config, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = layer_config.make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(
        l.get_output_shape_for_sequence(x), shape[2:-1] + (shape[-1] // 2,)
    )
    self.verify_contract(l, x, training=True)
    self.assertEmpty(l.variables)

  @parameterized.product(
      shape=((2, 7, 6), (2, 7, 3, 8)),
      dtype=(jnp.float32, jnp.bfloat16),
      activations=(
          (None, None),
          (None, jax.nn.silu),
          (jax.nn.gelu, jax.nn.tanh),
      ),
  )
  def test_interleave_matches_channel_permutation(
      self, shape, dtype, activations
  ):
    feature_activation, gate_activation = activations
    key_w = jax.random.PRNGKey(42)
    in_dim = 5
    hidden_dim = shape[-1] // 2
    x_base = test_utils.random_sequence(
        *shape[:-1], in_dim, dtype=dtype, random_mask=True
    )
    kernel_fg = jax.random.normal(key_w, (in_dim, hidden_dim, 2), dtype=dtype)
    kernel_interleaved = kernel_fg.reshape(in_dim, 2 * hidden_dim)
    kernel_contiguous = jnp.concatenate(
        [kernel_fg[..., 0], kernel_fg[..., 1]], axis=-1
    )

    interleaved_layer = (
        simple.GatedUnit.Config(
            feature_activation=feature_activation,
            gate_activation=gate_activation,
            interleave=True,
        )
        .make()
        .bind({})
    )
    contiguous_layer = (
        simple.GatedUnit.Config(
            feature_activation=feature_activation,
            gate_activation=gate_activation,
            interleave=False,
        )
        .make()
        .bind({})
    )

    def run_fn(layer, kernel, x_vals):
      proj = types.Sequence(
          jnp.einsum('...i,io->...o', x_vals, kernel), x_base.mask
      )
      y = layer.layer(proj, training=False)
      return jnp.sum(y.mask_invalid().values.astype(jnp.float32)), y

    (loss_int, y_int), (grad_w_int, grad_x_int) = jax.value_and_grad(
        functools.partial(run_fn, interleaved_layer),
        argnums=(0, 1),
        has_aux=True,
    )(kernel_interleaved, x_base.values)
    (loss_cont, y_cont), (grad_w_cont, grad_x_cont) = jax.value_and_grad(
        functools.partial(run_fn, contiguous_layer),
        argnums=(0, 1),
        has_aux=True,
    )(kernel_contiguous, x_base.values)

    tol = 1e-2 if dtype == jnp.bfloat16 else 1e-6
    np.testing.assert_allclose(loss_int, loss_cont, rtol=tol, atol=tol)
    self.assertSequencesClose(y_int, y_cont, rtol=tol, atol=tol)
    np.testing.assert_allclose(grad_x_int, grad_x_cont, rtol=tol, atol=tol)

    grad_f, grad_g = jnp.split(grad_w_cont, 2, axis=-1)
    expected_grad_w_int = jnp.stack([grad_f, grad_g], axis=-1).reshape(
        in_dim, 2 * hidden_dim
    )
    np.testing.assert_allclose(
        grad_w_int, expected_grad_w_int, rtol=tol, atol=tol
    )

  @parameterized.parameters(False, True)
  def test_invalid_input_shapes(self, interleave):
    layer = (
        simple.GatedUnit.Config(None, jax.nn.silu, interleave=interleave)
        .make()
        .bind({})
    )
    for bad_shape in ((2, 5), (2, 5, 3), (2, 5, 4, 7)):
      x = test_utils.random_sequence(*bad_shape)
      with self.assertRaises(ValueError):
        layer.get_output_shape_for_sequence(x)
      with self.assertRaises(ValueError):
        layer.layer(x, training=False)


class DropoutTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      jnp.float32, jnp.bfloat16, jnp.int32, jnp.int8, jnp.bool
  )
  def test_basic(self, dtype):
    key = jax.random.PRNGKey(1234)
    l = simple.Dropout.Config(
        rate=0.1, rng_collection='foo', name='dropout'
    ).make()
    x = test_utils.random_sequence(2, 13, 5, dtype=dtype, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)
    test_receptive_field = jnp.issubdtype(dtype, jnp.inexact)
    y = self.verify_contract(
        l, x, training=False, test_receptive_field=test_receptive_field
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dropout')
    self.assertEqual(l.get_output_dtype(x.dtype), dtype)
    self.assertEqual(y.dtype, dtype)
    self.assertSequencesEqual(y, x)
    y = l.apply({}, x, training=True, rngs={'foo': jax.random.key(1)})
    self.assertEqual(y.dtype, dtype)
    self.assertSequencesNotEqual(y, x)

  def test_rate_zero(self):
    l = simple.Dropout.Config(
        rate=0.0, rng_collection='foo', name='dropout'
    ).make()
    x = test_utils.random_sequence(2, 13, 5, random_mask=True)
    y = l.bind({}, rngs={'foo': jax.random.key(1)}).layer(x, training=True)
    self.assertSequencesEqual(y, x)

  def test_rate_one(self):
    l = simple.Dropout.Config(
        rate=1.0, rng_collection='foo', name='dropout'
    ).make()
    x = test_utils.random_sequence(2, 13, 5, random_mask=True)
    y = l.bind({}, rngs={'foo': jax.random.key(1)}).layer(x, training=True)
    self.assertAllEqual(y.values, jnp.zeros_like(x.values))

  def test_broadcast_dims(self):
    l = simple.Dropout.Config(
        rate=0.5, broadcast_dims=(0,), rng_collection='foo', name='dropout'
    ).make()
    x = types.Sequence(jnp.ones((2, 13, 5)), jnp.ones((2, 13), dtype=jnp.bool_))
    y = l.bind({}, rngs={'foo': jax.random.key(1)}).layer(x, training=True)

    # Variance should be zero if same dropout mask is applied to all batch
    # items.
    chex.assert_trees_all_equal(
        jnp.var(y.values, axis=0), jnp.zeros_like(y.values[0])
    )

  def test_integer_input(self):
    l = simple.Dropout.Config(
        rate=0.5, broadcast_dims=(0,), rng_collection='foo', name='dropout'
    ).make()
    x = types.Sequence.from_values(jnp.ones((2, 13, 5), jnp.int32))
    y = l.bind({}, rngs={'foo': jax.random.key(1)}).layer(x, training=True)
    self.assertTrue(jnp.all(jnp.logical_or(y.values == 1, y.values == 0)))


class AddNoiseTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      itertools.product(
          ((2, 3),
           (2, 3, 5),
           (2, 3, 5, 9)),
          (simple.UniformSampler(-1.0, 1.0),
           simple.NormalSampler(0.0, 1.0),
           simple.TruncatedNormalSampler(0.0, 1.0))))  # pyformat: disable
  def test_noise(self, shape, sampler):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.AddNoise.Config(
        sampler, training_only=True, rng_collection='foo', name='noise'
    ).make()
    # Pass RNGs to init_and_bind_layer for a stateful layer if needed,
    # but AddNoise is stateless so it's not strictly necessary here.
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'noise')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check that noise is not applied when training=False.
    y = l.apply({}, x, training=False)
    self.assertSequencesEqual(y, x)

    # Check that noise is applied when training=True.
    rng = jax.random.PRNGKey(5678)
    y = l.apply({}, x, training=True, rngs={l.config.rng_collection: rng})
    self.assertSequencesNotEqual(y, x)

    # Check that the noise is deterministic with the same key.
    y2 = l.apply({}, x, training=True, rngs={l.config.rng_collection: rng})
    self.assertSequencesEqual(y, y2)

  def test_noise_training_only(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    # Sampler with zero stddev will add mean.
    sampler = simple.NormalSampler(1.0, 0.0)
    l = simple.AddNoise.Config(sampler, training_only=True, name='noise').make()
    self.assertEqual(l.config.rng_collection, 'dropout')
    l = self.init_and_bind_layer(key, l, x)

    # Noise should be applied when training=True using the 'dropout' RNG stream.
    with self.assertRaisesRegex(flax.errors.InvalidRngError, 'dropout'):
      l.bind({}).layer(x, training=True)
    y = l.bind({}, rngs={'dropout': key}).layer(x, training=True)
    y_expected = x.apply_values(lambda v: v + 1.0).mask_invalid()
    self.assertSequencesClose(y, y_expected)

    # Verify 'dropout' is used rather than 'params' when both are provided.
    stochastic = simple.AddNoise.Config(
        simple.NormalSampler(0.0, 1.0), training_only=True
    ).make()
    y_p1 = stochastic.bind(
        {}, rngs={'params': jax.random.PRNGKey(1), 'dropout': key}
    ).layer(x, training=True)
    y_p2 = stochastic.bind(
        {}, rngs={'params': jax.random.PRNGKey(2), 'dropout': key}
    ).layer(x, training=True)
    self.assertSequencesEqual(y_p1, y_p2)

    # Noise should not be applied when training=False.
    y = l.bind({}).layer(x, training=False)
    self.assertSequencesEqual(y, x)

  def test_noise_always(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    # Sampler with zero stddev will add mean.
    sampler = simple.NormalSampler(1.0, 0.0)
    l = simple.AddNoise.Config(
        sampler, training_only=False, name='noise'
    ).make()
    self.assertEqual(l.config.rng_collection, 'dropout')
    variables = l.init({'params': key, 'dropout': key}, x, training=False)
    self.assertEmpty(variables)

    y_expected = x.apply_values(lambda v: v + 1.0).mask_invalid()

    # Noise should be applied when training=True.
    y = l.bind(variables, rngs={'dropout': key}).layer(x, training=True)
    self.assertSequencesClose(y, y_expected)

    # Noise should also be applied when training=False.
    y = l.bind(variables, rngs={'dropout': key}).layer(x, training=False)
    self.assertSequencesClose(y, y_expected)

  @parameterized.parameters(
      (simple.UniformSampler(-1.0, 1.0), 'dropout', 1, False, False, False),
      (simple.NormalSampler(0.0, 1.0), 'noise', 1, True, False, False),
      (simple.NormalSampler(0.0, 1.0), 'dropout', 3, False, True, True),
      (
          simple.TruncatedNormalSampler(0.0, 1.0),
          'noise',
          3,
          True,
          False,
          False,
      ),
  )
  def test_noise_step_varies_across_steps_and_batch(
      self,
      sampler,
      rng_collection,
      step_size,
      use_typed_key,
      training_only,
      training,
  ):
    base_key = jax.random.key(42) if use_typed_key else jax.random.PRNGKey(42)
    init_key, state_key = jax.random.split(base_key)
    batch_size, channels = 3, 4
    # Constant input across all batch items and timesteps so any variation in
    # outputs comes strictly from the sampled noise.
    x_step = types.Sequence.from_values(
        jnp.ones((batch_size, step_size, channels), dtype=jnp.float32)
    )
    l = simple.AddNoise.Config(
        sampler=sampler,
        training_only=training_only,
        rng_collection=rng_collection,
        name='noise',
    ).make()
    variables = l.init(
        {'params': init_key, rng_collection: state_key},
        x_step,
        training=training,
    )
    with self.assertRaisesRegex(flax.errors.InvalidRngError, rng_collection):
      l.bind(variables).get_initial_state(
          batch_size, x_step.channel_spec, training=training
      )
    s0 = jnp.asarray(
        l.bind(variables, rngs={rng_collection: state_key}).get_initial_state(
            batch_size, x_step.channel_spec, training=training
        )
    )
    self.assertEqual(s0.shape, (batch_size, 2))
    self.assertEqual(s0.dtype, jnp.uint32)
    # Initial per-example PRNG keys are distinct across batch elements.
    self.assertNotAllEqual(s0[0], s0[1])
    self.assertNotAllEqual(s0[1], s0[2])
    self.assertNotAllEqual(s0[0], s0[2])

    # Shape evaluation works with no RNGs bound.
    y_spec, emit_spec = utils.get_step_with_emits_output_spec(
        l.bind(variables), x_step, s0, training=training
    )
    self.assertEqual(y_spec.shape, x_step.shape)
    self.assertEqual(emit_spec, ())

    @jax.jit
    def jit_step(variables, sequence, state):
      # Deliberately bind no rngs to verify step relies solely on state.
      y, next_state = l.bind(variables).step(sequence, state, training=training)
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
        x_empty, s1, training=training
    )
    self.assertIs(type(y_empty), types.Sequence)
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
        training=training,
        initial_state=s0,
        blocks_per_step=step_size,
    )
    y_dynamic, s_dynamic, _ = utils.step_by_step_dynamic(
        bound_no_rng,
        x_full,
        training=training,
        initial_state=s0,
        blocks_per_step=step_size,
    )
    self.assertSequencesEqual(y_static, y_dynamic)
    self.assertAllEqual(s_static, s_dynamic)
    self.assertAllEqual(s_static, s3)
    expected_y = types.Sequence.concatenate_sequences([y0, y1, y2])
    self.assertSequencesEqual(y_static, expected_y)

  def test_noise_step_training_only_inactive(self):
    x = test_utils.random_sequence(3, 4, 5)
    bound = (
        simple.AddNoise.Config(
            simple.NormalSampler(0.0, 1.0),
            training_only=True,
            rng_collection='foo',
            name='noise',
        )
        .make()
        .bind({})
    )
    # Inactive mode does not read rng_collection and keeps empty state.
    s0 = bound.get_initial_state(x.shape[0], x.channel_spec, training=False)
    self.assertEqual(s0, ())
    y, s1 = bound.step(x[:, :2], s0, training=False)
    self.assertSequencesEqual(y, x[:, :2])
    self.assertEqual(s1, ())

  def test_noise_step_continuous_batching_and_contract(self):
    key = jax.random.key(2026)
    init_key, state1_key, state2_key = jax.random.split(key, 3)
    batch_size, time, channels = 3, 8, (4, 2)
    x1 = test_utils.random_sequence(
        batch_size, time, *channels, low_length=4, high_length=time + 1
    )
    x2 = test_utils.random_sequence(
        batch_size, time, *channels, low_length=4, high_length=time + 1
    )
    l = simple.AddNoise.Config(
        sampler=simple.NormalSampler(0.0, 1.0),
        training_only=False,
        rng_collection='noise',
        name='noise',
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
    self.assertSequencesEqual(y1_batched, y_from_items)
    self.assertAllEqual(final_state1, state_from_items)

    # 2. Garbage-padded batching invariance in step mode with non-zero noise.
    x1_garbage = test_utils.pad_batch_axis_with_garbage(x1)
    initial_state1_garbage = jnp.pad(
        initial_state1, [(1, 1), (0, 0)], constant_values=jnp.uint32(0xFFFFFFFF)
    )
    y1_garbage, final_state1_garbage = run_dynamic(
        variables, x1_garbage, initial_state1_garbage
    )
    self.assertSequencesEqual(
        y1_batched,
        test_utils.strip_batch_axis_of_garbage(y1_garbage),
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
    self.assertSequencesEqual(y1_batched, y1_continuous)
    self.assertSequencesEqual(y2_batched, y2_continuous)

    # 4. Step padding invariance with non-zero noise and NaN invalid frames.
    x1_padded = x1.pad_time(0, 4, valid=False).mask_invalid(jnp.nan)
    y1_padded, _ = run_dynamic(variables, x1_padded, initial_state1)
    self.assertSequencesEqual(y1_batched, y1_padded)

    # 5. Step gradients with non-zero stochastic noise match between static and
    # dynamic stepping and do not leak through invalid timesteps.
    def loss_static(x_values):
      x_sequence = types.Sequence(x_values, x1.mask)
      y, _, _ = utils.step_by_step_static(
          l.bind(variables),
          x_sequence,
          training=True,
          initial_state=initial_state1,
          with_emits=False,
      )
      return jnp.sum(y.mask_invalid().values)

    def loss_dynamic(x_values):
      x_sequence = types.Sequence(x_values, x1.mask)
      y, _, _ = utils.step_by_step_dynamic(
          l.bind(variables),
          x_sequence,
          training=True,
          initial_state=initial_state1,
          with_emits=False,
      )
      return jnp.sum(y.mask_invalid().values)

    value_static, x_grad_static = jax.value_and_grad(loss_static)(x1.values)
    value_dynamic, x_grad_dynamic = jax.value_and_grad(loss_dynamic)(x1.values)
    self.assertAllClose(value_static, value_dynamic, atol=1e-5, rtol=1e-5)
    self.assertAllClose(x_grad_static, x_grad_dynamic, atol=1e-5, rtol=1e-5)
    self.assertTrue(bool(jnp.all(jnp.isfinite(x_grad_static))))
    self.assertAllEqual(
        types.Sequence(x_grad_static, x1.mask).mask_invalid().values,
        x_grad_static,
    )

    # 6. Full SequenceLayer contract with zero-stddev deterministic noise when
    # active (both training_only=False and training_only=True with training).
    contract_key = jax.random.PRNGKey(1234)
    deterministic_always = (
        simple.AddNoise.Config(
            sampler=simple.NormalSampler(0.25, 0.0),
            training_only=False,
        )
        .make()
        .bind({}, rngs={'dropout': contract_key})
    )
    y_contract = self.verify_contract(deterministic_always, x1, training=False)
    self.assertSequencesClose(
        y_contract, x1.apply_values(lambda v: v + 0.25).mask_invalid()
    )

    deterministic_train = (
        simple.AddNoise.Config(
            sampler=simple.NormalSampler(0.25, 0.0),
            training_only=True,
        )
        .make()
        .bind({}, rngs={'dropout': contract_key})
    )
    y_train_contract = self.verify_contract(
        deterministic_train, x1, training=True
    )
    self.assertSequencesClose(
        y_train_contract, x1.apply_values(lambda v: v + 0.25).mask_invalid()
    )

  def test_noise_in_repeat_combinator(self):
    key = jax.random.key(99)
    init_key, state_key = jax.random.split(key)
    batch_size, channels, num_repeats = 2, 4, 3
    x_step = types.Sequence.from_values(
        jnp.ones((batch_size, 1, channels), dtype=jnp.float32)
    )
    repeated = combinators.Repeat.Config(
        simple.AddNoise.Config(
            sampler=simple.NormalSampler(0.0, 1.0),
            training_only=False,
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
    # Each repeat layer and batch item gets a distinct initial PRNG key.
    self.assertNotAllEqual(s0[:, 0, :], s0[:, 1, :])
    self.assertNotAllEqual(s0[:, 1, :], s0[:, 2, :])
    self.assertNotAllEqual(s0[0], s0[1])

    y0, s1 = repeated.bind(variables).step(x_step, s0, training=False)
    y1, s2 = repeated.bind(variables).step(x_step, s1, training=False)
    self.assertSequencesNotEqual(y0.mask_invalid(), y1.mask_invalid())
    self.assertNotAllEqual(s0, s1)
    self.assertNotAllEqual(s1, s2)

  def test_noise_invalid_state(self):
    x = test_utils.random_sequence(2, 4, 5)
    layer = (
        simple.AddNoise.Config(
            simple.NormalSampler(0.0, 1.0), training_only=False
        )
        .make()
        .bind({})
    )
    for bad_state in (
        (),
        jnp.zeros((2,), dtype=jnp.uint32),
        jnp.zeros((3, 2), dtype=jnp.uint32),
    ):
      with self.assertRaises(ValueError):
        layer.step(x[:, :1], bad_state, training=False)


class SliceTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 3, 5),), ((2, 3, 5, 9),))
  def test_slice(self, shape):
    x = test_utils.random_sequence(*shape)
    l = (
        simple.Slice.Config(
            ((None, -1, None),) * (len(shape) - 2), name='slice'
        )
        .make()
        .bind({})
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'slice')
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        tuple(dim - 1 for dim in shape[2:]),
    )
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

  def test_slice_newxis(self):
    x = test_utils.random_sequence(1, 2, 3, 4)
    l = (
        simple.Slice.Config(
            ((None, None, None), jnp.newaxis, (None, None, None))
        )
        .make()
        .bind({})
    )
    self.assertEqual(l.get_output_shape_for_sequence(x), (3, 1, 4))
    y = l.layer(x, training=True)
    self.assertEqual(y.values.shape, (1, 2, 3, 1, 4))
    self.assertAllEqual(y.values, x.values[:, :, :, jnp.newaxis, :])

    l = (
        simple.Slice.Config((jnp.newaxis, 0, jnp.newaxis, (1, 3, 1)))
        .make()
        .bind({})
    )
    self.assertEqual(l.get_output_shape_for_sequence(x), (1, 1, 2))
    y = l.layer(x, training=True)
    self.assertEqual(y.values.shape, (1, 2, 1, 1, 2))
    self.assertAllEqual(
        y.values, x.values[:, :, jnp.newaxis, 0, jnp.newaxis, 1:3]
    )

    l = simple.Slice.Config((jnp.newaxis, 0, 0, jnp.newaxis)).make().bind({})
    self.assertEqual(l.get_output_shape_for_sequence(x), (1, 1))
    y = l.layer(x, training=True)
    self.assertEqual(y.values.shape, (1, 2, 1, 1))
    self.assertAllEqual(
        y.values, x.values[:, :, jnp.newaxis, 0, 0, jnp.newaxis]
    )

  def test_slice_wrongsize(self):
    batch_size, time, channels = 2, 10, 3
    x = test_utils.random_sequence(batch_size, time, channels)
    l = (
        simple.Slice.Config(((None, None, None), (None, None, None)))
        .make()
        .bind({})
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=False)

    l = (
        simple.Slice.Config(((None, None, None), None, (None, None, None)))
        .make()
        .bind({})
    )
    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class FlattenTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (((2, 3, 5)),), (((2, 3, 5, 9)),), (((2, 3, 5, 9, 2)),)
  )
  def test_flatten(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Flatten.Config(name='flatten').make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    num_elements = np.prod(shape[2:])
    self.assertEqual(l.get_output_shape_for_sequence(x), (num_elements,))
    self.assertEqual(l.name, 'flatten')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    y_expected = x.apply_values(jnp.reshape, shape[:2] + (num_elements,))
    self.assertSequencesEqual(y, y_expected)


class GlobalReshapeTest(test_utils.SequenceLayerTest):

  def run_global_reshape(self, shape, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.GlobalReshape.Config(output_shape, name='global_reshape').make()
    l = self.init_and_bind_layer(key, l, x)

    with self.subTest('properties'):
      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, 1)
      self.assertEqual(l.get_output_shape_for_sequence(x), output_shape[1:])
      self.assertEqual(l.name, 'global_reshape')
      self.assertFalse(l.supports_step)

    with self.subTest('verify_contract'):
      self.verify_contract(l, x, training=False, test_padding_invariance=False)
      self.assertEmpty(l.variables)

  @parameterized.parameters(
      # same in/out channel_shape, channel_ndims=0
      ((2, 3), (3,)),
      # same in/out channel_shape, channel_ndims=1, channel_dim=1
      ((2, 3, 1), (3, 1)),
      # same in/out channel_shape, channel_ndims=1
      ((2, 3, 5), (3, 5)),
      # same in/out channel_shape, channel_ndims=2
      ((2, 3, 5, 9), (3, 5, 9)),
  )
  def test_input_time_equals_output_time(self, shape, output_shape):
    """Cases where shape[1] is equal to output_shape[0]."""
    self.run_global_reshape(shape, output_shape)

  @parameterized.parameters(
      # input_time < output_time, input channel_ndims = output channel_ndims
      ((2, 3, 5, 7), (7, 5, 3)),
      # input_time < output_time, input channel_ndims < output channel_ndims
      ((2, 3, 35), (7, 5, 3)),
      # input_time < output_time, input channel_ndims > output channel_ndims
      ((2, 3, 5, 7), (7, 15)),
  )
  def test_input_time_is_less_than_output_time(self, shape, output_shape):
    """Cases where shape[1] is less than output_shape[0]."""
    self.run_global_reshape(shape, output_shape)

  @parameterized.parameters(
      # input_time > output_time, input channel_ndims = output channel_ndims
      ((2, 7, 5, 3), (3, 5, 7)),
      # input_time > output_time, input channel_ndims < output channel_ndims
      ((2, 7, 15), (3, 5, 7)),
      # input_time > output_time, input channel_ndims > output channel_ndims
      ((2, 7, 5, 3), (3, 35)),
  )
  def test_input_time_is_greater_than_output_time(self, shape, output_shape):
    """Cases where shape[1] is greater than output_shape[0]."""
    self.run_global_reshape(shape, output_shape)

  def test_wrong_shape(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = simple.GlobalReshape.Config([4], name='global_reshape').make().bind({})

    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)


class ReshapeTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 5), (1, 5, 1)),
      ((2, 3, 5, 9), (3, 3, 5)),
      ((2, 3, 1), ()),
      ((2, 3), (1,)),
  )
  def test_reshape(self, shape, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Reshape.Config(output_shape, name='reshape').make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'reshape')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    y_expected = x.apply_values(jnp.reshape, shape[:2] + output_shape)
    self.assertSequencesEqual(y, y_expected)

  def test_wrong_shape(self):
    l = simple.Reshape.Config([4], name='reshape').make().bind({})
    x = test_utils.random_sequence(2, 3, 5)

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class ExpandDimsTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((1, 2, 3, 4), 0, (1, 3, 4)),
      ((1, 2, 3, 4), -1, (3, 4, 1)),
      ((1, 2, 3, 4), (0, -2), (1, 3, 1, 4)),
      ((1, 2, 3, 4), (0, -3), (1, 1, 3, 4)),
      ((1, 2, 3, 4), (0, -1), (1, 3, 4, 1)),
      ((1, 2, 3, 4), [2, 0], (1, 3, 1, 4)),
      ((1, 2), 0, (1,)),
      ((1, 2), -1, (1,)),
      ((1, 2), (), ()),
  )
  def test_expand_dims(self, shape, axis, expected_channel_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    config = simple.ExpandDims.Config(axis=axis, name='expand_dims')
    self.assertIsNotNone(hash(config))
    self.assertEqual(config.copy(), config)
    l = self.init_and_bind_layer(key, config.make(), x)

    self.assertEqual(l.get_output_shape_for_sequence(x), expected_channel_shape)
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.channel_shape, expected_channel_shape)

    expected_frame_shape = np.expand_dims(
        np.zeros(x.channel_shape), axis=axis
    ).shape
    self.assertEqual(y.channel_shape, expected_frame_shape)

  @parameterized.parameters(
      ((1, 2, 3, 4), 3),
      ((1, 2, 3, 4), -4),
      ((1, 2, 3, 4), (0, 0)),
      ((1, 2, 3, 4), (0, -4)),
      ((1, 2, 3, 4), (-1, 3)),
  )
  def test_expand_dims_invalid_axes(self, shape, axis):
    l = simple.ExpandDims.Config(axis=axis).make().bind({})
    x = test_utils.random_sequence(*shape)
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class TransposeTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 4, 5), (2, 3), (4, 5)),
      ((2, 3, 4, 5, 6), (4, 2, 3), (6, 4, 5)),
      ((2, 3, 1, 2, 3), None, (3, 2, 1)),
      ((2, 3), tuple(), tuple()),
      ((2, 3), None, tuple()),
  )
  def test_transpose(self, input_shape, axes, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*input_shape)
    l = simple.Transpose.Config(axes=axes, name='transpose').make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'transpose')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    if axes is not None:
      y_expected = x.apply_values(jnp.transpose, (0, 1) + axes)
    else:
      axes = (0, 1) + tuple(range(2, x.ndim))[::-1]
      y_expected = x.apply_values(jnp.transpose, axes)

    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(
      ((2, 3), (2,)),
      ((2, 3, 4, 5, 6), (2, 2, 3)),
      ((2, 3, 4, 5), (5, 4)),
  )
  def test_wrong_axes(self, input_shape, axes):
    l = simple.Transpose.Config(axes=axes, name='transpose').make().bind({})
    x = test_utils.random_sequence(*input_shape)

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class SwapAxesTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 4, 5), 2, 3, (5, 4)),
      ((2, 3, 4, 5, 6), 4, 2, (6, 5, 4)),
      ((2, 3, 4), 2, 2, (4,)),
      ((2, 3, 4, 5, 6), -1, -3, (6, 5, 4)),
  )
  def test_swapaxes(self, input_shape, axis1, axis2, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*input_shape)
    cfg = simple.SwapAxes.Config(axis1, axis2, name='swapaxes')
    l = cfg.make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.config, cfg)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(
        l.config.make().bind({}).get_output_shape_for_sequence(x), output_shape
    )
    self.assertEqual(l.name, 'swapaxes')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    y_expected = x.apply_values(jnp.swapaxes, axis1=axis1, axis2=axis2)
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(
      ((2, 3), 0, 3),
      ((2, 3), 2, 1),
      ((2, 3, 4, 5, 6), 0, 2),
      ((2, 3, 4, 5, 6), 3, 1),
  )
  def test_swapaxes_error_batch_time_axis(self, input_shape, axis1, axis2):
    del input_shape
    with self.assertRaises(ValueError):
      simple.SwapAxes.Config(axis1, axis2, name='swapaxes').make()

  @parameterized.parameters(
      ((2, 3), 2, 3),
      ((2, 3, 4, 5, 6), -4, 2),
      ((2, 3, 4, 5, 6), 3, -5),
  )
  def test_swapaxes_wrong_axes(self, input_shape, axis1, axis2):
    l = simple.SwapAxes.Config(axis1, axis2, name='swapaxes').make().bind({})
    x = test_utils.random_sequence(*input_shape)

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class MoveAxisTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 4, 5), 2, -1, (5, 4)),
      ((2, 3, 4, 5, 6), -1, 2, (6, 4, 5)),
      ((2, 3, 4), 2, 2, (4,)),
      ((2, 3, 4, 5, 6), -2, 2, (5, 4, 6)),
      ((2, 3, 4, 5, 6), (2, 3), (3, 4), (6, 4, 5)),
      ((2, 3, 4, 5, 6), (3, 2), (3, 4), (6, 5, 4)),
      ((2, 3, 4, 5, 6), (2, 4), (3, 2), (6, 4, 5)),
  )
  def test_moveaxis(self, input_shape, source, destination, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*input_shape)
    l = simple.MoveAxis.Config(source, destination, name='moveaxis').make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'moveaxis')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    y_expected = x.apply_values(
        jnp.moveaxis, source=source, destination=destination
    )
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(
      ((2, 3), 0, 3),
      ((2, 3, 4), 2, 1),
      ((2, 3, 4, 5, 6), (2,), (3, 4)),
      ((2, 3, 4, 5, 6), 2, (3, 4)),
  )
  def test_moveaxis_error_make(self, input_shape, source, destination):
    del input_shape
    with self.assertRaises(ValueError):
      simple.MoveAxis.Config(source, destination, name='moveaxis').make()

  @parameterized.parameters(
      ((2, 3, 4), -3, 2),
      ((2, 3, 4), 2, -2),
      ((2, 3, 4, 5, 6), (-4, 2), (2, 3)),
      ((2, 3, 4, 5, 6), (3, 2), (2, -5)),
  )
  def test_moveaxis_wrong_axes(self, input_shape, source, destination):
    l = (
        simple.MoveAxis.Config(source, destination, name='moveaxis')
        .make()
        .bind({})
    )
    x = test_utils.random_sequence(*input_shape)

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_moveaxis_config_hashable(self):
    config = simple.MoveAxis.Config([2, 3], [3, 2], name='moveaxis')
    self.assertEqual(config.source, (2, 3))
    self.assertEqual(config.destination, (3, 2))
    self.assertIsNotNone(hash(config))
    self.assertEqual(config.copy(name='copy').name, 'copy')


class EinopsRearrangeTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 4, 5), 'c d -> (c d)', None, (20,)),
      ((2, 3, 20), '(c d) -> c d', {'c': 4}, (4, 5)),
      ((2, 3, 4, 5), '(c d) e ->  c d e', {'c': 2}, (2, 2, 5)),
      ((2, 3, 6, 5), '(c d) e ->  d e c', {'c': 2}, (3, 5, 2)),
  )
  def test_einops_rearrange(
      self, input_shape, pattern, axes_lengths, output_shape
  ):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*input_shape)
    l = simple.EinopsRearrange.Config(
        pattern, axes_lengths, name='rearrange'
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'rearrange')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    before, after = pattern.split('->')
    pattern = f'batch time {before} -> batch time {after}'
    if not axes_lengths:
      axes_lengths = {}
    y_expected = x.apply_values(
        lambda v: einops.rearrange(v, pattern, **axes_lengths)
    )
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(
      ('(c d) time ->  c d time', {'c': 2}),
      ('(c d) batch ->  c d batch', {'c': 2}),
      ('(c d) batch - c d batch', {'c': 2}),
  )
  def test_einops_rearrange_error_make(self, pattern, axes_lengths):
    with self.assertRaises(ValueError):
      simple.EinopsRearrange.Config(
          pattern, axes_lengths, name='rearrange'
      ).make()


class GlobalEinopsRearrangeTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 4, 5), 't c d -> (t c) d', None, (2, 12, 5)),
      ((2, 12, 5), '(t c) d -> t (c d)', {'c': 4}, (2, 3, 20)),
  )
  def test_global_einops_rearrange(
      self, input_shape, pattern, axes_lengths, output_shape
  ):
    key = jax.random.PRNGKey(1234)
    values = jax.random.normal(key, shape=input_shape)
    x = types.Sequence.from_values(values)
    l = simple.GlobalEinopsRearrange.Config(
        pattern, axes_lengths, name='rearrange'
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    before, after = pattern.split('->')
    pattern = f'batch {before} -> batch {after}'
    if not axes_lengths:
      axes_lengths = {}
    y_expected = types.Sequence.from_values(
        einops.rearrange(values, pattern, **axes_lengths)
    )
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(
      ((2, 6), [5, 6], '(t1 t2) -> t1 t2', {'t2': 3}, True, [2, 2]),
      ((2, 6), [5, 6], '(t1 t2) -> t1 t2', {'t2': 3}, False, [1, 2]),
      ((1, 4, 2), [3], '(a b) c -> a (b c)', {'b': 2}, False, [1]),
      ((1, 4, 2), [3], '(a b) c -> a (b c)', {'b': 2}, True, [2]),
  )
  def test_global_einops_rearrange_ceil_mode(
      self,
      input_shape,
      lengths,
      pattern,
      axes_lengths,
      ceil_mode,
      expected_lengths,
  ):
    key = jax.random.PRNGKey(1234)
    values = jnp.arange(math.prod(input_shape)).reshape(input_shape)
    x = types.Sequence.from_lengths(values, lengths)

    l = simple.GlobalEinopsRearrange.Config(
        pattern,
        axes_lengths,
        ceil_mode=ceil_mode,
        name='rearrange',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    y = l.layer(x, training=False)

    self.assertSequenceEqual(y.lengths().tolist(), expected_lengths)

  @parameterized.parameters(
      ('(c d) batch ->  c d batch', {'c': 2}),
      ('(c d) batch - c d batch', {'c': 2}),
  )
  def test_global_einops_rearrange_error_make(self, pattern, axes_lengths):
    with self.assertRaises(ValueError):
      simple.GlobalEinopsRearrange.Config(
          pattern, axes_lengths, name='rearrange'
      ).make()

  def test_global_einops_rearrange_receptive_field_per_step(self):
    l = (
        simple.GlobalEinopsRearrange.Config('t c -> t c', name='rearrange')
        .make()
        .bind({})
    )
    self.assertEqual(l.receptive_field, (-np.inf, np.inf))
    self.assertEqual(l.receptive_field_per_step, {0: (-np.inf, np.inf)})
    self.assertEqual(
        test_utils.utils.receptive_field_per_step_of_serial_layers([l]),
        {0: (-np.inf, np.inf)},
    )


class GradientClippingTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 5, 9),))
  def test_forward_pass_is_identity(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.GradientClipping.Config(
        name='clip_gradient', clip_value=1e12
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    self.assertSequencesEqual(y, x)

  @parameterized.named_parameters(
      dict(
          testcase_name='too_high',
          input_gradient_value=1e13,
          expected_output_gradient_value=1e12,
      ),
      dict(
          testcase_name='too_low',
          input_gradient_value=-1e13,
          expected_output_gradient_value=-1e12,
      ),
      dict(
          testcase_name='just_right',
          input_gradient_value=2016.0913,
          expected_output_gradient_value=2016.0913,
      ),
  )
  def test_backward_pass_clips_gradient(
      self, input_gradient_value, expected_output_gradient_value
  ):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 13, 5)

    def get_dy(y: types.Sequence) -> types.Sequence:
      # Do not flow gradient through masked regions by masking dy.
      dy = (
          types.Sequence(jnp.full_like(y.values, input_gradient_value), y.mask)
          .mask_invalid()
          .values
      )
      dmask = jnp.zeros_like(y.mask)
      return type(y)(dy, dmask)

    def layer_fn(
        l: types.SequenceLayer, x: types.Sequence, constants: types.Constants
    ) -> types.Sequence:
      return l.layer(x, training=True, constants=constants).mask_invalid()

    def layer_vjp_fn(
        l: types.SequenceLayer, x: types.Sequence, constants: types.Constants
    ):
      y, layer_vjp_fn = nn.vjp(layer_fn, l, x, constants)
      params_grad, x_grad, unused_constants_grad = layer_vjp_fn(get_dy(y))
      x_grad = types.Sequence(x_grad.values, x.mask).mask_invalid()
      return y, x_grad, params_grad

    l = simple.GradientClipping.Config(
        name='clip_gradient', clip_value=1e12
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    _, y_layer_x_grad, _ = layer_vjp_fn(l, x, {})
    expected_gradients = types.Sequence(
        jnp.full_like(y_layer_x_grad.values, expected_output_gradient_value),
        y_layer_x_grad.mask,
    ).mask_invalid()
    self.assertSequencesEqual(expected_gradients, y_layer_x_grad)


class IdentityTest(test_utils.SequenceLayerTest):

  @parameterized.parameters((((2, 3, 5)),), (((2, 3, 5, 9)),))
  def test_identity(self, shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Identity(name='identity')
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'identity')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)


class EmitTest(test_utils.SequenceLayerTest):

  def test_emit(self):
    key = jax.random.PRNGKey(1234)
    l = simple.Emit.Config(name='emit').make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'emit')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    y, emits = l.layer_with_emits(x, training=False)
    self.assertSequencesEqual(y, emits)


class NamedEmitTest(test_utils.SequenceLayerTest):

  def test_emit(self):
    key = jax.random.PRNGKey(1234)
    l = simple.NamedEmit.Config(emit_name='test_emit', name='named_emit').make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'named_emit')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    y, emits = l.layer_with_emits(x, training=False)
    self.assertSequencesEqual(y, x)
    self.assertIsInstance(emits, dict)
    self.assertIn('test_emit', emits)
    self.assertSequencesEqual(emits['test_emit'], x)


class StopGradientTest(test_utils.SequenceLayerTest):

  def test_stop_gradient(self):
    key = jax.random.PRNGKey(1234)
    l = simple.StopGradient.Config(name='stop_gradient').make()
    x = test_utils.random_sequence(2, 3, 5)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'stop_gradient')
    self.assertEmpty(l.variables)

    y = l.layer(x, training=False)
    self.assertSequencesEqual(y, x)

  def test_gradients_are_stopped(self):
    key = jax.random.PRNGKey(1234)
    l = simple.StopGradient.Config(name='stop_gradient').make()
    x = test_utils.random_sequence(2, 3, 5)
    variables = l.init(key, x, training=False)

    def loss_fn(x_values):
      seq = types.Sequence(x_values, x.mask)
      out = l.bind(variables).layer(seq, training=False)
      return jnp.sum(out.values)

    grad = jax.grad(loss_fn)(x.values)
    # Gradients should be zero because of stop_gradient.
    chex.assert_trees_all_close(grad, jnp.zeros_like(x.values))


class OneHotTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((1, 2, 3),), ((2, 3, 5, 9),), ((2, 3, 5, 9, 2),))
  def test_one_hot(self, shape):
    key = jax.random.PRNGKey(1234)
    depth = 4
    l = simple.OneHot.Config(depth, name='one_hot').make()
    x = test_utils.random_sequence(
        *shape, dtype=jnp.int32, low=0, high=depth - 1
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:] + (depth,))
    self.assertEqual(l.name, 'one_hot')

    l = self.init_and_bind_layer(key, l, x)

    y = self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=0,
        # Integer tensors have no gradient to test.
        test_gradients=False,
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    )
    self.assertEmpty(l.variables)
    self.assertAllEqual(
        y.values, (np.eye(depth)[x.values].T * x.mask.astype(jnp.float32).T).T
    )


def embedding_layer_from_weights(
    weights: jax.Array,
    query: jax.Array,
    compute_dtype: types.DType | None = None,
    param_dtype: types.DType = jnp.float32,
) -> simple.Embedding:
  num_embeddings, dimension = weights.shape
  key = jax.random.PRNGKey(1234)
  layer = simple.Embedding.Config(
      compute_dtype=compute_dtype,
      param_dtype=param_dtype,
      dimension=dimension,
      num_embeddings=num_embeddings,
      name='embedding',
  ).make()
  inputs = test_utils.random_sequence(
      query.shape[0], query.shape[1], dtype=jnp.int32, low=0, high=dimension - 1
  )
  layer.init(key, inputs, training=False)
  layer = layer.bind({'params': {'embedding': weights}})
  return layer


class EmbeddingTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((1, 2, 3),), ((2, 3, 5, 9),), ((2, 3, 5, 9, 2),))
  def test_embedding(self, shape):
    key = jax.random.PRNGKey(1234)
    dimension, num_embeddings = 8, 5

    l = simple.Embedding.Config(
        dimension=dimension, num_embeddings=num_embeddings, name='embedding'
    ).make()
    x = test_utils.random_sequence(
        *shape, dtype=jnp.int32, low=0, high=num_embeddings - 1
    )

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(
        l.get_output_shape_for_sequence(x), shape[2:] + (dimension,)
    )
    self.assertEqual(l.name, 'embedding')
    l = self.init_and_bind_layer(key, l, x)

    y = self.verify_contract(
        l,
        x,
        training=False,
        # Integer tensors have no gradient to test.
        test_gradients=False,
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    )

    variables = flax.core.meta.unbox(l.variables)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        variables,
        {
            'params': {
                'embedding': jnp.zeros((num_embeddings, dimension)),
            }
        },
    )

    embedding = variables['params']['embedding']
    expected = types.Sequence(
        jnp.take(embedding, x.values, axis=0), x.mask
    ).mask_invalid()
    self.assertSequencesClose(y, expected)

  @parameterized.parameters(((1, 2),), ((2, 3, 5),))
  def test_embedding_attend(self, shape):
    key = jax.random.PRNGKey(1234)

    embeddings = jnp.asarray(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, -1.0, -1.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
        ],
        dtype=jnp.float32,
    )
    embedding_squared_norms = (embeddings**2).sum(axis=-1)
    num_embeddings = embeddings.shape[0]
    dimension = embeddings.shape[1]

    l = simple.Embedding.Config(
        dimension=dimension, num_embeddings=num_embeddings, name='embedding'
    ).make()
    x = test_utils.random_sequence(
        *shape, 1, dtype=jnp.int32, low=0, high=num_embeddings - 1
    )
    l.init(key, x, training=False)
    l = l.bind({'params': {'embedding': embeddings}})

    with self.subTest(name='discrete'):
      query = jnp.tile(jnp.array([0, 0, 1, 0, 0]), (*shape, 1))
      query_results = jnp.tile(
          jnp.asarray([1.0, -1.0, 2.0], dtype=jnp.float32), (*shape, 1)
      )
      y = l.attend(types.Sequence.from_values(query))
      self.assertSequencesClose(y, types.Sequence.from_values(query_results))

    with self.subTest(name='weighted'):
      y = l.attend(types.Sequence.from_values(jnp.expand_dims(embeddings, 0)))
      self.assertSequencesClose(
          types.Sequence.from_values(
              jnp.diagonal(y.values, axis1=-1, axis2=-2)
          ),
          types.Sequence.from_values(
              jnp.expand_dims(embedding_squared_norms, 0)
          ),
      )

  @parameterized.parameters(
      dict(param_dtype=None, compute_dtype=None, expected_dtype=jnp.float16),
      dict(
          param_dtype=jnp.float32,
          compute_dtype=None,
          expected_dtype=jnp.float32,
      ),
      dict(
          param_dtype=jnp.float32,
          compute_dtype=jnp.bfloat16,
          expected_dtype=jnp.bfloat16,
      ),
      dict(
          param_dtype=jnp.bfloat16,
          compute_dtype=jnp.bfloat16,
          expected_dtype=jnp.bfloat16,
      ),
      # This upcasts since bfloat16 w/ float16 promotes to float32:
      dict(
          param_dtype=jnp.bfloat16,
          compute_dtype=None,
          expected_dtype=jnp.float32,
      ),
  )
  def test_embedding_attend_dtypes(
      self, param_dtype, compute_dtype, expected_dtype
  ):
    """Tests if the dtype override options are respected."""
    batch_size, seq_len = 2, 3
    default_dtype = jnp.float16

    embeddings = jnp.array(
        [[0.5, 1.5, 0], [-1.0, 0, 1.0]],
        dtype=default_dtype,
    )
    query = jnp.tile(
        jnp.array([2.0, 0, 0], dtype=default_dtype),
        (batch_size, seq_len, 1),
    )
    query_results = jnp.tile(
        jnp.array([1.0, -2.0], dtype=expected_dtype), (batch_size, seq_len, 1)
    )

    layer = embedding_layer_from_weights(
        embeddings, query, compute_dtype=None, param_dtype=default_dtype
    )

    outputs = layer.attend(
        types.Sequence.from_values(query),
        embedding_dtype=param_dtype,
        compute_dtype=compute_dtype,
    )

    with self.subTest('embedding_dtype_does_not_change'):
      self.assertEqual(embeddings.dtype, default_dtype)
    with self.subTest('results_values_and_dtypes'):
      self.assertSequencesClose(
          outputs, types.Sequence.from_values(query_results)
      )
      self.assertEqual(outputs.values.dtype, expected_dtype)


class EmbeddingTransposeTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      (
          dict(param_dtype=None, input_dtype=jnp.float32, compute_dtype=None),
          *test_utils.standard_dtype_configs(),
      ),
      use_bias=(False, True),
      other_channels_shape=((), (2, 3)),
  )
  def test_embedding_transpose(
      self,
      param_dtype,
      input_dtype,
      compute_dtype,
      use_bias,
      other_channels_shape,
  ):
    batch_size, seq_len = 2, 3
    default_dtype = jnp.float16

    embeddings = jnp.asarray(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, -1.0, -1.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
        ],
        # This should be overridden for the computation.
        dtype=default_dtype,
    )
    query = jnp.tile(
        jnp.array([0, 0, 0, 1, 1], dtype=input_dtype),
        (batch_size, seq_len, *other_channels_shape, 1),
    )
    expected = jnp.tile(
        jnp.array([2.0, -2.0, 7.0], dtype=compute_dtype),
        (batch_size, seq_len, *other_channels_shape, 1),
    )

    embedding = embedding_layer_from_weights(
        embeddings,
        jnp.zeros((batch_size, 1), dtype=jnp.int32),
        compute_dtype=default_dtype,
        param_dtype=default_dtype,
    )

    layer = simple.EmbeddingTranspose.Config(
        embedding=embedding,
        use_bias=use_bias,
        bias_init=nn.initializers.ones_init(),
        compute_dtype=compute_dtype,
        param_dtype=param_dtype,
        name='embedding_transpose',
    ).make()
    inputs = types.Sequence.from_values(query)
    layer = self.init_and_bind_layer(jax.random.PRNGKey(1234), layer, inputs)
    outputs = self.verify_contract(
        layer,
        inputs,
        training=False,
        **test_utils.get_grad_tols(layer, inputs, param_dtype, compute_dtype),
    )

    with self.subTest('config'):
      self.assertEqual(layer.block_size, 1)
      self.assertEqual(layer.output_ratio, 1)
      self.assertEqual(layer.name, 'embedding_transpose')

    with self.subTest('params'):
      variables = flax.core.meta.unbox(layer.variables)
      if use_bias:
        expected_params = {
            'params': {
                'bias': jnp.ones(
                    (embeddings.shape[0],), dtype=param_dtype or default_dtype
                ),
            }
        }
      else:
        expected_params = {}
      chex.assert_trees_all_equal_shapes_and_dtypes(variables, expected_params)

    with self.subTest('outputs'):
      self.assertEqual(outputs.values.dtype, compute_dtype or default_dtype)
      if use_bias:
        expected += 1.0
      self.assertSequencesClose(outputs, types.Sequence.from_values(expected))

  def test_embedding_transpose_binds_embedding_if_not_bound(self):
    key = jax.random.PRNGKey(1234)

    embedding = simple.Embedding.Config(
        dimension=5, num_embeddings=2, name='embedding'
    ).make()
    embedding_transpose = simple.EmbeddingTranspose.Config(
        embedding=embedding, name='embedding_transpose'
    ).make()
    embedding_transpose = self.init_and_bind_layer(
        key,
        embedding_transpose,
        types.Sequence.from_values(
            jnp.zeros((1, 1, embedding.config.dimension), dtype=jnp.float32)
        ),
    )

    result = embedding_transpose.layer(
        types.Sequence.from_values(
            jnp.zeros((1, 1, embedding.config.dimension), dtype=jnp.float32)
        ),
        training=False,
    )

    self.assertEqual(result.shape, (1, 1, embedding.config.num_embeddings))

  @parameterized.parameters(
      dict(input_shape=(1, 3), embed_dim=5),
      dict(input_shape=(), embed_dim=1),
  )
  def test_embedding_transpose_raises_on_invalid_input_shape(
      self, input_shape, embed_dim
  ):
    embedding = simple.Embedding.Config(
        dimension=embed_dim, num_embeddings=2, name='embedding'
    ).make()
    embedding_transpose = simple.EmbeddingTranspose.Config(
        embedding=embedding, name='embedding_transpose'
    ).make()
    with self.assertRaises(ValueError):
      embedding_transpose.get_output_shape(input_shape)


class SnakeTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 5), False),
      ((2, 3, 5), True),
      ((2, 3, 5, 9), False),
      ((2, 3, 5, 9), True),
  )
  def test_snake(self, shape, separate_beta: bool):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = simple.Snake.Config(separate_beta=separate_beta, name='snake').make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        x.channel_shape,
    )
    self.verify_contract(l, x, training=False)
    variables = flax.core.meta.unbox(l.variables)
    expected_params = {
        'params': {
            'alpha_log': jnp.zeros(x.channel_shape, dtype=jnp.float32),
        }
    }
    if separate_beta:
      expected_params['params']['beta_log'] = jnp.zeros(
          x.channel_shape, dtype=jnp.float32
      )
    chex.assert_trees_all_equal_shapes_and_dtypes(variables, expected_params)

  @parameterized.product(
      input_dtype=(jnp.bfloat16, jnp.float16, jnp.float32),
      param_dtype=(jnp.bfloat16, jnp.float32),
      separate_beta=(False, True),
  )
  def test_snake_dtypes(self, input_dtype, param_dtype, separate_beta):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 4, dtype=input_dtype)
    l = simple.Snake.Config(
        separate_beta=separate_beta, param_dtype=param_dtype, name='snake'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    expected_dtype = jnp.result_type(input_dtype, param_dtype)
    self.assertEqual(l.get_output_dtype(input_dtype), expected_dtype)
    y = self.verify_contract(
        l,
        x,
        training=False,
        atol=1e-2 if jnp.dtype(expected_dtype) != jnp.float32 else 1e-5,
        rtol=1e-2 if jnp.dtype(expected_dtype) != jnp.float32 else 1e-5,
        **test_utils.get_grad_tols(l, x, param_dtype, input_dtype),
    )
    self.assertEqual(y.dtype, expected_dtype)


class AffineTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=True,
              scale_init=nn.initializers.constant(0.1),
              bias_init=nn.initializers.constant(0.5),
              param_dtype=jnp.float32,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=True,
              scale_init=nn.initializers.constant(0.1 + 0.2j),
              bias_init=nn.initializers.constant(0.5 - 0.1j),
              param_dtype=jnp.complex64,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=False,
              scale_init=nn.initializers.constant(0.1 + 0.2j),
              param_dtype=jnp.complex64,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=False,
              shape=(4, 3),
              scale_init=nn.initializers.constant(0.1),
              param_dtype=jnp.float32,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=True,
              shape=(4, 3),
              scale_init=nn.initializers.constant(0.5),
              bias_init=nn.initializers.constant(-0.1),
              param_dtype=jnp.float32,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=False,
              shape=(3,),
              scale_init=nn.initializers.constant(0.1),
              param_dtype=jnp.float32,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=True,
              use_bias=True,
              shape=(3,),
              scale_init=nn.initializers.constant(0.5),
              bias_init=nn.initializers.constant(-0.1),
              param_dtype=jnp.float32,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=False,
              use_bias=True,
              shape=(3,),
              bias_init=nn.initializers.constant(-0.1),
              param_dtype=jnp.float32,
          )
      ),
      (
          simple.Affine.Config(
              use_scale=False,
              use_bias=True,
              shape=(4, 3),
              bias_init=nn.initializers.constant(-0.1),
              param_dtype=jnp.float32,
          )
      ),
  )
  def test_scale_bias_scalar(self, config):
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels, channels2 = 2, 10, 4, 3

    dtype = config.param_dtype

    x = test_utils.random_sequence(
        batch_size, time, channels, channels2, dtype=dtype
    )
    l = dataclasses.replace(config, name='test').make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (channels, channels2))
    self.assertEqual(l.name, 'test')
    y = self.verify_contract(l, x, training=False)

    # Split state and params (which are updated by optimizer).
    state, params = flax.core.pop(l.variables, 'params')
    self.assertEmpty(state)

    # Check the parameters shapes and dtypes.
    params = flax.core.meta.unbox(params)
    params_expected = {}
    if config.use_bias:
      params_expected['bias'] = jnp.zeros(
          shape=config.shape, dtype=config.param_dtype
      )
    if config.use_scale:
      params_expected['scale'] = jnp.zeros(
          shape=config.shape, dtype=config.param_dtype
      )
    chex.assert_trees_all_equal_shapes_and_dtypes(params, params_expected)

    y_expected = x.apply_values(
        lambda v: v
        * (1.0 if not config.use_scale else params['scale'].astype(dtype))
        + (0.0 if not config.use_bias else params['bias'].astype(dtype))
    ).mask_invalid()

    self.assertSequencesClose(y, y_expected)

  def test_too_many_dims(self):
    x = test_utils.random_sequence(2, 3, 5, 1)
    variables = {
        'params': {
            'scale': jnp.ones((3, 5, 1), dtype=jnp.float32),
            'bias': jnp.zeros((3, 5, 1), dtype=jnp.float32),
        }
    }
    l = (
        simple.Affine.Config(
            use_bias=True,
            shape=(3, 5, 1),
            scale_init=nn.initializers.constant(0.5),
            bias_init=nn.initializers.constant(-0.1),
            param_dtype=jnp.float32,
        )
        .make()
        .bind(variables)
    )
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = test_utils.random_sequence(2, 3, 5, 9)
    variables = {
        'params': {
            'scale': jnp.ones((5, 5), dtype=jnp.float32),
            'bias': jnp.zeros((5, 5), dtype=jnp.float32),
        }
    }
    l = (
        simple.Affine.Config(
            use_bias=True,
            shape=(5, 5),
            scale_init=nn.initializers.constant(0.5),
            bias_init=nn.initializers.constant(-0.1),
            param_dtype=jnp.float32,
        )
        .make()
        .bind(variables)
    )
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_affine_config_hashable(self):
    config_default = simple.Affine.Config()
    self.assertEqual(config_default.shape, ())
    self.assertIsNotNone(hash(config_default))
    self.assertEqual(config_default.copy(use_bias=False).use_bias, False)

    config_list = simple.Affine.Config(shape=[4, 3])
    self.assertEqual(config_list.shape, (4, 3))
    self.assertIsNotNone(hash(config_list))
    self.assertEqual(config_list.copy(name='affine').name, 'affine')


class PointwiseMathTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (simple.Abs.Config(), jnp.abs, (jnp.float32, jnp.complex64), None),
      (simple.Elu.Config(), jax.nn.elu, (jnp.float32,), None),
      (simple.Exp.Config(), jnp.exp, (jnp.float32,), None),
      (simple.Gelu.Config(), jax.nn.gelu, (jnp.float32,), None),
      (simple.LeakyRelu.Config(), jax.nn.leaky_relu, (jnp.float32,), None),
      (
          simple.PRelu.Config(param_dtype=jnp.float32),
          jax.nn.leaky_relu,
          (jnp.float32,),
          {'negative_slope': {'shape': [], 'dtype': jnp.float32}},
      ),
      (simple.Log.Config(), jnp.log, (jnp.float32,), None),
      (simple.Power.Config(2), jnp.square, (jnp.float32,), None),
      (simple.Power.Config(0.5), jnp.sqrt, (jnp.float32,), None),
      (simple.Relu.Config(), jax.nn.relu, (jnp.float32,), None),
      (simple.Sigmoid.Config(), jax.nn.sigmoid, (jnp.float32,), None),
      (simple.Softmax.Config(), jax.nn.softmax, (jnp.float32,), None),
      (simple.Softplus.Config(), jax.nn.softplus, (jnp.float32,), None),
      (simple.Swish.Config(), jax.nn.swish, (jnp.float32,), None),
      (simple.Tanh.Config(), jnp.tanh, (jnp.float32,), None),
  )
  def test_pointwise_math(self, config, op, dtypes, expected_params):
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels = 2, 10, 4
    for dtype in dtypes:
      x = test_utils.random_sequence(batch_size, time, channels, dtype=dtype)
      if isinstance(config, (simple.Log.Config, simple.Power.Config)):
        # only pass positive values to log and power to avoid nans.
        x = x.apply_values(jnp.abs)
      l = dataclasses.replace(config, name='test').make()
      l = self.init_and_bind_layer(key, l, x)

      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, 1)
      self.assertEqual(l.get_output_shape_for_sequence(x), (channels,))
      self.assertEqual(l.name, 'test')
      y = self.verify_contract(l, x, training=False)

      # Split state and params (which are updated by optimizer).
      try:
        state, params = flax.core.pop(l.variables, 'params')

        if expected_params is not None:
          expected_params = jax.tree.map(
              lambda kwargs: jnp.zeros(**kwargs),
              expected_params,
              is_leaf=lambda d: ('shape' in d and 'dtype' in d),
          )
          chex.assert_trees_all_equal_shapes_and_dtypes(params, expected_params)
      except KeyError:
        state = l.variables
      self.assertEmpty(state)

      y_expected = x.apply_values(op).mask_invalid()
      self.assertSequencesClose(y, y_expected)

  @parameterized.parameters(
      (simple.Softmax.Config(), jax.nn.softmax, (jnp.float32,), -1),
      (simple.Softmax.Config(), jax.nn.softmax, (jnp.float32,), -2),
      (simple.Softmax.Config(), jax.nn.softmax, (jnp.float32,), 2),
      (simple.Softmax.Config(), jax.nn.softmax, (jnp.float32,), 3),
  )
  def test_pointwise_math_axis(self, config, op, dtypes, axis):
    key = jax.random.PRNGKey(1234)
    batch_size, time, channels, channels2 = 2, 10, 4, 3
    for dtype in dtypes:
      x = test_utils.random_sequence(
          batch_size, time, channels, channels2, dtype=dtype
      )
      l = dataclasses.replace(config, name='test', axis=axis).make()
      l = self.init_and_bind_layer(key, l, x)

      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, 1)
      self.assertEqual(
          l.get_output_shape_for_sequence(x), (channels, channels2)
      )
      self.assertEqual(l.name, 'test')
      y = self.verify_contract(l, x, training=False)
      self.assertEmpty(l.variables)

      y_expected = x.apply_values(
          functools.partial(op, axis=axis)
      ).mask_invalid()
      self.assertSequencesClose(y, y_expected)

  @parameterized.parameters(
      (simple.Softmax.Config(), (2, 10, 4), -2),
      (simple.Softmax.Config(), (2, 10, 4), -3),
      (simple.Softmax.Config(), (2, 10, 4), 0),
      (simple.Softmax.Config(), (2, 10, 4), 1),
      (simple.Softmax.Config(), (2, 10), -1),
  )
  def test_pointwise_math_axis_invalid(self, config, shape, axis):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape)
    l = dataclasses.replace(config, name='test', axis=axis).make()

    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  @parameterized.parameters(
      (simple.Gelu.Config(in_at_least_fp32=True), jax.nn.gelu),
      (
          simple.Gelu.Config(approximate=False, in_at_least_fp32=True),
          functools.partial(jax.nn.gelu, approximate=False),
      ),
      (
          simple.Sigmoid.Config(in_at_least_fp32=True),
          functools.partial(
              jax.lax.logistic, accuracy=jax.lax.AccuracyMode.HIGHEST
          ),
      ),
      (simple.Softmax.Config(in_at_least_fp32=True), jax.nn.softmax),
      (simple.Softplus.Config(in_at_least_fp32=True), jax.nn.softplus),
      (simple.Swish.Config(in_at_least_fp32=True), jax.nn.swish),
      (
          simple.Tanh.Config(in_at_least_fp32=True),
          functools.partial(
              jax.lax.tanh, accuracy=jax.lax.AccuracyMode.HIGHEST
          ),
      ),
  )
  def test_pointwise_math_in_at_least_fp32(self, config, op):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 10, 4, dtype=jnp.bfloat16)
    l = dataclasses.replace(config, name='test').make()
    l = self.init_and_bind_layer(key, l, x)
    y = l.layer(x, training=False)
    self.assertEqual(y.dtype, jnp.bfloat16)
    y_expected = x.apply_values(
        lambda v: op(v.astype(jnp.float32)).astype(jnp.bfloat16)
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  def test_tanh_and_sigmoid_in_at_least_fp32_highest_accuracy_grad(self):
    # At x=10.0 for tanh and x=20.0 for sigmoid, even float32 forward outputs
    # round to 1.0, so naive (1 - y^2) and y * (1 - y) evaluate to 0.0.
    # Stacking in_at_least_fp32 with AccuracyMode.HIGHEST preserves non-zero
    # gradients.
    tanh_default = simple.Tanh.Config(in_at_least_fp32=False).make().bind({})
    tanh_fp32 = simple.Tanh.Config(in_at_least_fp32=True).make().bind({})
    x_tanh = jnp.array([[[10.0]]], dtype=jnp.bfloat16)
    grad_tanh_default = jax.grad(
        lambda v: jnp.sum(
            tanh_default.layer(
                types.Sequence.from_values(v), training=True
            ).values.astype(jnp.float32)
        )
    )(x_tanh)
    grad_tanh_fp32 = jax.grad(
        lambda v: jnp.sum(
            tanh_fp32.layer(
                types.Sequence.from_values(v), training=True
            ).values.astype(jnp.float32)
        )
    )(x_tanh)
    self.assertEqual(float(grad_tanh_default.squeeze()), 0.0)
    self.assertGreater(float(grad_tanh_fp32.squeeze()), 0.0)

    sig_default = simple.Sigmoid.Config(in_at_least_fp32=False).make().bind({})
    sig_fp32 = simple.Sigmoid.Config(in_at_least_fp32=True).make().bind({})
    x_sig = jnp.array([[[20.0]]], dtype=jnp.bfloat16)
    grad_sig_default = jax.grad(
        lambda v: jnp.sum(
            sig_default.layer(
                types.Sequence.from_values(v), training=True
            ).values.astype(jnp.float32)
        )
    )(x_sig)
    grad_sig_fp32 = jax.grad(
        lambda v: jnp.sum(
            sig_fp32.layer(
                types.Sequence.from_values(v), training=True
            ).values.astype(jnp.float32)
        )
    )(x_sig)
    self.assertEqual(float(grad_sig_default.squeeze()), 0.0)
    self.assertGreater(float(grad_sig_fp32.squeeze()), 0.0)

    # For approximate GELU at x=-6.0, naive 0.5 * (1 + tanh(...)) rounds tanh
    # to -1.0 in float32 and loses precision, whereas
    # x * logistic(sqrt(8/pi) * (x + 0.044715 * x^3), accuracy=HIGHEST)
    # preserves non-zero forward values and gradients.
    gelu_default = simple.Gelu.Config(in_at_least_fp32=False).make().bind({})
    gelu_fp32 = simple.Gelu.Config(in_at_least_fp32=True).make().bind({})
    x_gelu = jnp.array([[[-6.0]]], dtype=jnp.bfloat16)
    grad_gelu_default = jax.grad(
        lambda v: jnp.sum(
            gelu_default.layer(
                types.Sequence.from_values(v), training=True
            ).values.astype(jnp.float32)
        )
    )(x_gelu)
    grad_gelu_fp32 = jax.grad(
        lambda v: jnp.sum(
            gelu_fp32.layer(
                types.Sequence.from_values(v), training=True
            ).values.astype(jnp.float32)
        )
    )(x_gelu)
    self.assertEqual(float(grad_gelu_default.squeeze()), 0.0)
    self.assertLess(float(grad_gelu_fp32.squeeze()), 0.0)

  @parameterized.parameters(
      2.0,
      0.5,
      0.0,
      -1.0,
      2.0 + 0.0j,
      1.0 + 1.0j,
      -1.0 + 0.0j,
  )
  def test_power_masked_sequence(self, power):
    xm = types.Sequence(
        jnp.array([[[2.0, 4.0], [3.0, 5.0]]], dtype=jnp.float32),
        jnp.array([[True, False]]),
    ).mask_invalid()
    l = simple.Power.Config(power=power).make().bind({})
    self.assertTrue(l.mask_required)
    expected_dtype = jnp.result_type(xm.dtype, power)
    self.assertEqual(l.get_output_dtype(xm.dtype), expected_dtype)
    y = l.layer(xm, training=False)
    self.assertEqual(y.dtype, expected_dtype)
    self.assertNotIsInstance(y, types.MaskedSequence)
    self.assertAllEqual(jnp.isfinite(y.values), True)
    ym = y.mask_invalid()
    self.assertIsInstance(ym, types.MaskedSequence)
    self.verify_masked(ym)
    self.assertAllClose(
        ym.values[0, 0], jnp.power(jnp.array([2.0, 4.0]), power)
    )
    self.assertAllEqual(ym.values[0, 1], jnp.zeros((2,), dtype=expected_dtype))

  @parameterized.parameters(
      (simple.Log.Config(), jnp.log),
      (simple.Power.Config(0.5), lambda v: jnp.power(v, 0.5)),
      (simple.Power.Config(-1.0), lambda v: jnp.power(v, -1.0)),
      (simple.Power.Config(0.0), lambda v: jnp.power(v, 0.0)),
      (simple.Power.Config(2.0), lambda v: jnp.power(v, 2.0)),
  )
  def test_log_and_power_masked_zero_padding_finite_grads(self, config, op):
    pos_vals = jax.random.uniform(
        jax.random.PRNGKey(0), (2, 5, 4), minval=0.5, maxval=2.5
    ).astype(jnp.float32)
    x = types.Sequence.from_lengths(pos_vals, jnp.array([3, 2])).mask_invalid()

    layer = config.make().bind({})
    y_layer = layer.layer(x, training=False)
    y_step, _, _ = utils.step_by_step_static(layer, x, training=False)
    self.assertAllEqual(jnp.isfinite(y_layer.values), True)
    self.assertAllEqual(jnp.isfinite(y_step.values), True)
    if layer.mask_required:
      self.assertNotIsInstance(y_layer, types.MaskedSequence)
      self.assertNotIsInstance(y_step, types.MaskedSequence)
    else:
      self.assertIsInstance(y_layer, types.MaskedSequence)
      self.assertIsInstance(y_step, types.MaskedSequence)
      self.verify_masked(y_layer)
      self.verify_masked(y_step)
    expected_valid = jnp.where(
        x.expanded_mask(), op(pos_vals), jnp.zeros_like(pos_vals)
    )
    self.assertAllClose(y_layer.mask_invalid().values, expected_valid)
    self.assertAllClose(y_step.mask_invalid().values, expected_valid)

    model_config = combinators.Serial.Config([
        dense.Dense.Config(
            4,
            use_bias=False,
            kernel_init=nn.initializers.constant(0.5),
            name='in_dense',
        ),
        config,
        dense.Dense.Config(3, name='out_dense'),
    ])
    model = model_config.make()
    variables = model.init(jax.random.PRNGKey(1), x, training=False)

    def loss_layer(params, inp_vals):
      seq = types.MaskedSequence(inp_vals, x.mask)
      y = model.bind(params).layer(seq, training=False).mask_invalid()
      return jnp.sum(y.values)

    def loss_step(params, inp_vals):
      seq = types.MaskedSequence(inp_vals, x.mask)
      y, _, _ = utils.step_by_step_static(
          model.bind(params), seq, training=False
      )
      return jnp.sum(y.mask_invalid().values)

    grads_p_layer, grads_x_layer = jax.grad(loss_layer, argnums=(0, 1))(
        variables, x.values
    )
    grads_p_step, grads_x_step = jax.grad(loss_step, argnums=(0, 1))(
        variables, x.values
    )
    for leaf in jax.tree.leaves((grads_p_layer, grads_x_layer)):
      self.assertAllEqual(jnp.isfinite(leaf), True)
    chex.assert_trees_all_close(
        grads_p_layer, grads_p_step, atol=1e-5, rtol=1e-5
    )
    self.assertAllClose(grads_x_layer, grads_x_step, atol=1e-5, rtol=1e-5)

    # Valid (mask == True) behavior at zero is unchanged.
    x_valid_zero = types.Sequence.from_values(jnp.zeros((1, 1, 1)))
    self.assertAllEqual(
        layer.layer(x_valid_zero, training=False).values,
        op(x_valid_zero.values),
    )


class CastTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (((2, 3, 5)), jnp.float16),
      (((2, 3, 5, 9)), jnp.int32),
  )
  def test_cast(self, shape, target_dtype):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape, dtype=jnp.float32)
    l = simple.Cast.Config(target_dtype, name='cast').make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'cast')

    test_receptive_field = jnp.issubdtype(target_dtype, jnp.inexact)
    y = self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=jnp.nan
        if target_dtype == jnp.float16
        else 32768,
        test_receptive_field=test_receptive_field,
    )
    self.assertEmpty(l.variables)
    self.assertEqual(y.values.dtype, target_dtype)


class ApplyShardingTest(test_utils.SequenceLayerTest):

  def test_basic(self):
    key = jax.random.PRNGKey(1234)
    x_original = test_utils.random_sequence(2, 3, 5)

    # Run with a mesh and under jit to verify that sharding annotations are
    # correctly applied.
    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            (1, 1, 1, 1),
            devices=jax.local_devices(),
        ),
        ('replica', 'data', 'seq', 'model'),
    )
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    # Replicate x_original on all shards of the mesh.
    x_values_sharded = jax.device_put(x_original.values, replicated_sharding)
    x_mask_sharded = jax.device_put(x_original.mask, replicated_sharding)
    x_sharded = type(x_original)(values=x_values_sharded, mask=x_mask_sharded)

    l = simple.ApplySharding.Config(
        (None, 'data', 'model'), name='apply_sharding'
    ).make()
    with sharding_lib.use_mesh(mesh):
      l = self.init_and_bind_layer(key, l, x_sharded)

      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, 1)
      self.assertEqual(l.get_output_shape_for_sequence(x_sharded), (5,))
      self.assertEqual(l.name, 'apply_sharding')

      self.verify_contract(l, x_sharded, training=False)
      self.assertEmpty(l.variables)
      # TODO(rryan): Test sharding was applied.


class LambdaTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(True, False)
  def test_array_fn(self, mask_required: bool):
    def fn(v: jax.Array) -> jax.Array:
      if mask_required:
        # Change the masked status by adding 1.
        v = v + 1.0
      return v.reshape(v.shape + (1,)) > 0.5

    l = (
        simple.Lambda.Config(
            fn,
            mask_required=mask_required,
            expected_input_spec=types.ShapeDType((5,), jnp.float32),
            name='lambda',
        )
        .make()
        .bind({})
    )

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    # Output spec reflects the changed shape and dtype.
    x = test_utils.random_sequence(2, 3, 5)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 1))
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.bool_)
    self.assertEqual(l.name, 'lambda')
    y = self.verify_contract(
        l,
        x,
        training=False,
        # Receptive field test is not supported for bools.
        test_receptive_field=False,
    )
    self.assertEmpty(l.variables)
    self.assertSequencesClose(y, x.apply_values(fn).mask_invalid())

  @parameterized.parameters(True, False)
  def test_sequence_fn(self, mask_required: bool):
    def fn(x: types.Sequence) -> types.Sequence:
      if mask_required:
        # Change the masked status by adding 1.
        x = x.apply_values(lambda v: v + 1.0)
      return x.apply_values_masked(lambda v: v.reshape(v.shape + (1,)) > 0.5)

    l = (
        simple.Lambda.Config(
            fn,
            sequence_input=True,
            expected_input_spec=types.ShapeDType((5,), jnp.float32),
            name='lambda',
        )
        .make()
        .bind({})
    )

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    # Output spec reflects the changed shape and dtype.
    x = test_utils.random_sequence(2, 3, 5)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 1))
    self.assertEqual(l.get_output_dtype(x.dtype), jnp.bool_)
    self.assertEqual(l.name, 'lambda')
    y = self.verify_contract(
        l,
        x,
        training=False,
        # Receptive field test is not supported for bools.
        test_receptive_field=False,
    )
    self.assertEmpty(l.variables)
    self.assertSequencesClose(y, fn(x).mask_invalid())

  def test_invalid_input(self):
    """Input that does not match expected_input_spec raises ValueError."""

    def identity(v):
      return v

    l = (
        simple.Lambda.Config(
            identity,
            expected_input_spec=types.ShapeDType((5,), jnp.float32),
            name='lambda',
        )
        .make()
        .bind({})
    )

    x = test_utils.random_sequence(2, 3, 6)
    expected_msg = r"self\.name='lambda', self\.config\.fn=.*identity"
    with self.assertRaisesRegex(ValueError, expected_msg):
      l.get_output_spec(x.channel_spec)

    with self.assertRaisesRegex(ValueError, expected_msg):
      l.layer(x, training=False)

    l_no_validate = (
        simple.Lambda.Config(
            lambda v: v,
            expected_input_spec=types.ShapeDType((5,), jnp.float32),
            validate_input_spec=False,
            name='lambda_no_validate',
        )
        .make()
        .bind({})
    )
    self.assertEqual(
        l_no_validate.get_output_spec(x.channel_spec), x.channel_spec
    )
    y = l_no_validate.layer(x, training=False)
    self.assertSequencesClose(y, x.mask_invalid())

  def test_invalid_fn(self):
    """Functions that change the batch or time shape are invalid."""
    l = (
        simple.Lambda.Config(
            lambda v: v[:, :-1],
            expected_input_spec=types.ShapeDType((5,), jnp.float32),
            name='lambda',
        )
        .make()
        .bind({})
    )

    x = test_utils.random_sequence(2, 3, 5)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class CheckpointNameTest(test_utils.SequenceLayerTest):

  def test_basic(self):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = simple.CheckpointName.Config(
        checkpoint_name='test', name='checkpoint_name'
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'checkpoint_name')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    policy = jax.checkpoint_policies.save_only_these_names('test')

    @functools.partial(jax.checkpoint, policy=policy)
    def f(x: types.Sequence) -> types.Sequence:
      # Modify x so there's something to checkpoint.
      x = x.apply_values(jax.nn.sigmoid)
      return l.layer(x, training=False)

    # Check that the checkpoint name was applied:
    # TODO(rryan): Don't use private JAX APIs.
    self.assertLen(
        jax._src.ad_checkpoint.saved_residuals(f, x),
        1,
    )


class Downsample1DTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 3, 5), 2), ((2, 3, 5, 9), 3))
  def test_downsample1d(self, shape, rate):
    l = simple.Downsample1D.Config(rate, name='downsample_1d').make().bind({})

    self.assertEqual(l.block_size, rate)
    self.assertEqual(1 / l.output_ratio, rate)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.name, 'downsample_1d')
    self.assertEmpty(l.variables)

    x = test_utils.random_sequence(*shape)
    self.assertEqual(l.get_output_shape_for_sequence(x), x.channel_shape)
    y = self.verify_contract(l, x, training=False)
    self.assertAllEqual(x.values[:, ::rate], y.values)
    self.assertAllEqual(x.mask[:, ::rate], y.mask)

  @parameterized.parameters(2, 3, 4)
  def test_partially_valid_blocks_and_upsample_serial_latency(self, rate: int):
    l = simple.Downsample1D.Config(rate, name='downsample_1d').make().bind({})
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)

    # First block starts valid ([True, False, ...]); second block starts invalid
    # ([False, True, ...]); third block is partial length 1 ([True]).
    values = jnp.arange(2 * rate + 1, dtype=jnp.float32)[
        jnp.newaxis, :, jnp.newaxis
    ]
    block0_mask = [True] + [False] * (rate - 1)
    block1_mask = [False] + [True] * (rate - 1)
    mask = jnp.array([block0_mask + block1_mask + [True]], dtype=jnp.bool_)
    x = types.Sequence(values, mask)

    y_layer = l.layer(x, training=False)
    y_step, _, _ = utils.step_by_step_static(l, x, training=False)
    self.assertAllEqual(y_layer.mask, jnp.array([[True, False, True]]))
    self.assertAllEqual(y_step.mask, jnp.array([[True, False, True]]))
    self.assertAllEqual(
        y_layer.values,
        jnp.array([[[0.0], [float(rate)], [float(2 * rate)]]]),
    )
    self.assertAllEqual(y_step.values, y_layer.values)

    state = l.get_initial_state(1, x.channel_spec, training=False)
    y_b0, state = l.step(x[:, :rate], state, training=False)
    y_b1, state = l.step(x[:, rate : 2 * rate], state, training=False)
    self.assertAllEqual(y_b0.mask, jnp.array([[True]]))
    self.assertAllEqual(y_b1.mask, jnp.array([[False]]))
    self.assertAllEqual(y_b0.values, jnp.array([[[0.0]]]))
    self.assertAllEqual(y_b1.values, jnp.array([[[float(rate)]]]))

    serial = (
        combinators.Serial.Config([
            simple.Upsample1D.Config(rate),
            simple.Downsample1D.Config(rate),
        ])
        .make()
        .bind({})
    )
    self.assertEqual(serial.block_size, 1)
    self.assertEqual(serial.output_ratio, 1)
    self.assertEqual(serial.input_latency, 0)
    self.assertEqual(serial.output_latency, 0)
    x_serial = test_utils.random_sequence(2, 5, 4, random_mask=True)
    y_serial = self.verify_contract(serial, x_serial, training=False)
    self.assertSequencesEqual(y_serial, x_serial)


class Upsample1DTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(((2, 3, 5), 2), ((2, 3, 5, 9), 3))
  def test_upsample1d(self, shape, rate):
    l = simple.Upsample1D.Config(rate, name='upsample_1d').make().bind({})

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, rate)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.name, 'upsample_1d')
    self.assertEmpty(l.variables)

    x = test_utils.random_sequence(*shape)
    self.assertEqual(l.get_output_shape_for_sequence(x), x.channel_shape)
    y = self.verify_contract(l, x, training=False)
    for i in range(rate):
      self.assertAllEqual(x.values, y.values[:, i::rate])


class Upsample2DTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      ((2, 3, 5, 9), (2, 1)), ((2, 3, 5, 9), (2, 3)), ((2, 3, 5, 9), (1, 3))
  )
  def test_upsample2d(self, shape, rate):
    l = simple.Upsample2D.Config(rate, name='upsample_2d').make().bind({})

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, rate[0])
    self.assertTrue(l.supports_step)
    self.assertEqual(l.name, 'upsample_2d')
    self.assertEmpty(l.variables)

    x = test_utils.random_sequence(*shape)
    self.assertEqual(
        l.get_output_shape_for_sequence(x), (x.shape[2] * rate[1], x.shape[3])
    )
    y = self.verify_contract(l, x, training=False)
    for i, j in itertools.product(range(rate[0]), range(rate[1])):
      self.assertAllEqual(x.values, y.values[:, i :: rate[0], j :: rate[1], :])


class MaskInvalidTest(test_utils.SequenceLayerTest):

  def test_basic(self):
    x = test_utils.random_sequence(2, 15, 5)
    l = simple.MaskInvalid.Config(name='mask_invalid').make().bind({})

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'mask_invalid')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    x = x.mask_invalid(np.nan)
    self.assertIsInstance(x, types.Sequence)
    y = l.layer(x, training=False)
    self.assertIsInstance(y, types.MaskedSequence)
    self.assertSequencesEqual(x.mask_invalid(), y)


class ReduceTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      [
          {'layer_config': simple.Mean.Config()},
          {'layer_config': simple.Min.Config()},
          {'layer_config': simple.Max.Config()},
          {'layer_config': simple.Sum.Config()},
      ],
      [
          {'input_shape': (2, 3, 5), 'keepdims': False, 'axis': None},
          {'input_shape': (2, 3, 5), 'keepdims': False, 'axis': 2},
          {'input_shape': (2, 3, 5), 'keepdims': False, 'axis': -1},
          {'input_shape': (2, 3, 5), 'keepdims': False, 'axis': [2]},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': None},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': 2},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': 3},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': -1},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': -2},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': [2, 3]},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': [2, -1]},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': [-2, -1]},
          {'input_shape': (2, 3, 5, 9), 'keepdims': False, 'axis': [3, 2]},
          {'input_shape': (2, 3, 5, 9), 'keepdims': True, 'axis': None},
          {'input_shape': (2, 3, 5, 9), 'keepdims': True, 'axis': 3},
          {'input_shape': (2, 3, 5, 9), 'keepdims': True, 'axis': [3, 2]},
      ],
  )
  def test_reduce(self, layer_config, input_shape, keepdims, axis):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*input_shape)
    l = dataclasses.replace(
        layer_config, axis=axis, keepdims=keepdims, name='reduce'
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'reduce')
    self.assertEmpty(l.variables)

    y = self.verify_contract(l, x, training=False)
    if axis is None:
      jnp_axis = tuple(range(2, x.ndim))
    else:
      jnp_axis = axis

    if isinstance(layer_config, simple.Mean.Config):
      op = jnp.mean
    elif isinstance(layer_config, simple.Min.Config):
      op = jnp.min
    elif isinstance(layer_config, simple.Max.Config):
      op = jnp.max
    elif isinstance(layer_config, simple.Sum.Config):
      op = jnp.sum
    else:
      raise ValueError(f'Unknown layer config: {layer_config}')

    y_expected = x.apply_values(
        lambda v: op(v, axis=jnp_axis, keepdims=keepdims)
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected)

  @parameterized.product(
      layer_config=(
          simple.Mean.Config(),
          simple.Min.Config(),
          simple.Max.Config(),
          simple.Sum.Config(),
      ),
      axis=(0, 1, -2, -3),
  )
  def test_reduce_invalid_axis(self, layer_config, axis):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 5)
    l = dataclasses.replace(layer_config, axis=axis, name='reduce').make()
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)


class Has:
  """A simple `HAS(v)` matcher that tests whether something has `v` in it."""

  def __init__(self, value):
    self._v = value

  def __eq__(self, o):
    return self._v in o

  def __ne__(self, o):
    return not self == o

  def __repr__(self):
    return '<HAS(%r)>' % self._v


class Not:
  """Negates a matcher."""

  def __init__(self, matcher):
    self._matcher = matcher

  def __eq__(self, o):
    return self._matcher != o

  def __ne__(self, o):
    return not self == o

  def __repr__(self):
    return '<NOT(%r)>' % self._matcher


class LoggingTest(test_utils.SequenceLayerTest):

  @mock.patch.object(logging, 'info', wraps=logging.info)
  def test_logs_tensors(self, mock_logger):
    x = types.Sequence.from_values(jnp.asarray([[1.414, 2, 3, 4]]))
    state = types.Sequence.from_values(jnp.asarray([[1, 2.718, 3, 4]]))
    training = False
    constants = {
        'foo': jnp.asarray([[1, 2, 3.14, 4]]),
        'bar': np.asarray([[1, 2, 3, 4.2]]),
    }

    with self.subTest('prefix'):
      l = simple.Logging.Config(prefix='test string').make().bind({})
      l.layer(x, training=training, constants=constants)
      mock_logger.assert_called_with(Has('test string'))

    with self.subTest('specs_only'):
      l = simple.Logging.Config(dump_tensors=False).make().bind({})
      with self.subTest('layer'):
        l.layer(x, training=training, constants=constants)
        mock_logger.assert_called_with(Not(Has('1.414')))
        mock_logger.assert_called_with(Not(Has('3.14')))
        mock_logger.assert_called_with(Not(Has('4.2')))
        mock_logger.assert_called_with(Has('(1, 4)'))
        mock_logger.assert_called_with(Has('float32'))
      with self.subTest('get_initial_state'):
        l.get_initial_state(
            batch_size=x.shape[0],
            input_spec=x.channel_spec,
            training=training,
            constants=constants,
        )
        mock_logger.assert_called_with(Not(Has('3.14')))
        mock_logger.assert_called_with(Not(Has('4.2')))
        mock_logger.assert_called_with(Has('(1, 4)'))
        mock_logger.assert_called_with(Has('float32'))
      with self.subTest('step'):
        l.step(x, state, training=training, constants=constants)
        mock_logger.assert_called_with(Not(Has('1.414')))
        mock_logger.assert_called_with(Not(Has('2.718')))
        mock_logger.assert_called_with(Not(Has('3.14')))
        mock_logger.assert_called_with(Not(Has('4.2')))
        mock_logger.assert_called_with(Has('(1, 4)'))
        mock_logger.assert_called_with(Has('float32'))

    with self.subTest('dumps_tensors'):
      l = simple.Logging.Config(dump_tensors=True).make().bind({})
      with self.subTest('layer'):
        l.layer(x, training=training, constants=constants)
        mock_logger.assert_called_with(Has('1.414'))
        mock_logger.assert_called_with(Has('3.14'))
        mock_logger.assert_called_with(Has('4.2'))
      with self.subTest('get_initial_state'):
        l.get_initial_state(
            batch_size=x.shape[0],
            input_spec=x.channel_spec,
            training=training,
            constants=constants,
        )
        mock_logger.assert_called_with(Has('3.14'))
        mock_logger.assert_called_with(Has('4.2'))
      with self.subTest('step'):
        l.step(x, state, training=training, constants=constants)
        mock_logger.assert_called_with(Has('1.414'))
        mock_logger.assert_called_with(Has('2.718'))
        mock_logger.assert_called_with(Has('3.14'))
        mock_logger.assert_called_with(Has('4.2'))


class ArgmaxTest(test_utils.SequenceLayerTest):

  @parameterized.named_parameters(
      dict(
          testcase_name='float_input',
          input_array=np.array(
              [[[0.1, 0.2, 0.3]], [[0.3, 0.2, 0.1]]], dtype=np.float32
          ),
      ),
      dict(
          testcase_name='integer_input',
          input_array=np.array([[[1, 2, 3]], [[3, 2, 1]]], dtype=np.int32),
      ),
  )
  def test_argmax(self, input_array: jnp.ndarray):
    key = jax.random.PRNGKey(1234)
    x = types.Sequence.from_values(jnp.asarray(input_array))
    l = simple.Argmax.Config(name='argmax').make()
    l = self.init_and_bind_layer(key, l, x)

    y = l.layer(x, training=False)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), ())
    self.assertEqual(l.name, 'argmax')
    self.verify_contract(l, x, training=False, test_receptive_field=False)
    self.assertEmpty(l.variables)
    self.assertAllEqual(y.values, jnp.array([[2], [0]]))


class SqueezeTest(test_utils.SequenceLayerTest):

  @parameterized.named_parameters(
      dict(
          testcase_name='float_input',
          input_array=np.array(
              [[[3]]],
              dtype=np.float32,
          ),
          expected_output=np.array([[3]]),
      ),
      dict(
          testcase_name='int_input',
          input_array=np.array(
              [[[3]]],
              dtype=np.int32,
          ),
          expected_output=np.array([[3]], dtype=np.int32),
      ),
      dict(
          testcase_name='no_op_input',
          input_array=np.array(
              [[3]],
              dtype=np.float32,
          ),
          expected_output=np.array([[3]]),
      ),
      dict(
          testcase_name='input_with_extra_dims',
          input_array=np.array(
              [[[[[3], [4]]]]],
              dtype=np.float32,
          ),
          expected_output=np.array([[[3, 4]]]),
      ),
  )
  def test_squeeze(
      self, input_array: jnp.ndarray, expected_output: jnp.ndarray
  ):
    key = jax.random.PRNGKey(1234)
    x = types.Sequence.from_values(input_array)
    l = simple.Squeeze.Config(name='squeeze').make()
    l = self.init_and_bind_layer(key, l, x)

    _ = l.layer(x, training=False)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(
        l.get_output_shape_for_sequence(x), expected_output.shape[2:]
    )
    self.assertEqual(l.name, 'squeeze')
    test_receptive_field = jnp.issubdtype(input_array.dtype, jnp.inexact)
    self.verify_contract(
        l, x, training=False, test_receptive_field=test_receptive_field
    )
    self.assertEmpty(l.variables)

  @parameterized.parameters(
      ((2, 3, 1, 1, 1), 2, (1, 1)),
      ((2, 3, 1, 2, 1), -1, (1, 2)),
      ((2, 3, 1, 1, 1), (2,), (1, 1)),
      ((2, 3, 1, 2, 1), (-1,), (1, 2)),
      ((2, 3, 1, 2, 1), (2, -1), (2,)),
      ((2, 3, 1, 2, 1), None, (2,)),
  )
  def test_squeeze_axis(self, input_shape, axis, output_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*input_shape)
    l = simple.Squeeze.Config(axis=axis, name='squeeze').make()
    l = self.init_and_bind_layer(key, l, x)

    y = l.layer(x, training=False)

    expected_output = x.apply_values_masked(lambda v: jnp.squeeze(v, axis=axis))

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'squeeze')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)
    self.assertAllEqual(y.values, expected_output.values)


if __name__ == '__main__':
  test_utils.main()
