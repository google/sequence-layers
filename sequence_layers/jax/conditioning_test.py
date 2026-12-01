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

from typing import Any, override
from unittest import mock

from absl.testing import parameterized
import chex
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import conditioning
from sequence_layers.jax import meta
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import conditioning_behaviors as spec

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


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests JAX conditioning ModuleSpec conformance."""


class ConditioningTest(test_utils.SequenceLayerTest, spec.ConditioningTest):

  @override
  def conditioning_params(self, layer: Any) -> dict[str, Any]:
    unboxed = flax.core.meta.unbox(layer.variables)
    params = unboxed.get('params', {})
    if not params:
      return {}
    self.assertEqual(set(params.keys()), {'dense'})
    return dict(params['dense'])

  def test_subclass_custom_constants_key_output_dtype(self):
    class CustomKeyConditioning(conditioning.Conditioning):

      @override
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

  @parameterized.product(
      masked_conditioning=(False, True),
      proj_comb=(
          (IDENTITY, ADD),
          (LINEAR, ADD),
          (LINEAR_AFFINE, AFFINE),
      ),
  )
  def test_batch_broadcast_sequence_non_streaming(
      self, masked_conditioning, proj_comb
  ):
    projection, combination = proj_comb
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 6, 4, low_length=3)
    c = test_utils.random_sequence(1, 6, 4, low_length=4)
    if masked_conditioning:
      c = c.mask_invalid()
    constants = {'test': c}
    l = conditioning.Conditioning.Config(
        'test',
        projection,
        combination,
        streaming=False,
        name='conditioning',
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    y = self.verify_contract(
        l,
        x,
        training=False,
        pad_constants=True,
        constants=constants,
        test_batching=False,
    )
    y_dyn, _, _ = test_utils.utils.step_by_step_dynamic(
        l, x, training=False, constants=constants
    )
    self.assertSequencesClose(y, y_dyn.mask_invalid())

    if projection == IDENTITY and combination == ADD:
      s = utils.PositionCounterState(
          position=jnp.array([1, 3], dtype=jnp.int32)
      )
      y_het, s_next = l.step(x[:, :2], s, training=False, constants=constants)
      self.assertAllEqual(s_next.position, jnp.array([3, 5], dtype=jnp.int32))
      expected_vals = jnp.stack(
          [
              x.values[0, :2] + c.values[0, 1:3],
              x.values[1, :2] + c.values[0, 3:5],
          ],
          axis=0,
      )
      expected_mask = jnp.stack(
          [
              jnp.logical_and(x.mask[0, :2], c.mask[0, 1:3]),
              jnp.logical_and(x.mask[1, :2], c.mask[0, 3:5]),
          ],
          axis=0,
      )
      self.assertSequencesClose(
          y_het.mask_invalid(),
          types.Sequence(expected_vals, expected_mask).mask_invalid(),
      )

  @parameterized.parameters(
      ((2, 4, 3), (3, 4, 3)),
      ((1, 4, 3), (2, 4, 3)),
  )
  def test_incompatible_sequence_batch_size_raises(self, x_shape, c_shape):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*x_shape)
    c_valid = test_utils.random_sequence(1, x_shape[1], c_shape[2])
    c_bad = test_utils.random_sequence(*c_shape)
    l = conditioning.Conditioning.Config(
        'test', IDENTITY, ADD, streaming=False, name='conditioning'
    ).make()
    l = self.init_and_bind_layer(key, l, x, constants={'test': c_valid})
    with self.assertRaises(ValueError):
      l.layer(x, training=False, constants={'test': c_bad})
    state = l.get_initial_state(
        x_shape[0],
        x.channel_spec,
        training=False,
        constants={'test': c_bad},
    )
    with self.assertRaises(ValueError):
      l.step(x[:, :1], state, training=False, constants={'test': c_bad})

  @parameterized.parameters(
      (LINEAR, ADD),
      (LINEAR_AFFINE, AFFINE),
  )
  def test_kernel_init(self, projection, combination):
    key = jax.random.PRNGKey(1234)
    input_dim, cond_dim = 256, 128
    layer = conditioning.Conditioning.Config(
        conditioning_name='cond',
        projection=projection,
        combination=combination,
    ).make()
    x = test_utils.random_sequence(2, 4, input_dim)
    c = test_utils.random_sequence(2, 4, cond_dim)
    layer = self.init_and_bind_layer(key, layer, x, constants={'cond': c})
    kernel_boxed = layer.variables['params']['dense']['kernel']
    if hasattr(kernel_boxed, 'axes_types'):
      expected_axes_types = (
          (meta.AxisType.FANIN, None)
          if projection == LINEAR
          else (meta.AxisType.FANIN, None, None)
      )
      self.assertEqual(kernel_boxed.axes_types, expected_axes_types)
    kernel = flax.core.meta.unbox(kernel_boxed)
    expected_var = 1.0 / cond_dim
    self.assertAlmostEqual(
        float(jnp.var(kernel)), expected_var, delta=expected_var * 0.1
    )


class SequenceConditioningTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      (IDENTITY, ADD, (4,), (4,)),
      (IDENTITY, CONCAT, (4,), (4,)),
      (LINEAR, ADD, (4,), (6,)),
      (LINEAR, MUL, (4,), (6,)),
      (LINEAR, AFFINE_SHIFT, (4,), (6,)),
      (LINEAR, AFFINE_SCALE, (4,), (6,)),
      (LINEAR, CONCAT, (4,), (6,)),
      (LINEAR, CONCAT_BEFORE, (4,), (6,)),
      (LINEAR_AFFINE, AFFINE, (4,), (6,)),
  )
  def test_conditioning_sequence(
      self,
      projection,
      combination,
      input_channel_shape,
      condition_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time_len, num_steps = 2, 4, 8

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=projection,
        combination=combination,
    ).make()

    x = test_utils.random_sequence(batch_size, time_len, *input_channel_shape)
    c = test_utils.random_sequence(
        batch_size, time_len, *condition_channel_shape
    )
    constants = {'cond': c}

    layer = self.init_and_bind_layer(key, layer, x, constants=constants)
    self.verify_contract(
        layer,
        x,
        constants=constants,
        pad_constants=True,
        training=False,
    )

  @parameterized.parameters(
      (IDENTITY, ADD, (4,), (4,)),
      (LINEAR, ADD, (4,), (6,)),
      (LINEAR_AFFINE, AFFINE, (4,), (6,)),
  )
  def test_conditioning_sequence_streaming(
      self,
      projection,
      combination,
      input_channel_shape,
      condition_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time_len, num_steps = 2, 4, 8

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=projection,
        combination=combination,
        streaming=True,
    ).make()

    x = test_utils.random_sequence(batch_size, time_len, *input_channel_shape)
    c = test_utils.random_sequence(
        batch_size, time_len, *condition_channel_shape
    )
    constants = {'cond': c}

    layer = self.init_and_bind_layer(key, layer, x, constants=constants)
    self.verify_contract(
        layer,
        x,
        constants=constants,
        stream_constants=True,
        pad_constants=True,
        training=False,
    )

  @parameterized.parameters(
      (IDENTITY, ADD, (4,), (4,)),
      (LINEAR, ADD, (4,), (6,)),
      (LINEAR_AFFINE, AFFINE, (4,), (6,)),
  )
  def test_conditioning_tensor(
      self,
      projection,
      combination,
      input_channel_shape,
      condition_channel_shape,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time_len, num_steps = 2, 4, 8

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=projection,
        combination=combination,
    ).make()

    x = test_utils.random_sequence(batch_size, time_len, *input_channel_shape)
    c = jax.random.normal(
        key, (batch_size, *condition_channel_shape), dtype=jnp.float32
    )
    constants = {'cond': c}

    layer = self.init_and_bind_layer(key, layer, x, constants=constants)
    self.verify_contract(
        layer,
        x,
        constants=constants,
        training=False,
    )

  def test_step_dependent_computation(self):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    seqlen = 4
    num_steps = 6
    x_dim = 3
    c_dim = 5

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=LINEAR_AFFINE,
        combination=AFFINE,
        name='seq_cond',
    ).make()

    x = test_utils.random_sequence(batch_size, seqlen, x_dim)
    c = test_utils.random_sequence(batch_size, seqlen, c_dim)
    constants = {'cond': c}

    layer = self.init_and_bind_layer(key, layer, x, constants=constants)
    y = layer.layer(x, training=False, constants=constants)

    params = flax.core.meta.unbox(layer.variables)['params']
    kernel = params['kernel']
    bias = params['bias']

    # Compute expected output step-by-step
    ys = []
    for t in range(seqlen):
      x_t = x[:, t : t + 1]
      c_t = c[:, t : t + 1]
      w_t = kernel[t]  # [c_dim, 2, x_dim]
      b_t = bias[t]  # [2, x_dim]

      # c_t.values: [B, 1, c_dim]
      # proj: [B, 1, 2, x_dim]
      proj = (
          jnp.einsum('bti,ioj->btoj', c_t.values, w_t)
          + b_t[jnp.newaxis, jnp.newaxis]
      )
      scale = proj[:, :, 0, :] + 1.0
      shift = proj[:, :, 1, :]
      y_t_val = x_t.values * scale + shift
      ys.append(x_t.apply_values(lambda _, v=y_t_val: v))

    expected = types.Sequence.concatenate_sequences(ys).mask_invalid()
    self.assertSequencesClose(y, expected)

  def test_out_of_range(self):
    key = jax.random.PRNGKey(1234)
    num_steps = 6
    x_dim = 4
    c_dim = 3
    # Include one out of range step. All timesteps are valid so the out of
    # range step is NaN (invalid out of range steps are zeroed instead).
    x = test_utils.random_sequence(2, num_steps + 1, x_dim)
    x = types.Sequence(x.values, jnp.ones_like(x.mask))
    c = test_utils.random_sequence(2, num_steps + 1, c_dim)
    c = types.Sequence(c.values, jnp.ones_like(c.mask))
    constants = {'cond': c}

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=LINEAR,
        combination=ADD,
    ).make()
    layer = self.init_and_bind_layer(key, layer, x, constants=constants)

    y = layer.layer(x, training=False, constants=constants)
    y_step, _, _ = utils.step_by_step_dynamic(
        layer, x, training=False, constants=constants
    )

    # The final step is all NaN since it's out of range.
    self.assertAllEqual(jnp.isnan(y.values[0, -1, :]), True)
    self.assertAllEqual(jnp.isnan(y_step.values[0, -1, :]), True)

    # Steps in range are not NaN.
    self.assertAllEqual(jnp.isnan(y.values[0, :-1, :]), False)
    self.assertAllEqual(jnp.isnan(y_step.values[0, :-1, :]), False)

  def test_zero_init_affine(self):
    key = jax.random.PRNGKey(1234)
    num_steps = 8
    x = test_utils.random_sequence(2, 4, 5)
    c = jax.random.normal(key, (2, 3))
    constants = {'cond': c}

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=LINEAR_AFFINE,
        combination=AFFINE,
        kernel_init=nn.initializers.zeros_init(),
        bias_init=nn.initializers.zeros_init(),
        affine_scale_offset=1.0,
    ).make()
    layer = self.init_and_bind_layer(key, layer, x, constants=constants)
    y = layer.layer(x, training=False, constants=constants)
    self.assertSequencesClose(y, x)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True, compute=False),
      proj_comb=(
          (LINEAR, ADD),
          (LINEAR_AFFINE, AFFINE),
      ),
  )
  def test_dtypes(self, param_dtype, input_dtype, proj_comb):
    projection, combination = proj_comb
    key = jax.random.PRNGKey(1234)
    batch_size, time_len = 2, 4
    num_steps = 8
    x_dim, c_dim = 4, 6
    x = test_utils.random_sequence(
        batch_size, time_len, x_dim, dtype=input_dtype
    )
    c = jax.random.normal(key, (batch_size, c_dim), dtype=input_dtype)
    constants = {'cond': c}

    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=projection,
        combination=combination,
        param_dtype=param_dtype,
    ).make()
    layer = self.init_and_bind_layer(key, layer, x, constants=constants)

    self.verify_contract(
        layer,
        x,
        constants=constants,
        training=False,
        **test_utils.get_grad_tols(layer, x, param_dtype, input_dtype),
    )

  @parameterized.parameters(
      (LINEAR, ADD),
      (LINEAR_AFFINE, AFFINE),
  )
  def test_kernel_init(self, projection, combination):
    key = jax.random.PRNGKey(1234)
    num_steps, input_dim, cond_dim = 16, 256, 128
    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=projection,
        combination=combination,
    ).make()
    x = test_utils.random_sequence(2, 4, input_dim)
    c = test_utils.random_sequence(2, 4, cond_dim)
    layer = self.init_and_bind_layer(key, layer, x, constants={'cond': c})
    kernel_boxed = layer.variables['params']['kernel']
    if hasattr(kernel_boxed, 'axes_types'):
      expected_axes_types = (
          (meta.AxisType.CHANNEL, meta.AxisType.FANIN, None)
          if projection == LINEAR
          else (meta.AxisType.CHANNEL, meta.AxisType.FANIN, None, None)
      )
      self.assertEqual(kernel_boxed.axes_types, expected_axes_types)
    if hasattr(kernel_boxed, 'projectable'):
      self.assertTrue(kernel_boxed.projectable)
    kernel = flax.core.meta.unbox(kernel_boxed)
    expected_var = 1.0 / cond_dim
    self.assertAlmostEqual(
        float(jnp.var(kernel)), expected_var, delta=expected_var * 0.1
    )

  def test_out_of_bounds_padding_finite_grads(self):
    num_steps, seq_len, x_dim, c_dim = 4, 6, 5, 3
    key = jax.random.PRNGKey(1234)
    x = types.Sequence.from_lengths(
        jax.random.normal(key, (2, seq_len, x_dim)), jnp.array([2, 4])
    ).mask_invalid()
    c = jax.random.normal(key, (2, c_dim))
    constants = {'cond': c}
    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=LINEAR,
        combination=ADD,
    ).make()
    layer = self.init_and_bind_layer(key, layer, x, constants=constants)

    y = layer.layer(x, training=False, constants=constants)
    y_step, _, _ = utils.step_by_step_static(
        layer, x, training=False, constants=constants
    )
    # Padded timesteps past num_steps are 0 rather than NaN.
    self.assertAllEqual(jnp.isfinite(y.values), True)
    self.assertAllEqual(jnp.isfinite(y_step.values), True)

    variables = layer.variables

    def loss(params):
      out = layer.apply(
          {**variables, 'params': params},
          x,
          training=False,
          constants=constants,
          method=layer.layer,
      )
      assert isinstance(out, types.Sequence)
      return jnp.sum(out.mask_invalid().values)

    grads = jax.grad(loss)(variables['params'])
    for leaf in jax.tree.leaves(grads):
      self.assertAllEqual(jnp.isfinite(leaf), True)

    # Valid timesteps past num_steps still emit NaN.
    x_valid_oob = types.Sequence.from_lengths(
        jnp.ones((1, seq_len, x_dim)), jnp.array([5])
    ).mask_invalid()
    y_valid_oob = layer.layer(
        x_valid_oob, training=False, constants={'cond': c[:1]}
    )
    self.assertAllEqual(jnp.isnan(y_valid_oob.values[0, :num_steps]), False)
    self.assertAllEqual(jnp.isnan(y_valid_oob.values[0, 4]), True)
    self.assertAllEqual(y_valid_oob.values[0, 5], 0.0)

  def test_rejects_one_step_conditioning_sequence(self):
    key = jax.random.PRNGKey(1234)
    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=8,
        projection=LINEAR,
        combination=ADD,
    ).make()
    x = test_utils.random_sequence(2, 4, 4)
    c = test_utils.random_sequence(2, 1, 6)
    with self.assertRaisesRegex(ValueError, 'must match the input time'):
      self.init_and_bind_layer(key, layer, x, constants={'cond': c})

  def test_empty_batch(self):
    key = jax.random.PRNGKey(1234)
    num_steps, time_len, x_dim, c_dim = 8, 4, 4, 6
    layer = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=LINEAR,
        combination=ADD,
    ).make()
    x = types.MaskedSequence(
        jnp.zeros((0, time_len, x_dim), dtype=jnp.float32),
        jnp.ones((0, time_len), dtype=jnp.bool_),
    )
    c = types.MaskedSequence(
        jnp.zeros((0, time_len, c_dim), dtype=jnp.float32),
        jnp.ones((0, time_len), dtype=jnp.bool_),
    )
    constants = {'cond': c}
    layer = self.init_and_bind_layer(key, layer, x, constants=constants)
    y_layer = layer.layer(x, training=False, constants=constants)
    y_step, _, _ = utils.step_by_step_dynamic(
        layer, x, training=False, constants=constants
    )
    self.assertEqual(y_layer.shape, (0, time_len, x_dim))
    self.assertEqual(y_step.shape, (0, time_len, x_dim))

  def test_kernel_init_kwargs(self):
    key = jax.random.PRNGKey(1234)
    num_steps, input_dim, cond_dim = 16, 256, 128
    config = conditioning.SequenceConditioning.Config(
        conditioning_name='cond',
        num_steps=num_steps,
        projection=LINEAR,
        combination=ADD,
        use_bias=False,
        projectable=False,
        kernel_init_kwargs=flax.core.FrozenDict({
            'tag_a': 'custom_val',
            'tag_b': 123,
        }),
    )
    self.assertIsInstance(hash(config), int)
    config = config.copy()
    layer = config.make()
    x = test_utils.random_sequence(2, 4, input_dim)
    c = test_utils.random_sequence(2, 4, cond_dim)
    with mock.patch.object(utils, 'shard_initializer') as mock_shard:
      mock_shard.side_effect = lambda init, sharding, **kwargs: init
      layer.init(key, x, training=False, constants={'cond': c})
      mock_shard.assert_called_once()
      _, kwargs = mock_shard.call_args
      self.assertFalse(kwargs['projectable'])
      self.assertEqual(kwargs['tag_a'], 'custom_val')
      self.assertEqual(kwargs['tag_b'], 123)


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
