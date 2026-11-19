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
"""Tests for position layers."""

from absl.testing import parameterized
import chex
import flax
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import dense
from sequence_layers.jax import position as position_lib
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types


def _expected_sinusoidal_signal(
    positions: np.ndarray | jax.Array,
    channels: int,
    min_timescale: float,
    max_timescale: float,
    scale: float = 1.0,
) -> np.ndarray:
  """Computes reference [batch, time, channels] sinusoidal timing signals.

  Args:
    positions: [batch, time] array of timestep indices.
    channels: Number of sinusoidal timing channels to generate.
    min_timescale: Minimum timescale for frequency computation.
    max_timescale: Maximum timescale for frequency computation.
    scale: Multiplicative scale factor applied to the signals.

  Returns:
    An ndarray of shape [batch, time, channels] with sinusoidal timing signals.
  """
  positions = np.asarray(positions, dtype=np.float32)
  num_timescales = channels // 2
  log_inc = np.log(float(max_timescale) / float(min_timescale)) / max(
      num_timescales - 1, 1
  )
  inv_timescales = min_timescale * np.exp(
      np.arange(num_timescales, dtype=np.float32) * -log_inc
  )
  scaled_time = positions[:, :, np.newaxis] * inv_timescales
  signal = np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=-1)
  if channels % 2:
    signal = np.pad(signal, ((0, 0), (0, 0), (0, 1)))
  return signal * np.float32(scale)


class AddTimingSignalTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(3,),
          axes=None,
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=False,
          channel_shape=(3,),
          axes=None,
      ),
      dict(
          min_timescale=10.0,
          max_timescale=1.0e5,
          trainable_scale=False,
          channel_shape=(3,),
          axes=0,
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(5, 9),
          axes=(1,),
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(5, 9, 3),
          axes=[1, 2],
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(5, 9),
          axes=(1,),
          only_advance_position_for_valid_timesteps=False,
      ),
  )
  def test_basic(
      self,
      min_timescale,
      max_timescale,
      trainable_scale,
      channel_shape,
      axes,
      only_advance_position_for_valid_timesteps=True,
  ):
    key = jax.random.PRNGKey(1234)
    layer_module = position_lib.AddTimingSignal.Config(
        min_timescale=min_timescale,
        max_timescale=max_timescale,
        trainable_scale=trainable_scale,
        axes=axes,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
        name='add_timing_signal',
    ).make()

    batch_size = 8
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    layer = self.init_and_bind_layer(key, layer_module, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'add_timing_signal')
    self.assertEqual(layer.get_output_shape_for_sequence(x), x.shape[2:])

    unboxed_variables = flax.core.meta.unbox(layer.variables)
    if trainable_scale:
      chex.assert_trees_all_equal(
          unboxed_variables,
          {'params': {'scale': jnp.ones([])}},
      )
      layer = self.init_and_bind_layer(
          key, layer_module, x, randomize_weights=True
      )
      scale = float(flax.core.meta.unbox(layer.variables)['params']['scale'])
      self.assertNotAlmostEqual(scale, 1.0)
    else:
      self.assertEmpty(jax.tree_util.tree_leaves(unboxed_variables))
      scale = 1.0

    target_shape = utils.match_shape_along_axes(channel_shape, axes=axes)
    for time in range(13 * layer.block_size, 15 * layer.block_size):
      # Test non-contiguous masks to demonstrate that
      # only_advance_position_for_valid_timesteps works.
      x = test_utils.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=True,
      )
      self.verify_contract(
          layer, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
      )
      y_raw = layer.layer(x, training=False)
      positions = utils.PositionCounterState.layer_positions(
          x.mask,
          only_advance_for_valid=only_advance_position_for_valid_timesteps,
      )
      expected_signal = _expected_sinusoidal_signal(
          positions,
          int(np.prod(target_shape)),
          min_timescale,
          max_timescale,
          scale=scale,
      )
      expected_signal = expected_signal.reshape(
          (*positions.shape[:2], *target_shape)
      )
      self.assertAllClose(
          y_raw.values,
          x.values + expected_signal.astype(x.dtype),
          atol=1e-5,
          rtol=1e-5,
      )

  @parameterized.parameters(
      dict(channel_shape=(2, 3), axes=-1, normalized_axes=(1,)),
      dict(channel_shape=(2, 3, 5), axes=[0, 2], normalized_axes=(0, 2)),
  )
  def test_timing_signal_along_axes(self, channel_shape, axes, normalized_axes):
    key = jax.random.PRNGKey(1234)
    layer = position_lib.AddTimingSignal.Config(
        axes=axes,
        name='add_timing_signal',
    ).make()

    batch_size = 2
    seq_len = 3
    inputs = types.Sequence.from_values(
        jnp.zeros((batch_size, seq_len, *channel_shape))
    )
    layer = self.init_and_bind_layer(key, layer, inputs)
    outputs = layer(inputs, training=False)
    outputs = np.asarray(outputs.values[0, -1])

    channel_dims = len(channel_shape)

    with self.subTest('equal_along_broadcasted_axes'):
      broadcast_slice_0 = tuple(
          slice(None) if axis in normalized_axes else 0
          for axis in range(channel_dims)
      )
      broadcast_slice_1 = tuple(
          slice(None) if axis in normalized_axes else 1
          for axis in range(channel_dims)
      )
      self.assertAllEqual(
          outputs[broadcast_slice_0], outputs[broadcast_slice_1]
      )

    with self.subTest('not_equal_over_all_axes'):
      complementary_slice_0 = tuple(
          0 if axis in normalized_axes else slice(None)
          for axis in range(channel_dims)
      )
      complementary_slice_1 = tuple(
          1 if axis in normalized_axes else slice(None)
          for axis in range(channel_dims)
      )
      self.assertNotAllEqual(
          outputs[complementary_slice_0], outputs[complementary_slice_1]
      )

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      trainable_scale=(False, True),
  )
  def test_dtypes(
      self,
      param_dtype,
      input_dtype,
      trainable_scale,
  ):
    channel_shape = (2, 3)
    min_timescale = 1.0
    max_timescale = 1.0e4
    key = jax.random.PRNGKey(1234)
    l = position_lib.AddTimingSignal.Config(
        min_timescale=min_timescale,
        max_timescale=max_timescale,
        trainable_scale=trainable_scale,
        param_dtype=param_dtype,
        name='add_timing_signal',
    ).make()

    batch_size = 2
    x = test_utils.random_sequence(
        batch_size, 1, *channel_shape, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    unboxed_variables = flax.core.meta.unbox(l.variables)
    if trainable_scale:
      chex.assert_trees_all_equal_shapes_and_dtypes(
          unboxed_variables,
          {
              'params': {
                  'scale': jnp.zeros([], dtype=param_dtype),
              }
          },
      )
    else:
      self.assertEmpty(jax.tree_util.tree_leaves(unboxed_variables))

    for time in range(13 * l.block_size, 15 * l.block_size):
      x = test_utils.random_sequence(
          batch_size, time, *channel_shape, dtype=input_dtype
      )
      self.verify_contract(
          l,
          x,
          training=False,
          **test_utils.get_grad_tols(l, x, param_dtype, input_dtype),
      )


class ConcatTimingSignalTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      dict(
          channel_shape=(),
          channels=4,
          expected_output_shape=(5,),
          trainable_scale=False,
          only_advance_position_for_valid_timesteps=True,
      ),
      dict(
          channel_shape=(2,),
          channels=4,
          expected_output_shape=(6,),
          trainable_scale=True,
          only_advance_position_for_valid_timesteps=True,
      ),
      dict(
          channel_shape=(2,),
          channels=5,
          expected_output_shape=(7,),
          min_timescale=10.0,
          max_timescale=1.0e5,
          trainable_scale=False,
          only_advance_position_for_valid_timesteps=False,
      ),
      dict(
          channel_shape=(2, 6),
          channels=4,
          expected_output_shape=(2, 10),
          trainable_scale=True,
          only_advance_position_for_valid_timesteps=True,
      ),
      dict(
          channel_shape=(2, 6),
          channels=4,
          expected_output_shape=(2, 10),
          trainable_scale=False,
          only_advance_position_for_valid_timesteps=False,
      ),
  )
  def test_basic(
      self,
      channel_shape,
      channels,
      expected_output_shape,
      trainable_scale,
      only_advance_position_for_valid_timesteps,
      min_timescale=1.0,
      max_timescale=1.0e4,
  ):
    key = jax.random.PRNGKey(1234)
    layer_module = position_lib.ConcatTimingSignal.Config(
        channels=channels,
        min_timescale=min_timescale,
        max_timescale=max_timescale,
        trainable_scale=trainable_scale,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
        name='concat_timing_signal',
    ).make()

    batch_size = 4
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    layer = self.init_and_bind_layer(key, layer_module, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'concat_timing_signal')
    self.assertEqual(
        layer.get_output_shape_for_sequence(x), expected_output_shape
    )

    unboxed_variables = flax.core.meta.unbox(layer.variables)
    if trainable_scale:
      chex.assert_trees_all_equal(
          unboxed_variables,
          {'params': {'scale': jnp.ones([])}},
      )
      layer = self.init_and_bind_layer(
          key, layer_module, x, randomize_weights=True
      )
      scale = float(flax.core.meta.unbox(layer.variables)['params']['scale'])
      self.assertNotAlmostEqual(scale, 1.0)
    else:
      self.assertEmpty(jax.tree_util.tree_leaves(unboxed_variables))
      scale = 1.0

    for time in range(5, 8):
      x = test_utils.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
      )
      self.verify_contract(
          layer, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
      )
      y_raw = layer.layer(x, training=False)
      # Input features are preserved in the leading slice of the final axis,
      # and scaled sinusoidal timing signals are broadcast-concatenated onto
      # the trailing slice.
      input_inner_dim = channel_shape[-1] if channel_shape else 1
      x_expanded = x.values[..., jnp.newaxis] if not channel_shape else x.values
      self.assertAllClose(y_raw.values[..., :input_inner_dim], x_expanded)
      positions = utils.PositionCounterState.layer_positions(
          x.mask,
          only_advance_for_valid=only_advance_position_for_valid_timesteps,
      )
      raw_signal = _expected_sinusoidal_signal(
          positions,
          channels,
          min_timescale,
          max_timescale,
          scale=scale,
      ).astype(x.dtype)
      raw_signal = raw_signal.reshape(
          (*raw_signal.shape[:2], *((1,) * len(channel_shape[:-1])), channels)
      )
      expected_signal = np.broadcast_to(
          raw_signal,
          (batch_size, time, *channel_shape[:-1], channels),
      )
      self.assertAllClose(
          y_raw.values[..., input_inner_dim:],
          expected_signal,
          atol=1e-5,
          rtol=1e-5,
      )

  def test_only_advance_position_for_valid_timesteps(self):
    layer = (
        position_lib.ConcatTimingSignal.Config(
            channels=4,
            only_advance_position_for_valid_timesteps=True,
            name='concat_timing_signal',
        )
        .make()
        .bind({})
    )

    x = types.Sequence(
        jax.random.normal(jax.random.PRNGKey(1234), (3, 3, 2)),
        jnp.asarray(
            [[False, True, True], [True, False, True], [True, True, False]]
        ),
    ).mask_invalid()

    y = layer.layer(x, training=False).mask_invalid()
    self.assertSequencesClose(
        y[0:1, 1:],
        layer.layer(x[0:1, 1:], training=False),
    )
    self.assertSequencesClose(
        types.Sequence.concatenate_sequences([y[1:2, :1], y[1:2, 2:]]),
        layer.layer(
            types.Sequence.concatenate_sequences([x[1:2, :1], x[1:2, 2:]]),
            training=False,
        ),
    )
    self.assertSequencesClose(
        y[2:3, :-1],
        layer.layer(x[2:3, :-1], training=False),
    )

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      trainable_scale=(False, True),
  )
  def test_dtypes(self, param_dtype, input_dtype, trainable_scale):
    channel_shape = (2, 3)
    key = jax.random.PRNGKey(1234)
    layer_module = position_lib.ConcatTimingSignal.Config(
        channels=4,
        trainable_scale=trainable_scale,
        param_dtype=param_dtype,
        name='concat_timing_signal',
    ).make()

    batch_size = 2
    x = test_utils.random_sequence(
        batch_size, 1, *channel_shape, dtype=input_dtype
    )
    layer = self.init_and_bind_layer(
        key, layer_module, x, randomize_weights=trainable_scale
    )
    unboxed_variables = flax.core.meta.unbox(layer.variables)
    if trainable_scale:
      chex.assert_trees_all_equal_shapes_and_dtypes(
          unboxed_variables,
          {'params': {'scale': jnp.zeros([], dtype=param_dtype)}},
      )
    else:
      self.assertEmpty(jax.tree_util.tree_leaves(unboxed_variables))

    for time in range(6, 8):
      x = test_utils.random_sequence(
          batch_size, time, *channel_shape, dtype=input_dtype
      )
      self.verify_contract(
          layer,
          x,
          training=False,
          **test_utils.get_grad_tols(layer, x, param_dtype, input_dtype),
      )

  def test_invalid_inputs(self):
    layer = position_lib.ConcatTimingSignal.Config(channels=4).make().bind({})
    x_valid = test_utils.random_sequence(2, 4, 3)
    state = layer.get_initial_state(2, x_valid.channel_spec, training=False)

    x_int = test_utils.random_sequence(2, 4, 3, dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      layer.get_initial_state(2, x_int.channel_spec, training=False)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      layer.step(x_int, state, training=False)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      layer.layer(x_int, training=False)

    for bad_channels in (0, -2):
      with self.assertRaisesRegex(ValueError, 'channels'):
        position_lib.ConcatTimingSignal.Config(channels=bad_channels)


class ApplyRotaryPositionalEncodingTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      max_wavelength=(1.0e4, 1.0e5),
      channel_shape=((4,), (3, 6)),
      only_advance_position_for_valid_timesteps=(False, True),
      interleaved=(False, True),
  )
  def test_basic(
      self,
      max_wavelength,
      channel_shape,
      only_advance_position_for_valid_timesteps,
      interleaved,
  ):
    key = jax.random.PRNGKey(1234)
    l = position_lib.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=max_wavelength,
        only_advance_position_for_valid_timesteps=only_advance_position_for_valid_timesteps,
        interleaved=interleaved,
        name='rope',
    ).make()

    batch_size = 2
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'rope')
    self.assertEqual(l.get_output_shape_for_sequence(x), x.shape[2:])
    self.assertEmpty(jax.tree_util.tree_leaves(l.variables))

    for time in range(13 * l.block_size, 15 * l.block_size):
      x = test_utils.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
      )
      self.verify_contract(l, x, training=False)

  @parameterized.product(
      test_utils.standard_dtype_configs(input=True),
      only_advance_position_for_valid_timesteps=(False, True),
      positions_in_at_least_fp32=(False, True),
  )
  def test_dtypes(
      self,
      input_dtype,
      only_advance_position_for_valid_timesteps,
      positions_in_at_least_fp32,
  ):
    max_wavelength = 1.0e4
    channel_shape = (2,)
    key = jax.random.PRNGKey(1234)
    l = position_lib.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=max_wavelength,
        only_advance_position_for_valid_timesteps=only_advance_position_for_valid_timesteps,
        positions_in_at_least_fp32=positions_in_at_least_fp32,
        name='rope',
    ).make()

    batch_size = 2
    x = test_utils.random_sequence(
        batch_size, 1, *channel_shape, dtype=input_dtype
    )
    l = self.init_and_bind_layer(key, l, x)
    for time in range(13 * l.block_size, 15 * l.block_size):
      x = test_utils.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
          dtype=input_dtype,
      )
      self.verify_contract(l, x, training=False)

  def test_only_advance_position_for_valid_timesteps(self):
    l = (
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e5,
            only_advance_position_for_valid_timesteps=True,
            name='rope',
        )
        .make()
        .bind({})
    )

    x = types.Sequence(
        jax.random.normal(jax.random.PRNGKey(1234), (3, 3, 6)),
        jnp.asarray(
            [[False, True, True], [True, False, True], [True, True, False]]
        ),
    ).mask_invalid()

    y = l.layer(x, training=False)

    # Verify the layer ignores invalid timesteps by showing the output is equal
    # to processing a sequence without the invalid timesteps.
    self.assertSequencesEqual(
        y[0:1, 1:],
        l.layer(x[0:1, 1:], training=False),
    )
    self.assertSequencesEqual(
        types.Sequence.concatenate_sequences([y[1:2, :1], y[1:2, 2:]]),
        l.layer(
            types.Sequence.concatenate_sequences([x[1:2, :1], x[1:2, 2:]]),
            training=False,
        ),
    )
    self.assertSequencesEqual(
        y[2:3, :-1],
        l.layer(x[2:3, :-1], training=False),
    )

  def test_external_positions(self):
    key = jax.random.PRNGKey(1234)
    l = position_lib.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=1.0e4,
        only_advance_position_for_valid_timesteps=False,
        positions_name='positions',
        name='rope',
    ).make()

    x = test_utils.random_sequence(1, 5, 8, random_lengths=False)
    x = types.Sequence.concatenate_sequences([x, x])
    constants = {
        'positions': types.Sequence.from_values(jnp.arange(10)[jnp.newaxis] % 5)
    }
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'rope')
    self.assertEqual(l.get_output_shape_for_sequence(x), x.shape[2:])
    self.assertEmpty(jax.tree_util.tree_leaves(l.variables))
    y = self.verify_contract(
        l,
        x,
        constants=constants,
        training=False,
        stream_constants=True,
        pad_constants=True,
    )
    # Since the positions repeat, the first half should equal the second half.
    self.assertSequencesEqual(y[:, :5], y[:, 5:])

  def test_error_only_advance_position_for_valid_timesteps_and_external_positions(
      self,
  ):
    with self.assertRaises(ValueError):
      key = jax.random.PRNGKey(1234)
      l = position_lib.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=1.0e4,
          positions_name='positions',
          only_advance_position_for_valid_timesteps=True,
          name='rope',
      ).make()
      x = test_utils.random_sequence(1, 5, 8, random_lengths=False)
      x = types.Sequence.concatenate_sequences([x, x])
      constants = {
          'positions': types.Sequence.from_values(
              jnp.arange(10)[jnp.newaxis] % 5
          )
      }
      self.init_and_bind_layer(key, l, x, constants=constants)

  @parameterized.product(
      position_offset=(-8.0, 2.5),
      position_scale=(0.5, 4.0),
      only_advance_position_for_valid_timesteps=(False, True),
  )
  def test_position_offset_and_scale_contract(
      self,
      position_offset,
      position_scale,
      only_advance_position_for_valid_timesteps,
  ):
    key = jax.random.PRNGKey(1234)
    l = position_lib.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=1.0e4,
        only_advance_position_for_valid_timesteps=only_advance_position_for_valid_timesteps,
        position_offset=position_offset,
        position_scale=position_scale,
        name='rope',
    ).make()

    batch_size = 2
    channel_shape = (3, 6)
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    l = self.init_and_bind_layer(key, l, x)
    for time in range(13, 15):
      x = test_utils.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
      )
      self.verify_contract(l, x, training=False)

  def test_position_offset_and_scale_values(self):
    base_rope = (
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
        )
        .make()
        .bind({})
    )
    offset_rope = (
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
            position_offset=3.0,
        )
        .make()
        .bind({})
    )
    x = test_utils.random_sequence(2, 8, 6, random_lengths=False)
    self.assertSequencesClose(
        offset_rope.layer(x[:, 3:], training=False),
        base_rope.layer(x, training=False)[:, 3:],
    )

    scaled_offset_rope = (
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
            position_offset=-2.0,
            position_scale=4.0,
        )
        .make()
        .bind({})
    )
    v = jax.random.normal(jax.random.PRNGKey(0), (2, 1, 6))
    repeated = types.Sequence.from_values(jnp.repeat(v, 5, axis=1))
    y_scaled = scaled_offset_rope.layer(repeated, training=False)
    y_base = base_rope.layer(repeated, training=False)
    # At index 2, `(2 - 2) * 4 = 0`, so RoPE applies the identity rotation.
    self.assertSequencesClose(y_scaled[:, 2:3], types.Sequence.from_values(v))
    # At index 3, `(3 - 2) * 4 = 4`, matching index 4 of unscaled RoPE.
    self.assertSequencesClose(y_scaled[:, 3:4], y_base[:, 4:5])

  @parameterized.parameters(
      dict(channel_shape=(6,), axis=-1),
      dict(channel_shape=(4, 6), axis=-2),
      dict(channel_shape=(4, 6), axis=2),
  )
  def test_interleaved_matches_channel_permutation(self, channel_shape, axis):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 7, *channel_shape, random_mask=True)
    interleaved_layer = self.init_and_bind_layer(
        key,
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            axis=axis,
            interleaved=True,
            name='rope_interleaved',
        ).make(),
        x,
    )
    split_layer = self.init_and_bind_layer(
        key,
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            axis=axis,
            interleaved=False,
            name='rope_split',
        ).make(),
        x,
    )

    y_interleaved = self.verify_contract(interleaved_layer, x, training=False)

    resolved_axis = axis + x.ndim if axis < 0 else axis
    axis_dim = x.shape[resolved_axis]
    perm = jnp.concatenate(
        [jnp.arange(0, axis_dim, 2), jnp.arange(1, axis_dim, 2)]
    )
    inv_perm = jnp.argsort(perm)
    x_permuted = x.apply_values(lambda v: jnp.take(v, perm, axis=resolved_axis))
    y_split = split_layer.layer(x_permuted, training=False).apply_values(
        lambda v: jnp.take(v, inv_perm, axis=resolved_axis)
    )
    self.assertSequencesClose(y_interleaved, y_split)


class ProvidePositionsTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      only_advance_position_for_valid_timesteps=(False, True),
      channel_shape=((4,), (3, 6)),
  )
  def test_matches_per_layer_positions(
      self, only_advance_position_for_valid_timesteps, channel_shape
  ):
    """Two RoPE layers with provided positions match two with own counters."""
    key = jax.random.PRNGKey(1234)

    def rope(positions_name):
      return position_lib.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=1.0e4,
          only_advance_position_for_valid_timesteps=(
              only_advance_position_for_valid_timesteps
              and positions_name is None
          ),
          positions_name=positions_name,
      )

    reference = combinators.Serial.Config([rope(None), rope(None)]).make()
    shared = position_lib.ProvidePositions.Config(
        combinators.Serial.Config([rope('positions'), rope('positions')]),
        positions_name='positions',
        only_advance_position_for_valid_timesteps=only_advance_position_for_valid_timesteps,
        name='provide_positions',
    ).make()

    batch_size = 2
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    reference = self.init_and_bind_layer(key, reference, x)
    shared = self.init_and_bind_layer(key, shared, x)
    self.assertEqual(shared.block_size, 1)
    self.assertEqual(shared.output_ratio, 1)
    self.assertEqual(shared.name, 'provide_positions')
    self.assertEmpty(jax.tree_util.tree_leaves(shared.variables))

    for time in range(13, 15):
      x = test_utils.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
      )
      y = self.verify_contract(shared, x, training=False)
      self.assertSequencesClose(y, reference.layer(x, training=False))

  @parameterized.parameters('dense', None)
  def test_child_parameters_unchanged(self, child_name):
    """Wrapping a layer keeps its parameters at the same path."""
    key = jax.random.PRNGKey(1234)
    child = combinators.Serial.Config(
        [dense.Dense.Config(features=4)], name=child_name
    )
    wrapper = position_lib.ProvidePositions.Config(
        child, positions_name='positions'
    )
    x = test_utils.random_sequence(2, 5, 3)
    unwrapped = self.init_and_bind_layer(
        key, combinators.Serial.Config([child]).make(), x
    )
    wrapped = self.init_and_bind_layer(
        key, combinators.Serial.Config([wrapper]).make(), x
    )
    chex.assert_trees_all_equal(wrapped.variables, unwrapped.variables)

  def test_error_constant_already_set(self):
    key = jax.random.PRNGKey(1234)
    l = position_lib.ProvidePositions.Config(
        position_lib.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
            positions_name='positions',
        ),
        positions_name='positions',
    ).make()
    x = test_utils.random_sequence(1, 5, 8, random_lengths=False)
    constants = {'positions': jnp.zeros((1, 5), jnp.int32)}
    with self.assertRaisesRegex(ValueError, 'already set'):
      self.init_and_bind_layer(key, l, x, constants=constants)


class AddPositionEmbeddingTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      dict(
          max_positions=10,
          mode='fill',
          channel_shape=(4,),
          axes=None,
      ),
      dict(
          max_positions=5,
          mode='wrap',
          channel_shape=(4,),
          axes=None,
      ),
      dict(
          max_positions=5,
          mode='clip',
          channel_shape=(4,),
          axes=None,
      ),
      dict(
          max_positions=10,
          mode='fill',
          channel_shape=(2, 3),
          axes=(1,),
      ),
      dict(
          max_positions=10,
          mode='fill',
          channel_shape=(2, 3),
          axes=None,
          only_advance_position_for_valid_timesteps=False,
      ),
  )
  def test_basic(
      self,
      max_positions,
      mode,
      channel_shape,
      axes,
      only_advance_position_for_valid_timesteps=True,
  ):
    key = jax.random.PRNGKey(1234)
    l = position_lib.AddPositionEmbedding.Config(
        max_positions=max_positions,
        mode=mode,
        axes=axes,
        only_advance_position_for_valid_timesteps=only_advance_position_for_valid_timesteps,
        name='add_pos_embedding',
    ).make()

    batch_size = 4
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'add_pos_embedding')
    self.assertEqual(l.get_output_shape_for_sequence(x), x.shape[2:])

    unboxed_variables = flax.core.meta.unbox(l.variables)
    target_shape = utils.match_shape_along_axes(channel_shape, axes=axes)
    expected_embedding_shape = (max_positions,) + target_shape
    chex.assert_trees_all_equal_shapes_and_dtypes(
        unboxed_variables,
        {
            'params': {
                'embedding': jnp.zeros(expected_embedding_shape),
            }
        },
    )

    x = test_utils.random_sequence(
        batch_size,
        24,
        *channel_shape,
        random_mask=only_advance_position_for_valid_timesteps,
        low_length=16,
    )
    # Verify the equivalence of step and layer and check gradients.
    self.verify_contract(l, x, training=False, grad_atol=1e-5, grad_rtol=1e-5)

  def test_modes(self):
    max_positions = 4
    channel_shape = (2,)
    batch_size = 1
    seq_len = 6  # exceeds max_positions

    inputs = types.Sequence.from_values(
        jnp.zeros((batch_size, seq_len, *channel_shape))
    )

    # Set embedding weights to sequentially increasing values.
    new_emb = jnp.arange(max_positions)[:, jnp.newaxis] * jnp.ones((1, 2))

    with self.subTest('clip'):
      l_clip = position_lib.AddPositionEmbedding.Config(
          max_positions=max_positions,
          mode='clip',
          only_advance_position_for_valid_timesteps=False,
          name='clip',
      ).make()
      l_clip = l_clip.bind({'params': {'embedding': new_emb}})
      outputs_clip = l_clip.layer(inputs, training=False).mask_invalid().values
      # Expected positions: [0, 1, 2, 3, 3, 3]
      expected_clip = jnp.array(
          [[0, 0], [1, 1], [2, 2], [3, 3], [3, 3], [3, 3]]
      )[jnp.newaxis, ...]
      self.assertAllClose(outputs_clip, expected_clip)

    with self.subTest('wrap'):
      l_wrap = position_lib.AddPositionEmbedding.Config(
          max_positions=max_positions,
          mode='wrap',
          only_advance_position_for_valid_timesteps=False,
          name='wrap',
      ).make()
      l_wrap = l_wrap.bind({'params': {'embedding': new_emb}})
      outputs_wrap = l_wrap.layer(inputs, training=False).mask_invalid().values
      # Expected positions: [0, 1, 2, 3, 0, 1]
      expected_wrap = jnp.array(
          [[0, 0], [1, 1], [2, 2], [3, 3], [0, 0], [1, 1]]
      )[jnp.newaxis, ...]
      self.assertAllClose(outputs_wrap, expected_wrap)

    with self.subTest('fill'):
      l_fill = position_lib.AddPositionEmbedding.Config(
          max_positions=max_positions,
          mode='fill',
          only_advance_position_for_valid_timesteps=False,
          name='fill',
      ).make()
      l_fill = l_fill.bind({'params': {'embedding': new_emb}})
      outputs_fill = l_fill(inputs, training=False).values
      # Expected positions: [0, 1, 2, 3, NaN, NaN]
      expected_fill = jnp.array([
          [0, 0],
          [1, 1],
          [2, 2],
          [3, 3],
          [jnp.nan, jnp.nan],
          [jnp.nan, jnp.nan],
      ])[jnp.newaxis, ...]
      self.assertAllClose(outputs_fill, expected_fill)

  @parameterized.parameters(
      (
          position_lib.AddTimingSignal.Config(
              only_advance_position_for_valid_timesteps=True
          ),
      ),
      (
          position_lib.ApplyRotaryPositionalEncoding.Config(
              max_wavelength=1.0e4,
              only_advance_position_for_valid_timesteps=True,
          ),
      ),
      (
          position_lib.AddPositionEmbedding.Config(
              max_positions=8,
              mode='fill',
              only_advance_position_for_valid_timesteps=True,
          ),
      ),
  )
  def test_leading_invalid_zero_length_step_and_repeat(self, config):
    key = jax.random.PRNGKey(42)
    values = jax.random.normal(key, (2, 5, 4), dtype=jnp.float32)
    mask = jnp.array(
        [
            [False, False, True, False, True],
            [True, False, False, True, False],
        ],
        dtype=jnp.bool_,
    )
    x = types.Sequence(values, mask).mask_invalid()

    layer = self.init_and_bind_layer(key, config.make(), x)
    y_layer = layer.layer(x, training=False).mask_invalid()

    state = layer.get_initial_state(x.shape[0], x.channel_spec, training=False)
    self.assertIsInstance(state, utils.PositionCounterState)
    self.assertTrue(state.only_advance_for_valid)
    # Zero-length step preserves state shape and value.
    y_empty, state = layer.step(x[:, 0:0], state, training=False)
    self.assertEqual(y_empty.shape, (2, 0, 4))
    self.assertEqual(state.position.shape, (2,))

    y_steps = []
    for start, end in ((0, 1), (1, 3), (3, 3), (3, 5)):
      y_chunk, state = layer.step(x[:, start:end], state, training=False)
      y_steps.append(y_chunk)
    y_step = types.Sequence.concatenate_sequences(y_steps).mask_invalid()
    self.assertSequencesClose(y_layer, y_step)

    repeated = self.init_and_bind_layer(
        key, combinators.Repeat.Config(layer=config, num_repeats=2).make(), x
    )
    self.verify_contract(repeated, x, training=False)
    stacked_state = repeated.get_initial_state(
        x.shape[0], x.channel_spec, training=False
    )
    self.assertIsInstance(stacked_state, utils.PositionCounterState)
    self.assertTrue(stacked_state.only_advance_for_valid)
    with self.assertRaisesRegex(ValueError, 'stacked states'):
      stacked_state.advance(x.mask)

  @parameterized.product(
      only_advance_position_for_valid_timesteps=(False, True),
      axes=(None, (0,)),
  )
  def test_out_of_bounds_padding_finite_grads(
      self,
      only_advance_position_for_valid_timesteps: bool,
      axes: tuple[int, ...] | None,
  ):
    max_positions = 4
    seq_len = 6
    channels = 4
    raw_vals = jax.random.normal(
        jax.random.PRNGKey(0), (2, seq_len, channels), dtype=jnp.float32
    )
    x = types.Sequence.from_lengths(raw_vals, jnp.array([3, 4])).mask_invalid()

    pos_config = position_lib.AddPositionEmbedding.Config(
        max_positions=max_positions,
        mode='fill',
        axes=axes,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
        name='add_pos_embedding',
    )
    pos_layer = self.init_and_bind_layer(
        jax.random.PRNGKey(1), pos_config.make(), x
    )
    y_layer = pos_layer.layer(x, training=False)
    y_step, _, _ = utils.step_by_step_static(pos_layer, x, training=False)
    self.assertNotIsInstance(y_layer, types.MaskedSequence)
    self.assertNotIsInstance(y_step, types.MaskedSequence)
    self.assertAllEqual(jnp.isfinite(y_layer.values), True)
    self.assertAllEqual(jnp.isfinite(y_step.values), True)
    self.assertSequencesClose(y_layer, y_step)

    model_config = combinators.Serial.Config([
        dense.Dense.Config(channels, use_bias=False, name='in_dense'),
        pos_config,
        dense.Dense.Config(channels, name='out_dense'),
    ])
    model = model_config.make()
    variables = model.init(jax.random.PRNGKey(2), x, training=False)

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

    # Out-of-bounds valid frames still receive fill_value (NaN), while trailing
    # invalid frames remain finite.
    x_valid_oob = types.Sequence.from_lengths(
        jnp.zeros((1, seq_len, channels)), jnp.array([5])
    ).mask_invalid()
    y_valid_oob = pos_layer.layer(x_valid_oob, training=False)
    self.assertAllEqual(jnp.isnan(y_valid_oob.values[0, :4]), False)
    self.assertAllEqual(jnp.isnan(y_valid_oob.values[0, 4]), True)
    self.assertAllEqual(jnp.isfinite(y_valid_oob.values[0, 5]), True)


class ConcatPositionEmbeddingTest(test_utils.SequenceLayerTest):

  @parameterized.parameters(
      dict(
          max_positions=10,
          channels=4,
          mode='fill',
          channel_shape=(),
          expected_output_shape=(5,),
      ),
      dict(
          max_positions=10,
          channels=4,
          mode='fill',
          channel_shape=(3,),
          expected_output_shape=(7,),
      ),
      dict(
          max_positions=5,
          channels=3,
          mode='wrap',
          channel_shape=(4,),
          expected_output_shape=(7,),
      ),
      dict(
          max_positions=5,
          channels=3,
          mode='clip',
          channel_shape=(4,),
          expected_output_shape=(7,),
      ),
      dict(
          max_positions=10,
          channels=4,
          mode='fill',
          channel_shape=(2, 3),
          expected_output_shape=(2, 7),
      ),
      dict(
          max_positions=10,
          channels=4,
          mode='fill',
          channel_shape=(2, 3),
          expected_output_shape=(2, 7),
          only_advance_position_for_valid_timesteps=False,
      ),
  )
  def test_basic(
      self,
      max_positions,
      channels,
      mode,
      channel_shape,
      expected_output_shape,
      only_advance_position_for_valid_timesteps=None,
  ):
    key = jax.random.PRNGKey(1234)
    config_kwargs = {}
    if only_advance_position_for_valid_timesteps is not None:
      config_kwargs['only_advance_position_for_valid_timesteps'] = (
          only_advance_position_for_valid_timesteps
      )
      expected_only_advance_for_valid = (
          only_advance_position_for_valid_timesteps
      )
    else:
      expected_only_advance_for_valid = True
    test_layer = position_lib.ConcatPositionEmbedding.Config(
        max_positions=max_positions,
        channels=channels,
        mode=mode,
        name='concat_pos_embedding',
        **config_kwargs,
    ).make()

    batch_size = 4
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    test_layer = self.init_and_bind_layer(key, test_layer, x)

    self.assertEqual(test_layer.block_size, 1)
    self.assertEqual(test_layer.output_ratio, 1)
    self.assertEqual(test_layer.name, 'concat_pos_embedding')
    self.assertEqual(
        test_layer.get_output_shape_for_sequence(x),
        expected_output_shape,
    )
    self.assertEqual(
        test_layer.receptive_field,
        (-np.inf, 0) if expected_only_advance_for_valid else (0, 0),
    )

    unboxed_variables = flax.core.meta.unbox(test_layer.variables)
    expected_embedding_shape = (max_positions, channels)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        unboxed_variables,
        {
            'params': {
                'embedding': jnp.zeros(expected_embedding_shape),
            }
        },
    )

    x = test_utils.random_sequence(
        batch_size,
        24,
        *channel_shape,
        random_mask=expected_only_advance_for_valid,
        low_length=16,
    )
    y = self.verify_contract(
        test_layer, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
    )

    y_masked = y.mask_invalid()
    # Verify original input features are preserved on the leading channels.
    if channel_shape:
      self.assertAllClose(
          y_masked.values[..., : channel_shape[-1]],
          x.mask_invalid().values,
      )
    else:
      self.assertAllClose(y_masked.values[..., 0], x.mask_invalid().values)

    # Verify concatenated embeddings match AddPositionEmbedding on zeros.
    add_layer = position_lib.AddPositionEmbedding.Config(
        max_positions=max_positions,
        mode=mode,
        only_advance_position_for_valid_timesteps=(
            expected_only_advance_for_valid
        ),
    ).make()
    add_layer = add_layer.bind(unboxed_variables)
    zeros_seq = types.Sequence(
        jnp.zeros((batch_size, 24, channels), dtype=x.dtype), x.mask
    )
    expected_pos = (
        add_layer.layer(zeros_seq, training=False).mask_invalid().values
    )
    if len(channel_shape) == 2:
      for i in range(channel_shape[0]):
        self.assertAllClose(y_masked.values[:, :, i, -channels:], expected_pos)
    else:
      self.assertAllClose(y_masked.values[..., -channels:], expected_pos)

  def test_modes(self):
    max_positions = 4
    channels = 2
    batch_size = 1
    seq_len = 6  # exceeds max_positions

    inputs = types.Sequence.from_values(jnp.full((batch_size, seq_len, 1), 9.0))
    new_emb = jnp.arange(max_positions, dtype=jnp.float32)[
        :, jnp.newaxis
    ] * jnp.ones((1, channels), dtype=jnp.float32)

    with self.subTest('clip'):
      clip_layer = position_lib.ConcatPositionEmbedding.Config(
          max_positions=max_positions,
          channels=channels,
          mode='clip',
          only_advance_position_for_valid_timesteps=False,
          name='clip',
      ).make()
      clip_layer = clip_layer.bind({'params': {'embedding': new_emb}})
      outputs_clip = (
          clip_layer.layer(inputs, training=False).mask_invalid().values
      )
      expected_clip = jnp.array([
          [9.0, 0.0, 0.0],
          [9.0, 1.0, 1.0],
          [9.0, 2.0, 2.0],
          [9.0, 3.0, 3.0],
          [9.0, 3.0, 3.0],
          [9.0, 3.0, 3.0],
      ])[jnp.newaxis, ...]
      self.assertAllClose(outputs_clip, expected_clip)

    with self.subTest('wrap'):
      wrap_layer = position_lib.ConcatPositionEmbedding.Config(
          max_positions=max_positions,
          channels=channels,
          mode='wrap',
          only_advance_position_for_valid_timesteps=False,
          name='wrap',
      ).make()
      wrap_layer = wrap_layer.bind({'params': {'embedding': new_emb}})
      outputs_wrap = (
          wrap_layer.layer(inputs, training=False).mask_invalid().values
      )
      expected_wrap = jnp.array([
          [9.0, 0.0, 0.0],
          [9.0, 1.0, 1.0],
          [9.0, 2.0, 2.0],
          [9.0, 3.0, 3.0],
          [9.0, 0.0, 0.0],
          [9.0, 1.0, 1.0],
      ])[jnp.newaxis, ...]
      self.assertAllClose(outputs_wrap, expected_wrap)

    with self.subTest('fill'):
      fill_layer = position_lib.ConcatPositionEmbedding.Config(
          max_positions=max_positions,
          channels=channels,
          mode='fill',
          only_advance_position_for_valid_timesteps=False,
          name='fill',
      ).make()
      fill_layer = fill_layer.bind({'params': {'embedding': new_emb}})
      outputs_fill = fill_layer(inputs, training=False).values
      expected_fill = jnp.array([
          [9.0, 0.0, 0.0],
          [9.0, 1.0, 1.0],
          [9.0, 2.0, 2.0],
          [9.0, 3.0, 3.0],
          [9.0, jnp.nan, jnp.nan],
          [9.0, jnp.nan, jnp.nan],
      ])[jnp.newaxis, ...]
      self.assertAllClose(outputs_fill, expected_fill)

  @parameterized.product(
      test_utils.standard_dtype_configs(param=True, input=True),
      only_advance_position_for_valid_timesteps=(False, True),
  )
  def test_dtypes(
      self,
      param_dtype,
      input_dtype,
      only_advance_position_for_valid_timesteps,
  ):
    key = jax.random.PRNGKey(1234)
    test_layer = position_lib.ConcatPositionEmbedding.Config(
        max_positions=12,
        channels=4,
        param_dtype=param_dtype,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
    ).make()
    x = test_utils.random_sequence(
        2,
        6,
        3,
        dtype=input_dtype,
        random_mask=only_advance_position_for_valid_timesteps,
    )
    test_layer = self.init_and_bind_layer(key, test_layer, x)
    unboxed_variables = flax.core.meta.unbox(test_layer.variables)
    self.assertEqual(
        unboxed_variables['params']['embedding'].dtype, param_dtype
    )
    self.verify_contract(
        test_layer,
        x,
        training=False,
        **test_utils.get_grad_tols(test_layer, x, param_dtype, input_dtype),
    )

  def test_zero_time_and_errors(self):
    key = jax.random.PRNGKey(1234)
    test_layer = position_lib.ConcatPositionEmbedding.Config(
        max_positions=8,
        channels=4,
    ).make()
    x_empty = test_utils.random_sequence(2, 0, 3)
    bound_layer = self.init_and_bind_layer(
        key, test_layer, test_utils.random_sequence(2, 2, 3)
    )
    y_empty = bound_layer.layer(x_empty, training=False)
    self.assertEqual(y_empty.shape, (2, 0, 7))
    state = bound_layer.get_initial_state(
        2, x_empty.channel_spec, training=False
    )
    y_step, _ = bound_layer.step(x_empty, state, training=False)
    self.assertEqual(y_step.shape, (2, 0, 7))

    # Non-floating input dtype fails across dtype query, init, state, and step.
    x_int = test_utils.random_sequence(2, 4, 3, dtype=jnp.int32)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      bound_layer.get_output_dtype(jnp.int32)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      self.init_and_bind_layer(key, test_layer, x_int)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      bound_layer.get_initial_state(2, x_int.channel_spec, training=False)
    with self.assertRaisesRegex(ValueError, 'requires floating point'):
      bound_layer.step(x_int, state, training=False)

    # Non-positive max_positions or channels fails at Config construction.
    for bad_max_pos, bad_channels in ((0, 4), (-1, 4), (4, 0), (4, -2)):
      expected_field = 'max_positions' if bad_max_pos <= 0 else 'channels'
      with self.assertRaisesRegex(ValueError, expected_field):
        position_lib.ConcatPositionEmbedding.Config(
            max_positions=bad_max_pos,
            channels=bad_channels,
        )


if __name__ == '__main__':
  test_utils.main()
