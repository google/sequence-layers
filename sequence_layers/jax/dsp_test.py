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
"""DSP tests."""

import itertools

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import dsp
from sequence_layers.jax import signal
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types


class FrameTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.product(
      frame_length_frame_step=((1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3)),
      channel_shape=((), (4,), (5, 9)),
      padding=(
          'causal_valid',
          'semicausal',
          'reverse_causal_valid',
          'causal',
          'reverse_causal',
          'same',
          'valid',
          'explicit_semicausal',
          'semicausal_full',
      ),
  )
  def test_frame(self, frame_length_frame_step, channel_shape, padding):
    key = jax.random.PRNGKey(1234)
    batch_size = 2
    frame_length, frame_step = frame_length_frame_step
    if padding == 'explicit_semicausal':
      total_pad = frame_length - 1
      overlap = max(0, frame_length - frame_step)
      explicit_padding = (overlap, total_pad - overlap)
    else:
      explicit_padding = padding
    x = test_utils.random_sequence(batch_size, 1, *channel_shape)
    l = dsp.Frame.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        padding=explicit_padding,
        name='frame',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(
        l.supports_step,
        padding
        in (
            'causal_valid',
            'semicausal',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
            'explicit_semicausal',
        ),
    )
    self.assertEqual(l.block_size, frame_step)
    self.assertEqual(1 / l.output_ratio, frame_step)
    match padding:
      case 'causal_valid' | 'causal' | 'semicausal':
        expected_input_latency = 0
      case 'reverse_causal_valid' | 'reverse_causal':
        expected_input_latency = frame_length - 1
      case 'explicit_semicausal':
        # If frame_length >= frame_step, the below expression simplifies to
        # frame_step - 1. If frame_length < frame_step, the expression
        # simplifies to frame_length - 1. In both cases, the output latency will
        # be zero both expressions are less than frame_step.
        expected_input_latency = (frame_length - 1) - max(
            0, frame_length - frame_step
        )
      case 'semicausal_full':
        expected_input_latency = frame_step - 1
      case _:
        # Unsupported defaults to zero.
        expected_input_latency = 0
    self.assertEqual(l.input_latency, expected_input_latency)
    self.assertEqual(l.output_latency, expected_input_latency // frame_step)
    self.assertEqual(l.name, 'frame')
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        (frame_length,) + channel_shape,
    )
    self.assertEmpty(l.variables)

    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      x = test_utils.random_sequence(
          batch_size, time, *channel_shape, low_length=time // 2
      )
      self.verify_contract(l, x, training=False)


class OverlapAddTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      itertools.product(
          (
              (1, 1),
              (2, 1),
              (2, 2),
              (3, 2),
              (4, 2),
              # TODO(rryan): Fix frame_length < frame_step tests.
              # (1, 2),
              # (2, 3),
          ),
          ((), (3,), (5, 9)),
          (
              'causal',
              # 'same',  # TODO(rryan): Fix SAME tests.
              'valid',
              'semicausal_full',
          ),
      )
  )
  def test_overlap_add(self, frame_length_frame_step, inner_shape, padding):
    key = jax.random.PRNGKey(1234)
    frame_length, frame_step = frame_length_frame_step

    for t in (34, 35):
      b = 2
      x = test_utils.random_sequence(b, t, frame_length, *inner_shape)
      l = dsp.OverlapAdd.Config(
          frame_length=frame_length,
          frame_step=frame_step,
          padding=padding,
          name='overlap_add',
      ).make()
      l = self.init_and_bind_layer(key, l, x)
      self.assertEqual(l.supports_step, padding == 'causal')
      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, frame_step)
      self.assertEqual(l.name, 'overlap_add')
      self.assertEqual(
          l.get_output_shape_for_sequence(x),
          inner_shape,
      )
      self.verify_contract(l, x, training=False)
      self.assertEmpty(l.variables)

  @parameterized.product(
      frame_length_frame_step=[(1, 1), (2, 1), (3, 2), (4, 2)],
      inner_shape=[(), (5, 9)],
      padding=['causal', 'valid', 'semicausal_full'],
      random_lengths=[False, True],
  )
  def test_overlap_add_lengths_and_short_sequences(
      self, frame_length_frame_step, inner_shape, padding, random_lengths
  ):
    key = jax.random.PRNGKey(1234)
    frame_length, frame_step = frame_length_frame_step
    l = dsp.OverlapAdd.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        padding=padding,
        name='overlap_add',
    ).make()
    x_init = test_utils.random_sequence(2, 1, frame_length, *inner_shape)
    l = self.init_and_bind_layer(key, l, x_init)

    for t in (1, 2, 8):
      with self.subTest(f'time{t}'):
        x = test_utils.random_sequence(
            2,
            t,
            frame_length,
            *inner_shape,
            random_lengths=random_lengths,
        )
        self.verify_contract(l, x, training=False)

    # Zero-length sequences (all mask entries False).
    x_zero = test_utils.random_sequence(
        2,
        4,
        frame_length,
        *inner_shape,
        random_lengths=True,
        low_length=0,
        high_length=1,
    )
    self.verify_contract(l, x_zero, training=False)

  @parameterized.parameters((1, 1), (2, 1), (2, 2), (3, 2), (5, 4))
  def test_frame_overlap_add_perfect(self, frame_length, frame_step):

    b, t = 2, 35
    x = test_utils.random_sequence(b, t)
    forward = (
        dsp.Frame.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            padding='semicausal_full',
            name='forward',
        )
        .make()
        .bind({})
    )
    backward = (
        dsp.OverlapAdd.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            padding='semicausal_full',
            name='backward',
        )
        .make()
        .bind({})
    )

    y = forward.layer(x, training=False)
    z = backward.layer(y, training=False)

    # z should not be shorter than x and the extra part should only contain
    # zeros.
    self.assertLessEqual(x.shape[1], z.shape[1])
    self.assertTrue(jnp.all(z.lengths() >= x.lengths()))
    np.testing.assert_array_equal(
        z.mask[:, x.shape[1] :],
        jnp.zeros((z.shape[0], z.shape[1] - x.shape[1]), dtype=jnp.bool_),
    )

    # The extra valid entries of z should only contain zeros.
    z_values = z.values[:, : x.shape[1]]
    z_mask = z.mask[:, : x.shape[1]]
    difference_mask = jnp.logical_xor(x.mask, z_mask)
    self.assertTrue(jnp.all(z_values[difference_mask] == 0))

  def test_overlap_add_semicausal_full_length_mask_and_rf(self):
    ola = (
        dsp.OverlapAdd.Config(
            frame_length=5, frame_step=4, padding='semicausal_full'
        )
        .make()
        .bind({})
    )
    self.assertEqual(
        ola.receptive_field_per_step,
        {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 1)},
    )
    x = types.Sequence(
        jnp.ones((1, 3, 5), dtype=jnp.float32),
        jnp.array([[True, True, False]]),
    )
    y = ola.layer(x, training=False)
    self.assertEqual(y.shape, (1, 12))
    self.assertAllEqual(y.mask, jnp.array([[True] * 8 + [False] * 4]))
    self.verify_contract(ola, x.mask_invalid(), training=False)
    for inner_shape in ((), (3,), (5, 9)):
      x_rand = test_utils.random_sequence(2, 35, 5, *inner_shape)
      self.verify_contract(ola, x_rand, training=False)

    istft = dsp.InverseSTFT.Config(
        frame_length=5,
        frame_step=4,
        fft_length=8,
        window_fn=None,
        time_padding='semicausal_full',
    ).make()
    self.assertEqual(
        istft.receptive_field_per_step,
        {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 1)},
    )

  def test_step_zero_length_preserves_nonzero_state(self):
    l = (
        dsp.OverlapAdd.Config(
            frame_length=4, frame_step=2, padding='causal', name='overlap_add'
        )
        .make()
        .bind({})
    )
    x = test_utils.random_sequence(2, 2, 4, 3, low_length=2)
    s0 = l.get_initial_state(2, x.channel_spec, training=False)

    y1, s1 = l.step(x[:, :1], s0, training=False)
    self.assertTrue(np.any(np.asarray(s1) != 0))

    y_empty, s_after = l.step(x[:, :0], s1, training=False)
    self.assertEqual(y_empty.shape, (2, 0, 3))
    self.assertEqual(y_empty.mask.shape, (2, 0))
    np.testing.assert_array_equal(s_after, s1)

    y2, _ = l.step(x[:, 1:2], s_after, training=False)
    y_ref, _ = l.step(x, s0, training=False)
    self.assertSequencesClose(y1.concatenate(y2), y_ref)


class DelayTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  def test_delay_nonnegative(self):
    with self.assertRaises(ValueError):
      dsp.Delay.Config(length=-1, name='delay')

  @parameterized.product(length=(0, 1, 4), delay_layer_output=(True, False))
  def test_delay(self, length, delay_layer_output):
    x = test_utils.random_sequence(2, 11, 3, 5)
    l = (
        dsp.Delay.Config(
            length=length, delay_layer_output=delay_layer_output, name='delay'
        )
        .make()
        .bind({})
    )
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, length)
    self.assertEqual(l.output_latency, 0 if delay_layer_output else length)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'delay')
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        (3, 5),
    )
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.shape[1], 11 + length if delay_layer_output else 11)
    self.assertEmpty(l.variables)


class LookaheadTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  def test_lookahead_nonnegative(self):
    with self.assertRaises(ValueError):
      dsp.Lookahead.Config(length=-1, name='lookahead')

  @parameterized.product(length=(0, 1, 4))
  def test_lookahead(self, length):
    x = test_utils.random_sequence(2, 11, 3, 5)
    l = dsp.Lookahead.Config(length=length, name='lookahead').make().bind({})
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, length)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'lookahead')
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        (3, 5),
    )
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.shape[1], 11 - length)
    self.assertEmpty(l.variables)

  def test_lookahead_preserve_length_in_layer(self):
    x = test_utils.random_sequence(2, 11, 3, 5)
    l = (
        dsp.Lookahead.Config(
            length=2,
            preserve_length_in_layer=True,
            name='lookahead',
        )
        .make()
        .bind({})
    )
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.shape[1], 11)


class WindowTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      (20, 2),
      (15, 3),
      (10, 4),
  )
  def test_window(self, frame_step, frame_length_multiplier):
    frame_length = frame_step * frame_length_multiplier
    batch = 2
    time = 11 * frame_step + frame_length
    seq_in = test_utils.random_sequence(
        batch, time, low_length=2 * frame_length, dtype=jnp.float32
    )

    module = (
        combinators.Serial.Config(
            [
                dsp.Frame.Config(
                    frame_length=frame_length,
                    frame_step=frame_step,
                    padding='semicausal',
                ),  # (B T1 T2 S+K O)
                dsp.Window.Config(
                    axis=2,
                    window_fn=signal.hamming_window,
                ),
                dsp.Window.Config(
                    axis=2,
                    window_fn=signal.inverse_stft_window_fn(
                        frame_step, signal.hamming_window
                    ),
                ),
                dsp.OverlapAdd.Config(
                    frame_length=frame_length,
                    frame_step=frame_step,
                    padding='causal',
                ),  # (B T S O)
                dsp.Lookahead.Config(frame_length - frame_step),
            ],
            name='test',
        )
        .make()
        .bind({})
    )

    seq_out = module.layer(seq_in, training=False)

    # Trim the lengths.
    expected = types.Sequence.from_lengths(
        seq_in.values[:, : -frame_length + frame_step], seq_out.lengths()
    )

    self.assertSequencesClose(expected, seq_out)

  @parameterized.parameters((0,), (1,), (-2,), (-3,), (3,))
  def test_window_invalid_axis(self, axis):
    seq_in = test_utils.random_sequence(2, 5, 1)
    module = (
        dsp.Window.Config(
            axis=axis, window_fn=signal.hamming_window, name='test'
        )
        .make()
        .bind({})
    )

    with self.assertRaises(ValueError):
      module.layer(seq_in, training=False, constants=None)

  def test_window_none(self):
    seq_in = test_utils.random_sequence(2, 5, 4, dtype=jnp.float32)
    module = dsp.Window.Config(axis=2, window_fn=None, name='test').make()
    module = self.init_and_bind_layer(jax.random.PRNGKey(0), module, seq_in)
    seq_out = self.verify_contract(module, seq_in, training=False)
    self.assertSequencesEqual(seq_in.mask_invalid(), seq_out)


if __name__ == '__main__':
  test_utils.main()
