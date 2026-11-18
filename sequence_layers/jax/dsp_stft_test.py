# Copyright 2026 Google LLC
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
"""Tests for JAX STFT, InverseSTFT, and spectrogram sequence layers."""

import itertools
import math

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import dsp
from sequence_layers.jax import signal
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
import tensorflow as tf


class STFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      itertools.product(
          (True, False),
          (1, 2, 3, 4),
          (1, 2),
          (2, 3),
          (
              'causal_valid',
              'valid',
              'same',
              'reverse_causal_valid',
              'causal',
              'reverse_causal',
          ),
          ('center', 'right'),
      )
  )
  def test_stft(
      self,
      output_magnitude,
      frame_length,
      frame_step,
      fft_length,
      time_padding,
      fft_padding,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 20
    x = test_utils.random_sequence(batch_size, time)
    l = dsp.STFT.Config(
        output_magnitude=output_magnitude,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        time_padding=time_padding,
        fft_padding=fft_padding,
        name='stft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, frame_step)
    self.assertEqual(
        l.supports_step,
        time_padding in (
            'causal_valid',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
        ),
    )
    self.assertEqual(1 / l.output_ratio, frame_step)
    match time_padding:
      case 'causal_valid' | 'causal':
        expected_input_latency = 0
      case 'reverse_causal_valid' | 'reverse_causal':
        expected_input_latency = frame_length - 1
      case 'semicausal':
        # If frame_length > frame_step, input_latency is frame_step - 1 so the
        # output latency is always zero.
        expected_input_latency = (frame_length - 1) - max(
            0, frame_length - frame_step
        )
      case _:
        # Unsupported defaults to zero.
        expected_input_latency = 0
    self.assertEqual(l.input_latency, expected_input_latency)
    self.assertEqual(l.output_latency, expected_input_latency // frame_step)
    self.assertEqual(l.name, 'stft')
    self.assertEqual(l.get_output_shape_for_sequence(x), (fft_length // 2 + 1,))
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check compatibility with tf.signal.stft (which only supports right
    # padding).
    if fft_padding == 'right':
      left, right = utils.convolution_explicit_padding(
          time_padding, frame_length, frame_step, dilation_rate=1
      )
      # Mask is unused so valid does not matter.
      x = x.pad_time(left, right, valid=False)
      y_tfs = tf.signal.stft(
          x.values,
          frame_length=frame_length,
          frame_step=frame_step,
          fft_length=fft_length,
          pad_end=False,
      )
      if output_magnitude:
        y_tfs = tf.abs(y_tfs)
      y_tfs = types.Sequence(y_tfs.numpy(), y.mask).mask_invalid().values
      self.assertAllClose(y.values, y_tfs)

  @parameterized.product(channel_shape=((1,), (2,), (2, 3)))
  def test_multichannel(self, channel_shape):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 20
    x = test_utils.random_sequence(
        batch_size, time, low_length=time // 2, *channel_shape
    )
    l = dsp.STFT.Config(
        output_magnitude=True,
        frame_length=8,
        frame_step=3,
        fft_length=8,
        time_padding='causal',
        fft_padding='right',
        name='stft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 3)
    self.assertTrue(l.supports_step)
    self.assertEqual(1 / l.output_ratio, 3)
    self.assertEqual(l.name, 'stft')
    y = self.verify_contract(l, x, training=False)

    x_flat = x.apply_values(lambda v: v.reshape(v.shape[:2] + (-1,)))
    ys = []
    for x_i in utils.sequence_unstack(x_flat, axis=2):
      ys.append(l.layer(x_i, training=False))

    y_expected = (
        utils.sequence_stack(ys, axis=3)
        .apply_values(lambda v: v.reshape(v.shape[:3] + channel_shape))
        .mask_invalid()
    )
    self.assertSequencesClose(y, y_expected)

  @parameterized.product(
      output_magnitude=(True, False),
      frame_length=(2, 4),
      frame_step=(1, 2),
      fft_length=(2, 4),
      fft_padding=('center', 'right'),
  )
  def test_stft_use_dft_matrix_equivalence(
      self,
      output_magnitude,
      frame_length,
      frame_step,
      fft_length,
      fft_padding,
  ):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 16
    x = test_utils.random_sequence(batch_size, time, low_length=8)
    l_fft = dsp.STFT.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        time_padding='causal',
        fft_padding=fft_padding,
        output_magnitude=output_magnitude,
        use_dft_matrix=False,
        name='stft_fft',
    ).make()
    l_dft = dsp.STFT.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        time_padding='causal',
        fft_padding=fft_padding,
        output_magnitude=output_magnitude,
        use_dft_matrix=True,
        name='stft_dft',
    ).make()
    l_fft = self.init_and_bind_layer(key, l_fft, x)
    l_dft = self.init_and_bind_layer(key, l_dft, x)

    y_fft = l_fft.layer(x, training=False).mask_invalid()
    y_dft = self.verify_contract(l_dft, x, training=False, atol=1e-5, rtol=1e-5)
    self.assertEmpty(l_dft.variables)
    self.assertSequencesClose(y_dft, y_fft, atol=1e-5, rtol=1e-5)


class InverseSTFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      itertools.product(
          (1, 2, 3, 4),
          (1, 2),
          (2, 3),
          (
              'causal',
              # 'same' padding is not yet supported.
              'valid',
          ),
          ('center', 'right'),
      )
  )
  def test_inverse_stft(
      self,
      frame_length,
      frame_step,
      fft_length,
      time_padding,
      fft_padding,
  ):
    if frame_length < frame_step:
      self.skipTest('frame_length < frame_step is not yet supported.')
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 20
    x = test_utils.random_sequence(
        batch_size, time, fft_length // 2 + 1, dtype=jnp.complex64
    )
    l = dsp.InverseSTFT.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        window_fn=signal.inverse_stft_window_fn(frame_step, signal.hann_window),
        time_padding=time_padding,
        fft_padding=fft_padding,
        name='inverse_stft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, frame_step)
    self.assertEqual(l.name, 'inverse_stft')
    # Only streamable in causal mode.
    self.assertEqual(l.supports_step, time_padding == 'causal')
    self.assertEqual(l.get_output_shape_for_sequence(x), ())
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check compatibility with tf.signal.inverse_stft (which only supports right
    # FFT padding).
    if fft_padding == 'right':
      y_tfs = tf.signal.inverse_stft(
          x.values,
          frame_length=frame_length,
          frame_step=frame_step,
          fft_length=fft_length,
          window_fn=tf.signal.inverse_stft_window_fn(
              frame_step, tf.signal.hann_window
          ),
      )
      if time_padding == 'causal':
        if trim := max(frame_length - frame_step, 0):
          y_tfs = y_tfs[:, :-trim]
      y_tfs = types.Sequence(y_tfs.numpy(), y.mask).mask_invalid().values
      self.assertAllClose(y.values, y_tfs)

  @parameterized.product(channel_shape=((1,), (2,), (2, 3)))
  def test_multichannel(self, channel_shape):
    key = jax.random.PRNGKey(1234)
    batch_size, time = 2, 20
    frame_length, frame_step, fft_length = 8, 3, 8
    x = test_utils.random_sequence(
        batch_size,
        time,
        fft_length // 2 + 1,
        *channel_shape,
        low_length=time // 2,
        dtype=jnp.complex64,
    )
    l = dsp.InverseSTFT.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        window_fn=signal.inverse_stft_window_fn(frame_step, signal.hann_window),
        time_padding='causal',
        fft_padding='right',
        name='inverse_stft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.output_ratio, frame_step)
    self.assertEqual(l.name, 'inverse_stft')
    y = self.verify_contract(l, x, training=False)

    x_flat = x.apply_values(lambda v: v.reshape(v.shape[:3] + (-1,)))
    ys = []
    for x_i in utils.sequence_unstack(x_flat, axis=3):
      ys.append(l.layer(x_i, training=False))

    y_expected = (
        utils.sequence_stack(ys, axis=2)
        .apply_values(lambda v: v.reshape(v.shape[:2] + channel_shape))
        .mask_invalid()
    )
    self.assertSequencesClose(y, y_expected)


class STFTPerfectReconstructionTest(
    test_utils.SequenceLayerTest, parameterized.TestCase
):
  """Tests STFT/InverseSTFT perfect reconstruction with SEMICAUSAL_FULL."""

  @parameterized.parameters(
      itertools.product(
          (
              (32, 16, 32),
              (32, 8, 32),
              (32, 8, 64),
              (50, 15, 64),
          ),
          (signal.hann_window, signal.hamming_window),
          ('center', 'right'),
      )
  )
  def test_stft_perfect_reconstruction_padding_semicausal_full(
      self,
      length_frame_step_fft,
      window_fn,
      fft_padding,
  ):
    frame_length, frame_step, fft_length = length_frame_step_fft
    batch_size = 2
    overlap = math.ceil(frame_length / frame_step)
    time = 2 * overlap * frame_length + 3

    # Perfect reconstruction is possible with SEMICAUSAL_FULL at the cost of
    # steppability.
    time_padding = types.PaddingMode.SEMICAUSAL_FULL.value

    x = test_utils.random_sequence(batch_size, time, dtype=jnp.float32)
    forward = (
        dsp.STFT.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=signal.hann_window,
            time_padding=time_padding,
            fft_padding=fft_padding,
            name='stft',
        )
        .make()
        .bind({})
    )
    backward = (
        dsp.InverseSTFT.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=signal.inverse_stft_window_fn(
                frame_step, signal.hann_window
            ),
            time_padding=time_padding,
            fft_padding=fft_padding,
            name='inverse_stft',
        )
        .make()
        .bind({})
    )

    y = forward(x, training=False)
    x_hat = backward(y, training=False)

    size = x.shape[1]
    self.assertLess(size, x_hat.shape[1])

    # Intersection should be the same.
    mask_and = jnp.logical_and(x.mask, x_hat.mask[:, :size])
    np.testing.assert_allclose(
        x.values * mask_and,
        x_hat.values[:, :size] * mask_and,
        atol=1e-5,
        rtol=1e-5,
    )

    # Difference should be zero in the output.
    mask_xor = jnp.logical_xor(
        jnp.pad(x.mask, ((0, 0), (0, x_hat.shape[1] - size))), x_hat.mask
    )

    x_hat = x_hat.mask_invalid()
    self.assertTrue(jnp.all(abs(x_hat.values[mask_xor]) < 1e-6))


class LinearToMelSpectrogramTest(
    test_utils.SequenceLayerTest, parameterized.TestCase
):

  def test_linear_to_mel_spectrogram(self):
    key = jax.random.PRNGKey(1234)
    batch_size, time, num_spectrogram_bins = 2, 3, 5
    x = test_utils.random_sequence(batch_size, time, num_spectrogram_bins)
    l = dsp.LinearToMelSpectrogram.Config(
        num_mel_bins=8,
        sample_rate=400,
        lower_edge_hertz=1.0,
        upper_edge_hertz=200.0,
        name='linear_to_mel_spectrogram',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'linear_to_mel_spectrogram')
    self.assertEqual(l.get_output_shape_for_sequence(x), (8,))
    self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)


if __name__ == '__main__':
  test_utils.main()
