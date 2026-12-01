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

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from sequence_layers.jax import dsp
from sequence_layers.jax import signal
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import dsp_stft_behaviors as spec
import tensorflow as tf


class STFTTest(test_utils.SequenceLayerTest, spec.STFTTest):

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
      )
  )
  def test_tf_signal_stft_equivalence(
      self,
      output_magnitude,
      frame_length,
      frame_step,
      fft_length,
      time_padding,
  ):
    if (
        frame_length > 1
        and frame_length % 2 == 1
        and float(tf.signal.hann_window(3, periodic=True)[1]) == 1.0
    ):
      self.skipTest(
          'PyPI TensorFlow predates odd-length periodic hann_window fix.'
      )
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 20)
    l = dsp.STFT.Config(
        output_magnitude=output_magnitude,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        time_padding=time_padding,
        fft_padding='right',
        name='stft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    y = l.layer(x, training=False).mask_invalid()
    left, right = utils.convolution_explicit_padding(
        time_padding, frame_length, frame_step, dilation_rate=1
    )
    x_padded = x.pad_time(left, right, valid=False)
    y_tfs = tf.signal.stft(
        x_padded.values,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        pad_end=False,
    )
    if output_magnitude:
      y_tfs = tf.abs(y_tfs)
    y_tfs = types.Sequence(y_tfs.numpy(), y.mask).mask_invalid().values
    self.assertAllClose(y.values, y_tfs)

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


class InverseSTFTTest(test_utils.SequenceLayerTest, spec.InverseSTFTTest):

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
      )
  )
  def test_tf_signal_inverse_stft_equivalence(
      self,
      frame_length,
      frame_step,
      fft_length,
      time_padding,
  ):
    if frame_length < frame_step:
      self.skipTest('frame_length < frame_step is not yet supported.')
    if (
        frame_length > 1
        and frame_length % 2 == 1
        and float(tf.signal.hann_window(3, periodic=True)[1]) == 1.0
    ):
      self.skipTest(
          'PyPI TensorFlow predates odd-length periodic hann_window fix.'
      )
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(
        2, 20, fft_length // 2 + 1, dtype=jnp.complex64
    )
    l = dsp.InverseSTFT.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        window_fn=signal.inverse_stft_window_fn(frame_step, signal.hann_window),
        time_padding=time_padding,
        fft_padding='right',
        name='inverse_stft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    y = l.layer(x, training=False).mask_invalid()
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

  def test_inverse_stft_get_window_fn_receptive_field(self):
    istft = (
        dsp.InverseSTFT.Config(
            fft_length=7,
            frame_length=7,
            frame_step=4,
            window_fn=signal.get_window_fn('hann'),
        )
        .make()
        .bind({})
    )
    istft_ref = (
        dsp.InverseSTFT.Config(
            fft_length=7,
            frame_length=7,
            frame_step=4,
            window_fn=signal.hann_window,
        )
        .make()
        .bind({})
    )
    self.assertEqual(
        istft.receptive_field_per_step, istft_ref.receptive_field_per_step
    )
    self.assertEqual(
        istft.receptive_field_per_step,
        {0: (-1, -1), 1: (-1, 0), 2: (-1, 0), 3: (0, 0)},
    )
    x = test_utils.random_sequence(2, 8, 4, dtype=jnp.complex64, low_length=2)
    self.verify_contract(istft, x, training=False, atol=1e-5, rtol=1e-5)


class STFTPerfectReconstructionTest(
    test_utils.SequenceLayerTest, spec.STFTPerfectReconstructionTest
):
  pass


class LinearToMelSpectrogramTest(
    test_utils.SequenceLayerTest, spec.LinearToMelSpectrogramTest
):
  pass


if __name__ == '__main__':
  test_utils.main()
