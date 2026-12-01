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
"""Tests for MLX DSP sequence layers."""

import mlx.core as mx
import mlx.utils
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.specs._src import dsp_behaviors as spec
from sequence_layers.specs._src import dsp_fft_behaviors as dsp_fft_spec
from sequence_layers.specs._src import dsp_stft_behaviors as dsp_stft_spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class FFTTest(test_utils.SequenceLayerTest, dsp_fft_spec.FFTTest):
  pass


class IFFTTest(test_utils.SequenceLayerTest, dsp_fft_spec.IFFTTest):
  pass


class RFFTTest(test_utils.SequenceLayerTest, dsp_fft_spec.RFFTTest):
  pass


class IRFFTTest(test_utils.SequenceLayerTest, dsp_fft_spec.IRFFTTest):
  pass


class FFTInverseTTest(
    test_utils.SequenceLayerTest, dsp_fft_spec.FFTInverseTTest
):
  pass


class FrameTest(test_utils.SequenceLayerTest, spec.FrameTest):
  pass


class STFTTest(test_utils.SequenceLayerTest, dsp_stft_spec.STFTTest):
  pass


class InverseSTFTTest(
    test_utils.SequenceLayerTest, dsp_stft_spec.InverseSTFTTest
):

  def test_inverse_stft_float_window_fn_receptive_field(self):
    # A window_fn that honors `dtype` with values in [0, 1) must not be
    # truncated to all-zero int32 during receptive_field_per_step.
    def fractional_hann(n: int, dtype=mx.float32) -> mx.array:
      idx = mx.arange(n, dtype=mx.float32)
      w = 0.5 - 0.5 * mx.cos(2.0 * 3.14159265 * idx / float(n))
      return (0.9 * w).astype(dtype)

    istft = sl.InverseSTFT.Config(
        fft_length=7,
        frame_length=7,
        frame_step=4,
        window_fn=fractional_hann,
    ).make()
    self.assertEqual(
        istft.receptive_field_per_step,
        {0: (-1, -1), 1: (-1, 0), 2: (-1, 0), 3: (0, 0)},
    )
    x = self.random_sequence(2, 8, 4, dtype=mx.complex64, low_length=2)
    self.verify_contract(istft, x, training=False, atol=1e-5, rtol=1e-5)


class STFTPerfectReconstructionTest(
    test_utils.SequenceLayerTest, dsp_stft_spec.STFTPerfectReconstructionTest
):
  pass


class LinearToMelSpectrogramTest(
    test_utils.SequenceLayerTest, dsp_stft_spec.LinearToMelSpectrogramTest
):

  def test_cached_weights_match_fresh_layer_and_stay_out_of_parameters(self):
    config = sl.LinearToMelSpectrogram.Config(
        num_mel_bins=4,
        sample_rate=16000.0,
        lower_edge_hertz=80.0,
        upper_edge_hertz=7600.0,
    )
    layer = config.make()
    # Alternate bin counts and dtypes so each call needs its own cached matrix.
    for num_bins, dtype in (
        (9, mx.float32),
        (5, mx.float32),
        (9, mx.float16),
        (9, mx.float32),
    ):
      x = self.random_sequence(2, 3, num_bins, dtype=dtype)
      self.assertSequencesEqual(
          layer.layer(x, training=False),
          config.make().layer(x, training=False),
      )
    self.assertEmpty(mlx.utils.tree_flatten(layer.parameters()))
    self.assertEmpty(mlx.utils.tree_flatten(layer.state))


class OverlapAddTest(test_utils.SequenceLayerTest, spec.OverlapAddTest):
  pass


class DelayTest(test_utils.SequenceLayerTest, spec.DelayTest):
  pass


class LookaheadTest(test_utils.SequenceLayerTest, spec.LookaheadTest):
  pass


class WindowTest(test_utils.SequenceLayerTest, spec.WindowTest):
  pass


class ReceptiveFieldTest(test_utils.SequenceLayerTest, spec.ReceptiveFieldTest):
  pass


class ValidationParityTest(
    test_utils.SequenceLayerTest, spec.ValidationParityTest
):
  pass


if __name__ == '__main__':
  test_utils.main()
