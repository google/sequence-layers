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
"""Unit tests for MLX window functions and Mel spectrogram weight matrices."""

from absl.testing import parameterized
import mlx.core as mx
import numpy as np
from sequence_layers.mlx import signal
from sequence_layers.mlx import test_utils


class WindowFunctionsTest(parameterized.TestCase):
  """Tests Hann, Hamming, and inverse-STFT window functions."""

  @parameterized.product(length=(1, 3, 5, 64, 65), periodic=(True, False))
  def test_hann_and_hamming_oracles(self, length: int, periodic: bool):
    # A periodic window of length N equals the first N samples of an
    # (N+1)-point symmetric NumPy window (including odd N).
    for window_fn, np_window in (
        (signal.hann_window, np.hanning),
        (signal.hamming_window, np.hamming),
    ):
      with self.subTest(window_fn.__name__):
        window = window_fn(length, periodic=periodic)
        self.assertIsInstance(window, np.ndarray)
        self.assertEqual(window.dtype, np.float32)
        if length == 1:
          expected = np.ones(1)
        elif periodic:
          expected = np_window(length + 1)[:length]
        else:
          expected = np_window(length)
        np.testing.assert_allclose(window, expected, atol=1e-6)

  def test_odd_periodic_denominator_literal(self):
    # N=3, periodic=True -> denominator is N = 3, giving [0, 0.75, 0.75]
    # (whereas even = 1 - N % 2 would produce symmetric [0, 1, 0]).
    w3 = signal.hann_window(3, periodic=True, dtype=mx.float64)
    np.testing.assert_allclose(w3, np.array([0.0, 0.75, 0.75]), atol=1e-12)
    self.assertFalse(np.allclose(w3, np.array([0.0, 1.0, 0.0])))

  def test_mx_dtype_and_zero_length_support(self):
    # Accept mx.Dtype and return a host np.ndarray.
    for mx_dt, expected_np_dt in (
        (mx.float16, np.float16),
        (mx.float32, np.float32),
        (mx.float64, np.float64),
        (mx.bfloat16, np.float32),
    ):
      w = signal.hann_window(8, dtype=mx_dt)
      self.assertIsInstance(w, np.ndarray)
      self.assertEqual(w.dtype, expected_np_dt)
      w_hamm = signal.hamming_window(8, dtype=mx_dt)
      self.assertIsInstance(w_hamm, np.ndarray)
      self.assertEqual(w_hamm.dtype, expected_np_dt)

    w0 = signal.hann_window(0, dtype=mx.float32)
    self.assertEqual(w0.shape, (0,))
    self.assertEqual(w0.dtype, np.float32)

    # Integer dtypes (used by InverseSTFT.receptive_field_per_step) promote to
    # float64 so window weights in (0, 1) do not truncate to 0.
    inv_fn = signal.inverse_stft_window_fn(4, signal.hann_window)
    inv_int = inv_fn(8, dtype=mx.int32)
    self.assertIsInstance(inv_int, np.ndarray)
    self.assertTrue(np.all(inv_int[1:] > 0.0))
    inv_1 = inv_fn(1, dtype=mx.int32)
    np.testing.assert_allclose(inv_1, np.array([1.0]))

  @parameterized.parameters((128, 64), (65, 32), (3, 2))
  def test_inverse_stft_window_unit_gain_and_float64_precision(
      self, frame_length: int, frame_step: int
  ):
    fwd = signal.hann_window(frame_length, dtype=mx.float64)
    inv = signal.inverse_stft_window_fn(frame_step, signal.hann_window)(
        frame_length, dtype=mx.float64
    )
    self.assertEqual(inv.dtype, np.float64)
    overlaps = -(-frame_length // frame_step)
    prod = np.pad(fwd * inv, [(0, overlaps * frame_step - frame_length)])
    phase_gain = np.sum(prod.reshape(overlaps, frame_step), axis=0)
    fwd_sq = np.pad(fwd * fwd, [(0, overlaps * frame_step - frame_length)])
    nonzero_phase = np.sum(fwd_sq.reshape(overlaps, frame_step), axis=0) > 0
    np.testing.assert_allclose(
        phase_gain[nonzero_phase],
        np.ones(np.count_nonzero(nonzero_phase), dtype=np.float64),
        atol=1e-12,
    )


class FrameOverlapAddAndMelTest(parameterized.TestCase):
  """Tests `signal.frame`, `signal.overlap_and_add`, and mel weight matrix."""

  def test_frame_padding_modes_and_nan_safety(self):
    x = mx.arange(1, 6, dtype=mx.int32)
    np.testing.assert_array_equal(
        np.array(
            signal.frame(x, frame_length=2, frame_step=2, pad_mode='causal')
        ),
        np.array([[0, 1], [2, 3], [4, 5]]),
    )
    np.testing.assert_array_equal(
        np.array(
            signal.frame(x, frame_length=2, frame_step=2, pad_mode='semicausal')
        ),
        np.array([[1, 2], [3, 4], [5, 0]]),
    )
    np.testing.assert_array_equal(
        np.array(
            signal.frame(x, frame_length=3, frame_step=2, pad_mode=(1, 1))
        ),
        np.array([[0, 1, 2], [2, 3, 4], [4, 5, 0]]),
    )

    # Empty / insufficient input length for 'valid'.
    empty = signal.frame(
        mx.zeros((2, 0, 3), dtype=mx.float32),
        frame_length=4,
        frame_step=2,
        axis=1,
        pad_mode='valid',
    )
    self.assertEqual(empty.shape, (2, 0, 4, 3))

    # Fast path 2 (k = 2) isolates NaN and Inf values to overlapping frames.
    x_nan_np = np.arange(16, dtype=np.float32)
    x_nan_np[3] = np.nan
    x_nan_np[7] = np.inf
    framed = np.array(
        signal.frame(
            mx.array(x_nan_np), frame_length=4, frame_step=2, pad_mode='valid'
        )
    )
    self.assertEqual(framed.shape, (7, 4))
    self.assertTrue(np.isnan(framed[1, 1]))
    self.assertFalse(np.isnan(framed[2, 0]))
    self.assertTrue(np.isinf(framed[3, 1]))

  @parameterized.parameters((4, 4), (4, 2), (3, 2))
  def test_frame_nonzero_pad_value(self, frame_length: int, frame_step: int):
    # (4, 4) reshapes blocks, (4, 2) tiles step blocks, and (3, 2) gathers.
    x = np.arange(1, 9, dtype=np.float32)
    padded = np.pad(x, (2, 1), constant_values=-7.0)
    num_frames = (padded.size - frame_length) // frame_step + 1
    expected = np.stack([
        padded[i * frame_step : i * frame_step + frame_length]
        for i in range(num_frames)
    ])
    actual = signal.frame(
        mx.array(x),
        frame_length=frame_length,
        frame_step=frame_step,
        pad_mode=(2, 1),
        pad_value=-7.0,
    )
    np.testing.assert_array_equal(np.array(actual), expected)

  def test_overlap_and_add_literals_and_empty(self):
    x = mx.arange(1, 6, dtype=mx.int32)
    y = signal.frame(
        x, frame_length=2, frame_step=3, pad_mode='reverse_causal_valid'
    )
    z = signal.overlap_and_add(y, frame_step=3)
    np.testing.assert_array_equal(np.array(z), np.array([1, 2, 0, 4, 5]))

    empty_ola = signal.overlap_and_add(
        mx.zeros((2, 0, 4), dtype=mx.float32), frame_step=2
    )
    self.assertEqual(empty_ola.shape, (2, 0))

  def test_linear_to_mel_weight_matrix_htk_and_validation(self):
    w = signal.linear_to_mel_weight_matrix(
        num_mel_bins=4,
        num_spectrogram_bins=9,
        sample_rate=16000.0,
        lower_edge_hertz=0.0,
        upper_edge_hertz=8000.0,
        dtype=mx.float32,
    )
    self.assertIsInstance(w, np.ndarray)
    self.assertEqual(w.shape, (9, 4))
    self.assertEqual(w.dtype, np.float32)
    # HTK zeroes the DC bin (row 0).
    np.testing.assert_array_equal(w[0], np.zeros(4, dtype=np.float32))
    self.assertGreater(float(np.sum(w[1:])), 0.0)

    with self.assertRaises(ValueError):
      signal.linear_to_mel_weight_matrix(num_mel_bins=0)
    with self.assertRaises(ValueError):
      signal.linear_to_mel_weight_matrix(lower_edge_hertz=-1.0)
    with self.assertRaises(ValueError):
      signal.linear_to_mel_weight_matrix(
          lower_edge_hertz=4000.0, upper_edge_hertz=2000.0
      )
    with self.assertRaises(ValueError):
      signal.linear_to_mel_weight_matrix(
          sample_rate=8000.0, upper_edge_hertz=5000.0
      )


if __name__ == '__main__':
  test_utils.main()
