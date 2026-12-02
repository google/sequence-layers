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
"""Shared behavior test suite for STFT and spectrogram sequence layers."""

# pylint: disable=abstract-method

import importlib
import itertools
import math
from typing import Any

from absl.testing import parameterized
import numpy as np
from sequence_layers.specs import test_utils as test_utils_spec


def _signal_module(backend_sl: Any) -> Any:
  """Returns the backend's `sequence_layers.<backend>.signal` submodule."""
  return importlib.import_module(f'{backend_sl.__name__}.signal')


def _pad_or_truncate_frame_np(
    frames: np.ndarray, padding: str, target_length: int
) -> np.ndarray:
  """Pads or truncates `frames` along axis 2 to `target_length`."""
  cur = frames.shape[2]
  if cur < target_length:
    pad = target_length - cur
    if padding == 'center':
      left = pad // 2
    else:
      assert padding == 'right'
      left = 0
    paddings = [(0, 0), (0, 0), (left, pad - left)] + [(0, 0)] * (
        frames.ndim - 3
    )
    return np.pad(frames, paddings)
  if cur > target_length:
    trim = cur - target_length
    start = trim // 2 if padding == 'center' else 0
    return frames[:, :, start : start + target_length]
  return frames


def _explicit_time_padding_np(
    padding: str, frame_length: int, frame_step: int
) -> tuple[int, int]:
  match padding:
    case 'causal_valid' | 'causal':
      return (frame_length - 1, 0)
    case 'semicausal':
      pad_left = max(frame_length - frame_step, 0)
      return (pad_left, frame_length - 1 - pad_left)
    case 'reverse_causal_valid' | 'reverse_causal':
      return (0, frame_length - 1)
    case 'same':
      pad_amount = frame_length - 1
      pad_left = pad_amount // 2
      return (pad_left, pad_amount - pad_left)
    case 'valid':
      return (0, 0)
    case 'semicausal_full':
      return (max(frame_length - frame_step, 0), frame_length - 1)
    case _:
      raise ValueError(f'Unsupported padding: {padding}')


def _np_hann_periodic(length: int) -> np.ndarray:
  if length == 1:
    return np.ones(1, dtype=np.float32)
  return np.hanning(length + 1)[:length].astype(np.float32)


def _np_stft_reference(
    values: np.ndarray,
    frame_length: int,
    frame_step: int,
    fft_length: int,
    time_padding: str,
    fft_padding: str,
    output_magnitude: bool,
    apply_hann: bool = True,
) -> np.ndarray:
  """Independent pure-NumPy STFT reference oracle."""
  pad_l, pad_r = _explicit_time_padding_np(
      time_padding, frame_length, frame_step
  )
  padded = np.pad(
      values, [(0, 0), (pad_l, pad_r)] + [(0, 0)] * (values.ndim - 2)
  )
  total_t = padded.shape[1]
  out_span = max(0, total_t - (frame_length - 1))
  num_frames = (out_span + frame_step - 1) // frame_step
  needed = (num_frames - 1) * frame_step + frame_length if num_frames else 0
  if padded.shape[1] < needed:
    extra = needed - padded.shape[1]
    padded = np.pad(padded, [(0, 0), (0, extra)] + [(0, 0)] * (padded.ndim - 2))
  if num_frames:
    frames = np.stack(
        [
            padded[:, i * frame_step : i * frame_step + frame_length]
            for i in range(num_frames)
        ],
        axis=1,
    )
  else:
    frames = np.zeros(
        (values.shape[0], 0, frame_length) + values.shape[2:],
        dtype=values.dtype,
    )
  if apply_hann:
    win = _np_hann_periodic(frame_length).reshape(
        (1, 1, frame_length) + (1,) * (frames.ndim - 3)
    )
    frames = frames * win
  frames_fft_in = _pad_or_truncate_frame_np(frames, fft_padding, fft_length)
  spec_out = np.fft.rfft(frames_fft_in, n=fft_length, axis=2).astype(
      np.complex64
  )
  if output_magnitude:
    return np.abs(spec_out).astype(np.float32)
  return spec_out


def _assert_matches_per_channel(
    test: Any, layer: Any, x: Any, channel_shape: tuple[int, ...]
) -> None:
  """Checks `layer` on `x` against applying it to each trailing channel alone.

  Args:
    test: The running `test_utils_spec.SequenceLayerTest`.
    layer: An initialized layer.
    x: The input sequence, whose trailing dimensions are `channel_shape`.
    channel_shape: The extra channel dimensions that `layer` maps over.
  """
  y = test.verify_contract(layer, x, training=False)
  n = len(channel_shape)
  x_flat = x.apply_values(lambda v: v.reshape(v.shape[:-n] + (-1,)))
  ys = [
      layer.layer(x_flat.apply_values(lambda v, i=i: v[..., i]), training=False)
      for i in range(math.prod(channel_shape))
  ]
  stacked = test.xp.concatenate([y_i.values[..., None] for y_i in ys], axis=-1)
  y_expected = test.sl.Sequence(
      stacked.reshape(y.shape[: len(y.shape) - n] + channel_shape), ys[0].mask
  )
  test.assertSequencesClose(y, y_expected.mask_invalid(), atol=1e-5, rtol=1e-5)


class STFTTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for STFT."""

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
      output_magnitude: bool,
      frame_length: int,
      frame_step: int,
      fft_length: int,
      time_padding: Any,
      fft_padding: Any,
  ):
    batch_size, time = 2, 20
    x = self.random_sequence(batch_size, time)
    layer = self.sl.STFT.Config(
        output_magnitude=output_magnitude,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        time_padding=time_padding,
        fft_padding=fft_padding,
        name='stft',
    ).make()
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.block_size, frame_step)
    self.assertEqual(
        layer.supports_step,
        time_padding in (
            'causal_valid',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
        ),
    )
    self.assertEqual(1 / layer.output_ratio, frame_step)
    expected_input_latency = (
        frame_length - 1
        if time_padding in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(layer.input_latency, expected_input_latency)
    self.assertEqual(layer.output_latency, expected_input_latency // frame_step)
    self.assertEqual(layer.name, 'stft')
    self.assertEqual(
        layer.get_output_shape_for_sequence(x), (fft_length // 2 + 1,)
    )
    y = self.verify_contract(layer, x, training=False)

    ref = _np_stft_reference(
        np.asarray(x.mask_invalid().values),
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        time_padding=time_padding,
        fft_padding=fft_padding,
        output_magnitude=output_magnitude,
        apply_hann=True,
    )
    out_dtype = self.xp.float32 if output_magnitude else self.xp.complex64
    y_ref = self.sl.Sequence(
        self.xp.array(ref, dtype=out_dtype), y.mask
    ).mask_invalid()
    self.assertSequencesClose(y, y_ref, atol=1e-5, rtol=1e-5)

  @parameterized.product(channel_shape=((1,), (2,), (2, 3)))
  def test_multichannel_and_window_none(self, channel_shape: tuple[int, ...]):
    batch_size, time = 2, 20
    x = self.random_sequence(
        batch_size, time, *channel_shape, low_length=time // 2
    )
    layer = self.init_layer(
        self.sl.STFT.Config(
            output_magnitude=True,
            frame_length=8,
            frame_step=3,
            fft_length=8,
            time_padding='causal',
            fft_padding='right',
            name='stft',
        ).make(),
        x,
    )
    _assert_matches_per_channel(self, layer, x, channel_shape)

    # Setting window_fn=None leaves frames unwindowed.
    x_1d = self.random_sequence(2, 12)
    no_win = self.init_layer(
        self.sl.STFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            window_fn=None,
            time_padding='causal',
            output_magnitude=True,
        ).make(),
        x_1d,
    )
    y_nowin = self.verify_contract(no_win, x_1d, training=False)
    ref_nowin = _np_stft_reference(
        np.asarray(x_1d.mask_invalid().values),
        frame_length=4,
        frame_step=2,
        fft_length=4,
        time_padding='causal',
        fft_padding='right',
        output_magnitude=True,
        apply_hann=False,
    )
    self.assertSequencesClose(
        y_nowin,
        self.sl.Sequence(
            self.xp.array(ref_nowin, dtype=self.xp.float32), y_nowin.mask
        ).mask_invalid(),
        atol=1e-5,
        rtol=1e-5,
    )

  def test_stft_receptive_field_negative_and_zero_windows(self):
    x = self.random_sequence(2, 12, low_length=4)
    stft_neg = self.init_layer(
        self.sl.STFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='causal',
            window_fn=lambda n: -np.ones(n, dtype=np.float32),
        ).make(),
        x,
        bind_only=True,
    )
    self.assertEqual(stft_neg.receptive_field_per_step, {0: (-3, 0)})
    self.verify_contract(stft_neg, x, training=False)

    stft_zero = self.init_layer(
        self.sl.STFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='causal',
            window_fn=lambda n: np.zeros(n, dtype=np.float32),
        ).make(),
        x,
        bind_only=True,
    )
    self.assertEqual(stft_zero.receptive_field_per_step, {0: None})


class InverseSTFTTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for InverseSTFT."""

  @parameterized.parameters(
      itertools.product(
          (1, 2, 3, 4),
          (1, 2),
          (2, 3),
          ('causal', 'valid'),
          ('center', 'right'),
      )
  )
  def test_inverse_stft(
      self,
      frame_length: int,
      frame_step: int,
      fft_length: int,
      time_padding: Any,
      fft_padding: Any,
  ):
    if frame_length < frame_step:
      self.skipTest('frame_length < frame_step unsupported by OverlapAdd.')
    signal_mod = _signal_module(self.sl)
    batch_size, time = 2, 20
    x = self.random_sequence(
        batch_size, time, fft_length // 2 + 1, dtype=self.xp.complex64
    )
    inv_win_fn = signal_mod.inverse_stft_window_fn(
        frame_step, signal_mod.hann_window
    )
    layer = self.sl.InverseSTFT.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        window_fn=inv_win_fn,
        time_padding=time_padding,
        fft_padding=fft_padding,
        name='inverse_stft',
    ).make()
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, frame_step)
    self.assertEqual(layer.name, 'inverse_stft')
    self.assertEqual(layer.supports_step, time_padding == 'causal')
    self.assertEqual(layer.get_output_shape_for_sequence(x), ())
    y = self.verify_contract(layer, x, training=False)

    # Independent NumPy reference: IRFFT -> pad/trim to frame_length -> window
    # -> overlap-add -> causal tail trim.
    irfft_np = np.fft.irfft(
        np.asarray(x.mask_invalid().values), n=fft_length, axis=2
    ).astype(np.float32)
    irfft_np = _pad_or_truncate_frame_np(irfft_np, fft_padding, frame_length)
    win_np = np.asarray(
        inv_win_fn(frame_length, dtype=self.xp.float32), dtype=np.float32
    ).reshape(1, 1, frame_length)
    irfft_np = irfft_np * win_np
    out_len = frame_length + frame_step * (time - 1)
    ola_np = np.zeros((batch_size, out_len), dtype=np.float32)
    for t_idx in range(time):
      start = t_idx * frame_step
      ola_np[:, start : start + frame_length] += irfft_np[:, t_idx, :]
    if time_padding == 'causal':
      trim = max(frame_length - frame_step, 0)
      if trim:
        ola_np = ola_np[:, :-trim]
    y_ref = self.sl.Sequence(
        self.xp.array(ola_np, dtype=self.xp.float32), y.mask
    ).mask_invalid()
    self.assertSequencesClose(y, y_ref, atol=1e-5, rtol=1e-5)

  @parameterized.product(channel_shape=((1,), (2,), (2, 3)))
  def test_multichannel_and_window_none(self, channel_shape: tuple[int, ...]):
    signal_mod = _signal_module(self.sl)
    batch_size, time = 2, 20
    frame_length, frame_step, fft_length = 8, 3, 8
    x = self.random_sequence(
        batch_size,
        time,
        fft_length // 2 + 1,
        *channel_shape,
        low_length=time // 2,
        dtype=self.xp.complex64,
    )
    layer = self.init_layer(
        self.sl.InverseSTFT.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=signal_mod.inverse_stft_window_fn(
                frame_step, signal_mod.hann_window
            ),
            time_padding='causal',
            fft_padding='right',
            name='inverse_stft',
        ).make(),
        x,
    )
    _assert_matches_per_channel(self, layer, x, channel_shape)

    # Setting window_fn=None leaves frames unwindowed.
    x_1d = self.random_sequence(2, 6, 3, dtype=self.xp.complex64)
    nowin = self.init_layer(
        self.sl.InverseSTFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            window_fn=None,
            time_padding='causal',
        ).make(),
        x_1d,
    )
    self.verify_contract(nowin, x_1d, training=False)


class STFTPerfectReconstructionTest(test_utils_spec.SequenceLayerTest):
  """Tests `STFT` -> `InverseSTFT` reconstruction with `semicausal_full`."""

  @parameterized.parameters(
      itertools.product(
          ((32, 16, 32), (32, 8, 32), (32, 8, 64), (50, 15, 64)),
          (lambda s: s.hann_window, lambda s: s.hamming_window),
          ('center', 'right'),
      )
  )
  def test_stft_perfect_reconstruction_padding_semicausal_full(
      self,
      length_frame_step_fft: tuple[int, int, int],
      get_window: Any,
      fft_padding: Any,
  ):
    signal_mod = _signal_module(self.sl)
    fwd_win = get_window(signal_mod)
    frame_length, frame_step, fft_length = length_frame_step_fft
    batch_size = 2
    overlap = math.ceil(frame_length / frame_step)
    time = 2 * overlap * frame_length + 3

    x = self.random_sequence(batch_size, time, dtype=self.xp.float32)
    forward = self.init_layer(
        self.sl.STFT.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=fwd_win,
            time_padding='semicausal_full',
            fft_padding=fft_padding,
            name='stft',
        ).make(),
        x,
    )
    y = forward.layer(x, training=False)
    backward = self.init_layer(
        self.sl.InverseSTFT.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            fft_length=fft_length,
            window_fn=signal_mod.inverse_stft_window_fn(frame_step, fwd_win),
            time_padding='semicausal_full',
            fft_padding=fft_padding,
            name='inverse_stft',
        ).make(),
        y,
    )
    x_hat = backward.layer(y, training=False)

    size = x.shape[1]
    self.assertLess(size, x_hat.shape[1])

    x_vals = np.asarray(x.values)
    x_mask = np.asarray(x.mask, dtype=bool)
    x_hat_vals = np.asarray(x_hat.values)
    x_hat_mask = np.asarray(x_hat.mask, dtype=bool)

    mask_and = np.logical_and(x_mask, x_hat_mask[:, :size])
    np.testing.assert_allclose(
        x_vals * mask_and,
        x_hat_vals[:, :size] * mask_and,
        atol=1e-5,
        rtol=1e-5,
    )

    padded_x_mask = np.pad(x_mask, ((0, 0), (0, x_hat.shape[1] - size)))
    mask_xor = np.logical_xor(padded_x_mask, x_hat_mask)
    x_hat_masked = np.asarray(x_hat.mask_invalid().values)
    if np.any(mask_xor):
      self.assertTrue(np.all(np.abs(x_hat_masked[mask_xor]) < 1e-6))


class LinearToMelSpectrogramTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for LinearToMelSpectrogram."""

  def test_linear_to_mel_spectrogram_and_htk_dc_zeroing(self):
    batch_size, time, num_spectrogram_bins = 2, 3, 5
    x = self.random_sequence(batch_size, time, num_spectrogram_bins)
    layer = self.sl.LinearToMelSpectrogram.Config(
        num_mel_bins=8,
        sample_rate=400.0,
        lower_edge_hertz=1.0,
        upper_edge_hertz=200.0,
        name='linear_to_mel_spectrogram',
    ).make()
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'linear_to_mel_spectrogram')
    self.assertEqual(layer.get_output_shape_for_sequence(x), (8,))
    self.verify_contract(layer, x, training=False)

    # Pure DC energy (bin 0 = 5.0, bins 1..4 = 0.0) must map to all-zero mel
    # bins because HTK excludes the spectrogram DC bin (bands_to_zero = 1).
    dc_np = np.zeros((1, 2, 5), dtype=np.float32)
    dc_np[:, :, 0] = 5.0
    x_dc = self.sl.Sequence(
        self.xp.array(dc_np), self.xp.array(np.ones((1, 2), dtype=bool))
    )
    y_dc = layer.layer(x_dc, training=False)
    np.testing.assert_allclose(
        np.asarray(y_dc.values),
        np.zeros((1, 2, 8), dtype=np.float32),
        atol=1e-7,
    )
