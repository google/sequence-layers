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
"""Shared behavior test suite for DSP sequence layers."""

# pylint: disable=abstract-method

import dataclasses
import importlib
import itertools
from typing import Any, Literal, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import dsp as dsp_spec
from sequence_layers.specs._src import types as types_spec


def _signal_module(backend_sl: Any) -> Any:
  """Returns the backend's `sequence_layers.<backend>.signal` submodule."""
  return importlib.import_module(f'{backend_sl.__name__}.signal')


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests backend conformance to `specs._src.dsp.ModuleSpec`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: dsp_spec.ModuleSpec}

  def test_fft_and_ifft_preserve_type(self):
    self.assertTrue(issubclass(self.sl.FFT, self.sl.PreservesType))
    self.assertTrue(issubclass(self.sl.IFFT, self.sl.PreservesType))
    self.assertFalse(issubclass(self.sl.RFFT, self.sl.PreservesType))
    self.assertFalse(issubclass(self.sl.IRFFT, self.sl.PreservesType))


class FrameTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Frame (including `explicit_semicausal`)."""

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
  def test_frame(
      self,
      frame_length_frame_step: tuple[int, int],
      channel_shape: tuple[int, ...],
      padding: types_spec.PaddingModeString | Literal['explicit_semicausal'],
  ):
    batch_size = 2
    frame_length, frame_step = frame_length_frame_step
    explicit_padding: types_spec.PaddingModeString | tuple[int, int]
    if padding == 'explicit_semicausal':
      total_pad = frame_length - 1
      overlap = max(0, frame_length - frame_step)
      explicit_padding = (overlap, total_pad - overlap)
    else:
      explicit_padding = padding
    x = self.random_sequence(batch_size, 1, *channel_shape)
    layer = self.sl.Frame.Config(
        frame_length=frame_length,
        frame_step=frame_step,
        padding=explicit_padding,
        name='frame',
    ).make()
    layer = self.init_layer(layer, x)
    self.assertEqual(
        layer.supports_step,
        padding in (
            'causal_valid',
            'semicausal',
            'reverse_causal_valid',
            'causal',
            'reverse_causal',
            'explicit_semicausal',
        ),
    )
    self.assertEqual(layer.block_size, frame_step)
    self.assertEqual(1 / layer.output_ratio, frame_step)
    match padding:
      case 'causal_valid' | 'causal' | 'semicausal':
        expected_input_latency = 0
      case 'reverse_causal_valid' | 'reverse_causal':
        expected_input_latency = frame_length - 1
      case 'explicit_semicausal':
        expected_input_latency = (frame_length - 1) - max(
            0, frame_length - frame_step
        )
      case 'semicausal_full':
        expected_input_latency = frame_step - 1
      case _:
        expected_input_latency = 0
    self.assertEqual(layer.input_latency, expected_input_latency)
    self.assertEqual(layer.output_latency, expected_input_latency // frame_step)
    self.assertEqual(layer.name, 'frame')
    self.assertEqual(
        layer.get_output_shape_for_sequence(x),
        (frame_length,) + channel_shape,
    )

    for time in range(20 * layer.block_size - 1, 20 * layer.block_size + 2):
      x_t = self.random_sequence(
          batch_size, time, *channel_shape, low_length=time // 2
      )
      self.verify_contract(layer, x_t, training=False)

  @parameterized.product(
      padding=('causal', 'reverse_causal_valid'),
      get_dtype=(lambda xp: xp.int32, lambda xp: xp.bool_),
  )
  def test_frame_preserves_integer_and_bool_dtypes(
      self, padding: types_spec.PaddingModeString, get_dtype: Any
  ):
    dtype = get_dtype(self.xp)
    x = self.sl.Sequence.from_values(self.xp.zeros((2, 8, 3), dtype=dtype))
    layer = self.init_layer(
        self.sl.Frame.Config(4, 2, padding=padding).make(), x
    )
    self.assertEqual(layer.layer(x, training=False).dtype, dtype)
    state = layer.get_initial_state(2, x.channel_spec, training=False)
    y_step, _ = layer.step(x, state, training=False)
    self.assertEqual(y_step.dtype, dtype)

  def test_frame_length_one_preserves_masked_sequence_and_same_like_explicit(
      self,
  ):
    # Frame with frame_length == 1 preserves MaskedSequence.
    x = self.random_sequence(2, 6, 3)
    self.assertIsInstance(x, self.sl.MaskedSequence)
    fl1 = self.init_layer(
        self.sl.Frame.Config(
            frame_length=1, frame_step=2, padding='causal'
        ).make(),
        x,
    )
    y1 = fl1.layer(x, training=False)
    self.assertIsInstance(y1, self.sl.MaskedSequence)

    # Frame supports explicit tuple padding with
    # explicit_padding_is_same_like=True.
    fl_exp = self.init_layer(
        self.sl.Frame.Config(
            frame_length=4,
            frame_step=2,
            padding=(2, 1),
            explicit_padding_is_same_like=True,
        ).make(),
        x,
    )
    self.verify_contract(fl_exp, x, training=False)


class OverlapAddTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for OverlapAdd."""

  @parameterized.parameters(
      itertools.product(
          ((1, 1), (2, 1), (2, 2), (3, 2), (4, 2)),
          ((), (3,), (5, 9)),
          ('causal', 'valid', 'semicausal_full'),
      )
  )
  def test_overlap_add(
      self,
      frame_length_frame_step: tuple[int, int],
      inner_shape: tuple[int, ...],
      padding: Any,
  ):
    frame_length, frame_step = frame_length_frame_step
    for t in (34, 35):
      b = 2
      x = self.random_sequence(b, t, frame_length, *inner_shape)
      layer = self.sl.OverlapAdd.Config(
          frame_length=frame_length,
          frame_step=frame_step,
          padding=padding,
          name='overlap_add',
      ).make()
      layer = self.init_layer(layer, x)
      self.assertEqual(layer.supports_step, padding == 'causal')
      self.assertEqual(layer.block_size, 1)
      self.assertEqual(layer.output_ratio, frame_step)
      self.assertEqual(layer.name, 'overlap_add')
      self.assertEqual(layer.get_output_shape_for_sequence(x), inner_shape)
      self.verify_contract(layer, x, training=False)
      self.assertEmpty(self.get_variables(layer))

  @parameterized.product(
      frame_length_frame_step=[(1, 1), (2, 1), (3, 2), (4, 2)],
      inner_shape=[(), (5, 9)],
      padding=['causal', 'valid', 'semicausal_full'],
      random_lengths=[False, True],
  )
  def test_overlap_add_lengths_and_short_sequences(
      self,
      frame_length_frame_step: tuple[int, int],
      inner_shape: tuple[int, ...],
      padding: Any,
      random_lengths: bool,
  ):
    frame_length, frame_step = frame_length_frame_step
    x_init = self.random_sequence(2, 1, frame_length, *inner_shape)
    layer = self.init_layer(
        self.sl.OverlapAdd.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            padding=padding,
            name='overlap_add',
        ).make(),
        x_init,
    )

    for t in (1, 2, 8):
      with self.subTest(f'time{t}'):
        x = self.random_sequence(
            2,
            t,
            frame_length,
            *inner_shape,
            random_lengths=random_lengths,
        )
        self.verify_contract(layer, x, training=False)

    # Zero-length sequences (all mask entries False).
    x_zero = self.random_sequence(
        2,
        4,
        frame_length,
        *inner_shape,
        random_lengths=True,
        low_length=0,
        high_length=1,
    )
    self.verify_contract(layer, x_zero, training=False)

  @parameterized.parameters((1, 1), (2, 1), (2, 2), (3, 2), (5, 4))
  def test_frame_overlap_add_perfect(self, frame_length: int, frame_step: int):
    b, t = 2, 35
    x = self.random_sequence(b, t)
    forward = self.init_layer(
        self.sl.Frame.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            padding='semicausal_full',
            name='forward',
        ).make(),
        x,
    )
    y = forward.layer(x, training=False)
    backward = self.init_layer(
        self.sl.OverlapAdd.Config(
            frame_length=frame_length,
            frame_step=frame_step,
            padding='semicausal_full',
            name='backward',
        ).make(),
        y,
    )
    z = backward.layer(y, training=False)

    self.assertLessEqual(x.shape[1], z.shape[1])
    self.assertTrue(np.all(np.asarray(z.lengths()) >= np.asarray(x.lengths())))
    np.testing.assert_array_equal(
        np.asarray(z.mask[:, x.shape[1] :], dtype=bool),
        np.zeros((z.shape[0], z.shape[1] - x.shape[1]), dtype=bool),
    )

    z_values = np.asarray(z.values[:, : x.shape[1]])
    z_mask = np.asarray(z.mask[:, : x.shape[1]], dtype=bool)
    x_mask = np.asarray(x.mask, dtype=bool)
    difference_mask = np.logical_xor(x_mask, z_mask)
    if np.any(difference_mask):
      self.assertTrue(np.all(z_values[difference_mask] == 0))

  def test_overlap_add_semicausal_full_length_mask_and_rf(self):
    x = self.sl.Sequence(
        self.xp.array(np.ones((1, 3, 5), dtype=np.float32)),
        self.xp.array(np.array([[True, True, False]], dtype=bool)),
    )
    ola = self.init_layer(
        self.sl.OverlapAdd.Config(
            frame_length=5, frame_step=4, padding='semicausal_full'
        ).make(),
        x,
        bind_only=True,
    )
    self.assertEqual(
        ola.receptive_field_per_step,
        {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 1)},
    )
    y = ola.layer(x, training=False)
    self.assertEqual(y.shape, (1, 12))
    np.testing.assert_array_equal(
        np.asarray(y.mask, dtype=bool),
        np.array([[True] * 8 + [False] * 4], dtype=bool),
    )
    self.verify_contract(ola, x.mask_invalid(), training=False)
    for inner_shape in ((), (3,), (5, 9)):
      x_rand = self.random_sequence(2, 35, 5, *inner_shape)
      ola_rand = self.init_layer(
          self.sl.OverlapAdd.Config(
              frame_length=5, frame_step=4, padding='semicausal_full'
          ).make(),
          x_rand,
          bind_only=True,
      )
      self.verify_contract(ola_rand, x_rand, training=False)

    istft = self.init_layer(
        self.sl.InverseSTFT.Config(
            frame_length=5,
            frame_step=4,
            fft_length=8,
            window_fn=None,
            time_padding='semicausal_full',
        ).make(),
        self.random_sequence(1, 3, 5, dtype=self.xp.complex64),
        bind_only=True,
    )
    self.assertEqual(
        istft.receptive_field_per_step,
        {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 1)},
    )

  def test_step_zero_length_preserves_nonzero_state(self):
    x = self.random_sequence(2, 2, 4, 3, low_length=2)
    layer = self.init_layer(
        self.sl.OverlapAdd.Config(
            frame_length=4, frame_step=2, padding='causal', name='overlap_add'
        ).make(),
        x,
    )
    s0 = layer.get_initial_state(2, x.channel_spec, training=False)

    y1, s1 = layer.step(x[:, :1], s0, training=False)
    self.assertTrue(np.any(np.asarray(s1) != 0))

    y_empty, s_after = layer.step(x[:, :0], s1, training=False)
    self.assertEqual(y_empty.shape, (2, 0, 3))
    self.assertEqual(y_empty.mask.shape, (2, 0))
    np.testing.assert_array_equal(np.asarray(s_after), np.asarray(s1))

    y2, _ = layer.step(x[:, 1:2], s_after, training=False)
    y_ref, _ = layer.step(x, s0, training=False)
    self.assertSequencesClose(y1.concatenate(y2), y_ref)


class DelayTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Delay."""

  def test_delay_nonnegative(self):
    with self.assertRaises(ValueError):
      self.sl.Delay.Config(length=-1, name='delay')

  @parameterized.product(length=(0, 1, 4), delay_layer_output=(True, False))
  def test_delay(self, length: int, delay_layer_output: bool):
    x = self.random_sequence(2, 11, 3, 5)
    layer = self.init_layer(
        self.sl.Delay.Config(
            length=length, delay_layer_output=delay_layer_output, name='delay'
        ).make(),
        x,
    )
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, length)
    self.assertEqual(layer.output_latency, 0 if delay_layer_output else length)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'delay')
    self.assertEqual(layer.get_output_shape_for_sequence(x), (3, 5))
    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.shape[1], 11 + length if delay_layer_output else 11)


class LookaheadTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Lookahead."""

  def test_lookahead_nonnegative(self):
    with self.assertRaises(ValueError):
      self.sl.Lookahead.Config(length=-1, name='lookahead')

  @parameterized.product(length=(0, 1, 4))
  def test_lookahead(self, length: int):
    x = self.random_sequence(2, 11, 3, 5)
    layer = self.init_layer(
        self.sl.Lookahead.Config(length=length, name='lookahead').make(),
        x,
    )
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, length)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'lookahead')
    self.assertEqual(layer.get_output_shape_for_sequence(x), (3, 5))
    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.shape[1], 11 - length)

  def test_lookahead_preserve_length_in_layer(self):
    x = self.random_sequence(2, 11, 3, 5)
    layer = self.init_layer(
        self.sl.Lookahead.Config(
            length=2, preserve_length_in_layer=True, name='lookahead'
        ).make(),
        x,
    )
    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.shape[1], 11)


class WindowTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Window."""

  @parameterized.parameters((20, 2), (15, 3), (10, 4))
  def test_window(self, frame_step: int, frame_length_multiplier: int):
    signal_mod = _signal_module(self.sl)
    frame_length = frame_step * frame_length_multiplier
    batch = 2
    time = 11 * frame_step + frame_length
    seq_in = self.random_sequence(
        batch, time, low_length=2 * frame_length, dtype=self.xp.float32
    )
    module = self.init_layer(
        self.sl.Serial.Config(
            [
                self.sl.Frame.Config(
                    frame_length=frame_length,
                    frame_step=frame_step,
                    padding='semicausal',
                ),
                self.sl.Window.Config(
                    axis=2,
                    window_fn=signal_mod.hamming_window,
                ),
                self.sl.Window.Config(
                    axis=2,
                    window_fn=signal_mod.inverse_stft_window_fn(
                        frame_step, signal_mod.hamming_window
                    ),
                ),
                self.sl.OverlapAdd.Config(
                    frame_length=frame_length,
                    frame_step=frame_step,
                    padding='causal',
                ),
                self.sl.Lookahead.Config(frame_length - frame_step),
            ],
            name='test',
        ).make(),
        seq_in,
    )
    seq_out = module.layer(seq_in, training=False)
    expected = self.sl.Sequence.from_lengths(
        seq_in.values[:, : -frame_length + frame_step], seq_out.lengths()
    )
    self.assertSequencesClose(expected, seq_out)

  @parameterized.parameters((0,), (1,), (-2,), (-3,), (3,))
  def test_window_invalid_axis(self, axis: int):
    signal_mod = _signal_module(self.sl)
    seq_in = self.random_sequence(2, 5, 1)
    module = self.init_layer(
        self.sl.Window.Config(
            axis=axis, window_fn=signal_mod.hamming_window, name='test'
        ).make(),
        seq_in,
        bind_only=True,
    )
    with self.assertRaises(ValueError):
      module.layer(seq_in, training=False, constants=None)

  def test_window_preserves_bfloat16(self):
    signal_mod = _signal_module(self.sl)
    x = self.random_sequence(2, 4, 8, dtype=self.xp.bfloat16)
    layer = self.init_layer(
        self.sl.Window.Config(axis=-1, window_fn=signal_mod.hann_window).make(),
        x,
    )
    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.dtype, self.xp.bfloat16)

  def test_window_none(self):
    seq_in = self.random_sequence(2, 5, 4, dtype=self.xp.float32)
    module = self.init_layer(
        self.sl.Window.Config(axis=2, window_fn=None, name='test').make(),
        seq_in,
    )
    seq_out = self.verify_contract(module, seq_in, training=False)
    self.assertSequencesEqual(seq_in.mask_invalid(), seq_out)


class ReceptiveFieldTest(test_utils_spec.SequenceLayerTest):
  """Tests `receptive_field_per_step` literals."""

  def test_receptive_field_per_step_literals(self):
    signal_mod = _signal_module(self.sl)
    x1 = self.random_sequence(1, 4, 2)

    d_true = self.init_layer(
        self.sl.Delay.Config(3, delay_layer_output=True).make(),
        x1,
        bind_only=True,
    )
    self.assertEqual(d_true.receptive_field_per_step, {0: (-3, -3)})

    d_false = self.init_layer(
        self.sl.Delay.Config(3, delay_layer_output=False).make(),
        x1,
        bind_only=True,
    )
    self.assertEqual(d_false.receptive_field_per_step, {0: (0, 0)})

    look = self.init_layer(
        self.sl.Lookahead.Config(3).make(), x1, bind_only=True
    )
    self.assertEqual(look.receptive_field_per_step, {0: (3, 3)})

    fr_c = self.init_layer(
        self.sl.Frame.Config(4, 2, 'causal').make(), x1, bind_only=True
    )
    self.assertEqual(fr_c.receptive_field_per_step, {0: (-3, 0)})

    fr_rc = self.init_layer(
        self.sl.Frame.Config(4, 2, 'reverse_causal_valid').make(),
        x1,
        bind_only=True,
    )
    self.assertEqual(fr_rc.receptive_field_per_step, {0: (0, 3)})

    ola_c = self.init_layer(
        self.sl.OverlapAdd.Config(4, 2, 'causal').make(),
        self.random_sequence(1, 4, 4),
        bind_only=True,
    )
    self.assertEqual(ola_c.receptive_field_per_step, {0: (-1, 0), 1: (-1, 0)})

    ola_sf = self.init_layer(
        self.sl.OverlapAdd.Config(4, 2, 'semicausal_full').make(),
        self.random_sequence(1, 4, 4),
        bind_only=True,
    )
    self.assertEqual(ola_sf.receptive_field_per_step, {0: (0, 1), 1: (0, 1)})

    # For reverse_causal STFT (960/480/960) with a Hann window, Hann[0] == 0
    # trims step 0 to (1, 959).
    stft_960 = self.init_layer(
        self.sl.STFT.Config(
            960,
            480,
            960,
            window_fn=signal_mod.hann_window,
            time_padding='reverse_causal',
        ).make(),
        self.random_sequence(1, 960),
        bind_only=True,
    )
    self.assertEqual(stft_960.receptive_field_per_step, {0: (1, 959)})

    # For causal InverseSTFT (960/480/960) with an inverse Hann window,
    # phase 0 reads (-1, -1) and phases 1..479 read (-1, 0).
    istft_960 = self.init_layer(
        self.sl.InverseSTFT.Config(
            960,
            480,
            960,
            window_fn=signal_mod.inverse_stft_window_fn(
                480, signal_mod.hann_window
            ),
            time_padding='causal',
        ).make(),
        self.random_sequence(1, 4, 481, dtype=self.xp.complex64),
        bind_only=True,
    )
    rf_istft = istft_960.receptive_field_per_step
    expected_istft = {0: (-1, -1)} | {i: (-1, 0) for i in range(1, 480)}
    self.assertEqual(rf_istft, expected_istft)


class ValidationParityTest(test_utils_spec.SequenceLayerTest):
  """Tests Config, shape, dtype, replace, and direct-instantiation parity."""

  def test_invalid_configs_rejected_at_construction(self):
    sl = self.sl
    bad_pad: Any = 'invalid'
    invalid_builders = (
        lambda: sl.Frame.Config(frame_length=0, frame_step=1),
        lambda: sl.Frame.Config(frame_length=4, frame_step=0),
        lambda: sl.OverlapAdd.Config(frame_length=0, frame_step=1),
        lambda: sl.OverlapAdd.Config(frame_length=4, frame_step=0),
        lambda: sl.OverlapAdd.Config(frame_length=2, frame_step=4),
        lambda: sl.OverlapAdd.Config(
            frame_length=4, frame_step=2, padding='reverse_causal'
        ),
        lambda: sl.FFT.Config(fft_length=0),
        lambda: sl.FFT.Config(padding=bad_pad),
        lambda: sl.IFFT.Config(fft_length=0),
        lambda: sl.IFFT.Config(frame_length=0),
        lambda: sl.RFFT.Config(fft_length=0),
        lambda: sl.IRFFT.Config(fft_length=0),
        lambda: sl.IRFFT.Config(frame_length=0),
        lambda: sl.STFT.Config(frame_length=0, frame_step=1, fft_length=4),
        lambda: sl.STFT.Config(frame_length=4, frame_step=0, fft_length=4),
        lambda: sl.STFT.Config(frame_length=4, frame_step=1, fft_length=0),
        lambda: sl.InverseSTFT.Config(
            frame_length=0, frame_step=1, fft_length=4
        ),
        lambda: sl.InverseSTFT.Config(
            frame_length=2, frame_step=4, fft_length=4
        ),
        lambda: sl.InverseSTFT.Config(
            frame_length=4, frame_step=2, fft_length=0
        ),
        lambda: sl.InverseSTFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='reverse_causal',
        ),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=0,
            sample_rate=16000.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=8000.0,
        ),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=0.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=8000.0,
        ),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=-1.0,
            upper_edge_hertz=8000.0,
        ),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=4000.0,
            upper_edge_hertz=2000.0,
        ),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=9000.0,
        ),
    )
    for builder in invalid_builders:
      with self.assertRaises(ValueError):
        builder()

  def test_invalid_shapes_and_axes_rejected(self):
    sl = self.sl
    x_f32 = self.random_sequence(2, 4, 4, dtype=self.xp.float32)
    x_c64 = self.random_sequence(2, 4, 4, dtype=self.xp.complex64)
    x_istft = self.random_sequence(2, 4, 3, dtype=self.xp.complex64)

    # Rank-2 inputs (empty channel_shape) are rejected in get_output_shape.
    rank3_cases = (
        (sl.OverlapAdd.Config(4, 2, 'causal'), x_f32),
        (sl.FFT.Config(), x_c64),
        (sl.IFFT.Config(), x_c64),
        (sl.RFFT.Config(), x_f32),
        (sl.IRFFT.Config(), x_c64),
        (sl.InverseSTFT.Config(4, 2, 4), x_istft),
        (sl.LinearToMelSpectrogram.Config(4, 16000.0, 0.0, 8000.0), x_f32),
        (sl.Window.Config(axis=-1), x_f32),
    )
    for config, valid_x in rank3_cases:
      layer = self.init_layer(config.make(), valid_x, bind_only=True)
      with self.assertRaises(ValueError):
        layer.get_output_shape(())

    # Zero-sized channel axis is rejected in get_output_shape.
    for config, valid_x in (
        (sl.Window.Config(axis=-1), x_f32),
        (sl.FFT.Config(), x_c64),
        (sl.IFFT.Config(), x_c64),
        (sl.RFFT.Config(), x_f32),
        (sl.IRFFT.Config(fft_length=4), x_c64),
    ):
      layer = self.init_layer(config.make(), valid_x, bind_only=True)
      with self.assertRaises(ValueError):
        layer.get_output_shape((0,))

    # IRFFT with fft_length=None and LinearToMelSpectrogram require >= 2 bins.
    irfft = self.init_layer(sl.IRFFT.Config().make(), x_c64, bind_only=True)
    mel = self.init_layer(
        sl.LinearToMelSpectrogram.Config(4, 16000.0, 0.0, 8000.0).make(),
        x_f32,
        bind_only=True,
    )
    with self.assertRaises(ValueError):
      irfft.get_output_shape((1,))
    with self.assertRaises(ValueError):
      mel.get_output_shape((1,))

    # Out-of-bounds and batch/time FFT axes are rejected in get_output_shape.
    for bad_axis in (0, 1, 5, -2, -5):
      fft = self.init_layer(
          sl.FFT.Config(axis=bad_axis).make(), x_c64, bind_only=True
      )
      with self.assertRaises(ValueError):
        fft.get_output_shape((4,))

  def test_invalid_dtypes_rejected(self):
    sl = self.sl
    x_f32 = self.random_sequence(2, 4, 4, dtype=self.xp.float32)
    x_c64 = self.random_sequence(2, 4, 4, dtype=self.xp.complex64)
    x_istft = self.random_sequence(2, 4, 3, dtype=self.xp.complex64)

    # Integer and boolean dtypes are rejected across spectral and window layers.
    for config, valid_x in (
        (sl.Window.Config(axis=-1), x_f32),
        (sl.FFT.Config(), x_c64),
        (sl.IFFT.Config(), x_c64),
        (sl.RFFT.Config(), x_f32),
        (sl.IRFFT.Config(), x_c64),
        (
            sl.STFT.Config(4, 2, 4),
            self.random_sequence(2, 8, dtype=self.xp.float32),
        ),
        (sl.InverseSTFT.Config(4, 2, 4), x_istft),
        (sl.LinearToMelSpectrogram.Config(4, 16000.0, 0.0, 8000.0), x_f32),
    ):
      layer = self.init_layer(config.make(), valid_x, bind_only=True)
      for bad_dtype in (self.xp.int32, self.xp.bool_):
        with self.assertRaises(ValueError):
          layer.get_output_dtype(bad_dtype)

    # Window with window_fn=None preserves integer dtypes.
    win_none = self.init_layer(
        sl.Window.Config(axis=-1, window_fn=None).make(), x_f32, bind_only=True
    )
    self.assertEqual(win_none.get_output_dtype(self.xp.int32), self.xp.int32)

    # Complex-only layers reject real float32.
    for config, valid_x in (
        (sl.FFT.Config(), x_c64),
        (sl.IFFT.Config(), x_c64),
        (sl.IRFFT.Config(), x_c64),
        (sl.InverseSTFT.Config(4, 2, 4), x_istft),
    ):
      layer = self.init_layer(config.make(), valid_x, bind_only=True)
      with self.assertRaises(ValueError):
        layer.get_output_dtype(self.xp.float32)

    # Real-floating-only layers reject complex64.
    for config in (
        sl.Window.Config(axis=-1),
        sl.RFFT.Config(),
        sl.STFT.Config(4, 2, 4),
        sl.LinearToMelSpectrogram.Config(4, 16000.0, 0.0, 8000.0),
    ):
      valid = (
          self.random_sequence(2, 8, dtype=self.xp.float32)
          if isinstance(config, sl.STFT.Config)
          else x_f32
      )
      layer = self.init_layer(config.make(), valid, bind_only=True)
      with self.assertRaises(ValueError):
        layer.get_output_dtype(self.xp.complex64)

  def test_config_replace_and_direct_instantiation(self):
    sl = self.sl
    signal_mod = _signal_module(sl)
    configs = (
        (sl.Delay, sl.Delay.Config(length=2)),
        (sl.Lookahead, sl.Lookahead.Config(length=2)),
        (sl.Window, sl.Window.Config(axis=-1)),
        (sl.Frame, sl.Frame.Config(frame_length=4, frame_step=2)),
        (
            sl.Frame,
            sl.Frame.Config(
                frame_length=4,
                frame_step=2,
                padding=(2, 1),
                explicit_padding_is_same_like=True,
            ),
        ),
        (
            sl.OverlapAdd,
            sl.OverlapAdd.Config(
                frame_length=4, frame_step=2, padding='causal'
            ),
        ),
        (sl.FFT, sl.FFT.Config(fft_length=8)),
        (sl.IFFT, sl.IFFT.Config(fft_length=8, frame_length=6)),
        (sl.RFFT, sl.RFFT.Config(fft_length=8)),
        (sl.IRFFT, sl.IRFFT.Config(fft_length=8, frame_length=6)),
        (sl.STFT, sl.STFT.Config(frame_length=8, frame_step=4, fft_length=8)),
        (
            sl.InverseSTFT,
            sl.InverseSTFT.Config(
                frame_length=8,
                frame_step=4,
                fft_length=8,
                window_fn=signal_mod.inverse_stft_window_fn(
                    4, signal_mod.hann_window
                ),
            ),
        ),
        (
            sl.LinearToMelSpectrogram,
            sl.LinearToMelSpectrogram.Config(4, 16000.0, 80.0, 7600.0),
        ),
    )
    for layer_cls, config in configs:
      self.assertEqual(dataclasses.replace(config), config)
      direct: Any = layer_cls
      layer_direct = direct(config)
      layer_made = config.make()
      self.assertEqual(layer_direct.config, layer_made.config)
