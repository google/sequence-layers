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
"""Shared behavior test suite for FFT sequence layers."""

# pylint: disable=abstract-method

import itertools
from typing import Any

from absl.testing import parameterized
import numpy as np
from sequence_layers.specs import test_utils as test_utils_spec


def _pad_or_truncate_np_for_fft(
    values: np.ndarray,
    padding: str,
    axis: int,
    required_input_length: int,
) -> np.ndarray:
  """NumPy reference pad/truncate along `axis` for FFT/IFFT/RFFT/IRFFT."""
  values = np.asarray(values)
  axis = axis % values.ndim
  axis_size = values.shape[axis]
  pad_amount = max(0, required_input_length - axis_size)
  if padding == 'center':
    left = pad_amount // 2
    right = pad_amount - left
  else:
    assert padding == 'right'
    left, right = 0, pad_amount
  if left or right:
    paddings = [(0, 0)] * values.ndim
    paddings[axis] = (left, right)
    values = np.pad(values, paddings)

  axis_size = values.shape[axis]
  trim_amount = max(0, axis_size - required_input_length)
  if trim_amount:
    start = trim_amount // 2 if padding == 'center' else 0
    slices = [slice(None)] * values.ndim
    slices[axis] = slice(start, start + required_input_length)
    values = values[tuple(slices)]
  return values


class SpectralLayerTest(test_utils_spec.SequenceLayerTest):
  """Base class for tests of spectral layers with `block_size == 1`."""

  def assert_spectral_layer(
      self,
      config: Any,
      x: Any,
      expected: np.ndarray,
      *,
      tol: float = 1e-5,
      contract_tol: float = 1e-5,
  ) -> None:
    """Checks the layer built from `config` on `x` against NumPy `expected`.

    Args:
      config: The layer config.
      x: The input sequence.
      expected: The expected output values, unmasked. Its dtype is the expected
        output dtype and its trailing dimensions the output channel shape.
      tol: Tolerance against `expected`.
      contract_tol: Tolerance passed to `verify_contract`.
    """
    layer = self.init_layer(config.make(), x)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, config.name)
    self.assertEqual(layer.get_output_shape_for_sequence(x), expected.shape[2:])
    y = self.verify_contract(
        layer, x, training=False, atol=contract_tol, rtol=contract_tol
    )
    y_expected = self.sl.Sequence(self.xp.array(expected), x.mask)
    self.assertEqual(y.dtype, y_expected.dtype)
    self.assertSequencesClose(y, y_expected.mask_invalid(), atol=tol, rtol=tol)


class FFTTest(SpectralLayerTest):
  """Shared behavior tests for FFT."""

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 32), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 32), -2)),
          (31, 32, 33),
          ('center', 'right'),
      )
  )
  def test_fft(
      self,
      shape_axis: tuple[tuple[int, ...], int],
      fft_length: int,
      padding: Any,
  ):
    shape, axis = shape_axis
    x = self.random_sequence(*shape, dtype=self.xp.complex64, low_length=1)
    expected = np.fft.fft(
        _pad_or_truncate_np_for_fft(
            np.asarray(x.mask_invalid().values), padding, axis, fft_length
        ),
        n=fft_length,
        axis=axis,
    )
    self.assert_spectral_layer(
        self.sl.FFT.Config(fft_length, axis=axis, padding=padding, name='fft'),
        x,
        expected.astype(np.complex64),
    )


class IFFTTest(SpectralLayerTest):
  """Shared behavior tests for IFFT."""

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 32), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 32), -2)),
          (31, 32, 33, None),
          ('center', 'right'),
      )
  )
  def test_ifft(
      self,
      shape_axis: tuple[tuple[int, ...], int],
      frame_length: int | None,
      padding: Any,
  ):
    shape, axis = shape_axis
    fft_length = shape[axis]
    x = self.random_sequence(*shape, dtype=self.xp.complex64, low_length=1)
    expected = _pad_or_truncate_np_for_fft(
        np.fft.ifft(
            np.asarray(x.mask_invalid().values), n=fft_length, axis=axis
        ),
        padding,
        axis,
        fft_length if frame_length is None else frame_length,
    )
    self.assert_spectral_layer(
        self.sl.IFFT.Config(
            frame_length=frame_length,
            axis=axis,
            padding=padding,
            name='ifft',
        ),
        x,
        expected.astype(np.complex64),
    )


class RFFTTest(SpectralLayerTest):
  """Shared behavior tests for RFFT."""

  def _run_rfft_test(
      self,
      shape_axis: tuple[tuple[int, ...], int],
      fft_length: int,
      padding: Any,
      dtype: Any,
  ) -> None:
    shape, axis = shape_axis
    x = self.random_sequence(*shape, dtype=dtype)
    x_f32 = np.asarray(
        x.mask_invalid().values.astype(self.xp.float32), dtype=np.float32
    )
    expected = np.fft.rfft(
        _pad_or_truncate_np_for_fft(x_f32, padding, axis, fft_length),
        n=fft_length,
        axis=axis,
    )
    self.assert_spectral_layer(
        self.sl.RFFT.Config(
            fft_length, axis=axis, padding=padding, name='rfft'
        ),
        x,
        expected.astype(np.complex64),
    )

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 32), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 32), -2)),
          (31, 32, 33),
          ('center', 'right'),
      )
  )
  def test_rfft(
      self,
      shape_axis: tuple[tuple[int, ...], int],
      fft_length: int,
      padding: Any,
  ):
    self._run_rfft_test(shape_axis, fft_length, padding, self.xp.float32)

  def test_rfft_bfloat16(self):
    self._run_rfft_test(((2, 3, 32), -1), 31, 'center', self.xp.bfloat16)


class IRFFTTest(SpectralLayerTest):
  """Shared behavior tests for IRFFT."""

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 17), -1), ((2, 3, 5, 17), -1), ((2, 3, 5, 17), -2)),
          (31, 32, 33, None),
          (32, None),
          ('center', 'right'),
      )
  )
  def test_irfft(
      self,
      shape_axis: tuple[tuple[int, ...], int],
      frame_length: int | None,
      fft_length: int | None,
      padding: Any,
  ):
    shape, axis = shape_axis
    x = self.random_sequence(*shape, dtype=self.xp.complex64)
    eff_fft_length = 2 * (shape[axis] - 1) if fft_length is None else fft_length
    expected = _pad_or_truncate_np_for_fft(
        np.fft.irfft(
            np.asarray(x.mask_invalid().values), n=eff_fft_length, axis=axis
        ),
        padding,
        axis,
        eff_fft_length if frame_length is None else frame_length,
    )
    self.assert_spectral_layer(
        self.sl.IRFFT.Config(
            fft_length,
            frame_length=frame_length,
            axis=axis,
            padding=padding,
            name='irfft',
        ),
        x,
        expected.astype(np.float32),
    )


class FFTInverseTTest(test_utils_spec.SequenceLayerTest):
  """Tests pseudo-inverse identities (`A B A = A`, `B A B = B`) on FFT/RFFT."""

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 31), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 33), -2)),
          (31, 32, 33),
          ('rfft', 'fft'),
          ('center', 'right'),
      )
  )
  def test_fft_inverse(
      self,
      shape_axis: tuple[tuple[int, ...], int],
      fft_length: int,
      mode: str,
      padding: Any,
  ):
    shape, axis = shape_axis
    if mode == 'rfft':
      fwd_cls = self.sl.RFFT.Config
      dtype = self.xp.float32
    else:
      fwd_cls = self.sl.FFT.Config
      dtype = self.xp.complex64

    x = self.random_sequence(*shape, dtype=dtype)
    frame_length = x.shape[axis]
    forward = self.init_layer(
        fwd_cls(fft_length, axis=axis, padding=padding, name='forward').make(),
        x,
    )
    y_a = forward.layer(x, training=False)
    if mode == 'rfft':
      bwd_config = self.sl.IRFFT.Config(
          fft_length,
          frame_length=frame_length,
          axis=axis,
          padding=padding,
          name='backward',
      )
    else:
      bwd_config = self.sl.IFFT.Config(
          frame_length=frame_length,
          axis=axis,
          padding=padding,
          name='backward',
      )
    backward = self.init_layer(bwd_config.make(), y_a)
    y_ba = backward.layer(y_a, training=False)
    y_aba = forward.layer(y_ba, training=False)
    y_baba = backward.layer(y_aba, training=False)

    self.assertSequencesClose(y_a, y_aba, atol=1e-5, rtol=1e-3)
    self.assertSequencesClose(y_ba, y_baba, atol=1e-5, rtol=1e-3)
