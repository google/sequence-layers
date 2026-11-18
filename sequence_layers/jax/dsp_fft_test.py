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
"""Tests for JAX FFT and DFT sequence layers."""

import itertools
from typing import cast

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import dsp
from sequence_layers.jax import test_utils


def _pad_or_truncate_for_fft(values, padding, axis, required_input_length):
  axis_size = values.shape[axis]
  pad_amount = max(0, required_input_length - axis_size)
  if padding == 'center':
    left = pad_amount // 2
    right = pad_amount - left
  else:
    assert padding == 'right'
    left, right = 0, pad_amount

  paddings = [(0, 0)] * values.ndim
  paddings[axis] = (left, right)
  values = np.pad(values, paddings)
  axis_size = values.shape[axis]

  trim_amount = max(0, axis_size - required_input_length)
  if padding == 'center':
    left = trim_amount // 2
  else:
    left = 0
  return jax.lax.slice_in_dim(values, left, required_input_length, axis=axis)


class FFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 32), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 32), -2)),
          (31, 32, 33),
          ('center', 'right'),
      )
  )
  def test_fft(self, shape_axis, fft_length, padding):
    shape, axis = shape_axis
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape, dtype=jnp.complex64, low_length=1)
    l = dsp.FFT.Config(
        fft_length, axis=axis, padding=padding, name='fft'
    ).make()
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'fft')
    channel_shape = list(shape[2:])
    channel_shape[axis] = fft_length
    self.assertEqual(l.get_output_shape_for_sequence(x), tuple(channel_shape))
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check that the result is the same as manually padding/truncating followed
    # by the FFT.
    def apply_fft(values):
      values = _pad_or_truncate_for_fft(values, padding, axis, fft_length)
      return np.fft.fft(values, n=fft_length, axis=axis)

    y_expected = x.apply_values(apply_fft).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)
    self.assertEqual(y.shape[axis], fft_length)


class IFFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 32), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 32), -2)),
          (31, 32, 33, None),
          ('center', 'right'),
      )
  )
  def test_ifft(self, shape_axis, frame_length, padding):
    shape, axis = shape_axis
    key = jax.random.PRNGKey(1234)

    # The length of the input sequence.
    fft_length = shape[axis]

    x = test_utils.random_sequence(*shape, dtype=jnp.complex64)
    l = dsp.IFFT.Config(
        fft_length,
        frame_length=frame_length,
        axis=axis,
        padding=padding,
        name='ifft',
    ).make()

    # If frame_length is not provided, it should be infered from the input
    # length by IFFT to be the same as fft_length.
    if frame_length is None:
      frame_length = fft_length

    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'ifft')
    channel_shape = list(shape[2:])
    channel_shape[axis] = frame_length
    self.assertEqual(l.get_output_shape_for_sequence(x), tuple(channel_shape))
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check that the result is the same as manually padding/truncating followed
    # by the IFFT.
    def apply_fft(values):
      values = np.fft.ifft(values, n=fft_length, axis=axis)
      return _pad_or_truncate_for_fft(values, padding, axis, frame_length)

    y_expected = x.apply_values(apply_fft).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)
    self.assertEqual(y.shape[axis], frame_length)


class RFFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  def run_rfft_test(self, shape_axis, fft_length, padding, dtype):
    shape, axis = shape_axis
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape, dtype=dtype)
    l = dsp.RFFT.Config(
        fft_length, axis=axis, padding=padding, name='rfft'
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'rfft')

    channel_shape = list(shape[2:])
    channel_shape[axis] = fft_length // 2 + 1
    self.assertEqual(l.get_output_shape_for_sequence(x), tuple(channel_shape))
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check that the result is the same as manually padding/truncating followed
    # by the RFFT.
    def apply_fft(values):
      values = _pad_or_truncate_for_fft(values, padding, axis, fft_length)
      return np.fft.rfft(values, n=fft_length, axis=axis)

    y_expected = x.apply_values(apply_fft).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)
    self.assertEqual(y.shape[axis], fft_length // 2 + 1)

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 32), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 32), -2)),
          (31, 32, 33),
          ('center', 'right'),
      )
  )
  def test_rfft(self, shape_axis, fft_length, padding):
    self.run_rfft_test(
        shape_axis=shape_axis,
        fft_length=fft_length,
        padding=padding,
        dtype=jnp.float32,
    )

  def test_rfft_bfloat16(self):
    self.run_rfft_test(
        shape_axis=((2, 3, 32), -1),
        fft_length=31,
        padding='center',
        dtype=jnp.bfloat16,
    )


class DFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  def run_dft_test(
      self, shape_axis, dft_length, padding, dtype, output_magnitude
  ):
    shape, axis = shape_axis
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape, dtype=dtype, low_length=1)
    l = dsp.DFT.Config(
        dft_length,
        axis=axis,
        padding=padding,
        output_magnitude=output_magnitude,
        precision='highest',
        name='dft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    is_64bit = jnp.dtype(dtype) in (jnp.float64, jnp.complex128)
    if output_magnitude:
      expected_dtype = jnp.float64 if is_64bit else jnp.float32
    else:
      expected_dtype = jnp.complex128 if is_64bit else jnp.complex64

    expected_length = dft_length or shape[axis]
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'dft')
    self.assertEqual(l.get_output_dtype(dtype), expected_dtype)
    channel_shape = list(shape[2:])
    channel_shape[axis] = expected_length
    self.assertEqual(l.get_output_shape_for_sequence(x), tuple(channel_shape))
    contract_tol = 1e-12 if is_64bit else 1e-5
    y = self.verify_contract(
        l, x, training=False, atol=contract_tol, rtol=contract_tol
    )
    self.assertEqual(y.dtype, expected_dtype)
    self.assertEmpty(l.variables)

    def apply_dft(values):
      values = _pad_or_truncate_for_fft(values, padding, axis, expected_length)
      spectrum = np.fft.fft(
          np.asarray(values, dtype=np.complex128), n=expected_length, axis=axis
      )
      if output_magnitude:
        return np.abs(spectrum).astype(np.dtype(expected_dtype))
      return spectrum.astype(np.dtype(expected_dtype))

    y_expected = x.apply_values(apply_dft).mask_invalid()
    ref_tol = 1e-12 if is_64bit else 1e-4
    self.assertSequencesClose(y, y_expected, atol=ref_tol, rtol=ref_tol)
    self.assertEqual(y.shape[axis], expected_length)

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 16), -1), ((2, 3, 5, 16), -1), ((2, 3, 5, 16), -2)),
          (15, 16, 17, None),
          ('center', 'right'),
          (False, True),
      )
  )
  def test_dft_complex(self, shape_axis, dft_length, padding, output_magnitude):
    self.run_dft_test(
        shape_axis=shape_axis,
        dft_length=dft_length,
        padding=padding,
        dtype=jnp.complex64,
        output_magnitude=output_magnitude,
    )

  @parameterized.product(
      dtype=(jnp.float32, jnp.bfloat16, jnp.float16),
      output_magnitude=(False, True),
  )
  def test_dft_real_dtypes(self, dtype, output_magnitude):
    self.run_dft_test(
        shape_axis=((2, 3, 16), -1),
        dft_length=15,
        padding='center',
        dtype=dtype,
        output_magnitude=output_magnitude,
    )

  @parameterized.product(
      dtype=(jnp.float64, jnp.complex128),
      output_magnitude=(False, True),
  )
  def test_dft_x64(self, dtype, output_magnitude):
    with jax.enable_x64(True):
      self.run_dft_test(
          shape_axis=((2, 3, 16), -1),
          dft_length=15,
          padding='center',
          dtype=dtype,
          output_magnitude=output_magnitude,
      )

  def test_dft_invalid_config(self):
    with self.assertRaises(ValueError):
      dsp.DFT.Config(dft_length=0)
    with self.assertRaises(ValueError):
      dsp.DFT.Config(dft_length=-4)
    invalid_padding = cast(dsp.FFTPaddingString, 'invalid')
    with self.assertRaises(ValueError):
      dsp.DFT.Config(padding=invalid_padding)
    l = dsp.DFT.Config(dft_length=8).make()
    with self.assertRaises(ValueError):
      l.get_output_dtype(jnp.int32)


class RDFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  def run_rdft_test(
      self, shape_axis, dft_length, padding, dtype, output_magnitude
  ):
    shape, axis = shape_axis
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(*shape, dtype=dtype, low_length=1)
    l = dsp.RDFT.Config(
        dft_length,
        axis=axis,
        padding=padding,
        output_magnitude=output_magnitude,
        precision='highest',
        name='rdft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    is_64bit = jnp.dtype(dtype) == jnp.float64
    if output_magnitude:
      expected_dtype = jnp.float64 if is_64bit else jnp.float32
    else:
      expected_dtype = jnp.complex128 if is_64bit else jnp.complex64

    effective_dft_length = dft_length or shape[axis]
    expected_bins = effective_dft_length // 2 + 1
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'rdft')
    self.assertEqual(l.get_output_dtype(dtype), expected_dtype)

    channel_shape = list(shape[2:])
    channel_shape[axis] = expected_bins
    self.assertEqual(l.get_output_shape_for_sequence(x), tuple(channel_shape))
    contract_tol = 1e-12 if is_64bit else 1e-5
    y = self.verify_contract(
        l, x, training=False, atol=contract_tol, rtol=contract_tol
    )
    self.assertEqual(y.dtype, expected_dtype)
    self.assertEmpty(l.variables)

    def apply_rdft(values):
      values = _pad_or_truncate_for_fft(
          values, padding, axis, effective_dft_length
      )
      spectrum = np.fft.rfft(
          np.asarray(values, dtype=np.float64),
          n=effective_dft_length,
          axis=axis,
      )
      if output_magnitude:
        return np.abs(spectrum).astype(np.dtype(expected_dtype))
      return spectrum.astype(np.dtype(expected_dtype))

    y_expected = x.apply_values(apply_rdft).mask_invalid()
    ref_tol = 1e-12 if is_64bit else 1e-4
    self.assertSequencesClose(y, y_expected, atol=ref_tol, rtol=ref_tol)
    self.assertEqual(y.shape[axis], expected_bins)

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 16), -1), ((2, 3, 5, 16), -1), ((2, 3, 5, 16), -2)),
          (15, 16, 17, None),
          ('center', 'right'),
          (False, True),
      )
  )
  def test_rdft(self, shape_axis, dft_length, padding, output_magnitude):
    self.run_rdft_test(
        shape_axis=shape_axis,
        dft_length=dft_length,
        padding=padding,
        dtype=jnp.float32,
        output_magnitude=output_magnitude,
    )

  @parameterized.product(
      dtype=(jnp.bfloat16, jnp.float16),
      output_magnitude=(False, True),
  )
  def test_rdft_low_precision_dtypes(self, dtype, output_magnitude):
    self.run_rdft_test(
        shape_axis=((2, 3, 16), -1),
        dft_length=15,
        padding='center',
        dtype=dtype,
        output_magnitude=output_magnitude,
    )

  @parameterized.parameters(False, True)
  def test_rdft_float64(self, output_magnitude):
    with jax.enable_x64(True):
      self.run_rdft_test(
          shape_axis=((2, 3, 16), -1),
          dft_length=15,
          padding='center',
          dtype=jnp.float64,
          output_magnitude=output_magnitude,
      )

  def test_rdft_invalid_config_and_dtype(self):
    with self.assertRaises(ValueError):
      dsp.RDFT.Config(dft_length=0)
    l = dsp.RDFT.Config(dft_length=8).make()
    with self.assertRaises(ValueError):
      l.get_output_dtype(jnp.complex64)


class IRFFTTest(test_utils.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 17), -1), ((2, 3, 5, 17), -1), ((2, 3, 5, 17), -2)),
          (31, 32, 33, None),
          (32, None),
          ('center', 'right'),
      )
  )
  def test_irfft(self, shape_axis, frame_length, fft_length, padding):
    shape, axis = shape_axis
    key = jax.random.PRNGKey(1234)

    x = test_utils.random_sequence(*shape, dtype=jnp.complex64)
    l = dsp.IRFFT.Config(
        fft_length,
        frame_length=frame_length,
        axis=axis,
        padding=padding,
        name='irfft',
    ).make()
    l = self.init_and_bind_layer(key, l, x)

    # If frame_length or fft_length are not provided, they are infered from the
    # input shape.
    if fft_length is None:
      fft_length = 2 * (shape[axis] - 1)

    if frame_length is None:
      frame_length = fft_length

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'irfft')
    channel_shape = list(shape[2:])
    channel_shape[axis] = frame_length
    self.assertEqual(l.get_output_shape_for_sequence(x), tuple(channel_shape))
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(l.variables)

    # Check that the result is the same as manually padding/truncating followed
    # by the IRFFT.
    def apply_fft(values):
      values = np.fft.irfft(values, n=fft_length, axis=axis)
      return _pad_or_truncate_for_fft(values, padding, axis, frame_length)

    y_expected = x.apply_values(apply_fft).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)
    self.assertEqual(y.shape[axis], frame_length)


class FFTInverseTTest(test_utils.SequenceLayerTest, parameterized.TestCase):
  """Tests that the FFT/IFFT and RFFT/IRFFT are inverses of each other."""

  @parameterized.parameters(
      itertools.product(
          (((2, 3, 31), -1), ((2, 3, 5, 32), -1), ((2, 3, 5, 33), -2)),
          (31, 32, 33),
          (
              (dsp.RFFT.Config, dsp.IRFFT.Config, jnp.float32),
              (dsp.FFT.Config, dsp.IFFT.Config, jnp.complex64),
          ),
          ('center', 'right'),
      )
  )
  def test_fft_inverse(self, shape_axis, fft_length, fft_config_dtype, padding):
    shape, axis = shape_axis

    forward_config_fn, backward_config_fn, dtype = fft_config_dtype

    x = test_utils.random_sequence(*shape, dtype=dtype)

    # The input length is necessary for the backward transfrom.
    frame_length = x.shape[axis]

    forward = (
        forward_config_fn(
            fft_length,
            axis=axis,
            padding=padding,
            name='forward',
        )
        .make()
        .bind({})
    )
    backward = (
        backward_config_fn(
            fft_length,
            frame_length=frame_length,
            axis=axis,
            padding=padding,
            name='backward',
        )
        .make()
        .bind({})
    )

    # Shortcuts.
    forward_fn = lambda x: forward(x, training=False)
    backward_fn = lambda x: backward(x, training=False)

    # Depending on the padding parameters, there may be no inverse.
    # In that case the backward transform should be the pseudo-inverse.
    # For a general test, we test the pseudo-inverse properties. Let A and B
    # be the forward and backward transforms. They should satisfy:
    # 1) A B A = A
    # 2) B A B = B

    y_a = forward_fn(x)
    y_ba = backward_fn(y_a)
    y_aba = forward_fn(y_ba)
    y_baba = backward_fn(y_aba)

    # 1) A B A = A applied to x.
    self.assertSequencesClose(y_a, y_aba, atol=1e-5, rtol=1e-3)
    # 2) B A B = B applied to A x.
    self.assertSequencesClose(y_ba, y_baba, atol=1e-5, rtol=1e-3)


if __name__ == '__main__':
  test_utils.main()
