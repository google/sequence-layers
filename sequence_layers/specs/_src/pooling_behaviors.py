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
"""Shared behavior test suite for pooling sequence layers."""

# pylint: disable=abstract-method

import itertools
import math
from typing import Any, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import pooling as spec
from sequence_layers.specs._src import types as types_spec

# (pool_type, extra config kwargs) for every pooling reduction.
_POOL_TYPE_KWARGS = (
    ('min', {}),
    ('max', {}),
    ('average', {'masked_average': False}),
    ('average', {'masked_average': True}),
)
# (pool_size, stride, dilation_rate).
_POOL_PARAMS = (
    # 1x1 pooling.
    (1, 1, 1),
    # Even pool_size with smaller, equal and larger strides.
    (2, 1, 1),
    (2, 2, 1),
    (2, 3, 1),
    # Odd pool_size with smaller, equal and larger strides.
    (3, 2, 1),
    (3, 3, 1),
    (3, 4, 1),
    # pool_size smaller, equal and larger than an even dilation_rate.
    (1, 1, 2),
    (2, 1, 2),
    (3, 1, 2),
    # pool_size smaller, equal and larger than an odd dilation_rate.
    (1, 1, 3),
    (2, 1, 3),
    (3, 1, 3),
)
_STREAMABLE_PADDINGS = (
    'causal_valid',
    'reverse_causal_valid',
    'causal',
    'reverse_causal',
    'semicausal',
)
_PADDINGS = ('same', 'valid') + _STREAMABLE_PADDINGS


def _explicit_padding_np(
    padding: str | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> tuple[int, int]:
  if not isinstance(padding, str):
    return int(padding[0]), int(padding[1])
  ek = (kernel_size - 1) * dilation_rate + 1
  match padding:
    case 'causal_valid' | 'causal':
      return (ek - 1, 0)
    case 'semicausal':
      pad_left = max(ek - stride, 0)
      return (pad_left, ek - 1 - pad_left)
    case 'reverse_causal_valid' | 'reverse_causal':
      return (0, ek - 1)
    case 'same':
      pad_amount = ek - 1
      pad_left = pad_amount // 2
      return (pad_left, pad_amount - pad_left)
    case 'valid':
      return (0, 0)
    case _:
      raise ValueError(f'Unsupported padding: {padding}')


def _output_size_np(
    input_size: int,
    padding: str | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> int:
  """Returns spatial output size after padding, dilation, and striding."""
  pad_l, pad_r = _explicit_padding_np(
      padding, kernel_size, stride, dilation_rate
  )
  ek = (kernel_size - 1) * dilation_rate + 1
  span = max(0, input_size + pad_l + pad_r - (ek - 1))
  return (span + stride - 1) // stride


def _np_pool_reference(
    values: np.ndarray,
    mask: np.ndarray,
    pool_type: str,
    pool_size: tuple[int, ...],
    strides: tuple[int, ...],
    dilation_rate: tuple[int, ...],
    paddings: tuple[str | tuple[int, int], ...],
    masked_average: bool = False,
) -> np.ndarray:
  """NumPy reference reducer for 1D/2D min, max, and average pooling."""
  num_spatial = len(pool_size)
  is_int = np.issubdtype(values.dtype, np.integer)
  work_vals = values.astype(np.int64) if is_int else values.astype(np.float32)
  if pool_type == 'min':
    pad_val: Any = np.iinfo(values.dtype).max if is_int else np.inf
  elif pool_type == 'max':
    pad_val = np.iinfo(values.dtype).min if is_int else -np.inf
  else:
    pad_val = 0 if is_int else 0.0

  # Replace invalid timesteps along axis 1 with pad_val.
  mask_exp = mask.reshape(mask.shape + (1,) * (work_vals.ndim - 2))
  work_vals = np.where(mask_exp, work_vals, pad_val)

  exp_pads = [
      _explicit_padding_np(p, k, s, d)
      for p, k, s, d in zip(
          paddings, pool_size, strides, dilation_rate, strict=True
      )
  ]
  pad_widths = (
      [(0, 0)] + exp_pads + [(0, 0)] * (work_vals.ndim - 1 - num_spatial)
  )
  padded = np.pad(
      work_vals, pad_widths, mode='constant', constant_values=pad_val
  )

  out_lens = []
  for i in range(num_spatial):
    ek = (pool_size[i] - 1) * dilation_rate[i] + 1
    in_len = padded.shape[1 + i]
    out_lens.append(0 if in_len < ek else (in_len - ek) // strides[i] + 1)

  if any(n == 0 for n in out_lens):
    return np.zeros(
        (values.shape[0], *out_lens, *values.shape[1 + num_spatial :]),
        dtype=values.dtype,
    )

  patches = []
  for offsets in itertools.product(*(range(w) for w in pool_size)):
    slc: list[slice] = [slice(None)]
    for i, off in enumerate(offsets):
      start = off * dilation_rate[i]
      stop = start + (out_lens[i] - 1) * strides[i] + 1
      slc.append(slice(start, stop, strides[i]))
    patches.append(padded[tuple(slc)])
  stacked = np.stack(patches, axis=0)

  if pool_type == 'min':
    return np.min(stacked, axis=0).astype(values.dtype)
  if pool_type == 'max':
    return np.max(stacked, axis=0).astype(values.dtype)

  y_sum = np.sum(stacked, axis=0)
  if masked_average:
    mask_pad = np.pad(
        mask.astype(np.int64 if is_int else np.float32),
        [(0, 0), exp_pads[0]],
        mode='constant',
        constant_values=0,
    )
    m_patches = []
    for off0 in range(pool_size[0]):
      st0 = off0 * dilation_rate[0]
      sp0 = st0 + (out_lens[0] - 1) * strides[0] + 1
      m_patches.append(mask_pad[:, st0 : sp0 : strides[0]])
    m_sum = np.sum(np.stack(m_patches, axis=0), axis=0)
    m_sum = m_sum.reshape(m_sum.shape + (1,) * (y_sum.ndim - 2))
    m_sum = m_sum * int(math.prod(pool_size[1:]))
    if is_int:
      safe = np.where(m_sum == 0, 1, m_sum)
      return np.where(m_sum == 0, 0, y_sum // safe).astype(values.dtype)
    safe_f = np.where(m_sum == 0.0, 1.0, m_sum)
    return np.where(m_sum == 0.0, 0.0, y_sum / safe_f).astype(values.dtype)

  denom = int(math.prod(pool_size))
  if is_int:
    return (y_sum // denom).astype(values.dtype)
  return (y_sum / denom).astype(values.dtype)


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests backend conformance to `specs._src.pooling.ModuleSpec`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class _PoolingTestBase(test_utils_spec.SequenceLayerTest):
  """Shared checks for 1D and 2D pooling layers."""

  def _verify_pooling(
      self,
      pool_type: str,
      params: tuple[int, int, int],
      channel_shape: tuple[int, ...],
      paddings: tuple[types_spec.PaddingModeString | tuple[int, int], ...],
      dtype: Any,
      masked_average: bool = False,
  ) -> None:
    """Checks layer properties, the contract, and the NumPy reference.

    Args:
      pool_type: 'min', 'max', or 'average'.
      params: (pool_size, stride, dilation_rate), used on every pooled axis.
      channel_shape: Channel shape of the input.
      paddings: Time padding, followed by the spatial padding for 2D pooling.
      dtype: Input dtype.
      masked_average: Config option for average pooling.
    """
    pool_size, stride, dilation_rate = params
    num_pooled_dims = len(paddings)
    config_kwargs: dict[str, Any] = {
        'pool_size': pool_size,
        'strides': stride,
        'dilation_rate': dilation_rate,
        'name': f'pool_{num_pooled_dims}d',
    }
    if pool_type == 'average':
      config_kwargs['masked_average'] = masked_average
    if num_pooled_dims == 1:
      config_kwargs['padding'] = paddings[0]
      layer_cls = {
          'min': self.sl.MinPooling1D,
          'max': self.sl.MaxPooling1D,
          'average': self.sl.AveragePooling1D,
      }[pool_type]
    else:
      config_kwargs['time_padding'], config_kwargs['spatial_padding'] = paddings
      layer_cls = {
          'min': self.sl.MinPooling2D,
          'max': self.sl.MaxPooling2D,
          'average': self.sl.AveragePooling2D,
      }[pool_type]
    layer = layer_cls.Config(**config_kwargs).make()

    effective_pool_size = (pool_size - 1) * dilation_rate + 1
    self.assertEqual(layer.block_size, stride)
    self.assertEqual(1 / layer.output_ratio, stride)
    self.assertEqual(layer.name, f'pool_{num_pooled_dims}d')
    self.assertEqual(layer.supports_step, paddings[0] in _STREAMABLE_PADDINGS)
    expected_input_latency = (
        effective_pool_size - 1
        if paddings[0] in ('reverse_causal_valid', 'reverse_causal')
        else 0
    )
    self.assertEqual(layer.input_latency, expected_input_latency)
    self.assertEqual(layer.output_latency, expected_input_latency // stride)

    batch_size = 2
    x = self.random_sequence(batch_size, 1, *channel_shape, dtype=dtype)
    layer = self.init_layer(layer, x)
    self.assertEmpty(self.get_variables(layer))
    output_spec = layer.get_output_spec(x.channel_spec)
    self.assertEqual(output_spec.dtype, dtype)
    spatial_output = tuple(
        _output_size_np(size, padding, pool_size, stride, dilation_rate)
        for size, padding in zip(channel_shape, paddings[1:])
    )
    self.assertEqual(
        output_spec.shape, spatial_output + channel_shape[num_pooled_dims - 1 :]
    )

    is_float = dtype != self.xp.int32
    test_grad_rf = dilation_rate == 1 and dtype == self.xp.float32
    # Min and max pooling select an input element, and integer average pooling
    # floor-divides exactly, so only float averages need a tolerance.
    if pool_type != 'average' or not is_float:
      atol = 0.0
    elif dtype == self.xp.bfloat16:
      atol = 2e-2
    elif dtype == self.xp.float16:
      atol = 2e-3
    else:
      atol = 1e-5

    for time in range(20 * stride - 1, 20 * stride + 2):
      x_t = self.random_sequence(batch_size, time, *channel_shape, dtype=dtype)
      y = self.verify_contract(
          layer,
          x_t,
          training=False,
          test_gradients=test_grad_rf,
          test_receptive_field=test_grad_rf,
      )
      # NumPy has no bfloat16, so float inputs go to the reference as float32.
      ref_vals = _np_pool_reference(
          np.asarray(
              x_t.values.astype(self.xp.float32) if is_float else x_t.values
          ),
          np.asarray(x_t.mask, dtype=bool),
          pool_type=pool_type,
          pool_size=(pool_size,) * num_pooled_dims,
          strides=(stride,) * num_pooled_dims,
          dilation_rate=(dilation_rate,) * num_pooled_dims,
          paddings=paddings,
          masked_average=masked_average,
      )
      y_ref = self.sl.Sequence(
          self.xp.array(ref_vals, dtype=dtype), y.mask
      ).mask_invalid()
      self.assertSequencesClose(y, y_ref, atol=atol, rtol=atol)


class Pooling1DTest(_PoolingTestBase):
  """Shared behavior tests for 1D pooling layers."""

  def test_defaults(self):
    for config_cls in (
        self.sl.MinPooling1D.Config,
        self.sl.MaxPooling1D.Config,
    ):
      self.assertConfigDefaults(
          config_cls,
          {
              'strides': 1,
              'dilation_rate': 1,
              'padding': 'valid',
              'name': None,
          },
          pool_size=3,
      )
    self.assertConfigDefaults(
        self.sl.AveragePooling1D.Config,
        {
            'strides': 1,
            'dilation_rate': 1,
            'padding': 'valid',
            'masked_average': False,
            'name': None,
        },
        pool_size=3,
    )

  @parameterized.product(
      pool_type_kwargs=_POOL_TYPE_KWARGS,
      params=_POOL_PARAMS,
      padding=_PADDINGS,
  )
  def test_pooling1d(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      params: tuple[int, int, int],
      padding: types_spec.PaddingModeString,
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type, params, (3,), (padding,), self.xp.float32, **kwargs
    )

  @parameterized.product(
      tuple(test_utils_spec.standard_dtype_configs(input=True))
      + ({'input_dtype': lambda xp: xp.int32},),
      pool_type_kwargs=_POOL_TYPE_KWARGS,
  )
  def test_dtypes(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      input_dtype: test_utils_spec.DTypeAccessor,
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type,
        (3, 2, 1),
        (3,),
        ('reverse_causal',),
        input_dtype(self.xp),
        **kwargs,
    )

  @parameterized.product(
      pool_type_kwargs=_POOL_TYPE_KWARGS,
      channel_shape=((), (3,), (3, 5)),
  )
  def test_channel_shapes(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      channel_shape: tuple[int, ...],
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type,
        (3, 2, 1),
        channel_shape,
        ('reverse_causal',),
        self.xp.float32,
        **kwargs,
    )

  @parameterized.product(masked_average=[True, False])
  def test_masked_average(self, masked_average: bool):
    layer = self.sl.AveragePooling1D.Config(
        pool_size=3,
        strides=3,
        dilation_rate=1,
        padding='reverse_causal',
        name='pool_1d',
        masked_average=masked_average,
    ).make()

    x = self.sl.Sequence(
        self.xp.array(
            np.array(
                [
                    [1, 2, 3, 4, 5, 6],
                    [3, 4, 5, 6, 7, 8],
                    [5, 6, 7, 8, 9, 0],
                    [2, 3, 0, 6, 2, 1],
                    [0, 6, 2, 1, 7, 8],
                ],
                dtype=np.float32,
            )
        ),
        self.xp.array(
            np.array(
                [
                    [False, False, False, False, False, False],
                    [True, True, True, False, False, False],
                    [True, True, True, True, False, False],
                    [True, True, True, True, True, False],
                    [True, True, True, True, True, True],
                ],
                dtype=bool,
            )
        ),
    )
    layer = self.init_layer(layer, x)
    y = layer.layer(x, training=False)
    if masked_average:
      expected_vals = np.array(
          [
              [0.0, 0.0],
              [(3 + 4 + 5) / 3.0, 0.0],
              [(5 + 6 + 7) / 3.0, 8.0],
              [(2 + 3 + 0) / 3.0, (6 + 2) / 2.0],
              [(0 + 6 + 2) / 3.0, (1 + 7 + 8) / 3.0],
          ],
          dtype=np.float32,
      )
    else:
      expected_vals = np.array(
          [
              [0.0, 0.0],
              [(3 + 4 + 5) / 3.0, 0.0],
              [(5 + 6 + 7) / 3.0, 8.0 / 3.0],
              [(2 + 3 + 0) / 3.0, (6 + 2) / 3.0],
              [(0 + 6 + 2) / 3.0, (1 + 7 + 8) / 3.0],
          ],
          dtype=np.float32,
      )
    expected_mask = np.array(
        [
            [False, False],
            [True, False],
            [True, True],
            [True, True],
            [True, True],
        ],
        dtype=bool,
    )
    expected_y = self.sl.Sequence(
        self.xp.array(expected_vals), self.xp.array(expected_mask)
    )
    self.assertSequencesClose(y, expected_y)

  @parameterized.product(masked_average=[True, False])
  def test_masked_average_causal_valid(self, masked_average: bool):
    layer = self.sl.AveragePooling1D.Config(
        pool_size=3,
        strides=1,
        dilation_rate=1,
        padding='causal_valid',
        name='pool_1d_cv',
        masked_average=masked_average,
    ).make()

    x = self.sl.Sequence(
        self.xp.array(
            np.array(
                [
                    [6.0, 9.0, 12.0, 15.0],
                    [6.0, 9.0, 12.0, 0.0],
                    [0.0, 9.0, 12.0, 15.0],
                ],
                dtype=np.float32,
            )
        ),
        self.xp.array(
            np.array(
                [
                    [True, True, True, True],
                    [True, True, True, False],
                    [False, True, True, True],
                ],
                dtype=bool,
            )
        ),
    )
    layer = self.init_layer(layer, x)
    y = self.verify_contract(layer, x, training=False)
    if masked_average:
      expected_values = np.array(
          [
              [6.0, 7.5, 9.0, 12.0],
              [6.0, 7.5, 9.0, 0.0],
              [0.0, 0.0, 0.0, 12.0],
          ],
          dtype=np.float32,
      )
    else:
      expected_values = np.array(
          [
              [2.0, 5.0, 9.0, 12.0],
              [2.0, 5.0, 9.0, 0.0],
              [0.0, 0.0, 0.0, 12.0],
          ],
          dtype=np.float32,
      )
    expected_mask = np.array(
        [
            [True, True, True, True],
            [True, True, True, False],
            [False, False, False, True],
        ],
        dtype=bool,
    )
    self.assertSequencesClose(
        y,
        self.sl.Sequence(
            self.xp.array(expected_values), self.xp.array(expected_mask)
        ),
    )

  def test_pool_size_one_masks_invalid_timesteps(self):
    # pool_size == 1 still replaces invalid timesteps with the pad value.
    x = self.sl.Sequence(
        self.xp.array(np.array([[[2.0], [5.0]]], dtype=np.float32)),
        self.xp.array(np.array([[True, False]], dtype=bool)),
    )
    max1 = self.init_layer(
        self.sl.MaxPooling1D.Config(pool_size=1, padding='causal').make(), x
    )
    y_max = max1.layer(x, training=False)
    self.assertNotIsInstance(y_max, self.sl.MaskedSequence)
    np.testing.assert_array_equal(
        np.asarray(y_max.values),
        np.array([[[2.0], [-np.inf]]], dtype=np.float32),
    )

    min1 = self.init_layer(
        self.sl.MinPooling1D.Config(pool_size=1, padding='causal').make(), x
    )
    y_min = min1.layer(x, training=False)
    self.assertNotIsInstance(y_min, self.sl.MaskedSequence)
    np.testing.assert_array_equal(
        np.asarray(y_min.values),
        np.array([[[2.0], [np.inf]]], dtype=np.float32),
    )

  def test_int8_average_preserves_dtype(self):
    # Integer average pooling floor-divides and keeps the narrow input dtype:
    # window 0 sums 3 + 6 + 11 = 20 (20 // 3 == 6, whereas rounding 6.67 gives
    # 7); window 1 masks out 50 to sum 6 + 11 = 17 (17 // 3 == 5 unmasked,
    # 17 // 2 == 8 masked).
    vals = np.array([[[3], [6], [11], [50]]], dtype=np.int8)
    mask = np.array([[True, True, True, False]], dtype=bool)
    x = self.sl.Sequence(self.xp.array(vals), self.xp.array(mask))

    # Negative sums floor toward -inf rather than truncating toward 0:
    # window 0 masks out 9 to sum -3 - 2 = -5 (-5 // 3 == -2 unmasked,
    # -5 // 2 == -3 masked); windows 1 and 2 sum to -7 (-7 // 3 == -3) and
    # 1 (1 // 3 == 0).
    vals_neg = np.array([[[v] for v in (9, -3, -2, -2, 5)]], dtype=np.int8)
    mask_neg = np.array([[False, True, True, True, True]], dtype=bool)
    x_neg = self.sl.Sequence(self.xp.array(vals_neg), self.xp.array(mask_neg))

    for masked_average, expected, expected_neg in (
        (False, [[[6], [5]]], [[[-2], [-3], [0]]]),
        (True, [[[6], [8]]], [[[-3], [-3], [0]]]),
    ):
      with self.subTest(masked_average=masked_average):
        layer = self.init_layer(
            self.sl.AveragePooling1D.Config(
                pool_size=3, padding='valid', masked_average=masked_average
            ).make(),
            x,
        )
        for seq, arr, seq_mask, exp in (
            (x, vals, mask, expected),
            (x_neg, vals_neg, mask_neg, expected_neg),
        ):
          y = layer.layer(seq, training=False)
          self.assertEqual(y.dtype, seq.dtype)
          exp_arr = np.array(exp, dtype=np.int8)
          np.testing.assert_array_equal(np.asarray(y.values), exp_arr)
          np.testing.assert_array_equal(
              exp_arr,
              _np_pool_reference(
                  arr,
                  seq_mask,
                  pool_type='average',
                  pool_size=(3,),
                  strides=(1,),
                  dilation_rate=(1,),
                  paddings=('valid',),
                  masked_average=masked_average,
              ),
          )


class Pooling2DTest(_PoolingTestBase):
  """Shared behavior tests for 2D pooling layers."""

  def test_defaults(self):
    for config_cls in (
        self.sl.MinPooling2D.Config,
        self.sl.MaxPooling2D.Config,
    ):
      self.assertConfigDefaults(
          config_cls,
          {
              'strides': (1, 1),
              'dilation_rate': (1, 1),
              'time_padding': 'valid',
              'spatial_padding': 'same',
              'name': None,
          },
          pool_size=3,
      )
    self.assertConfigDefaults(
        self.sl.AveragePooling2D.Config,
        {
            'strides': (1, 1),
            'dilation_rate': (1, 1),
            'time_padding': 'valid',
            'spatial_padding': 'same',
            'masked_average': False,
            'name': None,
        },
        pool_size=3,
    )

  @parameterized.product(
      pool_type_kwargs=_POOL_TYPE_KWARGS,
      params=_POOL_PARAMS,
      time_padding=_PADDINGS,
  )
  def test_pooling2d(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      params: tuple[int, int, int],
      time_padding: types_spec.PaddingModeString,
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type,
        params,
        (9,),
        (time_padding, 'same'),
        self.xp.float32,
        **kwargs,
    )

  @parameterized.product(
      pool_type_kwargs=_POOL_TYPE_KWARGS,
      spatial_padding=_PADDINGS + ((2, 1),),
  )
  def test_spatial_padding(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      spatial_padding: types_spec.PaddingModeString | tuple[int, int],
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type,
        (3, 2, 1),
        (9,),
        ('reverse_causal', spatial_padding),
        self.xp.float32,
        **kwargs,
    )

  @parameterized.product(
      tuple(test_utils_spec.standard_dtype_configs(input=True))
      + ({'input_dtype': lambda xp: xp.int32},),
      pool_type_kwargs=_POOL_TYPE_KWARGS,
  )
  def test_dtypes(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      input_dtype: test_utils_spec.DTypeAccessor,
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type,
        (3, 2, 1),
        (9,),
        ('reverse_causal', 'reverse_causal'),
        input_dtype(self.xp),
        **kwargs,
    )

  @parameterized.product(
      pool_type_kwargs=_POOL_TYPE_KWARGS,
      channel_shape=((9,), (9, 5), (9, 5, 3)),
  )
  def test_channel_shapes(
      self,
      pool_type_kwargs: tuple[str, dict[str, Any]],
      channel_shape: tuple[int, ...],
  ):
    pool_type, kwargs = pool_type_kwargs
    self._verify_pooling(
        pool_type,
        (3, 2, 1),
        channel_shape,
        ('reverse_causal', 'reverse_causal'),
        self.xp.float32,
        **kwargs,
    )

  @parameterized.product(masked_average=[True, False])
  def test_masked_average(self, masked_average: bool):
    layer = self.sl.AveragePooling2D.Config(
        pool_size=(3, 2),
        strides=(3, 2),
        dilation_rate=(1, 1),
        time_padding='reverse_causal',
        spatial_padding='reverse_causal',
        name='pool_2d',
        masked_average=masked_average,
    ).make()

    x = self.sl.Sequence(
        self.xp.array(
            np.array(
                [
                    [[1, 2], [2, 3], [5, 6], [7, 8], [9, 3], [4, 2]],
                    [[2, 3], [5, 6], [7, 8], [9, 3], [3, 1], [2, 7]],
                    [[5, 2], [7, 3], [0, 3], [3, 1], [2, 6], [1, 2]],
                    [[7, 3], [0, 3], [3, 1], [2, 6], [1, 2], [3, 4]],
                    [[0, 3], [3, 1], [2, 6], [1, 2], [3, 4], [5, 7]],
                ],
                dtype=np.float32,
            )
        ),
        self.xp.array(
            np.array(
                [
                    [False, False, False, False, False, False],
                    [True, True, True, False, False, False],
                    [True, True, True, True, False, False],
                    [True, True, True, True, True, False],
                    [True, True, True, True, True, True],
                ],
                dtype=bool,
            )
        ),
    )
    layer = self.init_layer(layer, x)
    y = layer.layer(x, training=False)
    if masked_average:
      expected_vals = np.array(
          [
              [[0.0], [0.0]],
              [[(2 + 5 + 7 + 3 + 6 + 8) / 6.0], [0.0]],
              [[(5 + 7 + 0 + 2 + 3 + 3) / 6.0], [(3 + 1) / 2.0]],
              [[(7 + 0 + 3 + 3 + 3 + 1) / 6.0], [(2 + 1 + 6 + 2) / 4.0]],
              [
                  [(0 + 3 + 2 + 3 + 1 + 6) / 6.0],
                  [(1 + 3 + 5 + 2 + 4 + 7) / 6.0],
              ],
          ],
          dtype=np.float32,
      )
    else:
      expected_vals = np.array(
          [
              [[0.0], [0.0]],
              [[(2 + 5 + 7 + 3 + 6 + 8) / 6.0], [0.0]],
              [[(5 + 7 + 0 + 2 + 3 + 3) / 6.0], [(3 + 1) / 6.0]],
              [[(7 + 0 + 3 + 3 + 3 + 1) / 6.0], [(2 + 1 + 6 + 2) / 6.0]],
              [
                  [(0 + 3 + 2 + 3 + 1 + 6) / 6.0],
                  [(1 + 3 + 5 + 2 + 4 + 7) / 6.0],
              ],
          ],
          dtype=np.float32,
      )
    expected_mask = np.array(
        [
            [False, False],
            [True, False],
            [True, True],
            [True, True],
            [True, True],
        ],
        dtype=bool,
    )
    expected_y = self.sl.Sequence(
        self.xp.array(expected_vals), self.xp.array(expected_mask)
    )
    self.assertSequencesClose(y, expected_y)

  @parameterized.product(masked_average=[True, False])
  def test_masked_average_causal_valid(self, masked_average: bool):
    layer = self.sl.AveragePooling2D.Config(
        pool_size=(3, 1),
        strides=(1, 1),
        dilation_rate=(1, 1),
        time_padding='causal_valid',
        spatial_padding='valid',
        name='pool_2d_cv',
        masked_average=masked_average,
    ).make()

    x = self.sl.Sequence(
        self.xp.array(
            np.array(
                [
                    [[6.0], [9.0], [12.0], [15.0]],
                    [[6.0], [9.0], [12.0], [0.0]],
                    [[0.0], [9.0], [12.0], [15.0]],
                ],
                dtype=np.float32,
            )
        ),
        self.xp.array(
            np.array(
                [
                    [True, True, True, True],
                    [True, True, True, False],
                    [False, True, True, True],
                ],
                dtype=bool,
            )
        ),
    )
    layer = self.init_layer(layer, x)
    y = self.verify_contract(layer, x, training=False)
    if masked_average:
      expected_values = np.array(
          [
              [[6.0], [7.5], [9.0], [12.0]],
              [[6.0], [7.5], [9.0], [0.0]],
              [[0.0], [0.0], [0.0], [12.0]],
          ],
          dtype=np.float32,
      )
    else:
      expected_values = np.array(
          [
              [[2.0], [5.0], [9.0], [12.0]],
              [[2.0], [5.0], [9.0], [0.0]],
              [[0.0], [0.0], [0.0], [12.0]],
          ],
          dtype=np.float32,
      )
    expected_mask = np.array(
        [
            [True, True, True, True],
            [True, True, True, False],
            [False, False, False, True],
        ],
        dtype=bool,
    )
    self.assertSequencesClose(
        y,
        self.sl.Sequence(
            self.xp.array(expected_values), self.xp.array(expected_mask)
        ),
    )

  def test_semicausal_partially_masked_tail(self):
    # AveragePooling2D with semicausal time padding and non-zero values at
    # invalid tail steps zeroes invalid timesteps before averaging.
    rng = np.random.default_rng(123)
    vals_np = rng.standard_normal((2, 9, 8, 3)).astype(np.float32) + 10.0
    mask_np = np.ones((2, 9), dtype=bool)
    # Row 0: t=7, 8 are invalid, so window t=[6, 7] has t=6 valid (output mask
    # True) and t=7 invalid (contributing 0 rather than vals_np[0, 7]).
    mask_np[0, 7:] = False
    mask_np[1, 5:] = False

    x = self.sl.Sequence(self.xp.array(vals_np), self.xp.array(mask_np))
    layer = self.init_layer(
        self.sl.AveragePooling2D.Config(
            pool_size=(2, 2),
            strides=(2, 2),
            time_padding='semicausal',
            spatial_padding='valid',
        ).make(),
        x,
    )
    y_unmasked_in = layer.layer(x, training=False).mask_invalid()
    y = self.verify_contract(layer, x.mask_invalid(), training=False)

    ref_vals = _np_pool_reference(
        vals_np,
        mask_np,
        pool_type='average',
        pool_size=(2, 2),
        strides=(2, 2),
        dilation_rate=(1, 1),
        paddings=('semicausal', 'valid'),
        masked_average=False,
    )
    y_ref = self.sl.Sequence(self.xp.array(ref_vals), y.mask).mask_invalid()
    self.assertSequencesClose(y_unmasked_in, y_ref, atol=1e-5, rtol=1e-5)
    self.assertSequencesClose(y, y_ref, atol=1e-5, rtol=1e-5)


class ReceptiveFieldTest(test_utils_spec.SequenceLayerTest):
  """Tests `receptive_field_per_step` literals."""

  def test_receptive_field_per_step_literals(self):
    x1 = self.random_sequence(1, 4, 2)
    x2 = self.random_sequence(1, 4, 4, 2)

    max_c = self.init_layer(
        self.sl.MaxPooling1D.Config(pool_size=3, padding='causal').make(),
        x1,
        bind_only=True,
    )
    self.assertEqual(max_c.receptive_field_per_step, {0: (-2, 0)})

    avg_rc = self.init_layer(
        self.sl.AveragePooling1D.Config(
            pool_size=3, dilation_rate=2, padding='reverse_causal'
        ).make(),
        x1,
        bind_only=True,
    )
    self.assertEqual(avg_rc.receptive_field_per_step, {0: (0, 4)})

    avg_2x2 = self.init_layer(
        self.sl.AveragePooling2D.Config(
            pool_size=(2, 2), strides=(2, 2), time_padding='semicausal'
        ).make(),
        x2,
        bind_only=True,
    )
    self.assertEqual(avg_2x2.receptive_field_per_step, {0: (0, 1)})

    avg_1x2 = self.init_layer(
        self.sl.AveragePooling2D.Config(
            pool_size=(1, 2), strides=(1, 2), time_padding='semicausal'
        ).make(),
        x2,
        bind_only=True,
    )
    self.assertEqual(avg_1x2.receptive_field_per_step, {0: (0, 0)})


class ValidationTest(test_utils_spec.SequenceLayerTest):
  """Tests shared config, shape, dtype, and copy validation across backends."""

  def test_invalid_configs(self):
    bad_factories = [
        lambda: self.sl.MinPooling1D.Config(pool_size=0),
        lambda: self.sl.MinPooling1D.Config(pool_size=-1),
        lambda: self.sl.MinPooling1D.Config(pool_size=2, strides=0),
        lambda: self.sl.MinPooling1D.Config(pool_size=2, dilation_rate=0),
        lambda: self.sl.MaxPooling1D.Config(pool_size=0),
        lambda: self.sl.MaxPooling1D.Config(pool_size=2, strides=-1),
        lambda: self.sl.MaxPooling1D.Config(pool_size=2, dilation_rate=-1),
        lambda: self.sl.AveragePooling1D.Config(pool_size=0),
        lambda: self.sl.AveragePooling1D.Config(pool_size=2, strides=0),
        lambda: self.sl.AveragePooling1D.Config(pool_size=2, dilation_rate=0),
        lambda: self.sl.AveragePooling2D.Config(pool_size=0),
        lambda: self.sl.AveragePooling2D.Config(pool_size=(2, 0)),
        lambda: self.sl.AveragePooling2D.Config(pool_size=(0, 2)),
        lambda: self.sl.AveragePooling2D.Config(pool_size=(2, 2, 2)),
        lambda: self.sl.AveragePooling2D.Config(pool_size=2, strides=(2, 0)),
        lambda: self.sl.AveragePooling2D.Config(
            pool_size=2, dilation_rate=(1, 0)
        ),
        lambda: self.sl.AveragePooling2D.Config(
            pool_size=2, spatial_padding=(-1, 0)
        ),
        lambda: self.sl.MinPooling2D.Config(pool_size=(2, 0)),
        lambda: self.sl.MaxPooling2D.Config(pool_size=2, strides=(0, 1)),
    ]
    for i, make_bad_config in enumerate(bad_factories):
      with self.subTest(case=i):
        with self.assertRaises(ValueError):
          make_bad_config()

  def test_average_pooling_2d_rejects_rank2_input(self):
    config = self.sl.AveragePooling2D.Config(pool_size=2, time_padding='causal')
    valid_x = self.random_sequence(2, 4, 4, 3, dtype=self.xp.float32)
    layer = self.init_layer(config.make(), valid_x)
    x_rank2 = self.sl.Sequence(
        self.xp.zeros((2, 4), dtype=self.xp.float32),
        self.xp.zeros((2, 4), dtype=self.xp.bool_),
    )
    with self.assertRaises(ValueError):
      layer.get_output_shape(())
    with self.assertRaises(ValueError):
      layer.layer(x_rank2, training=False)
    state = layer.get_initial_state(2, valid_x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      layer.step(x_rank2, state, training=False)

  def test_get_initial_state_rejects_non_streamable_padding(self):
    cases = [
        (
            'MaxPooling1D_valid',
            self.sl.MaxPooling1D.Config(pool_size=2, padding='valid'),
            (2, 4, 3),
        ),
        (
            'AveragePooling1D_same',
            self.sl.AveragePooling1D.Config(pool_size=3, padding='same'),
            (2, 4, 3),
        ),
        (
            'MinPooling2D_valid',
            self.sl.MinPooling2D.Config(pool_size=2, time_padding='valid'),
            (2, 4, 4, 3),
        ),
        (
            'AveragePooling2D_same_dilated',
            self.sl.AveragePooling2D.Config(
                pool_size=(2, 1), dilation_rate=(3, 1), time_padding='same'
            ),
            (2, 4, 4, 3),
        ),
    ]
    for name, config, shape in cases:
      with self.subTest(layer=name):
        x = self.random_sequence(*shape)
        layer = self.init_layer(config.make(), x, bind_only=True)
        with self.assertRaises(ValueError):
          layer.get_initial_state(2, x.channel_spec, training=False)

    # A pool size of 1 in time needs no buffer, so the state is empty.
    x = self.random_sequence(2, 4, 3)
    layer = self.init_layer(
        self.sl.MaxPooling1D.Config(pool_size=1, padding='valid').make(),
        x,
        bind_only=True,
    )
    self.assertEqual(
        layer.get_initial_state(2, x.channel_spec, training=False), ()
    )

  def test_rejects_bool_and_complex_dtypes(self):
    cases = [
        (
            'MinPooling1D',
            self.sl.MinPooling1D.Config(pool_size=2, padding='causal'),
            (2, 4, 3),
        ),
        (
            'MaxPooling1D',
            self.sl.MaxPooling1D.Config(pool_size=2, padding='causal'),
            (2, 4, 3),
        ),
        (
            'AveragePooling1D',
            self.sl.AveragePooling1D.Config(pool_size=2, padding='causal'),
            (2, 4, 3),
        ),
        (
            'MinPooling2D',
            self.sl.MinPooling2D.Config(pool_size=2, time_padding='causal'),
            (2, 4, 4, 3),
        ),
        (
            'MaxPooling2D',
            self.sl.MaxPooling2D.Config(pool_size=2, time_padding='causal'),
            (2, 4, 4, 3),
        ),
        (
            'AveragePooling2D',
            self.sl.AveragePooling2D.Config(pool_size=2, time_padding='causal'),
            (2, 4, 4, 3),
        ),
    ]
    mask = self.xp.zeros((2, 4), dtype=self.xp.bool_)
    for name, config, shape in cases:
      valid_x = self.random_sequence(*shape, dtype=self.xp.float32)
      layer = self.init_layer(config.make(), valid_x, bind_only=True)
      for dtype_label, bad_dtype in (
          ('bool', self.xp.bool_),
          ('complex64', self.xp.complex64),
      ):
        with self.subTest(layer=name, dtype=dtype_label):
          x_bad = self.sl.Sequence(self.xp.zeros(shape, dtype=bad_dtype), mask)
          with self.assertRaises(ValueError):
            layer.get_output_dtype(bad_dtype)
          with self.assertRaises(ValueError):
            layer.layer(x_bad, training=False)

  def test_config_copy_idempotent(self):
    configs = [
        self.sl.MinPooling1D.Config(pool_size=3, strides=2, padding='causal'),
        self.sl.MaxPooling1D.Config(
            pool_size=2, dilation_rate=2, padding='semicausal'
        ),
        self.sl.AveragePooling1D.Config(
            pool_size=3, padding='reverse_causal', masked_average=True
        ),
        self.sl.AveragePooling2D.Config(
            pool_size=2,
            strides=[2, 1],
            dilation_rate=[1, 2],
            time_padding='causal',
            spatial_padding=(1, 2),
            masked_average=True,
        ),
        self.sl.MinPooling2D.Config(
            pool_size=(3, 2), time_padding='semicausal', spatial_padding='valid'
        ),
        self.sl.MaxPooling2D.Config(
            pool_size=2, strides=(1, 2), time_padding='reverse_causal'
        ),
    ]
    for i, config in enumerate(configs):
      with self.subTest(case=i):
        self.assertEqual(config.copy(), config)
        updated = config.copy(name='renamed_pool')
        self.assertEqual(updated.name, 'renamed_pool')
        self.assertEqual(updated.copy(), updated)
