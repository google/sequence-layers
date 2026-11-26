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
"""Shared behavior test suite for position and timing sequence layers."""

# pylint: disable=abstract-method

import abc
import math
from typing import Any, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import position as spec


def _to_np_f64(xp: Any, arr: Any) -> np.ndarray:
  """Converts a backend array (including bfloat16/float16) to float64 NumPy."""
  if hasattr(arr, 'dtype') and arr.dtype in (xp.bfloat16, xp.float16):
    arr = arr.astype(xp.float32)
  return np.asarray(arr, dtype=np.float64)


def _numpy_timing_signal(
    positions: np.ndarray,
    channel_shape: tuple[int, ...],
    *,
    axes: int | tuple[int, ...] | None,
    min_timescale: float,
    max_timescale: float,
    scale: float,
    swapped_halves: bool = False,
) -> np.ndarray:
  """Independent float64 NumPy oracle for `AddTimingSignal`."""
  if axes is None:
    target_shape = tuple(channel_shape)
  else:
    axes_tuple = (axes,) if isinstance(axes, int) else tuple(axes)
    target = [1] * len(channel_shape)
    for ax in axes_tuple:
      target[ax] = channel_shape[ax]
    target_shape = tuple(target)

  channels = int(np.prod(target_shape))
  num_timescales = channels // 2
  log_inc = math.log(float(max_timescale) / float(min_timescale)) / max(
      num_timescales - 1, 1
  )
  inv_ts = min_timescale * np.exp(
      np.arange(num_timescales, dtype=np.float64) * -log_inc
  )
  scaled = positions.astype(np.float64)[:, :, None] * inv_ts[None, None, :]
  first, second = (
      (np.cos(scaled), np.sin(scaled))
      if swapped_halves
      else (np.sin(scaled), np.cos(scaled))
  )
  sig = np.concatenate([first, second], axis=2)
  if channels % 2 == 1:
    sig = np.concatenate(
        [sig, np.zeros((*sig.shape[:2], 1), dtype=np.float64)], axis=2
    )
  sig = sig.reshape((*positions.shape, *target_shape)) * scale
  return sig


def _numpy_rope(
    values: np.ndarray,
    positions: np.ndarray,
    *,
    max_wavelength: float,
    axis: int,
    position_offset: float,
    position_scale: float,
    interleaved: bool,
) -> np.ndarray:
  """Independent float64 NumPy oracle for `ApplyRotaryPositionalEncoding`."""
  v = values.astype(np.float64)
  resolved_axis = axis + v.ndim if axis < 0 else axis
  d = v.shape[resolved_axis]
  half = d // 2
  exponents = 2.0 * np.arange(half, dtype=np.float64) / float(d)
  timescale = float(max_wavelength) ** exponents

  pos = (positions.astype(np.float64) + float(position_offset)) * float(
      position_scale
  )
  bcast_ts = [1] * v.ndim
  bcast_ts[resolved_axis] = half
  radians = pos.reshape(pos.shape + (1,) * (v.ndim - 2)) / timescale.reshape(
      bcast_ts
  )
  sin_r = np.sin(radians)
  cos_r = np.cos(radians)

  if interleaved:
    idx0 = [slice(None)] * v.ndim
    idx1 = [slice(None)] * v.ndim
    idx0[resolved_axis] = slice(0, d, 2)
    idx1[resolved_axis] = slice(1, d, 2)
    x1 = v[tuple(idx0)]
    x2 = v[tuple(idx1)]
    out = np.empty_like(v)
    out[tuple(idx0)] = x1 * cos_r - x2 * sin_r
    out[tuple(idx1)] = x2 * cos_r + x1 * sin_r
    return out

  x1, x2 = np.split(v, 2, axis=resolved_axis)
  return np.concatenate(
      [x1 * cos_r - x2 * sin_r, x2 * cos_r + x1 * sin_r], axis=resolved_axis
  )


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for position ModuleSpec protocol."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class BasePositionTest(test_utils_spec.SequenceLayerTest):
  """Shared tests for layers that count positions over timesteps."""

  @abc.abstractmethod
  def position_config(self, **kwargs: Any) -> Any:
    """Returns the layer's Config with `kwargs` set."""

  @parameterized.parameters(
      dict(only_advance=True, expected=(-np.inf, 0)),
      dict(only_advance=False, expected=(0, 0)),
  )
  def test_receptive_field(self, only_advance, expected):
    layer = self.position_config(
        only_advance_position_for_valid_timesteps=only_advance
    ).make()
    self.assertEqual(layer.receptive_field_per_step, {0: expected})
    self.assertEqual(layer.receptive_field, expected)

  def test_leading_invalid_multistep_chunks(self):
    rng = np.random.default_rng(11)
    values = rng.standard_normal((2, 5, 4)).astype(np.float32)
    mask = np.array(
        [[False, False, True, False, True], [True, False, False, True, False]],
        dtype=bool,
    )
    x = self.sl.Sequence(self.xp.array(values), self.xp.array(mask))
    layer = self.init_layer(
        self.position_config(
            only_advance_position_for_valid_timesteps=True
        ).make(),
        x,
    )
    y_layer = layer.layer(x, training=False)

    state = layer.get_initial_state(2, x.channel_spec, training=False)
    parts = []
    # The empty (3, 3) chunk must leave the state unchanged for (3, 5).
    for start, end in ((0, 1), (1, 3), (3, 3), (3, 5)):
      y_chunk, state = layer.step(x[:, start:end], state, training=False)
      parts.append(y_chunk)
    y_step = self.sl.Sequence.concatenate_sequences(parts)
    # Clamping leading invalid positions to 0 makes even the unmasked invalid
    # timesteps match between layer and step.
    np.testing.assert_allclose(
        _to_np_f64(self.xp, y_step.values),
        _to_np_f64(self.xp, y_layer.values),
        rtol=1e-5,
        atol=1e-5,
    )

  def _assert_rejects_spec(self, layer: Any, bad_spec: Any) -> None:
    """Checks that each entry point taking a spec rejects `bad_spec`."""
    with self.subTest(shape=tuple(bad_spec.shape), dtype=bad_spec.dtype):
      # `bad_spec` has an invalid shape or an invalid dtype, so one of these
      # two calls raises.
      with self.assertRaises(ValueError):
        layer.get_output_shape(bad_spec.shape)
        layer.get_output_dtype(bad_spec.dtype)
      with self.assertRaises(ValueError):
        layer.get_output_spec(bad_spec)
      with self.assertRaises(ValueError):
        layer.get_initial_state(2, bad_spec, training=False)
      x_bad = self.sl.Sequence.from_values(
          self.xp.zeros((2, 3, *bad_spec.shape), dtype=bad_spec.dtype)
      )
      with self.assertRaises(ValueError):
        layer.layer(x_bad, training=False)

  def test_invalid_dtype(self):
    layer = self.init_layer(
        self.position_config().make(), self.random_sequence(2, 1, 4)
    )
    for bad_dtype in (self.xp.int32, self.xp.bool_, self.xp.complex64):
      self._assert_rejects_spec(layer, self.sl.ShapeDType((4,), bad_dtype))


class AddTimingSignalTest(BasePositionTest):
  """Shared behavior tests for AddTimingSignal."""

  @override
  def position_config(self, **kwargs: Any) -> Any:
    return self.sl.AddTimingSignal.Config(**kwargs)

  @abc.abstractmethod
  def position_params(self, layer: Any) -> dict[str, Any]:
    """Returns initialized parameter arrays (e.g., `{'scale': ...}` or `{}`)."""

  @abc.abstractmethod
  def with_scale(self, layer: Any, scale: float) -> Any:
    """Returns `layer` with its trainable `scale` parameter set to `scale`."""

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.AddTimingSignal.Config,
        {
            'min_timescale': 1.0,
            'max_timescale': 1.0e4,
            'trainable_scale': False,
            'axes': None,
            'only_advance_position_for_valid_timesteps': True,
            'name': None,
        },
    )
    # List axes normalizes to a hashable tuple so frozen Configs can be
    # hashed.
    config = self.sl.AddTimingSignal.Config(axes=[1, 2])
    self.assertEqual(config.axes, (1, 2))
    self.assertEqual(config.copy(trainable_scale=True).axes, (1, 2))
    self.assertIsInstance(hash(config), int)

  @parameterized.parameters(
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(3,),
          axes=None,
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=False,
          channel_shape=(3,),
          axes=None,
      ),
      dict(
          min_timescale=10.0,
          max_timescale=1.0e5,
          trainable_scale=False,
          channel_shape=(3,),
          axes=0,
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(5, 9),
          axes=(1,),
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(5, 9, 3),
          axes=[1, 2],
      ),
      dict(
          min_timescale=1.0,
          max_timescale=1.0e4,
          trainable_scale=True,
          channel_shape=(5, 9),
          axes=(1,),
          only_advance_position_for_valid_timesteps=False,
      ),
      dict(
          min_timescale=2.0,
          max_timescale=500.0,
          trainable_scale=True,
          channel_shape=(4,),
          axes=None,
          only_advance_position_for_valid_timesteps=False,
      ),
  )
  def test_basic(
      self,
      min_timescale,
      max_timescale,
      trainable_scale,
      channel_shape,
      axes,
      only_advance_position_for_valid_timesteps=True,
  ):
    layer = self.sl.AddTimingSignal.Config(
        min_timescale=min_timescale,
        max_timescale=max_timescale,
        trainable_scale=trainable_scale,
        axes=axes,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
        name='add_timing_signal',
    ).make()

    batch_size = 8
    x = self.random_sequence(batch_size, 1, *channel_shape)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'add_timing_signal')
    self.assertEqual(layer.get_output_shape(x.channel_shape), x.channel_shape)

    params = self.position_params(layer)
    if trainable_scale:
      self.assertEqual(set(params.keys()), {'scale'})
      self.assertEqual(tuple(params['scale'].shape), ())
      self.assertEqual(params['scale'].dtype, self.xp.float32)
      np.testing.assert_array_equal(_to_np_f64(self.xp, params['scale']), 1.0)
      scale = 0.25
      layer = self.with_scale(layer, scale)
    else:
      self.assertEmpty(params)
      scale = 1.0

    for time in range(13 * layer.block_size, 15 * layer.block_size):
      x = self.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=True,
      )
      self.verify_contract(
          layer, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
      )
      mask = np.asarray(x.mask)
      if only_advance_position_for_valid_timesteps:
        positions = np.maximum(0, np.cumsum(mask.astype(np.int32), axis=1) - 1)
      else:
        positions = np.broadcast_to(np.arange(time)[None, :], mask.shape)
      x_np = _to_np_f64(self.xp, x.values)
      actual = _to_np_f64(self.xp, layer.layer(x, training=False).values)
      oracle_kwargs = dict(
          axes=axes,
          min_timescale=min_timescale,
          max_timescale=max_timescale,
          scale=scale,
      )
      expected = x_np + _numpy_timing_signal(
          positions, channel_shape, **oracle_kwargs
      )
      np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
      # Negative control: swapping sin/cos halves breaks agreement.
      wrong = x_np + _numpy_timing_signal(
          positions, channel_shape, swapped_halves=True, **oracle_kwargs
      )
      self.assertFalse(np.allclose(actual, wrong, atol=1e-2))

  @parameterized.parameters(
      dict(channel_shape=(2, 3), axes=-1, normalized_axes=(1,)),
      dict(channel_shape=(2, 3, 5), axes=[0, 2], normalized_axes=(0, 2)),
  )
  def test_timing_signal_along_axes(self, channel_shape, axes, normalized_axes):
    layer = self.sl.AddTimingSignal.Config(
        axes=axes,
        name='add_timing_signal',
    ).make()

    batch_size = 2
    seq_len = 3
    inputs = self.sl.Sequence.from_values(
        self.xp.zeros((batch_size, seq_len, *channel_shape))
    )
    layer = self.init_layer(layer, inputs)
    outputs = layer.layer(inputs, training=False)
    outputs_np = _to_np_f64(self.xp, outputs.values[0, -1])

    channel_dims = len(channel_shape)

    with self.subTest('equal_along_broadcasted_axes'):
      broadcast_slice_0 = tuple(
          slice(None) if axis in normalized_axes else 0
          for axis in range(channel_dims)
      )
      broadcast_slice_1 = tuple(
          slice(None) if axis in normalized_axes else 1
          for axis in range(channel_dims)
      )
      self.assertAllEqual(
          outputs_np[broadcast_slice_0], outputs_np[broadcast_slice_1]
      )

    with self.subTest('not_equal_over_all_axes'):
      complementary_slice_0 = tuple(
          0 if axis in normalized_axes else slice(None)
          for axis in range(channel_dims)
      )
      complementary_slice_1 = tuple(
          1 if axis in normalized_axes else slice(None)
          for axis in range(channel_dims)
      )
      self.assertNotAllEqual(
          outputs_np[complementary_slice_0], outputs_np[complementary_slice_1]
      )

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(param=True, input=True),
      trainable_scale=(False, True),
  )
  def test_dtypes(
      self,
      param_dtype,
      input_dtype,
      trainable_scale,
  ):
    param_dt = param_dtype(self.xp)
    input_dt = input_dtype(self.xp)
    channel_shape = (2, 3)
    layer = self.sl.AddTimingSignal.Config(
        min_timescale=1.0,
        max_timescale=1.0e4,
        trainable_scale=trainable_scale,
        param_dtype=param_dt,
        name='add_timing_signal',
    ).make()

    batch_size = 2
    x = self.random_sequence(batch_size, 1, *channel_shape, dtype=input_dt)
    layer = self.init_layer(layer, x)
    params = self.position_params(layer)
    if trainable_scale:
      self.assertEqual(set(params.keys()), {'scale'})
      self.assertEqual(tuple(params['scale'].shape), ())
      self.assertEqual(params['scale'].dtype, param_dt)
    else:
      self.assertEmpty(params)

    # Matches JAX `get_grad_tols`.
    all_fp32 = param_dt == self.xp.float32 and input_dt == self.xp.float32
    grad_tol = 1e-5 if all_fp32 else 1e-1
    for time in range(13 * layer.block_size, 15 * layer.block_size):
      x = self.random_sequence(batch_size, time, *channel_shape, dtype=input_dt)
      self.verify_contract(
          layer, x, training=False, grad_atol=grad_tol, grad_rtol=grad_tol
      )

  def test_output_spec_before_init(self):
    layer = self.sl.AddTimingSignal.Config(trainable_scale=True).make()
    in_spec = self.sl.ShapeDType((4, 5), self.xp.bfloat16)
    self.assertEqual(layer.get_output_shape((4, 5)), (4, 5))
    self.assertEqual(layer.get_output_dtype(self.xp.bfloat16), self.xp.bfloat16)
    out_spec = layer.get_output_spec(in_spec)
    self.assertEqual(tuple(out_spec.shape), (4, 5))
    self.assertEqual(out_spec.dtype, self.xp.bfloat16)

  def test_validation(self):
    layer = self.init_layer(
        self.sl.AddTimingSignal.Config(axes=1).make(),
        self.random_sequence(2, 1, 4, 4),
    )
    for bad_shape in ((), (4,)):
      self._assert_rejects_spec(
          layer, self.sl.ShapeDType(bad_shape, self.xp.float32)
      )


class ApplyRotaryPositionalEncodingTest(BasePositionTest):
  """Shared behavior tests for ApplyRotaryPositionalEncoding."""

  @override
  def position_config(self, **kwargs: Any) -> Any:
    return self.sl.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=1.0e4, **kwargs
    )

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.ApplyRotaryPositionalEncoding.Config,
        {
            'axis': -1,
            'only_advance_position_for_valid_timesteps': True,
            'positions_in_at_least_fp32': True,
            'positions_name': None,
            'position_offset': 0.0,
            'position_scale': 1.0,
            'interleaved': False,
            'name': None,
        },
        max_wavelength=10000.0,
    )

  @parameterized.product(
      max_wavelength=(1.0e4, 1.0e5),
      channel_shape=((4,), (3, 6)),
      only_advance_position_for_valid_timesteps=(False, True),
      interleaved=(False, True),
  )
  def test_basic(
      self,
      max_wavelength,
      channel_shape,
      only_advance_position_for_valid_timesteps,
      interleaved,
  ):
    layer = self.sl.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=max_wavelength,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
        interleaved=interleaved,
        name='rope',
    ).make()

    batch_size = 2
    x = self.random_sequence(batch_size, 1, *channel_shape)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'rope')
    self.assertEqual(layer.get_output_shape(x.channel_shape), x.channel_shape)
    self.assertEmpty(self.get_variables(layer))

    for time in range(13 * layer.block_size, 15 * layer.block_size):
      x = self.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
      )
      self.verify_contract(layer, x, training=False)

  @parameterized.product(
      # float16 is not in the standard configs; RoPE supports it.
      test_utils_spec.standard_dtype_configs(input=True)
      + [dict(input_dtype=lambda xp: xp.float16)],
      only_advance_position_for_valid_timesteps=(False, True),
      positions_in_at_least_fp32=(False, True),
  )
  def test_dtypes(
      self,
      input_dtype,
      only_advance_position_for_valid_timesteps,
      positions_in_at_least_fp32,
  ):
    input_dt = input_dtype(self.xp)
    channel_shape = (2,)
    layer = self.sl.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=1.0e4,
        only_advance_position_for_valid_timesteps=(
            only_advance_position_for_valid_timesteps
        ),
        positions_in_at_least_fp32=positions_in_at_least_fp32,
        name='rope',
    ).make()

    batch_size = 2
    x = self.random_sequence(batch_size, 1, *channel_shape, dtype=input_dt)
    layer = self.init_layer(layer, x)
    if input_dt == self.xp.bfloat16:
      tol = 2e-2
    elif input_dt == self.xp.float16:
      tol = 5e-3
    else:
      tol = 1e-5
    for time in range(13 * layer.block_size, 15 * layer.block_size):
      x = self.random_sequence(
          batch_size,
          time,
          *channel_shape,
          random_mask=only_advance_position_for_valid_timesteps,
          dtype=input_dt,
      )
      y = self.verify_contract(layer, x, training=False, atol=tol, rtol=tol)
      self.assertEqual(y.dtype, input_dt)

  def test_only_advance_position_for_valid_timesteps(self):
    rng = np.random.default_rng(1234)
    x = self.sl.Sequence(
        self.xp.array(rng.standard_normal((3, 3, 6)).astype(np.float32)),
        self.xp.array(
            [[False, True, True], [True, False, True], [True, True, False]]
        ),
    ).mask_invalid()
    layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e5,
            only_advance_position_for_valid_timesteps=True,
            name='rope',
        ).make(),
        x,
    )

    y = layer.layer(x, training=False)

    self.assertSequencesEqual(
        y[0:1, 1:],
        layer.layer(x[0:1, 1:], training=False),
    )
    self.assertSequencesEqual(
        self.sl.Sequence.concatenate_sequences([y[1:2, :1], y[1:2, 2:]]),
        layer.layer(
            self.sl.Sequence.concatenate_sequences([x[1:2, :1], x[1:2, 2:]]),
            training=False,
        ),
    )
    self.assertSequencesEqual(
        y[2:3, :-1],
        layer.layer(x[2:3, :-1], training=False),
    )

  def test_external_positions(self):
    layer = self.sl.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=1.0e4,
        only_advance_position_for_valid_timesteps=False,
        positions_name='positions',
        name='rope',
    ).make()

    x = self.random_sequence(1, 5, 8, random_lengths=False)
    x = self.sl.Sequence.concatenate_sequences([x, x])
    positions_arr = self.xp.array(
        (np.arange(10, dtype=np.int32)[np.newaxis, :] % 5)
    )
    constants = {'positions': self.sl.Sequence.from_values(positions_arr)}
    layer = self.init_layer(layer, x, constants=constants)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'rope')
    self.assertEqual(layer.get_output_shape(x.channel_shape), x.channel_shape)
    self.assertEmpty(self.get_variables(layer))
    y = self.verify_contract(
        layer,
        x,
        constants=constants,
        training=False,
        stream_constants=True,
        pad_constants=True,
    ).mask_invalid()
    self.assertSequencesClose(y[:, :5], y[:, 5:])

  @parameterized.product(
      positions_dtype=(
          ('float16', lambda xp: xp.float16),
          ('bfloat16', lambda xp: xp.bfloat16),
      ),
      positions_in_at_least_fp32=(False, True),
  )
  def test_low_precision_external_positions(
      self, positions_dtype, positions_in_at_least_fp32
  ):
    _, get_positions_dtype = positions_dtype
    # Multiples of 8 in [1024, 2048) are exact in float16 and bfloat16, so the
    # float64 oracle sees the same positions as the layer.
    positions = 1024 + 8 * np.arange(10)[None, :]
    values = np.random.default_rng(3).standard_normal((1, 10, 8))
    values = values.astype(np.float32)
    x = self.sl.Sequence.from_values(self.xp.array(values))
    constants = {
        'positions': self.sl.Sequence.from_values(
            self.xp.array(positions).astype(get_positions_dtype(self.xp))
        )
    }
    layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
            positions_in_at_least_fp32=positions_in_at_least_fp32,
            positions_name='positions',
        ).make(),
        x,
        constants=constants,
    )
    y = layer.layer(x, training=False, constants=constants)
    self.assertEqual(y.dtype, self.xp.float32)
    expected = _numpy_rope(
        values,
        positions,
        max_wavelength=1.0e4,
        axis=-1,
        position_offset=0.0,
        position_scale=1.0,
        interleaved=False,
    )
    actual = _to_np_f64(self.xp, y.values)
    if positions_in_at_least_fp32:
      np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)
    else:
      # Angles computed in the positions dtype lose precision at these
      # magnitudes.
      self.assertFalse(np.allclose(actual, expected, rtol=1e-2, atol=1e-2))

  def test_error_valid_timesteps_and_external_positions(self):
    with self.assertRaises(ValueError):
      self.sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=1.0e4,
          positions_name='positions',
          only_advance_position_for_valid_timesteps=True,
          name='rope',
      )
    valid_config = self.sl.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=1.0e4,
        only_advance_position_for_valid_timesteps=True,
    )
    with self.assertRaises(ValueError):
      valid_config.copy(positions_name='positions')

  def test_position_offset_and_scale_values(self):
    x = self.random_sequence(2, 8, 6, random_lengths=False)
    base_rope = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
        ).make(),
        x,
    )
    offset_rope = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
            position_offset=3.0,
        ).make(),
        x,
    )
    self.assertSequencesClose(
        offset_rope.layer(x[:, 3:], training=False),
        base_rope.layer(x, training=False)[:, 3:],
    )

    scaled_offset_rope = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            only_advance_position_for_valid_timesteps=False,
            position_offset=-2.0,
            position_scale=4.0,
        ).make(),
        x,
    )
    v_np = (
        np.random.default_rng(0).standard_normal((2, 1, 6)).astype(np.float32)
    )
    repeated = self.sl.Sequence.from_values(
        self.xp.array(np.repeat(v_np, 5, axis=1))
    )
    y_scaled = scaled_offset_rope.layer(repeated, training=False)
    y_base = base_rope.layer(repeated, training=False)
    # At index 2, (2 - 2) * 4 = 0, so RoPE applies the identity rotation.
    self.assertSequencesClose(
        y_scaled[:, 2:3], self.sl.Sequence.from_values(self.xp.array(v_np))
    )
    # At index 3, (3 - 2) * 4 = 4, matching index 4 of unscaled RoPE.
    self.assertSequencesClose(y_scaled[:, 3:4], y_base[:, 4:5])

  @parameterized.parameters(
      dict(channel_shape=(6,), axis=-1),
      dict(channel_shape=(4, 6), axis=-2),
      dict(channel_shape=(4, 6), axis=2),
  )
  def test_interleaved_matches_channel_permutation(self, channel_shape, axis):
    x = self.random_sequence(2, 7, *channel_shape, random_mask=True)
    interleaved_layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            axis=axis,
            interleaved=True,
            name='rope_interleaved',
        ).make(),
        x,
    )
    split_layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1.0e4,
            axis=axis,
            interleaved=False,
            name='rope_split',
        ).make(),
        x,
    )

    y_interleaved = self.verify_contract(
        interleaved_layer, x, training=False
    ).mask_invalid()

    resolved_axis = axis + x.ndim if axis < 0 else axis
    axis_dim = x.shape[resolved_axis]
    perm = np.concatenate(
        [np.arange(0, axis_dim, 2), np.arange(1, axis_dim, 2)]
    )
    inv_perm = np.argsort(perm)
    x_np = _to_np_f64(self.xp, x.values).astype(np.float32)
    x_permuted = self.sl.Sequence(
        self.xp.array(np.take(x_np, perm, axis=resolved_axis)), x.mask
    )
    y_split_raw = split_layer.layer(x_permuted, training=False)
    y_split_np = _to_np_f64(self.xp, y_split_raw.values).astype(np.float32)
    y_split = self.sl.Sequence(
        self.xp.array(np.take(y_split_np, inv_perm, axis=resolved_axis)),
        y_split_raw.mask,
    ).mask_invalid()
    self.assertSequencesClose(y_interleaved, y_split)

  @parameterized.product(
      interleaved=(False, True),
      axis=(-1, -2),
      offset_and_scale=((0.0, 1.0), (3.0, 1.0), (-2.0, 4.0), (2.5, 0.5)),
      only_advance=(False, True),
  )
  def test_rope_matches_numpy_reference(
      self, interleaved, axis, offset_and_scale, only_advance
  ):
    position_offset, position_scale = offset_and_scale
    rng = np.random.default_rng(19)
    values = rng.standard_normal((2, 7, 4, 6)).astype(np.float32)
    mask = np.array(
        [
            [False, True, True, False, True, True, False],
            [True, False, False, True, True, False, True],
        ],
        dtype=bool,
    )
    x = self.sl.Sequence(
        self.xp.array(values), self.xp.array(mask)
    ).mask_invalid()
    layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=10000.0,
            axis=axis,
            only_advance_position_for_valid_timesteps=only_advance,
            position_offset=position_offset,
            position_scale=position_scale,
            interleaved=interleaved,
        ).make(),
        x,
    )
    y_layer = self.verify_contract(layer, x, training=False)
    actual = _to_np_f64(self.xp, y_layer.values)

    if only_advance:
      positions = np.maximum(0, np.cumsum(mask.astype(np.int32), axis=1) - 1)
    else:
      positions = np.broadcast_to(np.arange(7, dtype=np.int32)[None, :], (2, 7))
    oracle_kwargs = dict(
        max_wavelength=10000.0,
        axis=axis,
        position_offset=position_offset,
        position_scale=position_scale,
    )
    expected = _numpy_rope(
        values, positions, interleaved=interleaved, **oracle_kwargs
    )
    expected = np.where(mask[:, :, None, None], expected, 0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    # Negative control: opposite interleaved pairing disagrees on non-zero
    # angles.
    wrong = _numpy_rope(
        values, positions, interleaved=not interleaved, **oracle_kwargs
    )
    wrong = np.where(mask[:, :, None, None], wrong, 0.0)
    self.assertFalse(np.allclose(actual, wrong, atol=1e-2))

  def test_receptive_field_external_positions(self):
    layer = self.position_config(
        only_advance_position_for_valid_timesteps=False,
        positions_name='positions',
    ).make()
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(layer.receptive_field, (0, 0))

  def test_external_positions_shape_validation(self):
    x = self.random_sequence(2, 5, 6, random_lengths=False)
    pos_row = np.array([[0, 2, 4, 1, 3]], dtype=np.int32)
    pos_tiled = np.repeat(pos_row, 2, axis=0)

    layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=10000.0,
            only_advance_position_for_valid_timesteps=False,
            positions_name='positions',
        ).make(),
        x,
        constants={'positions': self.xp.array(pos_tiled)},
    )

    # (1, T) broadcasts across batch in layer and matches (B, T).
    y_bcast = layer.layer(
        x, training=False, constants={'positions': self.xp.array(pos_row)}
    )
    y_tiled = layer.layer(
        x, training=False, constants={'positions': self.xp.array(pos_tiled)}
    )
    self.assertSequencesClose(y_bcast, y_tiled)

    state = layer.get_initial_state(
        2,
        x.channel_spec,
        training=False,
        constants={'positions': self.xp.array(pos_tiled)},
    )

    # Missing constant, (B, T + 1), (B,) (when B != T), and rank-3
    # (B, T, 1) raise ValueError in both layer and step.
    bad_constants_list = [
        None,
        {},
        {'positions': self.xp.zeros((2, 6), dtype=self.xp.int32)},
        {'positions': self.xp.zeros((2,), dtype=self.xp.int32)},
        {'positions': self.xp.zeros((2, 5, 1), dtype=self.xp.int32)},
    ]
    for bad_c in bad_constants_list:
      with self.assertRaises(ValueError):
        layer.layer(x, training=False, constants=bad_c)
      with self.assertRaises(ValueError):
        layer.step(x, state, training=False, constants=bad_c)

    # (1, T) when B = 2 is rejected by step's compatibility check.
    with self.assertRaises(ValueError):
      layer.step(
          x,
          state,
          training=False,
          constants={'positions': self.xp.array(pos_row)},
      )

  def test_validation(self):
    x_valid = self.random_sequence(2, 1, 6)
    layer = self.init_layer(
        self.sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=10000.0
        ).make(),
        x_valid,
    )
    for bad_shape in ((), (0,), (5,)):
      self._assert_rejects_spec(
          layer, self.sl.ShapeDType(bad_shape, self.xp.float32)
      )

    for bad_axis in (0, 1, 3, -2):
      bad_axis_layer = self.sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=10000.0, axis=bad_axis
      ).make()
      with self.assertRaises(ValueError):
        bad_axis_layer.get_output_shape((6,))
