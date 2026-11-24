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
"""Shared module-level behavior tests for convolution sequence layers."""

# pylint: disable=abstract-method

from typing import Any, override
from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import convolution as spec
from sequence_layers.specs._src import types as types_spec

# Layer names that `DTypeTest` parameterizes over.
LAYER_NAMES = (
    'Conv1D',
    'DepthwiseConv1D',
    'Conv1DTranspose',
    'Conv2D',
    'Conv2DTranspose',
)


def effective_kernel_size(kernel_size: int, dilation_rate: int) -> int:
  return (kernel_size - 1) * dilation_rate + 1


def conv_explicit_padding(
    padding: str | tuple[int, int],
    kernel_size: int,
    stride: int,
    dilation_rate: int,
) -> tuple[int, int]:
  if not isinstance(padding, str):
    return padding
  ek = effective_kernel_size(kernel_size, dilation_rate)
  match padding:
    case 'causal_valid' | 'causal':
      return (ek - 1, 0)
    case 'semicausal':
      pad_amount = ek - 1
      pad_left = max(ek - stride, 0)
      return (pad_left, pad_amount - pad_left)
    case 'reverse_causal_valid' | 'reverse_causal':
      return (0, ek - 1)
    case 'same':
      pad_amount = ek - 1
      pad_left = pad_amount // 2
      return (pad_left, pad_amount - pad_left)
    case 'valid':
      return (0, 0)
    case 'semicausal_full':
      return (max(ek - stride, 0), ek - 1)
    case _:
      raise ValueError(f'Unsupported padding: {padding}')


class BaseConvolutionTest(test_utils_spec.SequenceLayerTest):
  """Shared helpers for the 1D and 2D convolution behavior tests."""

  def _assert_masked_sequence_behavior(
      self,
      config: Any,
      xm: Any,
      *,
      expects_masked: bool,
  ) -> None:
    self.assertIs(type(xm), self.sl.MaskedSequence)
    xu = xm.unmask()
    l = self.init_layer(config.make(), xm)
    state = l.get_initial_state(xm.shape[0], xm.channel_spec, training=False)

    y_layer = l.layer(xm, training=False)
    y_step, _ = l.step(xm, state, training=False)
    y_unmasked_layer = l.layer(xu, training=False)
    y_unmasked_step, _ = l.step(xu, state, training=False)
    self.assertIs(type(y_unmasked_layer), self.sl.Sequence)
    self.assertIs(type(y_unmasked_step), self.sl.Sequence)

    if expects_masked:
      self.assertIs(type(y_layer), self.sl.MaskedSequence)
      self.assertIs(type(y_step), self.sl.MaskedSequence)
      self.assertAllEqual(
          y_layer.values,
          self.sl.Sequence(y_layer.values, y_layer.mask).mask_invalid().values,
      )
      self.assertAllEqual(
          y_step.values,
          self.sl.Sequence(y_step.values, y_step.mask).mask_invalid().values,
      )
    else:
      self.assertIs(type(y_layer), self.sl.Sequence)
      self.assertIs(type(y_step), self.sl.Sequence)

  def _verify_grouped_contract(
      self, config: Any, channel_shape: tuple[int, ...]
  ) -> None:
    """Checks layer-vs-step agreement for a grouped convolution `config`."""
    batch_size = 2
    l = config.make()
    l = self.init_layer(l, self.random_sequence(batch_size, 1, *channel_shape))
    for time in range(20 * l.block_size - 1, 20 * l.block_size + 2):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(batch_size, time, *channel_shape)
        self.verify_contract(
            l, x, training=False, grad_rtol=1e-5, grad_atol=1e-5
        )


# (kernel_size, stride, dilation_rate) cases for `ComputeConvMaskTest`.
_CONV_MASK_PARAMS = (
    # kernel_size 1.
    (1, 1, 1),
    (1, 2, 1),
    (1, 1, 2),
    (1, 3, 1),
    (1, 1, 3),
    # kernel_size > stride or dilation.
    (5, 1, 1),
    (5, 2, 1),
    (5, 1, 2),
    (5, 3, 1),
    (5, 1, 3),
    # kernel_size = stride or dilation.
    (2, 2, 1),
    (2, 1, 2),
    (3, 3, 1),
    (3, 1, 3),
    # kernel_size < stride or dilation.
    (3, 4, 1),
    (3, 1, 4),
    (3, 5, 1),
    (3, 1, 5),
)
_CONV_MASK_PADDINGS = (
    'valid',
    'same',
    'causal_valid',
    'reverse_causal_valid',
    'causal',
    'reverse_causal',
    'semicausal',
)


def _expected_conv_mask(
    mask: np.ndarray,
    kernel_size: int,
    stride: int,
    dilation_rate: int,
    padding: types_spec.PaddingModeString,
) -> np.ndarray:
  """Sliding-window NumPy oracle for `compute_conv_mask` in layer mode.

  An output timestep is valid iff every input timestep under the kernel is
  valid ('semicausal_full': iff any is valid). Padding modes that keep the
  input length subsample the input mask at the stride.

  Args:
    mask: [batch, time] boolean input mask.
    kernel_size: Convolution kernel size.
    stride: Convolution stride.
    dilation_rate: Convolution dilation rate.
    padding: Padding mode.

  Returns:
    The [batch, output_time] boolean output mask.
  """
  if padding in ('same', 'causal', 'reverse_causal', 'semicausal'):
    return mask[:, ::stride]
  pad_left, pad_right = conv_explicit_padding(
      padding, kernel_size, stride, dilation_rate
  )
  # 'causal_valid' pads the mask with valid timesteps.
  padded = np.pad(
      mask,
      ((0, 0), (pad_left, pad_right)),
      constant_values=padding == 'causal_valid',
  )
  ek = effective_kernel_size(kernel_size, dilation_rate)
  out_len = max(0, (padded.shape[1] - ek) // stride + 1)
  out = np.zeros((mask.shape[0], out_len), dtype=bool)
  reduce_fn = np.any if padding == 'semicausal_full' else np.all
  for i in range(out_len):
    taps = [i * stride + k * dilation_rate for k in range(kernel_size)]
    out[:, i] = reduce_fn(padded[:, taps], axis=-1)
  return out


class ComputeConvMaskTest(test_utils_spec.SequenceLayerTest):
  """Tests a backend's layer-mode `compute_conv_mask` against a NumPy oracle."""

  def _compute_conv_mask(
      self,
      mask: Any,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types_spec.PaddingModeString,
  ) -> Any:
    """Calls the backend's `compute_conv_mask` with `is_step=False`."""
    raise NotImplementedError

  def _assert_conv_mask(
      self,
      mask: np.ndarray,
      kernel_size: int,
      stride: int,
      dilation_rate: int,
      padding: types_spec.PaddingModeString,
  ) -> None:
    actual = self._compute_conv_mask(
        self.xp.array(mask), kernel_size, stride, dilation_rate, padding
    )
    self.assertAllEqual(
        actual,
        _expected_conv_mask(mask, kernel_size, stride, dilation_rate, padding),
    )

  @parameterized.product(
      params=_CONV_MASK_PARAMS,
      padding=_CONV_MASK_PADDINGS + ('semicausal_full',),
  )
  def test_dense_left_aligned_mask(self, params, padding):
    kernel_size, stride, dilation_rate = params
    # Try even and odd lengths, sweeping all valid lengths.
    for maxlen in (16, 17):
      lengths = np.arange(maxlen + 1)[:, np.newaxis]
      mask = np.arange(maxlen)[np.newaxis, :] < lengths
      self._assert_conv_mask(mask, kernel_size, stride, dilation_rate, padding)

  @parameterized.product(params=_CONV_MASK_PARAMS, padding=_CONV_MASK_PADDINGS)
  def test_sparse_mask(self, params, padding):
    kernel_size, stride, dilation_rate = params
    rng = np.random.default_rng(1234)
    for maxlen in (16, 17):
      mask = rng.uniform(size=(maxlen, maxlen)) > 0.5
      self._assert_conv_mask(mask, kernel_size, stride, dilation_rate, padding)


def _make_conv_config(
    sl: specs.ModuleSpec,
    layer: str,
    *,
    filters: int,
    kernel_size: int,
    strides: int,
    padding: types_spec.PaddingModeString,
    spatial_kernel_size: int,
    spatial_strides: int,
    spatial_size: int,
    **kwargs: Any,
) -> tuple[Any, tuple[int, ...]]:
  """Returns a config for `layer` and a matching input channel shape.

  1D layers take 3 input channels. 2D layers take [spatial_size, 3] inputs, use
  'same' spatial padding, and apply `kernel_size`, `strides` and `padding` to
  the time axis. `DepthwiseConv1D` uses `depth_multiplier=2` in place of
  `filters`.

  Args:
    sl: The backend module under test.
    layer: The layer name, one of `LAYER_NAMES`.
    filters: The number of output filters.
    kernel_size: The kernel size of the time axis.
    strides: The stride of the time axis.
    padding: The padding of the time axis.
    spatial_kernel_size: The kernel size of the spatial axis of 2D layers.
    spatial_strides: The stride of the spatial axis of 2D layers.
    spatial_size: The input spatial size of 2D layers.
    **kwargs: Additional config fields.
  """
  match layer:
    case 'Conv1D' | 'Conv1DTranspose':
      config = getattr(sl, layer).Config(
          filters=filters,
          kernel_size=kernel_size,
          strides=strides,
          padding=padding,
          **kwargs,
      )
      return config, (3,)
    case 'DepthwiseConv1D':
      config = sl.DepthwiseConv1D.Config(
          kernel_size=kernel_size,
          strides=strides,
          depth_multiplier=2,
          padding=padding,
          **kwargs,
      )
      return config, (3,)
    case 'Conv2D' | 'Conv2DTranspose':
      config = getattr(sl, layer).Config(
          filters=filters,
          kernel_size=(kernel_size, spatial_kernel_size),
          strides=(strides, spatial_strides),
          time_padding=padding,
          spatial_padding='same',
          **kwargs,
      )
      return config, (spatial_size, 3)
    case _:
      raise ValueError(f'Unknown layer: {layer}')


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for ModuleSpec protocol."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec):
    return {backend_sl: spec.ModuleSpec}


class ValidationTest(test_utils_spec.SequenceLayerTest):
  """Cross-backend config, shape, group, and dtype validation tests."""

  def test_config_copy_and_hash_idempotency(self):
    sl = self.sl
    configs = (
        sl.Conv1D.Config(filters=4, kernel_size=3, padding='causal', groups=2),
        sl.DepthwiseConv1D.Config(
            kernel_size=3, depth_multiplier=2, padding='same'
        ),
        sl.Conv2D.Config(
            filters=4,
            kernel_size=[2, 3],
            strides=2,
            dilation_rate=[1, 2],
            time_padding='causal',
            spatial_padding=(1, 2),
            groups=2,
        ),
        sl.Conv1DTranspose.Config(
            filters=4, kernel_size=3, strides=2, padding='causal'
        ),
        sl.Conv2DTranspose.Config(
            filters=4,
            kernel_size=[2, 3],
            strides=[2, 1],
            spatial_padding=(1, 2),
        ),
    )
    for config in configs:
      copied = config.copy()
      self.assertEqual(copied, config)
      self.assertEqual(hash(copied), hash(config))

  def test_invalid_configs_rejected(self):
    sl = self.sl
    bad_pad: Any = 'bogus'
    invalid_builders = (
        lambda: sl.Conv1D.Config(filters=0, kernel_size=2),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=0),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, strides=0),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, dilation_rate=0),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, groups=0),
        lambda: sl.Conv1D.Config(filters=3, kernel_size=2, groups=2),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, padding=bad_pad),
        lambda: sl.DepthwiseConv1D.Config(kernel_size=0),
        lambda: sl.DepthwiseConv1D.Config(kernel_size=2, strides=0),
        lambda: sl.DepthwiseConv1D.Config(kernel_size=2, depth_multiplier=0),
        lambda: sl.DepthwiseConv1D.Config(kernel_size=2, dilation_rate=0),
        lambda: sl.Conv2D.Config(filters=0, kernel_size=2),
        lambda: sl.Conv2D.Config(filters=3, kernel_size=2, groups=2),
        lambda: sl.Conv2D.Config(filters=4, kernel_size=(2, 0)),
        lambda: sl.Conv2D.Config(filters=4, kernel_size=2, strides=(0, 1)),
        lambda: sl.Conv2D.Config(
            filters=4, kernel_size=2, dilation_rate=(1, 0)
        ),
        lambda: sl.Conv2D.Config(filters=4, kernel_size=(1, 2, 3)),
        lambda: sl.Conv2D.Config(
            filters=4, kernel_size=2, spatial_padding=(-1, 0)
        ),
        lambda: sl.Conv1DTranspose.Config(filters=0, kernel_size=2),
        lambda: sl.Conv1DTranspose.Config(filters=3, kernel_size=2, groups=2),
        lambda: sl.Conv1DTranspose.Config(filters=4, kernel_size=0),
        lambda: sl.Conv1DTranspose.Config(filters=4, kernel_size=2, strides=0),
        lambda: sl.Conv1DTranspose.Config(
            filters=4, kernel_size=2, dilation_rate=0
        ),
        lambda: sl.Conv1DTranspose.Config(
            filters=4, kernel_size=2, padding='reverse_causal'
        ),
        lambda: sl.Conv1DTranspose.Config(
            filters=4, kernel_size=2, padding='causal_valid'
        ),
        lambda: sl.Conv2DTranspose.Config(filters=0, kernel_size=2),
        lambda: sl.Conv2DTranspose.Config(filters=3, kernel_size=2, groups=2),
        lambda: sl.Conv2DTranspose.Config(filters=4, kernel_size=(2, 0)),
        lambda: sl.Conv2DTranspose.Config(
            filters=4, kernel_size=2, strides=(0, 1)
        ),
        lambda: sl.Conv2DTranspose.Config(
            filters=4, kernel_size=2, dilation_rate=(1, 0)
        ),
        lambda: sl.Conv2DTranspose.Config(
            filters=4, kernel_size=2, time_padding='reverse_causal'
        ),
        lambda: sl.Conv2DTranspose.Config(
            filters=4, kernel_size=2, spatial_padding='causal_valid'
        ),
    )
    for idx, builder in enumerate(invalid_builders):
      with self.subTest(idx=idx):
        with self.assertRaises(ValueError):
          builder()

  def test_invalid_shapes_and_groups_rejected(self):
    sl = self.sl
    cases = (
        (
            sl.Conv1D.Config(
                filters=4, kernel_size=2, groups=2, padding='causal'
            ),
            (4,),
            ((), (0,), (-1,), (4, 4), (5,)),
            (5,),
        ),
        (
            sl.DepthwiseConv1D.Config(kernel_size=2, padding='causal'),
            (4,),
            ((), (0,), (-1,), (4, 4)),
            None,
        ),
        (
            sl.Conv2D.Config(
                filters=4, kernel_size=2, groups=2, time_padding='causal'
            ),
            (3, 4),
            ((), (4,), (3, 0), (-1, 4), (3, 3, 4), (3, 5)),
            (3, 5),
        ),
        (
            sl.Conv1DTranspose.Config(
                filters=4, kernel_size=2, groups=2, padding='causal'
            ),
            (4,),
            ((), (0,), (-1,), (4, 4), (5,)),
            (5,),
        ),
        (
            sl.Conv2DTranspose.Config(
                filters=4, kernel_size=2, groups=2, time_padding='causal'
            ),
            (3, 4),
            ((), (4,), (3, 0), (-1, 4), (3, 3, 4), (3, 5)),
            (3, 5),
        ),
    )
    for config, valid_shape, bad_shapes, bad_group_shape in cases:
      with self.subTest(layer=type(config).__qualname__):
        valid_x = self.random_sequence(2, 4, *valid_shape)
        bound = self.init_layer(config.make(), valid_x)
        state = bound.get_initial_state(2, valid_x.channel_spec, training=False)
        for bad_shape in bad_shapes:
          with self.assertRaises(ValueError):
            bound.get_output_shape(bad_shape)
        rank2_x = self.random_sequence(2, 4)
        with self.assertRaises(ValueError):
          self.init_layer(config.make(), rank2_x)
        with self.assertRaises(ValueError):
          bound.step(rank2_x, state, training=False)
        if bad_group_shape is not None:
          bad_group_x = self.random_sequence(2, 4, *bad_group_shape)
          with self.assertRaises(ValueError):
            self.init_layer(config.make(), bad_group_x)
          with self.assertRaises(ValueError):
            bound.step(bad_group_x, state, training=False)

  @parameterized.product(
      layer=('Conv1D', 'DepthwiseConv1D', 'Conv2D'),
      kernel_and_stride=((1, 1), (3, 1), (4, 2)),
      padding=(
          'causal',
          'causal_valid',
          'reverse_causal',
          'reverse_causal_valid',
          'semicausal',
      ),
  )
  def test_zero_length_step(self, layer, kernel_and_stride, padding):
    kernel_size, strides = kernel_and_stride
    config, channel_shape = _make_conv_config(
        self.sl,
        layer,
        filters=4,
        kernel_size=kernel_size,
        strides=strides,
        padding=padding,
        spatial_kernel_size=3,
        spatial_strides=1,
        spatial_size=5,
    )
    out_channels = 6 if layer == 'DepthwiseConv1D' else 4
    expected_out_shape = (*channel_shape[:-1], out_channels)

    l = self.init_layer(
        config.make(), self.random_sequence(2, strides, *channel_shape)
    )
    x_empty = self.random_sequence(2, 0, *channel_shape)
    state = l.get_initial_state(2, x_empty.channel_spec, training=False)
    y_step, new_state = l.step(x_empty, state, training=False)
    self.assertEqual(y_step.values.shape, (2, 0, *expected_out_shape))
    self.assertEqual(y_step.mask.shape, (2, 0))
    if isinstance(state, tuple):
      self.assertEqual(new_state, ())
    else:
      self.assertSequencesEqual(new_state, state)

  @parameterized.product(
      layer=('Conv1DTranspose', 'Conv2DTranspose'),
      # Covers zero buffer (1, 1) and (2, 3), unit-stride buffer (3, 1), and
      # strided buffer (4, 2) where effective_kernel_size - 1 != buffer_width.
      kernel_and_stride=((1, 1), (3, 1), (4, 2), (2, 3)),
      # Only 'causal' is streamable for transpose convolutions.
      padding=('causal',),
  )
  def test_zero_length_step_transpose(self, layer, kernel_and_stride, padding):
    kernel_size, strides = kernel_and_stride
    config, channel_shape = _make_conv_config(
        self.sl,
        layer,
        filters=4,
        kernel_size=kernel_size,
        strides=strides,
        padding=padding,
        spatial_kernel_size=3,
        spatial_strides=1,
        spatial_size=5,
    )
    expected_out_shape = (*channel_shape[:-1], 4)

    x_init = self.random_sequence(2, 1, *channel_shape)
    l = self.init_layer(config.make(), x_init)
    self.assertTrue(l.supports_step)
    x_empty = self.random_sequence(2, 0, *channel_shape)
    expected_dtype = l.get_output_dtype(x_empty.dtype)

    # Check both the zero initial state and a populated overlap-add state.
    init_state = l.get_initial_state(2, x_empty.channel_spec, training=False)
    _, active_state = l.step(x_init, init_state, training=False)
    for label, state in (('initial', init_state), ('active', active_state)):
      with self.subTest(state=label):
        y_step, new_state = l.step(x_empty, state, training=False)
        self.assertEqual(y_step.values.shape, (2, 0, *expected_out_shape))
        self.assertEqual(y_step.values.dtype, expected_dtype)
        self.assertEqual(y_step.mask.shape, (2, 0))
        self.assertEqual(y_step.mask.dtype, x_empty.mask.dtype)
        if isinstance(state, tuple):
          self.assertEqual(new_state, ())
        else:
          self.assertAllEqual(new_state, state)


class DTypeTest(test_utils_spec.SequenceLayerTest):
  """Cross-backend dtype promotion and rejection tests."""

  def _make_dtype_test_config(
      self, layer: str, **kwargs: Any
  ) -> tuple[Any, tuple[int, ...]]:
    """Returns a config for `layer` and a matching input channel shape."""
    return _make_conv_config(
        self.sl,
        layer,
        filters=2,
        kernel_size=3,
        strides=2,
        padding='causal',
        spatial_kernel_size=3,
        spatial_strides=2,
        spatial_size=7,
        **kwargs,
    )

  def _check_param_dtype(self, l: Any, param_dtype: Any) -> None:
    """Checks that the initialized `l` keeps kernel and bias in `param_dtype`.

    Args:
      l: An initialized convolution layer.
      param_dtype: The expected parameter dtype.
    """
    raise NotImplementedError

  def _unsupported_input_dtypes(self) -> tuple[Any, ...]:
    """Returns input dtypes that every convolution layer rejects."""
    return (self.xp.int32, self.xp.bool_)

  @parameterized.product(
      test_utils_spec.standard_dtype_configs(expected=True),
      layer=LAYER_NAMES,
  )
  def test_output_dtype_promotion(
      self, layer, input_dtype, param_dtype, compute_dtype, expected_dtype
  ):
    input_dtype = input_dtype(self.xp)
    param_dtype = param_dtype(self.xp)
    compute_dtype = compute_dtype(self.xp)
    expected_dtype = expected_dtype(self.xp)
    config, channel_shape = self._make_dtype_test_config(
        layer, param_dtype=param_dtype, compute_dtype=compute_dtype
    )
    x = self.random_sequence(2, 10, *channel_shape, dtype=input_dtype)
    l = self.init_layer(config.make(), x)
    self._check_param_dtype(l, param_dtype)
    self.assertEqual(l.get_output_dtype(x.dtype), expected_dtype)
    # Step and layer round half-precision values and gradients differently.
    full_precision = all(
        dt is None or dt == self.xp.float32
        for dt in (input_dtype, param_dtype, compute_dtype, expected_dtype)
    )
    tol = 1e-5 if full_precision else 2e-2
    grad_tol = 1e-5 if full_precision else 1e-1
    y = self.verify_contract(
        l,
        x,
        training=False,
        atol=tol,
        rtol=tol,
        grad_atol=grad_tol,
        grad_rtol=grad_tol,
    )
    self.assertEqual(y.dtype, expected_dtype)

  @parameterized.parameters(*LAYER_NAMES)
  def test_rejects_unsupported_input_dtypes(self, layer):
    config, channel_shape = self._make_dtype_test_config(layer)
    valid_x = self.random_sequence(2, 4, *channel_shape)
    bound = self.init_layer(config.make(), valid_x)
    state = bound.get_initial_state(2, valid_x.channel_spec, training=False)
    for bad_dtype in self._unsupported_input_dtypes():
      for time in (4, 0):
        with self.subTest(dtype=str(bad_dtype), time=time):
          bad_x = self.sl.Sequence(
              self.xp.zeros((2, time, *channel_shape), dtype=bad_dtype),
              self.xp.array(np.ones((2, time), dtype=bool)),
          )
          with self.assertRaises(ValueError):
            bound.get_output_dtype(bad_dtype)
          with self.assertRaises(ValueError):
            bound.get_output_spec(bad_x.channel_spec)
          with self.assertRaises(ValueError):
            bound.layer(bad_x, training=False)
          with self.assertRaises(ValueError):
            bound.step(bad_x, state, training=False)
          with self.assertRaises(ValueError):
            self.init_layer(config.make(), bad_x)
