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
"""Shared zero-length sequence behavior tests across SequenceLayers backends."""

# pylint: disable=abstract-method

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import inspect
from typing import Any, TypeAlias

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import types as types_spec

DTypeFn: TypeAlias = Callable[[backend_spec.xp], Any]
ConfigFn: TypeAlias = Callable[
    [specs.ModuleSpec, backend_spec.xp, backend_spec.nn],
    types_spec.SequenceLayerConfig,
]


def _f32(xp: backend_spec.xp) -> Any:
  return xp.float32


def _i32(xp: backend_spec.xp) -> Any:
  return xp.int32


def _c64(xp: backend_spec.xp) -> Any:
  return xp.complex64


@dataclasses.dataclass(frozen=True)
class ZeroLengthCase:
  """Test specification for a layer config on zero-length sequences."""

  name: str
  # Builds the backend SequenceLayerConfig from (sl, xp, nn).
  make_config: ConfigFn
  # Full (batch, time, *channels) shape of the initialization sequence.
  input_shape: tuple[int, ...] = (2, 8, 8)
  # Returns the backend dtype for input_shape given xp.
  input_dtype: DTypeFn = _f32
  # Mapping of constant name to (shape, dtype_fn).
  constants_spec: Mapping[str, tuple[tuple[int, ...], DTypeFn]] | None = None
  # Whether to run physical time == 0 checks.
  test_physical_zero_length: bool = True
  # Whether to check direct step(x_empty, s0) state invariance.
  test_empty_step: bool = True
  test_padding_invariance: bool = True
  test_batching: bool = True
  rtol: float = 1e-5
  atol: float = 1e-5


SHARED_ZERO_LENGTH_CASES: tuple[ZeroLengthCase, ...] = (
    # Simple / pointwise / structural layers:
    ZeroLengthCase('Abs', lambda sl, xp, nn: sl.Abs.Config()),
    ZeroLengthCase('Add', lambda sl, xp, nn: sl.Add.Config(5.0)),
    ZeroLengthCase('Cast', lambda sl, xp, nn: sl.Cast.Config(xp.int32)),
    ZeroLengthCase(
        'CheckpointName', lambda sl, xp, nn: sl.CheckpointName.Config('test')
    ),
    ZeroLengthCase(
        'Downsample1D', lambda sl, xp, nn: sl.Downsample1D.Config(rate=4)
    ),
    ZeroLengthCase('Dropout', lambda sl, xp, nn: sl.Dropout.Config(rate=0.5)),
    ZeroLengthCase('Elu', lambda sl, xp, nn: sl.Elu.Config()),
    ZeroLengthCase(
        'Embedding',
        lambda sl, xp, nn: sl.Embedding.Config(num_embeddings=10, dimension=8),
        input_shape=(2, 8),
        input_dtype=_i32,
    ),
    ZeroLengthCase('Exp', lambda sl, xp, nn: sl.Exp.Config()),
    ZeroLengthCase('ExpandDims', lambda sl, xp, nn: sl.ExpandDims.Config(-1)),
    ZeroLengthCase(
        'Flatten',
        lambda sl, xp, nn: sl.Flatten.Config(),
        input_shape=(2, 8, 2, 4),
    ),
    ZeroLengthCase(
        'GatedLinearUnit', lambda sl, xp, nn: sl.GatedLinearUnit.Config()
    ),
    ZeroLengthCase(
        'GatedTanhUnit', lambda sl, xp, nn: sl.GatedTanhUnit.Config()
    ),
    ZeroLengthCase(
        'GatedUnit',
        lambda sl, xp, nn: sl.GatedUnit.Config(nn.relu, nn.gelu),
    ),
    ZeroLengthCase('Gelu', lambda sl, xp, nn: sl.Gelu.Config()),
    ZeroLengthCase('Identity', lambda sl, xp, nn: sl.Identity.Config()),
    ZeroLengthCase(
        'Lambda',
        lambda sl, xp, nn: sl.Lambda.Config(
            lambda x: x + 2.0,
            expected_input_spec=sl.ChannelSpec((8,), xp.float32),
        ),
    ),
    ZeroLengthCase('LeakyRelu', lambda sl, xp, nn: sl.LeakyRelu.Config()),
    ZeroLengthCase('Log', lambda sl, xp, nn: sl.Log.Config()),
    ZeroLengthCase('Logging', lambda sl, xp, nn: sl.Logging.Config('test')),
    ZeroLengthCase('MaskInvalid', lambda sl, xp, nn: sl.MaskInvalid.Config()),
    ZeroLengthCase(
        'OneHot',
        lambda sl, xp, nn: sl.OneHot.Config(10),
        input_shape=(2, 8),
        input_dtype=_i32,
    ),
    ZeroLengthCase('Relu', lambda sl, xp, nn: sl.Relu.Config()),
    ZeroLengthCase('Reshape', lambda sl, xp, nn: sl.Reshape.Config((2, 4))),
    ZeroLengthCase('Scale', lambda sl, xp, nn: sl.Scale.Config(2.5)),
    ZeroLengthCase('Sigmoid', lambda sl, xp, nn: sl.Sigmoid.Config()),
    ZeroLengthCase('Softmax', lambda sl, xp, nn: sl.Softmax.Config()),
    ZeroLengthCase('Softplus', lambda sl, xp, nn: sl.Softplus.Config()),
    ZeroLengthCase(
        'Squeeze',
        lambda sl, xp, nn: sl.Squeeze.Config(2),
        input_shape=(2, 8, 1, 4),
    ),
    ZeroLengthCase('Swish', lambda sl, xp, nn: sl.Swish.Config()),
    ZeroLengthCase('Tanh', lambda sl, xp, nn: sl.Tanh.Config()),
    ZeroLengthCase(
        'Transpose',
        lambda sl, xp, nn: sl.Transpose.Config((2, 3)),
        input_shape=(2, 8, 3, 4),
    ),
    ZeroLengthCase(
        'Upsample1D', lambda sl, xp, nn: sl.Upsample1D.Config(rate=2)
    ),
    ZeroLengthCase(
        'Upsample2D',
        lambda sl, xp, nn: sl.Upsample2D.Config(rate=(2, 2)),
        input_shape=(2, 8, 3, 4),
    ),
    # Dense layers:
    ZeroLengthCase('Dense', lambda sl, xp, nn: sl.Dense.Config(6)),
    ZeroLengthCase(
        'EinsumDense',
        lambda sl, xp, nn: sl.EinsumDense.Config(
            '...a,abc->...bc', (3, 2), bias_axes='c'
        ),
    ),
    # Normalization layers:
    ZeroLengthCase(
        'BatchNormalization', lambda sl, xp, nn: sl.BatchNormalization.Config()
    ),
    ZeroLengthCase(
        'GroupNormalization',
        lambda sl, xp, nn: sl.GroupNormalization.Config(
            num_groups=2, cumulative=False
        ),
    ),
    ZeroLengthCase(
        'GroupNormalization_cumulative',
        lambda sl, xp, nn: sl.GroupNormalization.Config(
            num_groups=2, cumulative=True
        ),
        test_empty_step=False,
    ),
    ZeroLengthCase('L2Normalize', lambda sl, xp, nn: sl.L2Normalize.Config()),
    ZeroLengthCase(
        'LayerNormalization', lambda sl, xp, nn: sl.LayerNormalization.Config()
    ),
    ZeroLengthCase(
        'RMSNormalization', lambda sl, xp, nn: sl.RMSNormalization.Config()
    ),
    # Position layers:
    ZeroLengthCase(
        'AddTimingSignal', lambda sl, xp, nn: sl.AddTimingSignal.Config()
    ),
    ZeroLengthCase(
        'ApplyRotaryPositionalEncoding',
        lambda sl, xp, nn: sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=10000.0
        ),
    ),
    # Convolution layers:
    ZeroLengthCase(
        'Conv1D_causal',
        lambda sl, xp, nn: sl.Conv1D.Config(
            6, kernel_size=3, strides=2, padding='causal'
        ),
    ),
    ZeroLengthCase(
        'Conv1D_valid',
        lambda sl, xp, nn: sl.Conv1D.Config(
            6, kernel_size=3, strides=2, padding='valid'
        ),
    ),
    ZeroLengthCase(
        'Conv1D_same',
        lambda sl, xp, nn: sl.Conv1D.Config(
            6, kernel_size=3, strides=2, padding='same'
        ),
    ),
    ZeroLengthCase(
        'DepthwiseConv1D',
        lambda sl, xp, nn: sl.DepthwiseConv1D.Config(
            kernel_size=3, strides=2, depth_multiplier=2, padding='causal'
        ),
    ),
    ZeroLengthCase(
        'Conv2D',
        lambda sl, xp, nn: sl.Conv2D.Config(
            6,
            kernel_size=(3, 2),
            strides=2,
            time_padding='causal',
            spatial_padding='same',
        ),
        input_shape=(2, 8, 4, 6),
    ),
    ZeroLengthCase(
        'Conv1DTranspose_causal',
        lambda sl, xp, nn: sl.Conv1DTranspose.Config(
            6, kernel_size=3, strides=2, padding='causal'
        ),
        test_empty_step=False,
    ),
    ZeroLengthCase(
        'Conv1DTranspose_valid',
        lambda sl, xp, nn: sl.Conv1DTranspose.Config(
            6, kernel_size=3, strides=2, padding='valid'
        ),
        test_empty_step=False,
    ),
    ZeroLengthCase(
        'Conv2DTranspose',
        lambda sl, xp, nn: sl.Conv2DTranspose.Config(
            6,
            kernel_size=(3, 2),
            strides=2,
            time_padding='causal',
            spatial_padding='same',
        ),
        input_shape=(2, 8, 4, 6),
        test_empty_step=False,
    ),
    # Pooling layers:
    ZeroLengthCase(
        'AveragePooling1D',
        lambda sl, xp, nn: sl.AveragePooling1D.Config(
            pool_size=3, strides=2, padding='causal'
        ),
    ),
    ZeroLengthCase(
        'AveragePooling1D_masked',
        lambda sl, xp, nn: sl.AveragePooling1D.Config(
            pool_size=3, strides=2, padding='causal', masked_average=True
        ),
    ),
    ZeroLengthCase(
        'MaxPooling1D',
        lambda sl, xp, nn: sl.MaxPooling1D.Config(
            pool_size=3, strides=2, padding='causal'
        ),
    ),
    ZeroLengthCase(
        'MinPooling1D',
        lambda sl, xp, nn: sl.MinPooling1D.Config(
            pool_size=3, strides=2, padding='causal'
        ),
    ),
    ZeroLengthCase(
        'AveragePooling2D',
        lambda sl, xp, nn: sl.AveragePooling2D.Config(
            pool_size=3,
            strides=2,
            time_padding='causal',
            spatial_padding='same',
        ),
        input_shape=(2, 8, 4, 6),
    ),
    ZeroLengthCase(
        'MaxPooling2D',
        lambda sl, xp, nn: sl.MaxPooling2D.Config(
            pool_size=3,
            strides=2,
            time_padding='causal',
            spatial_padding='same',
        ),
        input_shape=(2, 8, 4, 6),
    ),
    ZeroLengthCase(
        'MinPooling2D',
        lambda sl, xp, nn: sl.MinPooling2D.Config(
            pool_size=3,
            strides=2,
            time_padding='causal',
            spatial_padding='same',
        ),
        input_shape=(2, 8, 4, 6),
    ),
    # DSP layers:
    ZeroLengthCase('Delay', lambda sl, xp, nn: sl.Delay.Config(3)),
    ZeroLengthCase(
        'FFT',
        lambda sl, xp, nn: sl.FFT.Config(8),
        input_dtype=_c64,
    ),
    ZeroLengthCase(
        'Frame_causal',
        lambda sl, xp, nn: sl.Frame.Config(
            frame_length=4, frame_step=2, padding='causal'
        ),
    ),
    ZeroLengthCase(
        'Frame_valid',
        lambda sl, xp, nn: sl.Frame.Config(
            frame_length=4, frame_step=2, padding='valid'
        ),
    ),
    ZeroLengthCase(
        'IFFT',
        lambda sl, xp, nn: sl.IFFT.Config(frame_length=8),
        input_dtype=_c64,
    ),
    ZeroLengthCase(
        'IRFFT',
        lambda sl, xp, nn: sl.IRFFT.Config(8),
        input_shape=(2, 8, 5),
        input_dtype=_c64,
    ),
    ZeroLengthCase(
        'InverseSTFT',
        lambda sl, xp, nn: sl.InverseSTFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='causal',
        ),
        input_shape=(2, 8, 3),
        input_dtype=_c64,
    ),
    ZeroLengthCase(
        'InverseSTFT_valid',
        lambda sl, xp, nn: sl.InverseSTFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='valid',
        ),
        input_shape=(2, 8, 3),
        input_dtype=_c64,
    ),
    ZeroLengthCase(
        'InverseSTFT_semicausal_full',
        lambda sl, xp, nn: sl.InverseSTFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='semicausal_full',
        ),
        input_shape=(2, 8, 3),
        input_dtype=_c64,
    ),
    ZeroLengthCase(
        'LinearToMelSpectrogram',
        lambda sl, xp, nn: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=8000.0,
        ),
        input_shape=(2, 8, 5),
    ),
    ZeroLengthCase(
        'Lookahead',
        lambda sl, xp, nn: sl.Lookahead.Config(3),
        test_empty_step=False,
    ),
    ZeroLengthCase(
        'OverlapAdd',
        lambda sl, xp, nn: sl.OverlapAdd.Config(
            frame_length=4, frame_step=2, padding='causal'
        ),
        input_shape=(2, 8, 4),
    ),
    ZeroLengthCase(
        'OverlapAdd_valid',
        lambda sl, xp, nn: sl.OverlapAdd.Config(
            frame_length=4, frame_step=2, padding='valid'
        ),
        input_shape=(2, 8, 4),
    ),
    ZeroLengthCase(
        'OverlapAdd_semicausal_full',
        lambda sl, xp, nn: sl.OverlapAdd.Config(
            frame_length=4, frame_step=2, padding='semicausal_full'
        ),
        input_shape=(2, 8, 4),
    ),
    ZeroLengthCase('RFFT', lambda sl, xp, nn: sl.RFFT.Config(8)),
    ZeroLengthCase(
        'STFT',
        lambda sl, xp, nn: sl.STFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='causal',
            output_magnitude=True,
        ),
    ),
    ZeroLengthCase('Window', lambda sl, xp, nn: sl.Window.Config(axis=-1)),
    # Conditioning:
    ZeroLengthCase(
        'Conditioning',
        lambda sl, xp, nn: sl.Conditioning.Config(
            conditioning_name='cond',
            projection=sl.Conditioning.Projection.LINEAR,
            combination=sl.Conditioning.Combination.ADD,
        ),
        constants_spec={'cond': ((2, 8, 6), _f32)},
    ),
    # Attention layers:
    ZeroLengthCase(
        'DotProductAttention',
        lambda sl, xp, nn: sl.DotProductAttention.Config(
            source_name='source', num_heads=2, units_per_head=4
        ),
        constants_spec={'source': ((2, 6, 8), _f32)},
    ),
    ZeroLengthCase(
        'DotProductSelfAttention',
        lambda sl, xp, nn: sl.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
    ),
    ZeroLengthCase(
        'LocalDotProductSelfAttention',
        lambda sl, xp, nn: sl.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            block_size=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
    ),
    ZeroLengthCase(
        'StreamingDotProductAttention',
        lambda sl, xp, nn: sl.StreamingDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        constants_spec={'source': ((2, 8, 8), _f32)},
    ),
    ZeroLengthCase(
        'StreamingLocalDotProductAttention',
        lambda sl, xp, nn: sl.StreamingLocalDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            block_size=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        constants_spec={'source': ((2, 8, 8), _f32)},
    ),
    # Combinators:
    ZeroLengthCase(
        'Parallel',
        lambda sl, xp, nn: sl.Parallel.Config(
            layers=[sl.Dense.Config(6), sl.Dense.Config(6)],
            combination=sl.CombinationMode.ADD,
        ),
    ),
    ZeroLengthCase(
        'ParallelChannels',
        lambda sl, xp, nn: sl.ParallelChannels.Config(
            child_layer=sl.Dense.Config(4),
            num_groups=2,
            combination=sl.CombinationMode.CONCAT,
        ),
    ),
    ZeroLengthCase(
        'Repeat',
        lambda sl, xp, nn: sl.Repeat.Config(
            layer=sl.Dense.Config(8), num_repeats=2
        ),
    ),
    ZeroLengthCase(
        'Residual',
        lambda sl, xp, nn: sl.Residual.Config(
            [sl.LayerNormalization.Config(), sl.Dense.Config(8)]
        ),
    ),
    ZeroLengthCase(
        'Serial',
        lambda sl, xp, nn: sl.Serial.Config([
            sl.Conv1D.Config(8, kernel_size=3, padding='causal'),
            sl.LayerNormalization.Config(),
            sl.Dense.Config(6),
        ]),
    ),
)

SHARED_TRAINING_ZERO_LENGTH_CASES: tuple[ZeroLengthCase, ...] = (
    ZeroLengthCase(
        'BatchNormalization', lambda sl, xp, nn: sl.BatchNormalization.Config()
    ),
    ZeroLengthCase('Dropout', lambda sl, xp, nn: sl.Dropout.Config(rate=0.5)),
    ZeroLengthCase(
        'LayerNormalization', lambda sl, xp, nn: sl.LayerNormalization.Config()
    ),
    ZeroLengthCase(
        'RMSNormalization', lambda sl, xp, nn: sl.RMSNormalization.Config()
    ),
    ZeroLengthCase(
        'DotProductAttention',
        lambda sl, xp, nn: sl.DotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            attention_probabilities_dropout_rate=0.5,
        ),
        constants_spec={'source': ((2, 6, 8), _f32)},
    ),
    ZeroLengthCase(
        'DotProductSelfAttention',
        lambda sl, xp, nn: sl.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
            attention_probabilities_dropout_rate=0.5,
        ),
    ),
    ZeroLengthCase(
        'LocalDotProductSelfAttention',
        lambda sl, xp, nn: sl.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            block_size=4,
            max_past_horizon=4,
            max_future_horizon=0,
            attention_probabilities_dropout_rate=0.5,
        ),
    ),
    ZeroLengthCase(
        'StreamingDotProductAttention',
        lambda sl, xp, nn: sl.StreamingDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
            attention_probabilities_dropout_rate=0.5,
        ),
        constants_spec={'source': ((2, 8, 8), _f32)},
    ),
    ZeroLengthCase(
        'StreamingLocalDotProductAttention',
        lambda sl, xp, nn: sl.StreamingLocalDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            block_size=4,
            max_past_horizon=4,
            max_future_horizon=0,
            attention_probabilities_dropout_rate=0.5,
        ),
        constants_spec={'source': ((2, 8, 8), _f32)},
    ),
    ZeroLengthCase(
        'Residual',
        lambda sl, xp, nn: sl.Residual.Config(
            [sl.BatchNormalization.Config(), sl.Dropout.Config(rate=0.5)]
        ),
    ),
    ZeroLengthCase(
        'Serial',
        lambda sl, xp, nn: sl.Serial.Config([
            sl.LayerNormalization.Config(),
            sl.BatchNormalization.Config(),
            sl.Dropout.Config(rate=0.5),
        ]),
    ),
)


class ZeroLengthBehaviorTest(test_utils_spec.SequenceLayerTest):
  """Shared zero-length (mask-zero and time-zero) contract tests."""

  def _make_case_sequence(
      self,
      shape: tuple[int, ...],
      dtype: Any,
  ) -> Any:
    low_len = max(1, shape[1] // 2) if shape[1] > 0 else 0
    high_len = shape[1] + 1 if shape[1] > 0 else None
    return self.random_sequence(
        *shape,
        dtype=dtype,
        low_length=low_len,
        high_length=high_len,
    )

  def _stream_synced_constant_types(self) -> tuple[type[Any], ...]:
    """Returns layer types whose `constants` stream in sync with inputs."""
    return (
        self.sl.Conditioning,
        self.sl.StreamingDotProductAttention,
        self.sl.StreamingLocalDotProductAttention,
    )

  def _make_zero_mask(self, mask: Any) -> Any:
    """Returns an all-False boolean mask matching `mask`."""
    return self.xp.zeros(mask.shape, dtype=self.xp.bool_)

  @abc.abstractmethod
  def _as_numpy_array(self, value: Any) -> np.ndarray | None:
    """Returns `value` as a NumPy array if it is an array, else None.

    Backends may upcast dtypes that NumPy lacks (e.g. MLX bfloat16 to float32).
    """

  def _tree_children(self, tree: Any) -> dict[Any, Any] | None:
    """Returns children of `tree` by index, key, or field; None for leaves."""
    if isinstance(tree, self.sl.Sequence):
      return {'values': tree.values, 'mask': tree.mask}
    if isinstance(tree, (tuple, list)):
      return dict(enumerate(tree))
    if isinstance(tree, Mapping):
      return dict(tree)
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
      return {f.name: getattr(tree, f.name) for f in dataclasses.fields(tree)}
    return None

  def _array_leaves(self, tree: Any) -> Sequence[np.ndarray]:
    """Returns NumPy copies of the array leaves of `tree`, in order."""
    if (array := self._as_numpy_array(tree)) is not None:
      return [array]
    leaves: list[np.ndarray] = []
    for child in (self._tree_children(tree) or {}).values():
      leaves.extend(self._array_leaves(child))
    return leaves

  def _assert_values_all_finite(self, values: Any) -> None:
    """Asserts that inexact array leaves in `values` contain finite numbers."""
    for leaf in self._array_leaves(values):
      if np.issubdtype(leaf.dtype, np.inexact):
        self.assertTrue(np.all(np.isfinite(leaf)), f'Non-finite values: {leaf}')

  def _assert_state_no_nan(self, state: Any) -> None:
    """Asserts that inexact array leaves in `state` contain no NaNs."""
    for leaf in self._array_leaves(state):
      if np.issubdtype(leaf.dtype, np.inexact):
        self.assertFalse(np.any(np.isnan(leaf)), f'NaN values in state: {leaf}')

  def _assert_states_equal(self, actual: Any, expected: Any) -> None:
    """Asserts that `actual` and `expected` have equal types and leaves."""
    self.assertIs(type(actual), type(expected))
    actual_array = self._as_numpy_array(actual)
    if actual_array is not None:
      # _as_numpy_array may upcast, so compare the backend dtypes first.
      self.assertEqual(actual.dtype, expected.dtype)
      np.testing.assert_array_equal(
          actual_array, self._as_numpy_array(expected), strict=True
      )
      return
    actual_children = self._tree_children(actual)
    if actual_children is None:
      self.assertEqual(actual, expected)
      return
    expected_children = self._tree_children(expected)
    assert expected_children is not None
    self.assertEqual(actual_children.keys(), expected_children.keys())
    for key, child in actual_children.items():
      self._assert_states_equal(child, expected_children[key])

  def _backend_only_cases(self) -> tuple[ZeroLengthCase, ...]:
    """Returns cases for layers that only this backend implements."""
    return ()

  @abc.abstractmethod
  def _step_flushed_sequence(
      self,
      l: Any,
      x_empty: Any,
      x_flushed: Any,
      constants_empty: Mapping[str, Any],
      constants_flushed: Mapping[str, Any],
      *,
      stream_constants: bool,
  ) -> tuple[Any, Any]:
    """Steps `x_flushed` from initial state and returns `(y_step, s_final)`."""

  @abc.abstractmethod
  def _check_logical_zero_extra(
      self,
      l: Any,
      x_zero_lengths: Any,
      zero_mask: Any,
      constants_zero: Mapping[str, Any],
  ) -> None:
    """Backend hook for logical zero-length VJP checks."""

  @abc.abstractmethod
  def _check_physical_zero_extra(
      self,
      l: Any,
      x_empty: Any,
      constants_empty: Mapping[str, Any],
  ) -> None:
    """Backend hook for physical zero-length VJP checks."""

  @abc.abstractmethod
  def _run_training_zero_length_case(self, case: ZeroLengthCase) -> None:
    """Runs logical and physical zero-length checks with `training=True`."""

  def _run_zero_length_case(self, case: ZeroLengthCase) -> None:
    x_init = self._make_case_sequence(
        case.input_shape, case.input_dtype(self.xp)
    )
    constants: dict[str, Any] = {}
    if case.constants_spec is not None:
      for name, (c_shape, c_dtype_fn) in case.constants_spec.items():
        constants[name] = self._make_case_sequence(c_shape, c_dtype_fn(self.xp))

    config = case.make_config(self.sl, self.xp, self.nn)
    l = self.init_layer(config.make(), x_init, constants=constants)

    is_stream_synced_constants = isinstance(
        l, self._stream_synced_constant_types()
    )

    # 1. Logical zero-length sequence (time > 0, all timesteps masked invalid).
    if case.input_shape[1] > 0:
      zero_mask = self._make_zero_mask(x_init.mask)
      x_zero_lengths = self.sl.Sequence(x_init.values, zero_mask).mask_invalid()
      if is_stream_synced_constants:
        constants_zero = {
            k: (
                self.sl.Sequence(
                    v.values, self._make_zero_mask(v.mask)
                ).mask_invalid()
            )
            for k, v in constants.items()
        }
      else:
        constants_zero = constants

      y_zero_lengths = self.verify_contract(
          l,
          x_zero_lengths,
          training=False,
          constants=constants_zero,
          stream_constants=is_stream_synced_constants,
          pad_constants=is_stream_synced_constants,
          test_receptive_field=False,
          test_padding_invariance=case.test_padding_invariance,
          test_batching=case.test_batching,
          rtol=case.rtol,
          atol=case.atol,
      )
      self._assert_values_all_finite(y_zero_lengths.values)
      self._check_logical_zero_extra(
          l, x_zero_lengths, zero_mask, constants_zero
      )

      # Verify unmasked non-zero values at invalid timesteps produce identical
      # masked outputs.
      x_unmasked_zero = self.sl.Sequence(x_init.values, zero_mask)
      y_unmasked_zero = l.layer(
          x_unmasked_zero, training=False, constants=constants_zero
      ).mask_invalid()
      self.assertSequencesClose(
          y_zero_lengths, y_unmasked_zero, rtol=case.rtol, atol=case.atol
      )
    else:
      y_zero_lengths = None

    # 2. Physical zero-length sequence (time == 0).
    if case.test_physical_zero_length:
      x_empty = x_init[:, :0]
      constants_empty = (
          {k: v[:, :0] for k, v in constants.items()}
          if is_stream_synced_constants
          else constants
      )
      y_spec = l.get_output_spec(
          x_empty.channel_spec, constants=constants_empty
      )
      y_empty = l.layer(
          x_empty, training=False, constants=constants_empty
      ).mask_invalid()
      self.assertEqual(y_empty.shape[0], x_empty.shape[0])
      # Lookahead.layer() pads time by input_latency even when input time is 0.
      self.assertIn(y_empty.shape[1], (0, l.input_latency))
      self.assertEqual(y_empty.channel_shape, y_spec.shape)
      self.assertEqual(y_empty.dtype, y_spec.dtype)
      self.verify_masked(y_empty)
      self._assert_values_all_finite(y_empty.values)

      if y_zero_lengths is not None and case.test_padding_invariance:
        self.assertSequencesClose(
            y_empty, y_zero_lengths, rtol=case.rtol, atol=case.atol
        )

      self._check_physical_zero_extra(l, x_empty, constants_empty)

      if l.supports_step and case.test_empty_step:
        s0 = l.get_initial_state(
            x_empty.shape[0],
            x_empty.channel_spec,
            training=False,
            constants=constants_empty,
        )
        y_step_empty, s_step_empty = l.step(
            x_empty, s0, training=False, constants=constants_empty
        )
        y_step_empty = y_step_empty.mask_invalid()
        self.assertEqual(y_step_empty.shape[0], x_empty.shape[0])
        self.assertEqual(y_step_empty.shape[1], 0)
        self.assertEqual(y_step_empty.channel_shape, y_spec.shape)
        self.assertEqual(y_step_empty.dtype, y_spec.dtype)
        self.verify_masked(y_step_empty)
        self._assert_values_all_finite(y_step_empty.values)
        self._assert_states_equal(s_step_empty, s0)

      if l.supports_step:
        x_flushed = x_empty.pad_time(0, l.input_latency, valid=False)
        if is_stream_synced_constants:
          constants_flushed = {
              k: v.pad_time(0, l.input_latency, valid=False)
              for k, v in constants_empty.items()
          }
        else:
          constants_flushed = constants_empty
        y_step_dyn, s_final = self._step_flushed_sequence(
            l,
            x_empty,
            x_flushed,
            constants_empty,
            constants_flushed,
            stream_constants=is_stream_synced_constants,
        )
        y_step_dyn = y_step_dyn[:, l.output_latency :].mask_invalid()
        self.assertEqual(y_step_dyn.channel_shape, y_spec.shape)
        self.assertEqual(y_step_dyn.dtype, y_spec.dtype)
        self._assert_state_no_nan(s_final)
        if case.test_padding_invariance:
          self.assertSequencesClose(
              y_empty, y_step_dyn, rtol=case.rtol, atol=case.atol
          )

  def test_all_spec_layers_covered(self) -> None:
    covered = {
        type(case.make_config(self.sl, self.xp, self.nn))
        for case in SHARED_ZERO_LENGTH_CASES
    }
    pending = [
        cls
        for name in dir(specs.ModuleSpec)
        if isinstance(inspect.getattr_static(specs.ModuleSpec, name), property)
        and inspect.isclass(cls := getattr(self.sl, name, None))
    ]
    spec_configs: set[type[Any]] = set()
    seen: set[type[Any]] = set()
    while pending:
      cls = pending.pop()
      if cls in seen:
        continue
      seen.add(cls)
      if issubclass(
          cls, types_spec.SequenceLayerConfig
      ) and not inspect.isabstract(cls):
        spec_configs.add(cls)
      pending.extend(
          nested
          for nested in vars(cls).values()
          if inspect.isclass(nested)
          and nested.__qualname__.startswith(f'{cls.__qualname__}.')
      )
    self.assertNotEmpty(spec_configs)
    missing = spec_configs - covered
    self.assertEmpty(
        missing,
        'Missing shared zero-length unit tests for:'
        f' {sorted(c.__qualname__ for c in missing)}',
    )

  def test_all_backend_layers_covered(self) -> None:
    covered = {
        type(case.make_config(self.sl, self.xp, self.nn))
        for case in (*SHARED_ZERO_LENGTH_CASES, *self._backend_only_cases())
    }
    missing = set(self._public_config_classes()) - covered
    self.assertEmpty(
        missing,
        'Missing zero-length unit tests for:'
        f' {sorted(c.__qualname__ for c in missing)}',
    )

  def test_assert_states_equal_rejects_mismatches(self) -> None:
    x = self.xp.zeros((1, 2), dtype=self.xp.float32)
    x_bf16 = self.xp.zeros((1, 2), dtype=self.xp.bfloat16)
    mask = self.xp.zeros((1, 2), dtype=self.xp.bool_)
    self._assert_states_equal(
        (self.sl.Sequence(x, mask), x_bf16, {'step': 1}, None),
        (self.sl.Sequence(x, mask), x_bf16, {'step': 1}, None),
    )
    mismatches = {
        'empty_tuple_vs_none': ((), None),
        'tuple_vs_list': ((x,), [x]),
        'sequence_vs_masked_sequence': (
            (self.sl.Sequence(x, mask),),
            (self.sl.MaskedSequence(x, mask),),
        ),
        'mapping_keys': ({'a': x}, {'b': x}),
        'scalar': ({'step': 1}, {'step': 2}),
        'dtype': (x, x_bf16),
        'values': (x, self.xp.array([[0.0, 1.0]], dtype=self.xp.float32)),
    }
    for name, (actual, expected) in mismatches.items():
      with self.subTest(name), self.assertRaises(AssertionError):
        self._assert_states_equal(actual, expected)

  @parameterized.named_parameters(
      (case.name, case) for case in SHARED_ZERO_LENGTH_CASES
  )
  def test_zero_length_sequences(self, case: ZeroLengthCase) -> None:
    self._run_zero_length_case(case)

  def _check_zero_length_sources(
      self,
      config: types_spec.SequenceLayerConfig,
      source_shapes: Mapping[str, tuple[int, ...]],
      *,
      test_empty_source_time: bool = True,
  ) -> None:
    """Checks `config` on fully-masked (and optionally time-0) sources."""
    x = self.random_sequence(2, 5, 8, low_length=1, high_length=6)
    constants_init = {
        name: self.random_sequence(*shape, dtype=self.xp.float32)
        for name, shape in source_shapes.items()
    }
    l = self.init_layer(config.make(), x, constants=constants_init)

    constants_zero_mask = {
        k: (
            self.sl.Sequence(
                v.values, self._make_zero_mask(v.mask)
            ).mask_invalid()
        )
        for k, v in constants_init.items()
    }
    y_zero_src = self.verify_contract(
        l,
        x,
        training=False,
        constants=constants_zero_mask,
        test_receptive_field=False,
    )
    self._assert_values_all_finite(y_zero_src.values)

    if test_empty_source_time:
      constants_empty_src = {k: v[:, :0] for k, v in constants_init.items()}
      y_empty_src = l.layer(
          x, training=False, constants=constants_empty_src
      ).mask_invalid()
      self._assert_values_all_finite(y_empty_src.values)
      self.assertSequencesClose(y_empty_src, y_zero_src)

  def test_zero_length_dot_product_attention_source(self) -> None:
    self._check_zero_length_sources(
        self.sl.DotProductAttention.Config(
            source_name='src', num_heads=2, units_per_head=4
        ),
        {'src': (2, 6, 8)},
    )

  @parameterized.named_parameters(
      (case.name, case) for case in SHARED_TRAINING_ZERO_LENGTH_CASES
  )
  def test_zero_length_training_mode_layers(self, case: ZeroLengthCase) -> None:
    self._run_training_zero_length_case(case)
