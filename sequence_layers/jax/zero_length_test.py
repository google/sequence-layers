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
"""Zero-length sequence unit tests across all JAX SequenceLayers."""

import dataclasses
from typing import Any

from absl.testing import parameterized
import flax.linen as nn
import jax
from jax.experimental import mesh_utils
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils


@dataclasses.dataclass(frozen=True)
class _ZeroLengthCase:
  """Test specification for a layer config on zero-length sequences."""

  name: str
  config: sl.SequenceLayerConfig
  input_spec: sl.ShapeDType = sl.ShapeDType((2, 8, 8), jnp.float32)
  constants_spec: dict[str, sl.ShapeDType] | None = None
  use_mesh: bool = False
  test_physical_zero_length: bool = True
  test_empty_step: bool = True
  test_padding_invariance: bool = True
  test_batching: bool = True
  rtol: float = 1e-5
  atol: float = 1e-5


def _make_all_layer_cases() -> tuple[_ZeroLengthCase, ...]:
  """Returns test cases covering every public JAX SequenceLayerConfig."""
  shared_embedding = sl.Embedding.Config(
      num_embeddings=10, dimension=8, name='shared_embedding'
  ).make()

  return (
      # Simple / pointwise / structural layers:
      _ZeroLengthCase('Abs', sl.Abs.Config()),
      _ZeroLengthCase('Add', sl.Add.Config(5.0)),
      _ZeroLengthCase(
          'AddNoise',
          sl.AddNoise.Config(
              sampler=sl.NormalSampler(mean=0.0, stddev=1.0),
              training_only=True,
          ),
      ),
      _ZeroLengthCase('Affine', sl.Affine.Config()),
      _ZeroLengthCase(
          'ApplySharding',
          sl.ApplySharding.Config((None, 'data', 'model')),
          use_mesh=True,
      ),
      _ZeroLengthCase('Argmax', sl.Argmax.Config()),
      _ZeroLengthCase('Cast', sl.Cast.Config(jnp.int32)),
      _ZeroLengthCase('CheckpointName', sl.CheckpointName.Config('test')),
      _ZeroLengthCase('Downsample1D', sl.Downsample1D.Config(rate=4)),
      _ZeroLengthCase('Dropout', sl.Dropout.Config(rate=0.5)),
      _ZeroLengthCase(
          'EinopsRearrange',
          sl.EinopsRearrange.Config('(c d) -> c d', {'c': 2}),
      ),
      _ZeroLengthCase('Elu', sl.Elu.Config()),
      _ZeroLengthCase(
          'Embedding',
          sl.Embedding.Config(num_embeddings=10, dimension=8),
          input_spec=sl.ShapeDType((2, 8), jnp.int32),
      ),
      _ZeroLengthCase(
          'EmbeddingTranspose',
          sl.EmbeddingTranspose.Config(embedding=shared_embedding),
      ),
      _ZeroLengthCase('Emit', sl.Emit.Config()),
      _ZeroLengthCase('Exp', sl.Exp.Config()),
      _ZeroLengthCase('ExpandDims', sl.ExpandDims.Config(-1)),
      _ZeroLengthCase(
          'Flatten',
          sl.Flatten.Config(),
          input_spec=sl.ShapeDType((2, 8, 2, 4), jnp.float32),
      ),
      _ZeroLengthCase('GatedLinearUnit', sl.GatedLinearUnit.Config()),
      _ZeroLengthCase('GatedTanhUnit', sl.GatedTanhUnit.Config()),
      _ZeroLengthCase(
          'GatedUnit', sl.GatedUnit.Config(jax.nn.relu, jax.nn.gelu)
      ),
      _ZeroLengthCase('Gelu', sl.Gelu.Config()),
      _ZeroLengthCase(
          'GlobalEinopsRearrange',
          sl.GlobalEinopsRearrange.Config('(t k) c -> t (k c)', {'k': 2}),
          test_padding_invariance=False,
      ),
      _ZeroLengthCase(
          'GlobalReshape',
          sl.GlobalReshape.Config((4, 16)),
          test_physical_zero_length=False,
          test_padding_invariance=False,
      ),
      _ZeroLengthCase(
          'GlobalReshape_empty_time',
          sl.GlobalReshape.Config((0, 16)),
          input_spec=sl.ShapeDType((2, 0, 8), jnp.float32),
      ),
      _ZeroLengthCase('GradientClipping', sl.GradientClipping.Config(1.0)),
      _ZeroLengthCase('Identity', sl.Identity.Config()),
      _ZeroLengthCase('Lambda', sl.Lambda.Config(lambda x: x + 2.0)),
      _ZeroLengthCase('LeakyRelu', sl.LeakyRelu.Config()),
      _ZeroLengthCase('Log', sl.Log.Config()),
      _ZeroLengthCase('Logging', sl.Logging.Config('test')),
      _ZeroLengthCase('MaskInvalid', sl.MaskInvalid.Config()),
      _ZeroLengthCase('Max', sl.Max.Config()),
      _ZeroLengthCase('Maximum', sl.Maximum.Config(1.0)),
      _ZeroLengthCase('Mean', sl.Mean.Config()),
      _ZeroLengthCase('Min', sl.Min.Config()),
      _ZeroLengthCase('Minimum', sl.Minimum.Config(-1.0)),
      _ZeroLengthCase('Mod', sl.Mod.Config(5.0)),
      _ZeroLengthCase(
          'MoveAxis',
          sl.MoveAxis.Config(2, 3),
          input_spec=sl.ShapeDType((2, 8, 3, 4), jnp.float32),
      ),
      _ZeroLengthCase('NamedEmit', sl.NamedEmit.Config('tap')),
      _ZeroLengthCase(
          'OneHot',
          sl.OneHot.Config(10),
          input_spec=sl.ShapeDType((2, 8), jnp.int32),
      ),
      _ZeroLengthCase('OptimizationBarrier', sl.OptimizationBarrier.Config()),
      _ZeroLengthCase('PRelu', sl.PRelu.Config()),
      _ZeroLengthCase('Power', sl.Power.Config(2)),
      _ZeroLengthCase('Relu', sl.Relu.Config()),
      _ZeroLengthCase('Reshape', sl.Reshape.Config((2, 4))),
      _ZeroLengthCase('Scale', sl.Scale.Config(2.5)),
      _ZeroLengthCase('Sigmoid', sl.Sigmoid.Config()),
      _ZeroLengthCase('Slice', sl.Slice.Config(slices=(4,))),
      _ZeroLengthCase('Snake', sl.Snake.Config(separate_beta=True)),
      _ZeroLengthCase('Softmax', sl.Softmax.Config()),
      _ZeroLengthCase('Softplus', sl.Softplus.Config()),
      _ZeroLengthCase(
          'Squeeze',
          sl.Squeeze.Config(2),
          input_spec=sl.ShapeDType((2, 8, 1, 4), jnp.float32),
      ),
      _ZeroLengthCase('StopGradient', sl.StopGradient.Config()),
      _ZeroLengthCase('Sum', sl.Sum.Config()),
      _ZeroLengthCase(
          'SwapAxes',
          sl.SwapAxes.Config(2, 3),
          input_spec=sl.ShapeDType((2, 8, 3, 4), jnp.float32),
      ),
      _ZeroLengthCase('Swish', sl.Swish.Config()),
      _ZeroLengthCase('Tanh', sl.Tanh.Config()),
      _ZeroLengthCase(
          'Transpose',
          sl.Transpose.Config((2, 3)),
          input_spec=sl.ShapeDType((2, 8, 3, 4), jnp.float32),
      ),
      _ZeroLengthCase('Upsample1D', sl.Upsample1D.Config(rate=2)),
      _ZeroLengthCase(
          'Upsample2D',
          sl.Upsample2D.Config(rate=(2, 2)),
          input_spec=sl.ShapeDType((2, 8, 3, 4), jnp.float32),
      ),
      # Dense layers:
      _ZeroLengthCase('Dense', sl.Dense.Config(6)),
      _ZeroLengthCase('DenseShaped', sl.DenseShaped.Config((3, 2))),
      _ZeroLengthCase(
          'EinsumDense',
          sl.EinsumDense.Config('...a,abc->...bc', (3, 2), bias_axes='c'),
      ),
      # Normalization layers:
      _ZeroLengthCase('BatchNormalization', sl.BatchNormalization.Config()),
      _ZeroLengthCase(
          'GroupNormalization',
          sl.GroupNormalization.Config(num_groups=2, cumulative=False),
      ),
      _ZeroLengthCase(
          'GroupNormalization_cumulative',
          sl.GroupNormalization.Config(num_groups=2, cumulative=True),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'InstanceNormalization',
          sl.InstanceNormalization.Config(cumulative=False),
      ),
      _ZeroLengthCase(
          'InstanceNormalization_cumulative',
          sl.InstanceNormalization.Config(cumulative=True),
          test_empty_step=False,
      ),
      _ZeroLengthCase('L2Normalize', sl.L2Normalize.Config()),
      _ZeroLengthCase('LayerNormalization', sl.LayerNormalization.Config()),
      _ZeroLengthCase('RMSNormalization', sl.RMSNormalization.Config()),
      # Position layers:
      _ZeroLengthCase(
          'AddPositionEmbedding',
          sl.AddPositionEmbedding.Config(max_positions=16, mode='clip'),
      ),
      _ZeroLengthCase('AddTimingSignal', sl.AddTimingSignal.Config()),
      _ZeroLengthCase(
          'ApplyRotaryPositionalEncoding',
          sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=10000.0),
      ),
      _ZeroLengthCase(
          'ConcatPositionEmbedding',
          sl.ConcatPositionEmbedding.Config(
              max_positions=16, channels=4, mode='clip'
          ),
      ),
      _ZeroLengthCase('ConcatTimingSignal', sl.ConcatTimingSignal.Config()),
      _ZeroLengthCase(
          'ProvidePositions',
          sl.ProvidePositions.Config(
              sl.ApplyRotaryPositionalEncoding.Config(
                  max_wavelength=10000.0,
                  only_advance_position_for_valid_timesteps=False,
                  positions_name='positions',
              ),
              positions_name='positions',
          ),
      ),
      # Recurrent layers:
      _ZeroLengthCase(
          'CumulativeAverageAcrossTime',
          sl.CumulativeAverageAcrossTime.Config(),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'CumulativeSumAcrossTime',
          sl.CumulativeSumAcrossTime.Config(),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'GRU',
          sl.GRU.Config(6),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'GRU_reset_before',
          sl.GRU.Config(6, reset_after=False),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'LSTM',
          sl.LSTM.Config(6),
          test_empty_step=False,
      ),
      _ZeroLengthCase('RGLRU', sl.RGLRU.Config(units=8, num_heads=2)),
      # Convolution layers:
      _ZeroLengthCase(
          'Conv1D_causal',
          sl.Conv1D.Config(6, kernel_size=3, strides=2, padding='causal'),
      ),
      _ZeroLengthCase(
          'Conv1D_valid',
          sl.Conv1D.Config(6, kernel_size=3, strides=2, padding='valid'),
      ),
      _ZeroLengthCase(
          'Conv1D_same',
          sl.Conv1D.Config(6, kernel_size=3, strides=2, padding='same'),
      ),
      _ZeroLengthCase(
          'DepthwiseConv1D',
          sl.DepthwiseConv1D.Config(
              kernel_size=3, strides=2, depth_multiplier=2, padding='causal'
          ),
      ),
      _ZeroLengthCase(
          'DynamicDepthwiseConv1D_kernel_name',
          sl.DynamicDepthwiseConv1D.Config(
              kernel_size=3,
              strides=1,
              padding='causal',
              kernel_name='kernel',
          ),
          constants_spec={'kernel': sl.ShapeDType((2, 8, 3, 4), jnp.float32)},
      ),
      _ZeroLengthCase(
          'DynamicDepthwiseConv1D_kernel_layer',
          sl.DynamicDepthwiseConv1D.Config(
              kernel_size=3,
              strides=1,
              padding='causal',
              kernel_layer=sl.Serial.Config([
                  sl.Dense.Config(3 * 4),
                  sl.Reshape.Config((3, 4)),
                  sl.Softmax.Config(axis=-2),
              ]),
          ),
      ),
      _ZeroLengthCase(
          'SeparableConv1D',
          sl.SeparableConv1D.Config(
              filters=6, kernel_size=3, strides=2, padding='causal'
          ),
      ),
      _ZeroLengthCase(
          'Conv2D',
          sl.Conv2D.Config(
              6,
              kernel_size=(3, 2),
              strides=2,
              time_padding='causal',
              spatial_padding='same',
          ),
          input_spec=sl.ShapeDType((2, 8, 4, 6), jnp.float32),
      ),
      _ZeroLengthCase(
          'Conv3D',
          sl.Conv3D.Config(
              4,
              kernel_size=(3, 2, 2),
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      _ZeroLengthCase(
          'Conv1DTranspose_causal',
          sl.Conv1DTranspose.Config(
              6, kernel_size=3, strides=2, padding='causal'
          ),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'Conv1DTranspose_valid',
          sl.Conv1DTranspose.Config(
              6, kernel_size=3, strides=2, padding='valid'
          ),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'Conv2DTranspose',
          sl.Conv2DTranspose.Config(
              6,
              kernel_size=(3, 2),
              strides=2,
              time_padding='causal',
              spatial_padding='same',
          ),
          input_spec=sl.ShapeDType((2, 8, 4, 6), jnp.float32),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'SincFilter1D_causal',
          sl.SincFilter1D.Config(kernel_size=3, strides=2, padding='causal'),
      ),
      _ZeroLengthCase(
          'SincFilter1D_valid',
          sl.SincFilter1D.Config(kernel_size=3, strides=2, padding='valid'),
      ),
      _ZeroLengthCase(
          'SincFilter1D_same',
          sl.SincFilter1D.Config(kernel_size=3, strides=2, padding='same'),
      ),
      _ZeroLengthCase(
          'SincFilter1DTranspose_causal',
          sl.SincFilter1DTranspose.Config(
              kernel_size=3, strides=2, padding='causal'
          ),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'SincFilter1DTranspose_valid',
          sl.SincFilter1DTranspose.Config(
              kernel_size=3, strides=2, padding='valid'
          ),
      ),
      # Pooling layers:
      _ZeroLengthCase(
          'AveragePooling1D',
          sl.AveragePooling1D.Config(pool_size=3, strides=2, padding='causal'),
      ),
      _ZeroLengthCase(
          'AveragePooling1D_masked',
          sl.AveragePooling1D.Config(
              pool_size=3, strides=2, padding='causal', masked_average=True
          ),
      ),
      _ZeroLengthCase(
          'MaxPooling1D',
          sl.MaxPooling1D.Config(pool_size=3, strides=2, padding='causal'),
      ),
      _ZeroLengthCase(
          'MinPooling1D',
          sl.MinPooling1D.Config(pool_size=3, strides=2, padding='causal'),
      ),
      _ZeroLengthCase(
          'AveragePooling2D',
          sl.AveragePooling2D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding='same',
          ),
          input_spec=sl.ShapeDType((2, 8, 4, 6), jnp.float32),
      ),
      _ZeroLengthCase(
          'MaxPooling2D',
          sl.MaxPooling2D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding='same',
          ),
          input_spec=sl.ShapeDType((2, 8, 4, 6), jnp.float32),
      ),
      _ZeroLengthCase(
          'MinPooling2D',
          sl.MinPooling2D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding='same',
          ),
          input_spec=sl.ShapeDType((2, 8, 4, 6), jnp.float32),
      ),
      _ZeroLengthCase(
          'AveragePooling3D',
          sl.AveragePooling3D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      _ZeroLengthCase(
          'MaxPooling3D',
          sl.MaxPooling3D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      _ZeroLengthCase(
          'MinPooling3D',
          sl.MinPooling3D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      # DSP layers:
      _ZeroLengthCase('DFT', sl.DFT.Config(8)),
      _ZeroLengthCase('DFT_magnitude', sl.DFT.Config(8, output_magnitude=True)),
      _ZeroLengthCase('Delay', sl.Delay.Config(3)),
      _ZeroLengthCase(
          'FFT',
          sl.FFT.Config(8),
          input_spec=sl.ShapeDType((2, 8, 8), jnp.complex64),
      ),
      _ZeroLengthCase(
          'Frame_causal',
          sl.Frame.Config(frame_length=4, frame_step=2, padding='causal'),
      ),
      _ZeroLengthCase(
          'Frame_valid',
          sl.Frame.Config(frame_length=4, frame_step=2, padding='valid'),
      ),
      _ZeroLengthCase(
          'IFFT',
          sl.IFFT.Config(frame_length=8),
          input_spec=sl.ShapeDType((2, 8, 8), jnp.complex64),
      ),
      _ZeroLengthCase(
          'IRFFT',
          sl.IRFFT.Config(8),
          input_spec=sl.ShapeDType((2, 8, 5), jnp.complex64),
      ),
      _ZeroLengthCase(
          'InverseSTFT',
          sl.InverseSTFT.Config(
              frame_length=4,
              frame_step=2,
              fft_length=4,
              time_padding='causal',
          ),
          input_spec=sl.ShapeDType((2, 8, 3), jnp.complex64),
      ),
      _ZeroLengthCase(
          'InverseSTFT_valid',
          sl.InverseSTFT.Config(
              frame_length=4,
              frame_step=2,
              fft_length=4,
              time_padding='valid',
          ),
          input_spec=sl.ShapeDType((2, 8, 3), jnp.complex64),
      ),
      _ZeroLengthCase(
          'InverseSTFT_semicausal_full',
          sl.InverseSTFT.Config(
              frame_length=4,
              frame_step=2,
              fft_length=4,
              time_padding='semicausal_full',
          ),
          input_spec=sl.ShapeDType((2, 8, 3), jnp.complex64),
      ),
      _ZeroLengthCase(
          'LinearToMelSpectrogram',
          sl.LinearToMelSpectrogram.Config(
              num_mel_bins=4,
              sample_rate=16000.0,
              lower_edge_hertz=0.0,
              upper_edge_hertz=8000.0,
          ),
          input_spec=sl.ShapeDType((2, 8, 5), jnp.float32),
      ),
      _ZeroLengthCase(
          'Lookahead',
          sl.Lookahead.Config(3),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'OverlapAdd',
          sl.OverlapAdd.Config(frame_length=4, frame_step=2, padding='causal'),
          input_spec=sl.ShapeDType((2, 8, 4), jnp.float32),
      ),
      _ZeroLengthCase(
          'OverlapAdd_valid',
          sl.OverlapAdd.Config(frame_length=4, frame_step=2, padding='valid'),
          input_spec=sl.ShapeDType((2, 8, 4), jnp.float32),
      ),
      _ZeroLengthCase(
          'OverlapAdd_semicausal_full',
          sl.OverlapAdd.Config(
              frame_length=4, frame_step=2, padding='semicausal_full'
          ),
          input_spec=sl.ShapeDType((2, 8, 4), jnp.float32),
      ),
      _ZeroLengthCase('RDFT', sl.RDFT.Config(8)),
      _ZeroLengthCase(
          'RDFT_magnitude', sl.RDFT.Config(8, output_magnitude=True)
      ),
      _ZeroLengthCase('RFFT', sl.RFFT.Config(8)),
      _ZeroLengthCase(
          'STFT',
          sl.STFT.Config(
              frame_length=4,
              frame_step=2,
              fft_length=4,
              time_padding='causal',
              output_magnitude=True,
          ),
      ),
      _ZeroLengthCase('Window', sl.Window.Config(axis=-1)),
      # Conditioning:
      _ZeroLengthCase(
          'Conditioning',
          sl.Conditioning.Config(
              conditioning_name='cond',
              projection=sl.Conditioning.Projection.LINEAR,
              combination=sl.Conditioning.Combination.ADD,
          ),
          constants_spec={'cond': sl.ShapeDType((2, 8, 6), jnp.float32)},
      ),
      _ZeroLengthCase(
          'NoiseConditioning',
          sl.NoiseConditioning.Config(
              noise_channel_shape=(6,),
              noise_sampler=sl.NormalSampler(mean=0.5, stddev=0.0),
              projection=sl.NoiseConditioning.Projection.LINEAR,
              combination=sl.NoiseConditioning.Combination.ADD,
          ),
      ),
      _ZeroLengthCase(
          'SequenceConditioning',
          sl.SequenceConditioning.Config(
              conditioning_name='cond',
              num_steps=16,
              projection=sl.SequenceConditioning.Projection.LINEAR,
              combination=sl.SequenceConditioning.Combination.ADD,
          ),
          constants_spec={'cond': sl.ShapeDType((2, 8, 6), jnp.float32)},
      ),
      # Time-varying layers:
      _ZeroLengthCase(
          'MaskedDense', sl.MaskedDense.Config(features=6, num_steps=16)
      ),
      _ZeroLengthCase(
          'MaskedDenseV2', sl.MaskedDenseV2.Config(features=6, num_steps=16)
      ),
      _ZeroLengthCase('SequenceAffine', sl.SequenceAffine.Config(num_steps=16)),
      _ZeroLengthCase(
          'SequenceDense', sl.SequenceDense.Config(features=6, num_steps=16)
      ),
      _ZeroLengthCase(
          'SequenceEmbedding',
          sl.SequenceEmbedding.Config(
              dimension=6, num_embeddings_per_step=10, num_steps=16
          ),
          input_spec=sl.ShapeDType((2, 8), jnp.int32),
      ),
      # Attention layers:
      _ZeroLengthCase(
          'BlockwiseDotProductSelfAttention',
          sl.BlockwiseDotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              block_size=4,
              max_past_horizon_blocks=2,
              max_future_horizon_blocks=0,
          ),
      ),
      _ZeroLengthCase(
          'DotProductAttention',
          sl.DotProductAttention.Config(
              source_name='source', num_heads=2, units_per_head=4
          ),
          constants_spec={'source': sl.ShapeDType((2, 6, 8), jnp.float32)},
      ),
      _ZeroLengthCase(
          'DotProductSelfAttention',
          sl.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      _ZeroLengthCase(
          'DotProductSelfAttentionV2',
          sl.DotProductSelfAttentionV2.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      _ZeroLengthCase(
          'GmmAttention',
          sl.GmmAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              num_components=3,
              monotonic=True,
          ),
          constants_spec={'source': sl.ShapeDType((2, 6, 8), jnp.float32)},
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'LocalDotProductSelfAttention',
          sl.LocalDotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              block_size=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      _ZeroLengthCase(
          'MultiSourceDotProductAttention',
          sl.MultiSourceDotProductAttention.Config(
              source_names=('source_a', 'source_b'),
              num_heads=2,
              units_per_head=4,
          ),
          constants_spec={
              'source_a': sl.ShapeDType((2, 6, 8), jnp.float32),
              'source_b': sl.ShapeDType((2, 5, 8), jnp.float32),
          },
      ),
      _ZeroLengthCase(
          'StreamingDotProductAttention',
          sl.StreamingDotProductAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
          constants_spec={'source': sl.ShapeDType((2, 8, 8), jnp.float32)},
      ),
      _ZeroLengthCase(
          'StreamingLocalDotProductAttention',
          sl.StreamingLocalDotProductAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              block_size=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
          constants_spec={'source': sl.ShapeDType((2, 8, 8), jnp.float32)},
      ),
      # Combinators:
      _ZeroLengthCase(
          'Bidirectional',
          sl.Bidirectional.Config(
              forward=sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
              backward=sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
              combination=utils.CombinationMode.CONCAT,
          ),
      ),
      _ZeroLengthCase(
          'Blockwise',
          sl.Blockwise.Config(
              child_layer=sl.LSTM.Config(8),
              block_size=2,
          ),
          test_empty_step=False,
      ),
      _ZeroLengthCase(
          'CheckpointGradient',
          sl.CheckpointGradient.Config(layer=sl.Dense.Config(6)),
      ),
      _ZeroLengthCase(
          'DenseMixtureOfExperts',
          sl.DenseMixtureOfExperts.Config(
              layers=[sl.Dense.Config(6), sl.Dense.Config(6)],
              router=sl.Dense.Config(2),
          ),
      ),
      _ZeroLengthCase(
          'HyperConnection',
          sl.HyperConnection.Config(
              layers=[sl.Dense.Config(2)],
          ),
      ),
      _ZeroLengthCase(
          'HyperConnection_hc',
          sl.HyperConnection.Config(
              layers=[sl.Dense.Config(2)],
              use_sinkhorn=False,
          ),
      ),
      _ZeroLengthCase(
          'MixtureOfExperts',
          sl.MixtureOfExperts.Config(
              expert=sl.Dense.Config(6),
              num_experts=3,
              top_k=2,
              router=sl.Dense.Config(3),
          ),
      ),
      _ZeroLengthCase(
          'MixtureOfExperts_capacity',
          sl.MixtureOfExperts.Config(
              expert=sl.Dense.Config(6),
              num_experts=3,
              top_k=2,
              router=sl.Dense.Config(3),
              capacity_factor=1.25,
          ),
      ),
      _ZeroLengthCase(
          'MixtureOfExpertsMLP',
          sl.MixtureOfExpertsMLP.Config(
              num_experts=3,
              hidden_features=12,
              top_k=2,
              router=sl.Dense.Config(3),
              features=6,
          ),
      ),
      _ZeroLengthCase(
          'MixtureOfExpertsMLP_ragged_all_to_all',
          sl.MixtureOfExpertsMLP.Config(
              num_experts=4,
              hidden_features=12,
              top_k=2,
              router=sl.Dense.Config(4),
              features=6,
              parallelism_strategy='ragged_all_to_all',
          ),
      ),
      _ZeroLengthCase(
          'MixtureOfExpertsMLP_ep_capacity',
          sl.MixtureOfExpertsMLP.Config(
              num_experts=4,
              hidden_features=12,
              top_k=2,
              router=sl.Dense.Config(4),
              features=6,
              parallelism_strategy='ragged_all_to_all',
              ep_capacity_factor=1.25,
          ),
      ),
      _ZeroLengthCase(
          'Parallel',
          sl.Parallel.Config(
              layers=[sl.Dense.Config(6), sl.Dense.Config(6)],
              combination=utils.CombinationMode.ADD,
          ),
      ),
      _ZeroLengthCase(
          'ParallelChannels',
          sl.ParallelChannels.Config(
              child_layer=sl.Dense.Config(4),
              num_groups=2,
              combination=utils.CombinationMode.CONCAT,
          ),
      ),
      _ZeroLengthCase(
          'Repeat',
          sl.Repeat.Config(layer=sl.Dense.Config(8), num_repeats=2),
      ),
      _ZeroLengthCase(
          'Residual',
          sl.Residual.Config(
              [sl.LayerNormalization.Config(), sl.Dense.Config(8)]
          ),
      ),
      _ZeroLengthCase(
          'Serial',
          sl.Serial.Config([
              sl.Conv1D.Config(8, kernel_size=3, padding='causal'),
              sl.LayerNormalization.Config(),
              sl.Dense.Config(6),
          ]),
      ),
      _ZeroLengthCase(
          'Skip',
          sl.Skip.Config([
              sl.LayerNormalization.Config(),
              sl.Dense.Config(6),
          ]),
      ),
  )


_ALL_LAYER_CASES = _make_all_layer_cases()


def _assert_tree_all_finite(testcase: test_utils.SequenceLayerTest, tree: Any):
  for leaf in jax.tree.leaves(tree):
    if isinstance(leaf, (jax.Array, np.ndarray)) and jnp.issubdtype(
        leaf.dtype, jnp.inexact
    ):
      testcase.assertTrue(
          bool(jnp.all(jnp.isfinite(leaf))),
          f'Non-finite values found: {leaf}',
      )


def _assert_tree_no_nan(testcase: test_utils.SequenceLayerTest, tree: Any):
  for leaf in jax.tree.leaves(tree):
    if isinstance(leaf, (jax.Array, np.ndarray)) and jnp.issubdtype(
        leaf.dtype, jnp.inexact
    ):
      testcase.assertFalse(
          bool(jnp.any(jnp.isnan(leaf))),
          f'NaN values found: {leaf}',
      )


class ZeroLengthSequenceTest(test_utils.SequenceLayerTest):
  """Tests all JAX layers with zero-length (mask-zero and time-zero) inputs."""

  def test_all_layers_covered(self):
    covered = {type(case.config) for case in _ALL_LAYER_CASES}
    all_configs = set(self._public_config_classes())
    missing = all_configs - covered
    self.assertEmpty(
        missing,
        'Missing zero-length unit tests for:'
        f' {[c.__qualname__ for c in missing]}',
    )

  @parameterized.named_parameters(
      (case.name, case) for case in _ALL_LAYER_CASES
  )
  def test_zero_length_sequences(self, case: _ZeroLengthCase):
    replicated_sharding = None
    if case.use_mesh:
      mesh = jax.sharding.Mesh(
          mesh_utils.create_device_mesh(
              (1, 1, 1, 1), devices=jax.local_devices()
          ),
          ('replica', 'data', 'seq', 'model'),
      )
      replicated_sharding = jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec()
      )
      self.enter_context(sharding_lib.use_mesh(mesh))

    def make_seq(spec: sl.ShapeDType) -> sl.Sequence:
      low_len = max(1, spec.shape[1] // 2) if spec.shape[1] > 0 else 0
      high_len = spec.shape[1] + 1 if spec.shape[1] > 0 else None
      seq = test_utils.random_sequence(
          *spec.shape,
          dtype=spec.dtype,
          low_length=low_len,
          high_length=high_len,
      )
      if replicated_sharding is not None:
        seq = jax.tree.map(
            lambda a: jax.device_put(a, replicated_sharding), seq
        )
      return seq

    x_init = make_seq(case.input_spec)
    constants = jax.tree.map(make_seq, case.constants_spec or {})

    key = jax.random.PRNGKey(1234)
    l = self.init_and_bind_layer(
        key, case.config.make(), x_init, constants=constants
    )

    is_stream_synced_constants = isinstance(
        l,
        (
            sl.Conditioning,
            sl.DynamicDepthwiseConv1D,
            sl.SequenceConditioning,
            sl.StreamingDotProductAttention,
            sl.StreamingLocalDotProductAttention,
        ),
    )

    # 1. Logical zero-length sequence (time > 0, all timesteps masked invalid).
    if case.input_spec.shape[1] > 0:
      zero_mask = jnp.zeros_like(x_init.mask)
      x_zero_lengths = sl.Sequence(x_init.values, zero_mask).mask_invalid()
      if is_stream_synced_constants:
        constants_zero = {
            k: sl.Sequence(v.values, jnp.zeros_like(v.mask)).mask_invalid()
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
      _assert_tree_all_finite(self, y_zero_lengths.values)

      # Verify raw (unmasked) VJP gradients are also finite (no NaNs from 0/0).
      if jnp.issubdtype(x_zero_lengths.dtype, jnp.inexact):
        x_vjp = (
            sl.Sequence(jnp.ones_like(x_zero_lengths.values), zero_mask)
            if isinstance(l, sl.Log)
            else x_zero_lengths
        )

        def forward_fn(mdl: sl.SequenceLayer, seq: sl.Sequence):
          return mdl.layer(
              seq, training=False, constants=constants_zero
          ).mask_invalid()

        y_fwd, vjp_fn = nn.vjp(forward_fn, l, x_vjp)
        dy_vals = (
            sl.Sequence(jnp.ones_like(y_fwd.values), y_fwd.mask)
            .mask_invalid()
            .values
        )
        dy = type(y_fwd)(dy_vals, jnp.zeros_like(y_fwd.mask))
        params_grad, raw_x_grad = vjp_fn(dy)
        _assert_tree_all_finite(self, params_grad)
        _assert_tree_all_finite(self, raw_x_grad.values)

      # Verify unmasked non-zero values at invalid timesteps produce identical
      # masked outputs.
      x_unmasked_zero = sl.Sequence(x_init.values, zero_mask)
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
      self.assertEqual(y_empty.channel_shape, y_spec.shape)
      self.assertEqual(y_empty.dtype, y_spec.dtype)
      self.verify_masked(y_empty)
      _assert_tree_all_finite(self, y_empty.values)

      if y_zero_lengths is not None and case.test_padding_invariance:
        self.assertSequencesClose(
            y_empty, y_zero_lengths, rtol=case.rtol, atol=case.atol
        )

      if jnp.issubdtype(x_empty.dtype, jnp.inexact):

        def empty_forward_fn(mdl: sl.SequenceLayer, seq: sl.Sequence):
          return mdl.layer(
              seq, training=False, constants=constants_empty
          ).mask_invalid()

        y_emp_fwd, emp_vjp_fn = nn.vjp(empty_forward_fn, l, x_empty)
        dy_emp = type(y_emp_fwd)(
            jnp.zeros_like(y_emp_fwd.values), jnp.zeros_like(y_emp_fwd.mask)
        )
        emp_params_grad, emp_x_grad = emp_vjp_fn(dy_emp)
        self.assertEqual(emp_x_grad.shape, x_empty.shape)
        _assert_tree_all_finite(self, emp_params_grad)
        _assert_tree_all_finite(self, emp_x_grad.values)

      if l.supports_step:
        s0 = l.get_initial_state(
            x_empty.shape[0],
            x_empty.channel_spec,
            training=False,
            constants=constants_empty,
        )
        if case.test_empty_step:
          y_step_empty, s_step_empty = l.step(
              x_empty,
              s0,
              training=False,
              constants=constants_empty,
          )
          y_step_empty = y_step_empty.mask_invalid()
          self.assertEqual(y_step_empty.shape[0], x_empty.shape[0])
          self.assertEqual(y_step_empty.shape[1], 0)
          self.assertEqual(y_step_empty.channel_shape, y_spec.shape)
          self.assertEqual(y_step_empty.dtype, y_spec.dtype)
          self.verify_masked(y_step_empty)
          _assert_tree_all_finite(self, y_step_empty.values)
          self.assertEqual(
              jax.tree.structure(s_step_empty), jax.tree.structure(s0)
          )
          for s_out_leaf, s0_leaf in zip(
              jax.tree.leaves(s_step_empty), jax.tree.leaves(s0), strict=True
          ):
            np.testing.assert_array_equal(s_out_leaf, s0_leaf)
        x_flushed = x_empty.pad_time(0, l.input_latency, valid=False)
        if is_stream_synced_constants:
          constants_flushed = {
              k: v.pad_time(0, l.input_latency, valid=False)
              for k, v in constants_empty.items()
          }
        else:
          constants_flushed = constants_empty
        y_step_dyn, s_final, _ = utils.step_by_step_dynamic(
            l,
            x_flushed,
            training=False,
            initial_state=s0,
            constants=constants_flushed,
            stream_constants=is_stream_synced_constants,
        )
        y_step_dyn = y_step_dyn[:, l.output_latency :].mask_invalid()
        self.assertEqual(y_step_dyn.channel_shape, y_spec.shape)
        self.assertEqual(y_step_dyn.dtype, y_spec.dtype)
        _assert_tree_no_nan(self, s_final)
        if case.test_padding_invariance:
          self.assertSequencesClose(
              y_empty, y_step_dyn, rtol=case.rtol, atol=case.atol
          )

  @parameterized.named_parameters(
      (
          'DotProductAttention',
          sl.DotProductAttention.Config(
              source_name='src', num_heads=2, units_per_head=4
          ),
          {'src': sl.ShapeDType((2, 6, 8), jnp.float32)},
          True,
      ),
      (
          'GmmAttention',
          sl.GmmAttention.Config(
              source_name='src',
              num_heads=2,
              units_per_head=4,
              num_components=3,
              monotonic=True,
          ),
          {'src': sl.ShapeDType((2, 6, 8), jnp.float32)},
          False,
      ),
      (
          'MultiSourceDotProductAttention',
          sl.MultiSourceDotProductAttention.Config(
              source_names=('src1', 'src2'), num_heads=2, units_per_head=4
          ),
          {
              'src1': sl.ShapeDType((2, 6, 8), jnp.float32),
              'src2': sl.ShapeDType((2, 4, 8), jnp.float32),
          },
          True,
      ),
  )
  def test_zero_length_cross_attention_sources(
      self,
      config: sl.SequenceLayerConfig,
      constants_spec: dict[str, sl.ShapeDType],
      test_empty_source_time: bool,
  ):
    key = jax.random.PRNGKey(42)
    x = test_utils.random_sequence(2, 5, 8, low_length=1, high_length=6)
    constants_init = {
        k: test_utils.random_sequence(*spec.shape, dtype=spec.dtype)
        for k, spec in constants_spec.items()
    }
    l = self.init_and_bind_layer(
        key, config.make(), x, constants=constants_init
    )

    # Logical zero-length sources (all source timesteps masked invalid).
    constants_zero_mask = {
        k: sl.Sequence(v.values, jnp.zeros_like(v.mask)).mask_invalid()
        for k, v in constants_init.items()
    }
    y_zero_src = self.verify_contract(
        l,
        x,
        training=False,
        constants=constants_zero_mask,
        test_receptive_field=False,
    )
    _assert_tree_all_finite(self, y_zero_src.values)

    # Physical zero-length sources (source time == 0).
    if test_empty_source_time:
      constants_empty_src = {k: v[:, :0] for k, v in constants_init.items()}
      y_empty_src = l.layer(
          x, training=False, constants=constants_empty_src
      ).mask_invalid()
      _assert_tree_all_finite(self, y_empty_src.values)
      self.assertSequencesClose(y_empty_src, y_zero_src)

  @parameterized.named_parameters(
      (
          'AddNoise',
          sl.AddNoise.Config(
              sampler=sl.NormalSampler(mean=0.0, stddev=1.0),
              training_only=True,
          ),
      ),
      ('BatchNormalization', sl.BatchNormalization.Config()),
      ('Dropout', sl.Dropout.Config(rate=0.5)),
      (
          'MixtureOfExperts',
          sl.MixtureOfExperts.Config(
              expert=sl.Dense.Config(8),
              num_experts=3,
              top_k=2,
              router=sl.Dense.Config(3),
              jitter_noise=0.1,
          ),
      ),
      (
          'MixtureOfExpertsMLP',
          sl.MixtureOfExpertsMLP.Config(
              num_experts=3,
              hidden_features=12,
              top_k=2,
              router=sl.Dense.Config(3),
              jitter_noise=0.1,
          ),
      ),
      (
          'NoiseConditioning',
          sl.NoiseConditioning.Config(
              noise_channel_shape=(6,),
              noise_sampler=sl.NormalSampler(mean=0.0, stddev=1.0),
              projection=sl.NoiseConditioning.Projection.LINEAR,
              combination=sl.NoiseConditioning.Combination.ADD,
          ),
      ),
  )
  def test_zero_length_training_mode_layers(
      self, config: sl.SequenceLayerConfig
  ):
    key = jax.random.PRNGKey(99)
    x_init = test_utils.random_sequence(2, 6, 8, low_length=2, high_length=7)
    l_module = config.make()
    variables = l_module.init(
        {'params': key, 'dropout': key, 'random': key},
        x_init,
        training=True,
    )

    # Logical zero-length (lengths == 0) in training mode, including unmasked
    # NaN values at invalid timesteps (DESIGN.md Rule 4) and VJP finiteness.
    x_zero = sl.Sequence(
        jnp.full_like(x_init.values, jnp.nan), jnp.zeros_like(x_init.mask)
    )
    y_zero, updated_vars = l_module.apply(
        variables,
        x_zero,
        training=True,
        mutable=list(variables.keys()),
        rngs={'dropout': key, 'random': key},
        method=l_module.layer,
    )
    y_zero = y_zero.mask_invalid()
    self.verify_masked(y_zero)
    _assert_tree_all_finite(self, y_zero.values)
    _assert_tree_all_finite(self, updated_vars)
    if 'batch_stats' in variables:
      np.testing.assert_allclose(
          jax.tree.leaves(updated_vars['batch_stats']),
          jax.tree.leaves(variables['batch_stats']),
      )

    def train_loss_fn(params, seq_values):
      seq = sl.Sequence(seq_values, jnp.zeros_like(x_init.mask))
      out, _ = l_module.apply(
          {**variables, 'params': params}
          if 'params' in variables
          else variables,
          seq,
          training=True,
          mutable=[k for k in variables if k != 'params'],
          rngs={'dropout': key, 'random': key},
          method=l_module.layer,
      )
      return jnp.sum(out.mask_invalid().values)

    params_init = variables.get('params', {})
    params_grad, x_vals_grad = jax.grad(train_loss_fn, argnums=(0, 1))(
        params_init, jnp.full_like(x_init.values, 1e20)
    )
    _assert_tree_all_finite(self, params_grad)
    _assert_tree_all_finite(self, x_vals_grad)

    # Physical zero-length (time == 0) in training mode.
    x_empty = x_init[:, :0]
    y_empty, updated_vars_empty = l_module.apply(
        variables,
        x_empty,
        training=True,
        mutable=list(variables.keys()),
        rngs={'dropout': key, 'random': key},
        method=l_module.layer,
    )
    y_empty = y_empty.mask_invalid()
    self.assertEqual(y_empty.shape, (2, 0, 8))
    _assert_tree_all_finite(self, y_empty.values)
    _assert_tree_all_finite(self, updated_vars_empty)
    if 'batch_stats' in variables:
      np.testing.assert_allclose(
          jax.tree.leaves(updated_vars_empty['batch_stats']),
          jax.tree.leaves(variables['batch_stats']),
      )


if __name__ == '__main__':
  test_utils.main()
