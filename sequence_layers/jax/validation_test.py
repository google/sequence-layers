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
"""Input validation tests across all JAX SequenceLayers."""

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import sequence_layers.jax as sl
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types


def _make_source_constants() -> dict[str, types.Sequence]:
  return {
      'source': types.Sequence.from_values(
          jnp.ones((2, 4, 8), dtype=jnp.float32)
      ),
      'source2': types.Sequence.from_values(
          jnp.ones((2, 4, 8), dtype=jnp.float32)
      ),
  }


class InputValidationTest(test_utils.SequenceLayerTest):

  @parameterized.named_parameters(
      ('dense', lambda: sl.Dense.Config(features=4)),
      ('einsum_dense', lambda: sl.EinsumDense.Config('...a,ab->...b', (4,))),
      ('gated_unit', lambda: sl.GatedUnit.Config(None, None)),
      (
          'gated_unit_interleave',
          lambda: sl.GatedUnit.Config(None, jax.nn.silu, interleave=True),
      ),
      ('glu', sl.GatedLinearUnit.Config),
      ('gtu', sl.GatedTanhUnit.Config),
      ('argmax', sl.Argmax.Config),
      ('softmax', sl.Softmax.Config),
      ('squeeze_neg1', lambda: sl.Squeeze.Config(axis=-1)),
      ('squeeze_pos2', lambda: sl.Squeeze.Config(axis=2)),
      ('swap_axes', lambda: sl.SwapAxes.Config(axis1=2, axis2=3)),
      ('move_axis', lambda: sl.MoveAxis.Config(source=2, destination=2)),
      ('mean_axis_neg1', lambda: sl.Mean.Config(axis=-1)),
      ('sum_axis_neg1', lambda: sl.Sum.Config(axis=-1)),
      ('min_axis_neg1', lambda: sl.Min.Config(axis=-1)),
      ('max_axis_neg1', lambda: sl.Max.Config(axis=-1)),
      ('upsample2d', lambda: sl.Upsample2D.Config(rate=2)),
      ('l2_norm', sl.L2Normalize.Config),
      ('layer_norm', sl.LayerNormalization.Config),
      ('rms_norm', sl.RMSNormalization.Config),
      ('batch_norm', sl.BatchNormalization.Config),
      (
          'group_norm',
          lambda: sl.GroupNormalization.Config(num_groups=2, cumulative=True),
      ),
      (
          'instance_norm',
          lambda: sl.InstanceNormalization.Config(cumulative=True),
      ),
      (
          'rope',
          lambda: sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=1e4),
      ),
      ('timing_signal_axis0', lambda: sl.AddTimingSignal.Config(axes=0)),
      (
          'pos_emb_axis0',
          lambda: sl.AddPositionEmbedding.Config(max_positions=8, axes=0),
      ),
      (
          'min_pool_2d',
          lambda: sl.MinPooling2D.Config(pool_size=1, time_padding='causal'),
      ),
      (
          'max_pool_2d',
          lambda: sl.MaxPooling2D.Config(pool_size=1, time_padding='causal'),
      ),
      (
          'avg_pool_2d',
          lambda: sl.AveragePooling2D.Config(
              pool_size=1, time_padding='causal'
          ),
      ),
      (
          'min_pool_3d',
          lambda: sl.MinPooling3D.Config(pool_size=1, time_padding='causal'),
      ),
      (
          'max_pool_3d',
          lambda: sl.MaxPooling3D.Config(pool_size=1, time_padding='causal'),
      ),
      (
          'avg_pool_3d',
          lambda: sl.AveragePooling3D.Config(
              pool_size=1, time_padding='causal'
          ),
      ),
      (
          'conv1d_k1',
          lambda: sl.Conv1D.Config(filters=4, kernel_size=1, padding='causal'),
      ),
      (
          'conv1d_k3',
          lambda: sl.Conv1D.Config(filters=4, kernel_size=3, padding='causal'),
      ),
      (
          'depthwise_conv1d',
          lambda: sl.DepthwiseConv1D.Config(kernel_size=1, padding='causal'),
      ),
      (
          'separable_conv1d',
          lambda: sl.SeparableConv1D.Config(
              filters=4, kernel_size=1, padding='causal'
          ),
      ),
      (
          'conv2d',
          lambda: sl.Conv2D.Config(
              filters=4, kernel_size=1, time_padding='causal'
          ),
      ),
      (
          'conv3d',
          lambda: sl.Conv3D.Config(
              filters=4, kernel_size=1, time_padding='causal'
          ),
      ),
      (
          'conv1d_transpose',
          lambda: sl.Conv1DTranspose.Config(
              filters=4, kernel_size=1, padding='causal'
          ),
      ),
      (
          'conv2d_transpose',
          lambda: sl.Conv2DTranspose.Config(
              filters=4, kernel_size=1, time_padding='causal'
          ),
      ),
      (
          'sinc_filter1d',
          lambda: sl.SincFilter1D.Config(kernel_size=1, padding='causal'),
      ),
      (
          'sinc_filter1d_transpose',
          lambda: sl.SincFilter1DTranspose.Config(
              kernel_size=1, padding='causal'
          ),
      ),
      ('lstm', lambda: sl.LSTM.Config(units=4)),
      ('gru', lambda: sl.GRU.Config(units=4)),
      ('gru_reset_before', lambda: sl.GRU.Config(units=4, reset_after=False)),
      ('rglru', lambda: sl.RGLRU.Config(units=4, num_heads=2)),
      (
          'overlap_add',
          lambda: sl.OverlapAdd.Config(
              frame_length=4, frame_step=2, padding='causal'
          ),
      ),
      ('fft', sl.FFT.Config),
      ('ifft', sl.IFFT.Config),
      ('rfft', sl.RFFT.Config),
      ('irfft', sl.IRFFT.Config),
      ('dft', sl.DFT.Config),
      ('rdft', sl.RDFT.Config),
      (
          'istft',
          lambda: sl.InverseSTFT.Config(
              frame_length=4, frame_step=2, fft_length=4
          ),
      ),
      (
          'mel',
          lambda: sl.LinearToMelSpectrogram.Config(
              num_mel_bins=4,
              sample_rate=16000.0,
              lower_edge_hertz=0.0,
              upper_edge_hertz=8000.0,
          ),
      ),
      ('window', lambda: sl.Window.Config(axis=-1)),
      (
          'sequence_dense',
          lambda: sl.SequenceDense.Config(features=4, num_steps=4),
      ),
      ('masked_dense', lambda: sl.MaskedDense.Config(features=4, num_steps=4)),
      (
          'masked_dense_v2',
          lambda: sl.MaskedDenseV2.Config(features=4, num_steps=4),
      ),
      (
          'parallel_channels',
          lambda: sl.ParallelChannels.Config(
              sl.Identity.Config(), num_groups=2
          ),
      ),
      (
          'hyper_connection',
          lambda: sl.HyperConnection.Config(
              [sl.Identity.Config()], num_streams=2
          ),
      ),
      (
          'moe',
          lambda: sl.MixtureOfExperts.Config(
              expert=sl.Dense.Config(4),
              num_experts=2,
              top_k=1,
              router=sl.Dense.Config(2),
          ),
      ),
      (
          'moe_mlp',
          lambda: sl.MixtureOfExpertsMLP.Config(
              num_experts=2,
              hidden_features=4,
              top_k=1,
              router=sl.Dense.Config(2),
          ),
      ),
      (
          'dense_moe',
          lambda: sl.DenseMixtureOfExperts.Config(
              layers=[sl.Dense.Config(4), sl.Dense.Config(4)],
              router=sl.Dense.Config(2),
          ),
      ),
      (
          'self_attn',
          lambda: sl.attention.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      (
          'self_attn_v2',
          lambda: sl.attention.DotProductSelfAttentionV2.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      (
          'local_self_attn',
          lambda: sl.attention.LocalDotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              block_size=2,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      (
          'streaming_attn',
          lambda: sl.attention.StreamingDotProductAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      (
          'streaming_local_attn',
          lambda: sl.attention.StreamingLocalDotProductAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              block_size=2,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      (
          'blockwise_self_attn',
          lambda: sl.attention.BlockwiseDotProductSelfAttention.Config(
              block_size=2,
              num_heads=2,
              units_per_head=4,
              max_past_horizon_blocks=2,
              max_future_horizon_blocks=0,
          ),
      ),
      (
          'cross_attn',
          lambda: sl.attention.DotProductAttention.Config(
              source_name='source', num_heads=2, units_per_head=4
          ),
      ),
      (
          'multi_source_attn',
          lambda: sl.attention.MultiSourceDotProductAttention.Config(
              source_names=('source', 'source2'),
              num_heads=2,
              units_per_head=4,
          ),
      ),
      (
          'gmm_attn',
          lambda: sl.attention.GmmAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              num_components=2,
              monotonic=True,
          ),
      ),
  )
  def test_rejects_rank2_input(self, config_fn):
    layer = config_fn().make()
    constants = _make_source_constants()
    x_dtype = (
        jnp.complex64
        if isinstance(layer, (sl.FFT, sl.IFFT, sl.IRFFT, sl.InverseSTFT))
        else jnp.float32
    )
    x = types.Sequence.from_values(jnp.ones((2, 4), dtype=x_dtype))

    with self.assertRaises(ValueError):
      layer.bind({}).get_output_shape((), constants=constants)

    with self.assertRaises(ValueError):
      layer.init(jax.random.PRNGKey(0), x, training=False, constants=constants)

    if isinstance(layer, sl.Squeeze):
      valid_channel_shape = (1,)
    elif isinstance(layer, sl.InverseSTFT):
      valid_channel_shape = (3,)
    elif isinstance(
        layer,
        (
            sl.SwapAxes,
            sl.Upsample2D,
            sl.MinPooling2D,
            sl.MaxPooling2D,
            sl.AveragePooling2D,
            sl.Conv2D,
            sl.Conv2DTranspose,
        ),
    ):
      valid_channel_shape = (4, 4)
    elif isinstance(
        layer,
        (sl.MinPooling3D, sl.MaxPooling3D, sl.AveragePooling3D, sl.Conv3D),
    ):
      valid_channel_shape = (4, 4, 4)
    else:
      valid_channel_shape = (4,)

    valid_x = types.Sequence.from_values(
        jnp.ones((2, 4) + valid_channel_shape, dtype=x_dtype)
    )
    bound = self.init_and_bind_layer(
        jax.random.PRNGKey(0), layer, valid_x, constants=constants
    )
    state = bound.get_initial_state(
        2, valid_x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      bound.step(x, state, training=False, constants=constants)

  @parameterized.named_parameters(
      (
          'gated_unit_act',
          lambda: sl.GatedUnit.Config(None, jax.nn.silu, interleave=True),
          (4,),
      ),
      ('glu', sl.GatedLinearUnit.Config, (4,)),
      ('gtu', sl.GatedTanhUnit.Config, (4,)),
      ('softmax', sl.Softmax.Config, (4,)),
      ('tanh', sl.Tanh.Config, (4,)),
      ('sigmoid', sl.Sigmoid.Config, (4,)),
      ('softplus', sl.Softplus.Config, (4,)),
      ('swish', sl.Swish.Config, (4,)),
      ('gelu', sl.Gelu.Config, (4,)),
      ('elu', sl.Elu.Config, (4,)),
      ('exp', sl.Exp.Config, (4,)),
      ('log', sl.Log.Config, (4,)),
      ('snake', lambda: sl.Snake.Config(separate_beta=False), (4,)),
      ('leaky_relu', sl.LeakyRelu.Config, (4,)),
      ('prelu', sl.PRelu.Config, (4,)),
      ('power_frac', lambda: sl.Power.Config(power=0.5), (4,)),
      ('power_neg', lambda: sl.Power.Config(power=-1.0), (4,)),
      ('mean', sl.Mean.Config, (4,)),
      (
          'add_noise',
          lambda: sl.AddNoise.Config(
              sl.NormalSampler(0.0, 1.0), training_only=False
          ),
          (4,),
      ),
      (
          'noise_conditioning',
          lambda: sl.NoiseConditioning.Config(
              (4,),
              sl.NormalSampler(0.0, 1.0),
              sl.NoiseConditioning.Projection.IDENTITY,
              sl.NoiseConditioning.Combination.ADD,
          ),
          (4,),
      ),
      ('l2_norm', sl.L2Normalize.Config, (4,)),
      ('layer_norm', sl.LayerNormalization.Config, (4,)),
      ('rms_norm', sl.RMSNormalization.Config, (4,)),
      ('batch_norm', sl.BatchNormalization.Config, (4,)),
      (
          'group_norm',
          lambda: sl.GroupNormalization.Config(num_groups=2, cumulative=True),
          (4,),
      ),
      (
          'instance_norm',
          lambda: sl.InstanceNormalization.Config(cumulative=True),
          (4,),
      ),
      ('timing_signal', sl.AddTimingSignal.Config, (4,)),
      ('concat_timing_signal', sl.ConcatTimingSignal.Config, (4,)),
      (
          'rope',
          lambda: sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=1e4),
          (4,),
      ),
      (
          'pos_emb',
          lambda: sl.AddPositionEmbedding.Config(max_positions=8),
          (4,),
      ),
      (
          'conv1d',
          lambda: sl.Conv1D.Config(filters=4, kernel_size=2, padding='causal'),
          (4,),
      ),
      (
          'depthwise_conv1d',
          lambda: sl.DepthwiseConv1D.Config(kernel_size=2, padding='causal'),
          (4,),
      ),
      (
          'separable_conv1d',
          lambda: sl.SeparableConv1D.Config(
              filters=4, kernel_size=2, padding='causal'
          ),
          (4,),
      ),
      (
          'conv2d',
          lambda: sl.Conv2D.Config(
              filters=4, kernel_size=2, time_padding='causal'
          ),
          (3, 4),
      ),
      (
          'conv3d',
          lambda: sl.Conv3D.Config(
              filters=4, kernel_size=2, time_padding='causal'
          ),
          (3, 3, 4),
      ),
      (
          'conv1d_transpose',
          lambda: sl.Conv1DTranspose.Config(
              filters=4, kernel_size=2, padding='causal'
          ),
          (4,),
      ),
      (
          'conv2d_transpose',
          lambda: sl.Conv2DTranspose.Config(
              filters=4, kernel_size=2, time_padding='causal'
          ),
          (3, 4),
      ),
      (
          'sinc_filter1d',
          lambda: sl.SincFilter1D.Config(kernel_size=2, padding='causal'),
          (4,),
      ),
      (
          'sinc_filter1d_transpose',
          lambda: sl.SincFilter1DTranspose.Config(
              kernel_size=2, padding='causal'
          ),
          (4,),
      ),
      ('lstm', lambda: sl.LSTM.Config(units=4), (4,)),
      ('gru', lambda: sl.GRU.Config(units=4), (4,)),
      (
          'gru_reset_before',
          lambda: sl.GRU.Config(units=4, reset_after=False),
          (4,),
      ),
      ('rglru', lambda: sl.RGLRU.Config(units=4, num_heads=2), (4,)),
      ('fft', sl.FFT.Config, (4,)),
      ('ifft', sl.IFFT.Config, (4,)),
      ('rfft', sl.RFFT.Config, (4,)),
      ('irfft', sl.IRFFT.Config, (4,)),
      ('dft', sl.DFT.Config, (4,)),
      ('dft_mag', lambda: sl.DFT.Config(output_magnitude=True), (4,)),
      ('rdft', sl.RDFT.Config, (4,)),
      ('rdft_mag', lambda: sl.RDFT.Config(output_magnitude=True), (4,)),
      (
          'stft',
          lambda: sl.STFT.Config(frame_length=4, frame_step=2, fft_length=4),
          (4,),
      ),
      (
          'istft',
          lambda: sl.InverseSTFT.Config(
              frame_length=4, frame_step=2, fft_length=4
          ),
          (3,),
      ),
      (
          'mel',
          lambda: sl.LinearToMelSpectrogram.Config(
              num_mel_bins=4,
              sample_rate=16000.0,
              lower_edge_hertz=0.0,
              upper_edge_hertz=8000.0,
          ),
          (5,),
      ),
      ('window', lambda: sl.Window.Config(axis=-1), (4,)),
      (
          'sequence_dense',
          lambda: sl.SequenceDense.Config(features=4, num_steps=4),
          (4,),
      ),
      (
          'masked_dense',
          lambda: sl.MaskedDense.Config(features=4, num_steps=4),
          (4,),
      ),
      (
          'masked_dense_v2',
          lambda: sl.MaskedDenseV2.Config(features=4, num_steps=4),
          (4,),
      ),
      (
          'sequence_affine',
          lambda: sl.SequenceAffine.Config(num_steps=4),
          (4,),
      ),
      (
          'hyper_connection',
          lambda: sl.HyperConnection.Config(
              [sl.Identity.Config()], num_streams=2
          ),
          (4,),
      ),
      (
          'moe',
          lambda: sl.MixtureOfExperts.Config(
              expert=sl.Identity.Config(),
              num_experts=2,
              top_k=1,
              router=sl.Dense.Config(2),
          ),
          (4,),
      ),
      (
          'moe_mlp',
          lambda: sl.MixtureOfExpertsMLP.Config(
              num_experts=2,
              hidden_features=4,
              top_k=1,
              router=sl.Dense.Config(2),
          ),
          (4,),
      ),
      (
          'dense_moe',
          lambda: sl.DenseMixtureOfExperts.Config(
              layers=[sl.Identity.Config(), sl.Identity.Config()],
              router=sl.Dense.Config(2),
          ),
          (4,),
      ),
      (
          'gmm_attn',
          lambda: sl.attention.GmmAttention.Config(
              source_name='source',
              num_heads=2,
              units_per_head=4,
              num_components=2,
              monotonic=True,
          ),
          (8,),
      ),
  )
  def test_rejects_integer_and_bool_dtypes(self, config_fn, channel_shape):
    constants = _make_source_constants()
    probe = config_fn().make()
    valid_dtype = (
        jnp.complex64
        if isinstance(probe, (sl.FFT, sl.IFFT, sl.IRFFT, sl.InverseSTFT))
        else jnp.float32
    )
    valid_x = types.Sequence.from_values(
        jnp.ones((2, 4) + channel_shape, dtype=valid_dtype)
    )
    key = jax.random.PRNGKey(0)
    rngs = {'params': key, 'dropout': key}
    bound = probe.bind(
        probe.init(rngs, valid_x, training=False, constants=constants),
        rngs={'dropout': key},
    )
    state = bound.get_initial_state(
        2, valid_x.channel_spec, training=False, constants=constants
    )
    for bad_dtype in (jnp.int32, jnp.bool_):
      layer = config_fn().make()
      x = types.Sequence.from_values(
          jnp.ones((2, 4) + channel_shape, dtype=bad_dtype)
      )
      with self.assertRaises(ValueError):
        layer.bind({}).get_output_dtype(bad_dtype, constants=constants)
      with self.assertRaises(ValueError):
        layer.init(rngs, x, training=False, constants=constants)
      with self.assertRaises(ValueError):
        bound.step(x, state, training=False, constants=constants)

  def test_dtype_specific_rejections(self):
    # Integer-only layers reject floats, bools, and complex.
    for cfg in (
        sl.Embedding.Config(dimension=4, num_embeddings=8),
        sl.OneHot.Config(depth=8),
        sl.SequenceEmbedding.Config(
            dimension=4, num_embeddings_per_step=8, num_steps=4
        ),
    ):
      layer = cfg.make()
      for bad_dtype in (jnp.float32, jnp.bool_, jnp.complex64):
        x = types.Sequence.from_values(jnp.zeros((2, 4), dtype=bad_dtype))
        with self.assertRaises(ValueError):
          layer.bind({}).get_output_dtype(bad_dtype)
        with self.assertRaises(ValueError):
          layer.init(jax.random.PRNGKey(0), x, training=False)

    # Complex-only FFT/IFFT reject real floats.
    for cfg in (sl.FFT.Config(), sl.IFFT.Config(), sl.IRFFT.Config()):
      layer = cfg.make().bind({})
      x = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.float32))
      with self.assertRaises(ValueError):
        layer.get_output_dtype(jnp.float32)
      with self.assertRaises(ValueError):
        layer.layer(x, training=False)

    # Real-floating-only layers reject complex64.
    for cfg in (
        sl.LayerNormalization.Config(),
        sl.RMSNormalization.Config(),
        sl.L2Normalize.Config(),
        sl.GroupNormalization.Config(num_groups=2, cumulative=True),
        sl.InstanceNormalization.Config(cumulative=True),
        sl.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            top_k=1,
            router=sl.Dense.Config(2),
        ),
        sl.Softmax.Config(),
        sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=1e4),
        sl.RGLRU.Config(units=4, num_heads=2),
        sl.RFFT.Config(),
        sl.RDFT.Config(),
        sl.HyperConnection.Config([sl.Identity.Config()], num_streams=2),
        sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=8000.0,
        ),
        sl.Window.Config(axis=-1),
        sl.attention.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
    ):
      layer = cfg.make()
      x = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.complex64))
      with self.assertRaises(ValueError):
        layer.bind({}).get_output_dtype(jnp.complex64)
      with self.assertRaises(ValueError):
        layer.init(jax.random.PRNGKey(0), x, training=False)

    # Pooling, Argmax, Mod, and cumulative reductions reject bool (and complex
    # where unsupported) while preserving integer support.
    for cfg in (
        sl.Argmax.Config(),
        sl.Mod.Config(divisor=2),
        sl.MinPooling1D.Config(pool_size=2, padding='causal'),
        sl.MaxPooling1D.Config(pool_size=2, padding='causal'),
        sl.AveragePooling1D.Config(pool_size=2, padding='causal'),
    ):
      layer = cfg.make().bind({})
      for bad_dtype in (jnp.bool_, jnp.complex64):
        x = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=bad_dtype))
        with self.assertRaises(ValueError):
          layer.get_output_dtype(bad_dtype)
        with self.assertRaises(ValueError):
          layer.layer(x, training=False)

    for cfg in (
        sl.GatedUnit.Config(None, None),
        sl.GatedUnit.Config(None, None, interleave=True),
        sl.CumulativeSumAcrossTime.Config(),
        sl.CumulativeAverageAcrossTime.Config(),
    ):
      layer = cfg.make().bind({})
      x = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.bool_))
      with self.assertRaises(ValueError):
        layer.get_output_dtype(jnp.bool_)
      with self.assertRaises(ValueError):
        layer.layer(x, training=False)

    # HyperConnection rejects body layers whose output dtype is non-floating.
    for bad_body in (sl.Argmax.Config(), sl.DFT.Config()):
      hc = sl.HyperConnection.Config([bad_body], num_streams=2).make()
      x = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.float32))
      with self.assertRaises(ValueError):
        hc.bind({}).get_output_dtype(jnp.float32)
      with self.assertRaises(ValueError):
        hc.init(jax.random.PRNGKey(0), x, training=False)

    # MixtureOfExperts and DenseMixtureOfExperts reject non-floating routers.
    for moe_cfg in (
        sl.MixtureOfExperts.Config(
            expert=sl.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=sl.Cast.Config(jnp.int32),
        ),
        sl.DenseMixtureOfExperts.Config(
            layers=[sl.Dense.Config(4), sl.Dense.Config(4)],
            router=sl.Cast.Config(jnp.int32),
        ),
    ):
      moe = moe_cfg.make()
      x_r2 = types.Sequence.from_values(jnp.ones((2, 4, 2), dtype=jnp.float32))
      with self.assertRaises(ValueError):
        moe.bind({}).get_output_dtype(jnp.float32)
      with self.assertRaises(ValueError):
        moe.init(jax.random.PRNGKey(0), x_r2, training=False)

  def test_unexpected_shapes_and_axes_rejected(self):
    # Odd and zero channel dimensions in GatedUnit and RoPE.
    x_odd = types.Sequence.from_values(jnp.ones((2, 4, 5), dtype=jnp.float32))
    for cfg in (
        sl.GatedUnit.Config(None, None),
        sl.GatedUnit.Config(None, jax.nn.silu, interleave=True),
        sl.GatedLinearUnit.Config(),
        sl.GatedTanhUnit.Config(),
        sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=1e4),
    ):
      layer = cfg.make().bind({})
      with self.assertRaises(ValueError):
        layer.get_output_shape((5,))
      with self.assertRaises(ValueError):
        layer.get_output_shape((0,))
      with self.assertRaises(ValueError):
        layer.layer(x_odd, training=False)

    # Zero-sized channel dimensions rejected across projections, RNNs, norms,
    # FFTs/Window, and stream/group combinators.
    for cfg in (
        sl.Dense.Config(features=4),
        sl.LSTM.Config(units=4),
        sl.GRU.Config(units=4),
        sl.SequenceDense.Config(features=4, num_steps=4),
        sl.MaskedDense.Config(features=4, num_steps=4),
        sl.MaskedDenseV2.Config(features=4, num_steps=4),
        sl.LayerNormalization.Config(),
        sl.RMSNormalization.Config(),
        sl.GroupNormalization.Config(num_groups=2, cumulative=True),
        sl.InstanceNormalization.Config(cumulative=True),
        sl.Window.Config(axis=-1),
        sl.DFT.Config(),
        sl.RDFT.Config(),
        sl.ParallelChannels.Config(sl.Identity.Config(), num_groups=2),
        sl.HyperConnection.Config([sl.Identity.Config()], num_streams=2),
        sl.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            top_k=1,
            router=sl.Dense.Config(2),
        ),
    ):
      with self.assertRaises(ValueError):
        cfg.make().bind({}).get_output_shape((0,))
    with self.assertRaises(ValueError):
      sl.Upsample2D.Config(rate=2).make().bind({}).get_output_shape((4, 0))

    # Group divisibility in get_output_shape, layer, and step.
    x_c4 = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.float32))
    x_c5 = types.Sequence.from_values(jnp.ones((2, 4, 5), dtype=jnp.float32))
    for cfg in (
        sl.Conv1D.Config(filters=4, kernel_size=1, groups=2, padding='causal'),
        sl.Conv1DTranspose.Config(
            filters=4, kernel_size=1, groups=2, padding='causal'
        ),
        sl.GroupNormalization.Config(num_groups=2, cumulative=True),
        sl.ParallelChannels.Config(sl.Identity.Config(), num_groups=2),
        sl.HyperConnection.Config([sl.Identity.Config()], num_streams=2),
    ):
      layer = cfg.make()
      with self.assertRaises(ValueError):
        layer.bind({}).get_output_shape((5,))
      with self.assertRaises(ValueError):
        layer.init(jax.random.PRNGKey(0), x_c5, training=False)
      bound = self.init_and_bind_layer(jax.random.PRNGKey(0), layer, x_c4)
      state = bound.get_initial_state(2, x_c4.channel_spec, training=False)
      with self.assertRaises(ValueError):
        bound.step(x_c5, state, training=False)

    # Conv2D / Conv2DTranspose group divisibility and spatial rank.
    for cfg in (
        sl.Conv2D.Config(
            filters=4, kernel_size=1, groups=2, time_padding='causal'
        ),
        sl.Conv2DTranspose.Config(
            filters=4, kernel_size=1, groups=2, time_padding='causal'
        ),
    ):
      layer = cfg.make()
      with self.assertRaises(ValueError):
        layer.bind({}).get_output_shape((3, 5))
      with self.assertRaises(ValueError):
        layer.bind({}).get_output_shape((4,))

    # RGLRU requires input width == units.
    rglru = sl.RGLRU.Config(units=4, num_heads=2).make()
    with self.assertRaises(ValueError):
      rglru.bind({}).get_output_shape((6,))
    with self.assertRaises(ValueError):
      rglru.init(jax.random.PRNGKey(0), x_c5, training=False)

    # IRFFT with fft_length=None requires at least 2 frequency bins;
    # LinearToMelSpectrogram requires at least 2 spectrogram bins.
    x_c1 = types.Sequence.from_values(jnp.ones((2, 4, 1), dtype=jnp.complex64))
    irfft = sl.IRFFT.Config(fft_length=None).make().bind({})
    with self.assertRaises(ValueError):
      irfft.get_output_shape((1,))
    with self.assertRaises(ValueError):
      irfft.layer(x_c1, training=False)

    mel = (
        sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=8000.0,
        )
        .make()
        .bind({})
    )
    with self.assertRaises(ValueError):
      mel.get_output_shape((1,))

    # Squeeze non-unit dimension, batch/time negative axis, and duplicate axes.
    for squeeze_cfg in (
        sl.Squeeze.Config(axis=-1),
        sl.Squeeze.Config(axis=-2),
        sl.Squeeze.Config(axis=-4),
        sl.Squeeze.Config(axis=(2, 2)),
    ):
      layer = squeeze_cfg.make().bind({})
      with self.assertRaises(ValueError):
        layer.get_output_shape((3,))
    with self.assertRaises(ValueError):
      sl.Squeeze.Config(axis=(2, -1)).make().bind({}).get_output_shape((1,))

    # MoveAxis out-of-bounds negative/positive and duplicate axes.
    for move_cfg in (
        sl.MoveAxis.Config(source=-3, destination=2),
        sl.MoveAxis.Config(source=-4, destination=2),
        sl.MoveAxis.Config(source=-5, destination=2),
        sl.MoveAxis.Config(source=5, destination=2),
        sl.MoveAxis.Config(source=(2, 2), destination=(2, 3)),
        sl.MoveAxis.Config(source=(2, 3), destination=(2, 2)),
    ):
      layer = move_cfg.make().bind({})
      with self.assertRaises(ValueError):
        layer.get_output_shape((3, 4))

    # Out-of-bounds axes in RoPE, Window, Softmax, Norm, and Reductions.
    for layer in (
        sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1e4, axis=5
        ).make(),
        sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=1e4, axis=-2
        ).make(),
        sl.Window.Config(axis=5).make(),
        sl.Window.Config(axis=-5).make(),
        sl.DFT.Config(axis=5).make(),
        sl.DFT.Config(axis=-2).make(),
        sl.RDFT.Config(axis=5).make(),
        sl.RDFT.Config(axis=-2).make(),
        sl.Softmax.Config(axis=5).make(),
        sl.Softmax.Config(axis=-2).make(),
        sl.LayerNormalization.Config(axis=5).make(),
        sl.LayerNormalization.Config(axis=-2).make(),
        sl.LayerNormalization.Config(axis=(2, -1)).make(),
        sl.RMSNormalization.Config(axis=(2, -1)).make(),
        sl.L2Normalize.Config(axis=(2, -1)).make(),
        sl.InstanceNormalization.Config(axis=5).make(),
        sl.InstanceNormalization.Config(axis=-2).make(),
        sl.InstanceNormalization.Config(axis=()).make(),
        sl.InstanceNormalization.Config(axis=(2, -1)).make(),
        sl.Mean.Config(axis=(2, -1)).make(),
    ):
      with self.assertRaises(ValueError):
        layer.bind({}).get_output_shape((4,))

    # HyperConnection and AddTimingSignal(trainable_scale=True) support unbound
    # shape/dtype queries despite creating parameters in setup().
    hc_valid = sl.HyperConnection.Config(
        [sl.Dense.Config(features=4)], num_streams=2
    ).make()
    self.assertEqual(hc_valid.bind({}).get_output_shape((8,)), (8,))
    self.assertEqual(
        hc_valid.bind({}).get_output_dtype(jnp.float32), jnp.float32
    )
    ts_valid = sl.AddTimingSignal.Config(trainable_scale=True).make()
    self.assertEqual(ts_valid.bind({}).get_output_shape((4,)), (4,))
    self.assertEqual(
        ts_valid.bind({}).get_output_dtype(jnp.float32), jnp.float32
    )

    # HyperConnection requires rank-1 body shape and body shape preservation.
    hc_bad_body = sl.HyperConnection.Config(
        [sl.Dense.Config(features=6)], num_streams=2
    ).make()
    with self.assertRaises(ValueError):
      hc_bad_body.bind({}).get_output_shape((4,))
    with self.assertRaises(ValueError):
      hc_bad_body.bind({}).get_output_shape((2, 4))

    # MixtureOfExperts / MixtureOfExpertsMLP / DenseMixtureOfExperts validate
    # router output shape == (num_experts,) and consistent expert output shapes.
    for bad_moe_cfg in (
        sl.MixtureOfExperts.Config(
            expert=sl.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=sl.Dense.Config(3),
        ),
        sl.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            top_k=1,
            router=sl.Dense.Config(3),
        ),
        sl.DenseMixtureOfExperts.Config(
            layers=[sl.Dense.Config(4), sl.Dense.Config(4)],
            router=sl.Dense.Config(3),
        ),
        sl.DenseMixtureOfExperts.Config(
            layers=[sl.Dense.Config(4), sl.Dense.Config(6)],
            router=sl.Dense.Config(2),
        ),
    ):
      bad_moe = bad_moe_cfg.make()
      with self.assertRaises(ValueError):
        bad_moe.bind({}).get_output_shape((4,))
      with self.assertRaises(ValueError):
        bad_moe.init(jax.random.PRNGKey(0), x_c4, training=False)

    # MixtureOfExpertsMLP requires rank-1 channel shape.
    moe_mlp = sl.MixtureOfExpertsMLP.Config(
        num_experts=2,
        hidden_features=4,
        top_k=1,
        router=sl.Dense.Config(2),
    ).make()
    with self.assertRaises(ValueError):
      moe_mlp.bind({}).get_output_shape((3, 4))

    # Slice step == 0 and out-of-bounds integer index.
    for slice_cfg in (
        sl.Slice.Config(slices=((0, 2, 0),)),
        sl.Slice.Config(slices=(4,)),
        sl.Slice.Config(slices=(-5,)),
    ):
      layer = slice_cfg.make().bind({})
      with self.assertRaises(ValueError):
        layer.get_output_shape((4,))

    # Residual mismatched branch output shapes fail on layer/step execution.
    res = sl.Residual.Config([sl.Dense.Config(features=6)]).make()
    with self.assertRaises(ValueError):
      res.init(jax.random.PRNGKey(0), x_c5, training=False)

    # Conditioning rejects scalar 0D constant and non-inexact dtypes for LINEAR.
    cond_layer = sl.Conditioning.Config(
        'c',
        sl.Conditioning.Projection.LINEAR,
        sl.Conditioning.Combination.ADD,
    ).make()
    with self.assertRaises(ValueError):
      cond_layer.bind({}).get_output_shape(
          (4,), constants={'c': jnp.array(1.0)}
      )
    x_int = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.int32))
    c_float = types.Sequence.from_values(jnp.ones((2, 4, 4), dtype=jnp.float32))
    with self.assertRaises(ValueError):
      cond_layer.bind({}).get_output_dtype(jnp.int32, constants={'c': c_float})
    with self.assertRaises(ValueError):
      cond_layer.init(
          jax.random.PRNGKey(0), x_int, training=False, constants={'c': c_float}
      )

  def test_invalid_configs_rejected(self):
    invalid_builders = (
        lambda: sl.Dense.Config(features=0),
        lambda: sl.Conv1D.Config(filters=0, kernel_size=2),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=0),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, strides=0),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, dilation_rate=0),
        lambda: sl.Conv1D.Config(filters=4, kernel_size=2, groups=0),
        lambda: sl.Conv1D.Config(filters=3, kernel_size=2, groups=2),
        lambda: sl.DepthwiseConv1D.Config(kernel_size=0),
        lambda: sl.SeparableConv1D.Config(filters=0, kernel_size=2),
        lambda: sl.Conv2D.Config(filters=4, kernel_size=(2, 0)),
        lambda: sl.Conv3D.Config(filters=4, kernel_size=(2, 2, 0)),
        lambda: sl.Conv1DTranspose.Config(filters=4, kernel_size=0),
        lambda: sl.Conv2DTranspose.Config(filters=3, kernel_size=2, groups=2),
        lambda: sl.SincFilter1D.Config(kernel_size=0),
        lambda: sl.SincFilter1D.Config(kernel_size=2, strides=0),
        lambda: sl.SincFilter1D.Config(kernel_size=2, cutoff=0.0),
        lambda: sl.SincFilter1D.Config(kernel_size=2, cutoff=0.6),
        lambda: sl.SincFilter1DTranspose.Config(kernel_size=0),
        lambda: sl.SincFilter1DTranspose.Config(kernel_size=2, strides=0),
        lambda: sl.SincFilter1DTranspose.Config(kernel_size=2, cutoff=0.0),
        lambda: sl.SincFilter1DTranspose.Config(kernel_size=2, cutoff=0.6),
        lambda: sl.SincFilter1DTranspose.Config(
            kernel_size=2, padding='reverse_causal'
        ),
        lambda: sl.MaxPooling1D.Config(pool_size=0),
        lambda: sl.MaxPooling1D.Config(pool_size=2, strides=0),
        lambda: sl.MaxPooling2D.Config(pool_size=(2, 0)),
        lambda: sl.MaxPooling3D.Config(pool_size=(2, 2, 0)),
        lambda: sl.LSTM.Config(units=0),
        lambda: sl.GRU.Config(units=0),
        lambda: sl.RGLRU.Config(units=0, num_heads=1),
        lambda: sl.RGLRU.Config(units=4, num_heads=0),
        lambda: sl.RGLRU.Config(units=4, num_heads=2, min_rad=-0.1),
        lambda: sl.RGLRU.Config(units=4, num_heads=2, min_rad=1.0),
        lambda: sl.L2Normalize.Config(epsilon=-1e-6),
        lambda: sl.LayerNormalization.Config(epsilon=-1e-6),
        lambda: sl.RMSNormalization.Config(epsilon=-1e-6),
        lambda: sl.BatchNormalization.Config(epsilon=-1e-6),
        lambda: sl.GroupNormalization.Config(num_groups=2, epsilon=-1e-6),
        lambda: sl.InstanceNormalization.Config(epsilon=-1e-6),
        lambda: sl.AddPositionEmbedding.Config(max_positions=0).make(),
        lambda: sl.Downsample1D.Config(rate=0),
        lambda: sl.Upsample1D.Config(rate=0),
        lambda: sl.Upsample2D.Config(rate=(2, 0)),
        lambda: sl.OneHot.Config(depth=0),
        lambda: sl.Embedding.Config(dimension=0, num_embeddings=4),
        lambda: sl.Embedding.Config(dimension=4, num_embeddings=0),
        lambda: sl.GradientClipping.Config(clip_value=0.0).make(),
        lambda: sl.Dropout.Config(rate=-0.1),
        lambda: sl.Dropout.Config(rate=1.5),
        lambda: sl.Reshape.Config(output_shape=(-1, 4)),
        lambda: sl.GlobalReshape.Config(output_shape=()),
        lambda: sl.GlobalReshape.Config(output_shape=(-1, 4)),
        lambda: sl.ParallelChannels.Config(sl.Identity.Config(), num_groups=0),
        lambda: sl.HyperConnection.Config(
            [sl.Identity.Config()], num_streams=0
        ),
        lambda: sl.HyperConnection.Config(
            [sl.Identity.Config()], sinkhorn_iterations=0
        ),
        lambda: sl.HyperConnection.Config([sl.Identity.Config()], epsilon=-0.1),
        lambda: sl.HyperConnection.Config(
            [sl.Identity.Config()], norm_epsilon=0.0
        ),
        lambda: sl.MixtureOfExperts.Config(
            expert=sl.Dense.Config(4),
            num_experts=0,
            top_k=1,
            router=sl.Dense.Config(1),
        ),
        lambda: sl.MixtureOfExperts.Config(
            expert=sl.Dense.Config(4),
            num_experts=2,
            top_k=3,
            router=sl.Dense.Config(2),
        ),
        lambda: sl.MixtureOfExperts.Config(
            expert=sl.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=sl.Dense.Config(2),
            capacity_factor=0.0,
        ),
        lambda: sl.MixtureOfExperts.Config(
            expert=sl.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=sl.Dense.Config(2),
            jitter_noise=-0.1,
        ),
        lambda: (
            sl.MixtureOfExperts.Config(
                expert=sl.LSTM.Config(4),
                num_experts=2,
                top_k=1,
                router=sl.Dense.Config(2),
            )
            .make()
            .bind({})
            .get_output_shape((4,))
        ),
        lambda: sl.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=0,
            top_k=1,
            router=sl.Dense.Config(2),
        ),
        lambda: sl.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            features=0,
            top_k=1,
            router=sl.Dense.Config(2),
        ),
        lambda: sl.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            top_k=1,
            router=sl.Dense.Config(2),
            gated=False,
            gate_activation=jax.nn.silu,
        ),
        lambda: sl.DenseMixtureOfExperts.Config(
            layers=[],
            router=sl.Dense.Config(1),
        ),
        lambda: sl.DenseMixtureOfExperts.Config(
            layers=[sl.Dense.Config(4), sl.Dense.Config(4)],
            router=sl.Dense.Config(2),
            jitter_noise=-0.1,
        ),
        lambda: sl.Repeat.Config(sl.Identity.Config(), num_repeats=-1).make(),
        lambda: sl.Blockwise.Config(sl.Identity.Config(), block_size=0).make(),
        lambda: sl.SequenceDense.Config(features=0, num_steps=4),
        lambda: sl.SequenceDense.Config(features=4, num_steps=0),
        lambda: sl.MaskedDense.Config(features=0, num_steps=4),
        lambda: sl.MaskedDenseV2.Config(features=4, num_steps=0),
        lambda: sl.SequenceAffine.Config(num_steps=0),
        lambda: sl.Frame.Config(frame_length=0, frame_step=1),
        lambda: sl.Frame.Config(frame_length=4, frame_step=0),
        lambda: sl.OverlapAdd.Config(frame_length=0, frame_step=1),
        lambda: sl.OverlapAdd.Config(frame_length=2, frame_step=4),
        lambda: sl.STFT.Config(frame_length=0, frame_step=1, fft_length=4),
        lambda: sl.STFT.Config(frame_length=4, frame_step=1, fft_length=0),
        lambda: sl.InverseSTFT.Config(
            frame_length=0, frame_step=1, fft_length=4
        ),
        lambda: sl.InverseSTFT.Config(
            frame_length=2, frame_step=4, fft_length=4
        ),
        lambda: sl.InverseSTFT.Config(
            frame_length=4,
            frame_step=2,
            fft_length=4,
            time_padding='reverse_causal',
        ),
        lambda: sl.Delay.Config(length=-1),
        lambda: sl.Lookahead.Config(length=-1),
        lambda: sl.FFT.Config(fft_length=0).make(),
        lambda: sl.IFFT.Config(frame_length=0).make(),
        lambda: sl.RFFT.Config(fft_length=0).make(),
        lambda: sl.IRFFT.Config(frame_length=0).make(),
        lambda: sl.DFT.Config(dft_length=0),
        lambda: sl.RDFT.Config(dft_length=0),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=0,
            sample_rate=16000.0,
            lower_edge_hertz=0.0,
            upper_edge_hertz=8000.0,
        ),
        lambda: sl.LinearToMelSpectrogram.Config(
            num_mel_bins=4,
            sample_rate=16000.0,
            lower_edge_hertz=4000.0,
            upper_edge_hertz=2000.0,
        ),
    )
    for builder in invalid_builders:
      with self.assertRaises(ValueError):
        obj = builder()
        if isinstance(obj, types.SequenceLayerConfig):
          obj = obj.make()
        if isinstance(obj, types.SequenceLayer):
          obj.bind({})

  def test_valid_rank2_and_zero_length_step_regressions(self):
    key = jax.random.PRNGKey(0)
    x_float = types.Sequence.from_values(jnp.ones((2, 4), dtype=jnp.float32))
    x_int = types.Sequence.from_values(jnp.ones((2, 4), dtype=jnp.int32))

    for cfg in (
        sl.Identity.Config(),
        sl.Delay.Config(length=1),
        sl.Lookahead.Config(length=1),
        sl.Dropout.Config(rate=0.0),
        sl.DenseShaped.Config(output_shape=(3,)),
        sl.SequenceAffine.Config(num_steps=4),
        sl.MaxPooling1D.Config(pool_size=2, padding='causal'),
        sl.AveragePooling1D.Config(pool_size=2, padding='causal'),
        sl.Frame.Config(frame_length=2, frame_step=1, padding='causal'),
        sl.STFT.Config(
            frame_length=2, frame_step=1, fft_length=2, time_padding='causal'
        ),
        sl.Squeeze.Config(axis=None),
        sl.Flatten.Config(),
        sl.CumulativeSumAcrossTime.Config(),
        sl.CumulativeAverageAcrossTime.Config(),
    ):
      layer = self.init_and_bind_layer(key, cfg.make(), x_float)
      y = layer.layer(x_float, training=False)
      self.assertEqual(y.shape[0], 2)

    for cfg in (
        sl.Embedding.Config(dimension=3, num_embeddings=8),
        sl.OneHot.Config(depth=8),
        sl.SequenceEmbedding.Config(
            dimension=3, num_embeddings_per_step=8, num_steps=4
        ),
    ):
      layer = self.init_and_bind_layer(key, cfg.make(), x_int)
      y = layer.layer(x_int, training=False)
      self.assertEqual(
          y.shape, (2, 4, 3 if not isinstance(layer, sl.OneHot) else 8)
      )

    # Zero-length step on CumulativeSumAcrossTime, CumulativeAverageAcrossTime,
    # and Lookahead.
    for cfg in (
        sl.CumulativeSumAcrossTime.Config(),
        sl.CumulativeAverageAcrossTime.Config(),
        sl.Lookahead.Config(length=2),
    ):
      layer = cfg.make().bind({})
      state = layer.get_initial_state(2, x_float.channel_spec, training=False)
      y_empty, next_state = layer.step(x_float[:, 0:0], state, training=False)
      self.assertEqual(y_empty.shape, (2, 0))
      jax.tree.map(self.assertAllEqual, state, next_state)

    # Zero-length GlobalReshape allows 0 in output_shape.
    zero_reshape = sl.GlobalReshape.Config(output_shape=(0, 16)).make().bind({})
    x_zero = types.Sequence.from_values(jnp.zeros((2, 0, 8), dtype=jnp.float32))
    y_zero = zero_reshape.layer(x_zero, training=False)
    self.assertEqual(y_zero.shape, (2, 0, 16))

  def test_dense_and_projected_attention_promote_integers_and_reject_bool(self):
    key = jax.random.PRNGKey(0)
    constants = _make_source_constants()
    dense_configs = (
        sl.Dense.Config(features=4),
        sl.DenseShaped.Config(output_shape=(4,)),
        sl.EinsumDense.Config('...a,ab->...b', (4,)),
    )
    attn_configs = (
        sl.attention.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        sl.attention.DotProductSelfAttentionV2.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        sl.attention.LocalDotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            block_size=2,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        sl.attention.StreamingDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        sl.attention.StreamingLocalDotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            block_size=2,
            max_past_horizon=4,
            max_future_horizon=0,
        ),
        sl.attention.BlockwiseDotProductSelfAttention.Config(
            block_size=2,
            num_heads=2,
            units_per_head=4,
            max_past_horizon_blocks=2,
            max_future_horizon_blocks=0,
        ),
        sl.attention.DotProductAttention.Config(
            source_name='source',
            num_heads=2,
            units_per_head=4,
            query_network=sl.ApplyRotaryPositionalEncoding.Config(
                max_wavelength=1e4
            ),
        ),
        sl.attention.MultiSourceDotProductAttention.Config(
            source_names=('source', 'source2'),
            num_heads=2,
            units_per_head=4,
            query_network=sl.ApplyRotaryPositionalEncoding.Config(
                max_wavelength=1e4
            ),
        ),
    )

    for cfg in dense_configs + attn_configs:
      is_attn = cfg in attn_configs
      bad_dtypes = (jnp.bool_, jnp.complex64) if is_attn else (jnp.bool_,)
      for bad_dtype in bad_dtypes:
        layer = cfg.make()
        x_bad = types.Sequence.from_values(jnp.ones((2, 4, 8), dtype=bad_dtype))
        with self.assertRaises(ValueError):
          layer.bind({}).get_output_dtype(bad_dtype, constants=constants)
        with self.assertRaises(ValueError):
          layer.init(key, x_bad, training=False, constants=constants)

      for int_dtype in (jnp.uint8, jnp.int32):
        x_int = types.Sequence.from_values(jnp.ones((2, 4, 8), dtype=int_dtype))
        bound = self.init_and_bind_layer(
            key, cfg.make(), x_int, constants=constants
        )
        self.assertEqual(
            bound.get_output_dtype(int_dtype, constants=constants), jnp.float32
        )
        y_layer = bound.layer(x_int, training=False, constants=constants)
        self.assertEqual(y_layer.dtype, jnp.float32)
        state = bound.get_initial_state(
            2, x_int.channel_spec, training=False, constants=constants
        )
        y_step, _ = bound.step(
            x_int, state, training=False, constants=constants
        )
        self.assertEqual(y_step.dtype, jnp.float32)

  def test_position_check_inputs_and_get_initial_state_validation(self):
    for layer in (
        sl.AddTimingSignal.Config(axes=0).make().bind({}),
        sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=1e4)
        .make()
        .bind({}),
        sl.AddPositionEmbedding.Config(max_positions=8, axes=0).make().bind({}),
    ):
      for bad_spec in (
          types.ShapeDType((), jnp.float32),
          types.ShapeDType((4,), jnp.int32),
      ):
        with self.assertRaises(ValueError):
          layer._check_inputs(bad_spec)
        with self.assertRaises(ValueError):
          layer.get_initial_state(2, bad_spec, training=False)


if __name__ == '__main__':
  test_utils.main()
