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

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, override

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
from sequence_layers.specs._src import zero_length_behaviors as spec

ZeroLengthCase = spec.ZeroLengthCase


@dataclasses.dataclass(frozen=True)
class _JaxZeroLengthCase(ZeroLengthCase):
  """`ZeroLengthCase` with JAX-only mesh context option."""

  use_mesh: bool = False


def _jax_case(
    name: str,
    config: sl.SequenceLayerConfig,
    *,
    input_spec: sl.ShapeDType = sl.ShapeDType((2, 8, 8), jnp.float32),
    constants_spec: Mapping[str, sl.ShapeDType] | None = None,
    test_physical_zero_length: bool = True,
    test_empty_step: bool = True,
    test_padding_invariance: bool = True,
    test_batching: bool = True,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    use_mesh: bool = False,
) -> _JaxZeroLengthCase:
  """Constructs a `_JaxZeroLengthCase` for a JAX-only layer config."""
  case_constants_spec: (
      dict[str, tuple[tuple[int, ...], spec.DTypeFn]] | None
  ) = None
  if constants_spec is not None:
    case_constants_spec = {
        k: (tuple(c_spec.shape), lambda _xp, dt=c_spec.dtype: dt)
        for k, c_spec in constants_spec.items()
    }
  return _JaxZeroLengthCase(
      name,
      lambda _sl, _xp, _nn: config,
      input_shape=tuple(input_spec.shape),
      input_dtype=lambda _xp: input_spec.dtype,
      constants_spec=case_constants_spec,
      test_physical_zero_length=test_physical_zero_length,
      test_empty_step=test_empty_step,
      test_padding_invariance=test_padding_invariance,
      test_batching=test_batching,
      rtol=rtol,
      atol=atol,
      use_mesh=use_mesh,
  )


def _make_jax_only_layer_cases() -> tuple[ZeroLengthCase, ...]:
  """Returns test cases for JAX-only `SequenceLayerConfig` classes."""
  shared_embedding = sl.Embedding.Config(
      num_embeddings=10, dimension=8, name='shared_embedding'
  ).make()

  return (
      # Simple / pointwise / structural JAX-only layers:
      _jax_case(
          'AddNoise',
          sl.AddNoise.Config(
              sampler=sl.NormalSampler(mean=0.0, stddev=1.0),
              training_only=True,
          ),
      ),
      _jax_case('Affine', sl.Affine.Config()),
      _jax_case(
          'ApplySharding',
          sl.ApplySharding.Config((None, 'data', 'model')),
          use_mesh=True,
      ),
      _jax_case('Argmax', sl.Argmax.Config()),
      _jax_case(
          'EinopsRearrange',
          sl.EinopsRearrange.Config('(c d) -> c d', {'c': 2}),
      ),
      _jax_case(
          'EmbeddingTranspose',
          sl.EmbeddingTranspose.Config(embedding=shared_embedding),
      ),
      _jax_case('Emit', sl.Emit.Config()),
      _jax_case(
          'GlobalEinopsRearrange',
          sl.GlobalEinopsRearrange.Config('(t k) c -> t (k c)', {'k': 2}),
          test_padding_invariance=False,
      ),
      _jax_case(
          'GlobalReshape',
          sl.GlobalReshape.Config((4, 16)),
          test_physical_zero_length=False,
          test_padding_invariance=False,
      ),
      _jax_case(
          'GlobalReshape_empty_time',
          sl.GlobalReshape.Config((0, 16)),
          input_spec=sl.ShapeDType((2, 0, 8), jnp.float32),
      ),
      _jax_case('GradientClipping', sl.GradientClipping.Config(1.0)),
      _jax_case('Max', sl.Max.Config()),
      _jax_case('Maximum', sl.Maximum.Config(1.0)),
      _jax_case('Mean', sl.Mean.Config()),
      _jax_case('Min', sl.Min.Config()),
      _jax_case('Minimum', sl.Minimum.Config(-1.0)),
      _jax_case('Mod', sl.Mod.Config(5.0)),
      _jax_case(
          'MoveAxis',
          sl.MoveAxis.Config(2, 3),
          input_spec=sl.ShapeDType((2, 8, 3, 4), jnp.float32),
      ),
      _jax_case('NamedEmit', sl.NamedEmit.Config('tap')),
      _jax_case('OptimizationBarrier', sl.OptimizationBarrier.Config()),
      _jax_case('PRelu', sl.PRelu.Config()),
      _jax_case('Power', sl.Power.Config(2)),
      _jax_case('Slice', sl.Slice.Config(slices=(4,))),
      _jax_case('Snake', sl.Snake.Config(separate_beta=True)),
      _jax_case('StopGradient', sl.StopGradient.Config()),
      _jax_case('Sum', sl.Sum.Config()),
      _jax_case(
          'SwapAxes',
          sl.SwapAxes.Config(2, 3),
          input_spec=sl.ShapeDType((2, 8, 3, 4), jnp.float32),
      ),
      # Dense JAX-only layers:
      _jax_case('DenseShaped', sl.DenseShaped.Config((3, 2))),
      # Normalization JAX-only layers:
      _jax_case(
          'InstanceNormalization',
          sl.InstanceNormalization.Config(cumulative=False),
      ),
      _jax_case(
          'InstanceNormalization_cumulative',
          sl.InstanceNormalization.Config(cumulative=True),
          test_empty_step=False,
      ),
      # Position JAX-only layers:
      _jax_case(
          'AddPositionEmbedding',
          sl.AddPositionEmbedding.Config(max_positions=16, mode='clip'),
      ),
      _jax_case(
          'ConcatPositionEmbedding',
          sl.ConcatPositionEmbedding.Config(
              max_positions=16, channels=4, mode='clip'
          ),
      ),
      _jax_case('ConcatTimingSignal', sl.ConcatTimingSignal.Config()),
      _jax_case(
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
      _jax_case(
          'CumulativeAverageAcrossTime',
          sl.CumulativeAverageAcrossTime.Config(),
          test_empty_step=False,
      ),
      _jax_case(
          'CumulativeSumAcrossTime',
          sl.CumulativeSumAcrossTime.Config(),
          test_empty_step=False,
      ),
      _jax_case('GRU', sl.GRU.Config(6), test_empty_step=False),
      _jax_case(
          'GRU_reset_before',
          sl.GRU.Config(6, reset_after=False),
          test_empty_step=False,
      ),
      _jax_case('LSTM', sl.LSTM.Config(6), test_empty_step=False),
      _jax_case('RGLRU', sl.RGLRU.Config(units=8, num_heads=2)),
      # Convolution JAX-only layers:
      _jax_case(
          'DynamicDepthwiseConv1D_kernel_name',
          sl.DynamicDepthwiseConv1D.Config(
              kernel_size=3,
              strides=1,
              padding='causal',
              kernel_name='kernel',
          ),
          constants_spec={'kernel': sl.ShapeDType((2, 8, 3, 4), jnp.float32)},
      ),
      _jax_case(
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
      _jax_case(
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
      _jax_case(
          'SeparableConv1D',
          sl.SeparableConv1D.Config(
              filters=6, kernel_size=3, strides=2, padding='causal'
          ),
      ),
      _jax_case(
          'SincFilter1D_causal',
          sl.SincFilter1D.Config(kernel_size=3, strides=2, padding='causal'),
      ),
      _jax_case(
          'SincFilter1D_valid',
          sl.SincFilter1D.Config(kernel_size=3, strides=2, padding='valid'),
      ),
      _jax_case(
          'SincFilter1D_same',
          sl.SincFilter1D.Config(kernel_size=3, strides=2, padding='same'),
      ),
      _jax_case(
          'SincFilter1DTranspose_causal',
          sl.SincFilter1DTranspose.Config(
              kernel_size=3, strides=2, padding='causal'
          ),
          test_empty_step=False,
      ),
      _jax_case(
          'SincFilter1DTranspose_valid',
          sl.SincFilter1DTranspose.Config(
              kernel_size=3, strides=2, padding='valid'
          ),
      ),
      # Pooling JAX-only layers:
      _jax_case(
          'AveragePooling3D',
          sl.AveragePooling3D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      _jax_case(
          'MaxPooling3D',
          sl.MaxPooling3D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      _jax_case(
          'MinPooling3D',
          sl.MinPooling3D.Config(
              pool_size=3,
              strides=2,
              time_padding='causal',
              spatial_padding=('same', 'same'),
          ),
          input_spec=sl.ShapeDType((2, 8, 3, 4, 4), jnp.float32),
      ),
      # DSP JAX-only layers:
      _jax_case('DFT', sl.DFT.Config(8)),
      _jax_case('DFT_magnitude', sl.DFT.Config(8, output_magnitude=True)),
      _jax_case('RDFT', sl.RDFT.Config(8)),
      _jax_case('RDFT_magnitude', sl.RDFT.Config(8, output_magnitude=True)),
      # Conditioning JAX-only layers:
      _jax_case(
          'NoiseConditioning',
          sl.NoiseConditioning.Config(
              noise_channel_shape=(6,),
              noise_sampler=sl.NormalSampler(mean=0.5, stddev=0.0),
              projection=sl.NoiseConditioning.Projection.LINEAR,
              combination=sl.NoiseConditioning.Combination.ADD,
          ),
      ),
      _jax_case(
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
      _jax_case('MaskedDense', sl.MaskedDense.Config(features=6, num_steps=16)),
      _jax_case(
          'MaskedDenseV2', sl.MaskedDenseV2.Config(features=6, num_steps=16)
      ),
      _jax_case('SequenceAffine', sl.SequenceAffine.Config(num_steps=16)),
      _jax_case(
          'SequenceDense', sl.SequenceDense.Config(features=6, num_steps=16)
      ),
      _jax_case(
          'SequenceEmbedding',
          sl.SequenceEmbedding.Config(
              dimension=6, num_embeddings_per_step=10, num_steps=16
          ),
          input_spec=sl.ShapeDType((2, 8), jnp.int32),
      ),
      # Attention JAX-only layers:
      _jax_case(
          'BlockwiseDotProductSelfAttention',
          sl.BlockwiseDotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              block_size=4,
              max_past_horizon_blocks=2,
              max_future_horizon_blocks=0,
          ),
      ),
      _jax_case(
          'DotProductSelfAttentionV2',
          sl.DotProductSelfAttentionV2.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
          ),
      ),
      _jax_case(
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
      _jax_case(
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
      # Combinators JAX-only layers:
      _jax_case(
          'Bidirectional',
          sl.Bidirectional.Config(
              forward=sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
              backward=sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
              combination=utils.CombinationMode.CONCAT,
          ),
      ),
      _jax_case(
          'Blockwise',
          sl.Blockwise.Config(
              child_layer=sl.LSTM.Config(8),
              block_size=2,
          ),
          test_empty_step=False,
      ),
      _jax_case(
          'CheckpointGradient',
          sl.CheckpointGradient.Config(layer=sl.Dense.Config(6)),
      ),
      _jax_case(
          'DenseMixtureOfExperts',
          sl.DenseMixtureOfExperts.Config(
              layers=[sl.Dense.Config(6), sl.Dense.Config(6)],
              router=sl.Dense.Config(2),
          ),
      ),
      _jax_case(
          'HyperConnection',
          sl.HyperConnection.Config(
              layers=[sl.Dense.Config(2)],
          ),
      ),
      _jax_case(
          'HyperConnection_hc',
          sl.HyperConnection.Config(
              layers=[sl.Dense.Config(2)],
              use_sinkhorn=False,
          ),
      ),
      _jax_case(
          'MixtureOfExperts',
          sl.MixtureOfExperts.Config(
              expert=sl.Dense.Config(6),
              num_experts=3,
              top_k=2,
              router=sl.Dense.Config(3),
          ),
      ),
      _jax_case(
          'MixtureOfExperts_capacity',
          sl.MixtureOfExperts.Config(
              expert=sl.Dense.Config(6),
              num_experts=3,
              top_k=2,
              router=sl.Dense.Config(3),
              capacity_factor=1.25,
          ),
      ),
      _jax_case(
          'MixtureOfExpertsMLP',
          sl.MixtureOfExpertsMLP.Config(
              num_experts=3,
              hidden_features=12,
              top_k=2,
              router=sl.Dense.Config(3),
              features=6,
          ),
      ),
      _jax_case(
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
      _jax_case(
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
      _jax_case(
          'Skip',
          sl.Skip.Config([
              sl.LayerNormalization.Config(),
              sl.Dense.Config(6),
          ]),
      ),
  )


_JAX_ONLY_LAYER_CASES = _make_jax_only_layer_cases()


class ZeroLengthSequenceTest(
    test_utils.SequenceLayerTest,
    spec.ZeroLengthBehaviorTest,
):
  """Tests all JAX layers with zero-length (mask-zero and time-zero) inputs."""

  _replicated_sharding: jax.sharding.NamedSharding | None = None

  @override
  def _run_zero_length_case(self, case: ZeroLengthCase) -> None:
    if isinstance(case, _JaxZeroLengthCase) and case.use_mesh:
      mesh = jax.sharding.Mesh(
          mesh_utils.create_device_mesh(
              (1, 1, 1, 1), devices=jax.local_devices()
          ),
          ('replica', 'data', 'seq', 'model'),
      )
      self._replicated_sharding = jax.sharding.NamedSharding(
          mesh, jax.sharding.PartitionSpec()
      )
      try:
        with sharding_lib.use_mesh(mesh):
          super()._run_zero_length_case(case)
      finally:
        self._replicated_sharding = None
    else:
      super()._run_zero_length_case(case)

  @override
  def _make_case_sequence(
      self,
      shape: tuple[int, ...],
      dtype: Any,
  ) -> sl.Sequence:
    seq = super()._make_case_sequence(shape, dtype)
    if self._replicated_sharding is None:
      return seq
    return jax.tree.map(
        lambda a: jax.device_put(a, self._replicated_sharding), seq
    )

  @override
  def _make_zero_mask(self, mask: jax.Array) -> jax.Array:
    # zeros_like keeps the mesh sharding of mask (needed by ApplySharding).
    return jnp.zeros_like(mask)

  @override
  def _as_numpy_array(self, value: Any) -> np.ndarray | None:
    if isinstance(value, (jax.Array, np.ndarray)):
      return np.asarray(value)
    return None

  @override
  def _array_leaves(self, tree: Any) -> Sequence[np.ndarray]:
    return [
        array
        for leaf in jax.tree.leaves(tree)
        if (array := self._as_numpy_array(leaf)) is not None
    ]

  @override
  def _assert_states_equal(self, actual: Any, expected: Any) -> None:
    def node_types(treedef: jax.tree_util.PyTreeDef) -> list[type[Any]]:
      if (node_data := treedef.node_data()) is None:
        return []
      found = [node_data[0]]
      for child in treedef.children():
        found.extend(node_types(child))
      return found

    actual_leaves, actual_treedef = jax.tree.flatten(actual)
    expected_leaves, expected_treedef = jax.tree.flatten(expected)
    self.assertEqual(actual_treedef, expected_treedef)
    # PyTreeDef equality treats Sequence and MaskedSequence as equal.
    self.assertEqual(node_types(actual_treedef), node_types(expected_treedef))
    for actual_leaf, expected_leaf in zip(
        actual_leaves, expected_leaves, strict=True
    ):
      super()._assert_states_equal(actual_leaf, expected_leaf)

  @override
  def _stream_synced_constant_types(self) -> tuple[type[Any], ...]:
    return (
        *super()._stream_synced_constant_types(),
        sl.DynamicDepthwiseConv1D,
        sl.SequenceConditioning,
    )

  @override
  def _backend_only_cases(self) -> tuple[ZeroLengthCase, ...]:
    return _JAX_ONLY_LAYER_CASES

  def _assert_vjp_finite(
      self,
      l: sl.SequenceLayer,
      x: sl.Sequence,
      constants: Mapping[str, Any],
  ) -> None:
    """Asserts finite VJPs of `l.layer` for a masked-ones cotangent on `x`."""

    def forward_fn(mdl: sl.SequenceLayer, seq: sl.Sequence):
      return mdl.layer(
          seq, training=False, constants=dict(constants)
      ).mask_invalid()

    y, vjp_fn = nn.vjp(forward_fn, l, x)
    dy_values = sl.Sequence(jnp.ones_like(y.values), y.mask).mask_invalid()
    params_grad, x_grad = vjp_fn(
        type(y)(dy_values.values, jnp.zeros_like(y.mask))
    )
    self.assertEqual(x_grad.shape, x.shape)
    self._assert_values_all_finite(params_grad)
    self._assert_values_all_finite(x_grad.values)

  @override
  def _check_logical_zero_extra(
      self,
      l: sl.SequenceLayer,
      x_zero_lengths: sl.Sequence,
      zero_mask: jax.Array,
      constants_zero: Mapping[str, Any],
  ) -> None:
    # Verify raw (unmasked) VJP gradients are also finite (no NaNs from 0/0).
    if jnp.issubdtype(x_zero_lengths.dtype, jnp.inexact):
      x_vjp = (
          sl.Sequence(jnp.ones_like(x_zero_lengths.values), zero_mask)
          if isinstance(l, sl.Log)
          else x_zero_lengths
      )
      self._assert_vjp_finite(l, x_vjp, constants_zero)

  @override
  def _check_physical_zero_extra(
      self,
      l: sl.SequenceLayer,
      x_empty: sl.Sequence,
      constants_empty: Mapping[str, Any],
  ) -> None:
    if jnp.issubdtype(x_empty.dtype, jnp.inexact):
      self._assert_vjp_finite(l, x_empty, constants_empty)

  @override
  def _step_flushed_sequence(
      self,
      l: sl.SequenceLayer,
      x_empty: sl.Sequence,
      x_flushed: sl.Sequence,
      constants_empty: Mapping[str, Any],
      constants_flushed: Mapping[str, Any],
      *,
      stream_constants: bool,
  ) -> tuple[sl.Sequence, Any]:
    s0 = l.get_initial_state(
        x_empty.shape[0],
        x_empty.channel_spec,
        training=False,
        constants=dict(constants_empty),
    )
    y_step_dyn, s_final, _ = utils.step_by_step_dynamic(
        l,
        x_flushed,
        training=False,
        initial_state=s0,
        constants=dict(constants_flushed),
        stream_constants=stream_constants,
    )
    return y_step_dyn, s_final

  @parameterized.named_parameters(
      (case.name, case) for case in _JAX_ONLY_LAYER_CASES
  )
  def test_jax_only_zero_length_sequences(self, case: ZeroLengthCase):
    self._run_zero_length_case(case)

  @parameterized.named_parameters(
      (
          'GmmAttention',
          sl.GmmAttention.Config(
              source_name='src',
              num_heads=2,
              units_per_head=4,
              num_components=3,
              monotonic=True,
          ),
          {'src': (2, 6, 8)},
          False,
      ),
      (
          'MultiSourceDotProductAttention',
          sl.MultiSourceDotProductAttention.Config(
              source_names=('src1', 'src2'), num_heads=2, units_per_head=4
          ),
          {'src1': (2, 6, 8), 'src2': (2, 4, 8)},
          True,
      ),
  )
  def test_zero_length_cross_attention_sources(
      self,
      config: sl.SequenceLayerConfig,
      source_shapes: Mapping[str, tuple[int, ...]],
      test_empty_source_time: bool,
  ):
    self._check_zero_length_sources(
        config, source_shapes, test_empty_source_time=test_empty_source_time
    )

  @override
  def _run_training_zero_length_case(self, case: ZeroLengthCase) -> None:
    key = jax.random.PRNGKey(99)
    x_init = self._make_case_sequence(
        case.input_shape, case.input_dtype(self.xp)
    )
    constants: dict[str, Any] = {}
    if case.constants_spec is not None:
      for name, (c_shape, c_dtype_fn) in case.constants_spec.items():
        constants[name] = self._make_case_sequence(c_shape, c_dtype_fn(self.xp))

    config = case.make_config(self.sl, self.xp, self.nn)
    l_module = config.make()
    variables = l_module.init(
        {'params': key, 'dropout': key, 'random': key},
        x_init,
        training=True,
        constants=constants,
    )
    is_stream_synced_constants = isinstance(
        l_module, self._stream_synced_constant_types()
    )

    # Logical zero-length (lengths == 0) in training mode, including unmasked
    # NaN values at invalid timesteps (DESIGN.md Rule 4) and VJP finiteness.
    zero_mask = self._make_zero_mask(x_init.mask)
    if is_stream_synced_constants:
      constants_zero = {
          k: sl.Sequence(v.values, self._make_zero_mask(v.mask)).mask_invalid()
          for k, v in constants.items()
      }
    else:
      constants_zero = constants
    x_zero = sl.Sequence(jnp.full_like(x_init.values, jnp.nan), zero_mask)
    y_zero, updated_vars = l_module.apply(
        variables,
        x_zero,
        training=True,
        constants=constants_zero,
        mutable=list(variables.keys()),
        rngs={'dropout': key, 'random': key},
        method=l_module.layer,
    )
    y_zero = y_zero.mask_invalid()
    self.verify_masked(y_zero)
    self._assert_values_all_finite(y_zero.values)
    self._assert_values_all_finite(updated_vars)
    if 'batch_stats' in variables:
      np.testing.assert_allclose(
          jax.tree.leaves(updated_vars['batch_stats']),
          jax.tree.leaves(variables['batch_stats']),
      )

    def train_loss_fn(params, seq_values, seq_mask, consts):
      seq = sl.Sequence(seq_values, seq_mask)
      out, _ = l_module.apply(
          {**variables, 'params': params}
          if 'params' in variables
          else variables,
          seq,
          training=True,
          constants=consts,
          mutable=[k for k in variables if k != 'params'],
          rngs={'dropout': key, 'random': key},
          method=l_module.layer,
      )
      return jnp.sum(out.mask_invalid().values)

    params_init = variables.get('params', {})
    grad_fn = jax.grad(train_loss_fn, argnums=(0, 1))
    for vjp_vals in (
        jnp.zeros_like(x_init.values),
        jnp.full_like(x_init.values, 1e20),
    ):
      params_grad, x_vals_grad = grad_fn(
          params_init, vjp_vals, zero_mask, constants_zero
      )
      # The masked loss is constant (0) on zero_mask, so gradients are zero.
      for grad in jax.tree.leaves((params_grad, x_vals_grad)):
        np.testing.assert_array_equal(grad, np.zeros_like(grad), strict=True)

    # Physical zero-length (time == 0) in training mode.
    x_empty = x_init[:, :0]
    constants_empty = (
        {k: v[:, :0] for k, v in constants.items()}
        if is_stream_synced_constants
        else constants
    )
    y_spec = l_module.bind(variables).get_output_spec(
        x_empty.channel_spec, constants=constants_empty
    )
    y_empty, updated_vars_empty = l_module.apply(
        variables,
        x_empty,
        training=True,
        constants=constants_empty,
        mutable=list(variables.keys()),
        rngs={'dropout': key, 'random': key},
        method=l_module.layer,
    )
    y_empty = y_empty.mask_invalid()
    self.assertEqual(y_empty.shape, (x_empty.shape[0], 0, *y_spec.shape))
    self._assert_values_all_finite(y_empty.values)
    self._assert_values_all_finite(updated_vars_empty)
    if 'batch_stats' in variables:
      np.testing.assert_allclose(
          jax.tree.leaves(updated_vars_empty['batch_stats']),
          jax.tree.leaves(variables['batch_stats']),
      )
    params_grad_empty, x_vals_grad_empty = grad_fn(
        params_init, x_empty.values, x_empty.mask, constants_empty
    )
    self.assertEqual(x_vals_grad_empty.shape, x_empty.shape)
    self._assert_values_all_finite(params_grad_empty)
    self._assert_values_all_finite(x_vals_grad_empty)

  @parameterized.named_parameters(
      (
          'AddNoise',
          sl.AddNoise.Config(
              sampler=sl.NormalSampler(mean=0.0, stddev=1.0),
              training_only=True,
          ),
      ),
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
  def test_jax_only_zero_length_training_mode_layers(
      self, config: sl.SequenceLayerConfig
  ):
    self._run_training_zero_length_case(
        _jax_case(
            type(config).__qualname__,
            config,
            input_spec=sl.ShapeDType((2, 6, 8), jnp.float32),
        )
    )


if __name__ == '__main__':
  test_utils.main()
