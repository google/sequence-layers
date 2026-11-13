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
"""Tests for Mixture of Experts (MoE) layers."""

import dataclasses
import functools
import math
from unittest import mock

from absl.testing import parameterized
import chex
import flax
import jax
import jax.experimental.mesh_utils  # Required for OSS.
import jax.numpy as jnp
import numpy as np
from sequence_layers.jax import combinators
from sequence_layers.jax import convolution
from sequence_layers.jax import dense
from sequence_layers.jax import meta
from sequence_layers.jax import normalization
from sequence_layers.jax import position
from sequence_layers.jax import recurrent
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import simple
from sequence_layers.jax import test_utils
from sequence_layers.jax import utils
from sequence_layers.jax._src import moe
from sequence_layers.jax._src import types


def setUpModule():
  try:
    chex.set_n_cpu_devices(4)
  except RuntimeError:
    pass


class _NoEmitsBiasLayer(types.Emitting, types.Stateless):
  """Test helper layer returning unmasked values and rejecting `*_with_emits`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    # Number of output channels.
    features: int
    # Constant value written to all timesteps (including invalid padding).
    bias_value: float = 3.0
    # Optional layer name.
    name: str | None = None

    def make(self) -> types.SequenceLayer:
      return _NoEmitsBiasLayer(self, name=self.name)

  config: Config

  @property
  def block_size(self) -> int:
    return 1

  @property
  def output_ratio(self):
    return 1

  def get_output_shape(self, input_shape, *, constants=None):
    del input_shape, constants
    return (self.config.features,)

  def get_output_dtype(self, input_dtype, *, constants=None):
    del input_dtype, constants
    return jnp.float32

  def layer(self, x_in, *, training, constants=None):
    del training, constants
    vals = jnp.full(
        x_in.shape[:2] + (self.config.features,),
        self.config.bias_value,
        dtype=jnp.float32,
    )
    return types.Sequence(vals, x_in.mask)

  def layer_with_emits(self, x_in, *, training, constants=None):
    raise AssertionError('layer_with_emits must not be called by layer()')

  def step(self, x_in, state, *, training, constants=None):
    return self.layer(x_in, training=training, constants=constants), state

  def step_with_emits(self, x_in, state, *, training, constants=None):
    raise AssertionError('step_with_emits must not be called by step()')


class MixtureOfExpertsTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      top_k=[1, 2],
      renormalize_weights=[False, True],
  )
  def test_dropless_contract(self, top_k, renormalize_weights):
    key = jax.random.PRNGKey(42)
    l = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(features=6, use_bias=True, name='expert'),
        num_experts=4,
        router=dense.Dense.Config(features=4, use_bias=False, name='router'),
        top_k=top_k,
        renormalize_weights=renormalize_weights,
        name='moe',
    ).make()
    x = test_utils.random_sequence(2, 5, 4, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.receptive_field, (0, 0))
    self.assertEqual(l.get_output_shape_for_sequence(x), (6,))

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'expert': {
                    'kernel': jnp.zeros((4, 4, 6), dtype=jnp.float32),
                    'bias': jnp.zeros((4, 6), dtype=jnp.float32),
                },
                'router': {
                    'kernel': jnp.zeros((4, 4), dtype=jnp.float32),
                },
            }
        },
    )

    self.verify_contract(l, x, training=False, grad_rtol=1e-4, grad_atol=1e-4)

  def test_matches_dense_moe_when_top_k_equals_num_experts(self):
    key = jax.random.PRNGKey(7)
    num_experts = 3
    sparse_moe = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(features=5, use_bias=True, name='expert'),
        num_experts=num_experts,
        router=dense.Dense.Config(
            features=num_experts, use_bias=True, name='router'
        ),
        top_k=num_experts,
        renormalize_weights=False,
        name='moe',
    ).make()
    dense_moe = moe.DenseMixtureOfExperts.Config(
        layers=[
            dense.Dense.Config(features=5, use_bias=True, name=f'expert_{i}')
            for i in range(num_experts)
        ],
        router=dense.Dense.Config(
            features=num_experts, use_bias=True, name='router'
        ),
        name='moe',
    ).make()

    x = test_utils.random_sequence(3, 4, 6, random_mask=True)
    sparse_vars = sparse_moe.init(key, x, training=False)
    unboxed_sparse = flax.core.meta.unbox(sparse_vars['params'])

    dense_params = {'router': unboxed_sparse['router']}
    for i in range(num_experts):
      dense_params[f'expert_{i}'] = jax.tree.map(
          lambda a, idx=i: a[idx], unboxed_sparse['expert']
      )

    def sparse_loss(params, x_vals):
      seq_x = types.Sequence(x_vals, x.mask)
      y, emits = sparse_moe.bind({'params': params}).layer_with_emits(
          seq_x, training=False
      )
      return jnp.sum(y.mask_invalid().values), (y, emits)

    def dense_loss(params, x_vals):
      seq_x = types.Sequence(x_vals, x.mask)
      y = dense_moe.bind({'params': params}).layer(seq_x, training=False)
      return jnp.sum(y.mask_invalid().values), y

    (s_loss, (s_y, s_emits)), (s_p_grad, s_x_grad) = jax.value_and_grad(
        sparse_loss, argnums=(0, 1), has_aux=True
    )(unboxed_sparse, x.values)
    (d_loss, d_y), (d_p_grad, d_x_grad) = jax.value_and_grad(
        dense_loss, argnums=(0, 1), has_aux=True
    )(dense_params, x.values)

    np.testing.assert_allclose(s_loss, d_loss, rtol=1e-5, atol=1e-5)
    self.assertSequencesClose(s_y, d_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_x_grad, d_x_grad, rtol=1e-5, atol=1e-5)
    for i in range(num_experts):
      np.testing.assert_allclose(
          s_p_grad['expert']['kernel'][i],
          d_p_grad[f'expert_{i}']['kernel'],
          rtol=1e-5,
          atol=1e-5,
      )
    self.assertEqual(float(s_emits['routing'].dropped_token_fraction), 0.0)

  def test_unselected_expert_weights_are_not_evaluated(self):
    # Poison Expert 2's weights with NaN; when all tokens route to Experts 0
    # and 1, dropless sparse dispatch never touches Expert 2 so outputs and
    # gradients remain completely finite.
    l = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(features=3, use_bias=False, name='expert'),
        num_experts=3,
        router=simple.Identity.Config(),
        top_k=2,
        renormalize_weights=True,
    ).make()

    logits = jnp.array(
        [[[3.0, 1.0, -5.0], [2.0, 4.0, -3.0]]], dtype=jnp.float32
    )
    x = types.Sequence.from_values(logits)
    variables = l.init(jax.random.PRNGKey(0), x, training=False)
    unboxed = flax.core.meta.unbox(variables['params'])
    poisoned_kernel = unboxed['expert']['kernel'].at[2].set(jnp.nan)
    poisoned_params = {'expert': {'kernel': poisoned_kernel}}

    y, x_grad = jax.value_and_grad(
        lambda x_vals: jnp.sum(
            l.bind({'params': poisoned_params})
            .layer(types.Sequence.from_values(x_vals), training=False)
            .values
        )
    )(logits)
    self.assertTrue(bool(jnp.all(jnp.isfinite(y))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(x_grad))))

  def test_sparse_gating_exact_values_and_switch_router_gradients(self):
    # 3 experts outputting e_0, e_1, e_2 when x[0, 0, 0] == ln(4).
    x0 = math.log(4.0)
    kernels = (
        jnp.stack([
            jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        ])
        / x0
    )
    # Logits [ln(4), ln(2), 0] -> exact softmax probs [4/7, 2/7, 1/7].
    logits = jnp.array([[[x0, math.log(2.0), 0.0]]], dtype=jnp.float32)
    params = {'expert': {'kernel': kernels}}
    x = types.Sequence.from_values(logits)

    hard_top1 = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(3, use_bias=False, name='expert'),
        num_experts=3,
        router=simple.Identity.Config(),
        top_k=1,
        renormalize_weights=True,
    ).make()
    init_vars = hard_top1.init(jax.random.PRNGKey(0), x, training=False)
    hard_vars = {
        'params': flax.core.meta.replace_boxed(init_vars['params'], params)
    }
    hard_out = hard_top1.bind(hard_vars).layer(x, training=False)
    np.testing.assert_allclose(
        hard_out.values[0, 0], np.array([1.0, 0.0, 0.0]), atol=1e-6
    )

    switch_top1 = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(3, use_bias=False, name='expert'),
        num_experts=3,
        router=dense.Dense.Config(3, use_bias=False, name='router'),
        top_k=1,
        renormalize_weights=False,
    ).make()
    sw_vars = switch_top1.init(jax.random.PRNGKey(1), x, training=False)
    router_grads = jax.grad(
        lambda p: jnp.sum(
            switch_top1.bind({'params': p}).layer(x, training=False).values
        )
    )(flax.core.meta.unbox(sw_vars['params']))['router']['kernel']
    self.assertTrue(bool(jnp.any(router_grads != 0.0)))

    switch_id = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(3, use_bias=False, name='expert'),
        num_experts=3,
        router=simple.Identity.Config(),
        top_k=1,
        renormalize_weights=False,
    ).make()
    sw_out = switch_id.bind(hard_vars).layer(x, training=False)
    np.testing.assert_allclose(
        sw_out.values[0, 0],
        np.array([4.0 / 7.0, 0.0, 0.0]),
        atol=1e-6,
    )

    renorm_top2 = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(3, use_bias=False, name='expert'),
        num_experts=3,
        router=simple.Identity.Config(),
        top_k=2,
        renormalize_weights=True,
    ).make()
    top2_out = renorm_top2.bind(hard_vars).layer(x, training=False)
    np.testing.assert_allclose(
        top2_out.values[0, 0],
        np.array([2.0 / 3.0, 1.0 / 3.0, 0.0]),
        atol=1e-6,
    )

  def test_emits_diagnostics_and_losses_exact_values(self):
    # 2 valid tokens + 1 masked padding token across E=2 experts, top_k=1:
    # Token 0: logits=[ln(3), 0] -> probs=[0.75, 0.25], top1=0, lse=ln(4)
    # Token 1: logits=[0, 0]     -> probs=[0.50, 0.50], top1=0, lse=ln(2)
    # Token 2 (masked): NaN logits -> ignored in all diagnostics and losses.
    # expert_load f = [1.0, 0.0]; mean_prob P = [0.625, 0.375]
    # load_balance_loss = 2 * (1.0 * 0.625 + 0.0 * 0.375) = 1.25
    # z_loss = 0.5 * (ln(4)^2 + ln(2)^2)
    # entropy = 0.5 * ((-0.75*ln(0.75) - 0.25*ln(0.25)) + ln(2))
    l = (
        moe.MixtureOfExperts.Config(
            expert=simple.Identity.Config(),
            num_experts=2,
            router=simple.Identity.Config(),
            top_k=1,
        )
        .make()
        .bind({})
    )
    vals = jnp.array(
        [[[math.log(3.0), 0.0], [0.0, 0.0], [jnp.nan, jnp.nan]]],
        dtype=jnp.float32,
    )
    mask = jnp.array([[True, True, False]])
    x = types.Sequence(vals, mask)
    _, emits = l.layer_with_emits(x, training=False)
    r = emits['routing']

    np.testing.assert_allclose(
        r.expert_load, np.array([1.0, 0.0]), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(float(r.load_balance_loss), 1.25, atol=1e-6)
    expected_z = 0.5 * (math.log(4.0) ** 2 + math.log(2.0) ** 2)
    np.testing.assert_allclose(float(r.z_loss), expected_z, atol=1e-6)
    h0 = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
    expected_entropy = 0.5 * (h0 + math.log(2.0))
    np.testing.assert_allclose(
        float(r.router_entropy), expected_entropy, atol=1e-6
    )
    np.testing.assert_allclose(float(r.max_expert_load), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(r.active_expert_fraction), 0.5, atol=1e-6)
    np.testing.assert_allclose(float(r.dropped_token_fraction), 0.0, atol=1e-6)

  def test_capacity_factor_dispatch_overflow_and_padding_invariance(self):
    key = jax.random.PRNGKey(19)
    # 4 valid tokens all prefer Expert 0; with E=4, top_k=1, capacity_factor=0.5
    # and B=1, T=4 -> capacity = max(1, ceil(4 * 1 / 4 * 0.5)) = 1, so only the
    # first token is dispatched and 3/4 choices are dropped.
    config_tight = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(features=4, use_bias=False, name='expert'),
        num_experts=4,
        router=simple.Identity.Config(),
        top_k=1,
        renormalize_weights=True,
        capacity_factor=0.5,
    )
    l_tight = config_tight.make()
    logits = jnp.array(
        [[
            [5.0, 1.0, 0.0, -1.0],
            [5.0, 1.0, 0.0, -1.0],
            [5.0, 1.0, 0.0, -1.0],
            [5.0, 1.0, 0.0, -1.0],
        ]],
        dtype=jnp.float32,
    )
    x = types.Sequence.from_values(logits)
    vars_tight = l_tight.init(key, x, training=False)
    bound_tight = l_tight.bind(vars_tight)
    self.assertFalse(bound_tight.supports_step)
    self.assertEqual(bound_tight.receptive_field, (-math.inf, math.inf))

    y_tight, emits_tight = bound_tight.layer_with_emits(x, training=False)
    routing = emits_tight['routing']
    self.assertIsInstance(routing, moe.MixtureOfExpertsEmits)
    np.testing.assert_array_equal(
        routing.dispatched_mask[0, :, 0],
        np.array([True, False, False, False]),
    )
    np.testing.assert_allclose(float(routing.dropped_token_fraction), 0.75)
    np.testing.assert_allclose(
        y_tight.values[0, 1:], np.zeros((3, 4)), atol=1e-7
    )
    self.assertTrue(bool(jnp.any(y_tight.values[0, 0] != 0.0)))

    # Leading masked NaN tokens must NOT consume Expert 0's capacity slot!
    padded_vals = jnp.concatenate(
        [jnp.full((1, 2, 4), jnp.nan, dtype=jnp.float32), logits[:, :2, :]],
        axis=1,
    )
    padded_mask = jnp.array([[False, False, True, True]])
    x_padded = types.Sequence(padded_vals, padded_mask)
    y_padded, emits_padded = l_tight.apply(
        vars_tight, x_padded, training=False, method=l_tight.layer_with_emits
    )
    np.testing.assert_allclose(
        y_padded.values[0, 2], y_tight.values[0, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        float(emits_padded['routing'].dropped_token_fraction), 0.5
    )

    # With ample capacity_factor=4.0 (no overflow), capacity dispatch matches
    # dropless dispatch exactly.
    l_ample = config_tight.copy(capacity_factor=4.0).make()
    l_dropless = config_tight.copy(capacity_factor=None).make()
    y_ample = l_ample.bind(vars_tight).layer(x, training=False)
    y_dropless = l_dropless.bind(vars_tight).layer(x, training=False)
    self.assertSequencesClose(y_ample, y_dropless, rtol=1e-6, atol=1e-6)

  @parameterized.parameters(((),), ((4,),), ((3, 5),))
  def test_composite_expert_and_channel_shapes(self, out_channel_shape):
    key = jax.random.PRNGKey(23)
    expert_config = combinators.Serial.Config([
        dense.Dense.Config(6),
        simple.GatedUnit.Config(
            feature_activation=None, gate_activation=jax.nn.silu
        ),
        dense.DenseShaped.Config(out_channel_shape),
    ])

    l = moe.MixtureOfExperts.Config(
        expert=expert_config,
        num_experts=3,
        router=dense.Dense.Config(3, name='router'),
        top_k=2,
        renormalize_weights=True,
    ).make()
    x = test_utils.random_sequence(2, 4, 3, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), out_channel_shape)
    y = self.verify_contract(
        l, x, training=False, grad_rtol=1e-4, grad_atol=1e-4
    )
    self.assertEqual(y.channel_shape, out_channel_shape)

  def test_repeat_expert(self):
    key = jax.random.PRNGKey(29)
    # Repeat uses nn.scan internally over axis 0; verify unlifting axis 0 in
    # MixtureOfExperts works with expert_mesh_axis and num_experts != repeats.
    repeat_moe = moe.MixtureOfExperts.Config(
        expert=combinators.Repeat.Config(
            dense.Dense.Config(4), num_repeats=2, name='repeat_expert'
        ),
        num_experts=3,
        top_k=2,
        router=dense.Dense.Config(3, name='router'),
        renormalize_weights=True,
        expert_mesh_axis='expert',
    ).make()
    x = test_utils.random_sequence(2, 4, 4, random_mask=True)
    repeat_moe = self.init_and_bind_layer(key, repeat_moe, x)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(repeat_moe.variables),
        {
            'params': {
                'repeat_expert': {
                    'child_layer': {
                        'kernel': jnp.zeros((3, 2, 4, 4), dtype=jnp.float32),
                        'bias': jnp.zeros((3, 2, 4), dtype=jnp.float32),
                    },
                },
                'router': {
                    'kernel': jnp.zeros((4, 3), dtype=jnp.float32),
                    'bias': jnp.zeros((3,), dtype=jnp.float32),
                },
            }
        },
    )
    self.verify_contract(
        repeat_moe, x, training=False, grad_rtol=1e-4, grad_atol=1e-4
    )

  def test_setup_param_expert(self):
    key = jax.random.PRNGKey(31)
    # Affine creates `scale` and `bias` inside `setup()`, exercising
    # `_call_on_single_expert` before `_run_experts_capacity` runs.
    config = moe.MixtureOfExperts.Config(
        expert=combinators.Serial.Config(
            [
                dense.Dense.Config(4, use_bias=False, name='proj'),
                simple.Affine.Config(
                    shape=(4,),
                    scale_sharding=('model',),
                    name='affine',
                ),
            ],
            name='serial_expert',
        ),
        num_experts=3,
        top_k=2,
        router=dense.Dense.Config(3, name='router'),
        renormalize_weights=True,
        expert_mesh_axis='expert',
    )
    x = test_utils.random_sequence(2, 4, 4, random_mask=True)
    bound = self.init_and_bind_layer(key, config.make(), x)
    affine_params = bound.variables['params']['serial_expert']['affine']
    self.assertIsInstance(affine_params['scale'], meta.Partitioned)
    self.assertEqual(
        affine_params['scale'].get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'model'),
    )
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(bound.variables),
        {
            'params': {
                'serial_expert': {
                    'proj': {
                        'kernel': jnp.zeros((3, 4, 4), dtype=jnp.float32),
                    },
                    'affine': {
                        'scale': jnp.zeros((3, 4), dtype=jnp.float32),
                        'bias': jnp.zeros((3, 4), dtype=jnp.float32),
                    },
                },
                'router': {
                    'kernel': jnp.zeros((4, 3), dtype=jnp.float32),
                    'bias': jnp.zeros((3,), dtype=jnp.float32),
                },
            }
        },
    )
    self.verify_contract(
        bound, x, training=False, grad_rtol=1e-4, grad_atol=1e-4
    )

    bound_cap = self.init_and_bind_layer(
        key, config.copy(capacity_factor=1.5).make(), x
    )
    self.verify_contract(
        bound_cap,
        x,
        training=False,
        test_batching=False,
        grad_rtol=1e-4,
        grad_atol=1e-4,
    )

  def test_none_receptive_field(self):
    x = test_utils.random_sequence(2, 4, 4, random_mask=True)

    class ZeroOutputLayer(types.StatelessPointwise):

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        features: int
        name: str | None = None

        def make(self) -> types.SequenceLayer:
          return ZeroOutputLayer(self, name=self.name)

      config: Config

      @property
      def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
        return {0: None}

      def get_output_shape(self, input_shape, *, constants=None):
        del input_shape, constants
        return (self.config.features,)

      def get_output_dtype(self, input_dtype, *, constants=None):
        del input_dtype, constants
        return jnp.float32

      def layer(self, x_in, *, training, constants=None):
        del training, constants
        vals = jnp.zeros(
            x_in.shape[:2] + (self.config.features,), dtype=jnp.float32
        )
        return types.Sequence(vals, x_in.mask).mask_invalid()

    zeros_moe = (
        moe.MixtureOfExperts.Config(
            expert=ZeroOutputLayer.Config(3),
            num_experts=2,
            top_k=1,
            router=ZeroOutputLayer.Config(2),
        )
        .make()
        .bind({})
    )
    self.assertIsNone(zeros_moe.receptive_field)
    self.verify_contract(zeros_moe, x, training=False)

  def test_step_emits_and_parallel_shared_expert(self):
    key = jax.random.PRNGKey(31)
    moe_config = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(4, name='expert'),
        num_experts=4,
        router=combinators.Serial.Config(
            [
                dense.Dense.Config(4),
                simple.Emit.Config(name='router_raw'),
            ],
            name='router',
        ),
        top_k=2,
        renormalize_weights=False,
        name='moe',
    )
    l = moe_config.make()

    x = test_utils.random_sequence(2, 6, 3, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    y_layer, layer_emits = l.layer_with_emits(x, training=False)
    self.assertEqual(set(layer_emits.keys()), {'routing', 'router', 'experts'})
    self.assertEqual(layer_emits['experts'], ())
    self.assertIn('router_raw', layer_emits['router'])
    self.assertEqual(
        l.get_initial_state(2, x.channel_spec, training=False), (((), ()), ())
    )

    y_static, _, static_emits = utils.step_by_step_static(
        l, x, training=False, with_emits=True
    )
    y_dyn, _, dyn_emits = utils.step_by_step_dynamic(
        l, x, training=False, with_emits=True
    )
    self.assertSequencesClose(y_layer, y_static, rtol=1e-5, atol=1e-5)
    self.assertSequencesClose(y_layer, y_dyn, rtol=1e-5, atol=1e-5)

    r_layer = layer_emits['routing']
    r_static = static_emits['routing']
    r_dyn = dyn_emits['routing']
    for prop in (
        'load_balance_loss',
        'z_loss',
        'router_entropy',
        'max_expert_load',
        'active_expert_fraction',
        'dropped_token_fraction',
    ):
      np.testing.assert_allclose(
          getattr(r_layer, prop),
          getattr(r_static, prop),
          rtol=1e-5,
          atol=1e-5,
      )
      np.testing.assert_allclose(
          getattr(r_layer, prop),
          getattr(r_dyn, prop),
          rtol=1e-5,
          atol=1e-5,
      )

    self.verify_contract(l, x, training=False, grad_rtol=1e-4, grad_atol=1e-4)

    # Shared experts compose via sl.Parallel with CombinationMode.ADD.
    with_shared = self.init_and_bind_layer(
        key,
        combinators.Parallel.Config(
            [moe_config, dense.Dense.Config(4, name='shared')],
            combination=utils.CombinationMode.ADD,
        ).make(),
        x,
    )
    self.verify_contract(
        with_shared, x, training=False, grad_rtol=1e-4, grad_atol=1e-4
    )

  def test_causal_router_blockwise_and_non_steppable(self):
    key = jax.random.PRNGKey(53)
    causal_moe = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(4),
        num_experts=3,
        top_k=1,
        router=combinators.Blockwise.Config(
            convolution.Conv1D.Config(
                filters=3, kernel_size=4, strides=1, padding='causal'
            ),
            block_size=2,
        ),
    ).make()
    x = test_utils.random_sequence(2, 6, 3, random_mask=True)
    causal_moe = self.init_and_bind_layer(key, causal_moe, x)
    self.assertEqual(causal_moe.block_size, 2)
    self.assertEqual(causal_moe.receptive_field, (-3, 0))
    self.verify_contract(
        causal_moe, x, training=False, grad_rtol=1e-4, grad_atol=1e-4
    )

    non_step_moe = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(4),
        num_experts=2,
        top_k=1,
        router=combinators.Serial.Config(
            [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(2)]
        ),
    ).make()
    non_step_moe = self.init_and_bind_layer(key, non_step_moe, x)
    self.assertFalse(non_step_moe.supports_step)
    self.verify_contract(non_step_moe, x, training=False)

  @parameterized.parameters(
      (jnp.float32, jnp.float32, jnp.float32, jnp.float32),
      (jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.bfloat16),
      (jnp.float32, jnp.bfloat16, jnp.float32, jnp.bfloat16),
      (jnp.float32, jnp.float16, jnp.bfloat16, jnp.float16),
      (jnp.float32, jnp.complex64, jnp.float32, jnp.complex64),
  )
  def test_dtype_promotion(
      self, input_dtype, expert_dtype, router_dtype, expected_dtype
  ):
    l = (
        moe.MixtureOfExperts.Config(
            expert=combinators.Serial.Config([
                simple.Cast.Config(expert_dtype),
                simple.Scale.Config(2.0),
            ]),
            num_experts=2,
            router=simple.Cast.Config(router_dtype),
            top_k=2,
            renormalize_weights=True,
        )
        .make()
        .bind({})
    )
    x = test_utils.random_sequence(2, 4, 2, dtype=input_dtype)
    y = l.layer(x, training=False)
    self.assertEqual(l.get_output_dtype(x.dtype), expected_dtype)
    self.assertEqual(y.dtype, expected_dtype)
    has_bf16 = jnp.bfloat16 in (input_dtype, expert_dtype, router_dtype)
    tol = 1e-2 if has_bf16 else 1e-3
    self.verify_contract(
        l, x, training=False, atol=tol, rtol=tol, grad_atol=tol, grad_rtol=tol
    )

  def test_jitter_noise_and_expert_sharding_metadata(self):
    key = jax.random.PRNGKey(71)
    l = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(
            4,
            kernel_sharding=('data', 'model'),
            bias_sharding=('model',),
            use_bias=True,
            name='expert',
        ),
        num_experts=3,
        top_k=1,
        router=dense.Dense.Config(3, name='router'),
        jitter_noise=0.25,
        expert_mesh_axis='expert',
    ).make()
    x = test_utils.random_sequence(2, 4, 5)
    # init with training=True succeeds without passing a 'dropout' RNG stream.
    variables = l.init(key, x, training=True)
    kernel_meta = variables['params']['expert']['kernel']
    bias_meta = variables['params']['expert']['bias']
    self.assertIsInstance(kernel_meta, meta.Partitioned)
    self.assertIsInstance(bias_meta, meta.Partitioned)
    self.assertEqual(kernel_meta.value.shape, (3, 5, 4))
    self.assertEqual(bias_meta.value.shape, (3, 4))
    self.assertEqual(
        kernel_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'data', 'model'),
    )
    self.assertEqual(
        bias_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'model'),
    )

    # Unsharded inner params (bias_sharding=None) remain unboxed jax.Arrays,
    # matching sl.Repeat.
    l_unsharded_bias = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(
            4, kernel_sharding=('data', 'model'), use_bias=True, name='expert'
        ),
        num_experts=3,
        top_k=1,
        router=dense.Dense.Config(3, name='router'),
        expert_mesh_axis='expert',
    ).make()
    vars_unsharded = l_unsharded_bias.init(key, x, training=False)
    self.assertIsInstance(vars_unsharded['params']['expert']['bias'], jax.Array)
    self.assertEqual(vars_unsharded['params']['expert']['bias'].shape, (3, 4))

    # Deterministic in eval mode; stochastic across keys in train mode.
    _, e_eval1 = l.apply(
        variables, x, training=False, method=l.layer_with_emits
    )
    _, e_eval2 = l.apply(
        variables, x, training=False, method=l.layer_with_emits
    )
    np.testing.assert_array_equal(
        e_eval1['routing'].router_logits,
        e_eval2['routing'].router_logits,
    )

    _, e_tr1 = l.apply(
        variables,
        x,
        training=True,
        rngs={'dropout': jax.random.PRNGKey(1)},
        method=l.layer_with_emits,
    )
    _, e_tr2 = l.apply(
        variables,
        x,
        training=True,
        rngs={'dropout': jax.random.PRNGKey(2)},
        method=l.layer_with_emits,
    )
    self.assertFalse(
        bool(
            jnp.array_equal(
                e_tr1['routing'].router_logits,
                e_tr2['routing'].router_logits,
            )
        )
    )

  def test_constants_isolation(self):

    class MutateConstantsLayer(types.PreservesType, types.StatelessPointwise):

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        name: str | None = None

        def make(self) -> types.SequenceLayer:
          return MutateConstantsLayer(self, name=self.name)

      config: Config

      def _mark(self, constants: types.Constants | None, tag: str) -> None:
        if constants is None or 'shared_scalar' not in constants:
          raise ValueError('missing shared_scalar constant')
        if tag in constants:
          raise ValueError(f'constant mutation leaked: {tag}')
        constants[tag] = jnp.ones(())

      def layer(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.Sequence:
        del training
        self._mark(constants, 'seen_layer')
        return x

    l = moe.MixtureOfExperts.Config(
        expert=MutateConstantsLayer.Config(name='expert'),
        num_experts=2,
        top_k=1,
        router=combinators.Serial.Config([
            MutateConstantsLayer.Config(),
            dense.Dense.Config(2),
        ]),
    ).make()

    x = test_utils.random_sequence(2, 3, 2)
    constants = {'shared_scalar': jnp.ones(())}
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(0), l, x, constants=constants
    )
    self.assertEqual(set(constants.keys()), {'shared_scalar'})

    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    l.layer(x, training=False, constants=constants)
    l.step(x, state, training=False, constants=constants)
    self.assertEqual(set(constants.keys()), {'shared_scalar'})

    # Sequence constants in shared model constants dicts are passed to the
    # router and filtered out before calling the sparse expert.
    seq_constants = {'shared_scalar': jnp.ones(()), 'cond': x}
    l.layer(x, training=False, constants=seq_constants)
    l.step(x, state, training=False, constants=seq_constants)
    self.assertEqual(set(seq_constants.keys()), {'shared_scalar', 'cond'})

    class ReadSeqConstantLayer(types.PreservesType, types.StatelessPointwise):

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        # Optional layer name.
        name: str | None = None

        def make(self) -> types.SequenceLayer:
          return ReadSeqConstantLayer(self, name=self.name)

      config: Config

      def layer(
          self,
          x_in: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.Sequence:
        del training
        assert constants is not None
        cond = constants['cond']
        return types.Sequence(x_in.values + cond.values, x_in.mask)

    # Router still receives Sequence constants.
    l_router_cond = self.init_and_bind_layer(
        jax.random.PRNGKey(1),
        moe.MixtureOfExperts.Config(
            expert=dense.Dense.Config(2),
            num_experts=2,
            top_k=1,
            router=combinators.Serial.Config([
                ReadSeqConstantLayer.Config(),
                dense.Dense.Config(2),
            ]),
        ).make(),
        x,
        constants={'cond': x},
    )
    l_router_cond.layer(x, training=False, constants={'cond': x})

  def test_empty_and_all_masked_sequences(self):
    key = jax.random.PRNGKey(89)
    l = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(4),
        num_experts=3,
        top_k=2,
        router=dense.Dense.Config(3),
    ).make()
    x_init = test_utils.random_sequence(2, 3, 5)
    variables = l.init(key, x_init, training=False)

    # Zero-length time axis (T=0).
    x_empty = types.Sequence(
        jnp.zeros((2, 0, 5), dtype=jnp.float32),
        jnp.zeros((2, 0), dtype=jnp.bool_),
    )
    y_empty, emits_empty = l.apply(
        variables, x_empty, training=False, method=l.layer_with_emits
    )
    self.assertEqual(y_empty.shape, (2, 0, 4))
    self.assertEqual(float(emits_empty['routing'].load_balance_loss), 0.0)
    self.assertEqual(float(emits_empty['routing'].z_loss), 0.0)
    self.assertEqual(float(emits_empty['routing'].router_entropy), 0.0)

    # Unmasked NaNs in invalid timesteps produce 0 outputs and 0 routing losses.
    x_nan_unmasked = types.Sequence(
        jnp.full((2, 4, 5), jnp.nan, dtype=jnp.float32),
        jnp.zeros((2, 4), dtype=jnp.bool_),
    )
    y_nan, emits_nan = l.apply(
        variables, x_nan_unmasked, training=False, method=l.layer_with_emits
    )
    np.testing.assert_array_equal(y_nan.values, jnp.zeros((2, 4, 4)))
    r_nan = emits_nan['routing']
    self.assertEqual(float(r_nan.load_balance_loss), 0.0)
    self.assertEqual(float(r_nan.z_loss), 0.0)
    self.assertEqual(float(r_nan.router_entropy), 0.0)
    self.assertEqual(float(r_nan.dropped_token_fraction), 0.0)

    # All-masked sequence produces 0 loss and finite parameter gradients.
    x_masked = x_nan_unmasked.mask_invalid()

    def total_loss(params):
      y, emits = l.apply(
          {'params': params},
          x_masked,
          training=False,
          method=l.layer_with_emits,
      )
      r = emits['routing']
      return (
          jnp.sum(y.values)
          + r.load_balance_loss
          + r.z_loss
          + r.router_entropy
          + r.dropped_token_fraction
      )

    loss_val, grads = jax.value_and_grad(total_loss)(
        flax.core.meta.unbox(variables['params'])
    )
    self.assertEqual(float(loss_val), 0.0)
    for leaf in jax.tree.leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_emits_bare_arrays_and_mask_invalid(self):
    direct_emits = moe.MixtureOfExpertsEmits(
        router_logits=jnp.array(
            [[[math.log(3.0), 0.0], [jnp.nan, jnp.nan]]], jnp.float32
        ),
        topk_indices=jnp.array([[[0], [1]]], jnp.int32),
        topk_weights=jnp.array([[[0.75], [jnp.nan]]], jnp.float32),
        dispatched_mask=jnp.array([[[True], [True]]], jnp.bool_),
        mask=jnp.array([[True, False]]),
    )
    self.assertLen(jax.tree.leaves(direct_emits), 5)
    np.testing.assert_allclose(
        direct_emits.router_probs,
        np.array([[[0.75, 0.25], [0.0, 0.0]]]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(direct_emits.load_balance_loss), 1.5, atol=1e-6
    )
    np.testing.assert_allclose(
        float(direct_emits.z_loss), math.log(4.0) ** 2, atol=1e-6
    )
    np.testing.assert_allclose(
        float(direct_emits.router_entropy),
        -0.75 * math.log(0.75) - 0.25 * math.log(0.25),
        atol=1e-6,
    )

    # Stacked 4D `[L=2, B=1, T=2, E=2]` emits (e.g. from scanning/vmapping over
    # layers) compute per-layer expert load `[L, E]` and layer-averaged losses.
    layer1_emits = moe.MixtureOfExpertsEmits(
        router_logits=jnp.array([[[0.0, 0.0], [0.0, 0.0]]], jnp.float32),
        topk_indices=jnp.array([[[1], [1]]], jnp.int32),
        topk_weights=jnp.array([[[0.5], [0.5]]], jnp.float32),
        dispatched_mask=jnp.array([[[True], [False]]], jnp.bool_),
        mask=jnp.array([[True, True]]),
    )
    stacked_emits = jax.tree.map(
        lambda a, b: jnp.stack([a, b], axis=0), direct_emits, layer1_emits
    )
    np.testing.assert_allclose(
        stacked_emits.expert_load,
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(stacked_emits.load_balance_loss),
        0.5 * (float(direct_emits.load_balance_loss) + 1.0),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(stacked_emits.z_loss),
        0.5 * (float(direct_emits.z_loss) + math.log(2.0) ** 2),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(stacked_emits.router_entropy),
        0.5 * (float(direct_emits.router_entropy) + math.log(2.0)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(stacked_emits.active_expert_fraction), 0.5, atol=1e-6
    )
    np.testing.assert_allclose(
        float(stacked_emits.dropped_token_fraction), 0.25, atol=1e-6
    )

  def test_mlp_separate_dense_initializers_and_repeat_emits(self):
    key = jax.random.PRNGKey(123)
    repeated_mlp = combinators.Repeat.Config(
        moe.MixtureOfExpertsMLP.Config(
            num_experts=3,
            hidden_features=4,
            top_k=2,
            router=dense.Dense.Config(3, use_bias=False, name='router'),
            gated=False,
            feature_activation=jax.nn.gelu,
            gate_activation=None,
            use_bias=True,
            dense1_kernel_init=flax.linen.initializers.constant(2.0),
            dense2_kernel_init=flax.linen.initializers.constant(0.25),
            dense1_bias_init=flax.linen.initializers.constant(-0.5),
            dense2_bias_init=flax.linen.initializers.constant(1.25),
            name='moe_mlp',
        ),
        num_repeats=2,
        name='repeat_moe',
    ).make()
    x = test_utils.random_sequence(2, 4, 5, random_mask=True)
    bound = self.init_and_bind_layer(key, repeated_mlp, x)
    unboxed = flax.core.meta.unbox(bound.variables)['params']['moe_mlp']
    np.testing.assert_allclose(unboxed['dense1']['kernel'], 2.0)
    np.testing.assert_allclose(unboxed['dense2']['kernel'], 0.25)
    np.testing.assert_allclose(unboxed['dense1']['bias'], -0.5)
    np.testing.assert_allclose(unboxed['dense2']['bias'], 1.25)
    self.verify_contract(
        bound, x, training=False, grad_rtol=1e-4, grad_atol=1e-4
    )

  def test_expert_output_mask_propagation(self):

    class MaskNegativeLayer(types.PreservesType, types.StatelessPointwise):

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        # Optional layer name.
        name: str | None = None

        def make(self) -> types.SequenceLayer:
          return MaskNegativeLayer(self, name=self.name)

      config: Config

      def layer(self, x_in, *, training, constants=None):
        del training, constants
        out_mask = jnp.logical_and(x_in.mask, x_in.values[..., 0] >= 0.0)
        vals = jnp.where(out_mask[..., None], x_in.values * 2.0, jnp.nan)
        return types.Sequence(vals, out_mask)

    x = types.Sequence(
        jnp.array([[[1.0, 2.0], [-1.0, 3.0], [4.0, 5.0]]], dtype=jnp.float32),
        jnp.array([[True, True, False]]),
    )
    dropless_config = moe.MixtureOfExperts.Config(
        expert=MaskNegativeLayer.Config(),
        num_experts=2,
        top_k=2,
        router=simple.Identity.Config(),
        renormalize_weights=True,
    )
    l_dropless = dropless_config.make().bind({})
    y_dropless = l_dropless.layer(x, training=False)
    np.testing.assert_array_equal(
        y_dropless.mask, np.array([[True, False, False]])
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(y_dropless.values))))
    np.testing.assert_allclose(
        y_dropless.values,
        np.array([[[2.0, 4.0], [0.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
        atol=1e-6,
    )
    y_step, _, _ = utils.step_by_step_static(l_dropless, x, training=False)
    self.assertSequencesClose(y_dropless, y_step)

    l_cap = dropless_config.copy(capacity_factor=2.0).make().bind({})
    y_cap = l_cap.layer(x, training=False)
    self.assertSequencesClose(y_dropless, y_cap)

    # Capacity-dropped valid tokens retain mask == True with zeroed values.
    x_overflow = types.Sequence.from_values(
        jnp.array([[[2.0, 1.0], [3.0, 1.0]]], dtype=jnp.float32)
    )
    l_overflow = (
        moe.MixtureOfExperts.Config(
            expert=MaskNegativeLayer.Config(),
            num_experts=2,
            top_k=1,
            router=simple.Identity.Config(),
            renormalize_weights=True,
            capacity_factor=0.5,
        )
        .make()
        .bind({})
    )
    y_overflow = l_overflow.layer(x_overflow, training=False)
    np.testing.assert_array_equal(y_overflow.mask, np.array([[True, True]]))
    np.testing.assert_allclose(y_overflow.values[0, 1], np.zeros((2,)))

  def test_stochastic_dropout_expert_rng_splitting(self):
    key = jax.random.PRNGKey(11)
    config = moe.MixtureOfExperts.Config(
        expert=combinators.Serial.Config([
            dense.Dense.Config(16, use_bias=False),
            simple.Dropout.Config(rate=0.5),
        ]),
        num_experts=2,
        top_k=2,
        router=dense.Dense.Config(2, use_bias=False, name='router'),
        renormalize_weights=True,
    )
    x_identical = types.Sequence.from_values(
        jnp.ones((2, 4, 3), dtype=jnp.float32)
    )
    for cap in (None, 2.0):
      l = config.copy(capacity_factor=cap).make()
      variables = l.init(key, x_identical, training=False)
      y_train = l.bind(
          variables, rngs={'dropout': jax.random.PRNGKey(99)}
      ).layer(x_identical, training=True)
      # Identical input tokens routed to the same experts must receive distinct
      # per-token/per-expert dropout masks rather than sharing a single RNG key.
      self.assertFalse(
          bool(jnp.allclose(y_train.values[0, 0], y_train.values[0, 1]))
      )

  def test_layer_and_step_skip_emits(self):
    x = test_utils.random_sequence(2, 3, 4, random_mask=True)
    no_emits_moe = self.init_and_bind_layer(
        jax.random.PRNGKey(13),
        moe.MixtureOfExperts.Config(
            expert=dense.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=_NoEmitsBiasLayer.Config(2, name='router'),
        ).make(),
        x,
    )
    x_unmasked = types.Sequence(
        jnp.ones((2, 3, 4), dtype=jnp.float32),
        jnp.array([[True, False, True], [False, True, False]]),
    )
    y_layer = no_emits_moe.layer(x_unmasked, training=False)
    np.testing.assert_array_equal(
        y_layer.values[~x_unmasked.mask],
        jnp.zeros((int(jnp.sum(~x_unmasked.mask)), 4), dtype=jnp.float32),
    )
    st = no_emits_moe.get_initial_state(
        2, x_unmasked.channel_spec, training=False
    )
    y_step, _ = no_emits_moe.step(x_unmasked[:, :1], st, training=False)
    np.testing.assert_array_equal(y_step.values[1, 0], jnp.zeros((4,)))

  def test_capacity_factor_step_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.MixtureOfExperts.Config(
            expert=dense.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=dense.Dense.Config(2),
            capacity_factor=1.0,
        ).make(),
        x,
    )
    with self.assertRaisesRegex(ValueError, 'does not support step'):
      l.step(x[:, :1], ((), ()), training=False)

  def test_non_steppable_router_step_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.MixtureOfExperts.Config(
            expert=dense.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=combinators.Serial.Config(
                [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(2)]
            ),
        ).make(),
        x,
    )
    state = l.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      l.step(x, state, training=False)

  def test_jitter_noise_step_training_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.MixtureOfExperts.Config(
            expert=dense.Dense.Config(4),
            num_experts=2,
            top_k=1,
            router=dense.Dense.Config(2),
            jitter_noise=0.1,
        ).make(),
        x,
    )
    state = l.get_initial_state(2, x.channel_spec, training=True)
    with self.assertRaisesRegex(ValueError, 'jitter_noise > 0'):
      l.step(x[:, :1], state, training=True)

  def test_expert_sequence_constant_filtered_raises(self):
    x = test_utils.random_sequence(2, 3, 2)
    with self.assertRaises(ValueError):
      moe.MixtureOfExperts.Config(
          expert=test_utils.AssertConstantsLayer.Config(
              expected_constant='cond'
          ),
          num_experts=2,
          top_k=1,
          router=dense.Dense.Config(2),
      ).make().init(
          jax.random.PRNGKey(0),
          x,
          training=False,
          constants={'cond': x},
      )

  def test_missing_top_k_rejected(self):
    with self.assertRaisesRegex(TypeError, r"missing.*'top_k'"):
      getattr(moe.MixtureOfExperts, 'Config')(
          expert=dense.Dense.Config(4),
          num_experts=2,
          router=dense.Dense.Config(2),
      )

  def test_missing_router_rejected(self):
    with self.assertRaisesRegex(TypeError, r"missing.*'router'"):
      getattr(moe.MixtureOfExperts, 'Config')(
          expert=dense.Dense.Config(4), num_experts=2, top_k=1
      )

  def test_non_positive_num_experts_rejected(self):
    with self.assertRaisesRegex(ValueError, 'num_experts must be positive'):
      moe.MixtureOfExperts.Config(
          expert=dense.Dense.Config(4),
          num_experts=0,
          top_k=1,
          router=dense.Dense.Config(1),
      )

  def test_top_k_exceeding_num_experts_rejected(self):
    with self.assertRaisesRegex(ValueError, '1 <= top_k <= num_experts'):
      moe.MixtureOfExperts.Config(
          expert=dense.Dense.Config(4),
          num_experts=2,
          top_k=3,
          router=dense.Dense.Config(2),
      )

  def test_non_positive_capacity_factor_rejected(self):
    with self.assertRaisesRegex(ValueError, 'capacity_factor must be positive'):
      moe.MixtureOfExperts.Config(
          expert=dense.Dense.Config(4),
          num_experts=2,
          top_k=1,
          router=dense.Dense.Config(2),
          capacity_factor=0.0,
      )

  def test_negative_jitter_noise_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'jitter_noise must be non-negative'
    ):
      moe.MixtureOfExperts.Config(
          expert=dense.Dense.Config(4),
          num_experts=2,
          top_k=1,
          router=dense.Dense.Config(2),
          jitter_noise=-0.1,
      )

  @parameterized.named_parameters(
      (
          'conv',
          lambda: convolution.Conv1D.Config(4, kernel_size=2, padding='causal'),
      ),
      ('rnn', lambda: recurrent.LSTM.Config(units=4)),
  )
  def test_non_pointwise_expert_rejected(self, make_expert_config):
    x = test_utils.random_sequence(2, 4, 2)
    l = moe.MixtureOfExperts.Config(
        expert=make_expert_config(),
        num_experts=2,
        top_k=1,
        router=dense.Dense.Config(2),
    ).make()
    with self.assertRaisesRegex(ValueError, 'pointwise in time'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_stateful_pointwise_expert_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = moe.MixtureOfExperts.Config(
        expert=position.AddTimingSignal.Config(
            only_advance_position_for_valid_timesteps=False
        ),
        num_experts=2,
        top_k=1,
        router=dense.Dense.Config(2),
    ).make()
    with self.assertRaisesRegex(ValueError, 'must be stateless'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_non_params_expert_collection_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = moe.MixtureOfExperts.Config(
        expert=normalization.BatchNormalization.Config(),
        num_experts=2,
        top_k=1,
        router=dense.Dense.Config(2),
    ).make()
    with self.assertRaisesRegex(
        ValueError, 'only supports stateless params variables'
    ):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_router_mismatched_time_shape_rejected(self):
    # Non-steppable 'valid'-padded router with T == kernel_size (output T=1)
    # must raise ValueError rather than silently broadcasting (B, 1) across T.
    x = test_utils.random_sequence(2, 3, 2)
    l = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(4),
        num_experts=2,
        top_k=1,
        router=convolution.Conv1D.Config(2, kernel_size=3, padding='valid'),
    ).make()
    with self.assertRaisesRegex(ValueError, 'Router output batch/time shape'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_router_wrong_channel_shape_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = moe.MixtureOfExperts.Config(
        expert=dense.Dense.Config(4),
        num_experts=3,
        top_k=1,
        router=dense.Dense.Config(2),
    ).make()
    with self.assertRaisesRegex(ValueError, 'Router output channel shape'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_router_non_floating_dtype_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    l = (
        moe.MixtureOfExperts.Config(
            expert=simple.Identity.Config(),
            num_experts=2,
            top_k=1,
            router=simple.Cast.Config(jnp.int32),
        )
        .make()
        .bind({})
    )
    with self.assertRaisesRegex(ValueError, 'Router output dtype'):
      l.get_output_dtype(x.dtype)

  def test_rate_changing_expert_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    with self.assertRaisesRegex(ValueError, 'output_ratio == 1'):
      moe.MixtureOfExperts.Config(
          expert=convolution.Conv1D.Config(
              4, kernel_size=1, strides=2, padding='causal_valid'
          ),
          num_experts=2,
          top_k=1,
          router=dense.Dense.Config(2),
      ).make().init(jax.random.PRNGKey(0), x, training=False)

  def test_nonzero_latency_expert_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    with self.assertRaisesRegex(ValueError, 'zero latency'):
      moe.MixtureOfExperts.Config(
          expert=convolution.Conv1D.Config(
              4, kernel_size=2, padding='reverse_causal'
          ),
          num_experts=2,
          top_k=1,
          router=dense.Dense.Config(2),
      ).make().init(jax.random.PRNGKey(0), x, training=False)

  def test_rate_changing_router_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    with self.assertRaisesRegex(ValueError, 'equal output ratios'):
      moe.MixtureOfExperts.Config(
          expert=dense.Dense.Config(4),
          num_experts=2,
          top_k=1,
          router=convolution.Conv1D.Config(
              2, kernel_size=1, strides=2, padding='causal_valid'
          ),
      ).make().init(jax.random.PRNGKey(0), x, training=False)

  def test_nonzero_latency_router_rejected(self):
    x = test_utils.random_sequence(2, 4, 2)
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      moe.MixtureOfExperts.Config(
          expert=dense.Dense.Config(4),
          num_experts=2,
          top_k=1,
          router=convolution.Conv1D.Config(
              2, kernel_size=2, padding='reverse_causal'
          ),
      ).make().init(jax.random.PRNGKey(0), x, training=False)


class MixtureOfExpertsMLPTest(test_utils.SequenceLayerTest):

  @parameterized.product(
      gated=[True, False],
      use_bias=[False, True],
      top_k=[1, 2],
  )
  def test_contract_variants(self, gated, use_bias, top_k):
    key = jax.random.PRNGKey(99)
    config = moe.MixtureOfExpertsMLP.Config(
        num_experts=4,
        hidden_features=8,
        features=6,
        top_k=top_k,
        router=dense.Dense.Config(4, name='router'),
        renormalize_weights=(top_k > 1),
        gated=gated,
        feature_activation=None if gated else jax.nn.silu,
        gate_activation=jax.nn.silu if gated else None,
        use_bias=use_bias,
    )
    config = config.copy()
    l = config.make()
    x = test_utils.random_sequence(2, 5, 4, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.get_output_shape_for_sequence(x), (6,))
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

    dense1_dim = 16 if gated else 8
    dense1_params = {'kernel': jnp.zeros((4, 4, dense1_dim), dtype=jnp.float32)}
    dense2_params = {'kernel': jnp.zeros((4, 8, 6), dtype=jnp.float32)}
    if use_bias:
      dense1_params['bias'] = jnp.zeros((4, dense1_dim), dtype=jnp.float32)
      dense2_params['bias'] = jnp.zeros((4, 6), dtype=jnp.float32)
    expected_params = {
        'dense1': dense1_params,
        'dense2': dense2_params,
        'router': {
            'kernel': jnp.zeros((4, 4), dtype=jnp.float32),
            'bias': jnp.zeros((4,), dtype=jnp.float32),
        },
    }
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {'params': expected_params},
    )

    self.verify_contract(l, x, training=False, grad_rtol=1e-4, grad_atol=1e-4)

  @parameterized.parameters(
      (True, None, jax.nn.silu),
      (True, jax.nn.tanh, jax.nn.sigmoid),
      (True, None, None),
      (False, jax.nn.silu, None),
      (False, None, None),
  )
  def test_numerical_and_gradient_equivalence_with_general_moe(
      self, gated, feature_activation, gate_activation
  ):
    key = jax.random.PRNGKey(1234)
    num_experts, in_dim, hidden_dim, out_dim, top_k = 4, 5, 7, 6, 2
    bias_init = jax.nn.initializers.normal(stddev=0.5)

    mlp_moe = moe.MixtureOfExpertsMLP.Config(
        num_experts=num_experts,
        hidden_features=hidden_dim,
        features=out_dim,
        router=dense.Dense.Config(
            num_experts, use_bias=True, bias_init=bias_init, name='router'
        ),
        top_k=top_k,
        renormalize_weights=True,
        gated=gated,
        feature_activation=feature_activation,
        gate_activation=gate_activation,
        use_bias=True,
        dense1_bias_init=bias_init,
        dense2_bias_init=bias_init,
    ).make()

    if gated:
      expert_config = combinators.Serial.Config(
          [
              dense.Dense.Config(
                  2 * hidden_dim,
                  use_bias=True,
                  bias_init=bias_init,
                  name='dense1',
              ),
              simple.GatedUnit.Config(
                  feature_activation=feature_activation,
                  gate_activation=gate_activation,
                  interleave=True,
              ),
              dense.Dense.Config(
                  out_dim, use_bias=True, bias_init=bias_init, name='dense2'
              ),
          ],
          name='expert',
      )
    else:
      expert_config = combinators.Serial.Config(
          [
              dense.Dense.Config(
                  hidden_dim,
                  use_bias=True,
                  bias_init=bias_init,
                  activation=feature_activation,
                  name='dense1',
              ),
              dense.Dense.Config(
                  out_dim, use_bias=True, bias_init=bias_init, name='dense2'
              ),
          ],
          name='expert',
      )

    gen_moe = moe.MixtureOfExperts.Config(
        expert=expert_config,
        num_experts=num_experts,
        router=dense.Dense.Config(
            num_experts, use_bias=True, bias_init=bias_init, name='router'
        ),
        top_k=top_k,
        renormalize_weights=True,
    ).make()

    x = test_utils.random_sequence(3, 4, in_dim, random_mask=True)
    mlp_vars = mlp_moe.init(key, x, training=False)
    mlp_params = flax.core.meta.unbox(mlp_vars['params'])

    gen_init_vars = gen_moe.init(key, x, training=False)
    raw_gen_params = {
        'router': mlp_params['router'],
        'expert': {
            'dense1': mlp_params['dense1'],
            'dense2': mlp_params['dense2'],
        },
    }
    boxed_gen_params = flax.core.meta.replace_boxed(
        gen_init_vars['params'], raw_gen_params
    )

    def mlp_loss(p, x_vals):
      seq_x = types.Sequence(x_vals, x.mask)
      y, emits = mlp_moe.bind({'params': p}).layer_with_emits(
          seq_x, training=False
      )
      r = emits['routing']
      return jnp.sum(y.values) + 0.1 * r.load_balance_loss + 0.05 * r.z_loss, y

    def gen_loss(p, x_vals):
      seq_x = types.Sequence(x_vals, x.mask)
      y, emits = gen_moe.bind({'params': p}).layer_with_emits(
          seq_x, training=False
      )
      r = emits['routing']
      return jnp.sum(y.values) + 0.1 * r.load_balance_loss + 0.05 * r.z_loss, y

    (m_loss, m_y), (m_p_grad, m_x_grad) = jax.value_and_grad(
        mlp_loss, argnums=(0, 1), has_aux=True
    )(mlp_params, x.values)
    (g_loss, g_y), (g_p_grad, g_x_grad) = jax.value_and_grad(
        gen_loss, argnums=(0, 1), has_aux=True
    )(boxed_gen_params, x.values)
    g_p_grad = flax.core.meta.unbox(g_p_grad)

    np.testing.assert_allclose(m_loss, g_loss, rtol=1e-5, atol=1e-5)
    self.assertSequencesClose(m_y, g_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m_x_grad, g_x_grad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        m_p_grad['dense1']['kernel'],
        g_p_grad['expert']['dense1']['kernel'],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        m_p_grad['dense1']['bias'],
        g_p_grad['expert']['dense1']['bias'],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        m_p_grad['dense2']['kernel'],
        g_p_grad['expert']['dense2']['kernel'],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        m_p_grad['dense2']['bias'],
        g_p_grad['expert']['dense2']['bias'],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        m_p_grad['router']['kernel'],
        g_p_grad['router']['kernel'],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        m_p_grad['router']['bias'],
        g_p_grad['router']['bias'],
        rtol=1e-5,
        atol=1e-5,
    )

  def test_mixed_precision_fp32_router_preserves_bf16_output(self):
    key = jax.random.PRNGKey(314)
    l = moe.MixtureOfExpertsMLP.Config(
        num_experts=4,
        hidden_features=8,
        features=6,
        router=dense.Dense.Config(
            4,
            compute_dtype=jnp.float32,
            param_dtype=jnp.float32,
            name='router',
        ),
        top_k=2,
        renormalize_weights=True,
        compute_dtype=jnp.bfloat16,
        param_dtype=jnp.float32,
    ).make()

    x = test_utils.random_sequence(2, 4, 6, dtype=jnp.bfloat16)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_dtype(jnp.bfloat16), jnp.bfloat16)
    y, emits = l.layer_with_emits(x, training=False)
    self.assertEqual(y.dtype, jnp.bfloat16)
    self.assertEqual(emits['routing'].router_probs.dtype, jnp.float32)
    self.verify_contract(
        l,
        x,
        training=False,
        atol=2e-2,
        rtol=2e-2,
        grad_atol=5e-2,
        grad_rtol=5e-2,
    )

  def test_sharding_metadata_and_kernel_scaling(self):
    config = moe.MixtureOfExpertsMLP.Config(
        num_experts=16,
        hidden_features=64,
        features=32,
        top_k=2,
        router=dense.Dense.Config(16, name='router'),
        use_bias=True,
        dense1_kernel_sharding=[['expert', 'fsdp'], 'data', 'model'],
        dense2_kernel_sharding=['expert', 'model', 'data'],
        dense1_bias_sharding=['expert', 'model'],
        dense2_bias_sharding=['expert', 'data'],
    )
    self.assertTrue(config.gated)
    self.assertIsNone(config.feature_activation)
    self.assertIs(config.gate_activation, jax.nn.silu)
    self.assertTrue(config.projectable)
    self.assertEqual(config.dense1_name, 'dense1')
    self.assertEqual(config.dense2_name, 'dense2')
    self.assertEqual(config, config.copy())
    self.assertEqual(hash(config), hash(config.copy()))
    self.assertIsInstance(config.dense1_kernel_sharding, tuple)
    assert config.dense1_kernel_sharding is not None
    self.assertIsInstance(config.dense1_kernel_sharding[0], tuple)

    l = config.make()
    x = test_utils.random_sequence(2, 3, 64)
    with mock.patch.object(
        utils, 'shard_initializer', wraps=utils.shard_initializer
    ) as spy_shard_init:
      variables = l.init(jax.random.PRNGKey(0), x, training=False)
    projectable_flags = [
        call.kwargs.get('projectable') for call in spy_shard_init.call_args_list
    ]
    self.assertIn(True, projectable_flags)

    dense1_meta = variables['params']['dense1']['kernel']
    dense2_meta = variables['params']['dense2']['kernel']
    dense1_bias_meta = variables['params']['dense1']['bias']
    dense2_bias_meta = variables['params']['dense2']['bias']
    self.assertEqual(dense1_meta.value.shape, (16, 64, 128))
    self.assertEqual(dense2_meta.value.shape, (16, 64, 32))
    self.assertEqual(
        dense1_meta.get_partition_spec(),
        jax.sharding.PartitionSpec(('expert', 'fsdp'), 'data', 'model'),
    )
    self.assertEqual(
        dense2_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'model', 'data'),
    )
    self.assertEqual(
        dense1_bias_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'model'),
    )
    self.assertEqual(
        dense2_bias_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'data'),
    )

    # Verify per-expert lecun_normal variance is ~1/fan_in (1/64 = 0.015625),
    # NOT shrunk by 1/num_experts (1/1024 = 0.000976).
    empirical_var = float(jnp.var(dense1_meta.value))
    self.assertAlmostEqual(empirical_var, 1.0 / 64.0, delta=0.004)

  def test_custom_projection_names(self):
    key = jax.random.PRNGKey(77)
    l = moe.MixtureOfExpertsMLP.Config(
        num_experts=3,
        hidden_features=8,
        features=6,
        top_k=2,
        router=dense.Dense.Config(3, name='router'),
        use_bias=True,
        dense1_name='ffn_layer1',
        dense2_name='ffn_layer2',
    ).make()
    x = test_utils.random_sequence(2, 4, 5, random_mask=True)
    l = self.init_and_bind_layer(key, l, x)
    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'ffn_layer1': {
                    'kernel': jnp.zeros((3, 5, 16), dtype=jnp.float32),
                    'bias': jnp.zeros((3, 16), dtype=jnp.float32),
                },
                'ffn_layer2': {
                    'kernel': jnp.zeros((3, 8, 6), dtype=jnp.float32),
                    'bias': jnp.zeros((3, 6), dtype=jnp.float32),
                },
                'router': {
                    'kernel': jnp.zeros((5, 3), dtype=jnp.float32),
                    'bias': jnp.zeros((3,), dtype=jnp.float32),
                },
            }
        },
    )
    self.verify_contract(l, x, training=False, grad_rtol=1e-4, grad_atol=1e-4)

  def test_gradient_flow_with_aux_and_z_loss(self):
    key = jax.random.PRNGKey(555)
    l = moe.MixtureOfExpertsMLP.Config(
        num_experts=4,
        hidden_features=12,
        features=6,
        top_k=1,
        router=dense.Dense.Config(4, use_bias=False, name='router'),
        renormalize_weights=True,
        gated=True,
    ).make()
    x = test_utils.random_sequence(2, 4, 6, random_mask=True)
    variables = l.init(key, x, training=True)

    def loss_fn(params):
      out, emits = l.apply(
          {'params': params},
          x,
          training=True,
          method=l.layer_with_emits,
      )
      routing = emits['routing']
      return (
          jnp.sum(out.values)
          + 0.1 * routing.load_balance_loss
          + 0.01 * routing.z_loss
      )

    grads = jax.grad(loss_fn)(flax.core.meta.unbox(variables['params']))
    self.assertTrue(bool(jnp.any(grads['dense1']['kernel'] != 0.0)))
    self.assertTrue(bool(jnp.any(grads['dense2']['kernel'] != 0.0)))
    # Even with top_k=1 and renormalize_weights=True, load_balance_loss + z_loss
    # provide nonzero gradients to the router!
    self.assertTrue(bool(jnp.any(grads['router']['kernel'] != 0.0)))

  def test_empty_and_all_masked_sequences(self):
    x_init = test_utils.random_sequence(2, 3, 5)
    l_bf16 = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            top_k=1,
            router=dense.Dense.Config(2, name='router'),
            features=3,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            precision=jax.lax.Precision.HIGHEST,
        ).make(),
        x_init,
    )
    self.assertEqual(l_bf16.get_output_dtype(x_init.dtype), jnp.bfloat16)

    l = moe.MixtureOfExpertsMLP.Config(
        num_experts=2,
        hidden_features=4,
        top_k=1,
        router=dense.Dense.Config(2, name='router'),
        features=3,
    ).make()
    variables = l.init(jax.random.PRNGKey(0), x_init, training=False)
    x_empty = types.Sequence(
        jnp.zeros((2, 0, 5), dtype=jnp.float32),
        jnp.zeros((2, 0), dtype=jnp.bool_),
    )
    y_empty, emits_empty = l.apply(
        variables, x_empty, training=False, method=l.layer_with_emits
    )
    self.assertEqual(y_empty.shape, (2, 0, 3))
    self.assertEqual(float(emits_empty['routing'].dropped_token_fraction), 0.0)

    # Unmasked NaNs in invalid timesteps produce 0 outputs and 0 routing losses.
    x_nan_unmasked = types.Sequence(
        jnp.full((2, 4, 5), jnp.nan, dtype=jnp.float32),
        jnp.zeros((2, 4), dtype=jnp.bool_),
    )
    y_nan, emits_nan = l.apply(
        variables, x_nan_unmasked, training=False, method=l.layer_with_emits
    )
    np.testing.assert_array_equal(y_nan.values, jnp.zeros((2, 4, 3)))
    self.assertEqual(float(emits_nan['routing'].load_balance_loss), 0.0)
    self.assertEqual(float(emits_nan['routing'].z_loss), 0.0)

    # All-masked sequence produces 0 loss and finite parameter gradients.
    x_masked = x_nan_unmasked.mask_invalid()
    loss_val, grads = jax.value_and_grad(
        lambda p: jnp.sum(
            l.bind({'params': p}).layer(x_masked, training=False).values
        )
    )(flax.core.meta.unbox(variables['params']))
    self.assertEqual(float(loss_val), 0.0)
    for leaf in jax.tree.leaves(grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))

  def test_expert_gated_kernel_init_interleaves_feature_and_gate(self):
    def _deterministic_2d_init(key, shape, dtype=jnp.float32):
      offset = jax.random.randint(key, (), 0, 1000).astype(dtype)
      base = jnp.arange(math.prod(shape), dtype=dtype).reshape(shape)
      return base + offset * 100.0

    key = jax.random.PRNGKey(42)
    num_experts, fan_in, hidden = 3, 2, 4
    kernel = moe._expert_gated_kernel_init(_deterministic_2d_init)(
        key, (num_experts, fan_in, 2 * hidden), jnp.float32
    )
    key_feature, key_gate = jax.random.split(key)
    expected_feature = jax.vmap(
        lambda k: _deterministic_2d_init(k, (fan_in, hidden), jnp.float32)
    )(jax.random.split(key_feature, num_experts))
    expected_gate = jax.vmap(
        lambda k: _deterministic_2d_init(k, (fan_in, hidden), jnp.float32)
    )(jax.random.split(key_gate, num_experts))
    np.testing.assert_array_equal(kernel[:, :, 0::2], expected_feature)
    np.testing.assert_array_equal(kernel[:, :, 1::2], expected_gate)

  @parameterized.named_parameters(
      ('zero_experts', dict(num_experts=0, top_k=1), 'num_experts must be'),
      ('zero_top_k', dict(num_experts=2, top_k=0), '1 <= top_k <= num_experts'),
      (
          'top_k_exceeds_experts',
          dict(num_experts=2, top_k=3),
          '1 <= top_k <= num_experts',
      ),
      (
          'negative_jitter',
          dict(num_experts=2, top_k=1, jitter_noise=-0.1),
          'jitter_noise must be non-negative',
      ),
  )
  def test_invalid_common_moe_config_rejected(self, kwargs, expected_msg):
    with self.assertRaisesRegex(ValueError, expected_msg):
      moe.MixtureOfExpertsMLP.Config(
          hidden_features=4,
          router=dense.Dense.Config(2),
          **kwargs,
      )

  @parameterized.parameters(
      (('data',),),
      (('data', 'model'),),
      (('a', 'b', 'c', 'd'),),
  )
  def test_activation_sharding_wrong_length_rejected(self, bad_sharding):
    with self.assertRaisesRegex(
        ValueError, 'activation_sharding must have length 3'
    ):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          activation_sharding=bad_sharding,
      )

  def test_missing_top_k_rejected(self):
    with self.assertRaisesRegex(TypeError, r"missing.*'top_k'"):
      getattr(moe.MixtureOfExpertsMLP, 'Config')(
          num_experts=2,
          hidden_features=4,
          router=dense.Dense.Config(2),
      )

  def test_missing_router_rejected(self):
    with self.assertRaisesRegex(TypeError, r"missing.*'router'"):
      getattr(moe.MixtureOfExpertsMLP, 'Config')(
          num_experts=2, hidden_features=4, top_k=1
      )

  def test_non_positive_hidden_features_rejected(self):
    with self.assertRaisesRegex(ValueError, 'hidden_features must be positive'):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=0,
          top_k=1,
          router=dense.Dense.Config(2),
      )

  def test_non_positive_features_rejected(self):
    with self.assertRaisesRegex(ValueError, 'features must be positive'):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          features=0,
      )

  def test_gate_activation_with_ungated_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'gate_activation must be None when gated=False'
    ):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          gated=False,
      )

  def test_empty_dense1_name_rejected(self):
    with self.assertRaisesRegex(ValueError, 'dense1_name must be non-empty'):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          dense1_name='',
      )

  def test_empty_dense2_name_rejected(self):
    with self.assertRaisesRegex(ValueError, 'dense2_name must be non-empty'):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          dense2_name='',
      )

  def test_duplicate_dense1_and_dense2_name_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'dense1_name and dense2_name must be distinct'
    ):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          dense1_name='proj',
          dense2_name='proj',
      )

  def test_dense1_kernel_sharding_wrong_length_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'dense1_kernel_sharding must have length 3'
    ):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          dense1_kernel_sharding=('data', 'model'),
      )

  def test_dense1_bias_sharding_wrong_length_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'dense1_bias_sharding must have length 2'
    ):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          dense1_bias_sharding=('expert', 'data', 'model'),
      )

  def test_rate_changing_router_rejected(self):
    x_init = test_utils.random_sequence(2, 3, 5)
    with self.assertRaisesRegex(ValueError, 'equal output ratios'):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=convolution.Conv1D.Config(
              2, kernel_size=1, strides=2, padding='causal_valid'
          ),
      ).make().init(jax.random.PRNGKey(0), x_init, training=False)

  def test_nonzero_latency_router_rejected(self):
    x_init = test_utils.random_sequence(2, 3, 5)
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=convolution.Conv1D.Config(
              2, kernel_size=2, padding='reverse_causal'
          ),
      ).make().init(jax.random.PRNGKey(0), x_init, training=False)

  def test_non_rank1_channel_shape_rejected(self):
    x_init = test_utils.random_sequence(2, 3, 5)
    bound_l = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.MixtureOfExpertsMLP.Config(
            num_experts=2,
            hidden_features=4,
            top_k=1,
            router=dense.Dense.Config(2, name='router'),
            features=3,
        ).make(),
        x_init,
    )
    with self.assertRaisesRegex(ValueError, 'rank-1 channel shape'):
      bound_l.get_output_shape((2, 3))

  def test_invalid_parallelism_strategy_rejected(self):
    with self.assertRaisesRegex(
        ValueError,
        "parallelism_strategy must be 'all_gather_experts' or"
        " 'ragged_all_to_all'",
    ):
      getattr(moe.MixtureOfExpertsMLP, 'Config')(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          parallelism_strategy='invalid_strategy',
      )

  @parameterized.named_parameters(
      (
          'all_gather_experts_with_ep_capacity',
          'all_gather_experts',
          1.25,
          (
              'ep_capacity_factor requires'
              " parallelism_strategy='ragged_all_to_all'"
          ),
      ),
      (
          'zero_ep_capacity',
          'ragged_all_to_all',
          0.0,
          'ep_capacity_factor must be finite and positive',
      ),
      (
          'negative_ep_capacity',
          'ragged_all_to_all',
          -0.5,
          'ep_capacity_factor must be finite and positive',
      ),
      (
          'nan_ep_capacity',
          'ragged_all_to_all',
          float('nan'),
          'ep_capacity_factor must be finite and positive',
      ),
      (
          'inf_ep_capacity',
          'ragged_all_to_all',
          float('inf'),
          'ep_capacity_factor must be finite and positive',
      ),
  )
  def test_invalid_ep_capacity_factor_rejected(
      self, strategy, ep_capacity_factor, expected_msg
  ):
    with self.assertRaisesRegex(ValueError, expected_msg):
      moe.MixtureOfExpertsMLP.Config(
          num_experts=2,
          hidden_features=4,
          top_k=1,
          router=dense.Dense.Config(2),
          parallelism_strategy=strategy,
          ep_capacity_factor=ep_capacity_factor,
      )


class DenseMixtureOfExpertsTest(test_utils.SequenceLayerTest):

  def test_missing_router_rejected(self):
    with self.assertRaisesRegex(TypeError, r"missing.*'router'"):
      getattr(moe.DenseMixtureOfExperts, 'Config')(
          layers=[dense.Dense.Config(4)]
      )

  @parameterized.named_parameters(
      ('dense_router', lambda: dense.Dense.Config(1)),
      ('non_steppable_router', test_utils.NonSteppableLayer.Config),
  )
  def test_empty_layers_rejected(self, make_router_config):
    with self.assertRaisesRegex(ValueError, 'num_experts must be positive'):
      moe.DenseMixtureOfExperts.Config(
          layers=[],
          router=make_router_config(),
      )

  def test_steppable_and_numerical_equivalence(self):
    key = jax.random.PRNGKey(1234)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            combinators.Blockwise.Config(
                convolution.Conv1D.Config(
                    filters=4,
                    kernel_size=2,
                    strides=2,
                    padding='causal_valid',
                    name='conv0',
                ),
                block_size=4,
                name='expert0',
            ),
            convolution.Conv1D.Config(
                filters=4,
                kernel_size=2,
                strides=2,
                padding='causal_valid',
                name='expert1',
            ),
        ],
        router=combinators.Blockwise.Config(
            convolution.Conv1D.Config(
                filters=2,
                kernel_size=2,
                strides=2,
                padding='causal_valid',
                name='router_conv',
            ),
            block_size=6,
            name='router',
        ),
        name='moe',
    ).make()

    batch_size, channels = 2, 3
    x = test_utils.random_sequence(batch_size, 6, channels)
    l = self.init_and_bind_layer(key, l, x)

    self.assertEqual(l.block_size, 12)
    self.assertEqual(1 / l.output_ratio, 2)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertEqual(l.name, 'moe')

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'expert0': {
                    'bias': jnp.zeros((4,)),
                    'kernel': jnp.zeros((2, 3, 4)),
                },
                'expert1': {
                    'bias': jnp.zeros((4,)),
                    'kernel': jnp.zeros((2, 3, 4)),
                },
                'router': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 3, 2)),
                },
            }
        },
    )

    y = self.verify_contract(l, x, training=False)

    # Verify numerical equivalence against manual weighted combination.
    router_logits = l.router.layer(x, training=False)
    weights = jax.nn.softmax(router_logits.values.astype(jnp.float32), axis=-1)
    y0 = l.layers[0].layer(x, training=False)
    y1 = l.layers[1].layer(x, training=False)
    expected_values = (
        y0.values * weights[..., 0:1] + y1.values * weights[..., 1:2]
    )
    expected_mask = utils.combine_mask(router_logits.mask, y0.mask, y1.mask)
    self.assertSequencesClose(
        y, types.Sequence(expected_values, expected_mask).mask_invalid()
    )

    for time in (12, 15):
      x_t = test_utils.random_sequence(batch_size, time, channels)
      self.assertEqual(l.get_output_shape_for_sequence(x_t), (4,))
      self.verify_contract(l, x_t, training=False)

  @parameterized.parameters(
      ((),),
      ((4,),),
      ((3, 5),),
  )
  def test_channel_shapes(self, output_channel_shape):
    key = jax.random.PRNGKey(1234)
    if not output_channel_shape:
      expert_fn = lambda name: combinators.Serial.Config(
          [dense.Dense.Config(1), simple.Squeeze.Config(axis=-1)],
          name=name,
      )
    else:
      expert_fn = lambda name: dense.DenseShaped.Config(
          output_channel_shape, name=name
      )

    l = moe.DenseMixtureOfExperts.Config(
        layers=[expert_fn('e0'), expert_fn('e1'), expert_fn('e2')],
        router=dense.Dense.Config(3, name='router'),
        name='moe',
    ).make()

    x = test_utils.random_sequence(2, 5, 3)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_channel_shape)
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.channel_shape, output_channel_shape)

  def test_router_softmax_runs_in_fp32(self):
    # Construct bfloat16 router logits where naive bfloat16 softmax differs
    # from float32 softmax cast back to bfloat16.
    offsets = jnp.linspace(0.1, 2.0, 16, dtype=jnp.bfloat16)
    logits_vals = jnp.stack([jnp.zeros_like(offsets), -offsets], axis=-1)[
        jnp.newaxis, :, :
    ]
    bf16_weights = jax.nn.softmax(logits_vals, axis=-1)
    fp32_weights = utils.run_in_at_least_fp32(jax.nn.softmax)(logits_vals)
    self.assertEqual(fp32_weights.dtype, jnp.bfloat16)
    self.assertFalse(jnp.array_equal(bf16_weights, fp32_weights))

    # Expert 0 returns 0, Expert 1 returns 1 -> MoE output equals router
    # weight for Expert 1.
    l = (
        moe.DenseMixtureOfExperts.Config(
            layers=[
                simple.Scale.Config(0.0, name='e0'),
                combinators.Serial.Config(
                    [
                        simple.Scale.Config(0.0),
                        simple.Add.Config(1.0),
                    ],
                    name='e1',
                ),
            ],
            router=simple.Identity.Config(),
        )
        .make()
        .bind({})
    )

    x = types.Sequence(logits_vals, jnp.ones((1, 16), dtype=jnp.bool_))
    y_layer = l.layer(x, training=False)
    state = l.get_initial_state(1, x.channel_spec, training=False)
    y_step, _ = l.step(x, state, training=False)

    expected_values = jnp.broadcast_to(
        fp32_weights[..., 1:2], logits_vals.shape
    )
    naive_bf16_values = jnp.broadcast_to(
        bf16_weights[..., 1:2], logits_vals.shape
    )

    self.assertEqual(y_layer.dtype, jnp.bfloat16)
    self.assertAllEqual(y_layer.values, expected_values)
    self.assertAllEqual(y_step.values, expected_values)
    self.assertFalse(jnp.array_equal(y_layer.values, naive_bf16_values))

  def test_combine_accumulates_in_fp32(self):
    # With 4 equal-weight experts (weight = 0.25 each) returning bfloat16
    # constants [4.0, 2^-6, 2^-6, 0.0], the weighted terms are
    # [1.0, 2^-8, 2^-8, 0.0]. Left-to-right bfloat16 accumulation rounds each
    # + 2^-8 down to 1.0, whereas float32 accumulation yields 1.0 + 2^-7 =
    # 1.0078125 (which is exact in bfloat16).
    def _const_bf16_expert(val: float, name: str):
      return combinators.Serial.Config(
          [
              simple.Scale.Config(0.0),
              simple.Add.Config(val),
              simple.Cast.Config(jnp.bfloat16),
          ],
          name=name,
      )

    l = (
        moe.DenseMixtureOfExperts.Config(
            layers=[
                _const_bf16_expert(4.0, 'e0'),
                _const_bf16_expert(2.0**-6, 'e1'),
                _const_bf16_expert(2.0**-6, 'e2'),
                _const_bf16_expert(0.0, 'e3'),
            ],
            router=simple.Scale.Config(0.0),
        )
        .make()
        .bind({})
    )

    x = types.Sequence(
        jnp.zeros((1, 2, 4), dtype=jnp.bfloat16),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )
    y_layer = l.layer(x, training=False)
    state = l.get_initial_state(1, x.channel_spec, training=False)
    y_step, _ = l.step(x, state, training=False)

    expected = jnp.full((1, 2, 4), 1.0 + 2.0**-7, dtype=jnp.bfloat16)
    self.assertEqual(y_layer.dtype, jnp.bfloat16)
    self.assertEqual(y_step.dtype, jnp.bfloat16)
    self.assertAllEqual(y_layer.values, expected)
    self.assertAllEqual(y_step.values, expected)

  @parameterized.parameters(
      (jnp.float32, jnp.float32, jnp.float32, jnp.float32, jnp.float32),
      (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.bfloat16),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.bfloat16),
      (jnp.float32, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16),
      (jnp.float32, jnp.float16, jnp.float16, jnp.bfloat16, jnp.float16),
      (jnp.float32, jnp.float16, jnp.bfloat16, jnp.bfloat16, jnp.float32),
      (jnp.float32, jnp.complex64, jnp.complex64, jnp.float32, jnp.complex64),
  )
  def test_dtype_promotion(
      self,
      input_dtype,
      expert0_dtype,
      expert1_dtype,
      router_dtype,
      expected_output_dtype,
  ):
    l = (
        moe.DenseMixtureOfExperts.Config(
            layers=[
                simple.Cast.Config(expert0_dtype),
                combinators.Serial.Config([
                    simple.Cast.Config(expert1_dtype),
                    simple.Scale.Config(2.0),
                ]),
            ],
            router=simple.Cast.Config(router_dtype),
        )
        .make()
        .bind({})
    )

    x = test_utils.random_sequence(2, 4, 2, dtype=input_dtype)
    y = l.layer(x, training=False)

    self.assertEqual(l.get_output_dtype(x.dtype), expected_output_dtype)
    self.assertEqual(y.dtype, expected_output_dtype)
    has_bf16 = jnp.bfloat16 in (
        input_dtype,
        expert0_dtype,
        expert1_dtype,
        router_dtype,
    )
    tol = 1e-2 if has_bf16 else 1e-3
    self.verify_contract(l, x, training=False, atol=tol, rtol=tol)

  @parameterized.parameters(('expert',), ('router',))
  def test_non_steppable(self, non_steppable_part):
    key = jax.random.PRNGKey(1234)
    if non_steppable_part == 'expert':
      layers = [
          dense.Dense.Config(3),
          combinators.Serial.Config(
              [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(3)]
          ),
      ]
      router = dense.Dense.Config(2)
    else:
      layers = [dense.Dense.Config(3), dense.Dense.Config(3)]
      router = combinators.Serial.Config(
          [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(2)]
      )

    l = moe.DenseMixtureOfExperts.Config(layers=layers, router=router).make()
    x = test_utils.random_sequence(2, 5, 3)
    l = self.init_and_bind_layer(key, l, x)
    self.assertFalse(l.supports_step)
    self.verify_contract(l, x, training=False)

  @parameterized.parameters(('expert',), ('router',))
  def test_non_steppable_step_rejected(self, non_steppable_part):
    key = jax.random.PRNGKey(1234)
    if non_steppable_part == 'expert':
      layers = [
          dense.Dense.Config(3),
          combinators.Serial.Config(
              [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(3)]
          ),
      ]
      router = dense.Dense.Config(2)
    else:
      layers = [dense.Dense.Config(3), dense.Dense.Config(3)]
      router = combinators.Serial.Config(
          [test_utils.NonSteppableLayer.Config(), dense.Dense.Config(2)]
      )

    l = moe.DenseMixtureOfExperts.Config(layers=layers, router=router).make()
    x = test_utils.random_sequence(2, 5, 3)
    l = self.init_and_bind_layer(key, l, x)
    state = l.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaises(ValueError):
      l.step(x, state, training=False)

  def test_receptive_field_with_wider_router(self):
    key = jax.random.PRNGKey(1234)
    # Pointwise experts have receptive field (0, 0), while causal Conv1D router
    # has receptive field (-3, 0). Overall receptive field must be (-3, 0).
    l = moe.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
        router=convolution.Conv1D.Config(
            filters=2, kernel_size=4, strides=1, padding='causal'
        ),
    ).make()

    x = test_utils.random_sequence(2, 8, 3)
    l = self.init_and_bind_layer(key, l, x)
    self.assertEqual(l.receptive_field, (-3, 0))
    self.verify_contract(l, x, training=False)

  def test_latency_and_serial_composition(self):
    key = jax.random.PRNGKey(1234)
    moe_config = moe.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(
                filters=3,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
            convolution.Conv1D.Config(
                filters=3,
                kernel_size=5,
                strides=3,
                padding='reverse_causal_valid',
            ),
        ],
        router=convolution.Conv1D.Config(
            filters=2,
            kernel_size=5,
            strides=3,
            padding='reverse_causal_valid',
        ),
    )

    x = test_utils.random_sequence(2, 12, 2)
    moe_layer = self.init_and_bind_layer(key, moe_config.make(), x)
    self.assertEqual(moe_layer.input_latency, 4)
    self.assertEqual(moe_layer.output_latency, 1)
    self.verify_contract(moe_layer, x, training=False)

    # Compose inside Serial before and after a layer with nonzero latency to
    # exercise get_accumulated_input_latency / get_accumulated_output_latency.
    # Incoming output_latency=3 (kernel_size=4) is divisible by strides=3.
    serial_l = combinators.Serial.Config([
        convolution.Conv1D.Config(
            filters=2,
            kernel_size=4,
            strides=1,
            padding='reverse_causal_valid',
        ),
        moe_config,
        convolution.Conv1D.Config(
            filters=3,
            kernel_size=2,
            strides=1,
            padding='reverse_causal_valid',
        ),
    ]).make()
    serial_l = self.init_and_bind_layer(key, serial_l, x)
    self.assertEqual(serial_l.input_latency, 10)
    self.assertEqual(serial_l.output_latency, 3)
    self.verify_contract(serial_l, x, training=False)

  def test_emits(self):
    key = jax.random.PRNGKey(1234)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            combinators.Serial.Config([
                convolution.Conv1D.Config(3, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit0'),
            ]),
            combinators.Serial.Config([
                convolution.Conv1D.Config(3, 1, 2, padding='causal_valid'),
                simple.Emit.Config(name='emit1'),
            ]),
        ],
        router=combinators.Serial.Config([
            convolution.Conv1D.Config(2, 1, 2, padding='causal_valid'),
            simple.Emit.Config(name='router_emit'),
        ]),
    ).make()

    x = test_utils.random_sequence(2, 8, 2)
    l = self.init_and_bind_layer(key, l, x)

    y, emits = l.layer_with_emits(x, training=False)
    self.assertEqual(set(emits.keys()), {'routing', 'router', 'experts'})
    self.assertIsInstance(emits['routing'], moe.MixtureOfExpertsEmits)
    routing = emits['routing']
    self.assertEqual(routing.router_logits.shape, (2, 4, 2))
    self.assertEqual(routing.router_probs.shape, (2, 4, 2))
    self.assertEqual(routing.topk_indices.shape, (2, 4, 2))
    self.assertEqual(routing.topk_weights.shape, (2, 4, 2))
    self.assertEqual(routing.dispatched_mask.shape, (2, 4, 2))
    self.assertEqual(routing.mask.shape, (2, 4))
    self.assertAlmostEqual(float(routing.dropped_token_fraction), 0.0)
    self.assertAlmostEqual(float(routing.active_expert_fraction), 1.0)
    self.assertAlmostEqual(float(routing.load_balance_loss), 1.0, places=5)
    self.assertTrue(bool(jnp.isfinite(routing.z_loss)))
    self.assertTrue(bool(jnp.isfinite(routing.router_entropy)))
    self.assertEqual(list(emits['experts'].keys()), ['layers_0', 'layers_1'])
    self.assertEqual(emits['router']['router_emit'].values.shape, (2, 4, 2))
    self.assertEqual(
        emits['experts']['layers_0']['emit0'].values.shape, (2, 4, 3)
    )
    self.assertEqual(
        emits['experts']['layers_1']['emit1'].values.shape, (2, 4, 3)
    )
    self.assertEqual(y.values.shape, (2, 4, 3))

    _, _, step_emits = utils.step_by_step_static(l, x, training=False)
    np.testing.assert_allclose(
        routing.router_logits,
        step_emits['routing'].router_logits,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_array_equal(
        routing.topk_indices, step_emits['routing'].topk_indices
    )
    np.testing.assert_allclose(
        routing.topk_weights,
        step_emits['routing'].topk_weights,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_array_equal(
        routing.dispatched_mask, step_emits['routing'].dispatched_mask
    )
    np.testing.assert_array_equal(routing.mask, step_emits['routing'].mask)
    self.assertSequencesClose(
        emits['router']['router_emit'], step_emits['router']['router_emit']
    )
    self.assertSequencesClose(
        emits['experts']['layers_0']['emit0'],
        step_emits['experts']['layers_0']['emit0'],
    )
    self.verify_contract(l, x, training=False)

  class _MutateAndAssertConstantsLayer(
      types.PreservesType, types.StatelessPointwise
  ):
    """Mutates constants to verify sibling and caller constant isolation."""

    @dataclasses.dataclass(frozen=True)
    class Config(types.SequenceLayerConfig):
      # Optional layer name.
      name: str | None = None

      def make(self) -> types.SequenceLayer:
        return DenseMixtureOfExpertsTest._MutateAndAssertConstantsLayer(
            self, name=self.name
        )

    config: Config

    def _check_and_mark(
        self, constants: types.Constants | None, marker: str
    ) -> None:
      if constants is None or 'shared' not in constants:
        raise ValueError('missing shared constant')
      if marker in constants:
        raise ValueError(f'constant mutation leaked: {marker}')
      constants[marker] = jnp.ones(())

    def get_initial_state(
        self,
        batch_size: int,
        input_spec: types.ChannelSpec,
        *,
        training: bool,
        constants: types.Constants | None = None,
    ) -> types.State:
      self._check_and_mark(constants, 'seen_init')
      return super().get_initial_state(
          batch_size, input_spec, training=training, constants=constants
      )

    def get_output_shape(
        self,
        input_shape: types.ShapeLike,
        *,
        constants: types.Constants | None = None,
    ) -> types.Shape:
      self._check_and_mark(constants, 'seen_shape')
      return super().get_output_shape(input_shape, constants=constants)

    def get_output_dtype(
        self,
        input_dtype: types.DType,
        *,
        constants: types.Constants | None = None,
    ) -> types.DType:
      self._check_and_mark(constants, 'seen_dtype')
      return super().get_output_dtype(input_dtype, constants=constants)

    def layer(
        self,
        x: types.Sequence,
        *,
        training: bool,
        constants: types.Constants | None = None,
    ) -> types.Sequence:
      del training
      self._check_and_mark(constants, 'seen_layer')
      return x

  def test_constants(self):
    """DenseMixtureOfExperts passes isolated copies of constants to router & experts."""
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 2)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            self._MutateAndAssertConstantsLayer.Config(name='e0'),
            self._MutateAndAssertConstantsLayer.Config(name='e1'),
        ],
        router=combinators.Serial.Config([
            self._MutateAndAssertConstantsLayer.Config(),
            test_utils.AssertConstantsLayer.Config(),
        ]),
    ).make()

    constants = {'test': jnp.zeros(()), 'shared': jnp.ones(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    self.assertEqual(set(constants.keys()), {'test', 'shared'})

    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    l.layer(x, training=True, constants=constants)
    l.step(x, state, training=True, constants=constants)
    self.assertEqual(set(constants.keys()), {'test', 'shared'})

  @parameterized.parameters(
      ('get_initial_state',),
      ('get_output_shape',),
      ('get_output_dtype',),
      ('layer',),
      ('step',),
  )
  def test_missing_required_constants_rejected(self, method_name):
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 3, 2)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            self._MutateAndAssertConstantsLayer.Config(name='e0'),
            dense.Dense.Config(2, name='e1'),
        ],
        router=dense.Dense.Config(2, name='router'),
    ).make()
    constants = {'shared': jnp.ones(())}
    l = self.init_and_bind_layer(key, l, x, constants=constants)
    state = l.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      if method_name == 'get_initial_state':
        l.get_initial_state(2, x.channel_spec, training=False)
      elif method_name == 'get_output_shape':
        l.get_output_shape(x.channel_shape)
      elif method_name == 'get_output_dtype':
        l.get_output_dtype(x.dtype)
      elif method_name == 'layer':
        l.layer(x, training=True)
      else:
        l.step(x, state, training=True)

  def test_share_scope(self):
    key = jax.random.PRNGKey(1234)
    config = moe.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(
                filters=2,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv1',
            ),
            convolution.Conv1D.Config(
                filters=2,
                kernel_size=2,
                strides=1,
                padding='causal',
                name='conv2',
            ),
            combinators.Serial.Config([
                convolution.Conv1D.Config(
                    filters=2,
                    kernel_size=2,
                    strides=1,
                    padding='causal',
                    name='conv3',
                ),
                dense.Dense.Config(2, name='dense'),
            ]),
        ],
        router=dense.Dense.Config(3, name='router'),
        share_scope=[True, False, True],
        name='moe',
    )
    config = config.copy()
    l = config.make()

    x = test_utils.random_sequence(2, 4, 1)
    l = self.init_and_bind_layer(key, l, x)

    chex.assert_trees_all_equal_shapes_and_dtypes(
        flax.core.meta.unbox(l.variables),
        {
            'params': {
                'bias': jnp.zeros((2,)),
                'kernel': jnp.zeros((2, 1, 2)),
                'conv2': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 1, 2)),
                },
                'conv3': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 1, 2)),
                },
                'dense': {
                    'bias': jnp.zeros((2,)),
                    'kernel': jnp.zeros((2, 2)),
                },
                'router': {
                    'bias': jnp.zeros((3,)),
                    'kernel': jnp.zeros((1, 3)),
                },
            }
        },
    )
    self.verify_contract(l, x, training=False)

  @parameterized.parameters(((True, True, False),), ((),))
  def test_share_scope_wrong_length(self, share_scope):
    key = jax.random.PRNGKey(1234)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(2), dense.Dense.Config(2)],
        router=dense.Dense.Config(2),
        share_scope=share_scope,
    ).make()
    x = test_utils.random_sequence(2, 3, 1)
    with self.assertRaises(ValueError):
      self.init_and_bind_layer(key, l, x)

  def test_share_scope_param_overlap(self):
    key = jax.random.PRNGKey(1234)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            dense.Dense.Config(2, name='d1'),
            dense.Dense.Config(2, name='d2'),
        ],
        router=dense.Dense.Config(2, name='router'),
        share_scope=True,
    ).make()
    x = test_utils.random_sequence(2, 3, 1)
    with self.assertRaises(flax.errors.NameInUseError):
      self.init_and_bind_layer(key, l, x)

  def test_mismatched_expert_output_ratios_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(2, kernel_size=2, strides=2),
            convolution.Conv1D.Config(2, kernel_size=2, strides=1),
        ],
        router=convolution.Conv1D.Config(2, kernel_size=2, strides=2),
    ).make()
    with self.assertRaisesRegex(ValueError, 'equal output ratios'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_mismatched_router_output_ratio_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(2, kernel_size=2, strides=2),
            convolution.Conv1D.Config(2, kernel_size=2, strides=2),
        ],
        router=convolution.Conv1D.Config(2, kernel_size=2, strides=1),
    ).make()
    with self.assertRaisesRegex(ValueError, 'equal output ratios'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_mismatched_expert_input_latencies_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(
                2, kernel_size=5, strides=3, padding='reverse_causal_valid'
            ),
            convolution.Conv1D.Config(
                2, kernel_size=3, strides=3, padding='reverse_causal_valid'
            ),
        ],
        router=convolution.Conv1D.Config(
            2, kernel_size=5, strides=3, padding='reverse_causal_valid'
        ),
    ).make()
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_mismatched_router_input_latency_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[
            convolution.Conv1D.Config(
                2, kernel_size=5, strides=3, padding='reverse_causal_valid'
            ),
            convolution.Conv1D.Config(
                2, kernel_size=5, strides=3, padding='reverse_causal_valid'
            ),
        ],
        router=convolution.Conv1D.Config(
            2, kernel_size=3, strides=3, padding='reverse_causal_valid'
        ),
    ).make()
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  @staticmethod
  def _upsample_branch(filters: int, conv_kernel_size: int):
    return combinators.Serial.Config([
        convolution.Conv1DTranspose.Config(
            filters=filters, kernel_size=1, strides=2, padding='causal'
        ),
        convolution.Conv1D.Config(
            filters=filters,
            kernel_size=conv_kernel_size,
            strides=1,
            padding='reverse_causal_valid',
        ),
    ])

  def test_mismatched_expert_output_latencies_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[self._upsample_branch(2, 2), self._upsample_branch(2, 3)],
        router=self._upsample_branch(2, 2),
    ).make()
    with self.assertRaisesRegex(ValueError, 'same output latency'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_mismatched_router_output_latency_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[self._upsample_branch(2, 2), self._upsample_branch(2, 2)],
        router=self._upsample_branch(2, 3),
    ).make()
    with self.assertRaisesRegex(ValueError, 'same output latency'):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_mismatched_expert_output_shapes_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(4), dense.Dense.Config(5)],
        router=dense.Dense.Config(2),
    ).make()
    with self.assertRaisesRegex(
        ValueError, 'DenseMixtureOfExperts output shapes must be the same'
    ):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_wrong_router_channel_count_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
        router=dense.Dense.Config(3),
    ).make()
    with self.assertRaisesRegex(
        ValueError, 'Router output channel shape .* does not match'
    ):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  def test_wrong_router_channel_rank_rejected(self):
    x = test_utils.random_sequence(2, 6, 3)
    l = moe.DenseMixtureOfExperts.Config(
        layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
        router=dense.DenseShaped.Config([2, 1]),
    ).make()
    with self.assertRaisesRegex(
        ValueError, 'Router output channel shape .* does not match'
    ):
      self.init_and_bind_layer(jax.random.PRNGKey(0), l, x)

  @parameterized.product(
      bad_router_dtype=(jnp.int32, jnp.bool_, jnp.complex64),
      method_name=('get_output_dtype', 'layer', 'step'),
  )
  def test_non_floating_router_dtype_rejected(
      self, bad_router_dtype, method_name
  ):
    x = test_utils.random_sequence(2, 4, 2)
    bad_moe = (
        moe.DenseMixtureOfExperts.Config(
            layers=[simple.Identity.Config(), simple.Scale.Config(2.0)],
            router=simple.Cast.Config(jnp.dtype(bad_router_dtype)),
        )
        .make()
        .bind({})
    )
    state = bad_moe.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaisesRegex(
        ValueError, 'Router output dtype must be floating-point'
    ):
      if method_name == 'get_output_dtype':
        bad_moe.get_output_dtype(x.dtype)
      elif method_name == 'layer':
        bad_moe.layer(x, training=False)
      else:
        bad_moe.step(x, state, training=False)

  @parameterized.product(
      bad_expert_dtype=(jnp.int32, jnp.bool_),
      method_name=('get_output_dtype', 'layer', 'step'),
  )
  def test_non_floating_or_complex_expert_dtype_rejected(
      self, bad_expert_dtype, method_name
  ):
    x = test_utils.random_sequence(2, 4, 2)
    bad_moe = (
        moe.DenseMixtureOfExperts.Config(
            layers=[
                simple.Cast.Config(jnp.dtype(bad_expert_dtype)),
                simple.Cast.Config(jnp.dtype(bad_expert_dtype)),
            ],
            router=simple.Identity.Config(),
        )
        .make()
        .bind({})
    )
    state = bad_moe.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaisesRegex(
        ValueError, 'Expert output dtype must be floating-point or complex'
    ):
      if method_name == 'get_output_dtype':
        bad_moe.get_output_dtype(x.dtype)
      elif method_name == 'layer':
        bad_moe.layer(x, training=False)
      else:
        bad_moe.step(x, state, training=False)

  @parameterized.named_parameters(
      ('empty_tuple', ()),
      ('wrong_expert_arity', ((), ((),))),
  )
  def test_invalid_step_state_structure_rejected(self, bad_state):
    x = test_utils.random_sequence(2, 6, 3)
    valid_moe = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.DenseMixtureOfExperts.Config(
            layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
            router=dense.Dense.Config(2),
        ).make(),
        x,
    )
    with self.assertRaisesRegex(ValueError, 'unexpected state structure'):
      valid_moe.step(x, bad_state, training=False)

  def test_negative_jitter_noise_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'jitter_noise must be non-negative'
    ):
      moe.DenseMixtureOfExperts.Config(
          layers=[dense.Dense.Config(4)],
          router=dense.Dense.Config(1),
          jitter_noise=-0.1,
      )

  def test_jitter_noise_step_training_rejected(self):
    x = test_utils.random_sequence(2, 5, 3, random_mask=True)
    bound_l = self.init_and_bind_layer(
        jax.random.PRNGKey(0),
        moe.DenseMixtureOfExperts.Config(
            layers=[dense.Dense.Config(4), dense.Dense.Config(4)],
            router=dense.Dense.Config(2, use_bias=False, name='router'),
            jitter_noise=0.2,
        ).make(),
        x,
    )
    state = bound_l.get_initial_state(2, x.channel_spec, training=False)
    with self.assertRaisesRegex(ValueError, 'jitter_noise > 0'):
      bound_l.step(x[:, :1], state, training=True)

  def test_jitter_noise(self):
    key = jax.random.PRNGKey(42)
    x = test_utils.random_sequence(2, 5, 3, random_mask=True)
    config = moe.DenseMixtureOfExperts.Config(
        layers=[
            dense.Dense.Config(4, name='e0'),
            dense.Dense.Config(4, name='e1'),
            dense.Dense.Config(4, name='e2'),
        ],
        router=dense.Dense.Config(3, use_bias=False, name='router'),
        jitter_noise=0.2,
    )
    self.assertEqual(config, config.copy())

    l = config.make()
    variables = l.init(key, x, training=False)
    bound_l = l.bind(variables)
    self.verify_contract(bound_l, x, training=False)

    # Jitter perturbs router_logits during training=True.
    _, emits_eval = l.apply(
        variables, x, training=False, method=l.layer_with_emits
    )
    _, emits_train_a = l.apply(
        variables,
        x,
        training=True,
        rngs={'dropout': jax.random.PRNGKey(1)},
        method=l.layer_with_emits,
    )
    _, emits_train_b = l.apply(
        variables,
        x,
        training=True,
        rngs={'dropout': jax.random.PRNGKey(2)},
        method=l.layer_with_emits,
    )
    self.assertFalse(
        jnp.allclose(
            emits_eval['routing'].router_logits,
            emits_train_a['routing'].router_logits,
        )
    )
    self.assertFalse(
        jnp.allclose(
            emits_train_a['routing'].router_logits,
            emits_train_b['routing'].router_logits,
        )
    )

  def test_layer_and_step_skip_emits(self):
    x = test_utils.random_sequence(2, 3, 4, random_mask=True)
    no_emits_dense_moe = self.init_and_bind_layer(
        jax.random.PRNGKey(17),
        moe.DenseMixtureOfExperts.Config(
            layers=[
                _NoEmitsBiasLayer.Config(4, name='e0'),
                _NoEmitsBiasLayer.Config(4, name='e1'),
            ],
            router=_NoEmitsBiasLayer.Config(2, name='router'),
        ).make(),
        x,
    )
    x_unmasked = types.Sequence(
        jnp.ones((2, 3, 4), dtype=jnp.float32),
        jnp.array([[True, False, True], [False, True, False]]),
    )
    y_layer = no_emits_dense_moe.layer(x_unmasked, training=False)
    np.testing.assert_array_equal(
        y_layer.values[~x_unmasked.mask],
        jnp.zeros((int(jnp.sum(~x_unmasked.mask)), 4), dtype=jnp.float32),
    )
    st = no_emits_dense_moe.get_initial_state(
        2, x_unmasked.channel_spec, training=False
    )
    y_step, _ = no_emits_dense_moe.step(x_unmasked[:, :1], st, training=False)
    np.testing.assert_array_equal(y_step.values[1, 0], jnp.zeros((4,)))


class RunExpertsIsolatedTest(test_utils.SequenceLayerTest):

  def test_run_experts_capacity_isolated(self):
    expert = dense.Dense.Config(3, use_bias=False, name='expert').make()
    # Token 0 is invalid padding (must not consume Expert 0's capacity=1 slot);
    # Token 1 (valid) and Token 2 (valid) both target Expert 0, so Token 1 is
    # dispatched and Token 2 overflows.
    flat_x = jnp.array(
        [[99.0, 99.0], [2.0, 0.0], [5.0, 0.0]], dtype=jnp.float32
    )
    valid_flat = jnp.array([False, True, True])
    topk_indices_flat = jnp.array([[0], [0], [0]], dtype=jnp.int32)
    topk_weights_flat = jnp.array([[1.0], [0.5], [0.5]], dtype=jnp.float32)

    init_vars = expert.init(
        jax.random.PRNGKey(0),
        flat_x,
        valid_flat,
        topk_indices_flat,
        topk_weights_flat,
        num_experts=2,
        capacity=1,
        output_channel_shape=(3,),
        acc_dtype=jnp.float32,
        training=False,
        method=moe._run_experts_capacity,
    )
    kernels = jnp.array(
        [
            [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
            [[4.0, 5.0, 6.0], [0.0, 0.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    variables = {
        'params': flax.core.meta.replace_boxed(
            init_vars['params'], {'kernel': kernels}
        )
    }

    combined, out_valid, dispatched = moe._run_experts_capacity(
        expert.bind(variables),
        flat_x,
        valid_flat,
        topk_indices_flat,
        topk_weights_flat,
        num_experts=2,
        capacity=1,
        output_channel_shape=(3,),
        acc_dtype=jnp.float32,
        training=False,
    )
    np.testing.assert_array_equal(
        dispatched, np.array([[False], [True], [False]])
    )
    np.testing.assert_array_equal(out_valid, np.array([False, True, True]))
    np.testing.assert_allclose(
        combined,
        np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]),
        atol=1e-6,
    )

    # Zero tokens (num_tokens == 0) returns empty arrays cleanly.
    empty_y, empty_valid, empty_disp = moe._run_experts_capacity(
        expert.bind(variables),
        jnp.zeros((0, 2), dtype=jnp.float32),
        jnp.zeros((0,), dtype=jnp.bool_),
        jnp.zeros((0, 1), dtype=jnp.int32),
        jnp.zeros((0, 1), dtype=jnp.float32),
        num_experts=2,
        capacity=1,
        output_channel_shape=(3,),
        acc_dtype=jnp.float32,
        training=False,
    )
    self.assertEqual(empty_y.shape, (0, 3))
    self.assertEqual(empty_valid.shape, (0,))
    self.assertEqual(empty_disp.shape, (0, 1))

  def test_run_experts_capacity_mismatched_output_shape_rejected(self):
    expert = dense.Dense.Config(3, use_bias=False, name='expert').make()
    flat_x = jnp.ones((2, 2), dtype=jnp.float32)
    valid_flat = jnp.array([True, True])
    topk_indices_flat = jnp.array([[0], [1]], dtype=jnp.int32)
    topk_weights_flat = jnp.array([[1.0], [1.0]], dtype=jnp.float32)
    variables = expert.init(
        jax.random.PRNGKey(0),
        flat_x,
        valid_flat,
        topk_indices_flat,
        topk_weights_flat,
        num_experts=2,
        capacity=1,
        output_channel_shape=(3,),
        acc_dtype=jnp.float32,
        training=False,
        method=moe._run_experts_capacity,
    )
    with self.assertRaisesRegex(ValueError, 'Expert output shape'):
      moe._run_experts_capacity(
          expert.bind(variables),
          flat_x,
          valid_flat,
          topk_indices_flat,
          topk_weights_flat,
          num_experts=2,
          capacity=1,
          output_channel_shape=(4,),
          acc_dtype=jnp.float32,
          training=False,
      )

  def test_run_experts_selected_isolated_step(self):

    class DistinctStepScaleLayer(types.PreservesType, types.StatelessPointwise):

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        # Optional layer name.
        name: str | None = None

        def make(self) -> types.SequenceLayer:
          return DistinctStepScaleLayer(self, name=self.name)

      config: Config

      def layer(self, x_in, *, training, constants=None):
        del training
        scale = 1.0 if constants is None else constants['scale']
        return types.Sequence(x_in.values * 2.0 * scale, x_in.mask)

      def step(self, x_in, state, *, training, constants=None):
        del training
        scale = 1.0 if constants is None else constants['scale']
        return types.Sequence(x_in.values * 3.0 * scale, x_in.mask), state

    distinct_expert = DistinctStepScaleLayer.Config(name='distinct').make()
    flat_x = jnp.array([[1.0, 2.0], [9.0, 9.0]], dtype=jnp.float32)
    valid_flat = jnp.array([True, False])
    topk_indices_flat = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
    topk_weights_flat = jnp.array([[0.25, 0.75], [0.5, 0.5]], dtype=jnp.float32)
    expert_constants = {'scale': jnp.array(2.0, dtype=jnp.float32)}

    y_layer, valid_layer, disp_layer = moe._run_experts_selected(
        distinct_expert.bind({}),
        flat_x,
        valid_flat,
        topk_indices_flat,
        topk_weights_flat,
        output_channel_shape=(2,),
        acc_dtype=jnp.float32,
        training=False,
        is_step=False,
        expert_constants=expert_constants,
    )
    y_step, valid_step, disp_step = moe._run_experts_selected(
        distinct_expert.bind({}),
        flat_x,
        valid_flat,
        topk_indices_flat,
        topk_weights_flat,
        output_channel_shape=(2,),
        acc_dtype=jnp.float32,
        training=False,
        is_step=True,
        expert_constants=expert_constants,
    )
    np.testing.assert_array_equal(valid_layer, np.array([True, False]))
    np.testing.assert_array_equal(valid_step, np.array([True, False]))
    np.testing.assert_array_equal(
        disp_layer, np.array([[True, True], [False, False]])
    )
    np.testing.assert_array_equal(disp_layer, disp_step)
    np.testing.assert_allclose(
        y_layer, np.array([[4.0, 8.0], [0.0, 0.0]]), atol=1e-6
    )
    np.testing.assert_allclose(
        y_step, np.array([[6.0, 12.0], [0.0, 0.0]]), atol=1e-6
    )

    # Zero tokens (num_tokens == 0) returns empty arrays cleanly.
    empty_y, empty_valid, empty_disp = moe._run_experts_selected(
        distinct_expert.bind({}),
        jnp.zeros((0, 2), dtype=jnp.float32),
        jnp.zeros((0,), dtype=jnp.bool_),
        jnp.zeros((0, 2), dtype=jnp.int32),
        jnp.zeros((0, 2), dtype=jnp.float32),
        output_channel_shape=(2,),
        acc_dtype=jnp.float32,
        training=False,
    )
    self.assertEqual(empty_y.shape, (0, 2))
    self.assertEqual(empty_valid.shape, (0,))
    self.assertEqual(empty_disp.shape, (0, 2))

  def test_run_experts_selected_mismatched_output_shape_rejected(self):
    expert = simple.Identity.Config().make()
    with self.assertRaisesRegex(ValueError, 'Expert output shape'):
      moe._run_experts_selected(
          expert.bind({}),
          jnp.ones((2, 2), dtype=jnp.float32),
          jnp.array([True, True]),
          jnp.array([[0], [1]], dtype=jnp.int32),
          jnp.array([[1.0], [1.0]], dtype=jnp.float32),
          output_channel_shape=(5,),
          acc_dtype=jnp.float32,
          training=False,
      )

  def test_run_experts_selected_stateful_expert_rejected(self):
    stateful_expert = position.AddTimingSignal.Config(
        only_advance_position_for_valid_timesteps=False
    ).make()
    with self.assertRaises(AssertionError):
      moe._run_experts_selected(
          stateful_expert.bind({}),
          jnp.ones((2, 2), dtype=jnp.float32),
          jnp.array([True, True]),
          jnp.array([[0], [1]], dtype=jnp.int32),
          jnp.array([[1.0], [1.0]], dtype=jnp.float32),
          output_channel_shape=(2,),
          acc_dtype=jnp.float32,
          training=False,
          is_step=True,
      )

  def test_run_experts_selected_non_params_collection_rejected(self):
    expert = simple.Identity.Config().make()
    with self.assertRaisesRegex(
        ValueError, 'only supports stateless params variables'
    ):
      moe._run_experts_selected(
          expert.bind({'batch_stats': {'mean': jnp.zeros((2,))}}),
          jnp.ones((2, 2), dtype=jnp.float32),
          jnp.array([True, True]),
          jnp.array([[0], [1]], dtype=jnp.int32),
          jnp.array([[1.0], [1.0]], dtype=jnp.float32),
          output_channel_shape=(2,),
          acc_dtype=jnp.float32,
          training=False,
      )

  def test_run_experts_capacity_and_selected_expert_sharding(self):
    key = jax.random.PRNGKey(31415)
    num_experts = 4
    in_features = 6
    features = 4
    expert = dense.Dense.Config(
        features,
        kernel_sharding=('data', 'model'),
        bias_sharding=('model',),
        use_bias=True,
        name='sharded_expert',
    ).make()

    flat_x = jax.random.normal(key, (5, in_features), dtype=jnp.float32)
    valid_flat = jnp.array([True, True, False, True, True])
    flat_x = jnp.where(valid_flat[:, jnp.newaxis], flat_x, 0.0)
    topk_indices_flat = jnp.array(
        [[0, 2], [1, 3], [0, 1], [2, 3], [0, 1]], dtype=jnp.int32
    )
    topk_weights_flat = jnp.array(
        [[0.6, 0.4], [0.3, 0.7], [0.0, 0.0], [0.5, 0.5], [0.8, 0.2]],
        dtype=jnp.float32,
    )

    devices = jax.local_devices()
    self.assertLen(devices, 4)
    mesh_shape = (2, 1, 2)
    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            mesh_shape, devices=devices
        ),
        ('expert', 'data', 'model'),
    )

    init_vars = expert.init(
        key,
        flat_x,
        valid_flat,
        topk_indices_flat,
        topk_weights_flat,
        num_experts=num_experts,
        capacity=5,
        output_channel_shape=(features,),
        acc_dtype=jnp.float32,
        training=False,
        expert_mesh_axis='expert',
        method=moe._run_experts_capacity,
    )
    kernel_meta = init_vars['params']['kernel']
    bias_meta = init_vars['params']['bias']
    self.assertEqual(
        kernel_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'data', 'model'),
    )
    self.assertEqual(
        bias_meta.get_partition_spec(),
        jax.sharding.PartitionSpec('expert', 'model'),
    )

    # Reference outputs and gradients without a mesh.
    def unsharded_selected_loss(raw_params, x_in):
      vars_boxed = {
          'params': flax.core.meta.replace_boxed(
              init_vars['params'], raw_params
          )
      }
      y, _, _ = moe._run_experts_selected(
          expert.bind(vars_boxed),
          x_in,
          valid_flat,
          topk_indices_flat,
          topk_weights_flat,
          output_channel_shape=(features,),
          acc_dtype=jnp.float32,
          training=False,
          expert_mesh_axis='expert',
      )
      return jnp.sum(y**2), y

    raw_params = flax.core.meta.unbox(init_vars['params'])
    (_, y_ref), (grad_p_ref, grad_x_ref) = jax.value_and_grad(
        unsharded_selected_loss, argnums=(0, 1), has_aux=True
    )(raw_params, flat_x)

    # Shard parameters across ('expert', 'data', 'model') on the device mesh and
    # execute both _run_experts_capacity and _run_experts_selected under jit.
    sharded_raw_params = {
        'kernel': jax.device_put(
            raw_params['kernel'],
            jax.sharding.NamedSharding(mesh, kernel_meta.get_partition_spec()),
        ),
        'bias': jax.device_put(
            raw_params['bias'],
            jax.sharding.NamedSharding(mesh, bias_meta.get_partition_spec()),
        ),
    }
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    flat_x_sharded = jax.device_put(flat_x, replicated)

    with sharding_lib.use_mesh(mesh):

      @jax.jit
      def jitted_capacity(p, x_in):
        def loss_fn(p_inner, x_inner):
          vars_boxed = {
              'params': flax.core.meta.replace_boxed(
                  init_vars['params'], p_inner
              )
          }
          y, out_valid, _ = moe._run_experts_capacity(
              expert.bind(vars_boxed),
              x_inner,
              valid_flat,
              topk_indices_flat,
              topk_weights_flat,
              num_experts=num_experts,
              capacity=5,
              output_channel_shape=(features,),
              acc_dtype=jnp.float32,
              training=False,
              expert_mesh_axis='expert',
          )
          return jnp.sum(y**2), (y, out_valid)

        return jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
            p, x_in
        )

      @jax.jit
      def jitted_selected(p, x_in):
        def loss_fn(p_inner, x_inner):
          vars_boxed = {
              'params': flax.core.meta.replace_boxed(
                  init_vars['params'], p_inner
              )
          }
          y, out_valid, _ = moe._run_experts_selected(
              expert.bind(vars_boxed),
              x_inner,
              valid_flat,
              topk_indices_flat,
              topk_weights_flat,
              output_channel_shape=(features,),
              acc_dtype=jnp.float32,
              training=False,
              expert_mesh_axis='expert',
          )
          return jnp.sum(y**2), (y, out_valid)

        return jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
            p, x_in
        )

      (_, (y_cap, valid_cap)), (grad_p_cap, grad_x_cap) = jitted_capacity(
          sharded_raw_params, flat_x_sharded
      )
      (_, (y_sel, valid_sel)), (grad_p_sel, grad_x_sel) = jitted_selected(
          sharded_raw_params, flat_x_sharded
      )

      # Verify `_run_experts_selected` unboxes `AxisMetadata` before removing
      # axis 0, emitting sharding constraints on the stacked `[num_experts,
      # ...]` weights (`4x6x4` and `4x4`) even when passed replicated inputs.
      replicated_params = jax.tree.map(
          lambda a: jax.device_put(a, replicated), raw_params
      )
      selected_hlo = jitted_selected.lower(
          replicated_params, flat_x_sharded
      ).as_text()
      self.assertRegex(
          selected_hlo,
          r'(sdy\.sharding_constraint|@Sharding).*tensor<4x6x4xf32>',
      )
      self.assertRegex(
          selected_hlo,
          r'(sdy\.sharding_constraint|@Sharding).*tensor<4x4xf32>',
      )

    np.testing.assert_array_equal(valid_cap, valid_flat)
    np.testing.assert_array_equal(valid_sel, valid_flat)
    np.testing.assert_allclose(y_cap, y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_sel, y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad_x_cap, grad_x_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad_x_sel, grad_x_ref, rtol=1e-5, atol=1e-5)
    chex.assert_trees_all_close(grad_p_cap, grad_p_ref, rtol=1e-5, atol=1e-5)
    chex.assert_trees_all_close(grad_p_sel, grad_p_ref, rtol=1e-5, atol=1e-5)

  def test_resolve_batch_and_time_shard_map_cases(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    self.assertIsNone(moe._resolve_batch_and_time_shard_map(None, 4, 4))
    self.assertIsNone(
        moe._resolve_batch_and_time_shard_map(('data', 'seq', None), 4, 4)
    )
    h_in = jnp.ones((4, 3), dtype=jnp.float32)
    self.assertIs(moe._constrain_hidden_activations(h_in, None), h_in)
    self.assertIs(
        moe._constrain_hidden_activations(h_in, (None, None, 'data')), h_in
    )

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            (2, 2, 1), devices=devices
        ),
        ('data', 'seq', 'tiny'),
    )
    with sharding_lib.use_mesh(mesh):
      self.assertIsNone(moe._resolve_batch_and_time_shard_map(None, 4, 4))
      self.assertIsNone(
          moe._resolve_batch_and_time_shard_map(('tiny', None, None), 4, 4)
      )
      self.assertIsNone(
          moe._resolve_batch_and_time_shard_map(
              (jax.sharding.PartitionSpec.UNCONSTRAINED, None, None), 4, 4
          )
      )

      self.assertIs(moe._constrain_hidden_activations(h_in, None), h_in)
      self.assertIs(
          moe._constrain_hidden_activations(h_in, ('data', None, None)), h_in
      )

      resolved_single = moe._resolve_batch_and_time_shard_map(
          ('data', 'seq', None), 4, 4
      )
      self.assertIsNotNone(resolved_single)
      _, batch_spec, time_spec, manual_axes = resolved_single
      self.assertEqual(batch_spec, 'data')
      self.assertEqual(time_spec, 'seq')
      self.assertEqual(manual_axes, frozenset({'data', 'seq'}))

      resolved_compound = moe._resolve_batch_and_time_shard_map(
          (('data', 'seq'), 'tiny', None), 4, 3
      )
      self.assertIsNotNone(resolved_compound)
      _, batch_spec2, time_spec2, manual_axes2 = resolved_compound
      self.assertEqual(batch_spec2, ('data', 'seq'))
      self.assertIsNone(time_spec2)
      self.assertEqual(manual_axes2, frozenset({'data', 'seq'}))

  @parameterized.named_parameters(
      (
          'invalid_dim_spec_type',
          (123, None, None),
          4,
          4,
          'Expected dimension sharding',
      ),
      (
          'invalid_inner_sequence_elem',
          (('data', 123), None, None),
          4,
          4,
          'Expected dimension sharding',
      ),
      (
          'duplicate_within_dim',
          (('data', 'data'), None, None),
          4,
          4,
          'Duplicate mesh axis in dimension sharding',
      ),
      (
          'unknown_mesh_axis',
          ('unknown', None, None),
          4,
          4,
          'is not present in active mesh',
      ),
      (
          'overlapping_batch_time_axes',
          ('data', 'data', None),
          4,
          4,
          'must not share active mesh axes',
      ),
      (
          'overlapping_batch_hidden_axes',
          ('data', None, 'data'),
          4,
          4,
          'must not share active mesh axes',
      ),
      (
          'indivisible_batch',
          ('data', None, None),
          3,
          4,
          r'Sequence \(batch, time\) shape \(3, 4\) must be divisible',
      ),
      (
          'indivisible_time',
          (None, 'seq', None),
          4,
          3,
          r'Sequence \(batch, time\) shape \(4, 3\) must be divisible',
      ),
  )
  def test_resolve_batch_and_time_shard_map_invalid_rejected(
      self, sharding, batch_size, time, expected_msg
  ):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            (2, 2, 1), devices=devices
        ),
        ('data', 'seq', 'tiny'),
    )
    with sharding_lib.use_mesh(mesh):
      with self.assertRaisesRegex(ValueError, expected_msg):
        moe._resolve_batch_and_time_shard_map(sharding, batch_size, time)

  def test_constrain_hidden_activations_indivisible_rejected(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh((2, 2), devices=devices),
        ('data', 'model'),
    )
    h_in = jnp.ones((4, 3), dtype=jnp.float32)
    with sharding_lib.use_mesh(mesh):
      with self.assertRaisesRegex(
          ValueError, 'Intermediate hidden dimension 3 must be divisible'
      ):
        moe._constrain_hidden_activations(h_in, (None, None, 'model'))

  def test_mlp_activation_sharding_hidden_axis_constraint(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh((2, 2), devices=devices),
        ('data', 'model'),
    )
    # Leave kernel shardings unset so `'model'` only comes from
    # `activation_sharding` on the intermediate activations between dense1 and
    # dense2.
    tp_only_layer = moe.MixtureOfExpertsMLP.Config(
        num_experts=2,
        hidden_features=8,
        top_k=1,
        features=6,
        router=dense.Dense.Config(2, use_bias=False, name='router'),
        gated=True,
        activation_sharding=(None, None, 'model'),
        name='moe_tp',
    ).make()
    x = test_utils.random_sequence(4, 2, 6)
    init_vars = tp_only_layer.init(jax.random.PRNGKey(9), x, training=False)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rep_params = jax.tree.map(
        lambda a: jax.device_put(a, replicated),
        flax.core.meta.unbox(init_vars['params']),
    )
    rep_x = jax.device_put(x.values, replicated)
    rep_m = jax.device_put(x.mask, replicated)

    with sharding_lib.use_mesh(mesh):
      hlo_tp = (
          jax.jit(
              lambda p, xv, xm: tp_only_layer.bind({'params': p})
              .layer(types.Sequence(xv, xm), training=False)
              .values
          )
          .lower(rep_params, rep_x, rep_m)
          .as_text()
      )
      self.assertRegex(
          hlo_tp,
          r'(sdy\.sharding_constraint|@Sharding).*tensor<8x8xf32>',
      )

  @parameterized.parameters((True,), (False,))
  def test_mlp_activation_sharding_shard_map_fsdp_tp_parity(self, use_bias):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh((2, 2), devices=devices),
        ('data', 'model'),
    )
    layer = moe.MixtureOfExpertsMLP.Config(
        num_experts=4,
        hidden_features=8,
        top_k=2,
        features=6,
        router=dense.Dense.Config(4, use_bias=use_bias, name='router'),
        gated=True,
        use_bias=use_bias,
        renormalize_weights=True,
        dense1_kernel_sharding=('data', None, 'model'),
        dense2_kernel_sharding=('data', 'model', None),
        dense1_bias_sharding=('data', 'model') if use_bias else None,
        dense2_bias_sharding=('data', None) if use_bias else None,
        activation_sharding=['data', None, 'model'],
        name='moe_mlp',
    ).make()

    x = test_utils.random_sequence(4, 5, 6, random_mask=True)
    init_vars = layer.init(
        jax.random.PRNGKey(77),
        x,
        training=False,
        method=layer.layer_with_emits,
    )
    raw_params = flax.core.meta.unbox(init_vars['params'])

    def loss_fn(p, x_vals):
      vars_boxed = {
          'params': flax.core.meta.replace_boxed(init_vars['params'], p)
      }
      seq = types.Sequence(x_vals, x.mask)
      y, emits = layer.bind(vars_boxed).layer_with_emits(
          seq,
          training=False,
      )
      lbl = emits['routing'].load_balance_loss
      return jnp.sum(y.values**2) + 0.1 * lbl, y.values

    (loss_ref, y_ref), (grad_p_ref, grad_x_ref) = jax.value_and_grad(
        loss_fn, argnums=(0, 1), has_aux=True
    )(raw_params, x.values)

    def _put_param(meta_leaf, raw_leaf):
      spec = (
          meta_leaf.get_partition_spec()
          if isinstance(meta_leaf, meta.Partitioned)
          else jax.sharding.PartitionSpec()
      )
      return jax.device_put(raw_leaf, jax.sharding.NamedSharding(mesh, spec))

    sharded_params = jax.tree.map(
        _put_param,
        init_vars['params'],
        raw_params,
        is_leaf=lambda v: isinstance(v, meta.Partitioned),
    )
    sharded_x_vals = jax.device_put(
        x.values,
        jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec('data', None, 'model')
        ),
    )

    jac_ref = jax.jacrev(lambda xv: loss_fn(raw_params, xv)[1])(x.values)
    vmap_x_raw = jnp.stack([x.values, x.values * 0.5], axis=0)
    vmap_ref = jax.vmap(lambda xv: loss_fn(raw_params, xv)[1])(vmap_x_raw)

    with sharding_lib.use_mesh(mesh):
      jitted_fn = jax.jit(
          jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
      )
      (loss_sharded, y_sharded), (grad_p_sharded, grad_x_sharded) = jitted_fn(
          sharded_params, sharded_x_vals
      )
      if use_bias:
        # Also verify `vmap`, `jacrev`, and `T=1` step-by-step execution
        # directly through `jax.shard_map` under `jit` + active mesh.
        sharded_mask = jax.device_put(
            x.mask,
            jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec('data', None)
            ),
        )
        sharded_vmap_x = jax.device_put(
            vmap_x_raw,
            jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec(None, 'data', None, 'model')
            ),
        )
        vmap_sharded = jax.jit(
            jax.vmap(lambda xv: loss_fn(sharded_params, xv)[1])
        )(sharded_vmap_x)
        np.testing.assert_allclose(vmap_sharded, vmap_ref, rtol=1e-5, atol=1e-5)
        jac_sharded = jax.jit(
            jax.jacrev(lambda xv: loss_fn(sharded_params, xv)[1])
        )(sharded_x_vals)
        np.testing.assert_allclose(jac_sharded, jac_ref, rtol=1e-4, atol=1e-4)

        @jax.jit
        def _step_sharded(p, xv, xm):
          bound = layer.bind(
              {'params': flax.core.meta.replace_boxed(init_vars['params'], p)}
          )
          y_step, _, _ = utils.step_by_step_static(
              bound, types.Sequence(xv, xm), training=False
          )
          return y_step.values

        y_step_sharded = _step_sharded(
            sharded_params, sharded_x_vals, sharded_mask
        )
        np.testing.assert_allclose(y_step_sharded, y_ref, rtol=1e-5, atol=1e-5)

    np.testing.assert_allclose(loss_sharded, loss_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_sharded, y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad_x_sharded, grad_x_ref, rtol=1e-5, atol=1e-5)
    chex.assert_trees_all_close(
        grad_p_sharded, grad_p_ref, rtol=1e-5, atol=1e-5
    )

  def test_resolve_ep_axes_validation(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    # Outside an active mesh, returns empty tuple.
    self.assertEqual(
        moe._resolve_ep_axes(
            dense1_kernel_sharding=('expert', None, None),
            dense2_kernel_sharding=('expert', None, None),
            dense1_bias_sharding=None,
            dense2_bias_sharding=None,
            activation_sharding=('expert', None, None),
            use_bias=False,
            num_experts=4,
        ),
        (),
    )

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            (2, 2, 1), devices=devices
        ),
        ('data', 'expert', 'tiny'),
    )
    with sharding_lib.use_mesh(mesh):
      # Size-1 axis returns empty tuple.
      self.assertEqual(
          moe._resolve_ep_axes(
              dense1_kernel_sharding=('tiny', None, None),
              dense2_kernel_sharding=('tiny', None, None),
              dense1_bias_sharding=('tiny', None),
              dense2_bias_sharding=('tiny', None),
              activation_sharding=None,
              use_bias=True,
              num_experts=3,
          ),
          (),
      )
      # Valid matching active EP axis with both sharded and unsharded biases.
      for bias_sharding in (('expert', None), (None, None), None):
        self.assertEqual(
            moe._resolve_ep_axes(
                dense1_kernel_sharding=('expert', None, None),
                dense2_kernel_sharding=('expert', None, None),
                dense1_bias_sharding=bias_sharding,
                dense2_bias_sharding=bias_sharding,
                activation_sharding=(('data', 'expert'), None, None),
                use_bias=True,
                num_experts=4,
            ),
            ('expert',),
        )

      # Mismatched dense1 vs dense2 kernel EP axes.
      with self.assertRaisesRegex(
          ValueError,
          'dense1_kernel_sharding\\[0\\] and dense2_kernel_sharding\\[0\\] must'
          ' have matching active expert-parallel mesh axes',
      ):
        moe._resolve_ep_axes(
            dense1_kernel_sharding=('expert', None, None),
            dense2_kernel_sharding=(None, None, None),
            dense1_bias_sharding=None,
            dense2_bias_sharding=None,
            activation_sharding=(('data', 'expert'), None, None),
            use_bias=False,
            num_experts=4,
        )

      # Mismatched bias EP axis when use_bias=True.
      with self.assertRaisesRegex(
          ValueError,
          'dense1_bias_sharding\\[0\\] active expert-parallel mesh axes',
      ):
        moe._resolve_ep_axes(
            dense1_kernel_sharding=('expert', None, None),
            dense2_kernel_sharding=('expert', None, None),
            dense1_bias_sharding=('data', None),
            dense2_bias_sharding=('expert', None),
            activation_sharding=(('data', 'expert'), None, None),
            use_bias=True,
            num_experts=4,
        )
      with self.assertRaisesRegex(
          ValueError,
          'dense2_bias_sharding\\[0\\] active expert-parallel mesh axes',
      ):
        moe._resolve_ep_axes(
            dense1_kernel_sharding=None,
            dense2_kernel_sharding=None,
            dense1_bias_sharding=None,
            dense2_bias_sharding=('expert', None),
            activation_sharding=None,
            use_bias=True,
            num_experts=4,
        )

      # Indivisible num_experts % ep_shards != 0.
      with self.assertRaisesRegex(
          ValueError,
          r'num_experts \(3\) must be divisible by expert-parallel mesh shards'
          r' \(2\)',
      ):
        moe._resolve_ep_axes(
            dense1_kernel_sharding=('expert', None, None),
            dense2_kernel_sharding=('expert', None, None),
            dense1_bias_sharding=None,
            dense2_bias_sharding=None,
            activation_sharding=(('data', 'expert'), None, None),
            use_bias=False,
            num_experts=3,
        )

      # Active EP axis missing from activation_sharding (batch, time).
      for bad_act_sharding in (('data', None, None), None):
        with self.assertRaisesRegex(
            ValueError,
            'must partition batch or time in activation_sharding',
        ):
          moe._resolve_ep_axes(
              dense1_kernel_sharding=('expert', None, None),
              dense2_kernel_sharding=('expert', None, None),
              dense1_bias_sharding=None,
              dense2_bias_sharding=None,
              activation_sharding=bad_act_sharding,
              use_bias=False,
              num_experts=4,
          )

  def test_ragged_all_to_all_helper_semantics_and_autodiff(self):
    devices = jax.devices()[:2]
    if len(devices) < 2:
      self.skipTest('Requires at least 2 JAX devices.')

    mesh = jax.sharding.Mesh(np.asarray(devices), ('x',))
    p = jax.sharding.PartitionSpec
    sharding_x = jax.sharding.NamedSharding(mesh, p('x'))

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(p('x'), p('x'), p('x'), p('x'), p('x'), p('x')),
        out_specs=p('x'),
        check_vma=False,
    )
    def run_ra2a(
        operand, output, input_offsets, send_sizes, output_offsets, recv_sizes
    ):
      return moe._ragged_all_to_all(
          operand[0],
          output[0],
          input_offsets[0],
          send_sizes[0],
          output_offsets[0],
          recv_sizes[0],
          axis_name='x',
      )[jnp.newaxis]

    # 2D vector payload per row + non-zero untouched `output` rows.
    operand = jnp.array(
        [
            [[1.0, 10.0], [2.0, 20.0], [2.5, 25.0]],
            [[3.0, 30.0], [4.0, 40.0], [9.0, 90.0]],
        ],
        dtype=jnp.float32,
    )
    output = jnp.array(
        [
            [[-1.0, -10.0], [-2.0, -20.0], [-3.0, -30.0], [-4.0, -40.0]],
            [[-5.0, -50.0], [-6.0, -60.0], [-7.0, -70.0], [-8.0, -80.0]],
        ],
        dtype=jnp.float32,
    )
    input_offsets = jnp.array([[0, 1], [0, 1]], dtype=jnp.int32)
    send_sizes = jnp.array([[1, 2], [1, 1]], dtype=jnp.int32)
    output_offsets = jnp.array([[0, 0], [1, 2]], dtype=jnp.int32)
    recv_sizes = jnp.array([[1, 1], [2, 1]], dtype=jnp.int32)

    def ref_ra2a(op, out):
      return (
          out.at[0, 0]
          .set(op[0, 0])
          .at[0, 1]
          .set(op[1, 0])
          .at[1, :2]
          .set(op[0, 1:])
          .at[1, 2]
          .set(op[1, 1])
      )

    args = tuple(
        jax.device_put(a, sharding_x)
        for a in (
            operand,
            output,
            input_offsets,
            send_sizes,
            output_offsets,
            recv_sizes,
        )
    )
    op_d, out_d, *meta_d = args
    actual = jax.jit(run_ra2a)(*args)
    expected = ref_ra2a(operand, output)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    weights = jax.device_put(
        jnp.arange(1.0, 17.0, dtype=jnp.float32).reshape(2, 4, 2), sharding_x
    )
    grad_op, grad_out = jax.jit(
        jax.grad(
            lambda op, out: jnp.sum(run_ra2a(op, out, *meta_d) * weights),
            argnums=(0, 1),
        )
    )(op_d, out_d)
    grad_op_ref, grad_out_ref = jax.grad(
        lambda op, out: jnp.sum(ref_ra2a(op, out) * weights), argnums=(0, 1)
    )(operand, output)
    np.testing.assert_allclose(grad_op, grad_op_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grad_out, grad_out_ref, rtol=1e-6, atol=1e-6)

    # Verify vmap (unbatched metadata) and jacrev.
    batched_op = jax.device_put(
        jnp.stack([operand, operand * 3.0], axis=0),
        jax.sharding.NamedSharding(mesh, p(None, 'x', None, None)),
    )
    vmap_actual = jax.jit(
        jax.vmap(
            lambda op: run_ra2a(op, out_d, *meta_d),
            in_axes=0,
        )
    )(batched_op)
    vmap_expected = jax.vmap(lambda op: ref_ra2a(op, output))(
        jnp.stack([operand, operand * 3.0], axis=0)
    )
    np.testing.assert_allclose(vmap_actual, vmap_expected, rtol=1e-6, atol=1e-6)

    jac_actual = jax.jit(jax.jacrev(lambda op: run_ra2a(op, out_d, *meta_d)))(
        op_d
    )
    jac_expected = jax.jacrev(lambda op: ref_ra2a(op, output))(operand)
    np.testing.assert_allclose(jac_actual, jac_expected, rtol=1e-6, atol=1e-6)

    if jax.default_backend() == 'cpu':
      # Zero-row operand and indivisible slice count branches on CPU fallback.
      empty_op = jax.device_put(jnp.zeros((2, 0, 2), jnp.float32), sharding_x)
      zero_meta = jax.device_put(jnp.zeros((2, 2), jnp.int32), sharding_x)
      empty_res = jax.jit(run_ra2a)(
          empty_op, out_d, zero_meta, zero_meta, zero_meta, zero_meta
      )
      np.testing.assert_array_equal(empty_res, output)

      bad_meta = jax.device_put(jnp.zeros((2, 3), jnp.int32), sharding_x)
      with self.assertRaisesRegex(ValueError, 'must be divisible by axis_size'):
        jax.jit(run_ra2a)(op_d, out_d, bad_meta, bad_meta, bad_meta, bad_meta)

  @parameterized.named_parameters(
      (
          'pure_ep4_single_local_expert',
          (4,),
          ('expert',),
          4,
          2,
          True,
          True,
          ('expert', None, None),
          ('expert', None, None),
          ('expert', None),
          ('expert', None),
          ('expert', None, None),
      ),
      (
          'dp2_ep2_fsdp_ungated_unsharded_bias',
          (2, 2),
          ('data', 'expert'),
          6,
          2,
          False,
          True,
          ('expert', 'data', None),
          ('expert', None, 'data'),
          None,
          None,
          (('data', 'expert'), None, None),
      ),
      (
          'ep2_tp2_gated_bias',
          (2, 2),
          ('expert', 'model'),
          4,
          2,
          True,
          True,
          ('expert', None, 'model'),
          ('expert', 'model', None),
          ('expert', 'model'),
          ('expert', None),
          ('expert', None, 'model'),
      ),
      (
          'seq_parallel_compound_2d_ep',
          (2, 2),
          ('ep0', 'ep1'),
          4,
          2,
          True,
          False,
          (('ep0', 'ep1'), None, None),
          (('ep0', 'ep1'), None, None),
          None,
          None,
          (None, ('ep0', 'ep1'), None),
      ),
  )
  def test_mlp_ragged_all_to_all_sharding_parity(
      self,
      mesh_shape,
      mesh_axes,
      num_experts,
      top_k,
      gated,
      use_bias,
      dense1_kernel_sharding,
      dense2_kernel_sharding,
      dense1_bias_sharding,
      dense2_bias_sharding,
      activation_sharding,
  ):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            mesh_shape, devices=devices
        ),
        mesh_axes,
    )
    layer = moe.MixtureOfExpertsMLP.Config(
        num_experts=num_experts,
        hidden_features=8,
        top_k=top_k,
        features=6,
        router=dense.Dense.Config(
            num_experts, use_bias=use_bias, name='router'
        ),
        gated=gated,
        feature_activation=None if gated else jax.nn.gelu,
        gate_activation=jax.nn.silu if gated else None,
        use_bias=use_bias,
        renormalize_weights=True,
        parallelism_strategy='ragged_all_to_all',
        dense1_kernel_sharding=dense1_kernel_sharding,
        dense2_kernel_sharding=dense2_kernel_sharding,
        dense1_bias_sharding=dense1_bias_sharding,
        dense2_bias_sharding=dense2_bias_sharding,
        activation_sharding=activation_sharding,
        name='moe_ep',
    ).make()

    x = test_utils.random_sequence(4, 8, 6, random_mask=True)
    init_vars = layer.init(
        jax.random.PRNGKey(2026),
        x,
        training=False,
        method=layer.layer_with_emits,
    )
    bound_ref = layer.bind(init_vars)
    self.assertTrue(bound_ref.supports_step)
    self.assertEqual(bound_ref.receptive_field, (0, 0))
    raw_params = flax.core.meta.unbox(init_vars['params'])

    def loss_fn(p_tree, x_vals):
      vars_boxed = {
          'params': flax.core.meta.replace_boxed(init_vars['params'], p_tree)
      }
      seq = types.Sequence(x_vals, x.mask)
      y, emits = layer.bind(vars_boxed).layer_with_emits(seq, training=False)
      routing = emits['routing']
      loss = (
          jnp.sum(y.values**2)
          + 0.1 * routing.load_balance_loss
          + 0.01 * routing.z_loss
      )
      return loss, (y.values, y.mask, routing)

    (loss_ref, (y_ref, mask_ref, routing_ref)), (grad_p_ref, grad_x_ref) = (
        jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
            raw_params, x.values
        )
    )

    p = jax.sharding.PartitionSpec

    def _put_param(meta_leaf, raw_leaf):
      spec = (
          meta_leaf.get_partition_spec()
          if isinstance(meta_leaf, meta.Partitioned)
          else p()
      )
      return jax.device_put(raw_leaf, jax.sharding.NamedSharding(mesh, spec))

    sharded_params = jax.tree.map(
        _put_param,
        init_vars['params'],
        raw_params,
        is_leaf=lambda v: isinstance(v, meta.Partitioned),
    )
    x_spec = p(activation_sharding[0], activation_sharding[1], None)
    m_spec = p(activation_sharding[0], activation_sharding[1])
    sharded_x_vals = jax.device_put(
        x.values, jax.sharding.NamedSharding(mesh, x_spec)
    )
    sharded_mask = jax.device_put(
        x.mask, jax.sharding.NamedSharding(mesh, m_spec)
    )

    jac_ref = None
    vmap_ref = None
    vmap_x_raw = jnp.stack([x.values, x.values * 0.5], axis=0)
    if mesh_axes == ('expert', 'model'):
      jac_ref = jax.jacrev(lambda xv: loss_fn(raw_params, xv)[1][0])(x.values)
      vmap_ref = jax.vmap(lambda xv: loss_fn(raw_params, xv)[1][0])(vmap_x_raw)

    with sharding_lib.use_mesh(mesh):
      jitted_fn = jax.jit(
          jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
      )
      (
          (loss_sharded, (y_sharded, mask_sharded, routing_sharded)),
          (grad_p_sharded, grad_x_sharded),
      ) = jitted_fn(sharded_params, sharded_x_vals)

      if mesh_axes == ('expert', 'model'):
        assert vmap_ref is not None and jac_ref is not None
        # Verify init inside active mesh, vmap, jacrev, step_by_step_static,
        # T=0 physical empty sequence, and all-masked NaN sequence.
        sharded_key = jax.device_put(
            jax.random.PRNGKey(2026), jax.sharding.NamedSharding(mesh, p())
        )
        mesh_init_params = jax.jit(
            lambda k, xv, xm: flax.core.meta.unbox(
                layer.init(k, types.Sequence(xv, xm), training=False)['params']
            )
        )(sharded_key, sharded_x_vals, sharded_mask)
        chex.assert_trees_all_close(
            mesh_init_params,
            raw_params,
            rtol=1e-5,
            atol=1e-5,
        )

        sharded_vmap_x = jax.device_put(
            vmap_x_raw,
            jax.sharding.NamedSharding(mesh, p(None, 'expert', None, None)),
        )
        vmap_sharded = jax.jit(
            jax.vmap(lambda xv: loss_fn(sharded_params, xv)[1][0])
        )(sharded_vmap_x)
        np.testing.assert_allclose(vmap_sharded, vmap_ref, rtol=1e-5, atol=1e-5)

        jac_sharded = jax.jit(
            jax.jacrev(lambda xv: loss_fn(sharded_params, xv)[1][0])
        )(sharded_x_vals)
        np.testing.assert_allclose(jac_sharded, jac_ref, rtol=1e-4, atol=1e-4)

        @jax.jit
        def _step_sharded(p_tree, xv, xm):
          bound = layer.bind({
              'params': flax.core.meta.replace_boxed(
                  init_vars['params'], p_tree
              )
          })
          y_step, _, emits_step = utils.step_by_step_static(
              bound, types.Sequence(xv, xm), training=False
          )
          return y_step.values, emits_step['routing'].dispatched_mask

        y_step_sharded, disp_step = _step_sharded(
            sharded_params, sharded_x_vals, sharded_mask
        )
        np.testing.assert_allclose(y_step_sharded, y_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(disp_step, routing_ref.dispatched_mask)

        # Physical zero-length sequence (T == 0) on active EP+TP mesh.
        empty_xv = jax.device_put(
            jnp.zeros((4, 0, 6), jnp.float32),
            jax.sharding.NamedSharding(mesh, x_spec),
        )
        empty_xm = jax.device_put(
            jnp.zeros((4, 0), jnp.bool_),
            jax.sharding.NamedSharding(mesh, m_spec),
        )
        y_empty, emits_empty = jax.jit(
            lambda p_tree, xv, xm: layer.bind({
                'params': flax.core.meta.replace_boxed(
                    init_vars['params'], p_tree
                )
            }).layer_with_emits(types.Sequence(xv, xm), training=False)
        )(sharded_params, empty_xv, empty_xm)
        self.assertEqual(y_empty.shape, (4, 0, 6))
        self.assertEqual(
            emits_empty['routing'].dispatched_mask.shape, (4, 0, 2)
        )

        # All-masked sequence with unmasked NaNs on active EP+TP mesh.
        nan_xv = jax.device_put(
            jnp.full((4, 4, 6), jnp.nan, jnp.float32),
            jax.sharding.NamedSharding(mesh, x_spec),
        )
        zero_xm = jax.device_put(
            jnp.zeros((4, 4), jnp.bool_),
            jax.sharding.NamedSharding(mesh, m_spec),
        )
        y_nan = jax.jit(
            lambda p_tree, xv, xm: layer.bind({
                'params': flax.core.meta.replace_boxed(
                    init_vars['params'], p_tree
                )
            }).layer(types.Sequence(xv, xm), training=False)
        )(sharded_params, nan_xv, zero_xm)
        np.testing.assert_array_equal(y_nan.values, jnp.zeros((4, 4, 6)))

    np.testing.assert_allclose(loss_sharded, loss_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(y_sharded, y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(mask_sharded, mask_ref)
    np.testing.assert_array_equal(
        routing_sharded.dispatched_mask, routing_ref.dispatched_mask
    )
    self.assertEqual(float(routing_sharded.dropped_token_fraction), 0.0)
    np.testing.assert_allclose(grad_x_sharded, grad_x_ref, rtol=1e-5, atol=1e-5)
    chex.assert_trees_all_close(
        grad_p_sharded, grad_p_ref, rtol=1e-5, atol=1e-5
    )

  def test_mlp_ragged_all_to_all_native_hlo_lowering(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh((2, 2), devices=devices),
        ('expert', 'model'),
    )
    layer = moe.MixtureOfExpertsMLP.Config(
        num_experts=6,
        hidden_features=8,
        top_k=2,
        features=6,
        router=dense.Dense.Config(6, use_bias=False, name='router'),
        gated=True,
        use_bias=True,
        parallelism_strategy='ragged_all_to_all',
        dense1_kernel_sharding=('expert', None, 'model'),
        dense2_kernel_sharding=('expert', 'model', None),
        dense1_bias_sharding=('expert', 'model'),
        dense2_bias_sharding=('expert', None),
        activation_sharding=('expert', None, 'model'),
        name='moe_hlo',
    ).make()

    x = test_utils.random_sequence(4, 3, 6)
    init_vars = layer.init(jax.random.PRNGKey(11), x, training=False)
    raw_params = flax.core.meta.unbox(init_vars['params'])
    p = jax.sharding.PartitionSpec

    sharded_params = jax.tree.map(
        lambda m, r: jax.device_put(
            r,
            jax.sharding.NamedSharding(
                mesh,
                m.get_partition_spec()
                if isinstance(m, meta.Partitioned)
                else p(),
            ),
        ),
        init_vars['params'],
        raw_params,
        is_leaf=lambda v: isinstance(v, meta.Partitioned),
    )
    sharded_x = jax.device_put(
        x.values, jax.sharding.NamedSharding(mesh, p('expert', None, None))
    )
    sharded_vmap_x = jax.device_put(
        jnp.stack([x.values, x.values], axis=0),
        jax.sharding.NamedSharding(mesh, p(None, 'expert', None, None)),
    )

    def fwd_only(p_tree, xv):
      vars_boxed = {
          'params': flax.core.meta.replace_boxed(init_vars['params'], p_tree)
      }
      return (
          layer.bind(vars_boxed)
          .layer(types.Sequence(xv, x.mask), training=False)
          .values
      )

    with (
        sharding_lib.use_mesh(mesh),
        mock.patch.object(moe, '_FORCE_NATIVE_RAGGED_ALL_TO_ALL', True),
    ):
      fwd_hlo = jax.jit(fwd_only).lower(sharded_params, sharded_x).as_text()
      self.assertEqual(
          fwd_hlo.count('stablehlo.custom_call @ragged_all_to_all'), 2
      )
      self.assertIn(
          'replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>', fwd_hlo
      )
      # Local expert kernels inside `sdy.manual_computation` have leading size
      # `num_experts // EP == 3` and are NOT all-gathered along `'expert'`.
      self.assertIn('tensor<3x6x16xf32>', fwd_hlo)
      self.assertIn('tensor<3x8x6xf32>', fwd_hlo)
      self.assertNotIn('stablehlo.all_gather', fwd_hlo)
      # Intermediate hidden activations are constrained along `'model'`.
      self.assertRegex(
          fwd_hlo, r'(sdy\.sharding_constraint|@Sharding).*tensor<24x8xf32>'
      )

      bwd_hlo = (
          jax.jit(
              jax.value_and_grad(
                  lambda p_tree, xv: jnp.sum(fwd_only(p_tree, xv) ** 2),
                  argnums=(0, 1),
              )
          )
          .lower(sharded_params, sharded_x)
          .as_text()
      )
      self.assertEqual(
          bwd_hlo.count('stablehlo.custom_call @ragged_all_to_all'), 4
      )

      # Verify native `ragged_all_to_all` batching rule lowers cleanly under
      # both `vmap` and `jacrev`.
      vmap_hlo = (
          jax.jit(jax.vmap(lambda xv: fwd_only(sharded_params, xv)))
          .lower(sharded_vmap_x)
          .as_text()
      )
      self.assertIn('stablehlo.custom_call @ragged_all_to_all', vmap_hlo)

      jac_hlo = (
          jax.jit(jax.jacrev(lambda xv: fwd_only(sharded_params, xv)))
          .lower(sharded_x)
          .as_text()
      )
      self.assertIn('stablehlo.custom_call @ragged_all_to_all', jac_hlo)

    # Verify AOT cross-lowering from CPU to `'tpu'` (without
    # `_FORCE_NATIVE_RAGGED_ALL_TO_ALL`) dispatches to native
    # `@ragged_all_to_all` via `jax.lax.platform_dependent` in both forward and
    # backward without baking in the CPU fallback or scan residuals.
    with sharding_lib.use_mesh(mesh):
      aot_tpu_fwd_hlo = (
          jax.jit(fwd_only)
          .trace(sharded_params, sharded_x)
          .lower(lowering_platforms=('tpu',))
          .as_text()
      )
      self.assertEqual(
          aot_tpu_fwd_hlo.count('stablehlo.custom_call @ragged_all_to_all'), 2
      )
      self.assertNotIn('stablehlo.all_gather', aot_tpu_fwd_hlo)

      aot_tpu_bwd_hlo = (
          jax.jit(
              jax.value_and_grad(
                  lambda p_tree, xv: jnp.sum(fwd_only(p_tree, xv) ** 2),
                  argnums=(0, 1),
              )
          )
          .trace(sharded_params, sharded_x)
          .lower(lowering_platforms=('tpu',))
          .as_text()
      )
      self.assertEqual(
          aot_tpu_bwd_hlo.count('stablehlo.custom_call @ragged_all_to_all'), 4
      )
      self.assertNotIn('stablehlo.all_gather', aot_tpu_bwd_hlo)

  def test_mlp_ep_capacity_factor_overflow_and_metrics(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest('Requires at least 4 JAX devices.')

    # Router bias strongly favors Expert 0 (`[100.0, -100.0, -100.0, -100.0]`)
    # so every valid token across all shards selects Expert 0 on EP shard 0.
    router_config = dense.Dense.Config(
        4,
        kernel_init=flax.linen.initializers.zeros_init(),
        bias_init=lambda _k, _s, dtype=jnp.float32: jnp.array(
            [100.0, -100.0, -100.0, -100.0], dtype=dtype
        ),
        use_bias=True,
        name='skewed_router',
    )
    dropless_layer = moe.MixtureOfExpertsMLP.Config(
        num_experts=4,
        hidden_features=8,
        top_k=1,
        features=6,
        router=router_config,
        renormalize_weights=True,
        parallelism_strategy='ragged_all_to_all',
        dense1_kernel_sharding=('expert', None, None),
        dense2_kernel_sharding=('expert', None, None),
        activation_sharding=('expert', None, None),
        ep_capacity_factor=None,
        name='moe_dropless',
    ).make()
    capped_layer = moe.MixtureOfExpertsMLP.Config(
        num_experts=4,
        hidden_features=8,
        top_k=1,
        features=6,
        router=router_config,
        renormalize_weights=True,
        parallelism_strategy='ragged_all_to_all',
        dense1_kernel_sharding=('expert', None, None),
        dense2_kernel_sharding=('expert', None, None),
        activation_sharding=('expert', None, None),
        ep_capacity_factor=0.5,
        name='moe_capped',
    ).make()

    # B=4, T=3 (12 valid tokens total).
    x = test_utils.random_sequence(
        4, 3, 6, random_mask=False, random_lengths=False
    )
    init_vars = capped_layer.init(jax.random.PRNGKey(99), x, training=False)
    raw_params = flax.core.meta.unbox(init_vars['params'])

    bound_capped_unsharded = capped_layer.bind(init_vars)
    self.assertFalse(bound_capped_unsharded.supports_step)
    self.assertEqual(
        bound_capped_unsharded.receptive_field, (-math.inf, math.inf)
    )
    st = bound_capped_unsharded.get_initial_state(
        4, x.channel_spec, training=False
    )
    with self.assertRaisesRegex(ValueError, 'does not support step'):
      bound_capped_unsharded.step(x[:, :1], st, training=False)

    # 1. Single-device (no mesh, EP=1): num_pairs=12, ep_capacity_factor=0.5 ->
    # recv_buffer_size = 6; first 6 tokens dispatched, last 6 tokens dropped.
    y_ref_dropless = dropless_layer.bind(init_vars).layer(x, training=False)
    y_single_cap, emits_single_cap = bound_capped_unsharded.layer_with_emits(
        x, training=False
    )
    routing_single = emits_single_cap['routing']
    self.assertEqual(int(jnp.sum(routing_single.dispatched_mask)), 6)
    self.assertAlmostEqual(
        float(routing_single.dropped_token_fraction), 0.5, places=6
    )
    np.testing.assert_allclose(
        y_single_cap.values.reshape(12, 6)[:6],
        y_ref_dropless.values.reshape(12, 6)[:6],
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_array_equal(
        y_single_cap.values.reshape(12, 6)[6:],
        jnp.zeros((6, 6), dtype=jnp.float32),
    )

    # 2. Multi-device EP=2 mesh: B_local=2, T=3 -> num_pairs=6 per shard,
    # recv_buffer_size = ceil(0.5 * 6) = 3 on EP shard 0. All 12 tokens target
    # Expert 0 on EP shard 0; shard 0 prioritizes its own first 3 local tokens,
    # dropping its remaining 3 tokens and all 6 tokens from shard 1 (9 / 12 =
    # 0.75 dropped).
    mesh = jax.sharding.Mesh(
        jax.experimental.mesh_utils.create_device_mesh(
            (2,), devices=devices[:2]
        ),
        ('expert',),
    )
    p = jax.sharding.PartitionSpec
    sharded_params = jax.tree.map(
        lambda m, r: jax.device_put(
            r,
            jax.sharding.NamedSharding(
                mesh,
                m.get_partition_spec()
                if isinstance(m, meta.Partitioned)
                else p(),
            ),
        ),
        init_vars['params'],
        raw_params,
        is_leaf=lambda v: isinstance(v, meta.Partitioned),
    )
    sharded_x_vals = jax.device_put(
        x.values, jax.sharding.NamedSharding(mesh, p('expert', None, None))
    )

    def capped_loss(p_tree, xv):
      vars_boxed = {
          'params': flax.core.meta.replace_boxed(init_vars['params'], p_tree)
      }
      y, emits = capped_layer.bind(vars_boxed).layer_with_emits(
          types.Sequence(xv, x.mask), training=False
      )
      return jnp.sum(y.values**2), (y.values, emits['routing'])

    with sharding_lib.use_mesh(mesh):
      (_, (y_ep_cap, routing_ep)), (grad_p_ep, grad_x_ep) = jax.jit(
          jax.value_and_grad(capped_loss, argnums=(0, 1), has_aux=True)
      )(sharded_params, sharded_x_vals)

    expected_disp = np.zeros((4, 3, 1), dtype=bool)
    expected_disp[0, :, 0] = True  # First 3 tokens of shard 0 (B=0, T=0..2).
    np.testing.assert_array_equal(routing_ep.dispatched_mask, expected_disp)
    self.assertAlmostEqual(
        float(routing_ep.dropped_token_fraction), 0.75, places=6
    )
    np.testing.assert_allclose(
        y_ep_cap[0], y_ref_dropless.values[0], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_array_equal(y_ep_cap[1:], np.zeros((3, 3, 6)))
    self.assertTrue(bool(jnp.any(grad_x_ep[0] != 0.0)))
    np.testing.assert_array_equal(grad_x_ep[1:], np.zeros((3, 3, 6)))
    for leaf in jax.tree.leaves(grad_p_ep):
      self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))


if __name__ == '__main__':
  test_utils.main()
