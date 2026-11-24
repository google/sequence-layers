# Copyright 2024 Google LLC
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
"""Tests for the test utilities."""

from typing import override
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import sequence_layers.jax as sl
from sequence_layers.jax import test_utils
from sequence_layers.specs import test_utils_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class VerifyContractTest(test_utils.SequenceLayerTest, spec.VerifyContractTest):

  @override
  def get_dummy_layer(self, mismatch: bool):
    l = super().get_dummy_layer(mismatch)
    key = jax.random.PRNGKey(1234)
    x = test_utils.random_sequence(2, 5, 10)
    l = self.init_and_bind_layer(key, l, x)
    return l

  @override
  def stop_gradient(self, x: jax.Array) -> jax.Array:
    return jax.lax.stop_gradient(x)

  @override
  def make_param_grad_mismatch_layer(
      self,
      x: sl.Sequence,
      *,
      grad_scale_in_step: float,
      cast_input_to_float32: bool = False,
  ) -> sl.SequenceLayer:
    channel_shape = x.channel_shape

    class ParamGradMismatchLayer(sl.PreservesShape, sl.Stateless):
      """Parameterized scale layer with configurable step parameter grad."""

      @override
      def setup(self) -> None:
        self.weight = self.param(
            'weight',
            lambda rng, s: jnp.ones(s, dtype=jnp.float32),
            channel_shape,
        )

      @override
      def get_output_dtype(self, input_dtype, *, constants=None):
        del constants
        return jnp.float32 if cast_input_to_float32 else input_dtype

      def _vals(self, seq: sl.Sequence) -> jax.Array:
        return (
            seq.values.astype(jnp.float32)
            if cast_input_to_float32
            else seq.values
        )

      @override
      def layer(self, seq, *, training, constants=None):
        del training, constants
        return sl.Sequence(
            self._vals(seq) * self.weight, seq.mask
        ).mask_invalid()

      @override
      def step(self, seq, state, *, training, constants=None):
        del training, constants
        s = grad_scale_in_step
        eff_weight = s * self.weight + (1.0 - s) * jax.lax.stop_gradient(
            self.weight
        )
        return (
            sl.Sequence(self._vals(seq) * eff_weight, seq.mask).mask_invalid(),
            state,
        )

    return self.init_layer(ParamGradMismatchLayer(), x)

  def test_verify_contract_with_jax_flags(self):
    layer = self.get_dummy_layer(mismatch=False)
    x = sl.Sequence(
        jnp.ones((2, 5, 10)),
        jnp.ones((2, 5), dtype=bool),
    )
    self.verify_contract(layer, x, training=False, jit=True)
    self.verify_contract(
        layer,
        x,
        training=False,
        jit=True,
        test_gradients=False,
        test_batching=False,
    )

  def test_verify_contract_pad_stream_constants_list(self):
    c_layer = sl.Conditioning.Config(
        conditioning_name='c',
        projection=sl.Conditioning.Projection.IDENTITY,
        combination=sl.Conditioning.Combination.ADD,
        streaming=True,
    ).make()
    x = sl.Sequence(
        jnp.ones((1, 1, 2)), jnp.ones((1, 1), dtype=bool)
    ).mask_invalid()
    bound = c_layer.bind(
        c_layer.init(jax.random.key(0), x, training=False, constants={'c': x})
    )
    self.verify_contract(
        bound,
        x,
        training=False,
        constants={'c': x},
        stream_constants=True,
        stream_constants_list=[{'c': x}],
        pad_constants=True,
        test_2x_step=False,
    )


class StandardDtypeConfigsTest(
    test_utils.SequenceLayerTest, spec.StandardDtypeConfigsTest
):

  @parameterized.named_parameters(
      dict(
          testcase_name='defaults',
          kwargs={},
          expected=[
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.float32,
                  'compute_dtype': None,
              },
              {
                  'param_dtype': jnp.bfloat16,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
          ],
      ),
      dict(
          testcase_name='param_and_compute',
          kwargs={'param': True, 'compute': True},
          expected=[
              {
                  'param_dtype': jnp.float32,
                  'compute_dtype': None,
              },
              {
                  'param_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
          ],
      ),
      dict(
          testcase_name='named',
          kwargs={'named': True},
          expected=[
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.float32,
                  'compute_dtype': None,
                  'testcase_name': 'p-fp32_i-fp32_c-None',
              },
              {
                  'param_dtype': jnp.bfloat16,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
                  'testcase_name': 'p-bf16_i-bf16_c-bf16',
              },
          ],
      ),
  )
  def test_standard_dtype_configs_praxis_only(self, kwargs, expected):
    self.assertEqual(
        test_utils.standard_dtype_configs(praxis_only=True, **kwargs),
        expected,
    )

  def test_standard_dtype_configs_praxis_only_shuffled_spec_order(self):
    orig_spec_configs = test_utils.spec.standard_dtype_configs

    def reversed_spec(*args, **kwargs):
      return list(reversed(orig_spec_configs(*args, **kwargs)))

    with mock.patch.object(
        test_utils.spec, 'standard_dtype_configs', side_effect=reversed_spec
    ):
      self.assertEqual(
          test_utils.standard_dtype_configs(praxis_only=True),
          [
              {
                  'param_dtype': jnp.float32,
                  'input_dtype': jnp.float32,
                  'compute_dtype': None,
              },
              {
                  'param_dtype': jnp.bfloat16,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
          ],
      )
      self.assertEqual(
          test_utils.standard_dtype_configs(
              praxis_only=True, include_default=False
          ),
          [
              {
                  'param_dtype': jnp.bfloat16,
                  'input_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
          ],
      )
      self.assertEqual(
          test_utils.standard_dtype_configs(
              param=True, compute=True, praxis_only=True
          ),
          [
              {
                  'param_dtype': jnp.float32,
                  'compute_dtype': None,
              },
              {
                  'param_dtype': jnp.bfloat16,
                  'compute_dtype': jnp.bfloat16,
              },
          ],
      )


class NamedProductTest(test_utils.SequenceLayerTest, spec.NamedProductTest):
  pass


class ZipLongestTest(test_utils.SequenceLayerTest, spec.ZipLongestTest):
  pass


class AssertConfigDefaultsTest(
    test_utils.SequenceLayerTest, spec.AssertConfigDefaultsTest
):
  pass


class Shear2dTest(test_utils.SequenceLayerTest, spec.Shear2dTest):
  pass


if __name__ == '__main__':
  test_utils.main()
