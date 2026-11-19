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

import fractions
from typing import override
from unittest import mock

from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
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

  def test_verify_contract_with_jax_flags(self):
    """Tests that disabling optional JAX features (gradients, batching) doesn't crash.

    Default paths (with these flags as True) are tested in all other tests.
    """
    layer = self.get_dummy_layer(mismatch=False)
    x = sl.Sequence(
        jnp.ones((2, 5, 10)),
        jnp.ones((2, 5), dtype=bool),
    )
    self.verify_contract(
        layer, x, training=False, test_gradients=False, test_batching=False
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

  def test_verify_contract_stream_constants_list_requires_stream_constants(
      self,
  ):
    layer = self.get_dummy_layer(mismatch=False)
    x = sl.Sequence(
        jnp.ones((2, 5, 10)),
        jnp.ones((2, 5), dtype=bool),
    )
    with self.assertRaisesRegex(
        ValueError,
        'stream_constants must be True when stream_constants_list is provided',
    ):
      self.verify_contract(
          layer,
          x,
          training=False,
          stream_constants_list=[{}] * 5,
      )

  def test_verify_contract_pad_stream_constants_list_multiblock_invalid_tail(
      self,
  ):
    class Block2StreamConstLayer(sl.PreservesType, sl.SequenceLayer):
      """Block-size 2 layer whose output mask depends on c.mask."""

      @property
      def block_size(self) -> int:
        return 2

      @property
      def output_ratio(self) -> fractions.Fraction:
        return fractions.Fraction(1, 2)

      @property
      def receptive_field_per_step(self) -> dict[int, sl.ReceptiveField]:
        return {0: (0, 1)}

      def get_output_shape(self, input_shape, *, constants=None):
        return tuple(input_shape)

      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        return ()

      def layer(self, x, *, training, constants=None):
        assert constants is not None
        c = constants['c'].pad_to_multiple(2).mask_invalid()
        x_p = x.pad_to_multiple(2).mask_invalid()
        vals = (x_p.values[:, ::2] + x_p.values[:, 1::2]) + (
            c.values[:, ::2] + c.values[:, 1::2]
        )
        # Union with c.mask so any valid mask in padded c steps would fail!
        mask = (x_p.mask[:, ::2] & x_p.mask[:, 1::2]) | (
            c.mask[:, ::2] & c.mask[:, 1::2]
        )
        return sl.Sequence(vals, mask)

      def step(self, x, state, *, training, constants=None):
        return self.layer(x, training=training, constants=constants), state

    layer = Block2StreamConstLayer().bind({})
    x = sl.Sequence(
        jnp.arange(16, dtype=jnp.float32).reshape((2, 4, 2)),
        jnp.array([[True, True, True, True], [True, True, False, False]]),
    ).mask_invalid()
    c = sl.Sequence(
        jnp.ones((2, 4, 2), dtype=jnp.float32),
        jnp.array([[True, True, True, True], [True, True, False, False]]),
    ).mask_invalid()
    stream_list: list[sl.Constants] = [
        {'c': c[:, 0:2], 'tag': jnp.array([1, 2], dtype=jnp.int32)},
        {'c': c[:, 2:4], 'tag': jnp.array([1, 2], dtype=jnp.int32)},
    ]
    self.verify_contract(
        layer,
        x,
        training=False,
        constants={'c': c, 'tag': jnp.array([1, 2], dtype=jnp.int32)},
        stream_constants=True,
        stream_constants_list=stream_list,
        pad_constants=True,
        test_2x_step=False,
    )

  def test_gradient_receptive_field_real_to_complex_checks_imaginary(self):
    class RealToComplexShiftImagLayer(sl.SequenceLayer):
      """Re(y_t) = x_t, Im(y_t) = x_{t-1}."""

      declared_rf: tuple[int, int] = (-1, 0)

      @property
      def receptive_field_per_step(self) -> dict[int, sl.ReceptiveField]:
        return {0: self.declared_rf}

      def get_output_shape(self, input_shape, *, constants=None):
        return tuple(input_shape)

      def get_output_dtype(self, input_dtype, *, constants=None):
        return jnp.complex64

      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        return jnp.zeros((batch_size, 1, *input_spec.shape), input_spec.dtype)

      def layer(self, x, *, training, constants=None):
        x_m = x.mask_invalid()
        prev = jnp.pad(
            x_m.values,
            [(0, 0), (1, 0)] + [(0, 0)] * (x_m.values.ndim - 2),
        )[:, :-1]
        return sl.Sequence(x_m.values + 1j * prev, x.mask)

      def step(self, x, state, *, training, constants=None):
        x_m = x.mask_invalid()
        buf = jnp.concatenate([state, x_m.values], axis=1)
        prev = buf[:, :-1]
        return sl.Sequence(x_m.values + 1j * prev, x.mask), buf[:, -1:]

    x = test_utils.random_sequence(2, 6, 3, dtype=jnp.float32)

    valid_layer = RealToComplexShiftImagLayer(declared_rf=(-1, 0)).bind({})
    self.verify_contract(valid_layer, x, training=False)

    wrong_rf_layer = RealToComplexShiftImagLayer(declared_rf=(0, 0)).bind({})
    with self.assertRaises(AssertionError):
      self.verify_contract(wrong_rf_layer, x, training=False)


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


class Shear2dTest(test_utils.SequenceLayerTest):

  @parameterized.named_parameters(
      dict(
          testcase_name='basic_3x3',
          input_array=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          expected_output=[
              [0, 0, 1, 2, 3],
              [0, 4, 5, 6, 0],
              [7, 8, 9, 0, 0],
          ],
      ),
      dict(
          testcase_name='rect_more_rows',
          input_array=[[1, 2], [3, 4], [5, 6]],
          expected_output=[[0, 0, 1, 2], [0, 3, 4, 0], [5, 6, 0, 0]],
      ),
      dict(
          testcase_name='rect_more_cols',
          input_array=[[1, 2, 3, 4], [5, 6, 7, 8]],
          expected_output=[[0, 1, 2, 3, 4], [5, 6, 7, 8, 0]],
      ),
      dict(
          testcase_name='single_row',
          input_array=[[1, 2, 3]],
          expected_output=[[1, 2, 3]],
      ),
      dict(
          testcase_name='single_col',
          input_array=[[1], [2], [3]],
          expected_output=[[0, 0, 1], [0, 2, 0], [3, 0, 0]],
      ),
      dict(
          testcase_name='with_zeros',
          input_array=[[0, 1], [0, 0]],
          expected_output=[[0, 0, 1], [0, 0, 0]],
      ),
  )
  def test_shear_2d(self, input_array, expected_output):
    output = test_utils._shear_2d(np.array(input_array))
    self.assertAllEqual(output, np.array(expected_output))


if __name__ == '__main__':
  test_utils.main()
