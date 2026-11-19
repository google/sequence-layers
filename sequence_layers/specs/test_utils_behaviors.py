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
"""Abstract tests for test utilities."""

# pylint: disable=abstract-method

import dataclasses
import fractions
from typing import Any, override
from unittest import mock

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import types as types_spec


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec):
    del backend_sl  # Unused: test_utils is not part of the sl package.
    return {self.test_utils: test_utils_spec.ModuleSpec}


class StandardDtypeConfigsTest(test_utils_spec.SequenceLayerTest):
  """Abstract tests for standard_dtype_configs."""

  @parameterized.parameters(
      (
          dict(),
          {
              'p-fp32_i-fp32_c-None',  # default
              'p-bf16_i-bf16_c-bf16',
              'p-fp32_i-bf16_c-bf16',
              'p-bf16_i-fp32_c-None',
              'p-fp32_i-fp32_c-bf16',
          },
      ),
      (
          dict(param=True, compute=True),
          {
              'p-fp32_c-None',  # default
              'p-bf16_c-bf16',
              'p-fp32_c-bf16',
              'p-bf16_c-None',
          },
      ),
      (
          dict(param=True),
          {
              'p-fp32',
              'p-bf16',
          },
      ),
  )
  def test_standard_dtype_configs_returns_names(self, kwargs, expected):
    names = {
        c['testcase_name']
        for c in self.test_utils.standard_dtype_configs(named=True, **kwargs)
    }
    self.assertEqual(expected, names)
    spec_names = {
        c['testcase_name']
        for c in test_utils_spec.standard_dtype_configs(named=True, **kwargs)
    }
    self.assertEqual(expected, spec_names)

  def test_standard_dtype_configs_dtypes_and_accessors(self):
    fp32 = self.xp.float32
    bf16 = self.xp.bfloat16
    expected = [
        {
            'param_dtype': fp32,
            'input_dtype': fp32,
            'compute_dtype': None,
            'expected_dtype': fp32,
        },
        {
            'param_dtype': bf16,
            'input_dtype': bf16,
            'compute_dtype': bf16,
            'expected_dtype': bf16,
        },
        {
            'param_dtype': fp32,
            'input_dtype': bf16,
            'compute_dtype': bf16,
            'expected_dtype': bf16,
        },
        {
            'param_dtype': bf16,
            'input_dtype': fp32,
            'compute_dtype': None,
            'expected_dtype': fp32,
        },
        {
            'param_dtype': fp32,
            'input_dtype': fp32,
            'compute_dtype': bf16,
            'expected_dtype': bf16,
        },
    ]
    self.assertEqual(
        self.test_utils.standard_dtype_configs(expected=True),
        expected,
    )
    resolved_from_spec = [
        {k: fn(self.xp) for k, fn in c.items()}
        for c in test_utils_spec.standard_dtype_configs(expected=True)
    ]
    self.assertEqual(resolved_from_spec, expected)


class NamedProductTest(test_utils_spec.SequenceLayerTest):
  """Abstract tests for named_product."""

  @parameterized.parameters(
      {
          'first': [('a', 'alpha'), ('b', 'beta')],
          'second': [('1', 1), ('2', 2), ('3', 3)],
          'expected': [
              ('a_1', 'alpha', 1),
              ('a_2', 'alpha', 2),
              ('a_3', 'alpha', 3),
              ('b_1', 'beta', 1),
              ('b_2', 'beta', 2),
              ('b_3', 'beta', 3),
          ],
      },
      {
          'first': [{'a': 'alpha', 'testcase_name': 'test'}],
          'second': [('1', 1), ('2', 2)],
          'expected': [
              ('test_1', 'alpha', 1),
              ('test_2', 'alpha', 2),
          ],
      },
      {
          'first': [
              {'letter': 'a', 'testcase_name': 'alpha'},
              {'testcase_name': 'beta', 'letter': 'b'},
          ],
          'second': [
              {'testcase_name': 'one', 'number': 1},
              {'number': 2, 'testcase_name': 'two'},
          ],
          'expected': [
              {'letter': 'a', 'number': 1, 'testcase_name': 'alpha_one'},
              {'letter': 'a', 'number': 2, 'testcase_name': 'alpha_two'},
              {'letter': 'b', 'number': 1, 'testcase_name': 'beta_one'},
              {'letter': 'b', 'number': 2, 'testcase_name': 'beta_two'},
          ],
      },
  )
  @mock.patch.object(parameterized, 'named_parameters', autospec=True)
  def test_builds_named_products(self, mock_fn, first, second, expected):
    self.test_utils.named_product(first, second)
    self.assertSequenceEqual(mock_fn.call_args.args, expected)

  @parameterized.parameters(
      {
          'first': [{'testcase_name': 'alpha', 'letter': 'a'}, {'letter': 'b'}],
          'second': [('1', 1), ('2', 2), ('3', 3)],
          'iterator_without_testcase_name': 1,
      },
      {
          'first': [{'testcase_name': 'alpha', 'letter': 'a'}],
          'second': [('1', 1), ()],
          'iterator_without_testcase_name': 2,
      },
  )
  def test_raises_on_missing_testcase_names(
      self, first, second, iterator_without_testcase_name
  ):
    with self.assertRaisesRegex(
        ValueError, str(iterator_without_testcase_name)
    ):
      self.test_utils.named_product(first, second)


class ZipLongestTest(test_utils_spec.SequenceLayerTest):
  """Abstract tests for zip_longest."""

  @parameterized.parameters(
      {
          'targets': [('a',), ('b',)],
          'sources': [(1,), (2,)],
          'expected': [('a', 1), ('b', 2)],
      },
      {
          'targets': [('a',), ('b',)],
          'sources': [(1,)],
          'expected': [('a', 1), ('b', 1)],
      },
      {
          'targets': [('a',)],
          'sources': [(1,), (2,)],
          'expected': [('a', 1), ('a', 2)],
      },
      {
          'targets': [{'testcase_name': 'a'}],
          'sources': [{'val': 1}],
          'expected': [{'testcase_name': 'a', 'val': 1}],
      },
  )
  def test_zip_longest(self, targets, sources, expected):
    results = self.test_utils.zip_longest(targets, sources)
    self.assertEqual(results, expected)


class GenericDummyLayer(types_spec.SequenceLayer):
  """Generic dummy layer for testing verify_contract."""

  @property
  @override
  def name(self) -> str | None:
    return None

  @override
  def layer(
      self,
      x: types_spec.Sequence,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Sequence:
    return x

  @override
  def step(
      self,
      x: types_spec.Sequence,
      state: types_spec.State,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[types_spec.Sequence, types_spec.State]:
    return x, state

  @override
  def step_with_emits(
      self,
      x: types_spec.Sequence,
      state: types_spec.State,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[types_spec.Sequence, types_spec.State, types_spec.Emits]:
    y, state = self.step(x, state, constants=constants, training=training)
    return y, state, ()

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types_spec.ChannelSpec,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.State:
    return None

  @property
  @override
  def receptive_field(self) -> tuple[int, int]:
    return (0, 0)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types_spec.ReceptiveField]:
    return {0: self.receptive_field}

  @property
  @override
  def block_size(self) -> int:
    return 1

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1)  # pylint: disable=abstract-class-instantiated

  @property
  @override
  def input_latency(self) -> int:
    return 0

  @property
  @override
  def output_latency(self) -> int:
    return 0

  @property
  @override
  def supports_step(self) -> bool:
    return True

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return input_latency

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    return output_latency

  @override
  def layer_with_emits(
      self,
      x: types_spec.Sequence,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[types_spec.Sequence, types_spec.Emits]:
    return self.layer(x, training=training, constants=constants), ()

  @override
  def get_output_shape_for_sequence(
      self,
      x: types_spec.Sequence,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Shape:
    return self.get_output_shape(x.channel_shape, constants=constants)

  @override
  def get_output_shape(
      self,
      input_shape: types_spec.ShapeLike,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Shape:
    return tuple(input_shape)

  @override
  def get_output_dtype(
      self,
      input_dtype: types_spec.DType,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.DType:
    return input_dtype

  @override
  def get_output_spec(
      self,
      input_spec: types_spec.ChannelSpec,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.ChannelSpec:
    shape = self.get_output_shape(input_spec.shape, constants=constants)
    dtype = self.get_output_dtype(input_spec.dtype, constants=constants)

    class Spec:
      """Dummy spec class."""

      def __init__(self, s: types_spec.Shape, d: Any):
        self.shape = s
        self.dtype = d

    return Spec(shape, dtype)


class GenericMismatchedDummyLayer(GenericDummyLayer):
  """Dummy layer that induces a mismatch by returning zeros in layer()."""

  @override
  def layer(
      self,
      x: types_spec.Sequence,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Sequence:
    return x.apply_values(lambda v: v * 0.0)


class VerifyContractTest(test_utils_spec.SequenceLayerTest):
  """Abstract tests for verify_contract."""

  def get_dummy_layer(self, mismatch: bool) -> Any:
    """Returns a dummy layer for testing."""
    backend_sl = self.sl

    if mismatch:

      class BackendMismatchedDummyLayer(
          GenericMismatchedDummyLayer, backend_sl.SequenceLayer
      ):
        """Mismatched dummy layer for backend."""

      return BackendMismatchedDummyLayer()

    class BackendDummyLayer(GenericDummyLayer, backend_sl.SequenceLayer):
      """Dummy layer for backend."""

    return BackendDummyLayer()

  def test_verify_contract_catches_step_mismatch(self):
    layer = self.get_dummy_layer(mismatch=True)

    x = self.sl.Sequence(
        self.xp.array(np.ones((2, 5, 10))),
        self.xp.array(np.ones((2, 5), dtype=bool)),
    )

    with self.assertRaises(AssertionError):
      self.verify_contract(layer, x, training=False)

  def test_verify_contract_succeeds_when_equivalent(self):
    layer = self.get_dummy_layer(mismatch=False)

    x = self.sl.Sequence(
        self.xp.array(np.ones((2, 5, 10))),
        self.xp.array(np.ones((2, 5), dtype=bool)),
    )

    self.verify_contract(layer, x, training=False)

  def test_verify_contract_handles_stream_constants(self):
    layer = self.get_dummy_layer(mismatch=False)

    x = self.sl.Sequence(
        self.xp.array(np.ones((2, 5, 10))),
        self.xp.array(np.ones((2, 5), dtype=bool)),
    )
    constants = {
        'c': self.sl.Sequence(
            self.xp.array(np.ones((2, 5, 1))),
            self.xp.array(np.ones((2, 5), dtype=bool)),
        )
    }

    self.verify_contract(
        layer, x, training=False, constants=constants, stream_constants=True
    )

  def test_verify_contract_all_masked_sequence(self):
    layer = self.get_dummy_layer(mismatch=False)

    x = self.sl.Sequence(
        self.xp.array(np.ones((2, 5, 10))),
        self.xp.array(np.zeros((2, 5), dtype=bool)),
    ).mask_invalid()

    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.shape, (2, 5, 10))
    self.assertAllEqual(y.mask, np.zeros((2, 5), dtype=bool))

  def test_verify_contract_zero_length_sequence(self):
    backend_sl: Any = self.sl

    class SliceToTwoChannels(backend_sl.PreservesType, backend_sl.Stateless):
      """Slices the channel axis down to 2 channels ((B, T, C) -> (B, T, 2))."""

      @property
      def receptive_field(self) -> types_spec.ReceptiveField:
        return (0, 0)

      def get_output_shape(
          self,
          input_shape: types_spec.ShapeLike,
          *,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.Shape:
        del input_shape, constants
        return (2,)

      def layer(
          self,
          x: types_spec.Sequence,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.Sequence:
        del training, constants
        return x[:, :, :2]

    # Output channels (2) != input channels (4): when T == 0, step unrolling
    # executes zero steps, catching seeding from input_spec ((2, 0, 4)).
    x = self.sl.Sequence(
        self.xp.zeros((2, 0, 4), dtype=self.xp.float32),
        self.xp.zeros((2, 0), dtype=self.xp.bool_),
    )
    layer = self.init_layer(SliceToTwoChannels(), x, bind_only=True)

    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.shape, (2, 0, 2))
    self.assertEqual(y.dtype, self.xp.float32)
    self.assertAllEqual(y.mask, np.zeros((2, 0), dtype=bool))

  @parameterized.named_parameters(
      ('shorter_than_block_size', [[True], [False]], [[1.0], [0.0]]),
      (
          'across_multiple_blocks',
          [[True, True, True], [True, True, False]],
          [[1.0, 2.0, 3.0], [1.0, 2.0, 0.0]],
      ),
  )
  def test_verify_contract_partial_block(self, mask, expected_values):
    xp = self.xp
    backend_sl: Any = self.sl

    class AddStepIndexBlock2(GenericDummyLayer, backend_sl.SequenceLayer):
      """Block-size 2 layer adding 1-based timestep index [1, 2, ...] to x."""

      @property
      @override
      def block_size(self) -> int:
        return 2

      @override
      def get_initial_state(
          self,
          batch_size: int,
          input_spec: types_spec.ChannelSpec,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.State:
        del training, constants
        return xp.zeros((batch_size, 1), dtype=input_spec.dtype)

      @override
      def layer(
          self,
          x: types_spec.Sequence,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.Sequence:
        del training, constants
        t = xp.array(1 + np.arange(x.shape[1]), dtype=x.dtype)
        return x.apply_values(lambda v: v + t).mask_invalid()

      @override
      @backend_sl.check_step
      def step(
          self,
          x: types_spec.Sequence,
          state: types_spec.State,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> tuple[types_spec.Sequence, types_spec.State]:
        del training, constants
        t = state + xp.array(1 + np.arange(x.shape[1]), dtype=x.dtype)
        y = x.apply_values(lambda v: v + t).mask_invalid()
        return y, state + x.shape[1]

    mask_np = np.array(mask, dtype=bool)
    x = self.sl.Sequence(
        self.xp.zeros(mask_np.shape, dtype=self.xp.float32),
        self.xp.array(mask_np),
    ).mask_invalid()
    layer = self.init_layer(AddStepIndexBlock2(), x, bind_only=True)

    y = self.verify_contract(layer, x, training=False)
    self.assertAllClose(y.values, np.array(expected_values, dtype=np.float32))
    self.assertAllEqual(y.mask, mask_np)


@dataclasses.dataclass(frozen=True)
class _DummyConfig(types_spec.SequenceLayerConfig):
  float_val: float = 1.0
  int_val: int = 4
  str_val: str = 'test'
  wrapped_val: Any = None
  name: str | None = None

  @override
  def make(self) -> Any:
    return None


class AssertConfigDefaultsTest(test_utils_spec.SequenceLayerTest):
  """Abstract tests for assertConfigDefaults helper."""

  def test_assert_config_defaults_success(self):
    class _WrappedData:

      def __init__(self, data):
        self.data = data

    self.assertConfigDefaults(
        _DummyConfig,
        {
            'float_val': 1.0,
            'int_val': 4,
            'str_val': 'test',
            'wrapped_val': 2.0,
            'name': None,
        },
        wrapped_val=_WrappedData(2.0),
    )

  def test_assert_config_defaults_mismatch_raises(self):
    with self.assertRaises(AssertionError):
      self.assertConfigDefaults(
          _DummyConfig,
          {'float_val': 999.0, 'int_val': 4, 'str_val': 'test', 'name': None},
      )
