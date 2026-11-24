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

import abc
from collections.abc import Callable, Iterator, Mapping
import dataclasses
import fractions
from typing import Any, NamedTuple, override
from unittest import mock

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import initializers as initializers_spec
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import types as types_spec


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests `specs.test_utils` protocol compliance and `specs` `__all__`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec):
    del backend_sl  # Unused: test_utils is not part of the sl package.
    return {self.test_utils: test_utils_spec.ModuleSpec}

  def test_specs_all_exports_exist(self) -> None:
    for mod in (
        specs,
        types_spec,
        backend_spec,
        initializers_spec,
        test_utils_spec,
    ):
      with self.subTest(module=mod.__name__):
        self.assertNotEmpty(mod.__all__)
        for name in mod.__all__:
          self.assertTrue(
              hasattr(mod, name),
              f'{mod.__name__}.__all__ lists missing attribute {name!r}.',
          )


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


class _FrozenMapping(Mapping[str, Any]):
  """Hashable `Mapping` not subclassing `dict` (like `flax.core.FrozenDict`)."""

  def __init__(self, values: Mapping[str, Any]):
    # Adding 0.0 allocates fresh float instances so container equality cannot
    # short-circuit on object identity when comparing NaNs.
    self._values = {
        k: v + 0.0 if isinstance(v, float) else v for k, v in values.items()
    }

  @override
  def __getitem__(self, key: str) -> Any:
    return self._values[key]

  @override
  def __iter__(self) -> Iterator[str]:
    return iter(self._values)

  @override
  def __len__(self) -> int:
    return len(self._values)

  @override
  def __hash__(self) -> int:
    return hash(tuple((k, self._values[k]) for k in sorted(self._values)))


class _StatePair(NamedTuple):
  buf: Any


def _make_stateful_rf_layer(
    backend_sl: Any,
    xp: Any,
    step_fn: Callable[[Any, Any], tuple[Any, Any]],
    rf: types_spec.ReceptiveField | dict[int, types_spec.ReceptiveField],
    *,
    out_dtype: Any = None,
    state_dtype: Any = None,
    output_ratio: fractions.Fraction = fractions.Fraction(1, 1),
) -> Any:
  """Builds a `(B, 1, *C)`-state layer for receptive-field contract tests."""
  rf_map = rf if isinstance(rf, dict) else {0: rf}

  class StatefulRfLayer(backend_sl.PreservesShape, backend_sl.SequenceLayer):
    """Stateful layer delegating `layer()` to `step()` from zero state."""

    @property
    def output_ratio(self) -> fractions.Fraction:
      return output_ratio

    @property
    def receptive_field_per_step(
        self,
    ) -> dict[int, types_spec.ReceptiveField]:
      return rf_map

    def get_output_dtype(self, input_dtype, *, constants=None):
      del constants
      return out_dtype if out_dtype is not None else input_dtype

    def get_initial_state(
        self, batch_size, input_spec, *, training, constants=None
    ):
      del training, constants
      dtype = state_dtype if state_dtype is not None else input_spec.dtype
      return xp.zeros((batch_size, 1, *input_spec.shape), dtype=dtype)

    def layer(self, x, *, training, constants=None):
      state = self.get_initial_state(
          x.shape[0], x.channel_spec, training=training, constants=constants
      )
      y, _ = self.step(x, state, training=training, constants=constants)
      return y

    def step(self, x, state, *, training, constants=None):
      del training, constants
      x_m = x.mask_invalid()
      vals, next_state = step_fn(x_m.values, state)
      mask = x.mask
      if output_ratio.numerator != 1:
        n = output_ratio.numerator
        mask = xp.concatenate([mask[:, :, None]] * n, axis=2).reshape(
            (x.shape[0], n * x.shape[1])
        )
      return backend_sl.Sequence(vals, mask).mask_invalid(), next_state

  return StatefulRfLayer()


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

  @abc.abstractmethod
  def stop_gradient(self, x: types_spec.Array) -> types_spec.Array:
    """Returns `x` with reverse-mode gradients stopped."""

  @abc.abstractmethod
  def make_param_grad_mismatch_layer(
      self,
      x: Any,
      *,
      grad_scale_in_step: float,
      cast_input_to_float32: bool = False,
  ) -> Any:
    """Returns an initialized layer scaling parameter grads in `step()`."""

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

  def test_verify_contract_checks_config_copy(self):
    x = self.sl.Sequence(
        self.xp.zeros((2, 3, 4), dtype=self.xp.float32),
        self.xp.array(np.ones((2, 3), dtype=bool)),
    )
    valid_layer = self.init_layer(
        self.test_utils.NonSteppableLayer.Config().make(), x, bind_only=True
    )
    self.verify_contract(valid_layer, x, training=False)

    non_steppable_config_cls: Any = self.test_utils.NonSteppableLayer.Config

    @dataclasses.dataclass(frozen=True)
    class NonIdempotentConfig(non_steppable_config_cls):
      """Mock config whose __post_init__ wraps `tag` again on each copy."""

      tag: Any = 1

      def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, 'tag', (self.tag,))

    broken_layer = self.init_layer(
        NonIdempotentConfig().make(), x, bind_only=True
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(broken_layer, x, training=False)

  def test_assert_config_copy_equal_nan(self) -> None:
    non_steppable_config_cls: Any = self.test_utils.NonSteppableLayer.Config

    @dataclasses.dataclass(frozen=True)
    class NanConfig(non_steppable_config_cls):
      """Mock config holding NaN values across scalar, tuple, and Mapping."""

      float_value: float = float('nan')
      complex_value: complex = complex(float('nan'), 1.0)
      tuple_value: tuple[float, float] = (float('nan'), 1.0)
      mapping_value: Mapping[str, float] = dataclasses.field(
          default_factory=lambda: _FrozenMapping({'a': float('nan')})
      )
      override_on_copy: tuple[str, Any] | None = None

      def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self,
            'tuple_value',
            tuple(v + 0.0 for v in self.tuple_value),
        )
        object.__setattr__(
            self, 'mapping_value', _FrozenMapping(self.mapping_value)
        )

      def copy(self, **kwargs: Any) -> Any:
        if self.override_on_copy is not None:
          field_name, field_value = self.override_on_copy
          kwargs = {field_name: field_value, **kwargs}
        return super().copy(**kwargs)

    config = NanConfig(
        float_value=float('nan'),
        complex_value=complex(float('nan'), 1.0),
        tuple_value=(float('nan'), 1.0),
        mapping_value={'a': float('nan')},
    )
    self.assertConfigCopyEqual(config)

    for case_name, field_name, finite_value in (
        ('float', 'float_value', 0.0),
        ('complex_real', 'complex_value', complex(0.0, 1.0)),
        ('complex_imag', 'complex_value', complex(float('nan'), 0.0)),
        ('tuple', 'tuple_value', (0.0, 1.0)),
        ('mapping', 'mapping_value', _FrozenMapping({'a': 0.0})),
    ):
      with self.subTest(case=case_name):
        mismatched = NanConfig(override_on_copy=(field_name, finite_value))
        with self.assertRaises(AssertionError):
          self.assertConfigCopyEqual(mismatched)

  def test_verify_contract_verify_masked(self) -> None:
    layer = self.get_dummy_layer(mismatch=False)
    mask = self.xp.array([[True, True, False], [True, False, False]])
    unmasked_seq = self.sl.Sequence(
        self.xp.array(np.ones((2, 3, 2), dtype=np.float32)),
        mask,
    )
    with self.assertRaises(AssertionError):
      self.verify_masked(unmasked_seq)
    with self.assertRaises(AssertionError):
      self.verify_contract(layer, unmasked_seq, training=False)

    # Even an improperly constructed MaskedSequence with non-zero invalid frames
    # is caught because verify_masked re-masks from Sequence(values, mask).
    invalid_masked_seq = self.sl.MaskedSequence(
        self.xp.array(np.ones((2, 3, 2), dtype=np.float32)),
        mask,
    )
    with self.assertRaises(AssertionError):
      self.verify_masked(invalid_masked_seq)
    with self.assertRaises(AssertionError):
      self.verify_contract(layer, invalid_masked_seq, training=False)

  def test_verify_contract_state_invariance(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl

    class GrowingStateLayer(
        backend_sl.PreservesType,
        backend_sl.PreservesShape,
        backend_sl.SequenceLayer,
    ):
      """Matches `layer()`, but grows state time axis on each `step()`."""

      @property
      def receptive_field_per_step(
          self,
      ) -> dict[int, types_spec.ReceptiveField]:
        return {0: (0, 0)}

      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        del training, constants
        return xp.zeros(
            (batch_size, 1, *input_spec.shape), dtype=input_spec.dtype
        )

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x.mask_invalid()

      def step(self, x, state, *, training, constants=None):
        del training, constants
        return x.mask_invalid(), xp.concatenate([state, x.values], axis=1)

    class DtypeMutatingStateLayer(GrowingStateLayer):
      """Matches `layer()`, but changes state dtype in `step()`."""

      @override
      def step(self, x, state, *, training, constants=None):
        del training, constants
        return x.mask_invalid(), state.astype(xp.float16)

    class StructureMutatingStateLayer(GrowingStateLayer):
      """Matches `layer()`, but wraps state in a list in `step()`."""

      @override
      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        del batch_size, input_spec, training, constants
        return ()

      @override
      def step(self, x, state, *, training, constants=None):
        del state, training, constants
        return x.mask_invalid(), []

    class NamedTupleToTupleStateLayer(GrowingStateLayer):
      """Matches `layer()`, but converts NamedTuple state to a plain tuple."""

      @override
      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        del training, constants
        return _StatePair(
            xp.zeros((batch_size, 1, *input_spec.shape), dtype=input_spec.dtype)
        )

      @override
      def step(self, x, state, *, training, constants=None):
        del training, constants
        return x.mask_invalid(), (state[0],)

    x = self.random_sequence(2, 3, 2, low_length=1)
    for broken_cls in (
        GrowingStateLayer,
        DtypeMutatingStateLayer,
        StructureMutatingStateLayer,
        NamedTupleToTupleStateLayer,
    ):
      with self.subTest(broken_cls.__name__):
        layer = self.init_layer(broken_cls(), x, bind_only=True)
        with self.assertRaises(AssertionError):
          self.verify_contract(layer, x, training=False)

  def test_verify_contract_empty_output_on_non_empty_input_raises(self) -> None:
    backend_sl: Any = self.sl

    class DropTwoFramesLayer(
        backend_sl.PreservesType, backend_sl.StatelessPointwise
    ):
      """Drops the first two frames along time."""

      @property
      def supports_step(self) -> bool:
        return False

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x[:, 2:]

    x_short = self.random_sequence(2, 2, 3, low_length=1)
    layer = self.init_layer(DropTwoFramesLayer(), x_short, bind_only=True)
    with self.assertRaisesRegex(ValueError, 'Layer output is empty'):
      self.verify_contract(layer, x_short, training=False)

    x_empty = self.random_sequence(2, 0, 3)
    y_empty = self.verify_contract(
        layer, x_empty, training=False, test_receptive_field=False
    )
    self.assertEqual(y_empty.shape, (2, 0, 3))

  def test_verify_contract_padding_invariance(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl

    def make_unmasked_sum_layer(*, sum_constant: bool) -> Any:
      class UnmaskedSumLayer(
          backend_sl.PreservesType, backend_sl.StatelessPointwise
      ):
        """Leaks unmasked time sum of `x` or `constants['c']` into outputs."""

        @property
        def supports_step(self) -> bool:
          return False

        @property
        def receptive_field_per_step(
            self,
        ) -> dict[int, types_spec.ReceptiveField]:
          return {0: (0, 0) if sum_constant else (-np.inf, np.inf)}

        def layer(self, x, *, training, constants=None):
          del training
          if sum_constant:
            assert constants is not None
            c_total = constants['c'].values.sum(axis=1, keepdims=True)
            return backend_sl.Sequence(
                x.mask_invalid().values + c_total, x.mask
            )
          total = x.values.sum(axis=1, keepdims=True)
          return backend_sl.Sequence(
              xp.broadcast_to(total, x.values.shape), x.mask
          )

      return self.init_layer(UnmaskedSumLayer(), x, bind_only=True)

    x = self.sl.Sequence(
        xp.array(np.ones((2, 4, 3), dtype=np.float32)),
        xp.array([[True, True, False, False], [True, False, False, False]]),
    ).mask_invalid()
    broken = make_unmasked_sum_layer(sum_constant=False)
    with self.assertRaises(AssertionError):
      self.verify_contract(broken, x, training=False)
    self.verify_contract(
        broken, x, training=False, padding_invariance_pad_value=0.0
    )
    self.verify_contract(
        broken, x, training=False, test_padding_invariance=False
    )

    c = self.sl.Sequence(
        xp.array(np.ones((2, 4, 3), dtype=np.float32)),
        xp.array([[True, True, False, False], [True, True, True, False]]),
    ).mask_invalid()
    broken_const = make_unmasked_sum_layer(sum_constant=True)
    self.verify_contract(
        broken_const,
        x,
        training=False,
        constants={'c': c},
        pad_constants=False,
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(
          broken_const,
          x,
          training=False,
          constants={'c': c},
          pad_constants=True,
      )

  def test_verify_contract_step_padding_invariance(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl

    class StepPaddingLeakLayer(
        backend_sl.PreservesType,
        backend_sl.PreservesShape,
        backend_sl.SequenceLayer,
    ):
      """Masks invalid frames in `layer()`, but accumulates unmasked `x` in `step()`."""

      @property
      def receptive_field_per_step(
          self,
      ) -> dict[int, types_spec.ReceptiveField]:
        return {0: (-np.inf, 0)}

      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        del training, constants
        return xp.zeros(
            (batch_size, 1, *input_spec.shape), dtype=input_spec.dtype
        )

      def _scan_sum(self, vals, state):
        outputs = []
        cur = state
        for t in range(vals.shape[1]):
          cur = cur + vals[:, t : t + 1]
          outputs.append(cur)
        if not outputs:
          return xp.zeros(vals.shape, dtype=vals.dtype), cur
        return xp.concatenate(outputs, axis=1), cur

      def layer(self, x, *, training, constants=None):
        x_m = x.mask_invalid()
        state = self.get_initial_state(
            x_m.shape[0],
            x_m.channel_spec,
            training=training,
            constants=constants,
        )
        y_vals, _ = self._scan_sum(x_m.values, state)
        return backend_sl.Sequence(y_vals, x.mask).mask_invalid()

      def step(self, x, state, *, training, constants=None):
        del training, constants
        y_vals, cur = self._scan_sum(x.values, state)
        return backend_sl.Sequence(y_vals, x.mask).mask_invalid(), cur

    # Non-contiguous mask: t=1 is invalid (0 in x, NaN in padded x) and t=2 is
    # valid, so step() leaks t=1's NaN into t=2 while layer() masks it out.
    x = self.sl.Sequence(
        xp.array(np.ones((2, 4, 2), dtype=np.float32)),
        xp.array([[True, False, True, False], [True, True, False, False]]),
    ).mask_invalid()
    layer = self.init_layer(StepPaddingLeakLayer(), x, bind_only=True)
    self.verify_contract(
        layer, x, training=False, test_padding_invariance=False
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(layer, x, training=False)

  def test_verify_contract_stream_constants_list_requires_stream_constants(
      self,
  ) -> None:
    layer = self.get_dummy_layer(mismatch=False)
    x = self.random_sequence(2, 4, 10)
    with self.assertRaisesRegex(
        ValueError,
        'stream_constants must be True when stream_constants_list is provided',
    ):
      self.verify_contract(
          layer, x, training=False, stream_constants_list=[{}] * 4
      )

  def make_block2_stream_const_layer(self, *, mask_in_step: bool = True) -> Any:
    """Returns a block-size 2 layer streaming `constants['c']`."""
    xp = self.xp
    backend_sl: Any = self.sl

    class Block2StreamConstLayer(
        backend_sl.PreservesType, backend_sl.SequenceLayer
    ):
      """Block-size 2 layer streaming `constants['c']`."""

      @property
      def block_size(self) -> int:
        return 2

      @property
      def output_ratio(self) -> fractions.Fraction:
        return fractions.Fraction(1, 2)

      @property
      def receptive_field_per_step(
          self,
      ) -> dict[int, types_spec.ReceptiveField]:
        return {0: (0, 1)}

      def get_output_shape(self, input_shape, *, constants=None):
        del constants
        return tuple(input_shape)

      def get_initial_state(
          self, batch_size, input_spec, *, training, constants=None
      ):
        del training, constants
        return xp.zeros(
            (batch_size, 1, *input_spec.shape), dtype=input_spec.dtype
        )

      def _apply(self, x, *, constants, mask_c: bool):
        assert constants is not None
        c_raw = constants['c']
        c = c_raw.pad_time(0, (-c_raw.shape[1]) % 2, valid=False)
        if mask_c:
          c = c.mask_invalid()
        x_p = x.pad_time(0, (-x.shape[1]) % 2, valid=False).mask_invalid()
        vals = (x_p.values[:, ::2] + x_p.values[:, 1::2]) + (
            c.values[:, ::2] + c.values[:, 1::2]
        )
        mask = x_p.mask[:, ::2] & x_p.mask[:, 1::2]
        if mask_c:
          # Union with c.mask so any valid mask in padded c steps fails.
          mask = mask | (c.mask[:, ::2] & c.mask[:, 1::2])
          return backend_sl.Sequence(vals, mask).mask_invalid()
        return backend_sl.Sequence(vals, mask)

      def layer(self, x, *, training, constants=None):
        del training
        return self._apply(x, constants=constants, mask_c=True)

      def step(self, x, state, *, training, constants=None):
        del training
        return self._apply(x, constants=constants, mask_c=mask_in_step), state

    return Block2StreamConstLayer()

  def test_verify_contract_pad_constants_ratio(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl

    def make_ratio2_layer(
        *, mask_constant: bool, check_exact_2x_len: bool = True
    ) -> Any:
      class Ratio2ConstantLayer(
          backend_sl.PreservesType, backend_sl.StatelessPointwise
      ):
        """5-tap `(-2, 2)` layer requiring `constants['c']` of length `2 * T`."""

        @property
        def supports_step(self) -> bool:
          return False

        @property
        def receptive_field_per_step(
            self,
        ) -> dict[int, types_spec.ReceptiveField]:
          return {0: (-2, 2)}

        def layer(self, x, *, training, constants=None):
          del training
          assert constants is not None
          c = constants['c']
          if check_exact_2x_len and c.shape[1] != 2 * x.shape[1]:
            raise ValueError(
                f'Expected {2 * x.shape[1]} constant frames, got {c.shape[1]}.'
            )
          c_used = c.mask_invalid() if mask_constant else c
          c_sum = c_used.values.sum(axis=1, keepdims=True)
          x_m = x.mask_invalid()
          pad2 = xp.zeros(
              (x_m.shape[0], 2, *x_m.channel_shape), dtype=x_m.dtype
          )
          padded = xp.concatenate([pad2, x_m.values, pad2], axis=1)
          five_tap = (
              padded[:, 0:-4]
              + padded[:, 1:-3]
              + padded[:, 2:-2]
              + padded[:, 3:-1]
              + padded[:, 4:]
          )
          return backend_sl.Sequence(five_tap + c_sum, x.mask).mask_invalid()

      return Ratio2ConstantLayer()

    # T=3 < required_len=10 for RF (-2, 2), so _prep_input_for_receptive_field
    # pads x by 7 frames (to 10) and constants['c'] by 7 * 2 = 14 frames (to
    # 20), while preserving non-Sequence entries in constants.
    x = self.random_sequence(2, 3, 2, low_length=1)
    c_2x = self.random_sequence(2, 6, 2, low_length=2)
    tag = xp.array([1, 2], dtype=xp.int32)
    ratio_constants: types_spec.Constants = {'c': c_2x, 'tag': tag}
    valid_ratio_layer = self.init_layer(
        make_ratio2_layer(mask_constant=True), x, bind_only=True
    )
    self.verify_contract(
        valid_ratio_layer,
        x,
        training=False,
        constants=ratio_constants,
        pad_constants=True,
        pad_constants_ratio=2,
    )
    # Without pad_constants=True, _prep_input_for_receptive_field leaves
    # constants['c'] at 6 frames when x is padded to 10 frames.
    with self.assertRaisesRegex(
        ValueError, 'Expected 20 constant frames, got 6'
    ):
      self.verify_contract(
          valid_ratio_layer,
          x,
          training=False,
          constants=ratio_constants,
          pad_constants=False,
          test_padding_invariance=False,
      )
    # Wrong ratio (1 instead of 2) pads c by 4 instead of 8 frames (10 != 14).
    with self.assertRaisesRegex(ValueError, 'Expected 14 constant frames'):
      self.verify_contract(
          valid_ratio_layer,
          x,
          training=False,
          constants=ratio_constants,
          pad_constants=True,
          pad_constants_ratio=1,
      )
    leaky_ratio_layer = self.init_layer(
        make_ratio2_layer(mask_constant=False, check_exact_2x_len=False),
        x,
        bind_only=True,
    )
    self.verify_contract(
        leaky_ratio_layer,
        x,
        training=False,
        constants=ratio_constants,
        pad_constants=False,
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(
          leaky_ratio_layer,
          x,
          training=False,
          constants=ratio_constants,
          pad_constants=True,
          pad_constants_ratio=2,
      )

  def test_verify_contract_stream_constants(self) -> None:
    xp = self.xp
    x4 = self.sl.Sequence(
        xp.array(np.arange(16, dtype=np.float32).reshape(2, 4, 2)),
        xp.array([[True, True, True, True], [True, True, True, True]]),
    ).mask_invalid()
    c4 = self.sl.Sequence(
        xp.array(np.ones((2, 4, 2), dtype=np.float32)),
        xp.array([[True, True, True, True], [True, True, False, False]]),
    ).mask_invalid()
    tag = xp.array([1, 2], dtype=xp.int32)
    consts: types_spec.Constants = {'c': c4, 'tag': tag}
    stream_list: list[types_spec.Constants] = [
        {'c': c4[:, 0:2], 'tag': tag},
        {'c': c4[:, 2:4], 'tag': tag},
    ]
    valid_stream = self.init_layer(
        self.make_block2_stream_const_layer(), x4, bind_only=True
    )
    self.verify_contract(
        valid_stream,
        x4,
        training=False,
        constants=consts,
        stream_constants=True,
        pad_constants=True,
    )
    self.verify_contract(
        valid_stream,
        x4,
        training=False,
        constants=consts,
        stream_constants=True,
        stream_constants_list=stream_list,
        pad_constants=True,
        test_2x_step=False,
    )
    leaky_stream = self.init_layer(
        self.make_block2_stream_const_layer(mask_in_step=False),
        x4,
        bind_only=True,
    )
    self.verify_contract(
        leaky_stream,
        x4,
        training=False,
        constants=consts,
        stream_constants=True,
        test_padding_invariance=False,
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(
          leaky_stream,
          x4,
          training=False,
          constants=consts,
          stream_constants=True,
          pad_constants=True,
      )

  def test_verify_contract_training_forwarding(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl

    def make_training_layer(*, forward_training_in_step: bool) -> Any:
      class TrainingDependentLayer(
          backend_sl.PreservesType,
          backend_sl.PreservesShape,
          backend_sl.SequenceLayer,
      ):
        """Scales by `3.0` when `training=True` and `1.0` otherwise."""

        @property
        def receptive_field_per_step(
            self,
        ) -> dict[int, types_spec.ReceptiveField]:
          return {0: (0, 0)}

        def get_initial_state(
            self, batch_size, input_spec, *, training, constants=None
        ):
          del constants
          scale = 3.0 if (training and forward_training_in_step) else 1.0
          ones = xp.array(
              np.ones((batch_size, 1, *input_spec.shape)),
              dtype=input_spec.dtype,
          )
          return scale * ones

        def layer(self, x, *, training, constants=None):
          del constants
          scale = 3.0 if training else 1.0
          return x.apply_values_masked(lambda v: scale * v)

        def step(self, x, state, *, training, constants=None):
          del constants
          step_scale = 3.0 if (training and forward_training_in_step) else 1.0
          y = backend_sl.Sequence(
              0.5 * step_scale * x.values + 0.5 * state * x.values, x.mask
          ).mask_invalid()
          return y, state

      return TrainingDependentLayer()

    x = self.random_sequence(2, 4, 3, low_length=1)
    valid = self.init_layer(
        make_training_layer(forward_training_in_step=True), x, bind_only=True
    )
    self.verify_contract(valid, x, training=False)
    self.verify_contract(valid, x, training=True)

    broken = self.init_layer(
        make_training_layer(forward_training_in_step=False), x, bind_only=True
    )
    self.verify_contract(broken, x, training=False)
    with self.assertRaises(AssertionError):
      self.verify_contract(broken, x, training=True)

  def test_verify_contract_integer_and_bool_dtypes(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl

    class ParameterlessCastToFloatLayer(backend_sl.StatelessPointwise):
      """Parameterless layer mapping integer/boolean sequences to `float32`."""

      def get_output_dtype(self, input_dtype, *, constants=None):
        del input_dtype, constants
        return xp.float32

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x.astype(xp.float32).mask_invalid()

    x_int = self.random_sequence(
        2, 4, 3, dtype=xp.int32, low=1, high=4, low_length=1
    )
    x_bool = self.sl.Sequence(
        xp.array([
            [[True, False, True], [False, True, True]],
            [[True, True, False], [False, False, True]],
        ]),
        xp.array([[True, True], [True, False]]),
    ).mask_invalid()

    dummy = self.get_dummy_layer(mismatch=False)
    cast_layer = self.init_layer(
        ParameterlessCastToFloatLayer(), x_int, bind_only=True
    )
    for seq in (x_int, x_bool):
      with self.assertRaisesRegex(
          NotImplementedError, 'non-float/complex input/output types'
      ):
        self.verify_contract(dummy, seq, training=False)
      self.verify_contract(
          dummy, seq, training=False, test_receptive_field=False
      )
      self.verify_contract(
          cast_layer,
          seq,
          training=False,
          test_gradients=True,
          test_receptive_field=False,
      )
      valid_param_layer = self.make_param_grad_mismatch_layer(
          seq, grad_scale_in_step=1.0, cast_input_to_float32=True
      )
      self.verify_contract(
          valid_param_layer,
          seq,
          training=False,
          test_gradients=True,
          test_receptive_field=False,
      )

    broken_param_layer = self.make_param_grad_mismatch_layer(
        x_int, grad_scale_in_step=0.0, cast_input_to_float32=True
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(
          broken_param_layer,
          x_int,
          training=False,
          test_gradients=True,
          test_receptive_field=False,
      )

  def test_verify_contract_2x_step(self) -> None:
    backend_sl: Any = self.sl

    class Broken2xStepLayer(
        backend_sl.PreservesType,
        backend_sl.PreservesShape,
        backend_sl.Stateless,
    ):
      """Block-size 2 layer whose `step()` fails when given `2 * block_size`."""

      @property
      def block_size(self) -> int:
        return 2

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x.apply_values_masked(lambda v: 2.0 * v)

      @backend_sl.check_step
      def step(self, x, state, *, training, constants=None):
        del training, constants
        scale = 2.0 if x.shape[1] == self.block_size else 1.0
        return x.apply_values_masked(lambda v: scale * v), state

    x = self.random_sequence(2, 5, 3, low_length=1)
    broken = self.init_layer(Broken2xStepLayer(), x, bind_only=True)
    with self.assertRaises(AssertionError):
      self.verify_contract(broken, x, training=False)
    self.verify_contract(broken, x, training=False, test_2x_step=False)

  def test_verify_contract_batching(self) -> None:
    backend_sl: Any = self.sl

    class BatchMixingLayer(
        backend_sl.PreservesType,
        backend_sl.PreservesShape,
        backend_sl.Stateless,
    ):
      """Centers activations across the batch axis instead of channels."""

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x.apply_values(lambda v: v - v.mean(axis=0, keepdims=True))

    x = self.sl.Sequence.from_values(
        self.xp.array(np.arange(24, dtype=np.float32).reshape(2, 4, 3))
    )
    broken = self.init_layer(BatchMixingLayer(), x, bind_only=True)
    with self.assertRaises(AssertionError):
      self.verify_contract(broken, x, training=False)
    self.verify_contract(broken, x, training=False, test_batching=False)

  def test_verify_contract_step_only_batch_mixing(self) -> None:
    backend_sl: Any = self.sl
    stop_grad = self.stop_gradient

    class StepOnlyBatchMixingLayer(
        backend_sl.PreservesType,
        backend_sl.PreservesShape,
        backend_sl.Stateless,
    ):
      """Batch-independent in `layer()`, but mixes batch rows in `step()`."""

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x.mask_invalid()

      def step(self, x, state, *, training, constants=None):
        del training, constants
        batch_mean = stop_grad(x.values.mean(axis=0, keepdims=True))
        return (
            backend_sl.Sequence(x.values + batch_mean, x.mask).mask_invalid(),
            state,
        )

    # Zero-mean across batch so step(x) == layer(x) on unpadded batch, isolating
    # the step-mode garbage-padded batching check.
    row = np.arange(1, 13, dtype=np.float32).reshape(1, 4, 3)
    x = self.sl.Sequence.from_values(
        self.xp.array(np.concatenate([row, -row], axis=0))
    )
    layer = self.init_layer(StepOnlyBatchMixingLayer(), x, bind_only=True)
    self.verify_contract(layer, x, training=False, test_batching=False)
    with self.assertRaises(AssertionError):
      self.verify_contract(layer, x, training=False)

  def test_verify_contract_receptive_field(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl
    x_short = self.random_sequence(2, 1, 3, low_length=1)
    x = self.random_sequence(2, 4, 3, low_length=1)

    def _causal_two_tap_step(vals, state):
      buf = xp.concatenate([state, vals], axis=1)
      return vals + 0.5 * buf[:, :-1], buf[:, -1:]

    def make_causal_two_tap(rf: types_spec.ReceptiveField) -> Any:
      return self.init_layer(
          _make_stateful_rf_layer(backend_sl, xp, _causal_two_tap_step, rf),
          x_short,
          bind_only=True,
      )

    def _delayed_causal_step(vals, state):
      outputs = []
      cur = state
      for t in range(vals.shape[1]):
        outputs.append(cur)
        cur = 0.5 * cur + vals[:, t : t + 1]
      y_vals = (
          xp.concatenate(outputs, axis=1)
          if outputs
          else xp.zeros(vals.shape, dtype=vals.dtype)
      )
      return y_vals, cur

    def make_delayed_causal(rf: types_spec.ReceptiveField) -> Any:
      return self.init_layer(
          _make_stateful_rf_layer(backend_sl, xp, _delayed_causal_step, rf),
          x_short,
          bind_only=True,
      )

    def make_delayed_anti_causal(declared_rf: types_spec.ReceptiveField) -> Any:
      class DelayedAntiCausalIIRLayer(
          backend_sl.PreservesType, backend_sl.StatelessPointwise
      ):
        """Computes strictly future recurrence `y_t = 0.5 * y_{t+1} + x_{t+1}`."""

        @property
        def supports_step(self) -> bool:
          return False

        @property
        def receptive_field_per_step(
            self,
        ) -> dict[int, types_spec.ReceptiveField]:
          return {0: declared_rf}

        def layer(self, x_in, *, training, constants=None):
          del training, constants
          x_m = x_in.mask_invalid()
          outputs = []
          cur = xp.zeros((x_m.shape[0], 1, *x_m.channel_shape), dtype=x_m.dtype)
          for t in range(x_m.shape[1] - 1, -1, -1):
            outputs.append(cur)
            cur = 0.5 * cur + x_m.values[:, t : t + 1]
          outputs.reverse()
          y_vals = (
              xp.concatenate(outputs, axis=1)
              if outputs
              else xp.zeros(x_m.values.shape, dtype=x_m.dtype)
          )
          return backend_sl.Sequence(y_vals, x_in.mask).mask_invalid()

      return self.init_layer(
          DelayedAntiCausalIIRLayer(), x_short, bind_only=True
      )

    def _upsample_2x_step(vals, state):
      buf = xp.concatenate([state, vals], axis=1)
      even = vals + 0.5 * buf[:, :-1]
      out = xp.concatenate([even[:, :, None], vals[:, :, None]], axis=2)
      return (
          out.reshape((vals.shape[0], 2 * vals.shape[1], *vals.shape[2:])),
          buf[:, -1:],
      )

    def make_upsample_2x(step0_rf: types_spec.ReceptiveField) -> Any:
      return self.init_layer(
          _make_stateful_rf_layer(
              backend_sl,
              xp,
              _upsample_2x_step,
              {0: step0_rf, 1: (0, 0)},
              output_ratio=fractions.Fraction(2, 1),
          ),
          x_short,
          bind_only=True,
      )

    def make_zero_output(declared_rf: types_spec.ReceptiveField) -> Any:
      class ZeroOutputLayer(
          backend_sl.PreservesType,
          backend_sl.PreservesShape,
          backend_sl.Stateless,
      ):
        """Outputs masked zeros independent of `x`."""

        @property
        def receptive_field_per_step(
            self,
        ) -> dict[int, types_spec.ReceptiveField]:
          return {0: declared_rf}

        def layer(self, x_in, *, training, constants=None):
          del training, constants
          return backend_sl.Sequence(
              xp.zeros(x_in.values.shape, dtype=x_in.dtype), x_in.mask
          ).mask_invalid()

      return self.init_layer(ZeroOutputLayer(), x, bind_only=True)

    # Each entry: (factory, seq, declared_rf, relaxed, error_regex | None).
    cases: list[
        tuple[
            Callable[..., Any], Any, types_spec.ReceptiveField, bool, str | None
        ]
    ] = [
        # T=1 (< required_len=4 for RF (-1, 0)) exercises RF input prepending.
        (make_causal_two_tap, x_short, (-1, 0), False, None),
        (make_causal_two_tap, x_short, (0, 0), False, r''),
        (make_causal_two_tap, x_short, (0, 0), True, r''),
        (make_causal_two_tap, x_short, (-2, 1), False, r''),
        (make_causal_two_tap, x_short, (-2, 1), True, None),
        # Half-infinite receptive fields.
        (make_causal_two_tap, x_short, (-np.inf, 0), False, None),
        (make_causal_two_tap, x_short, (-np.inf, -1), False, r'-1 != 0'),
        (
            make_causal_two_tap,
            x_short,
            (-np.inf, -1),
            True,
            r'-1 not greater than or equal to 0',
        ),
        (make_causal_two_tap, x_short, (-np.inf, 1), False, r'1 != 0'),
        (make_causal_two_tap, x_short, (-np.inf, 1), True, None),
        (make_causal_two_tap, x_short, (-1, np.inf), False, None),
        (make_causal_two_tap, x_short, (0, np.inf), False, r'0 != -1'),
        (make_causal_two_tap, x_short, (1, np.inf), False, r'1 != -1'),
        (
            make_causal_two_tap,
            x_short,
            (1, np.inf),
            True,
            r'1 not less than or equal to -1',
        ),
        (make_causal_two_tap, x_short, (-2, np.inf), False, r'-2 != -1'),
        (make_causal_two_tap, x_short, (-2, np.inf), True, None),
        # Delayed half-infinite causal (-inf, -1) and anti-causal (1, inf).
        (make_delayed_causal, x_short, (-np.inf, -1), False, None),
        (make_delayed_causal, x_short, (-np.inf, -2), False, r'-2 != -1'),
        (make_delayed_causal, x_short, (-np.inf, 0), False, r'0 != -1'),
        (make_delayed_causal, x_short, (-np.inf, 0), True, None),
        (make_delayed_anti_causal, x_short, (1, np.inf), False, None),
        (make_delayed_anti_causal, x_short, (2, np.inf), False, r'2 != 1'),
        (make_delayed_anti_causal, x_short, (0, np.inf), False, r'0 != 1'),
        (make_delayed_anti_causal, x_short, (0, np.inf), True, None),
        # Upsampling layer with output_ratio.numerator != 1.
        (make_upsample_2x, x_short, (-1, 0), False, None),
        (make_upsample_2x, x_short, (0, 0), False, r'\(0, 0\) != \(-1, 0\)'),
        # Zero-dependency layer (`receptive_field=None`).
        (make_zero_output, x, None, False, None),
        (make_zero_output, x, (0, 0), False, r''),
    ]
    for factory, seq, rf, relaxed, err_regex in cases:
      with self.subTest(factory=factory.__name__, rf=rf, relaxed=relaxed):
        layer = factory(rf)
        if err_regex is None:
          self.verify_contract(
              layer,
              seq,
              training=False,
              test_receptive_field_relaxed=relaxed,
          )
        else:
          with self.assertRaisesRegex(AssertionError, err_regex):
            self.verify_contract(
                layer,
                seq,
                training=False,
                test_receptive_field_relaxed=relaxed,
            )

    self.verify_contract(
        make_causal_two_tap((0, 0)),
        x_short,
        training=False,
        test_receptive_field=False,
    )
    with self.assertLogs(level='WARNING') as logs:
      self.verify_contract(
          make_causal_two_tap((-np.inf, np.inf)),
          x_short,
          training=False,
      )
    self.assertIn('infinite receptive field', '\n'.join(logs.output))

  def test_gradient_receptive_field_complex_dtypes(self) -> None:
    xp = self.xp
    backend_sl: Any = self.sl
    x_real = self.random_sequence(2, 5, 3, dtype=xp.float32, low_length=2)
    x_complex = self.random_sequence(2, 1, 3, dtype=xp.complex64, low_length=1)

    def _real_to_complex_step(vals, state):
      buf = xp.concatenate([state, vals], axis=1)
      return vals + 1j * buf[:, :-1], buf[:, -1:]

    def make_real_to_complex(rf: types_spec.ReceptiveField) -> Any:
      return self.init_layer(
          _make_stateful_rf_layer(
              backend_sl,
              xp,
              _real_to_complex_step,
              rf,
              out_dtype=xp.complex64,
          ),
          x_real,
          bind_only=True,
      )

    def _complex_to_real_step(vals, state):
      buf = xp.concatenate([state, vals.imag], axis=1)
      return vals.real + buf[:, :-1], buf[:, -1:]

    def make_complex_to_real(rf: types_spec.ReceptiveField) -> Any:
      return self.init_layer(
          _make_stateful_rf_layer(
              backend_sl,
              xp,
              _complex_to_real_step,
              rf,
              out_dtype=xp.float32,
              state_dtype=xp.float32,
          ),
          x_complex,
          bind_only=True,
      )

    for seq in (x_real, x_complex):
      self.verify_contract(make_real_to_complex((-1, 0)), seq, training=False)
      with self.assertRaises(AssertionError):
        self.verify_contract(make_real_to_complex((0, 0)), seq, training=False)

    self.verify_contract(
        make_complex_to_real((-1, 0)), x_complex, training=False
    )
    with self.assertRaisesRegex(AssertionError, r'\(0, 0\) != \(-1, 0\)'):
      self.verify_contract(
          make_complex_to_real((0, 0)), x_complex, training=False
      )

  def test_verify_contract_gradients(self) -> None:
    backend_sl: Any = self.sl
    stop_grad = self.stop_gradient

    class BrokenStepInputGradLayer(
        backend_sl.PreservesType,
        backend_sl.PreservesShape,
        backend_sl.Stateless,
    ):
      """Matches `layer()` in forward values, but detaches half the `step()` grad."""

      def layer(self, x, *, training, constants=None):
        del training, constants
        return x.apply_values_masked(lambda v: 2.0 * v)

      def step(self, x, state, *, training, constants=None):
        del training, constants
        return x.apply_values_masked(lambda v: stop_grad(v) + v), state

    x = self.sl.Sequence(
        self.xp.array(np.ones((2, 4, 3), dtype=np.float32)),
        self.xp.array([[True, True, True, False], [True, True, False, False]]),
    ).mask_invalid()

    broken_x = self.init_layer(BrokenStepInputGradLayer(), x, bind_only=True)
    with self.assertRaises(AssertionError):
      self.verify_contract(broken_x, x, training=False)
    self.verify_contract(broken_x, x, training=False, test_gradients=False)

    broken_param = self.make_param_grad_mismatch_layer(
        x, grad_scale_in_step=0.0
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(broken_param, x, training=False)
    self.verify_contract(broken_param, x, training=False, test_gradients=False)

    # Small parameter-gradient discrepancy passes only under relaxed grad_atol.
    slight_param = self.make_param_grad_mismatch_layer(
        x, grad_scale_in_step=0.999
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(
          slight_param, x, training=False, grad_atol=1e-5, grad_rtol=1e-5
      )
    self.verify_contract(
        slight_param, x, training=False, grad_atol=1e-1, grad_rtol=1e-1
    )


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


class Shear2dTest(test_utils_spec.SequenceLayerTest):
  """Abstract tests for `_shear_2d`."""

  @parameterized.named_parameters(
      dict(
          testcase_name='basic_3x3',
          input_array=np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
          expected_output=np.array([
              [0, 0, 1, 2, 3],
              [0, 4, 5, 6, 0],
              [7, 8, 9, 0, 0],
          ]),
      ),
      dict(
          testcase_name='rect_more_rows',
          input_array=np.array([[1, 2], [3, 4], [5, 6]]),
          expected_output=np.array([[0, 0, 1, 2], [0, 3, 4, 0], [5, 6, 0, 0]]),
      ),
      dict(
          testcase_name='rect_more_cols',
          input_array=np.array([[1, 2, 3, 4], [5, 6, 7, 8]]),
          expected_output=np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 0]]),
      ),
      dict(
          testcase_name='single_row',
          input_array=np.array([[1, 2, 3]]),
          expected_output=np.array([[1, 2, 3]]),
      ),
      dict(
          testcase_name='single_col',
          input_array=np.array([[1], [2], [3]]),
          expected_output=np.array([[0, 0, 1], [0, 2, 0], [3, 0, 0]]),
      ),
      dict(
          testcase_name='with_zeros',
          input_array=np.array([[0, 1], [0, 0]]),
          expected_output=np.array([[0, 0, 1], [0, 0, 0]]),
      ),
      dict(
          testcase_name='empty_rows',
          input_array=np.zeros((0, 3), dtype=np.int32),
          expected_output=np.zeros((0, 2), dtype=np.int32),
      ),
      dict(
          testcase_name='empty_cols',
          input_array=np.zeros((3, 0), dtype=np.int32),
          expected_output=np.zeros((3, 2), dtype=np.int32),
      ),
  )
  def test_shear_2d(
      self, input_array: np.ndarray, expected_output: np.ndarray
  ) -> None:
    output = test_utils_spec._shear_2d(input_array)  # pylint: disable=protected-access
    self.assertAllEqual(output, expected_output)
