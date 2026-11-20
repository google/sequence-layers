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
# pylint: disable=abstract-method
"""Generic tests for Sequence types."""

import ast
import dataclasses
import fractions
import inspect
import textwrap
from typing import Any, NamedTuple, cast, override
import unittest.mock

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import types as types_spec

SequenceLayerTest = test_utils_spec.SequenceLayerTest


def _calls_super_post_init_first(post_init_fn: Any) -> bool:
  """Returns whether `post_init_fn` starts with `super().__post_init__()`.

  A leading docstring is skipped. The check inspects the AST, so a call that
  appears only in a comment does not count.

  Args:
    post_init_fn: The `__post_init__` function to inspect.
  """
  source = textwrap.dedent(inspect.getsource(post_init_fn))
  tree = ast.parse(source)
  if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
    return False
  body = tree.body[0].body
  if (
      body
      and isinstance(body[0], ast.Expr)
      and isinstance(body[0].value, ast.Constant)
      and isinstance(body[0].value.value, str)
  ):
    body = body[1:]
  if not body or not isinstance(body[0], ast.Expr):
    return False
  call = body[0].value
  return (
      isinstance(call, ast.Call)
      and not call.args
      and not call.keywords
      and isinstance(call.func, ast.Attribute)
      and call.func.attr == '__post_init__'
      and isinstance(call.func.value, ast.Call)
      and isinstance(call.func.value.func, ast.Name)
      and call.func.value.func.id == 'super'
  )


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for ModuleSpec behaviors."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec):
    return {backend_sl: specs.ModuleSpec}

  def test_backend_specific_types_are_subclasses(self) -> None:
    pairs = self.module_spec_pairs(self.sl)
    for mod, protocol in pairs.items():
      if protocol is specs.ModuleSpec:
        self.assertTrue(issubclass(mod.Sequence, types_spec.Sequence))
        self.assertTrue(
            issubclass(mod.MaskedSequence, types_spec.MaskedSequence)
        )
        self.assertTrue(issubclass(mod.SequenceLayer, types_spec.SequenceLayer))
        self.assertTrue(
            issubclass(mod.SequenceLayerConfig, types_spec.SequenceLayerConfig)
        )
        self.assertTrue(issubclass(mod.Steppable, types_spec.Steppable))


class DummyChannelSpec(NamedTuple):
  """Dummy channel spec for testing."""

  shape: types_spec.Shape
  dtype: types_spec.DType


class DefaultTestLayer(types_spec.SequenceLayer):
  """A default test layer for testing."""

  @property
  @override
  def name(self) -> str | None:
    return None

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
  def supports_step(self) -> bool:
    return True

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
  def receptive_field(self) -> types_spec.ReceptiveField:
    return (0, 0)

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types_spec.ReceptiveField]:
    return {0: self.receptive_field}

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return input_latency

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    return output_latency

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
  def layer_with_emits(
      self,
      x: types_spec.Sequence,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[types_spec.Sequence, types_spec.Emits]:
    return self.layer(x, training=training, constants=constants), (
        'test_emits',
    )

  @override
  def step(
      self,
      x: types_spec.Sequence,
      state: types_spec.State,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[types_spec.Sequence, types_spec.State]:
    return x, ('new_test_state',)

  @override
  def step_with_emits(
      self,
      x: types_spec.Sequence,
      state: types_spec.State,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> tuple[types_spec.Sequence, types_spec.State, types_spec.Emits]:
    return *self.step(x, state, training=training, constants=constants), (
        'test_emits',
    )

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types_spec.ChannelSpec,
      *,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.State:
    return ('test_state',)

  @override
  def get_output_shape(
      self,
      input_shape: types_spec.ShapeLike,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Shape:
    return tuple(input_shape) + (1,)

  @override
  def get_output_shape_for_sequence(
      self,
      x: types_spec.Sequence,
      *,
      constants: types_spec.Constants | None = None,
  ) -> types_spec.Shape:
    return self.get_output_shape(x.channel_shape, constants=constants)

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
    return DummyChannelSpec(shape, dtype)


class SequenceTest(SequenceLayerTest):
  """Abstract tests for the Sequence class."""

  @parameterized.named_parameters(
      ('mask_value=None', 0.0, None),
      ('mask_value=0.0', 0.0, 0.0),
      ('mask_value=-1.0', -1.0, -1.0),
  )
  def test_mask_invalid(
      self, mask_value: float, expected_mask_value: float | None
  ) -> None:
    values = self.xp.array([
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0],
    ])
    mask = self.xp.array(
        [[True, True, False, False], [False, False, False, True]]
    )

    # Pass mask_value only if it is not None (to test default None behavior vs
    # explicit value)
    if expected_mask_value is None:
      output = self.sl.Sequence(values, mask).mask_invalid()
      fill_value = 0.0
    else:
      output = self.sl.Sequence(values, mask).mask_invalid(mask_value)
      fill_value = mask_value

    expected_values = self.xp.array([
        [1.0, 2.0, fill_value, fill_value],
        [fill_value, fill_value, fill_value, 40.0],
    ])
    self.assertAllEqual(output.values, expected_values)
    self.assertAllEqual(output.mask, mask)

  def test_pad_time(self) -> None:
    values = self.xp.array([
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0],
    ])
    mask = self.xp.array(
        [[True, True, False, False], [False, False, False, True]]
    )

    x = self.sl.Sequence(values, mask).mask_invalid()

    y = x.pad_time(0, 0, valid=False)
    self.assertAllEqual(y.values, x.values)
    self.assertAllEqual(y.mask, x.mask)

    y = x.pad_time(1, 0, valid=False)

    x_left1 = self.sl.Sequence(
        self.xp.array([
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0.0, 10.0, 20.0, 30.0, 40.0],
        ]),
        self.xp.array([
            [False, True, True, False, False],
            [False, False, False, False, True],
        ]),
    ).mask_invalid()
    self.assertAllEqual(y.values, x_left1.values)
    self.assertAllEqual(y.mask, x_left1.mask)

  def test_pad_time_masked_sequence_downgrade_and_dtype(self) -> None:
    values = self.xp.array([[1.0, 2.0], [3.0, 4.0]])
    mask = self.xp.array([[True, False], [False, True]])
    x_masked = self.sl.Sequence(values, mask).mask_invalid()
    self.assertIsInstance(x_masked, self.sl.MaskedSequence)

    for pad_value in (1.0, float('nan')):
      with self.subTest(pad_value=pad_value):
        y = x_masked.pad_time(1, 1, valid=False, pad_value=pad_value)
        self.assertIs(type(y), self.sl.Sequence)
        self.assertNotIsInstance(y, self.sl.MaskedSequence)

    self.assertIsInstance(
        x_masked.pad_time(1, 1, valid=False),
        self.sl.MaskedSequence,
    )
    self.assertIsInstance(
        x_masked.pad_time(1, 1, valid=False, pad_value=0.0),
        self.sl.MaskedSequence,
    )
    self.assertIsInstance(
        x_masked.pad_time(1, 1, valid=True, pad_value=5.0),
        self.sl.MaskedSequence,
    )

    x_int = self.sl.Sequence(
        self.xp.array(np.array([[1, 2], [3, 4]], dtype=np.int32)),
        self.xp.array(np.array([[True, True], [True, False]], dtype=bool)),
    )
    y_int = x_int.pad_time(1, 2, valid=False)
    self.assertEqual(y_int.dtype, self.xp.int32)
    self.assertAllEqual(
        y_int.values,
        np.array([[0, 1, 2, 0, 0], [0, 3, 4, 0, 0]], dtype=np.int32),
    )
    y_int_arr = x_int.pad_time(1, 2, valid=False, pad_value=self.xp.array(0.0))
    self.assertEqual(y_int_arr.dtype, self.xp.int32)
    self.assertAllEqual(
        y_int_arr.values,
        np.array([[0, 1, 2, 0, 0], [0, 3, 4, 0, 0]], dtype=np.int32),
    )
    self.assertAllEqual(
        y_int.mask,
        np.array(
            [
                [False, True, True, False, False],
                [False, True, False, False, False],
            ],
            dtype=bool,
        ),
    )

  def _create_test_sequence(
      self, shape: types_spec.Shape
  ) -> types_spec.Sequence[types_spec.Array, types_spec.Array]:
    """Creates a test sequence with specific shape."""
    size = 1
    for d in shape:
      size *= d
    values_np = np.arange(size, dtype=np.float32).reshape(shape)
    mask_np = np.ones(shape[:2], dtype=bool)
    if shape[0] > 0 and shape[1] > 1:
      mask_np[0, 1] = False

    values = self.xp.array(values_np)
    mask = self.xp.array(mask_np)
    return self.sl.Sequence(values, mask)

  def test_slice(self) -> None:
    x = self._create_test_sequence((3, 5, 9))

    self.assertSequencesEqual(
        x[:, 1:], self.sl.Sequence(x.values[:, 1:], x.mask[:, 1:])
    )
    self.assertSequencesEqual(
        x[:, ::2], self.sl.Sequence(x.values[:, ::2], x.mask[:, ::2])
    )
    self.assertSequencesEqual(
        x[::2, ::3],
        self.sl.Sequence(x.values[::2, ::3], x.mask[::2, ::3]),
    )

  def test_slice_can_slice_channel_dimensions(self) -> None:
    x = self._create_test_sequence((3, 5, 9, 4))

    self.assertSequencesEqual(
        x[:, 1:, :], self.sl.Sequence(x.values[:, 1:], x.mask[:, 1:])
    )
    self.assertSequencesEqual(
        x[:, ::2, :3],
        self.sl.Sequence(x.values[:, ::2, :3], x.mask[:, ::2]),
    )

  def test_getitem_rejects_batch_or_time_indexing(self) -> None:
    x = self._create_test_sequence((2, 3, 4))
    for bad_index in (
        (0,),
        (slice(None), 0),
        (0, slice(None)),
        (...,),
        (..., 0),
    ):
      with self.subTest(bad_index=bad_index):
        with self.assertRaises(ValueError):
          _ = x[bad_index]
    with self.assertRaises((TypeError, ValueError)):
      _ = cast(Any, x)[0]

    y = x[:, :, 0]
    self.assertEqual(y.shape, (2, 3))
    self.assertEqual(y.mask.shape, (2, 3))
    self.assertAllEqual(y.values, x.values[:, :, 0])
    self.assertAllEqual(y.mask, x.mask)

  def test_apply_values(self) -> None:
    values = self.xp.array([
        [-1.0, 2.0, 3.0, 4.0],
        [10.0, -20.0, 30.0, 40.0],
    ])
    mask = self.xp.array(
        [[True, True, False, False], [False, True, False, True]]
    )

    x = self.sl.Sequence(values, mask)
    masked = x.mask_invalid()

    # Simple abs function
    fn = abs

    y = x.apply_values(fn)
    self.assertAllEqual(y.values, fn(x.values))
    self.assertAllEqual(y.mask, x.mask)

    y = masked.apply_values(fn)
    self.assertAllEqual(y.values, fn(masked.values))
    self.assertAllEqual(y.mask, x.mask)

    y = masked.apply_values_masked(fn)
    self.assertAllEqual(y.values, fn(masked.values))
    self.assertAllEqual(y.mask, x.mask)

  def test_apply_values_args(self) -> None:
    values = self.xp.array([
        [-1.0, 2.0, 3.0, 4.0],
        [10.0, -20.0, 30.0, 40.0],
    ])
    mask = self.xp.array(
        [[True, True, False, False], [False, True, False, True]]
    )
    x = self.sl.Sequence(values, mask)

    target_shape = (2, 4, 1)
    y = x.apply_values(lambda v, s: v.reshape(s), target_shape)
    self.assertAllEqual(y.values.shape, target_shape)
    self.assertAllEqual(y.mask.shape, (2, 4))

  def test_from_values(self) -> None:
    values_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    values = self.xp.array(values_np)
    x = self.sl.Sequence.from_values(values)
    self.assertAllEqual(x.values, values)
    self.assertAllEqual(
        x.mask, self.xp.array(np.ones(values.shape[:2], dtype=bool))
    )

  @parameterized.named_parameters(
      *test_utils_spec.standard_dtype_configs(input=True, named=True),
      {'testcase_name': 'i-fp16', 'input_dtype': lambda xp: xp.float16},
      {'testcase_name': 'i-int32', 'input_dtype': lambda xp: xp.int32},
  )
  def test_astype(self, input_dtype) -> None:
    values_np = np.array([[1.5, -2.25], [3.0, 4.0]], dtype=np.float32)
    mask_np = np.array([[True, False], [False, True]], dtype=bool)

    values = self.xp.array(values_np)
    mask = self.xp.array(mask_np)
    dtype = input_dtype(self.xp)

    x = self.sl.Sequence(values, mask)

    y = x.astype(dtype)

    self.assertAllEqual(y.mask, mask)
    self.assertEqual(y.dtype, dtype)
    self.assertAllEqual(y.values, values.astype(dtype))

  def test_mask_invalid_idempotent(self) -> None:
    values = self.xp.array([
        [1.0, 2.0, 3.0, 4.0],
        [10.0, 20.0, 30.0, 40.0],
    ])
    mask = self.xp.array(
        [[True, True, False, False], [False, False, False, True]]
    )

    x = self.sl.Sequence(values, mask)
    masked = x.mask_invalid()
    self.assertIsNot(masked, x)
    self.assertIsInstance(masked, self.sl.MaskedSequence)

    masked_again = masked.mask_invalid()
    self.assertIs(masked_again, masked)
    self.assertIsInstance(masked_again, self.sl.MaskedSequence)

    masked2 = x.mask_invalid()
    self.assertIsNot(masked2, masked)
    self.assertIsInstance(masked2, self.sl.MaskedSequence)

  def test_from_lengths(self) -> None:
    """Tests creating a sequence from lengths."""
    values = self.xp.array(
        np.arange(5 * 17 * 2).reshape((5, 17, 2)).astype(np.float32)
    )
    lengths_np = np.array([0, 5, 10, 17, 12], dtype=np.int32)
    mask_np = np.arange(17)[None, :] < lengths_np[:, None]
    mask = self.xp.array(mask_np)
    lengths = self.xp.array(lengths_np)

    x_expected = self.sl.Sequence(values, mask)
    x = self.sl.Sequence.from_lengths(x_expected.values, lengths)
    self.assertAllEqual(x.values, x_expected.values)
    self.assertAllEqual(x.mask, x_expected.mask)

    # Out of range lengths are clipped to 0 or max.
    x = self.sl.Sequence.from_lengths(
        x_expected.values, self.xp.array([-1, 5, 10, 17, 18])
    )
    self.assertAllEqual(x.lengths(), self.xp.array([0, 5, 10, 17, 17]))
    self.assertNotIsInstance(x, self.sl.MaskedSequence)

    # Return type is MaskedSequence if is_masked=True.
    x = self.sl.Sequence.from_lengths(
        x_expected.values, self.xp.array([-1, 5, 10, 17, 18]), is_masked=True
    )
    self.assertAllEqual(x.lengths(), self.xp.array([0, 5, 10, 17, 17]))
    self.assertIsInstance(x, self.sl.MaskedSequence)


class SteppableTest(SequenceLayerTest):
  """Abstract tests for Steppable layers."""

  def create_steppable(self) -> types_spec.Steppable:
    """Creates a basic Steppable instance."""
    backend_sl = self.sl
    backend_xp = self.xp

    class DefaultSteppable(DefaultTestLayer, backend_sl.Steppable):
      """Mock layer for testing."""

      @override
      def get_output_dtype(
          self,
          input_dtype: types_spec.DType,
          *,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.DType:
        del input_dtype, constants
        return backend_xp.bfloat16

      @override
      def layer_with_emits(self, *args, **kwargs):
        return backend_sl.Steppable.layer_with_emits(self, *args, **kwargs)

      @override
      def step_with_emits(self, *args, **kwargs):
        return backend_sl.Steppable.step_with_emits(self, *args, **kwargs)

    return DefaultSteppable()

  def test_steppable_defaults(self) -> None:
    layer = self.create_steppable()
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, fractions.Fraction(1))  # pylint: disable=abstract-class-instantiated
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, 0)
    self.assertEqual(layer.get_accumulated_input_latency(0), 0)
    self.assertEqual(layer.get_accumulated_output_latency(0), 0)

  def test_get_output_spec(self) -> None:
    layer = self.create_steppable()
    input_spec = DummyChannelSpec(shape=(2, 3), dtype=self.xp.float32)
    output_spec = layer.get_output_spec(input_spec)
    self.assertEqual(output_spec.shape, (2, 3, 1))
    self.assertEqual(output_spec.dtype, self.xp.bfloat16)

  def create_sequence(self) -> types_spec.Sequence:
    """Creates a test sequence."""
    return self.sl.Sequence(
        self.xp.zeros((2, 3, 5)), self.xp.zeros((2, 3), dtype=self.xp.bool_)
    )

  def test_steppable_with_emits_defaults_to_tuple_with_empty_emits(
      self,
  ) -> None:
    layer = self.create_steppable()
    seq = self.create_sequence()
    state_in = {'a': 'b'}
    state_out = {1: 2}

    with unittest.mock.patch.object(
        layer, 'layer', return_value=seq
    ) as mock_layer:
      out, emits = layer.layer_with_emits(seq, training=False, constants=None)
      self.assertEqual(out, seq)
      self.assertEqual(emits, ())
      mock_layer.assert_called_with(seq, training=False, constants=None)

    with unittest.mock.patch.object(
        layer, 'step', return_value=(seq, state_out)
    ) as mock_step:
      out, state, emits = layer.step_with_emits(
          seq, state_in, training=True, constants=None
      )
      self.assertEqual(out, seq)
      self.assertEqual(state, state_out)
      self.assertEqual(emits, ())
      mock_step.assert_called_with(seq, state_in, training=True, constants=None)

  def test_receptive_field_from_per_step(self) -> None:
    backend_sl = self.sl

    def make_steppable(
        rf_per_step: dict[int, types_spec.ReceptiveField] | None,
        *,
        implement_per_step: bool = True,
    ) -> types_spec.Steppable:
      class CustomSteppable(DefaultTestLayer, backend_sl.Steppable):
        """Mock Steppable delegating receptive_field to backend Steppable."""

        @property
        @override
        def receptive_field(self) -> types_spec.ReceptiveField:
          prop: Any = backend_sl.Steppable.receptive_field
          return prop.fget(self)

        @property
        @override
        def receptive_field_per_step(
            self,
        ) -> dict[int, types_spec.ReceptiveField]:
          if not implement_per_step:
            prop: Any = backend_sl.Steppable.receptive_field_per_step
            return prop.fget(self)
          assert rf_per_step is not None
          return rf_per_step

      return CustomSteppable()

    self.assertEqual(
        make_steppable({0: (0, 1), 1: (-2, 0), 2: None}).receptive_field,
        (-2, 1),
    )
    self.assertIsNone(make_steppable({0: None, 1: None}).receptive_field)

    invalid_cases: tuple[dict[int, types_spec.ReceptiveField], ...] = (
        {1: (0, 0)},
        {0: (2, 1)},
        {0: (0.5, 1)},
    )
    for invalid_rf_per_step in invalid_cases:
      with self.subTest(invalid_rf_per_step=invalid_rf_per_step):
        with self.assertRaises(ValueError):
          _ = make_steppable(invalid_rf_per_step).receptive_field

    unimplemented = make_steppable(None, implement_per_step=False)
    with self.assertRaises(NotImplementedError):
      _ = unimplemented.receptive_field_per_step
    with self.assertRaises(NotImplementedError):
      _ = unimplemented.receptive_field


class SequenceLayerConfigTest(SequenceLayerTest):
  """Abstract tests for SequenceLayerConfig behaviors.

  The mocks deliberately inherit `copy` from the backend's
  `SequenceLayerConfig` so that the backend implementation is what is tested.
  """

  def test_copy(self) -> None:
    @dataclasses.dataclass(frozen=True)
    class Config(self.sl.SequenceLayerConfig):
      """Mock config."""

      a: int = 1234
      b: str = 'default string'

      @override
      def make(self) -> Any:
        """Makes a dummy layer."""
        return 'dummy_layer'

    config = Config()
    new_config = config.copy(b='new string')
    self.assertIsNot(new_config, config)
    self.assertEqual(new_config.a, config.a)
    self.assertEqual(new_config.b, 'new string')
    self.assertEqual(config.b, 'default string')

  def test_copy_raises_on_non_dataclass(self) -> None:

    class NonDataclassConfig(self.sl.SequenceLayerConfig):  # pylint: disable=too-few-public-methods
      """Non-dataclass mock config (violates the frozen-dataclass contract)."""

      @override
      def make(self) -> Any:
        """Makes a dummy layer."""
        return 'dummy_layer'

    config = NonDataclassConfig()
    with self.assertRaises(TypeError):
      new_config = config.copy()
      del new_config

  def test_copy_disallows_new_fields(self) -> None:
    @dataclasses.dataclass(frozen=True)
    class Config(self.sl.SequenceLayerConfig):
      """Mock config."""

      @override
      def make(self) -> Any:
        """Makes a dummy layer."""
        return 'dummy_layer'

    config = Config()
    with self.assertRaises(AttributeError):
      new_config = config.copy(field_does_not_exist=1234)
      del new_config

  def test_post_init_normalizes_list_fields(self) -> None:
    @dataclasses.dataclass(frozen=True)
    class Config(self.sl.SequenceLayerConfig):
      """Mock config with sequence and mapping fields."""

      items: Any
      extra: Any = None

      @override
      def make(self) -> Any:
        return 'dummy_layer'

    config_from_list = Config([1, 2], extra={'k': [3, 4]})
    self.assertEqual(config_from_list.items, (1, 2))
    self.assertIsInstance(config_from_list.items, tuple)
    self.assertEqual(config_from_list.extra, {'k': [3, 4]})

    self.assertEqual(Config([1, 2]), Config((1, 2)))
    self.assertEqual(hash(Config([1, 2])), hash(Config((1, 2))))

    seen_values: list[Any] = []
    # The spec `SequenceLayerConfig` declares no `__post_init__`, so Pyrefly
    # rejects `super().__post_init__()` unless the base is typed `Any`.
    base_config: Any = self.sl.SequenceLayerConfig

    @dataclasses.dataclass(frozen=True)
    class ValidatingConfig(base_config):
      """Mock config whose __post_init__ calls super().__post_init__() first."""

      items: Any

      def __post_init__(self) -> None:
        super().__post_init__()
        seen_values.append(self.items)
        if any(x <= 0 for x in self.items):
          raise ValueError(f'Expected positive items, got {self.items!r}.')

      def make(self) -> Any:
        return 'dummy_layer'

    validated = ValidatingConfig([3, 4])
    self.assertEqual(validated.items, (3, 4))
    self.assertIsInstance(validated.items, tuple)
    self.assertEqual(seen_values, [(3, 4)])
    self.assertIsInstance(seen_values[0], tuple)
    self.assertEqual(hash(validated), hash(ValidatingConfig((3, 4))))
    with self.assertRaises(ValueError):
      ValidatingConfig([3, 0])

    # Negative control: skipping super().__post_init__() keeps the list and
    # leaves the config unhashable.
    @dataclasses.dataclass(frozen=True)
    class SkippingSuperConfig(self.sl.SequenceLayerConfig):
      """Mock config that omits super().__post_init__()."""

      items: Any

      def __post_init__(self) -> None:
        pass

      @override
      def make(self) -> Any:
        return 'dummy_layer'

    unnormalized = SkippingSuperConfig([1, 2])
    self.assertIsInstance(unnormalized.items, list)
    self.assertEqual(unnormalized.items, [1, 2])
    with self.assertRaises(TypeError):
      hash(unnormalized)

  def test_calls_super_post_init_first(self) -> None:
    @dataclasses.dataclass(frozen=True)
    class MissingSuper(self.sl.SequenceLayerConfig):
      items: Any

      def __post_init__(self) -> None:
        # super().__post_init__() in a comment is ignored by AST inspection.
        if not self.items:
          raise ValueError('items must be non-empty.')

      @override
      def make(self) -> Any:
        return 'dummy_layer'

    # The spec `SequenceLayerConfig` declares no `__post_init__`, so Pyrefly
    # rejects `super().__post_init__()` unless the base is typed `Any`.
    base_config: Any = self.sl.SequenceLayerConfig

    @dataclasses.dataclass(frozen=True)
    class SuperLast(base_config):
      items: Any

      def __post_init__(self) -> None:
        if not self.items:
          raise ValueError('items must be non-empty.')
        super().__post_init__()

      def make(self) -> Any:
        return 'dummy_layer'

    @dataclasses.dataclass(frozen=True)
    class WithSuper(base_config):
      items: Any

      def __post_init__(self) -> None:
        """Docstrings before the call are allowed."""
        super().__post_init__()
        if not self.items:
          raise ValueError('items must be non-empty.')

      def make(self) -> Any:
        return 'dummy_layer'

    self.assertFalse(
        _calls_super_post_init_first(MissingSuper.__dict__['__post_init__'])
    )
    self.assertFalse(
        _calls_super_post_init_first(SuperLast.__dict__['__post_init__'])
    )
    self.assertTrue(
        _calls_super_post_init_first(WithSuper.__dict__['__post_init__'])
    )

  def test_public_configs_call_super_post_init(self) -> None:
    # MLX has no ported layer configs yet, so this checks nothing there until
    # layer modules land. On JAX, jax/_src/dataclass_repr_test.py checks that
    # the same scan finds more than 100 configs.
    configs = self._public_config_classes()
    checked_classes: set[type[Any]] = set()
    missing: list[str] = []
    for config_cls in configs:
      for base in config_cls.__mro__:
        if (
            not issubclass(base, self.sl.SequenceLayerConfig)
            or base is self.sl.SequenceLayerConfig
            or base in checked_classes
            or '__post_init__' not in base.__dict__
        ):
          continue
        checked_classes.add(base)
        if not _calls_super_post_init_first(base.__dict__['__post_init__']):
          missing.append(f'{base.__module__}.{base.__qualname__}')

    self.assertEmpty(
        missing,
        'Config.__post_init__ overrides not starting with '
        'super().__post_init__(): '
        + ', '.join(missing),
    )

  def test_configs_are_frozen_dataclasses(self) -> None:
    """Every concrete config in the backend is a frozen dataclass.

    `SequenceLayerConfig.copy` relies on this.
    """
    for config_cls in self._public_config_classes():
      with self.subTest(f'{config_cls.__module__}.{config_cls.__qualname__}'):
        # `@dataclasses.dataclass` sets this on the decorated class itself;
        # `dataclasses.is_dataclass` would also accept an undecorated subclass
        # whose own fields are silently not dataclass fields.
        params = vars(config_cls).get('__dataclass_params__')
        self.assertIsNotNone(params, 'Missing @dataclasses.dataclass.')
        self.assertTrue(params.frozen, 'Config dataclass is not frozen.')

  def test_copy_raises_on_mutable_attribute(self) -> None:
    @dataclasses.dataclass(slots=True)
    class ConfigWithSequence(self.sl.SequenceLayerConfig):
      """Mock config with sequence field."""

      seq: Any

      @override
      def make(self) -> Any:
        return 'dummy_layer'

    config = ConfigWithSequence(seq={1, 2, 3})
    with self.assertRaises(TypeError):
      new_config = config.copy()
      del new_config
    config = ConfigWithSequence(seq=(1, 2, 3))
    new_config = config.copy()
    del new_config

  def test_copy_raises_on_unfrozen_child_config(self) -> None:
    @dataclasses.dataclass(slots=True)
    class UnfrozenConfig(self.sl.SequenceLayerConfig):
      """Mock unfrozen config."""

      a: int = 1234

      @override
      def make(self) -> Any:
        return 'dummy_layer'

    @dataclasses.dataclass(frozen=True)
    class ConfigWithChild(self.sl.SequenceLayerConfig):
      """Mock parent config."""

      child: UnfrozenConfig

      @override
      def make(self) -> Any:
        return 'dummy_layer'

    config = ConfigWithChild(child=UnfrozenConfig())
    with self.assertRaises(TypeError):
      new_config = config.copy()
      del new_config

  def test_abstract_make_contract(self) -> None:
    @dataclasses.dataclass(frozen=True)
    class IncompleteBackendConfig(self.sl.SequenceLayerConfig):
      """Backend config omitting make()."""

      a: int = 1

    with self.assertRaises(TypeError):
      _ = IncompleteBackendConfig()

    @dataclasses.dataclass(frozen=True)
    class SpecConfig(types_spec.SequenceLayerConfig):
      """Spec config omitting make()."""

      a: int = 1

    spec_config = SpecConfig()
    self.assertEqual(spec_config.a, 1)
    with self.assertRaises(NotImplementedError):
      spec_config.make()
    with self.assertRaises(NotImplementedError):
      spec_config.copy()


class PreservesTypeTest(SequenceLayerTest):
  """Abstract tests for PreservesType behaviors."""

  def create_layer(self) -> types_spec.PreservesType:
    """Creates a preserves type layer."""
    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.PreservesType):
      """Mock layer for testing."""

      @override
      def get_output_dtype(self, *args, **kwargs):
        return backend_sl.PreservesType.get_output_dtype(self, *args, **kwargs)

    return DummyLayer()

  def test_preserves_dtype(self) -> None:
    layer = self.create_layer()
    self.assertEqual(layer.get_output_dtype('fake_dtype123'), 'fake_dtype123')


class PreservesShapeTest(SequenceLayerTest):
  """Abstract tests for PreservesShape behaviors."""

  def create_layer(self) -> types_spec.PreservesShape:
    """Creates a preserves shape layer."""
    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.PreservesShape):
      """Mock layer for testing."""

      @override
      def get_output_shape(self, *args, **kwargs):
        return backend_sl.PreservesShape.get_output_shape(self, *args, **kwargs)

    return DummyLayer()

  def test_preserves_shape(self) -> None:
    layer = self.create_layer()
    self.assertEqual(layer.get_output_shape((1, 2, 3, 5)), (1, 2, 3, 5))


class StatelessTest(SequenceLayerTest):
  """Abstract tests for Stateless layer behaviors."""

  def create_sequence(self) -> types_spec.Sequence:
    """Creates a default test sequence."""
    return self.sl.Sequence(
        self.xp.zeros((2, 3, 5)), self.xp.zeros((2, 3), dtype=self.xp.bool_)
    )

  def create_layer(self) -> types_spec.Stateless:
    """Creates a stateless layer."""
    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.Stateless):
      """Mock layer for testing."""

      @override
      def get_initial_state(self, *args, **kwargs):
        return backend_sl.Stateless.get_initial_state(self, *args, **kwargs)

      @override
      def step(self, *args, **kwargs):
        return backend_sl.Stateless.step(self, *args, **kwargs)

    return DummyLayer()

  def test_stateless_behaviors(self) -> None:
    layer = self.create_layer()

    # Initial state must be empty
    self.assertEqual(
        layer.get_initial_state(
            32,
            DummyChannelSpec(shape=(2, 3), dtype=self.xp.float32),
            training=False,
        ),
        (),
    )

    # step unconditionally delegates to layer and returns identical empty state
    x = self.create_sequence()
    with unittest.mock.patch.object(
        layer, 'layer', return_value='layer_out'
    ) as mock_layer:
      out, state = layer.step(
          x, 'mock_state', training=True, constants={'c': 1}
      )
      self.assertEqual(out, 'layer_out')
      self.assertEqual(state, 'mock_state')
      mock_layer.assert_called_once_with(x, training=True, constants={'c': 1})

  def test_stateless_receptive_field_defaults(self) -> None:
    backend_sl = self.sl

    class DummyStateless(DefaultTestLayer, backend_sl.Stateless):
      """Mock Stateless delegating receptive_field to backend Stateless."""

      @property
      @override
      def receptive_field(self) -> types_spec.ReceptiveField:
        prop: Any = backend_sl.Stateless.receptive_field
        return prop.fget(self)

      @property
      @override
      def receptive_field_per_step(
          self,
      ) -> dict[int, types_spec.ReceptiveField]:
        prop: Any = backend_sl.Stateless.receptive_field_per_step
        return prop.fget(self)

    layer = DummyStateless()
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(layer.receptive_field, (0, 0))


class EmittingTest(SequenceLayerTest):
  """Abstract tests for Emitting layer behaviors."""

  def create_sequence(self) -> types_spec.Sequence:
    """Creates a default test sequence."""
    return self.sl.Sequence(
        self.xp.zeros((2, 3, 5)), self.xp.zeros((2, 3), dtype=self.xp.bool_)
    )

  def create_layer(self) -> types_spec.Emitting:
    """Creates an emitting layer."""
    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.Emitting):
      """Mock layer for testing."""

      @override
      def layer(self, *args, **kwargs):
        return backend_sl.Emitting.layer(self, *args, **kwargs)

      @override
      def step(self, *args, **kwargs):
        return backend_sl.Emitting.step(self, *args, **kwargs)

    return DummyLayer()

  def test_emitting_drops_emits_on_standard_calls(self) -> None:
    layer = self.create_layer()
    x = self.create_sequence()

    with unittest.mock.patch.object(
        layer, 'layer_with_emits', return_value=('out', 'emits')
    ) as m_layer:
      self.assertEqual(layer.layer(x, training=False), 'out')
      m_layer.assert_called_once_with(x, training=False, constants=None)

    with unittest.mock.patch.object(
        layer, 'step_with_emits', return_value=('out', 'state', 'emits')
    ) as m_step:
      out, state = layer.step(x, 'state', training=True, constants={'c': 1})
      self.assertEqual(out, 'out')
      self.assertEqual(state, 'state')
      m_step.assert_called_once_with(
          x, 'state', training=True, constants={'c': 1}
      )


class StatelessEmittingTest(SequenceLayerTest):
  """Abstract tests for StatelessEmitting layer behaviors."""

  def create_sequence(self) -> types_spec.Sequence:
    """Creates a default test sequence."""
    return self.sl.Sequence(
        self.xp.zeros((2, 3, 5)), self.xp.zeros((2, 3), dtype=self.xp.bool_)
    )

  def create_layer(self) -> types_spec.SequenceLayer:
    """Creates a stateless emitting layer."""
    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.StatelessEmitting):
      """Mock layer for testing."""

      @override
      def get_initial_state(self, *args, **kwargs):
        return backend_sl.StatelessEmitting.get_initial_state(
            self, *args, **kwargs
        )

      @override
      def step_with_emits(self, *args, **kwargs):
        return backend_sl.StatelessEmitting.step_with_emits(
            self, *args, **kwargs
        )

    return DummyLayer()

  def test_stateless_emitting_behaviors(self) -> None:
    layer = self.create_layer()

    self.assertEqual(
        layer.get_initial_state(
            32,
            DummyChannelSpec(shape=(2, 3), dtype=self.xp.float32),
            training=False,
        ),
        (),
    )

    x = self.create_sequence()
    with unittest.mock.patch.object(
        layer, 'layer_with_emits', return_value=('out', 'emits')
    ) as m_layer:
      out, state, emits = layer.step_with_emits(x, 'state', training=False)
      self.assertEqual(out, 'out')
      self.assertEqual(state, 'state')
      self.assertEqual(emits, 'emits')
      m_layer.assert_called_once_with(x, training=False, constants=None)

  def test_stateless_emitting_receptive_field_defaults(self) -> None:
    backend_sl = self.sl

    class DummyStatelessEmitting(
        DefaultTestLayer, backend_sl.StatelessEmitting
    ):
      """Mock StatelessEmitting delegating RF to backend StatelessEmitting."""

      @property
      @override
      def receptive_field(self) -> types_spec.ReceptiveField:
        prop: Any = backend_sl.StatelessEmitting.receptive_field
        return prop.fget(self)

      @property
      @override
      def receptive_field_per_step(
          self,
      ) -> dict[int, types_spec.ReceptiveField]:
        prop: Any = backend_sl.StatelessEmitting.receptive_field_per_step
        return prop.fget(self)

    layer = DummyStatelessEmitting()
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(layer.receptive_field, (0, 0))


class StatelessPointwiseTest(SequenceLayerTest):
  """Abstract tests for StatelessPointwise layer behaviors."""

  def create_sequence(self) -> types_spec.Sequence:
    """Creates a default test sequence."""
    return self.sl.Sequence(
        self.xp.zeros((2, 3, 5)), self.xp.zeros((2, 3), dtype=self.xp.bool_)
    )

  def create_layer(self) -> types_spec.StatelessPointwise:
    """Creates a stateless pointwise layer."""
    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.StatelessPointwise):
      """Mock StatelessPointwise delegating mixin members to the backend."""

      @override
      def get_output_shape(self, *args, **kwargs):
        return backend_sl.StatelessPointwise.get_output_shape(
            self, *args, **kwargs
        )

      @override
      def get_initial_state(self, *args, **kwargs):
        return backend_sl.StatelessPointwise.get_initial_state(
            self, *args, **kwargs
        )

      @override
      def step(self, *args, **kwargs):
        return backend_sl.StatelessPointwise.step(self, *args, **kwargs)

      @property
      @override
      def receptive_field(self) -> types_spec.ReceptiveField:
        prop: Any = backend_sl.StatelessPointwise.receptive_field
        return prop.fget(self)

      @property
      @override
      def receptive_field_per_step(
          self,
      ) -> dict[int, types_spec.ReceptiveField]:
        prop: Any = backend_sl.StatelessPointwise.receptive_field_per_step
        return prop.fget(self)

    return DummyLayer()

  def test_stateless_pointwise_behaviors(self) -> None:
    layer = self.create_layer()

    self.assertEqual(layer.get_output_shape([1, 2, 3, 5]), (1, 2, 3, 5))
    self.assertEqual(
        layer.get_initial_state(
            32,
            DummyChannelSpec(shape=(2, 3), dtype=np.float32),
            training=False,
        ),
        (),
    )

    x = self.create_sequence()
    with unittest.mock.patch.object(
        layer, 'layer', return_value='layer_out'
    ) as mock_layer:
      out, state = layer.step(
          x, 'mock_state', training=True, constants={'c': 1}
      )
      self.assertEqual(out, 'layer_out')
      self.assertEqual(state, 'mock_state')
      mock_layer.assert_called_once_with(x, training=True, constants={'c': 1})

    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(layer.receptive_field, (0, 0))


class StatelessPointwiseFunctorTest(SequenceLayerTest):
  """Abstract tests for StatelessPointwiseFunctor layer behaviors."""

  def create_layer(
      self, is_mask_required: bool
  ) -> types_spec.SequenceLayer[Any, Any, Any]:
    """Creates a stateless pointwise functor layer."""

    backend_sl = self.sl

    class DummyLayer(DefaultTestLayer, backend_sl.StatelessPointwiseFunctor):
      """Mock layer for testing."""

      @override
      def layer(self, *args, **kwargs):
        return backend_sl.StatelessPointwiseFunctor.layer(self, *args, **kwargs)

      @override
      def get_output_shape(self, *args, **kwargs):
        return backend_sl.StatelessPointwiseFunctor.get_output_shape(
            self, *args, **kwargs
        )

      @property
      @override
      def mask_required(self) -> bool:
        """Whether mask is required."""
        return is_mask_required

      @override
      def fn(self, values: Any, mask: Any) -> tuple[Any, Any]:
        """Pointwise function."""
        return values, mask

    return DummyLayer()

  def create_sequence(
      self,
  ) -> types_spec.Sequence[types_spec.Array, types_spec.Array]:
    """Creates a test sequence."""
    return self.sl.Sequence(
        self.xp.zeros((2, 3, 5)), self.xp.zeros((2, 3), dtype=self.xp.bool_)
    )

  def test_layer_applies_fn_based_on_mask_required(self) -> None:
    for mask_required in [True, False]:
      with self.subTest(mask_required=mask_required):
        layer = self.create_layer(mask_required)
        x = self.create_sequence()
        # Mock the apply methods on the Sequence class itself so we return a
        # valid Sequence that satisfies any @check_layer decorators.
        with unittest.mock.patch.object(
            type(x), 'apply', return_value=x
        ) as mock_apply:
          with unittest.mock.patch.object(
              type(x), 'apply_masked', return_value=x
          ) as mock_apply_masked:
            layer.layer(x, training=False)

            if mask_required:
              mock_apply.assert_called_once()
              mock_apply_masked.assert_not_called()
            else:
              mock_apply_masked.assert_called_once()
              mock_apply.assert_not_called()

  def test_mask_required_default(self) -> None:
    """Tests that mask_required defaults to True."""
    backend_sl = self.sl

    class DefaultLayer(DefaultTestLayer, backend_sl.StatelessPointwiseFunctor):
      """Mock layer for testing defaults."""

      @override
      def fn(self, values: Any, mask: Any) -> tuple[Any, Any]:
        """Pointwise function."""
        return values, mask

      @override
      def layer(self, *args, **kwargs):
        """Calls base layer."""
        return backend_sl.StatelessPointwiseFunctor.layer(self, *args, **kwargs)

      @override
      def get_output_shape(self, *args, **kwargs):
        """Calls base get_output_shape."""
        return backend_sl.StatelessPointwiseFunctor.get_output_shape(
            self, *args, **kwargs
        )

      @property
      @override
      def mask_required(self) -> bool:
        """Calls base mask_required."""
        prop: Any = backend_sl.StatelessPointwiseFunctor.mask_required
        return prop.fget(self)

    layer = DefaultLayer()
    self.assertTrue(layer.mask_required)


class HashableArrayTest(SequenceLayerTest):
  """Tests for HashableArray."""

  def test_hashable_array(self) -> None:
    # We need to get HashableArray from the backend!
    hashable_array_cls = self.sl.HashableArray

    # Create a numpy array
    x = np.array([[1.0, 2.0], [3.0, 4.0]])

    # Create HashableArray
    ha = hashable_array_cls.from_array(x)

    # Check properties
    self.assertEqual(ha.dtype, x.dtype)

    # Check to_array
    x_back = ha.to_array()
    np.testing.assert_array_equal(x, x_back)

    # Check hashability
    h = hash(ha)
    self.assertIsInstance(h, int)


class CheckDecoratorsTest(SequenceLayerTest):
  """Abstract tests for check_layer* and check_step* decorators."""

  def _make_validated_steppable(
      self,
  ) -> tuple[types_spec.Steppable, dict[str, int]]:
    backend_sl: Any = self.sl
    xp = self.xp
    counters = {'shape': 0, 'body': 0}

    class ValidatedSteppable(DefaultTestLayer, backend_sl.Steppable):
      """Mock Steppable with decorated layer/step methods."""

      @override
      def get_output_shape(
          self,
          input_shape: types_spec.ShapeLike,
          *,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.Shape:
        del constants
        counters['shape'] += 1
        shape = tuple(input_shape)
        if shape != (2,):
          raise ValueError(f'Expected channel shape (2,), got {shape}.')
        return (4,)

      @override
      def get_output_dtype(
          self,
          input_dtype: types_spec.DType,
          *,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.DType:
        del constants
        return input_dtype

      @backend_sl.check_layer
      @override
      def layer(
          self,
          x: types_spec.Sequence,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> types_spec.Sequence:
        del training, constants
        counters['body'] += 1
        return backend_sl.Sequence(
            xp.concatenate([x.values, x.values], axis=-1), x.mask
        )

      @backend_sl.check_layer_with_emits
      @override
      def layer_with_emits(
          self,
          x: types_spec.Sequence,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> tuple[types_spec.Sequence, types_spec.Emits]:
        del training, constants
        counters['body'] += 1
        return (
            backend_sl.Sequence(
                xp.concatenate([x.values, x.values], axis=-1), x.mask
            ),
            ('emit',),
        )

      @backend_sl.check_step
      @override
      def step(
          self,
          x: types_spec.Sequence,
          state: types_spec.State,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> tuple[types_spec.Sequence, types_spec.State]:
        del state, training, constants
        counters['body'] += 1
        return (
            backend_sl.Sequence(
                xp.concatenate([x.values, x.values], axis=-1), x.mask
            ),
            ('next_state',),
        )

      @backend_sl.check_step_with_emits
      @override
      def step_with_emits(
          self,
          x: types_spec.Sequence,
          state: types_spec.State,
          *,
          training: bool,
          constants: types_spec.Constants | None = None,
      ) -> tuple[types_spec.Sequence, types_spec.State, types_spec.Emits]:
        del state, training, constants
        counters['body'] += 1
        return (
            backend_sl.Sequence(
                xp.concatenate([x.values, x.values], axis=-1), x.mask
            ),
            ('next_state',),
            ('emit',),
        )

    return ValidatedSteppable(), counters

  def test_check_decorators_reject_non_sequence(self) -> None:
    steppable, counters = self._make_validated_steppable()
    for non_seq in (
        self.xp.zeros((1, 2, 2), dtype=self.xp.float32),
        [[1.0, 2.0]],
    ):
      bad_input: Any = non_seq
      for call_fn in (
          lambda x=bad_input: steppable.layer(x, training=False),
          lambda x=bad_input: steppable.layer_with_emits(x, training=False),
          lambda x=bad_input: steppable.step(x, (), training=False),
          lambda x=bad_input: steppable.step_with_emits(x, (), training=False),
      ):
        with self.assertRaises(ValueError):
          call_fn()
    self.assertEqual(counters, {'shape': 0, 'body': 0})

  def test_check_decorators_validate_output_spec_before_body(self) -> None:
    steppable, counters = self._make_validated_steppable()
    xp = self.xp

    # When get_output_shape raises ValueError, the wrapped body is never called.
    bad_seq = self.sl.Sequence(
        xp.zeros((1, 2, 3), dtype=xp.float32),
        xp.array([[True, False]]),
    )
    for call_fn in (
        lambda: steppable.layer(bad_seq, training=False),
        lambda: steppable.layer_with_emits(bad_seq, training=False),
        lambda: steppable.step(bad_seq, (), training=False),
        lambda: steppable.step_with_emits(bad_seq, (), training=False),
    ):
      with self.assertRaises(ValueError):
        call_fn()
    self.assertEqual(counters, {'shape': 4, 'body': 0})

    # Valid Sequence input runs get_output_spec once per call and returns
    # literal-verified outputs.
    counters['shape'] = 0
    good_seq = self.sl.Sequence(
        xp.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=xp.float32),
        xp.array([[True, False]]),
    )
    expected_values = np.array(
        [[[1.0, 2.0, 1.0, 2.0], [3.0, 4.0, 3.0, 4.0]]], dtype=np.float32
    )
    expected_mask = np.array([[True, False]], dtype=bool)

    y_layer = steppable.layer(good_seq, training=False)
    self.assertAllEqual(y_layer.values, expected_values)
    self.assertAllEqual(y_layer.mask, expected_mask)

    y_lwe, emits_lwe = steppable.layer_with_emits(good_seq, training=False)
    self.assertAllEqual(y_lwe.values, expected_values)
    self.assertAllEqual(y_lwe.mask, expected_mask)
    self.assertEqual(emits_lwe, ('emit',))

    y_step, state_step = steppable.step(good_seq, (), training=False)
    self.assertAllEqual(y_step.values, expected_values)
    self.assertAllEqual(y_step.mask, expected_mask)
    self.assertEqual(state_step, ('next_state',))

    y_swe, state_swe, emits_swe = steppable.step_with_emits(
        good_seq, (), training=False
    )
    self.assertAllEqual(y_swe.values, expected_values)
    self.assertAllEqual(y_swe.mask, expected_mask)
    self.assertEqual(state_swe, ('next_state',))
    self.assertEqual(emits_swe, ('emit',))

    self.assertEqual(counters, {'shape': 4, 'body': 4})
