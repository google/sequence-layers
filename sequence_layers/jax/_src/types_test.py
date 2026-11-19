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
"""Types test."""

from typing import Any

import chex
import flax.linen as nn
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
from sequence_layers import specs
import sequence_layers.jax as sl
from sequence_layers.jax import test_utils
from sequence_layers.jax import typing as jt
from sequence_layers.jax._src import types
from sequence_layers.specs._src import types_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):

  def test_static_module_spec(self) -> None:
    sl_module: specs.ModuleSpec = sl
    self.assertIsNotNone(sl_module)


class SequenceTest(test_utils.SequenceLayerTest, spec.SequenceTest):
  """Tests for the Sequence class."""

  def test_type_checks(self):
    """Test type checks in Sequence.__post_init__."""

    class Foo(nn.Module):

      @nn.compact
      def __call__(
          self, x: types.Sequence[types.ValuesT, types.MaskT]
      ) -> types.Sequence:
        return x

    # Allowed: Both array-like.
    types.Sequence(jnp.zeros((2, 3, 5)), jnp.zeros((2, 3), dtype=jnp.bool_))
    types.Sequence(np.zeros((2, 3, 5)), np.zeros((2, 3), dtype=jnp.bool_))

    # Allowed: Both ShapeDType.
    types.Sequence(
        types.ShapeDType([], jnp.float32), types.ShapeDType([], jnp.bool_)
    )

    # Allowed: nn.summary._ArrayRepresentation passthrough.
    Foo().module_paths(
        jax.random.key(0),
        types.Sequence(jnp.zeros((2, 3, 5)), jnp.zeros((2, 3), dtype=bool)),
    )
    nn.tabulate(Foo(), jax.random.key(0))(
        types.Sequence(jnp.zeros((2, 3, 5)), jnp.zeros((2, 3), dtype=bool))
    )

    # Allowed: boolean leaves (e.g. from JAX pytree unflattening passes).
    types.Sequence(True, False)
    jax.tree.map(
        lambda _: True,
        types.Sequence(jnp.zeros((2, 3, 5)), jnp.zeros((2, 3), dtype=bool)),
    )

    # Disallowed: Only one ShapeDType.
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(jnp.zeros((2, 3, 5)), types.ShapeDType([], jnp.bool_))
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(
          types.ShapeDType([], jnp.float32), jnp.zeros((2, 3), dtype=jnp.bool_)
      )

    # Disallowed: Values less than rank 2.
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(jnp.zeros((2, 3, 5)), jnp.zeros((3,), dtype=jnp.bool_))
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(
          jnp.zeros((2,)),
          jnp.zeros(
              (
                  2,
                  3,
              ),
              dtype=jnp.bool_,
          ),
      )

    # Disallowed: Mask less than rank 2.
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(jnp.zeros((3, 5)), jnp.zeros((3,), dtype=jnp.bool_))

    # Disallowed: Mask shape is not a prefix of values shape.
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(jnp.zeros((2, 4, 5)), jnp.zeros((2, 3), dtype=jnp.bool_))
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(np.zeros((2, 3, 5)), np.zeros((2, 4), dtype=jnp.bool_))
    with self.assertRaises(jaxtyping.TypeCheckError):
      types.Sequence(np.zeros((2, 3, 5)), np.zeros((1, 3), dtype=jnp.bool_))

  def test_type_annotation(self):
    if not jt.runtime_type_checking_enabled:
      self.skipTest('Type checking is disabled.')

    @jt.typed
    def f(
        x: types.SequenceT[jt.Float, 'B T C'],
    ) -> types.SequenceT[jt.Float, 'B T C 1']:
      return types.Sequence(x.values[..., jnp.newaxis], x.mask)

    values = jnp.zeros((2, 3, 5))
    mask = jnp.zeros((2, 3), dtype=jnp.bool_)
    x = types.Sequence(values, mask)

    # Works with Sequence.
    f(x)

    with self.assertRaises(jaxtyping.TypeCheckError):
      x = types.Sequence(
          jnp.zeros((2, 3, 5)), jnp.zeros((3, 3), dtype=jnp.bool_)
      )
      f(x)

    with self.assertRaises(jaxtyping.TypeCheckError):
      x = types.Sequence(
          jnp.zeros((2, 3, 5)).astype(jnp.int32),
          jnp.zeros((2, 3), dtype=jnp.bool_),
      )
      f(x)

    with self.assertRaises(jaxtyping.TypeCheckError):
      x = types.Sequence(jnp.zeros((2, 3)), jnp.zeros((2, 3), dtype=jnp.bool_))
      f(x)

  def test_type_annotation_masked_sequence(self):
    if not jt.runtime_type_checking_enabled:
      self.skipTest('Type checking is disabled.')

    @jt.typed
    def f(
        x: types.SequenceT[jt.Float, 'B T C'],
    ) -> types.SequenceT[jt.Float, 'B T C 1']:
      return types.MaskedSequence(x.values[..., jnp.newaxis], x.mask)

    values = jnp.zeros((2, 3, 5))
    mask = jnp.zeros((2, 3), dtype=jnp.bool_)
    x = types.MaskedSequence(values, mask)

    f(x)

    with self.assertRaises(jaxtyping.TypeCheckError):
      x = types.MaskedSequence(
          jnp.zeros((2, 3, 5)), jnp.zeros((3, 3), dtype=jnp.bool_)
      )
      f(x)

    with self.assertRaises(jaxtyping.TypeCheckError):
      x = types.MaskedSequence(
          jnp.zeros((2, 3, 5)).astype(jnp.int32),
          jnp.zeros((2, 3), dtype=jnp.bool_),
      )
      f(x)

    with self.assertRaises(jaxtyping.TypeCheckError):
      x = types.MaskedSequence(
          jnp.zeros((2, 3)), jnp.zeros((2, 3), dtype=jnp.bool_)
      )
      f(x)

  def test_pytree(self):
    x = types.MaskedSequence(
        jnp.zeros((2, 3, 5)), jnp.zeros((2, 3), dtype=jnp.bool_)
    )
    y = types.MaskedSequence(
        jnp.ones((2, 3, 5)), jnp.ones((2, 3), dtype=jnp.bool_)
    )

    tree = {'foo': {'bar': x}, 'baz': x}
    expected = {'foo': {'bar': y}, 'baz': y}
    tree = jax.tree_util.tree_map(
        lambda x: (x.astype(jnp.float32) + 1.0).astype(x.dtype), tree
    )
    chex.assert_trees_all_equal(tree, expected)

  def test_jax_jit_compatible(self):
    @jax.jit
    def fn(x: types.Sequence) -> types.Sequence:
      return x

    x = types.Sequence(jnp.zeros((2, 3, 5)), jnp.zeros((2, 3), dtype=jnp.bool_))
    y = fn(x)
    self.assertSequencesEqual(y, x)

  def test_pad_numpy_integer(self):
    x = types.Sequence(jnp.ones((2, 3, 4)), jnp.ones((2, 3), dtype=jnp.bool_))
    self.assertSequencesEqual(
        x.pad_time(np.int32(1), np.int64(2), valid=False),
        x.pad_time(1, 2, valid=False),
    )
    self.assertSequencesEqual(
        x.pad_to_multiple(np.int32(4)),
        x.pad_to_multiple(4),
    )


class SequenceLayerConfigTest(
    test_utils.SequenceLayerTest, spec.SequenceLayerConfigTest
):
  pass


class SteppableTest(test_utils.SequenceLayerTest, spec.SteppableTest):
  pass


class PreservesTypeTest(test_utils.SequenceLayerTest, spec.PreservesTypeTest):
  pass


class PreservesShapeTest(test_utils.SequenceLayerTest, spec.PreservesShapeTest):
  pass


class StatelessTest(test_utils.SequenceLayerTest, spec.StatelessTest):
  pass


class EmittingTest(test_utils.SequenceLayerTest, spec.EmittingTest):
  pass


class StatelessEmittingTest(
    test_utils.SequenceLayerTest, spec.StatelessEmittingTest
):
  pass


class StatelessPointwiseTest(
    test_utils.SequenceLayerTest, spec.StatelessPointwiseTest
):
  pass


class StatelessPointwiseFunctorTest(
    test_utils.SequenceLayerTest, spec.StatelessPointwiseFunctorTest
):
  pass


class HashableArrayTest(test_utils.SequenceLayerTest, spec.HashableArrayTest):
  pass


class DTypeAnnotationTest(test_utils.SequenceLayerTest):

  def test_dtype_runtime_type_checking(self):
    if not jt.runtime_type_checking_enabled:
      self.skipTest('Type checking is disabled.')

    @jt.typed
    def f(dtype: types.DType) -> types.DType:
      return dtype

    @jt.typed
    def f_subscripted(dtype: types.DType[Any]) -> types.DType[Any]:
      return dtype

    for fn in (f, f_subscripted):
      self.assertEqual(fn(jnp.float32), jnp.float32)
      self.assertEqual(fn(jnp.bfloat16), jnp.bfloat16)
      self.assertEqual(fn(np.dtype('int32')), np.dtype('int32'))

      with self.assertRaises(jaxtyping.TypeCheckError):
        bad_array: Any = jnp.zeros((2, 3))
        fn(bad_array)
      with self.assertRaises(jaxtyping.TypeCheckError):
        bad_str: Any = 'not_a_dtype'
        fn(bad_str)


class CheckDecoratorsTest(
    test_utils.SequenceLayerTest, spec.CheckDecoratorsTest
):

  def test_check_decorators_validate_input_spec_before_body(self):
    spec_calls = 0
    body_calls = 0

    class ValidatedLayer(types.SequenceLayer):

      @property
      def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
        return {0: (0, 0)}

      def get_initial_state(
          self,
          batch_size: int,
          input_spec: types.ChannelSpec,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.State:
        del batch_size, input_spec, training, constants
        return ()

      @nn.nowrap
      def get_output_shape(
          self,
          input_shape: types.ShapeLike,
          *,
          constants: types.Constants | None = None,
      ) -> types.Shape:
        nonlocal spec_calls
        del constants
        spec_calls += 1
        input_shape = tuple(input_shape)
        if len(input_shape) != 1:
          raise ValueError(f'Expected rank-3 input, got {input_shape=}.')
        return input_shape

      @nn.nowrap
      def get_output_dtype(
          self,
          input_dtype: types.DType,
          *,
          constants: types.Constants | None = None,
      ) -> types.DType:
        del constants
        if jnp.dtype(input_dtype) != jnp.float32:
          raise ValueError(f'Expected float32 input, got {input_dtype=}.')
        return input_dtype

      @types.check_layer
      def layer(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> types.Sequence:
        nonlocal body_calls
        del training, constants
        body_calls += 1
        return x

      @types.check_layer_with_emits
      def layer_with_emits(
          self,
          x: types.Sequence,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> tuple[types.Sequence, types.Emits]:
        nonlocal body_calls
        del training, constants
        body_calls += 1
        return x, ()

      @types.check_step
      def step(
          self,
          x: types.Sequence,
          state: types.State,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> tuple[types.Sequence, types.State]:
        nonlocal body_calls
        del training, constants
        body_calls += 1
        return x, state

      @types.check_step_with_emits
      def step_with_emits(
          self,
          x: types.Sequence,
          state: types.State,
          *,
          training: bool,
          constants: types.Constants | None = None,
      ) -> tuple[types.Sequence, types.State, types.Emits]:
        nonlocal body_calls
        del training, constants
        body_calls += 1
        return x, state, ()

    layer = ValidatedLayer().bind({})
    raw_array: Any = jnp.ones((2, 3, 4), dtype=jnp.float32)
    for call_fn in (
        lambda: layer.layer(raw_array, training=False),
        lambda: layer.layer_with_emits(raw_array, training=False),
        lambda: layer.step(raw_array, (), training=False),
        lambda: layer.step_with_emits(raw_array, (), training=False),
    ):
      with self.assertRaises(ValueError):
        call_fn()
    self.assertEqual(spec_calls, 0)
    self.assertEqual(body_calls, 0)

    bad_rank = types.Sequence.from_values(jnp.ones((2, 3), dtype=jnp.float32))
    bad_dtype = types.Sequence.from_values(jnp.ones((2, 3, 4), dtype=jnp.int32))
    for bad_x in (bad_rank, bad_dtype):
      with self.assertRaises(ValueError):
        layer.layer(bad_x, training=False)
      with self.assertRaises(ValueError):
        layer.layer_with_emits(bad_x, training=False)
      with self.assertRaises(ValueError):
        layer.step(bad_x, (), training=False)
      with self.assertRaises(ValueError):
        layer.step_with_emits(bad_x, (), training=False)
    self.assertEqual(body_calls, 0)

    good_x = types.Sequence.from_values(jnp.ones((2, 3, 4), dtype=jnp.float32))
    spec_calls = 0
    layer.layer(good_x, training=False)
    self.assertEqual(spec_calls, 1)
    layer.step(good_x, (), training=False)
    self.assertEqual(spec_calls, 2)


if __name__ == '__main__':
  test_utils.main()
