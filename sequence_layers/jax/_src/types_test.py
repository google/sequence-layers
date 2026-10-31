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

import dataclasses
import inspect
import pprint
import sys
import types as pytypes
from typing import Any
from unittest import mock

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

  def test_repr_builtin(self):
    config = sl.Dense.Config(features=8)
    self.assertEqual(repr(config), 'sl.Dense.Config(features=8)')

  def test_repr_omits_default_fields(self):
    config = sl.Dense.Config(8, use_bias=False, name='dense')
    self.assertEqual(
        repr(config),
        "sl.Dense.Config(features=8, use_bias=False, name='dense')",
    )

  def test_repr_nested_configs_round_trip(self):
    config = sl.Serial.Config(
        [
            sl.Dense.Config(features=8, name='dense'),
            sl.Identity.Config(),
            sl.Residual.Config([sl.Identity.Config(name='id')]),
        ],
        name='serial',
    )
    self.assertEqual(
        repr(config),
        "sl.Serial.Config(layers=(sl.Dense.Config(features=8, name='dense'),"
        ' sl.Identity.Config(),'
        " sl.Residual.Config(layers=(sl.Identity.Config(name='id'),))),"
        " name='serial')",
    )
    self.assertEqual(eval(repr(config), {'sl': sl}), config)  # pylint: disable=eval-used

  def test_str_matches_repr(self):
    config = sl.Serial.Config([sl.Dense.Config(features=8)])
    self.assertEqual(str(config), repr(config))
    self.assertEqual(f'{config}', repr(config))

  def test_str_matches_repr_with_mixin(self):

    class StrMixin:

      def __str__(self) -> str:
        return 'StrMixin'

    @dataclasses.dataclass(frozen=True)
    class Config(StrMixin, types.SequenceLayerConfig):

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    self.assertEqual(str(Config()), 'Config()')

  def test_repr_nested_user_config(self):

    class MyLayer:

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):
        a: int = 1
        b: str = 'b'

        def make(self) -> sl.Identity:
          return sl.Identity.Config().make()

    # `<locals>` is stripped from the qualified name.
    self.assertEqual(repr(MyLayer.Config(a=2)), 'MyLayer.Config(a=2)')

  def test_repr_name_override(self):

    @dataclasses.dataclass(frozen=True)
    class MyLayerConfig(
        types.SequenceLayerConfig, repr_name='my_lib.MyLayer.Config'
    ):
      a: int = 1

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    @dataclasses.dataclass(frozen=True)
    class ChildConfig(MyLayerConfig):
      pass

    @dataclasses.dataclass(frozen=True, slots=True)
    class SlotsConfig(types.SequenceLayerConfig, repr_name='my_lib.Slots'):
      a: int = 1

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    self.assertEqual(repr(MyLayerConfig(a=2)), 'my_lib.MyLayer.Config(a=2)')
    # The override is not inherited.
    self.assertEqual(repr(ChildConfig(a=2)), 'ChildConfig(a=2)')
    # slots=True re-creates the class, which must preserve the override.
    self.assertEqual(repr(SlotsConfig(a=2)), 'my_lib.Slots(a=2)')

  def test_repr_custom_repr_is_respected(self):

    @dataclasses.dataclass(frozen=True)
    class Config(types.SequenceLayerConfig):

      def __repr__(self) -> str:
        return 'custom'

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    self.assertEqual(repr(Config()), 'custom')
    self.assertEqual(str(Config()), 'custom')

  def test_repr_omits_non_init_fields(self):

    @dataclasses.dataclass(frozen=True)
    class Config(types.SequenceLayerConfig):
      a: int = 1
      b: int = dataclasses.field(init=False, default=2)

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    self.assertEqual(repr(Config(a=3)), 'Config(a=3)')

  def test_repr_unhashable_array_field(self):

    @dataclasses.dataclass(frozen=True)
    class Config(types.SequenceLayerConfig):
      a: Any = dataclasses.field(default_factory=lambda: np.zeros(3))

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    self.assertEqual(repr(Config()), 'Config()')
    self.assertEqual(
        repr(Config(a=np.ones(3))), 'Config(a=array([1., 1., 1.]))'
    )

  def test_repr_leaf_values_round_trip(self):
    config = sl.Dense.Config(
        features=8,
        activation=jax.nn.gelu,
        param_dtype=jnp.dtype('bfloat16'),
        precision=jax.lax.Precision.HIGHEST,
        kernel_init=nn.initializers.zeros,
    )
    self.assertEqual(
        repr(config),
        'sl.Dense.Config(features=8, activation=jax.nn.gelu,'
        " param_dtype=jnp.dtype('bfloat16'),"
        ' precision=jax.lax.Precision.HIGHEST,'
        ' kernel_init=sl.initializers.zeros)',
    )
    ns = {'sl': sl, 'jax': jax, 'jnp': jnp, 'nn': nn, 'np': np}
    self.assertEqual(eval(repr(config), ns), config)  # pylint: disable=eval-used
    formatted = pprint.pformat(config, width=50)
    self.assertEqual(eval(formatted, ns), config)  # pylint: disable=eval-used

  def test_repr_enum_and_container_leaf_values(self):

    @dataclasses.dataclass(frozen=True)
    class Config(types.SequenceLayerConfig):
      padding: sl.PaddingMode = sl.PaddingMode.VALID
      scalar_dtype: Any = jnp.float32
      fns: tuple[Any, ...] = ()
      fn_map: Any = None
      init_fn: Any = None
      sharding: Any = None

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    config = Config(
        padding=sl.PaddingMode.CAUSAL,
        scalar_dtype=jnp.bfloat16,
        fns=(jax.nn.relu, jax.nn.silu),
        fn_map={'acts': [jax.nn.gelu]},
        init_fn=nn.initializers.orthogonal,
        sharding=jax.sharding.PartitionSpec('data', 'model'),
    )
    self.assertEqual(
        repr(config),
        'Config(padding=sl.PaddingMode.CAUSAL,'
        ' scalar_dtype=jnp.bfloat16,'
        ' fns=(jax.nn.relu, jax.nn.silu),'
        " fn_map={'acts': [jax.nn.gelu]},"
        ' init_fn=nn.initializers.orthogonal,'
        " sharding=P('data', 'model'))",
    )
    ns = {
        'Config': Config,
        'P': jax.sharding.PartitionSpec,
        'sl': sl,
        'jax': jax,
        'jnp': jnp,
        'nn': nn,
    }
    self.assertEqual(eval(repr(config), ns), config)  # pylint: disable=eval-used

  def test_verbose_repr_includes_defaults_recursively(self):

    @dataclasses.dataclass(frozen=True)
    class ChildConfig(types.SequenceLayerConfig):
      x: int = 1
      y: str = 'default'

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    @dataclasses.dataclass(frozen=True)
    class ParentConfig(types.SequenceLayerConfig):
      child: ChildConfig = dataclasses.field(default_factory=ChildConfig)
      flag: bool = True

      def make(self) -> sl.Identity:
        return sl.Identity.Config().make()

    config = ParentConfig()
    self.assertEqual(repr(config), 'ParentConfig()')
    self.assertEqual(
        config.verbose_repr(),
        "ParentConfig(child=ChildConfig(x=1, y='default'), flag=True)",
    )
    self.assertEqual(
        config.verbose_repr(multiline=True, width=35),
        'ParentConfig(child=ChildConfig(x=1,\n'
        "                               y='default'),\n"
        '             flag=True)',
    )
    # Normal repr still omits defaults afterwards.
    self.assertEqual(repr(config), 'ParentConfig()')

    builtin = sl.Serial.Config([sl.Dense.Config(8)])
    verbose = builtin.verbose_repr()
    self.assertIn('share_scope=False', verbose)
    self.assertIn('use_bias=True', verbose)
    self.assertIn('param_dtype=jnp.float32', verbose)
    self.assertIn('bias_init=sl.initializers.zeros', verbose)

  def test_pprint_multiline(self):
    config = sl.Serial.Config([
        sl.Dense.Config(1024, name='dense_0'),
        sl.Dense.Config(1024, name='dense_1'),
    ])
    formatted = pprint.pformat(config, width=50)
    self.assertEqual(
        formatted,
        'sl.Serial.Config(layers=(sl.Dense.Config(features=1024,\n'
        "                                         name='dense_0'),\n"
        '                         sl.Dense.Config(features=1024,\n'
        "                                         name='dense_1')))",
    )
    self.assertEqual(eval(formatted, {'sl': sl}), config)  # pylint: disable=eval-used

  def test_pprint_short_config_is_single_line(self):
    config = sl.Dense.Config(features=8)
    self.assertEqual(pprint.pformat(config), repr(config))

  def test_pprint_falls_back_to_repr_if_internals_change(self):
    config = sl.Serial.Config([
        sl.Dense.Config(1024, name='dense_0'),
        sl.Dense.Config(1024, name='dense_1'),
    ])
    self.enter_context(
        mock.patch.object(
            pprint.PrettyPrinter,
            '_format_namespace_items',
            side_effect=TypeError('signature changed'),
            create=True,
        )
    )
    self.assertEqual(pprint.pformat(config, width=50), repr(config))

  def test_pprint_registration_skipped_if_internals_change(self):
    pretty_printer: Any = pprint.PrettyPrinter
    # pylint: disable=protected-access
    with mock.patch.object(
        pprint.PrettyPrinter, '_dispatch', None, create=True
    ):
      types._register_pprint_config()
    dispatch = pretty_printer._dispatch
    delattr(pretty_printer, '_dispatch')
    try:
      types._register_pprint_config()
    finally:
      pretty_printer._dispatch = dispatch
    with mock.patch.object(
        pprint.PrettyPrinter, '_format_namespace_items', None, create=True
    ), mock.patch.dict(dispatch):
      del dispatch[types.SequenceLayerConfig.__repr__]
      types._register_pprint_config()
      self.assertNotIn(types.SequenceLayerConfig.__repr__, dispatch)
    # pylint: enable=protected-access

  def test_register_config_repr_alias(self):
    module_name = 'sequence_layers_fake_module_for_repr_test'
    module = pytypes.ModuleType(module_name)

    class MyLayer:

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):

        def make(self) -> sl.Identity:
          return sl.Identity.Config().make()

    setattr(module, 'MyLayer', MyLayer)
    self.enter_context(mock.patch.dict(sys.modules, {module_name: module}))
    self.enter_context(
        mock.patch.dict(types._CONFIG_REPR_ALIASES)  # pylint: disable=protected-access
    )
    self.assertEqual(repr(MyLayer.Config()), 'MyLayer.Config()')
    sl.register_config_repr_alias(module_name, 'fake')
    self.assertEqual(repr(MyLayer.Config()), 'fake.MyLayer.Config()')

  def test_all_builtin_configs_have_sl_prefix(self):
    """Every public built-in config renders as `sl.<qualname>`."""
    modules = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith('sequence_layers.jax.')
        and not name.endswith('_test')
        and name != 'sequence_layers.jax.test_utils'
    ]
    num_configs = 0
    for module in modules:
      for config_cls in _public_config_classes(module):
        num_configs += 1
        with self.subTest(config_cls.__qualname__):
          self.assertEqual(
              types._config_repr_name(config_cls),  # pylint: disable=protected-access
              f'sl.{config_cls.__qualname__}',
          )
    self.assertGreater(num_configs, 100)


def _public_config_classes(
    module: pytypes.ModuleType,
) -> list[type[types.SequenceLayerConfig]]:
  """Returns public (possibly nested) configs defined in `module`."""
  configs = []
  pending = [
      cls
      for name, cls in vars(module).items()
      if inspect.isclass(cls)
      and cls.__module__ == module.__name__
      and not name.startswith('_')
  ]
  while pending:
    cls = pending.pop()
    if issubclass(cls, types.SequenceLayerConfig) and not inspect.isabstract(
        cls
    ):
      configs.append(cls)
    pending.extend(
        nested
        for name, nested in vars(cls).items()
        if inspect.isclass(nested)
        and not name.startswith('_')
        and nested.__qualname__ == f'{cls.__qualname__}.{name}'
    )
  return configs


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


if __name__ == '__main__':
  test_utils.main()
