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

import dataclasses
import inspect
import pprint
import sys
import types as pytypes
from typing import Any
from unittest import mock

from flax import struct
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import sequence_layers.jax as sl
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import dataclass_repr
from sequence_layers.jax._src import types


class SequenceLayerConfigReprTest(test_utils.SequenceLayerTest):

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
    # pylint: disable=eval-used
    self.assertEqual(eval(repr(config), {'sl': sl}), config)
    # pylint: enable=eval-used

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
    # pylint: disable=eval-used
    self.assertEqual(eval(repr(config), ns), config)
    formatted = pprint.pformat(config, width=50)
    self.assertEqual(eval(formatted, ns), config)
    # pylint: enable=eval-used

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
    # pylint: disable=eval-used
    self.assertEqual(eval(repr(config), ns), config)
    # pylint: enable=eval-used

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
    # pylint: disable=eval-used
    self.assertEqual(eval(formatted, {'sl': sl}), config)
    # pylint: enable=eval-used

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
      dataclass_repr._register_pprint_config()
    dispatch = pretty_printer._dispatch
    delattr(pretty_printer, '_dispatch')
    try:
      dataclass_repr._register_pprint_config()
    finally:
      pretty_printer._dispatch = dispatch
    with mock.patch.object(
        pprint.PrettyPrinter, '_format_namespace_items', None, create=True
    ), mock.patch.dict(dispatch):
      del dispatch[dataclass_repr.DataclassReprMixin.__repr__]
      dataclass_repr._register_pprint_config()
      self.assertNotIn(dataclass_repr.DataclassReprMixin.__repr__, dispatch)
    # pylint: enable=protected-access

  def test_register_config_repr_alias(self):
    module_name = 'sequence_layers_fake_module_for_repr_test'
    module = pytypes.ModuleType(module_name)

    class MyLayer:

      @dataclasses.dataclass(frozen=True)
      class Config(types.SequenceLayerConfig):

        def make(self) -> sl.Identity:
          return sl.Identity.Config().make()

    @dataclasses.dataclass(frozen=True)
    class MyProjection(sl.DataclassReprMixin):
      units: int = 8

    setattr(module, 'MyLayer', MyLayer)
    setattr(module, 'MyProjection', MyProjection)
    self.enter_context(mock.patch.dict(sys.modules, {module_name: module}))
    # pylint: disable=protected-access
    self.enter_context(mock.patch.dict(dataclass_repr._CONFIG_REPR_ALIASES))
    # pylint: enable=protected-access
    self.assertEqual(repr(MyLayer.Config()), 'MyLayer.Config()')
    self.assertEqual(repr(MyProjection(units=16)), 'MyProjection(units=16)')
    sl.register_config_repr_alias(module_name, 'fake')
    self.assertEqual(repr(MyLayer.Config()), 'fake.MyLayer.Config()')
    self.assertEqual(
        repr(MyProjection(units=16)), 'fake.MyProjection(units=16)'
    )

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
          # pylint: disable=protected-access
          repr_name = dataclass_repr._config_repr_name(config_cls)
          # pylint: enable=protected-access
          self.assertEqual(repr_name, f'sl.{config_cls.__qualname__}')
    self.assertGreater(num_configs, 100)


class DataclassReprMixinTest(test_utils.SequenceLayerTest):

  def test_standalone_dataclass_repr(self):
    @dataclasses.dataclass(frozen=True, slots=True)
    class SubHelper(sl.DataclassReprMixin, repr_name='my_lib.SubHelper'):
      x: int = 1
      y: str = 'default'

    @dataclasses.dataclass(frozen=True)
    class Helper(sl.DataclassReprMixin):
      sub: SubHelper = dataclasses.field(default_factory=SubHelper)
      dtype: sl.DType = jnp.float32

    helper = Helper()
    self.assertFalse(hasattr(helper.sub, '__dict__'))
    self.assertEqual(repr(helper), 'Helper()')
    self.assertEqual(str(helper), 'Helper()')
    self.assertEqual(
        helper.verbose_repr(),
        "Helper(sub=my_lib.SubHelper(x=1, y='default'), dtype=jnp.float32)",
    )
    self.assertEqual(
        helper.verbose_repr(multiline=True, width=40),
        'Helper(sub=my_lib.SubHelper(x=1,\n'
        "                            y='default'),\n"
        '       dtype=jnp.float32)',
    )

    non_default = Helper(sub=SubHelper(x=2), dtype=jnp.bfloat16)
    self.assertEqual(
        repr(non_default),
        'Helper(sub=my_lib.SubHelper(x=2), dtype=jnp.bfloat16)',
    )
    self.assertEqual(
        pprint.pformat(non_default, width=30),
        'Helper(sub=my_lib.SubHelper(x=2),\n       dtype=jnp.bfloat16)',
    )

  def test_builtin_custom_dataclasses_round_trip(self):
    ns = {'sl': sl, 'jnp': jnp, 'np': np}

    cases = [
        (
            sl.DotProductSelfAttentionV2.Config(
                num_heads=4,
                units_per_head=8,
                max_past_horizon=10,
            ),
            (
                'sl.DotProductSelfAttentionV2.Config('
                'num_heads=4, units_per_head=8, max_past_horizon=10)'
            ),
        ),
        (
            sl.DotProductSelfAttentionV2.Config(
                num_heads=4,
                units_per_head=8,
                max_past_horizon=10,
                input_projection=sl.SeparateQueryKeyValueProjection(
                    q_kernel_sharding=('data',),
                ),
                cross_attention_sources=(
                    sl.DotProductSelfAttentionV2.Config.CrossAttentionConfig(
                        source_name='enc',
                        input_projection=sl.QueryAndSharedKeyValueProjection(),
                    ),
                ),
            ),
            (
                'sl.DotProductSelfAttentionV2.Config('
                'num_heads=4, units_per_head=8, max_past_horizon=10,'
                ' input_projection=sl.SeparateQueryKeyValueProjection('
                "q_kernel_sharding=('data',)),"
                ' cross_attention_sources=('
                'sl.DotProductSelfAttentionV2.Config.CrossAttentionConfig('
                "source_name='enc',"
                ' input_projection=sl.QueryAndSharedKeyValueProjection()),))'
            ),
        ),
        (
            sl.CombinedQueryKeyValueProjection(share_kv_projection=True),
            'sl.CombinedQueryKeyValueProjection(share_kv_projection=True)',
        ),
        (
            sl.QueryAndKeyValueProjection(kv_kernel_sharding=('model',)),
            "sl.QueryAndKeyValueProjection(kv_kernel_sharding=('model',))",
        ),
        (
            sl.DotProductSelfAttention.Config(
                num_heads=4,
                units_per_head=8,
                max_past_horizon=10,
                relative_position_embedding=(
                    sl.T5RelativePositionEmbedding.Config(
                        num_buckets=32,
                        num_heads=4,
                        bidirectional=False,
                    )
                ),
            ),
            (
                'sl.DotProductSelfAttention.Config(num_heads=4,'
                ' units_per_head=8, max_past_horizon=10,'
                ' relative_position_embedding='
                'sl.T5RelativePositionEmbedding.Config(num_buckets=32,'
                ' num_heads=4, bidirectional=False))'
            ),
        ),
        (
            sl.ShawRelativePositionEmbedding.Config(
                max_backward=4,
                max_forward=0,
                num_heads=4,
                units_per_head=8,
            ),
            (
                'sl.ShawRelativePositionEmbedding.Config('
                'max_backward=4, max_forward=0, num_heads=4, units_per_head=8)'
            ),
        ),
        (
            sl.TransformerXLRelativePositionEmbedding.Config(
                num_heads=4,
                units_per_head=8,
                max_backward=4,
                max_forward=0,
                position_bias_dim=16,
            ),
            (
                'sl.TransformerXLRelativePositionEmbedding.Config('
                'num_heads=4, units_per_head=8, max_backward=4, max_forward=0,'
                ' position_bias_dim=16)'
            ),
        ),
        (
            sl.Dense.Config(
                features=8,
                kernel_constraint=sl.L2WeightNormalization.Config(
                    reductions_in_at_least_fp32=True
                ),
            ),
            (
                'sl.Dense.Config(features=8, kernel_constraint='
                'sl.L2WeightNormalization.Config('
                'reductions_in_at_least_fp32=True))'
            ),
        ),
        (
            sl.SpectralWeightNormalization.Config(n_power_iteration=2),
            'sl.SpectralWeightNormalization.Config(n_power_iteration=2)',
        ),
        (
            sl.ConvArrayConstraintFactory(),
            'sl.ConvArrayConstraintFactory()',
        ),
        (
            sl.DepthwiseConv1D.Config(kernel_size=3),
            'sl.DepthwiseConv1D.Config(kernel_size=3)',
        ),
        (
            sl.AddNoise.Config(
                sampler=sl.AddNoise.Normal(mean=0.0, stddev=1.0),
                training_only=True,
            ),
            (
                'sl.AddNoise.Config('
                'sampler=sl.AddNoise.Normal(mean=0.0, stddev=1.0),'
                ' training_only=True)'
            ),
        ),
        (
            sl.AddNoise.Uniform(minval=-1.0, maxval=1.0),
            'sl.AddNoise.Uniform(minval=-1.0, maxval=1.0)',
        ),
        (
            sl.AddNoise.TruncatedNormal(mean=0.0, stddev=0.5),
            'sl.AddNoise.TruncatedNormal(mean=0.0, stddev=0.5)',
        ),
        (
            sl.Scale.Config(0.5),
            (
                'sl.Scale.Config(scale=sl.HashableArray('
                "data=0.5, dtype=jnp.dtype('float64')))"
            ),
        ),
    ]

    for obj, expected_repr in cases:
      with self.subTest(expected_repr):
        self.assertEqual(repr(obj), expected_repr)
        # pylint: disable=eval-used
        self.assertEqual(eval(repr(obj), ns), obj)
        formatted = pprint.pformat(obj, width=50)
        self.assertEqual(eval(formatted, ns), obj)
        # pylint: enable=eval-used

    # Verbose repr recurses into nested non-SequenceLayerConfig dataclasses.
    attn = sl.DotProductSelfAttentionV2.Config(
        num_heads=4, units_per_head=8, max_past_horizon=10
    )
    self.assertIn(
        'input_projection=sl.CombinedQueryKeyValueProjection(',
        attn.verbose_repr(),
    )
    self.assertIn('share_kv_projection=False', attn.verbose_repr())

  def test_all_public_dataclasses_use_repr_mixin(self):
    """Every public non-PyTreeNode dataclass uses `DataclassReprMixin`."""
    pending = [
        cls
        for name, cls in vars(sl).items()
        if inspect.isclass(cls)
        and cls.__module__.startswith('sequence_layers.jax.')
        and not name.startswith('_')
    ]
    seen: set[type[Any]] = set()
    num_non_layer_dataclasses = 0
    while pending:
      cls = pending.pop()
      if cls in seen:
        continue
      seen.add(cls)
      if dataclasses.is_dataclass(cls) and not issubclass(
          cls, (struct.PyTreeNode, nn.Module)
      ):
        with self.subTest(cls.__qualname__):
          self.assertTrue(
              issubclass(cls, sl.DataclassReprMixin),
              f'{cls.__qualname__} does not inherit from sl.DataclassReprMixin',
          )
          if not inspect.isabstract(cls):
            # pylint: disable=protected-access
            repr_name = dataclass_repr._config_repr_name(cls)
            # pylint: enable=protected-access
            self.assertEqual(repr_name, f'sl.{cls.__qualname__}')
            if not issubclass(cls, sl.SequenceLayerConfig):
              num_non_layer_dataclasses += 1
      pending.extend(
          nested
          for name, nested in vars(cls).items()
          if inspect.isclass(nested)
          and not name.startswith('_')
          and nested.__qualname__ == f'{cls.__qualname__}.{name}'
      )
    self.assertGreaterEqual(num_non_layer_dataclasses, 15)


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


if __name__ == '__main__':
  test_utils.main()
