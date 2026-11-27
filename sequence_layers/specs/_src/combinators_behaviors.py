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
"""Shared behavior test suite for combinator sequence layers."""

# pylint: disable=abstract-method

from collections.abc import Mapping
import dataclasses
import fractions
from typing import Any, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import combinators as spec


def _to_np_f64(xp: Any, arr: Any) -> np.ndarray:
  if hasattr(arr, 'dtype') and arr.dtype in (xp.bfloat16, xp.float16):
    arr = arr.astype(xp.float32)
  return np.asarray(arr, dtype=np.float64)


def _leaf_values(tree: Any) -> list[Any]:
  """Returns all non-container leaf values from a nested variable tree."""
  if isinstance(tree, Mapping):
    leaves = []
    for v in tree.values():
      leaves.extend(_leaf_values(v))
    return leaves
  if isinstance(tree, (list, tuple)):
    leaves = []
    for v in tree:
      leaves.extend(_leaf_values(v))
    return leaves
  return [tree]


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for combinators ModuleSpec protocol."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class SerialTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Serial."""

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.Serial.Config,
        {
            'name': None,
        },
        layers=[],
    )
    config = self.sl.Serial.Config([self.sl.Identity.Config()])
    self.assertEqual(config.layers, (self.sl.Identity.Config(),))
    self.assertIsInstance(hash(config), int)

  def test_noop(self):
    layer = self.sl.Serial.Config([]).make()
    x = self.random_sequence(2, 5, 1)
    layer = self.init_layer(layer, x)

    self.assertEmpty(_leaf_values(self.get_variables(layer)))
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(layer.receptive_field, (0, 0))
    self.assertEqual(layer.get_output_shape(x.channel_shape), (1,))
    self.verify_contract(layer, x, training=False)

  @parameterized.named_parameters(
      (
          'upsample_then_downsample',
          [('up', 2), ('down', 3)],
          3,
          fractions.Fraction(2, 3),
      ),
      (
          'upsample_then_two_downsamples',
          [('up', 3), ('down', 2), ('down', 3)],
          2,
          fractions.Fraction(1, 2),
      ),
      (
          'downsample_upsample_downsample',
          [('down', 2), ('up', 3), ('down', 4)],
          8,
          fractions.Fraction(3, 8),
      ),
      (
          'rate_one_with_internal_downsampling',
          [('down', 3), ('up', 3)],
          3,
          fractions.Fraction(1),
      ),
  )
  def test_block_size(
      self,
      spec_pairs: list[tuple[str, int]],
      expected_block_size: int,
      expected_output_ratio: fractions.Fraction,
  ):
    layer_configs = [
        self.sl.Upsample1D.Config(r)
        if kind == 'up'
        else self.sl.Downsample1D.Config(r)
        for kind, r in spec_pairs
    ]
    layer = self.sl.Serial.Config(layer_configs).make()
    x = self.random_sequence(2, 2 * expected_block_size + 1, 3)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, expected_block_size)
    self.assertEqual(layer.output_ratio, expected_output_ratio)
    self.verify_contract(layer, x, training=False)

  def test_serial_strided_convs(self):
    layer = self.sl.Serial.Config(
        [
            self.sl.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal'
            )
            for _ in range(3)
        ],
        name='serial',
    ).make()

    batch_size, channels = 2, 1
    x = self.random_sequence(batch_size, 1, channels)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 8)
    self.assertEqual(1 / layer.output_ratio, 8)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, 0)
    self.assertEqual(layer.name, 'serial')

    for i in range(2 * layer.block_size):
      time = i + 1
      x_t = self.random_sequence(batch_size, time, channels)
      self.assertEqual(layer.get_output_shape(x_t.channel_shape), (1,))
      self.verify_contract(layer, x_t, training=False)

  def test_non_steppable(self):
    layer = self.sl.Serial.Config([
        self.sl.Conv1D.Config(
            filters=1, kernel_size=2, strides=2, padding='causal_valid'
        ),
        self.test_utils.NonSteppableLayer.Config(),
    ]).make()
    x = self.random_sequence(1, 1, 1)
    layer = self.init_layer(layer, x)
    self.assertFalse(layer.supports_step)

  def test_constants_forwarding_across_combinators(self):
    x = self.random_sequence(2, 3, 4)
    c1 = self.xp.array(np.full((2, 4), 2.0, dtype=np.float32))
    c2 = self.xp.array(np.full((2, 4), 3.0, dtype=np.float32))
    constants: dict[str, Any] = {'cond1': c1, 'cond2': c2}

    cond_add = self.sl.Conditioning.Config(
        'cond1',
        self.sl.Conditioning.Projection.IDENTITY,
        self.sl.Conditioning.Combination.ADD,
    )
    cond_mul = self.sl.Conditioning.Config(
        'cond2',
        self.sl.Conditioning.Projection.IDENTITY,
        self.sl.Conditioning.Combination.MUL,
    )
    for config in (
        self.sl.Serial.Config([cond_add, cond_mul]),
        self.sl.Parallel.Config(
            [cond_add, cond_mul], combination=self.sl.CombinationMode.ADD
        ),
        self.sl.Residual.Config([cond_add], shortcut_layers=[cond_mul]),
        self.sl.Repeat.Config(cond_add, num_repeats=2),
    ):
      layer = self.init_layer(config.make(), x, constants=constants)
      self.verify_contract(layer, x, constants=constants, training=False)
      with self.assertRaises(ValueError):
        layer.layer(x, training=False)
      with self.assertRaises(ValueError):
        layer.get_initial_state(2, x.channel_spec, training=False)
      state = layer.get_initial_state(
          2, x.channel_spec, training=False, constants=constants
      )
      with self.assertRaises(ValueError):
        layer.step(x, state, training=False)

  def test_emits_keys_and_state_length_validation(self):
    layer = self.sl.Serial.Config([
        self.sl.Identity.Config(),
        self.sl.Scale.Config(2.0, name='scale_a'),
        self.sl.Identity.Config(),
        self.sl.Scale.Config(3.0, name='scale_b'),
    ]).make()
    x = self.random_sequence(2, 4, 3)
    layer = self.init_layer(layer, x)
    y, emits = layer.layer_with_emits(x, training=False)
    self.assertEqual(
        list(emits.keys()), ['layers_0', 'scale_a', 'layers_2', 'scale_b']
    )
    self.assertEqual(y.shape, (2, 4, 3))

    s0 = layer.get_initial_state(2, x.channel_spec, training=False)
    _, _, step_emits = layer.step_with_emits(x, s0, training=False)
    self.assertEqual(
        list(step_emits.keys()),
        ['layers_0', 'scale_a', 'layers_2', 'scale_b'],
    )
    with self.assertRaises(ValueError):
      layer.step(x, (), training=False)
    with self.assertRaises(ValueError):
      layer.step_with_emits(x, (), training=False)

  def test_changes_shape_and_type(self):
    layer = self.sl.Serial.Config([
        self.sl.EinsumDense.Config('...a,abc->...bc', (7, 11)),
        self.sl.Cast.Config(self.xp.float16),
    ]).make()
    x = self.random_sequence(2, 3, 5)
    # Pre-init shape and dtype queries (bind_only binds empty {} on Flax Linen
    # while leaving MLX uninitialized).
    pre_init = self.init_layer(layer, x, bind_only=True)
    self.assertEqual(pre_init.get_output_shape(x.channel_shape), (7, 11))
    self.assertEqual(pre_init.get_output_dtype(x.dtype), self.xp.float16)

    layer = self.init_layer(layer, x)
    self.verify_contract(layer, x, training=False)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)

  def test_reversed_latency_and_receptive_field(self):
    # 1. Literal arithmetic: Serial([Scale(2), Add(1)]) -> 2x + 1 on valid
    #    steps.
    x_np = np.array([[[1.0, -2.0], [3.0, 0.5], [9.0, 9.0]]], dtype=np.float32)
    m_np = np.array([[True, True, False]], dtype=bool)
    x = self.sl.Sequence(self.xp.array(x_np), self.xp.array(m_np))
    arith = self.init_layer(
        self.sl.Serial.Config(
            [self.sl.Scale.Config(2.0), self.sl.Add.Config(1.0)]
        ).make(),
        x,
    )
    y = arith.layer(x, training=False).mask_invalid()
    expected = np.where(m_np[..., None], 2.0 * x_np + 1.0, 0.0)
    np.testing.assert_allclose(
        _to_np_f64(self.xp, y.values), expected, atol=1e-6
    )

    # 2. Hand-derived reversed input_latency:
    # Upsample1D(2) -> Conv1D(k=3, stride=1, 'reverse_causal_valid'):
    # Conv1D needs 2 lookahead upsampled steps -> ceil(2 / 2) = 1 input step.
    lat_serial = self.init_layer(
        self.sl.Serial.Config([
            self.sl.Upsample1D.Config(2),
            self.sl.Conv1D.Config(
                4, kernel_size=3, strides=1, padding='reverse_causal_valid'
            ),
        ]).make(),
        self.random_sequence(1, 4, 4),
    )
    self.assertEqual(lat_serial.input_latency, 1)
    self.assertEqual(lat_serial.output_latency, 2)
    self.verify_contract(
        lat_serial, self.random_sequence(2, 6, 4), training=False
    )

    # 3. Hand-derived receptive fields:
    rf_convs = self.init_layer(
        self.sl.Serial.Config([
            self.sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
            self.sl.Conv1D.Config(4, kernel_size=2, padding='causal'),
        ]).make(),
        self.random_sequence(1, 4, 4),
    )
    self.assertEqual(rf_convs.receptive_field_per_step, {0: (-3, 0)})
    self.assertEqual(rf_convs.receptive_field, (-3, 0))

    rf_down_up = self.init_layer(
        self.sl.Serial.Config([
            self.sl.Downsample1D.Config(2),
            self.sl.Upsample1D.Config(2),
        ]).make(),
        self.random_sequence(1, 4, 3),
    )
    self.assertEqual(
        rf_down_up.receptive_field_per_step, {0: (0, 0), 1: (-1, -1)}
    )
    self.assertEqual(rf_down_up.receptive_field, (-1, 0))


class ParallelTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Parallel."""

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.Parallel.Config,
        {
            'combination': self.sl.CombinationMode.STACK,
            'name': None,
        },
        layers=[],
    )

  @parameterized.named_parameters(
      ('stack', lambda sl: sl.CombinationMode.STACK),
      ('add', lambda sl: sl.CombinationMode.ADD),
      ('mean', lambda sl: sl.CombinationMode.MEAN),
  )
  def test_noop(self, get_mode: Any):
    layer = self.sl.Parallel.Config([], combination=get_mode(self.sl)).make()
    x = self.random_sequence(2, 5, 1)
    layer = self.init_layer(layer, x)

    self.assertEmpty(_leaf_values(self.get_variables(layer)))
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
    self.assertEqual(layer.get_output_shape_for_sequence(x), (1,))
    self.verify_contract(layer, x, training=False)

  @parameterized.named_parameters(
      ('stack', lambda sl: sl.CombinationMode.STACK, (3, 1)),
      ('add', lambda sl: sl.CombinationMode.ADD, (1,)),
      ('mean', lambda sl: sl.CombinationMode.MEAN, (1,)),
      ('concat', lambda sl: sl.CombinationMode.CONCAT, (3,)),
      ('product', lambda sl: sl.CombinationMode.PRODUCT, (1,)),
  )
  def test_steppable(self, get_mode: Any, expected_shape: tuple[int, ...]):
    layer = self.sl.Parallel.Config(
        [
            self.sl.Conv1D.Config(
                filters=1, kernel_size=2, strides=2, padding='causal_valid'
            )
            for _ in range(3)
        ],
        combination=get_mode(self.sl),
    ).make()

    batch_size, channels = 2, 1
    x = self.random_sequence(batch_size, 5, channels)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 2)
    self.assertEqual(1 / layer.output_ratio, 2)
    self.assertTrue(layer.supports_step)

    for time in range(5, 5 + 2 * layer.block_size):
      x_t = self.random_sequence(batch_size, time, channels)
      self.assertEqual(layer.get_output_shape_for_sequence(x_t), expected_shape)
      self.verify_contract(layer, x_t, training=False)

  @parameterized.named_parameters(
      ('stack', lambda sl: sl.CombinationMode.STACK, (2, 1)),
      ('add', lambda sl: sl.CombinationMode.ADD, (1,)),
      ('mean', lambda sl: sl.CombinationMode.MEAN, (1,)),
  )
  def test_not_steppable(self, get_mode: Any, expected_shape: tuple[int, ...]):
    layer = self.sl.Parallel.Config(
        [
            self.sl.Dense.Config(1),
            self.sl.Conv1D.Config(
                filters=1, kernel_size=2, strides=1, padding='same'
            ),
        ],
        combination=get_mode(self.sl),
    ).make()

    batch_size, channels = 2, 1
    x = self.random_sequence(batch_size, 5, channels)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertFalse(layer.supports_step)

    for time in range(5, 5 + 2 * layer.block_size):
      x_t = self.random_sequence(batch_size, time, channels)
      self.assertEqual(layer.get_output_shape_for_sequence(x_t), expected_shape)
      self.verify_contract(layer, x_t, training=False)

  @parameterized.named_parameters(
      ('stack', lambda sl: sl.CombinationMode.STACK, (3, 8)),
      ('add', lambda sl: sl.CombinationMode.ADD, (8,)),
      ('mean', lambda sl: sl.CombinationMode.MEAN, (8,)),
      ('concat', lambda sl: sl.CombinationMode.CONCAT, (10,)),
  )
  def test_broadcast(self, get_mode: Any, expected_shape: tuple[int, ...]):
    layer = self.sl.Parallel.Config(
        [
            self.sl.Dense.Config(1),
            self.sl.Conv1D.Config(
                filters=1, kernel_size=2, strides=1, padding='causal_valid'
            ),
            self.sl.Conv1D.Config(
                filters=8, kernel_size=2, strides=1, padding='causal_valid'
            ),
        ],
        combination=get_mode(self.sl),
    ).make()

    x = self.random_sequence(2, 5, 1)
    pre_init = self.init_layer(layer, x, bind_only=True)
    self.assertEqual(pre_init.get_output_shape(x.channel_shape), expected_shape)
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.verify_contract(layer, x, training=False)

  def test_concat_2d_channels_broadcast_outer(self):
    layer = self.sl.Parallel.Config(
        [
            self.sl.EinsumDense.Config('...a,abc->...bc', (2, 3)),
            self.sl.EinsumDense.Config('...a,abc->...bc', (1, 4)),
        ],
        combination=self.sl.CombinationMode.CONCAT,
    ).make()
    x = self.random_sequence(2, 5, 3)
    pre_init = self.init_layer(layer, x, bind_only=True)
    self.assertEqual(pre_init.get_output_shape_for_sequence(x), (2, 7))
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.get_output_shape_for_sequence(x), (2, 7))
    self.verify_contract(layer, x, training=False)

  def test_unequal_block_sizes_lcm(self):
    # Both branches have output_ratio == 1 and input_latency == 0, with
    # block_size 2 and 3 -> Parallel.block_size == lcm(2, 3) == 6.
    layer = self.sl.Parallel.Config(
        [
            self.sl.Serial.Config([
                self.sl.Conv1D.Config(
                    3, kernel_size=2, strides=2, padding='causal'
                ),
                self.sl.Upsample1D.Config(2),
            ]),
            self.sl.Serial.Config([
                self.sl.Conv1D.Config(
                    3, kernel_size=3, strides=3, padding='causal'
                ),
                self.sl.Upsample1D.Config(3),
            ]),
        ],
        combination=self.sl.CombinationMode.ADD,
    ).make()
    x = self.random_sequence(2, 12, 3)
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.block_size, 6)
    self.assertEqual(layer.output_ratio, fractions.Fraction(1))
    self.verify_contract(layer, x, training=False)

  def test_dimension_change(self):
    in_spec = self.sl.ChannelSpec((2,), self.xp.float32)
    layer = self.sl.Parallel.Config(
        [
            self.sl.Lambda.Config(
                fn=lambda v: v[..., 0], expected_input_spec=in_spec
            ),
            self.sl.Lambda.Config(
                fn=lambda v: v[..., 1], expected_input_spec=in_spec
            ),
        ],
        combination=self.sl.CombinationMode.STACK,
    ).make()
    x = self.random_sequence(3, 5, 2)
    layer = self.init_layer(layer, x)
    y = self.verify_contract(layer, x, training=False)
    self.assertSequencesEqual(x, y)

  def test_invalid_ratio_and_latency(self):
    x = self.random_sequence(2, 10, 1)
    with self.assertRaises(ValueError):
      layer = self.sl.Parallel.Config([
          self.sl.Conv1D.Config(filters=1, kernel_size=2, strides=2),
          self.sl.Conv1D.Config(filters=1, kernel_size=2, strides=1),
      ]).make()
      self.init_layer(layer, x)

    with self.assertRaises(ValueError):
      layer_lat = self.sl.Parallel.Config([
          self.sl.Conv1D.Config(
              filters=1,
              kernel_size=3,
              strides=1,
              padding='reverse_causal_valid',
          ),
          self.sl.Conv1D.Config(
              filters=1,
              kernel_size=5,
              strides=1,
              padding='reverse_causal_valid',
          ),
      ]).make()
      self.init_layer(layer_lat, x)

  def test_dtype_promotion_and_literal_modes_and_rf(self):
    x = self.sl.Sequence(
        self.xp.array(np.array([[[2.0, -3.0], [1.0, 4.0]]], dtype=np.float32)),
        self.xp.array(np.array([[True, False]], dtype=bool)),
    )
    for combination, expected_fn in (
        (self.sl.CombinationMode.ADD, lambda v: 6.0 * v),
        (self.sl.CombinationMode.MEAN, lambda v: 3.0 * v),
        (self.sl.CombinationMode.PRODUCT, lambda v: 8.0 * (v * v)),
    ):
      layer = self.init_layer(
          self.sl.Parallel.Config(
              [self.sl.Scale.Config(2.0), self.sl.Scale.Config(4.0)],
              combination=combination,
          ).make(),
          x,
      )
      y = layer.layer(x, training=False).mask_invalid()
      expected = np.where(
          np.array([[True, False]])[..., None],
          expected_fn(np.array([[[2.0, -3.0], [1.0, 4.0]]])),
          0.0,
      )
      np.testing.assert_allclose(
          _to_np_f64(self.xp, y.values), expected, atol=1e-6
      )

    # Dtype promotion across branches (bfloat16 + float32 -> float32).
    promo = self.init_layer(
        self.sl.Parallel.Config(
            [
                self.sl.Cast.Config(self.xp.bfloat16),
                self.sl.Cast.Config(self.xp.float32),
            ],
            combination=self.sl.CombinationMode.ADD,
        ).make(),
        x,
    )
    self.assertEqual(promo.get_output_dtype(self.xp.bfloat16), self.xp.float32)
    self.assertEqual(promo.layer(x, training=False).dtype, self.xp.float32)

    # Receptive field union across parallel branches.
    rf_par = self.init_layer(
        self.sl.Parallel.Config([
            self.sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
            self.sl.Identity.Config(),
        ]).make(),
        self.random_sequence(1, 4, 4),
    )
    self.assertEqual(rf_par.receptive_field_per_step, {0: (-2, 0)})
    self.assertEqual(rf_par.receptive_field, (-2, 0))


class ResidualTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Residual."""

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.Residual.Config,
        {
            'shortcut_layers': None,
            'name': None,
        },
        layers=[],
    )

  def test_noop(self):
    layer = self.sl.Residual.Config([]).make()
    x = self.random_sequence(2, 5, 1)
    layer = self.init_layer(layer, x)

    self.assertEmpty(_leaf_values(self.get_variables(layer)))
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, 0)
    self.assertEqual(layer.get_output_shape(x.channel_shape), (1,))
    self.verify_contract(layer, x, training=False)

  def test_residual(self):
    conv = self.sl.Conv1D.Config(
        filters=1, kernel_size=2, strides=1, padding='causal_valid'
    )
    layer = self.sl.Residual.Config(
        [conv, conv, conv], shortcut_layers=[conv], name='residual'
    ).make()

    batch_size, channels = 2, 1
    x = self.random_sequence(batch_size, 1, channels)
    layer = self.init_layer(layer, x)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(1 / layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, 0)
    self.assertEqual(layer.name, 'residual')

    for i in range(2 * layer.block_size):
      time = i + 1
      x_t = self.random_sequence(batch_size, time, channels)
      self.assertEqual(layer.get_output_shape(x_t.channel_shape), (1,))
      self.verify_contract(layer, x_t, training=False)

  def test_residual_function(self):
    backend_sl = self.sl
    base_residual: Any = backend_sl.Residual

    class SubtractResidual(base_residual):
      """Residual test subclass using subtraction."""

      @dataclasses.dataclass(frozen=True)
      class Config(backend_sl.Residual.Config):

        @override
        def make(self) -> 'SubtractResidual':
          return SubtractResidual(self)

      def residual_function(self, y_body: Any, y_shortcut: Any) -> Any:
        return backend_sl.Sequence(
            y_body.values - y_shortcut.values,
            y_body.mask & y_shortcut.mask,
        )

    layer = SubtractResidual.Config(
        [self.sl.Scale.Config(5)],
        shortcut_layers=[self.sl.Scale.Config(3)],
        name='residual',
    ).make()
    x = self.random_sequence(2, 3, 1)
    layer = self.init_layer(layer, x)
    y = self.verify_contract(layer, x, training=False)
    self.assertSequencesClose(y, x.apply_values(lambda v: 2 * v).mask_invalid())

  def test_non_steppable(self):
    layer = self.sl.Residual.Config([
        self.sl.Conv1D.Config(
            filters=1, kernel_size=2, strides=1, padding='causal_valid'
        ),
        self.test_utils.NonSteppableLayer.Config(),
    ]).make()
    x = self.random_sequence(1, 1, 1)
    layer = self.init_layer(layer, x)
    self.assertFalse(layer.supports_step)

  def test_output_ratio_mismatch(self):
    x = self.random_sequence(1, 2, 1)
    conv = self.sl.Conv1D.Config(
        filters=1, kernel_size=2, strides=2, padding='causal_valid'
    )
    self.init_layer(
        self.sl.Residual.Config([conv], shortcut_layers=[conv]).make(), x
    )
    with self.assertRaises(ValueError):
      self.init_layer(self.sl.Residual.Config([conv]).make(), x)

  def test_shortcut_latency(self):
    x = self.random_sequence(1, 5, 1)

    def conv(kernel_size: int) -> Any:
      return self.sl.Conv1D.Config(
          filters=1,
          kernel_size=kernel_size,
          strides=3,
          padding='reverse_causal_valid',
      )

    layer = self.sl.Residual.Config([conv(5)], shortcut_layers=[conv(5)]).make()
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.input_latency, 4)
    self.assertEqual(layer.output_latency, 1)

    with self.assertRaises(ValueError):
      self.init_layer(
          self.sl.Residual.Config([conv(5)], shortcut_layers=[conv(3)]).make(),
          x,
      )

  def test_shape_mismatch_raises(self):
    x = self.random_sequence(2, 3, 4)
    with self.assertRaises(ValueError):
      bad = self.sl.Residual.Config([self.sl.Dense.Config(5)]).make()
      self.init_layer(bad, x)

    # Broadcast-compatible shapes ((1,) vs (4,)) must still raise in step()
    # rather than silently broadcasting in residual_function().
    x_1 = self.random_sequence(2, 3, 1)
    layer = self.init_layer(
        self.sl.Residual.Config([
            self.sl.Lambda.Config(
                fn=lambda v: v[..., :1],
                expected_input_spec=x_1.channel_spec,
                validate_input_spec=False,
            )
        ]).make(),
        x_1,
    )
    state = layer.get_initial_state(2, x_1.channel_spec, training=False)
    with self.assertRaisesRegex(ValueError, 'same output shape'):
      layer.step(x, state, training=False)

  def test_changes_shape_and_type(self):
    layer = self.sl.Residual.Config(
        [
            self.sl.EinsumDense.Config('...a,abc->...bc', (7, 11)),
            self.sl.Cast.Config(self.xp.float16),
        ],
        shortcut_layers=[
            self.sl.EinsumDense.Config('...a,abc->...bc', (7, 11)),
            self.sl.Cast.Config(self.xp.float16),
        ],
    ).make()
    x = self.random_sequence(2, 3, 5)
    pre_init = self.init_layer(layer, x, bind_only=True)
    self.assertEqual(pre_init.get_output_shape(x.channel_shape), (7, 11))
    self.assertEqual(pre_init.get_output_dtype(x.dtype), self.xp.float16)

    layer = self.init_layer(layer, x)
    self.verify_contract(layer, x, training=False)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)

  @parameterized.named_parameters(
      # (name, input, body, shortcut, expected output, test_receptive_field)
      (
          'f32_f32_f32',
          lambda xp: xp.float32,
          lambda xp: xp.float32,
          lambda xp: xp.float32,
          lambda xp: xp.float32,
          True,
      ),
      (
          'f32_bf16_f32',
          lambda xp: xp.float32,
          lambda xp: xp.bfloat16,
          lambda xp: xp.float32,
          lambda xp: xp.float32,
          True,
      ),
      (
          'f32_bf16_bf16',
          lambda xp: xp.float32,
          lambda xp: xp.bfloat16,
          lambda xp: xp.bfloat16,
          lambda xp: xp.bfloat16,
          True,
      ),
      (
          'f16_bf16_f16',
          lambda xp: xp.float16,
          lambda xp: xp.bfloat16,
          lambda xp: xp.float16,
          lambda xp: xp.float32,
          True,
      ),
      (
          'i8_i32_i8',
          lambda xp: xp.array(np.zeros((), dtype=np.int8)).dtype,
          lambda xp: xp.int32,
          lambda xp: xp.array(np.zeros((), dtype=np.int8)).dtype,
          lambda xp: xp.int32,
          False,
      ),
      (
          'i8_f32_i8',
          lambda xp: xp.array(np.zeros((), dtype=np.int8)).dtype,
          lambda xp: xp.float32,
          lambda xp: xp.array(np.zeros((), dtype=np.int8)).dtype,
          lambda xp: xp.float32,
          False,
      ),
  )
  def test_dtype_promotion(
      self,
      get_input_dtype: Any,
      get_residual_dtype: Any,
      get_shortcut_dtype: Any,
      get_expected_dtype: Any,
      test_rf: bool,
  ):
    x = self.random_sequence(2, 3, 5, dtype=get_input_dtype(self.xp))
    layer = self.init_layer(
        self.sl.Residual.Config(
            [self.sl.Cast.Config(get_residual_dtype(self.xp))],
            shortcut_layers=[self.sl.Cast.Config(get_shortcut_dtype(self.xp))],
        ).make(),
        x,
    )
    # `verify_contract` checks that the output dtype matches this.
    self.assertEqual(
        layer.get_output_dtype(x.dtype), get_expected_dtype(self.xp)
    )
    self.verify_contract(layer, x, training=False, test_receptive_field=test_rf)

  def test_emits_and_receptive_field(self):
    x = self.sl.Sequence(
        self.xp.array(np.array([[[1.5, -2.0], [4.0, 0.0]]], dtype=np.float32)),
        self.xp.array(np.array([[True, True]], dtype=bool)),
    )
    layer = self.init_layer(
        self.sl.Residual.Config(
            [self.sl.Scale.Config(2.0, name='body_scale')]
        ).make(),
        x,
    )
    y, emits = layer.layer_with_emits(x, training=False)
    self.assertIsInstance(emits, tuple)
    self.assertLen(emits, 2)
    self.assertEqual(list(emits[0].keys()), ['body_scale'])
    np.testing.assert_allclose(
        _to_np_f64(self.xp, y.values),
        3.0 * np.array([[[1.5, -2.0], [4.0, 0.0]]]),
        atol=1e-6,
    )

    rf_res = self.init_layer(
        self.sl.Residual.Config(
            [self.sl.Conv1D.Config(4, kernel_size=3, padding='causal')]
        ).make(),
        self.random_sequence(1, 4, 4),
    )
    self.assertEqual(rf_res.receptive_field_per_step, {0: (-2, 0)})
    self.assertEqual(rf_res.receptive_field, (-2, 0))


class RepeatTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for Repeat."""

  def test_config_defaults_and_invalid_num_repeats(self):
    self.assertConfigDefaults(
        self.sl.Repeat.Config,
        {
            'name': None,
        },
        layer=self.sl.Identity.Config(),
        num_repeats=2,
    )
    for invalid_repeats in (0, -1):
      with self.assertRaises(ValueError):
        self.sl.Repeat.Config(
            self.sl.Identity.Config(), num_repeats=invalid_repeats
        )

  @parameterized.product(
      num_repeats=(1, 2, 3, 4),
      padding=('reverse_causal_valid', 'semicausal_full'),
  )
  def test_latency_matches_serial(self, num_repeats: int, padding: Any):
    x = self.random_sequence(1, 8, 5)
    child = self.sl.Conv1D.Config(5, kernel_size=3, padding=padding)
    repeat = self.init_layer(
        self.sl.Repeat.Config(child, num_repeats=num_repeats).make(),
        x,
        bind_only=True,
    )
    serial = self.init_layer(
        self.sl.Serial.Config([child] * num_repeats).make(),
        x,
        bind_only=True,
    )
    self.assertEqual(repeat.input_latency, serial.input_latency)
    self.assertEqual(repeat.output_latency, serial.output_latency)
    self.assertEqual(
        repeat.receptive_field_per_step, serial.receptive_field_per_step
    )

  @parameterized.named_parameters(
      ('unit_block_size_rate_one', 'identity', (1, 1, 1)),
      ('rate_one_downsample_then_upsample', 'down3_up3', (3, 3, 3)),
      ('rate_one_upsample_then_downsample', 'up3_down3', (1, 1, 1)),
      ('downsample_rate_2', 'down2', (2, 4, 8)),
      ('downsample_rate_3', 'down3', (3, 9, 27)),
      ('upsample_rate_2', 'up2', (1, 1, 1)),
      ('upsample_with_block_size_2', 'down2_up4', (2, 2, 2)),
      ('fractional_downsampling_2_over_3', 'up2_down3', (3, 9, 27)),
      ('fractional_upsampling_3_over_2', 'up3_down2', (2, 4, 8)),
  )
  def test_block_size_matches_serial(
      self, child_kind: str, expected_block_sizes: tuple[int, ...]
  ):
    builders = {
        'identity': self.sl.Identity.Config,
        'down3_up3': lambda: self.sl.Serial.Config(
            [self.sl.Downsample1D.Config(3), self.sl.Upsample1D.Config(3)]
        ),
        'up3_down3': lambda: self.sl.Serial.Config(
            [self.sl.Upsample1D.Config(3), self.sl.Downsample1D.Config(3)]
        ),
        'down2': lambda: self.sl.Downsample1D.Config(2),
        'down3': lambda: self.sl.Downsample1D.Config(3),
        'up2': lambda: self.sl.Upsample1D.Config(2),
        'down2_up4': lambda: self.sl.Serial.Config(
            [self.sl.Downsample1D.Config(2), self.sl.Upsample1D.Config(4)]
        ),
        'up2_down3': lambda: self.sl.Serial.Config(
            [self.sl.Upsample1D.Config(2), self.sl.Downsample1D.Config(3)]
        ),
        'up3_down2': lambda: self.sl.Serial.Config(
            [self.sl.Upsample1D.Config(3), self.sl.Downsample1D.Config(2)]
        ),
    }
    child = builders[child_kind]()
    x = self.random_sequence(1, 27, 2)
    for num_repeats, expected_block_size in enumerate(
        expected_block_sizes, start=1
    ):
      with self.subTest(num_repeats=num_repeats):
        repeat = self.init_layer(
            self.sl.Repeat.Config(child, num_repeats=num_repeats).make(),
            x,
            bind_only=True,
        )
        serial = self.init_layer(
            self.sl.Serial.Config([child] * num_repeats).make(),
            x,
            bind_only=True,
        )
        self.assertEqual(repeat.block_size, expected_block_size)
        self.assertEqual(repeat.block_size, serial.block_size)
        self.assertEqual(repeat.output_ratio, serial.output_ratio)

  @parameterized.parameters(1, 2, 3)
  def test_non_unit_block_size_contract(self, num_repeats: int):
    layer = self.sl.Repeat.Config(
        self.sl.Serial.Config(
            [
                self.sl.Conv1D.Config(
                    5,
                    kernel_size=3,
                    strides=3,
                    padding='causal',
                    name='conv',
                ),
                self.sl.Upsample1D.Config(3),
            ],
            name='serial',
        ),
        num_repeats=num_repeats,
        name='repeat',
    ).make()
    x = self.random_sequence(2, 24, 5)
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.block_size, 3)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.verify_contract(layer, x, training=False)

  def test_emits_empty_tuple(self):
    num_repeats = 3
    layer = self.sl.Repeat.Config(
        self.sl.Dense.Config(5),
        num_repeats=num_repeats,
        name='repeat',
    ).make()
    x = self.random_sequence(2, 4, 5)
    layer = self.init_layer(layer, x)

    expected = ((),) * num_repeats
    _, layer_emits = layer.layer_with_emits(x, training=False)
    self.assertIsInstance(layer_emits, tuple)
    self.assertEqual(layer_emits, expected)

    s0 = layer.get_initial_state(x.shape[0], x.channel_spec, training=False)
    _, _, step_emits = layer.step_with_emits(x[:, :1], s0, training=False)
    self.assertIsInstance(step_emits, tuple)
    self.assertEqual(step_emits, expected)

    nested = self.sl.Repeat.Config(
        self.sl.Repeat.Config(
            self.sl.Dense.Config(5),
            num_repeats=2,
            name='inner',
        ),
        num_repeats=num_repeats,
        name='outer',
    ).make()
    nested = self.init_layer(nested, x)
    expected_nested = (((), ()),) * num_repeats
    _, nested_layer_emits = nested.layer_with_emits(x, training=False)
    self.assertEqual(nested_layer_emits, expected_nested)
    s0_nested = nested.get_initial_state(
        x.shape[0], x.channel_spec, training=False
    )
    _, _, nested_step_emits = nested.step_with_emits(
        x[:, :1], s0_nested, training=False
    )
    self.assertEqual(nested_step_emits, expected_nested)

  def test_emits_zero_leaf_dict(self):
    num_repeats = 3
    layer = self.sl.Repeat.Config(
        self.sl.Serial.Config(
            [self.sl.Identity.Config(name='identity')],
            name='serial',
        ),
        num_repeats=num_repeats,
        name='repeat',
    ).make()
    x = self.random_sequence(2, 4, 5)
    layer = self.init_layer(layer, x)

    expected = ({'identity': ()},) * num_repeats
    _, layer_emits = layer.layer_with_emits(x, training=False)
    self.assertIsInstance(layer_emits, tuple)
    self.assertEqual(layer_emits, expected)
    self.assertIsNot(layer_emits[0], layer_emits[1])

    s0 = layer.get_initial_state(x.shape[0], x.channel_spec, training=False)
    _, _, step_emits = layer.step_with_emits(x[:, :1], s0, training=False)
    self.assertIsInstance(step_emits, tuple)
    self.assertEqual(step_emits, expected)
    self.assertIsNot(step_emits[0], step_emits[1])

  def test_receptive_field_and_invalid_ratio(self):
    x_np = np.array([[[1.0, -2.0], [3.0, 4.0]]], dtype=np.float32)
    m_np = np.array([[True, False]], dtype=bool)
    x = self.sl.Sequence(self.xp.array(x_np), self.xp.array(m_np))
    rep = self.init_layer(
        self.sl.Repeat.Config(self.sl.Add.Config(1.5), num_repeats=4).make(),
        x,
    )
    y = rep.layer(x, training=False).mask_invalid()
    expected = np.where(m_np[..., None], x_np + 6.0, 0.0)
    np.testing.assert_allclose(
        _to_np_f64(self.xp, y.values), expected, atol=1e-6
    )

    rf_rep = self.init_layer(
        self.sl.Repeat.Config(
            self.sl.Conv1D.Config(4, kernel_size=3, padding='causal'),
            num_repeats=3,
        ).make(),
        self.random_sequence(1, 4, 4),
    )
    self.assertEqual(rf_rep.receptive_field_per_step, {0: (-6, 0)})
    self.assertEqual(rf_rep.receptive_field, (-6, 0))

    bad = self.init_layer(
        self.sl.Repeat.Config(
            self.sl.Downsample1D.Config(2), num_repeats=2
        ).make(),
        self.random_sequence(1, 4, 2),
        bind_only=True,
    )
    with self.assertRaises(ValueError):
      bad.layer(self.random_sequence(1, 4, 2), training=False)


class ParallelChannelsTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for ParallelChannels."""

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.ParallelChannels.Config,
        {
            'combination': self.sl.CombinationMode.STACK,
            'name': None,
        },
        child_layer=self.sl.Identity.Config(),
        num_groups=2,
    )
    for invalid_groups in (0, -2):
      with self.assertRaises(ValueError):
        self.sl.ParallelChannels.Config(
            self.sl.Identity.Config(), num_groups=invalid_groups
        )

  @parameterized.product(
      mode_case=(
          (lambda sl: sl.CombinationMode.STACK, (3, 8)),
          (lambda sl: sl.CombinationMode.CONCAT, (24,)),
          (lambda sl: sl.CombinationMode.ADD, (8,)),
          (lambda sl: sl.CombinationMode.MEAN, (8,)),
          (lambda sl: sl.CombinationMode.PRODUCT, (8,)),
      ),
      padding=('reverse_causal', 'same'),
  )
  def test_combination(
      self, mode_case: tuple[Any, tuple[int, ...]], padding: Any
  ):
    get_mode, expected_shape = mode_case
    layer = self.sl.ParallelChannels.Config(
        self.sl.Conv1D.Config(
            8, kernel_size=3, strides=2, padding=padding, name='conv'
        ),
        num_groups=3,
        combination=get_mode(self.sl),
        name='parallel_channels',
    ).make()
    x = self.random_sequence(2, 12, 9, low_length=6)
    # Pre-init shape and dtype check.
    pre_init = self.init_layer(layer, x, bind_only=True)
    self.assertEqual(pre_init.get_output_shape(x.channel_shape), expected_shape)
    self.assertEqual(pre_init.get_output_dtype(x.dtype), self.xp.float32)

    layer = self.init_layer(layer, x)
    self.assertEqual(layer.block_size, 2)
    self.assertEqual(1 / layer.output_ratio, 2)
    self.assertEqual(layer.supports_step, padding == 'reverse_causal')
    if padding == 'reverse_causal':
      self.assertEqual(layer.input_latency, 2)
      self.assertEqual(layer.output_latency, 1)
    self.assertEqual(layer.name, 'parallel_channels')
    self.verify_contract(layer, x, training=False)

  @parameterized.named_parameters(
      ('stack', lambda sl: sl.CombinationMode.STACK, (3,)),
      ('concat', lambda sl: sl.CombinationMode.CONCAT, (3,)),
      ('add', lambda sl: sl.CombinationMode.ADD, ()),
      ('mean', lambda sl: sl.CombinationMode.MEAN, ()),
  )
  def test_2d_output(self, get_mode: Any, expected_shape: tuple[int, ...]):
    layer = self.sl.ParallelChannels.Config(
        self.sl.Serial.Config(
            [self.sl.Dense.Config(1), self.sl.Squeeze.Config(-1)]
        ),
        num_groups=3,
        combination=get_mode(self.sl),
        name='parallel_channels',
    ).make()
    x = self.random_sequence(2, 12, 9, low_length=6)
    layer = self.init_layer(layer, x)
    self.assertEqual(layer.get_output_shape_for_sequence(x), expected_shape)
    self.assertEqual(layer.get_output_dtype(x.dtype), self.xp.float32)
    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, 0)
    self.verify_contract(layer, x, training=False)

  def test_multidim_stack_leading_channel_axis(self):
    # Child produces rank-2 channel (2, 4); STACK across 3 groups places the
    # group axis at the leading channel dimension (3, 2, 4).
    layer = self.sl.ParallelChannels.Config(
        self.sl.EinsumDense.Config('...a,abc->...bc', (2, 4)),
        num_groups=3,
        combination=self.sl.CombinationMode.STACK,
    ).make()
    x = self.random_sequence(2, 4, 6)
    pre_init = self.init_layer(layer, x, bind_only=True)
    self.assertEqual(pre_init.get_output_shape(x.channel_shape), (3, 2, 4))
    layer = self.init_layer(layer, x)
    y = self.verify_contract(layer, x, training=False)
    self.assertEqual(y.channel_shape, (3, 2, 4))

  def test_wrong_channel_shape(self):
    pre_init = self.init_layer(
        self.sl.ParallelChannels.Config(
            self.sl.Identity.Config(), num_groups=3
        ).make(),
        self.random_sequence(2, 4, 6),
        bind_only=True,
    )
    for bad_shape in ((), (0,), (8,)):
      with self.assertRaises(ValueError):
        pre_init.get_output_shape(bad_shape)
      with self.assertRaises(ValueError):
        pre_init.get_initial_state(
            2,
            self.sl.ChannelSpec(bad_shape, self.xp.float32),
            training=False,
        )

    valid_x = self.random_sequence(2, 12, 6)
    layer = self.init_layer(
        self.sl.ParallelChannels.Config(
            self.sl.Conv1D.Config(
                8,
                kernel_size=3,
                strides=2,
                padding='reverse_causal',
                name='conv',
            ),
            num_groups=3,
            name='parallel_channels',
        ).make(),
        valid_x,
    )
    state = layer.get_initial_state(2, valid_x.channel_spec, training=False)
    for bad_x in (
        self.random_sequence(2, 12),
        self.random_sequence(2, 12, 8),
    ):
      with self.assertRaises(ValueError):
        layer.layer(bad_x, training=False)
      with self.assertRaises(ValueError):
        layer.layer_with_emits(bad_x, training=False)
      with self.assertRaises(ValueError):
        layer.step(bad_x, state, training=False)
      with self.assertRaises(ValueError):
        layer.step_with_emits(bad_x, state, training=False)

  def test_emits_and_values(self):
    x_np = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    m_np = np.array([[True, True, False], [False, True, True]], dtype=bool)
    x = self.sl.Sequence(self.xp.array(x_np), self.xp.array(m_np))
    pc = self.init_layer(
        self.sl.ParallelChannels.Config(
            self.sl.Scale.Config(2.5),
            num_groups=2,
            combination=self.sl.CombinationMode.CONCAT,
        ).make(),
        x,
    )
    y, emits = pc.layer_with_emits(x, training=False)
    self.assertEqual(emits, ((), ()))
    expected = np.where(m_np[..., None], 2.5 * x_np, 0.0)
    np.testing.assert_allclose(
        _to_np_f64(self.xp, y.mask_invalid().values), expected, atol=1e-6
    )
