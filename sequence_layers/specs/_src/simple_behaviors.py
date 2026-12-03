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
"""Behavior tests for the simple layers module.

Backend-specific test files inherit from these tests. Expected values come from
NumPy references, independent of the backends under test.
"""

import fractions
import itertools
import math
from typing import Any, override
from unittest import mock

from absl import logging
from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import simple as simple_spec

SequenceLayerTest = test_utils_spec.SequenceLayerTest


def _np(v: Any) -> np.ndarray:
  """Converts a backend array to a NumPy array."""
  return np.asarray(v)


def _np_sigmoid(v: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-v))


def _np_softmax(v: np.ndarray, axis: int = -1) -> np.ndarray:
  e = np.exp(v - np.max(v, axis=axis, keepdims=True))
  return e / np.sum(e, axis=axis, keepdims=True)


def _np_gelu(v: np.ndarray, approximate: bool) -> np.ndarray:
  v = v.astype(np.float64)
  if approximate:
    inner = math.sqrt(2.0 / math.pi) * (v + 0.044715 * v**3)
    return 0.5 * v * (1.0 + np.tanh(inner))
  return 0.5 * v * (1.0 + np.vectorize(math.erf)(v / math.sqrt(2.0)))


# Pointwise cases: (name, layer, NumPy reference, preserves MaskedSequence).
_POINTWISE_CASES = (
    ('Abs', lambda sl: sl.Abs, np.abs, True),
    (
        'Elu',
        lambda sl: sl.Elu,
        lambda v: np.where(v > 0, v, np.exp(v) - 1.0),
        False,
    ),
    ('Exp', lambda sl: sl.Exp, np.exp, False),
    (
        'LeakyRelu',
        lambda sl: sl.LeakyRelu,
        lambda v: np.where(v >= 0, v, 0.01 * v),
        True,
    ),
    ('Log', lambda sl: sl.Log, np.log, True),
    ('Relu', lambda sl: sl.Relu, lambda v: np.maximum(v, 0.0), True),
    ('Sigmoid', lambda sl: sl.Sigmoid, _np_sigmoid, False),
    ('Softmax', lambda sl: sl.Softmax, _np_softmax, False),
    ('Softplus', lambda sl: sl.Softplus, lambda v: np.logaddexp(0.0, v), False),
    ('Swish', lambda sl: sl.Swish, lambda v: v * _np_sigmoid(v), True),
    ('Tanh', lambda sl: sl.Tanh, np.tanh, True),
)


class _BroadcastingTest(SequenceLayerTest):
  """Shared tests for Scale and Add, which broadcast a parameter."""

  def make_config(self, parameter: Any, name: str | None = None) -> Any:
    raise NotImplementedError()

  def reference(self, v: np.ndarray, parameter: Any) -> np.ndarray:
    raise NotImplementedError()

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 5, 9),))
  def test_scalar(self, shape):
    x = self.random_sequence(*shape)
    l = self.make_config(-2.0, name='broadcasting').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'broadcasting')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    y_expected = x.apply_values(lambda v: self.reference(_np(v), -2.0))
    self.assertSequencesClose(y, y_expected.mask_invalid())

  @parameterized.parameters(((2, 13, 5),), ((2, 13, 9, 5),))
  def test_ndarray(self, shape):
    x = self.random_sequence(*shape)
    parameter = np.arange(5, dtype=np.float32)
    l = self.make_config(parameter, name='broadcasting').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'broadcasting')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    y_expected = x.apply_values(lambda v: self.reference(_np(v), parameter))
    self.assertSequencesClose(y, y_expected.mask_invalid())

  def test_broadcast(self):
    x = self.random_sequence(2, 3, 5, 1)
    l = self.make_config(np.ones((5, 9))).make()
    l = self.init_layer(l, x)

    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 9))
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.values.shape, (2, 3, 5, 9))
    self.assertEmpty(self.get_variables(l))

  def test_too_many_dims(self):
    x = self.random_sequence(2, 3, 5, 1)
    l = self.make_config(np.ones((5, 5, 5))).make()
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_broadcast_failure(self):
    x = self.random_sequence(2, 3, 5, 9)
    l = self.make_config(np.ones((5,))).make()
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_config_copy(self):
    for parameter in (-2.0, np.array([1.0, 2.0], dtype=np.float32)):
      config = self.make_config(parameter)
      self.assertEqual(config.copy(), config)
      self.assertEqual(hash(config.copy()), hash(config))
      renamed = config.copy(name='copied')
      self.assertEqual(renamed.name, 'copied')
      self.assertEqual(renamed.copy(name=None), config)


class ScaleTest(_BroadcastingTest):
  """Tests Scale."""

  @override
  def make_config(self, parameter: Any, name: str | None = None) -> Any:
    return self.sl.Scale.Config(scale=parameter, name=name)

  @override
  def reference(self, v: np.ndarray, parameter: Any) -> np.ndarray:
    return v * parameter

  def test_preserves_dtype(self):
    x = self.random_sequence(2, 3, 5, dtype=self.xp.int32)
    l = self.sl.Scale.Config(scale=2.5).make()
    l = self.init_layer(l, x)
    y = l.layer(x, training=False)
    # The scale is cast to the input dtype (2.5 -> 2) before multiplying.
    self.assertEqual(y.dtype, self.xp.int32)
    self.assertAllEqual(y.values, _np(x.values) * 2)


class AddTest(_BroadcastingTest):
  """Tests Add."""

  @override
  def make_config(self, parameter: Any, name: str | None = None) -> Any:
    return self.sl.Add.Config(shift=parameter, name=name)

  @override
  def reference(self, v: np.ndarray, parameter: Any) -> np.ndarray:
    return v + parameter


class GatedUnitTest(SequenceLayerTest):
  """Tests GatedUnit, GatedLinearUnit, and GatedTanhUnit."""

  def test_defaults(self):
    sl = self.sl
    self.assertConfigDefaults(sl.GatedLinearUnit.Config, {'name': None})
    self.assertConfigDefaults(sl.GatedTanhUnit.Config, {'name': None})
    self.assertConfigDefaults(
        sl.GatedUnit.Config,
        {
            'feature_activation': None,
            'gate_activation': None,
            'name': None,
            'interleave': False,
        },
        feature_activation=None,
        gate_activation=None,
    )

  @parameterized.parameters(((2, 13, 6),), ((2, 13, 5, 10),))
  def test_gated_activation(self, shape):
    sl = self.sl
    configs = (
        sl.GatedUnit.Config(None, None),  # Bilinear
        sl.GatedUnit.Config(None, self.nn.swish),  # SwiGLU
        sl.GatedUnit.Config(None, self.nn.gelu),  # GeGLU
        sl.GatedUnit.Config(lambda x: x, None),  # Bilinear
        sl.GatedUnit.Config(self.nn.swish, self.nn.tanh),
        sl.GatedUnit.Config(None, None, interleave=True),
        sl.GatedUnit.Config(None, self.nn.swish, interleave=True),
        sl.GatedUnit.Config(self.nn.swish, self.nn.tanh, interleave=True),
        sl.GatedTanhUnit.Config(),
        sl.GatedLinearUnit.Config(),
    )
    for config in configs:
      with self.subTest(str(config)):
        x = self.random_sequence(*shape)
        l = config.make()
        l = self.init_layer(l, x)

        self.assertEqual(l.block_size, 1)
        self.assertEqual(l.output_ratio, 1)
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            shape[2:-1] + (shape[-1] // 2,),
        )
        self.verify_contract(l, x, training=True)
        self.assertEmpty(self.get_variables(l))

  @parameterized.named_parameters(
      (
          'GatedLinearUnit',
          lambda sl: sl.GatedLinearUnit,
          lambda f: f,
          _np_sigmoid,
      ),
      ('GatedTanhUnit', lambda sl: sl.GatedTanhUnit, np.tanh, _np_sigmoid),
  )
  def test_named_gated_units(self, layer_fn, feature_fn, gate_fn):
    x = self.random_sequence(2, 13, 6)
    l = layer_fn(self.sl).Config(name='gated').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.name, 'gated')
    y = l.layer(x, training=False)

    def reference(v):
      feature, gate = np.split(_np(v), 2, axis=-1)
      return feature_fn(feature) * gate_fn(gate)

    y_expected = x.apply_values(reference).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(((2, 5, 8),), ((2, 5, 3, 8),))
  def test_interleave(self, shape):
    x_cont = self.random_sequence(*shape, random_mask=True)
    v_cont = _np(x_cont.values)
    feature, gate = np.split(v_cont, 2, axis=-1)
    v_int = np.stack([feature, gate], axis=-1).reshape(shape)
    x_int = self.sl.Sequence(
        self.xp.array(v_int, dtype=x_cont.dtype), x_cont.mask
    )
    l_cont = self.init_layer(
        self.sl.GatedUnit.Config(
            self.nn.tanh, self.nn.sigmoid, interleave=False
        ).make(),
        x_cont,
    )
    l_int = self.init_layer(
        self.sl.GatedUnit.Config(
            self.nn.tanh, self.nn.sigmoid, interleave=True
        ).make(),
        x_int,
    )
    y_cont = l_cont.layer(x_cont, training=False).mask_invalid()
    y_int = l_int.layer(x_int, training=False).mask_invalid()
    self.assertSequencesClose(y_int, y_cont, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(False, True)
  def test_invalid_input_shapes(self, interleave):
    l = self.sl.GatedUnit.Config(
        None, self.nn.swish, interleave=interleave
    ).make()
    for bad_shape in ((2, 5), (2, 5, 3), (2, 5, 4, 7)):
      x = self.random_sequence(*bad_shape)
      bound = self.init_layer(l, x, bind_only=True)
      with self.assertRaises(ValueError):
        bound.get_output_shape_for_sequence(x)
      with self.assertRaises(ValueError):
        bound.layer(x, training=False)

  def test_odd_channels_raises(self):
    l = self.sl.GatedLinearUnit.Config().make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.get_output_shape((0,))

  def test_non_floating_dtype_raises(self):
    sl = self.sl
    for config in (
        sl.GatedLinearUnit.Config(),
        sl.GatedTanhUnit.Config(),
        sl.GatedUnit.Config(None, self.nn.swish),
        sl.GatedUnit.Config(self.nn.tanh, None),
    ):
      for bad_dtype in (self.xp.int32, self.xp.bool_):
        x = sl.Sequence.from_values(self.xp.zeros((2, 3, 6), dtype=bad_dtype))
        l = self.init_layer(config.make(), x, bind_only=True)
        with self.assertRaises(ValueError):
          l.get_output_dtype(bad_dtype)
        with self.assertRaises(ValueError):
          l.layer(x, training=False)

    for interleave in (False, True):
      bilinear = sl.GatedUnit.Config(None, None, interleave=interleave)
      x_bool = sl.Sequence.from_values(
          self.xp.zeros((2, 3, 6), dtype=self.xp.bool_)
      )
      l_bool = self.init_layer(bilinear.make(), x_bool, bind_only=True)
      with self.assertRaises(ValueError):
        l_bool.get_output_dtype(self.xp.bool_)
      with self.assertRaises(ValueError):
        l_bool.layer(x_bool, training=False)

      x_int = sl.Sequence.from_values(
          self.xp.zeros((2, 3, 6), dtype=self.xp.int32)
      )
      l_int = self.init_layer(bilinear.make(), x_int, bind_only=True)
      self.assertEqual(l_int.get_output_dtype(self.xp.int32), self.xp.int32)
      self.assertEqual(l_int.layer(x_int, training=False).dtype, self.xp.int32)


class DropoutTest(SequenceLayerTest):
  """Tests Dropout's inference behavior; training is backend-specific."""

  def test_defaults(self):
    self.assertConfigDefaults(
        self.sl.Dropout.Config, {'rate': 0.0, 'broadcast_dims': ()}
    )

  def test_dropout_inference(self):
    l = self.sl.Dropout.Config(rate=0.5).make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))
    # In inference, dropout is the identity.
    self.assertSequencesEqual(y, x)

  def test_apply_dropout_inference(self):
    l = self.sl.Dropout.Config(rate=0.5).make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x)
    y = l.apply_dropout(x.values, training=False)
    self.assertAllEqual(y, x.values)
    # Attention layers forward their constants; base Dropout ignores them.
    y_const = l.apply_dropout(
        x.values, training=False, constants={'alpha': self.xp.array(0.5)}
    )
    self.assertAllEqual(y_const, x.values)

  def test_layer_forwards_constants(self):
    dropout_cls: Any = self.sl.Dropout
    seen_training: list[bool] = []

    class ScalingDropout(dropout_cls):
      """Dropout subclass that scales values by `constants['scale']`."""

      def apply_dropout(
          self, x: Any, training: bool, constants: Any = None
      ) -> Any:
        seen_training.append(training)
        if constants is None or 'scale' not in constants:
          raise ValueError('Missing scale constant.')
        return x * constants['scale']

    x = self.random_sequence(2, 3, 5)
    layer = self.init_layer(
        ScalingDropout(self.sl.Dropout.Config(rate=0.5)), x, bind_only=True
    )
    constants = {'scale': self.xp.array(3.0, dtype=x.dtype)}

    y_eval = layer.layer(x, training=False, constants=constants)
    self.assertAllClose(y_eval.values, _np(x.values) * 3.0)
    y_train = layer.layer(x, training=True, constants=constants)
    self.assertAllClose(y_train.values, _np(x.values) * 3.0)
    y_step, _ = layer.step(x, (), training=False, constants=constants)
    self.assertAllClose(y_step.values, _np(x.values) * 3.0)
    self.assertEqual(seen_training, [False, True, False])

    with self.assertRaisesRegex(ValueError, 'Missing scale constant'):
      layer.layer(x, training=False)

  @parameterized.parameters(-0.1, -1.0, 1.01, 1.5)
  def test_invalid_rate_raises(self, rate):
    with self.assertRaises(ValueError):
      self.sl.Dropout.Config(rate=rate)


class FlattenTest(SequenceLayerTest):
  """Tests Flatten."""

  @parameterized.parameters(((2, 3, 5),), ((2, 3, 5, 9),), ((2, 3, 5, 9, 2),))
  def test_flatten(self, shape):
    x = self.random_sequence(*shape)
    l = self.sl.Flatten.Config(name='flatten').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    num_elements = math.prod(shape[2:])
    self.assertEqual(l.get_output_shape_for_sequence(x), (num_elements,))
    self.assertEqual(l.name, 'flatten')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    y_expected = x.apply_values(
        lambda v: np.reshape(_np(v), shape[:2] + (num_elements,))
    )
    self.assertSequencesEqual(y, y_expected)


class ReshapeTest(SequenceLayerTest):
  """Tests Reshape."""

  @parameterized.parameters(
      ((2, 3, 5), (1, 5, 1)),
      ((2, 3, 5, 9), (3, 3, 5)),
      ((2, 3, 1), ()),
      ((2, 3), (1,)),
  )
  def test_reshape(self, shape, output_shape):
    x = self.random_sequence(*shape)
    l = self.sl.Reshape.Config(output_shape, name='reshape').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'reshape')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    y_expected = x.apply_values(
        lambda v: np.reshape(_np(v), shape[:2] + output_shape)
    )
    self.assertSequencesEqual(y, y_expected)

  def test_wrong_shape(self):
    l = self.sl.Reshape.Config([4], name='reshape').make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x, bind_only=True)

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  @parameterized.parameters(((0,),), ((-1,),), ((2, 0),), ((-1, 4),), ([2, 0],))
  def test_non_positive_output_shape_raises(self, output_shape):
    with self.assertRaises(ValueError):
      self.sl.Reshape.Config(output_shape)


class ExpandDimsTest(SequenceLayerTest):
  """Tests ExpandDims."""

  def test_basic(self):
    x = self.random_sequence(2, 3, 4)
    l = self.sl.ExpandDims.Config(axis=-1, name='expand_dims').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.name, 'expand_dims')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))
    self.assertEqual(y.values.shape, (2, 3, 4, 1))
    self.assertAllEqual(y.values, _np(x.values)[..., np.newaxis])

  def test_multiple_axes(self):
    # Axes (0, 2) map [b, t, c, d] to [b, t, 1, c, 1, d].
    x = self.random_sequence(2, 3, 4, 5)
    l = self.sl.ExpandDims.Config(axis=(0, 2)).make()
    l = self.init_layer(l, x)

    self.assertEqual(l.get_output_shape_for_sequence(x), (1, 4, 1, 5))
    y = self.verify_contract(l, x, training=False)
    self.assertAllEqual(y.values, np.reshape(_np(x.values), (2, 3, 1, 4, 1, 5)))

  def test_output_shape(self):
    l = self.sl.ExpandDims.Config(axis=0, name='expand_dims').make()
    self.assertEqual(l.get_output_shape((4, 8)), (1, 4, 8))

  def test_invalid_axis(self):
    l = self.sl.ExpandDims.Config(axis=3).make()
    with self.assertRaises(ValueError):
      l.get_output_shape((4, 8))

  # Expected channel shapes follow np.expand_dims, where negative axes index
  # the output channel shape.
  @parameterized.parameters(
      ((1, 2, 3, 4), 0, (1, 3, 4)),
      ((1, 2, 3, 4), -1, (3, 4, 1)),
      ((1, 2, 3, 4), (0, -2), (1, 3, 1, 4)),
      ((1, 2, 3, 4), (0, -3), (1, 1, 3, 4)),
      ((1, 2, 3, 4), (0, -1), (1, 3, 4, 1)),
      ((1, 2, 3, 4), [2, 0], (1, 3, 1, 4)),
      ((1, 2), 0, (1,)),
      ((1, 2), -1, (1,)),
      ((1, 2), (), ()),
  )
  def test_axes(self, shape, axis, expected_channel_shape):
    x = self.random_sequence(*shape)
    l = self.sl.ExpandDims.Config(axis=axis).make()
    l = self.init_layer(l, x)

    self.assertEqual(l.get_output_shape_for_sequence(x), expected_channel_shape)
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.channel_shape, expected_channel_shape)

  @parameterized.parameters(
      ((1, 2, 3, 4), 3),
      ((1, 2, 3, 4), -4),
      ((1, 2, 3, 4), (0, 0)),
      ((1, 2, 3, 4), (0, -4)),
      ((1, 2, 3, 4), (-1, 3)),
  )
  def test_invalid_axes(self, shape, axis):
    l = self.sl.ExpandDims.Config(axis=axis).make()
    x = self.random_sequence(*shape)
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)


class TransposeTest(SequenceLayerTest):
  """Tests Transpose."""

  @parameterized.parameters(
      ((2, 3, 4, 5), (2, 3), (4, 5)),
      ((2, 3, 4, 5, 6), (4, 2, 3), (6, 4, 5)),
      ((2, 3, 1, 2, 3), None, (3, 2, 1)),
      ((2, 3), (), ()),
      ((2, 3), None, ()),
  )
  def test_transpose(self, input_shape, axes, output_shape):
    x = self.random_sequence(*input_shape)
    l = self.sl.Transpose.Config(axes=axes, name='transpose').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'transpose')

    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    if axes is None:
      axes = tuple(range(2, len(input_shape)))[::-1]
    y_expected = x.apply_values(lambda v: np.transpose(_np(v), (0, 1) + axes))
    self.assertSequencesEqual(y, y_expected)

  @parameterized.parameters(
      ((2, 3), (2,)),
      ((2, 3, 4, 5, 6), (2, 2, 3)),
      ((2, 3, 4, 5), (5, 4)),
  )
  def test_wrong_axes(self, input_shape, axes):
    l = self.sl.Transpose.Config(axes=axes, name='transpose').make()
    x = self.random_sequence(*input_shape)
    l = self.init_layer(l, x, bind_only=True)

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  @parameterized.parameters((0, 2), (3, 1))
  def test_transpose_batch_or_time_raises(self, *axes):
    with self.assertRaises(ValueError):
      self.sl.Transpose.Config(axes=axes)


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests that the backend exposes the simple layers in the ModuleSpec."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: simple_spec.ModuleSpec}


class IdentityTest(SequenceLayerTest):
  """Tests Identity."""

  def test_defaults(self):
    self.assertConfigDefaults(self.sl.Identity.Config, {'name': None})

  @parameterized.parameters(((2, 3, 5),), ((2, 3, 5, 9),))
  def test_identity(self, shape):
    x = self.random_sequence(*shape)
    l = self.sl.Identity.Config(name='identity').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'identity')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))
    self.assertSequencesEqual(y, x)


class OneHotTest(SequenceLayerTest):
  """Tests OneHot."""

  @parameterized.parameters(((1, 2, 3),), ((2, 3, 5, 9),), ((2, 3, 5, 9, 2),))
  def test_one_hot(self, shape):
    depth = 4
    l = self.sl.OneHot.Config(depth, name='one_hot').make()
    x = self.random_sequence(*shape, dtype=self.xp.int32, low=0, high=depth - 1)
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:] + (depth,))
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.float32)
    self.assertEqual(l.name, 'one_hot')

    l = self.init_layer(l, x)

    y = self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=0,
        # Integer tensors have no gradient to test.
        test_gradients=False,
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    )
    self.assertEmpty(self.get_variables(l))
    mask = _np(x.mask).astype(np.float32)
    self.assertAllEqual(
        y.mask_invalid().values, (np.eye(depth)[_np(x.values)].T * mask.T).T
    )

  def test_non_integer_input_raises(self):
    l = self.sl.OneHot.Config(4).make()
    with self.assertRaises(ValueError):
      l.get_output_dtype(self.xp.float32)

  @parameterized.parameters(0, -1, -4)
  def test_non_positive_depth_raises(self, depth):
    with self.assertRaises(ValueError):
      self.sl.OneHot.Config(depth)

  def test_compute_dtype(self):
    depth = 4
    l = self.sl.OneHot.Config(depth, compute_dtype=self.xp.float16).make()
    x = self.random_sequence(
        2, 3, 5, dtype=self.xp.int32, low=0, high=depth - 1
    )
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.float16)
    l = self.init_layer(l, x)
    y = l.layer(x, training=False)
    self.assertEqual(y.dtype, self.xp.float16)
    mask = _np(x.mask).astype(np.float16)
    expected = (np.eye(depth, dtype=np.float16)[_np(x.values)].T * mask.T).T
    self.assertAllEqual(y.mask_invalid().values, expected)

  def test_out_of_range_indices(self):
    depth = 3
    values = self.xp.array(np.array([[[-1, 0, 2, 3]]], dtype=np.int32))
    mask = self.xp.array(np.ones((1, 1), dtype=np.bool_))
    x = self.sl.Sequence(values, mask)
    l = self.init_layer(self.sl.OneHot.Config(depth).make(), x)
    y = l.layer(x, training=False)
    expected = np.array(
        [[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]]]
    )
    self.assertAllEqual(y.values, expected)


class EmbeddingTest(SequenceLayerTest):
  """Tests Embedding."""

  def test_defaults(self):
    self.assertConfigDefaults(
        self.sl.Embedding.Config,
        {'dimension': 10, 'num_embeddings': 100, 'compute_dtype': None},
        dimension=10,
        num_embeddings=100,
    )

  @parameterized.parameters(((1, 2, 3),), ((2, 3, 5, 9),), ((2, 3, 5, 9, 2),))
  def test_embedding(self, shape):
    dimension, num_embeddings = 8, 5
    l = self.sl.Embedding.Config(
        dimension=dimension, num_embeddings=num_embeddings
    ).make()
    x = self.random_sequence(
        *shape, dtype=self.xp.int32, low=0, high=num_embeddings - 1
    )

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(
        l.get_output_shape_for_sequence(x), shape[2:] + (dimension,)
    )
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.float32)

    l = self.init_layer(l, x)
    self.verify_contract(
        l,
        x,
        training=False,
        # Integer tensors have no gradient to test.
        test_gradients=False,
        # Receptive field test is not supported for integers.
        test_receptive_field=False,
    )

  def test_embedding_init(self):
    dimension, num_embeddings = 3, 4
    table = np.arange(num_embeddings * dimension, dtype=np.float32)
    table = table.reshape(num_embeddings, dimension) / 10.0
    xp = self.xp

    def embedding_init(key, shape, dtype=None):
      del key
      self.assertEqual(tuple(shape), (num_embeddings, dimension))
      return xp.array(table, dtype=dtype)

    l = self.sl.Embedding.Config(
        dimension=dimension,
        num_embeddings=num_embeddings,
        embedding_init=embedding_init,
    ).make()
    x = self.random_sequence(
        2, 5, dtype=self.xp.int32, low=0, high=num_embeddings
    )
    l = self.init_layer(l, x)

    y = self.verify_contract(
        l, x, training=False, test_gradients=False, test_receptive_field=False
    )
    y_expected = x.apply_values(lambda v: np.take(table, _np(v), axis=0))
    self.assertSequencesClose(y, y_expected.mask_invalid())

  def test_non_integer_input_raises(self):
    l = self.sl.Embedding.Config(dimension=3, num_embeddings=4).make()
    with self.assertRaises(ValueError):
      l.get_output_dtype(self.xp.float32)

  @parameterized.parameters((0, 4), (-1, 4), (4, 0), (4, -1))
  def test_non_positive_dims_raises(self, dimension, num_embeddings):
    with self.assertRaises(ValueError):
      self.sl.Embedding.Config(
          dimension=dimension, num_embeddings=num_embeddings
      )


class PointwiseMathTest(SequenceLayerTest):
  """Tests the pointwise activation layers."""

  def test_defaults(self):
    sl = self.sl
    for layer_cls, defaults in (
        (sl.Abs, {'name': None}),
        (sl.Elu, {'alpha': 1.0, 'name': None}),
        (sl.Exp, {'name': None}),
        (sl.Gelu, {'approximate': True, 'name': None}),
        (sl.LeakyRelu, {'negative_slope': 0.01, 'name': None}),
        (sl.Log, {'name': None}),
        (sl.Relu, {'name': None}),
        (sl.Sigmoid, {'name': None}),
        (sl.Softmax, {'axis': -1, 'name': None}),
        (sl.Softplus, {'name': None}),
        (sl.Swish, {'name': None}),
        (sl.Tanh, {'name': None}),
    ):
      with self.subTest(layer_cls.__name__):
        self.assertConfigDefaults(layer_cls.Config, defaults)

  @parameterized.named_parameters(*_POINTWISE_CASES)
  def test_pointwise_math(self, layer_fn, reference, preserves_masked):
    batch_size, time, channels = 2, 10, 4
    layer_cls = layer_fn(self.sl)
    x = self.random_sequence(batch_size, time, channels, high_length=time)
    if layer_cls is self.sl.Log:
      # Only pass positive values to log to avoid NaNs while keeping x masked.
      x = x.apply_values_masked(self.xp.abs)
    l = layer_cls.Config(name='test').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (channels,))
    self.assertEqual(l.name, 'test')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))
    y_layer = l.layer(x, training=False)
    self.assertEqual(
        isinstance(y_layer, self.sl.MaskedSequence), preserves_masked
    )
    if preserves_masked:
      invalid_values = _np(y_layer.values)[~_np(y_layer.mask)]
      self.assertAllEqual(invalid_values, np.zeros_like(invalid_values))
    # Log of the zeros at invalid timesteps is -inf; they are masked below.
    with np.errstate(divide='ignore'):
      y_expected = x.apply_values(lambda v: reference(_np(v))).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  def test_abs_complex(self):
    x = self.random_sequence(2, 10, 4, dtype=self.xp.complex64)
    l = self.sl.Abs.Config(name='abs').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.float32)
    y = self.verify_contract(l, x, training=False)
    self.assertEqual(y.dtype, self.xp.float32)
    y_expected = x.apply_values(lambda v: np.abs(_np(v))).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(True, False)
  def test_gelu(self, approximate):
    x = self.random_sequence(2, 10, 4)
    l = self.sl.Gelu.Config(approximate=approximate, name='gelu').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.name, 'gelu')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))
    y_expected = x.apply_values(
        lambda v: _np_gelu(_np(v), approximate)
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  def test_gelu_approximation_differs(self):
    # Negative control for test_gelu: the two GELU forms differ by up to ~5e-4.
    x = self.random_sequence(2, 10, 4)
    y_exact = self.sl.Gelu.Config(approximate=False).make()
    y_approx = self.sl.Gelu.Config(approximate=True).make()
    y_exact = self.init_layer(y_exact, x).layer(x, training=False)
    y_approx = self.init_layer(y_approx, x).layer(x, training=False)
    self.assertSequencesNotClose(y_exact, y_approx, atol=1e-5, rtol=1e-5)

  def test_leaky_relu_negative_slope(self):
    x = self.random_sequence(2, 8, 4)
    l = self.init_layer(self.sl.LeakyRelu.Config(negative_slope=0.2).make(), x)
    y = self.verify_contract(l, x, training=False)
    y_expected = x.apply_values(
        lambda v: np.where(_np(v) >= 0, _np(v), 0.2 * _np(v))
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  def test_elu_alpha(self):
    x = self.random_sequence(2, 8, 4)
    l = self.init_layer(self.sl.Elu.Config(alpha=2.5).make(), x)
    y = self.verify_contract(l, x, training=False)
    y_expected = x.apply_values(
        lambda v: np.where(
            _np(v) > 0, _np(v), 2.5 * (np.exp(np.minimum(_np(v), 0.0)) - 1.0)
        )
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(-1, -2, 2, 3)
  def test_softmax_axis(self, axis):
    batch_size, time, channels, channels2 = 2, 10, 4, 3
    x = self.random_sequence(batch_size, time, channels, channels2)
    l = self.sl.Softmax.Config(axis=axis, name='test').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (channels, channels2))
    self.assertEqual(l.name, 'test')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    y_expected = x.apply_values(
        lambda v: _np_softmax(_np(v), axis=axis)
    ).mask_invalid()
    self.assertSequencesClose(y, y_expected, atol=1e-5, rtol=1e-5)

  @parameterized.parameters(
      ((2, 10, 4), -2),
      ((2, 10, 4), -3),
      ((2, 10, 4), -4),
      ((2, 10, 4), 0),
      ((2, 10, 4), 1),
      ((2, 10, 4), 3),
      ((2, 10, 4), 5),
      ((2, 10), -1),
      ((2, 10), 2),
  )
  def test_softmax_axis_invalid(self, shape, axis):
    x = self.random_sequence(*shape)
    l = self.init_layer(
        self.sl.Softmax.Config(axis=axis, name='test').make(),
        x,
        bind_only=True,
    )

    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)
    with self.assertRaises(ValueError):
      l.fn(x.values, x.mask)

  @parameterized.named_parameters(
      ('Elu', lambda sl: sl.Elu),
      ('Exp', lambda sl: sl.Exp),
      ('Gelu', lambda sl: sl.Gelu),
      ('LeakyRelu', lambda sl: sl.LeakyRelu),
      ('Log', lambda sl: sl.Log),
      ('Sigmoid', lambda sl: sl.Sigmoid),
      ('Softmax', lambda sl: sl.Softmax),
      ('Softplus', lambda sl: sl.Softplus),
      ('Swish', lambda sl: sl.Swish),
      ('Tanh', lambda sl: sl.Tanh),
  )
  def test_non_floating_dtype_raises(self, layer_fn):
    layer_cls = layer_fn(self.sl)
    for bad_dtype in (self.xp.int32, self.xp.bool_):
      x = self.sl.Sequence.from_values(
          self.xp.zeros((2, 3, 4), dtype=bad_dtype)
      )
      l = self.init_layer(layer_cls.Config().make(), x, bind_only=True)
      with self.assertRaises(ValueError):
        l.get_output_dtype(bad_dtype)
      with self.assertRaises(ValueError):
        l.layer(x, training=False)

  @parameterized.named_parameters(
      ('Elu', lambda sl: sl.Elu),
      ('Gelu', lambda sl: sl.Gelu),
      ('LeakyRelu', lambda sl: sl.LeakyRelu),
      ('Sigmoid', lambda sl: sl.Sigmoid),
      ('Softmax', lambda sl: sl.Softmax),
      ('Softplus', lambda sl: sl.Softplus),
      ('Swish', lambda sl: sl.Swish),
  )
  def test_real_floating_only_rejects_complex(self, layer_fn):
    layer_cls = layer_fn(self.sl)
    x = self.sl.Sequence.from_values(
        self.xp.zeros((2, 3, 4), dtype=self.xp.complex64)
    )
    l = self.init_layer(layer_cls.Config().make(), x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_dtype(self.xp.complex64)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_relu_dtype_validation(self):
    x_int = self.sl.Sequence.from_values(
        self.xp.zeros((2, 3, 4), dtype=self.xp.int32)
    )
    l_int = self.init_layer(self.sl.Relu.Config().make(), x_int, bind_only=True)
    self.assertEqual(l_int.get_output_dtype(self.xp.int32), self.xp.int32)
    self.assertEqual(l_int.layer(x_int, training=False).dtype, self.xp.int32)

    for bad_dtype in (self.xp.bool_, self.xp.complex64):
      x_bad = self.sl.Sequence.from_values(
          self.xp.zeros((2, 3, 4), dtype=bad_dtype)
      )
      l_bad = self.init_layer(
          self.sl.Relu.Config().make(), x_bad, bind_only=True
      )
      with self.assertRaises(ValueError):
        l_bad.get_output_dtype(bad_dtype)
      with self.assertRaises(ValueError):
        l_bad.layer(x_bad, training=False)


class CastTest(SequenceLayerTest):
  """Tests Cast."""

  @parameterized.named_parameters(
      ('float16', (2, 3, 5), lambda xp: xp.float16, np.float16),
      ('int32', (2, 3, 5, 9), lambda xp: xp.int32, np.int32),
  )
  def test_cast(self, shape, dtype_fn, np_dtype):
    target_dtype = dtype_fn(self.xp)
    x = self.random_sequence(*shape, dtype=self.xp.float32)
    l = self.sl.Cast.Config(target_dtype, name='cast').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), shape[2:])
    self.assertEqual(l.name, 'cast')

    is_float = np.issubdtype(np_dtype, np.inexact)
    y = self.verify_contract(
        l,
        x,
        training=False,
        padding_invariance_pad_value=np.nan if is_float else 32768,
        test_receptive_field=is_float,
    )
    self.assertEmpty(self.get_variables(l))
    self.assertEqual(l.get_output_dtype(x.dtype), target_dtype)
    self.assertEqual(y.values.dtype, target_dtype)
    y_expected = x.apply_values(lambda v: _np(v).astype(np_dtype))
    self.assertSequencesClose(y, y_expected, atol=1e-3, rtol=1e-3)


class LambdaTest(SequenceLayerTest):
  """Tests Lambda."""

  @parameterized.parameters(True, False)
  def test_array_fn(self, mask_required: bool):
    def fn(v):
      if mask_required:
        # Change the masked status by adding 1.
        v = v + 1.0
      return v.reshape(v.shape + (1,)) > 0.5

    l = self.sl.Lambda.Config(
        fn,
        mask_required=mask_required,
        expected_input_spec=self.sl.ChannelSpec((5,), self.xp.float32),
        name='lambda',
    ).make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x, bind_only=True)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    # Output spec reflects the changed shape and dtype.
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 1))
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.bool_)
    self.assertEqual(l.name, 'lambda')
    y = self.verify_contract(
        l,
        x,
        training=False,
        # Receptive field test is not supported for bools.
        test_receptive_field=False,
    )
    self.assertEmpty(self.get_variables(l))
    self.assertSequencesClose(y, x.apply_values(fn).mask_invalid())

  @parameterized.parameters(True, False)
  def test_sequence_fn(self, mask_required: bool):
    def fn(x):
      if mask_required:
        # Change the masked status by adding 1.
        x = x.apply_values(lambda v: v + 1.0)
      return x.apply_values_masked(lambda v: v.reshape(v.shape + (1,)) > 0.5)

    l = self.sl.Lambda.Config(
        fn,
        sequence_input=True,
        expected_input_spec=self.sl.ChannelSpec((5,), self.xp.float32),
        name='lambda',
    ).make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x, bind_only=True)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    # Output spec reflects the changed shape and dtype.
    self.assertEqual(l.get_output_shape_for_sequence(x), (5, 1))
    self.assertEqual(l.get_output_dtype(x.dtype), self.xp.bool_)
    self.assertEqual(l.name, 'lambda')
    y = self.verify_contract(
        l,
        x,
        training=False,
        # Receptive field test is not supported for bools.
        test_receptive_field=False,
    )
    self.assertEmpty(self.get_variables(l))
    self.assertSequencesClose(y, fn(x).mask_invalid())

  def test_invalid_input(self):
    """Input that does not match expected_input_spec raises ValueError."""

    def identity(v):
      return v

    x = self.random_sequence(2, 3, 6)
    l = self.sl.Lambda.Config(
        identity,
        expected_input_spec=self.sl.ChannelSpec((5,), self.xp.float32),
        name='lambda',
    ).make()
    l = self.init_layer(l, x, bind_only=True)
    expected_msg = r"self\.name='lambda', self\.config\.fn=.*identity"
    with self.assertRaisesRegex(ValueError, expected_msg):
      l.get_output_spec(x.channel_spec)
    with self.assertRaisesRegex(ValueError, expected_msg):
      l.get_output_shape(x.channel_shape)
    with self.assertRaisesRegex(ValueError, expected_msg):
      l.get_output_dtype(self.xp.int32)
    with self.assertRaisesRegex(ValueError, expected_msg):
      l.layer(x, training=False)

    l_no_validate = self.sl.Lambda.Config(
        identity,
        expected_input_spec=self.sl.ChannelSpec((5,), self.xp.float32),
        validate_input_spec=False,
        name='lambda_no_validate',
    ).make()
    l_no_validate = self.init_layer(l_no_validate, x, bind_only=True)
    output_spec = l_no_validate.get_output_spec(x.channel_spec)
    self.assertEqual(tuple(output_spec.shape), (6,))
    self.assertEqual(output_spec.dtype, x.dtype)
    y = l_no_validate.layer(x, training=False)
    self.assertSequencesClose(y, x.mask_invalid())

  def test_expected_input_spec_probing_with_dtype_change(self):
    """Probing get_output_shape/get_output_dtype honors expected_input_spec."""

    def int_only_to_float(v):
      if v.dtype != self.xp.int32:
        raise TypeError(f'Expected int32 input, got {v.dtype}')
      return v.astype(self.xp.float32)

    l = self.sl.Lambda.Config(
        int_only_to_float,
        expected_input_spec=self.sl.ChannelSpec((4,), self.xp.int32),
        name='int_to_float',
    ).make()
    x = self.random_sequence(2, 3, 4, dtype=self.xp.int32)
    l = self.init_layer(l, x, bind_only=True)

    # get_output_shape receives only the shape, so probing must use
    # expected_input_spec.dtype (int32) rather than defaulting to float32.
    self.assertEqual(l.get_output_shape((4,)), (4,))
    self.assertEqual(l.get_output_dtype(self.xp.int32), self.xp.float32)
    self.assertEqual(
        l.get_output_spec(x.channel_spec),
        self.sl.ChannelSpec((4,), self.xp.float32),
    )
    y = self.verify_contract(
        l, x, training=False, test_gradients=False, test_receptive_field=False
    )
    self.assertEqual(y.dtype, self.xp.float32)

  def test_invalid_fn(self):
    """Functions that change the batch or time shape are invalid."""
    l = self.sl.Lambda.Config(
        lambda v: v[:, :-1],
        expected_input_spec=self.sl.ChannelSpec((5,), self.xp.float32),
        name='lambda',
    ).make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)

  def test_missing_expected_input_spec_raises(self):
    l = self.sl.Lambda.Config(
        lambda v: v.reshape(v.shape + (1,)) > 0.0,
        expected_input_spec=None,
    ).make()
    out_spec = l.get_output_spec(self.sl.ChannelSpec((5,), self.xp.float32))
    self.assertEqual(tuple(out_spec.shape), (5, 1))
    self.assertEqual(out_spec.dtype, self.xp.bool_)
    with self.assertRaisesRegex(ValueError, 'expected_input_spec'):
      l.get_output_shape((5,))
    with self.assertRaisesRegex(ValueError, 'expected_input_spec'):
      l.get_output_dtype(self.xp.float32)

  def test_fn_exception_propagates(self):
    def broken_fn(v):
      del v
      raise RuntimeError('probe failure')

    l = self.sl.Lambda.Config(
        broken_fn,
        expected_input_spec=self.sl.ChannelSpec((5,), self.xp.float32),
    ).make()
    with self.assertRaisesRegex(RuntimeError, 'probe failure'):
      l.get_output_spec(self.sl.ChannelSpec((5,), self.xp.float32))
    with self.assertRaisesRegex(RuntimeError, 'probe failure'):
      l.get_output_shape((5,))
    with self.assertRaisesRegex(RuntimeError, 'probe failure'):
      l.get_output_dtype(self.xp.float32)


class CheckpointNameTest(SequenceLayerTest):
  """Tests CheckpointName's forward pass, the identity."""

  def test_basic(self):
    x = self.random_sequence(2, 3, 5)
    l = self.sl.CheckpointName.Config(
        checkpoint_name='test', name='checkpoint_name'
    ).make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'checkpoint_name')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))
    self.assertSequencesEqual(y, x)


class Downsample1DTest(SequenceLayerTest):
  """Tests Downsample1D."""

  @parameterized.parameters(((2, 3, 5), 2), ((2, 3, 5, 9), 3))
  def test_downsample1d(self, shape, rate):
    x = self.random_sequence(*shape)
    l = self.sl.Downsample1D.Config(rate, name='downsample_1d').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, rate)
    self.assertEqual(l.output_ratio, fractions.Fraction(1, rate))
    self.assertEqual(l.input_latency, 0)
    self.assertEqual(l.output_latency, 0)
    self.assertTrue(l.supports_step)
    self.assertEqual(l.name, 'downsample_1d')
    self.assertEmpty(self.get_variables(l))

    self.assertEqual(l.get_output_shape_for_sequence(x), x.channel_shape)
    y = self.verify_contract(l, x, training=False)
    self.assertAllEqual(y.values, _np(x.values)[:, ::rate])
    self.assertAllEqual(y.mask, _np(x.mask)[:, ::rate])

  @parameterized.parameters(0, -1, -2)
  def test_non_positive_rate_raises(self, rate):
    with self.assertRaises(ValueError):
      self.sl.Downsample1D.Config(rate)


class Upsample1DTest(SequenceLayerTest):
  """Tests Upsample1D."""

  @parameterized.parameters(((2, 3, 5), 2), ((2, 3, 5, 9), 3))
  def test_upsample1d(self, shape, rate):
    x = self.random_sequence(*shape)
    l = self.sl.Upsample1D.Config(rate, name='upsample_1d').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, rate)
    self.assertEqual(
        l.receptive_field_per_step, {s: (0, 0) for s in range(rate)}
    )
    self.assertTrue(l.supports_step)
    self.assertEqual(l.name, 'upsample_1d')
    self.assertEmpty(self.get_variables(l))

    self.assertEqual(l.get_output_shape_for_sequence(x), x.channel_shape)
    y = self.verify_contract(l, x, training=False)
    for i in range(rate):
      self.assertAllEqual(x.values, _np(y.values)[:, i::rate])
      self.assertAllEqual(x.mask, _np(y.mask)[:, i::rate])

  @parameterized.parameters(0, -1, -2)
  def test_non_positive_rate_raises(self, rate):
    with self.assertRaises(ValueError):
      self.sl.Upsample1D.Config(rate)


class Upsample2DTest(SequenceLayerTest):
  """Tests Upsample2D."""

  @parameterized.parameters(
      ((2, 3, 5, 9), (2, 1)), ((2, 3, 5, 9), (2, 3)), ((2, 3, 5, 9), (1, 3))
  )
  def test_upsample2d(self, shape, rate):
    x = self.random_sequence(*shape)
    l = self.sl.Upsample2D.Config(rate, name='upsample_2d').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, rate[0])
    self.assertEqual(
        l.receptive_field_per_step, {s: (0, 0) for s in range(rate[0])}
    )
    self.assertTrue(l.supports_step)
    self.assertEqual(l.name, 'upsample_2d')
    self.assertEmpty(self.get_variables(l))

    self.assertEqual(
        l.get_output_shape_for_sequence(x), (shape[2] * rate[1], shape[3])
    )
    y = self.verify_contract(l, x, training=False)
    for i, j in itertools.product(range(rate[0]), range(rate[1])):
      self.assertAllEqual(
          x.values, _np(y.values)[:, i :: rate[0], j :: rate[1]]
      )
    for i in range(rate[0]):
      self.assertAllEqual(x.mask, _np(y.mask)[:, i :: rate[0]])

  def test_int_rate(self):
    config = self.sl.Upsample2D.Config(2)
    self.assertEqual(config.rate, (2, 2))

  def test_wrong_rank_raises(self):
    l = self.sl.Upsample2D.Config((2, 2)).make()
    x = self.random_sequence(2, 3, 5)
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)

  @parameterized.parameters(0, -1, ((2, 0),), ((0, 2),), ((-1, 2),), ([2, 0],))
  def test_non_positive_rate_raises(self, rate):
    with self.assertRaises(ValueError):
      self.sl.Upsample2D.Config(rate)

  @parameterized.parameters(((4, 0),), ((4, -1),), ((-1, 4),))
  def test_non_positive_channel_shape_raises(self, input_shape):
    l = self.sl.Upsample2D.Config((2, 2)).make()
    x = self.random_sequence(2, 3, 4, 2)
    l = self.init_layer(l, x, bind_only=True)
    with self.assertRaises(ValueError):
      l.get_output_shape(input_shape)


class MaskInvalidTest(SequenceLayerTest):
  """Tests MaskInvalid."""

  def test_basic(self):
    x = self.random_sequence(2, 15, 5)
    l = self.sl.MaskInvalid.Config(name='mask_invalid').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), (5,))
    self.assertEqual(l.name, 'mask_invalid')
    self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    # Fill invalid timesteps with NaN; the layer zeroes them again.
    x_nan = x.mask_invalid(np.nan)
    self.assertNotIsInstance(x_nan, self.sl.MaskedSequence)
    y = l.layer(x_nan, training=False)
    self.assertIsInstance(y, self.sl.MaskedSequence)
    self.assertSequencesEqual(x.mask_invalid(), y)
    self.assertFalse(np.isnan(_np(y.values)).any())


class _Has:
  """A simple `HAS(v)` matcher that tests whether something has `v` in it."""

  def __init__(self, value):
    self._v = value

  @override
  def __eq__(self, o):
    return self._v in o

  @override
  def __ne__(self, o):
    return not self == o

  @override
  def __repr__(self):
    return f'<HAS({self._v!r})>'


class _Not:
  """Negates a matcher."""

  def __init__(self, matcher):
    self._matcher = matcher

  @override
  def __eq__(self, o):
    return self._matcher != o

  @override
  def __ne__(self, o):
    return not self == o

  @override
  def __repr__(self):
    return f'<NOT({self._matcher!r})>'


class LoggingTest(SequenceLayerTest):
  """Tests Logging."""

  def test_defaults(self):
    self.assertConfigDefaults(
        self.sl.Logging.Config, {'prefix': '', 'dump_tensors': False}
    )

  @mock.patch.object(logging, 'info', wraps=logging.info)
  def test_logs_tensors(self, mock_logger):
    x = self.sl.Sequence.from_values(self.xp.array([[1.414, 2, 3, 4]]))
    state = self.sl.Sequence.from_values(self.xp.array([[1, 2.718, 3, 4]]))
    training = False
    constants = {
        'foo': self.xp.array([[1, 2, 3.14, 4]]),
        'bar': np.asarray([[1, 2, 3, 4.2]]),
    }

    with self.subTest('prefix'):
      l = self.sl.Logging.Config(prefix='test string').make()
      l = self.init_layer(l, x, bind_only=True)
      l.layer(x, training=training, constants=constants)
      mock_logger.assert_called_with(_Has('test string'))

    with self.subTest('specs_only'):
      l = self.sl.Logging.Config(dump_tensors=False).make()
      l = self.init_layer(l, x, bind_only=True)
      with self.subTest('layer'):
        l.layer(x, training=training, constants=constants)
        mock_logger.assert_called_with(_Not(_Has('1.414')))
        mock_logger.assert_called_with(_Not(_Has('3.14')))
        mock_logger.assert_called_with(_Not(_Has('4.2')))
        mock_logger.assert_called_with(_Has('(1, 4)'))
        mock_logger.assert_called_with(_Has('float32'))
      with self.subTest('get_initial_state'):
        l.get_initial_state(
            batch_size=x.shape[0],
            input_spec=x.channel_spec,
            training=training,
            constants=constants,
        )
        mock_logger.assert_called_with(_Not(_Has('3.14')))
        mock_logger.assert_called_with(_Not(_Has('4.2')))
        mock_logger.assert_called_with(_Has('(1, 4)'))
        mock_logger.assert_called_with(_Has('float32'))
      with self.subTest('step'):
        l.step(x, state, training=training, constants=constants)
        mock_logger.assert_called_with(_Not(_Has('1.414')))
        mock_logger.assert_called_with(_Not(_Has('2.718')))
        mock_logger.assert_called_with(_Not(_Has('3.14')))
        mock_logger.assert_called_with(_Not(_Has('4.2')))
        mock_logger.assert_called_with(_Has('(1, 4)'))
        mock_logger.assert_called_with(_Has('float32'))

    with self.subTest('dumps_tensors'):
      l = self.sl.Logging.Config(dump_tensors=True).make()
      l = self.init_layer(l, x, bind_only=True)
      with self.subTest('layer'):
        l.layer(x, training=training, constants=constants)
        mock_logger.assert_called_with(_Has('1.414'))
        mock_logger.assert_called_with(_Has('3.14'))
        mock_logger.assert_called_with(_Has('4.2'))
      with self.subTest('get_initial_state'):
        l.get_initial_state(
            batch_size=x.shape[0],
            input_spec=x.channel_spec,
            training=training,
            constants=constants,
        )
        mock_logger.assert_called_with(_Has('3.14'))
        mock_logger.assert_called_with(_Has('4.2'))
      with self.subTest('step'):
        l.step(x, state, training=training, constants=constants)
        mock_logger.assert_called_with(_Has('1.414'))
        mock_logger.assert_called_with(_Has('2.718'))
        mock_logger.assert_called_with(_Has('3.14'))
        mock_logger.assert_called_with(_Has('4.2'))

  def test_preserves_input(self):
    x = self.random_sequence(2, 3, 5)
    l = self.sl.Logging.Config(prefix='logging').make()
    l = self.init_layer(l, x)
    y = self.verify_contract(l, x, training=False)
    self.assertSequencesEqual(y, x)


class SqueezeTest(SequenceLayerTest):
  """Tests Squeeze."""

  @parameterized.named_parameters(
      {
          'testcase_name': 'float_input',
          'input_array': np.array([[[3]]], dtype=np.float32),
          'expected_output': np.array([[3]]),
      },
      {
          'testcase_name': 'int_input',
          'input_array': np.array([[[3]]], dtype=np.int32),
          'expected_output': np.array([[3]], dtype=np.int32),
      },
      {
          'testcase_name': 'no_op_input',
          'input_array': np.array([[3]], dtype=np.float32),
          'expected_output': np.array([[3]]),
      },
      {
          'testcase_name': 'input_with_extra_dims',
          'input_array': np.array([[[[[3], [4]]]]], dtype=np.float32),
          'expected_output': np.array([[[3, 4]]]),
      },
  )
  def test_squeeze(self, input_array, expected_output):
    x = self.sl.Sequence.from_values(self.xp.array(input_array))
    l = self.sl.Squeeze.Config(name='squeeze').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(
        l.get_output_shape_for_sequence(x), expected_output.shape[2:]
    )
    self.assertEqual(l.name, 'squeeze')
    y = self.verify_contract(
        l,
        x,
        training=False,
        test_receptive_field=np.issubdtype(input_array.dtype, np.inexact),
    )
    self.assertEmpty(self.get_variables(l))
    self.assertEqual(y.values.shape, expected_output.shape)
    self.assertAllEqual(y.values, expected_output)

  @parameterized.parameters(
      ((2, 3, 1, 1, 1), 2, (1, 1)),
      ((2, 3, 1, 2, 1), -1, (1, 2)),
      ((2, 3, 1, 1, 1), (2,), (1, 1)),
      ((2, 3, 1, 2, 1), (-1,), (1, 2)),
      ((2, 3, 1, 2, 1), (2, -1), (2,)),
      ((2, 3, 1, 2, 1), None, (2,)),
  )
  def test_squeeze_axis(self, input_shape, axis, output_shape):
    x = self.random_sequence(*input_shape)
    l = self.sl.Squeeze.Config(axis=axis, name='squeeze').make()
    l = self.init_layer(l, x)

    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertEqual(l.get_output_shape_for_sequence(x), output_shape)
    self.assertEqual(l.name, 'squeeze')
    y = self.verify_contract(l, x, training=False)
    self.assertEmpty(self.get_variables(l))

    expected_values = np.reshape(_np(x.values), input_shape[:2] + output_shape)
    self.assertAllEqual(y.values, expected_values)

  @parameterized.parameters(0, 1, ((2, 1),), ([2, 1],))
  def test_squeeze_batch_or_time_raises(self, axis):
    with self.assertRaises(ValueError):
      self.sl.Squeeze.Config(axis=axis)

  @parameterized.parameters(
      ((2, 3, 1), (2, -1)),
      ((2, 3, 1), (2, 2)),
      ((2, 3, 1, 2, 1), (2, 2)),
      ((2, 3, 1, 2, 1), (4, -1)),
  )
  def test_squeeze_duplicate_axes_raises(self, input_shape, axis):
    x = self.random_sequence(*input_shape)
    l = self.init_layer(
        self.sl.Squeeze.Config(axis=axis).make(), x, bind_only=True
    )
    with self.assertRaises(ValueError):
      l.get_output_shape_for_sequence(x)
    with self.assertRaises(ValueError):
      l.layer(x, training=False)
