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
"""Tests for the MLX test utilities."""

import dataclasses
from typing import override
from unittest import mock

import mlx.core as mx
import numpy as np
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import types
from sequence_layers.specs import test_utils_behaviors as spec


class _MockLazyStepLayer(
    types.PreservesType, types.PreservesShape, types.Stateless
):
  """Allocates `weight` from the input spec in both `layer()` and `step()`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Configuration for `_MockLazyStepLayer`."""

    @override
    def make(self) -> '_MockLazyStepLayer':
      return _MockLazyStepLayer(self)

  config: Config
  weight: mx.array | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.weight = None

  def _build(self, input_spec: types.ChannelSpec) -> None:
    if self.weight is None:
      self.weight = mx.zeros(input_spec.shape, dtype=mx.float32)

  @override
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training, constants
    self._build(x.channel_spec)
    return x

  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training, constants
    self._build(x.channel_spec)
    return x, state


class _MockMissingBuildInStep(_MockLazyStepLayer):
  """Like `_MockLazyStepLayer`, but `step()` skips `_build`."""

  @dataclasses.dataclass(frozen=True)
  class Config(_MockLazyStepLayer.Config):
    """Configuration for `_MockMissingBuildInStep`."""

    @override
    def make(self) -> '_MockMissingBuildInStep':
      return _MockMissingBuildInStep(self)

  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training, constants
    return x, state


class _MockWrongDtypeInStep(_MockLazyStepLayer):
  """Like `_MockLazyStepLayer`, but `step()` allocates `float16` weights."""

  @dataclasses.dataclass(frozen=True)
  class Config(_MockLazyStepLayer.Config):
    """Configuration for `_MockWrongDtypeInStep`."""

    @override
    def make(self) -> '_MockWrongDtypeInStep':
      return _MockWrongDtypeInStep(self)

  @override
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training, constants
    if self.weight is None:
      self.weight = mx.zeros(x.channel_spec.shape, dtype=mx.float16)
    return x, state


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class StandardDtypeConfigsTest(
    test_utils.SequenceLayerTest, spec.StandardDtypeConfigsTest
):
  pass


class NamedProductTest(test_utils.SequenceLayerTest, spec.NamedProductTest):
  pass


class ZipLongestTest(test_utils.SequenceLayerTest, spec.ZipLongestTest):
  pass


class VerifyContractTest(test_utils.SequenceLayerTest, spec.VerifyContractTest):

  @override
  def stop_gradient(self, x: mx.array) -> mx.array:
    return mx.stop_gradient(x)

  @override
  def make_param_grad_mismatch_layer(
      self,
      x: types.Sequence,
      *,
      grad_scale_in_step: float,
      cast_input_to_float32: bool = False,
  ) -> types.SequenceLayer:
    channel_shape = x.channel_shape

    class ParamGradMismatchLayer(types.PreservesShape, types.Stateless):
      """Parameterized scale layer with configurable step parameter grad."""

      weight: mx.array

      def __init__(self):
        super().__init__()
        self.weight = mx.ones(channel_shape, dtype=mx.float32)

      @override
      def get_output_dtype(self, input_dtype, *, constants=None):
        del constants
        return mx.float32 if cast_input_to_float32 else input_dtype

      def _vals(self, seq: types.Sequence) -> mx.array:
        return (
            seq.values.astype(mx.float32)
            if cast_input_to_float32
            else seq.values
        )

      @override
      def layer(self, seq, *, training, constants=None):
        del training, constants
        return types.Sequence(
            self._vals(seq) * self.weight, seq.mask
        ).mask_invalid()

      @override
      def step(self, seq, state, *, training, constants=None):
        del training, constants
        s = grad_scale_in_step
        eff_weight = s * self.weight + (1.0 - s) * mx.stop_gradient(self.weight)
        return (
            types.Sequence(
                self._vals(seq) * eff_weight, seq.mask
            ).mask_invalid(),
            state,
        )

    return self.init_layer(ParamGradMismatchLayer(), x)

  def test_verify_contract_catches_missing_build_in_step(self) -> None:
    x = self.random_sequence(2, 4, 3)
    self.verify_contract(_MockLazyStepLayer.Config().make(), x, training=False)

    missing_build = _MockMissingBuildInStep.Config().make()
    with self.assertRaises(AssertionError):
      self.verify_contract(missing_build, x, training=False)

    wrong_dtype = _MockWrongDtypeInStep.Config().make()
    with self.assertRaises(AssertionError):
      self.verify_contract(wrong_dtype, x, training=False)

    x_empty = self.random_sequence(2, 0, 3)
    self.verify_contract(
        _MockLazyStepLayer.Config().make(), x_empty, training=False
    )

  def test_verify_contract_frozen_layer_and_param_restoration(self) -> None:
    x_int = self.random_sequence(
        2, 4, 3, dtype=mx.int32, low=1, high=4, low_length=1
    )
    frozen_layer = self.make_param_grad_mismatch_layer(
        x_int, grad_scale_in_step=1.0, cast_input_to_float32=True
    )
    frozen_layer.freeze()
    self.verify_contract(
        frozen_layer,
        x_int,
        training=False,
        test_gradients=True,
        test_receptive_field=False,
    )

    # Verify in-place `l.update(params)` inside `mx.value_and_grad` restores
    # `l.parameters()` both on success and after a gradient mismatch failure.
    x_float = self.random_sequence(2, 4, 3, low_length=2)
    expected_weight = np.array([2.5, -1.5, 0.5], dtype=np.float32)

    valid_layer = self.make_param_grad_mismatch_layer(
        x_float, grad_scale_in_step=1.0
    )
    valid_layer.update({'weight': mx.array(expected_weight)})
    self.verify_contract(valid_layer, x_float, training=False)
    self.assertAllEqual(valid_layer.parameters()['weight'], expected_weight)

    broken_layer = self.make_param_grad_mismatch_layer(
        x_float, grad_scale_in_step=0.0
    )
    broken_layer.update({'weight': mx.array(expected_weight)})
    with self.assertRaises(AssertionError):
      self.verify_contract(broken_layer, x_float, training=False)
    self.assertAllEqual(broken_layer.parameters()['weight'], expected_weight)

  def test_verify_contract_dict_stream_constants(self) -> None:
    x4 = types.Sequence(
        mx.arange(16, dtype=mx.float32).reshape(2, 4, 2),
        mx.array([[True, True, True, True], [True, True, True, True]]),
    ).mask_invalid()
    c4 = types.Sequence(
        mx.ones((2, 4, 2), dtype=mx.float32),
        mx.array([[True, True, True, True], [True, True, False, False]]),
    ).mask_invalid()
    tag = mx.array([1, 2], dtype=mx.int32)
    consts: types.Constants = {'c': c4, 'tag': tag}
    self.verify_contract(
        self.make_block2_stream_const_layer(),
        x4,
        training=False,
        constants=consts,
        stream_constants=consts,
        pad_constants=True,
    )
    with self.assertRaises(AssertionError):
      self.verify_contract(
          self.make_block2_stream_const_layer(),
          x4,
          training=False,
          constants=consts,
          stream_constants={
              'c': types.Sequence(2.0 * c4.values, c4.mask).mask_invalid(),
              'tag': tag,
          },
          pad_constants=True,
      )

  def test_verify_contract_tuple_shape_shorthand(self) -> None:
    layer = self.get_dummy_layer(mismatch=False)
    y = self.verify_contract(layer, (3,), training=False)
    self.assertEqual(y.shape, (2, 5, 3))

  def test_mlx_cpu_take_safe_integer_and_bool_batch_padding(self) -> None:
    int_seq = self.random_sequence(2, 3, dtype=mx.int32, low=1, high=4)
    float_arr = mx.array([[1.0, 2.0], [3.0, 4.0]], dtype=mx.float32)
    padded = test_utils.pad_batch_axis_with_garbage(
        {'int_seq': int_seq, 'float_arr': float_arr, 'scalar': 7}
    )
    # Integer garbage rows use 0 rather than iinfo.max so mx.take does not
    # read out-of-bounds on CPU.
    self.assertAllEqual(padded['int_seq'].values[0], np.zeros((3,), np.int32))
    self.assertTrue(np.all(np.isnan(np.array(padded['float_arr'][0]))))
    self.assertEqual(padded['scalar'], 7)

    stripped = test_utils.strip_batch_axis_of_garbage(padded)
    self.assertSequencesEqual(stripped['int_seq'], int_seq)

    class TakeLookupLayer(types.Stateless):
      """Looks up rows in a 4-entry table via `mx.take`."""

      table: mx.array

      def __init__(self):
        super().__init__()
        self.table = mx.arange(8, dtype=mx.float32).reshape(4, 2)

      @override
      def get_output_shape(self, input_shape, *, constants=None):
        del constants
        return tuple(input_shape) + (2,)

      @override
      def get_output_dtype(self, input_dtype, *, constants=None):
        del input_dtype, constants
        return mx.float32

      @override
      def layer(self, x, *, training, constants=None):
        del training, constants
        return types.Sequence(
            mx.take(self.table, x.values, axis=0), x.mask
        ).mask_invalid()

    self.verify_contract(
        TakeLookupLayer(), int_seq, training=False, test_receptive_field=False
    )

  def test_jacrev_sequential_vjp_fallback(self) -> None:
    def fn(x_arr: mx.array) -> mx.array:
      prev = mx.pad(x_arr, [(0, 0), (1, 0), (0, 0)])[:, :-1]
      return 2.0 * x_arr[:, :, 0] - 3.0 * prev[:, :, 1]

    x_arr = mx.arange(12, dtype=mx.float32).reshape(2, 3, 2)
    expected = np.zeros((2, 3, 2, 3, 2), dtype=np.float32)
    for b in range(2):
      for t in range(3):
        expected[b, t, b, t, 0] = 2.0
        if t > 0:
          expected[b, t, b, t - 1, 1] = -3.0

    self.assertAllEqual(test_utils._jacrev(fn, x_arr), expected)

    with mock.patch.object(
        test_utils.mx, 'vmap', side_effect=NotImplementedError
    ) as mock_vmap:
      self.assertAllEqual(test_utils._jacrev(fn, x_arr), expected)
      self.assertEqual(mock_vmap.call_count, 1)


class AssertConfigDefaultsTest(
    test_utils.SequenceLayerTest, spec.AssertConfigDefaultsTest
):
  pass


class Shear2dTest(test_utils.SequenceLayerTest, spec.Shear2dTest):
  pass


if __name__ == '__main__':
  test_utils.main()
