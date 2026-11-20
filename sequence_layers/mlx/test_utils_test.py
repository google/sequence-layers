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
"""Tests for the test utilities."""

import dataclasses
from typing import override

import mlx.core as mx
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


class AssertConfigDefaultsTest(
    test_utils.SequenceLayerTest, spec.AssertConfigDefaultsTest
):
  pass


if __name__ == '__main__':
  test_utils.main()
