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
"""Tests for MLX typing utilities."""

from unittest import mock

from absl.testing import absltest
import mlx.core as mx
import numpy as np
from sequence_layers.mlx import test_utils
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import types


class ArrayTTest(absltest.TestCase):

  def test_isinstance(self):
    self.assertIsInstance(mx.zeros((2,)), typing.ArrayT)
    self.assertIsInstance(np.zeros((2,)), typing.ArrayT)
    self.assertNotIsInstance([1.0, 2.0], typing.ArrayT)


class TypedTest(absltest.TestCase):

  def test_disabled_returns_function(self):
    def f(
        x: typing.Float[typing.ArrayT, 'B'],
    ) -> typing.Float[typing.ArrayT, 'B']:
      return x

    with mock.patch.object(typing, 'runtime_type_checking_enabled', False):
      self.assertIs(typing.typed(f), f)

  def test_enabled_checks_rank_and_dtype(self):
    with mock.patch.object(typing, 'runtime_type_checking_enabled', True):

      @typing.typed
      def f(
          x: typing.Float[typing.ArrayT, 'B T'],
      ) -> typing.Float[typing.ArrayT, 'B T']:
        return x

    f(mx.zeros((1, 2)))
    with self.assertRaises(typing.TypeCheckError):
      f(mx.zeros((1, 2, 3)))
    with self.assertRaises(typing.TypeCheckError):
      f(mx.zeros((1, 2), dtype=mx.int32))

  def test_enabled_checks_state_leaves(self):
    with mock.patch.object(typing, 'runtime_type_checking_enabled', True):

      @typing.typed
      def f(state: types.State) -> types.State:
        return state

    f({'a': mx.zeros((2,)), 'b': (mx.ones((1,)),)})
    with self.assertRaises(typing.TypeCheckError):
      f({'a': 'not an array'})


if __name__ == '__main__':
  test_utils.main()
