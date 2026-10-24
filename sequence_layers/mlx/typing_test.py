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
from sequence_layers.mlx import typing as jt
from sequence_layers.mlx._src import types


class ArrayTTest(absltest.TestCase):

  def test_isinstance(self):
    self.assertIsInstance(mx.zeros((2,)), jt.ArrayT)
    self.assertIsInstance(np.zeros((2,)), jt.ArrayT)
    self.assertNotIsInstance([1.0, 2.0], jt.ArrayT)


class TypedTest(absltest.TestCase):

  def test_disabled_returns_function(self):
    def f(x: jt.Float[jt.ArrayT, 'B']) -> jt.Float[jt.ArrayT, 'B']:
      return x

    with mock.patch.object(jt, 'runtime_type_checking_enabled', False):
      self.assertIs(jt.typed(f), f)

  def test_enabled_checks_rank_and_dtype(self):
    with mock.patch.object(jt, 'runtime_type_checking_enabled', True):

      @jt.typed
      def f(x: jt.Float[jt.ArrayT, 'B T']) -> jt.Float[jt.ArrayT, 'B T']:
        return x

    f(mx.zeros((1, 2)))
    with self.assertRaises(jt.TypeCheckError):
      f(mx.zeros((1, 2, 3)))
    with self.assertRaises(jt.TypeCheckError):
      f(mx.zeros((1, 2), dtype=mx.int32))

  def test_enabled_checks_state_leaves(self):
    with mock.patch.object(jt, 'runtime_type_checking_enabled', True):

      @jt.typed
      def f(state: types.State) -> types.State:
        return state

    f({'a': mx.zeros((2,)), 'b': (mx.ones((1,)),)})
    with self.assertRaises(jt.TypeCheckError):
      f({'a': 'not an array'})


if __name__ == '__main__':
  absltest.main()
