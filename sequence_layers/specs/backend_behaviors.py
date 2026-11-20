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
"""Abstract tests for backend utilities."""

# pylint: disable=abstract-method

from typing import override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import test_utils as test_utils_spec


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
  return 1.0 / (1.0 + np.exp(-x))


def _np_softmax(x: np.ndarray, axis: int) -> np.ndarray:
  shifted = x - np.max(x, axis=axis, keepdims=True)
  exps = np.exp(shifted)
  return exps / np.sum(exps, axis=axis, keepdims=True)


_ACTIVATION_GRID = np.array(
    [-10.0, -2.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 10.0], dtype=np.float64
)


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests that the backend module implements `specs.backend`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec):
    backend = backend_sl.backend
    return {
        backend: backend_spec.ModuleSpec,
        backend.xp: backend_spec.xp,
        backend.nn: backend_spec.nn,
    }

  def test_xp_dtypes_distinct(self):
    dtypes = (
        self.xp.bool_,
        self.xp.int32,
        self.xp.float16,
        self.xp.bfloat16,
        self.xp.float32,
        self.xp.complex64,
    )
    self.assertLen(set(dtypes), len(dtypes))

  @parameterized.named_parameters(
      ('bool_', lambda xp: xp.bool_),
      ('int32', lambda xp: xp.int32),
      ('float16', lambda xp: xp.float16),
      ('bfloat16', lambda xp: xp.bfloat16),
      ('float32', lambda xp: xp.float32),
      ('complex64', lambda xp: xp.complex64),
  )
  def test_xp_dtypes(self, get_dtype):
    dtype = get_dtype(self.xp)
    self.assertEqual(self.xp.zeros((1,), dtype).dtype, dtype)


class NNTest(test_utils_spec.SequenceLayerTest):
  """Checks backend-agreeing `backend.nn` activations against NumPy formulas."""

  @parameterized.named_parameters(
      ('relu', lambda nn: nn.relu, lambda x: np.maximum(x, 0.0)),
      ('sigmoid', lambda nn: nn.sigmoid, _np_sigmoid),
      ('tanh', lambda nn: nn.tanh, np.tanh),
      ('swish', lambda nn: nn.swish, lambda x: x * _np_sigmoid(x)),
      (
          'elu',
          lambda nn: nn.elu,
          lambda x: np.where(x > 0.0, x, np.exp(x) - 1.0),
      ),
      ('softplus', lambda nn: nn.softplus, lambda x: np.logaddexp(0.0, x)),
  )
  def test_pointwise_activations(self, get_activation, np_formula):
    x = self.xp.array(
        _ACTIVATION_GRID.astype(np.float32), dtype=self.xp.float32
    )
    actual = np.asarray(get_activation(self.nn)(x), dtype=np.float64)
    expected = np_formula(_ACTIVATION_GRID).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

  @parameterized.named_parameters(
      ('default_last_axis', None, -1),
      ('axis_0', 0, 0),
      ('axis_1', 1, 1),
  )
  def test_softmax(self, axis_arg, ref_axis):
    grid_2d = np.array([[-10.0, 0.0, 2.5], [1.0, -1.0, 10.0]], dtype=np.float64)
    x = self.xp.array(grid_2d.astype(np.float32), dtype=self.xp.float32)
    if axis_arg is None:
      y = self.nn.softmax(x)
    else:
      y = self.nn.softmax(x, axis=axis_arg)
    expected = _np_softmax(grid_2d, axis=ref_axis).astype(np.float32)
    np.testing.assert_allclose(
        np.asarray(y, dtype=np.float64), expected, rtol=1e-5, atol=1e-6
    )
