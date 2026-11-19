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
from sequence_layers import specs
from sequence_layers.specs import backend as backend_spec
from sequence_layers.specs import test_utils as test_utils_spec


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
