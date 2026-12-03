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
"""Tests for MLX backend utilities."""

import mlx.core as mx
import numpy as np
from sequence_layers.mlx import backend
from sequence_layers.mlx import test_utils  # pylint: disable=cyclic-import
from sequence_layers.specs import backend_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class NNTest(test_utils.SequenceLayerTest, spec.NNTest):

  def test_mlx_backend_gelu_stays_exact(self):
    # `mlx.backend.nn.gelu` keeps exact erf GELU:
    # 0.5 * (1 + erf(1 / sqrt(2))) = 0.8413447460685429,
    # rather than the tanh approximation (0.84119199 at x = 1.0).
    y = np.asarray(backend.nn.gelu(mx.array(1.0, dtype=mx.float32)))
    np.testing.assert_allclose(
        y, np.float32(0.8413447460685429), rtol=0.0, atol=1e-6
    )
    self.assertFalse(
        np.allclose(y, np.float32(0.84119199), rtol=0.0, atol=1e-6)
    )


if __name__ == '__main__':
  test_utils.main()
