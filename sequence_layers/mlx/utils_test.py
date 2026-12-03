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
"""Tests for public MLX utility functions in `sequence_layers.mlx.utils`."""

from sequence_layers.mlx import test_utils
from sequence_layers.specs import utils_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests MLX `utils` conformance to `specs.utils.ModuleSpec`."""


class UtilsTest(test_utils.SequenceLayerTest, spec.UtilsTest):
  """Unit tests for `sequence_layers.mlx.utils`."""


if __name__ == '__main__':
  test_utils.main()
