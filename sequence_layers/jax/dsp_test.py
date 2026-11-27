# Copyright 2024 Google LLC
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
"""DSP tests."""

from sequence_layers.jax import test_utils
from sequence_layers.specs._src import dsp_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class FrameTest(test_utils.SequenceLayerTest, spec.FrameTest):
  pass


class OverlapAddTest(test_utils.SequenceLayerTest, spec.OverlapAddTest):
  pass


class DelayTest(test_utils.SequenceLayerTest, spec.DelayTest):
  pass


class LookaheadTest(test_utils.SequenceLayerTest, spec.LookaheadTest):
  pass


class WindowTest(test_utils.SequenceLayerTest, spec.WindowTest):
  pass


class ReceptiveFieldTest(test_utils.SequenceLayerTest, spec.ReceptiveFieldTest):
  pass


class ValidationParityTest(
    test_utils.SequenceLayerTest, spec.ValidationParityTest
):
  pass


if __name__ == '__main__':
  test_utils.main()
