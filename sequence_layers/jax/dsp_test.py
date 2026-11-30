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

import jax.numpy as jnp
from sequence_layers.jax import dsp
from sequence_layers.jax import test_utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import dsp_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  pass


class FrameTest(test_utils.SequenceLayerTest, spec.FrameTest):

  def test_frame_reverse_causal_valid_initial_state_and_preroll_mask(self):
    l = (
        dsp.Frame.Config(
            frame_length=3, frame_step=1, padding='reverse_causal_valid'
        )
        .make()
        .bind({})
    )
    state = l.get_initial_state(
        2, types.ShapeDType((1,), jnp.float32), training=False
    )
    self.assertFalse(bool(jnp.any(state.mask)))

    x = types.Sequence(
        jnp.ones((2, 4, 1), dtype=jnp.float32),
        jnp.ones((2, 4), dtype=jnp.bool_),
    )
    y0, state = l.step(x[:, 0:1], state, training=False)
    y1, state = l.step(x[:, 1:2], state, training=False)
    y2, state = l.step(x[:, 2:3], state, training=False)
    self.assertFalse(bool(jnp.any(y0.mask)))
    self.assertFalse(bool(jnp.any(y1.mask)))
    self.assertTrue(bool(jnp.all(y2.mask)))
    self.verify_contract(
        l,
        test_utils.random_sequence(2, 9, 1, random_mask=True),
        training=False,
    )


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
