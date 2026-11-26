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
"""Tests for position and timing MLX sequence layers."""

import itertools
from typing import Any, override
from unittest import mock

from absl.testing import parameterized
import mlx.core as mx
import mlx.utils
import numpy as np
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import position
from sequence_layers.specs._src import position_behaviors as spec


class ModuleSpecTest(test_utils.SequenceLayerTest, spec.ModuleSpecTest):
  """Tests MLX position ModuleSpec conformance."""


class AddTimingSignalTest(
    test_utils.SequenceLayerTest, spec.AddTimingSignalTest
):

  @override
  def position_params(self, layer: Any) -> dict[str, Any]:
    return dict(mlx.utils.tree_flatten(layer.parameters()))

  @override
  def with_scale(self, layer: Any, scale: float) -> Any:
    layer.scale = mx.array(scale, dtype=layer.scale.dtype)
    return layer


class ApplyRotaryPositionalEncodingTest(
    test_utils.SequenceLayerTest, spec.ApplyRotaryPositionalEncodingTest
):
  pass


class FastPathTest(test_utils.SequenceLayerTest):
  """Tests fused `mx.fast.rope` dispatch and the one-time slow-path warnings."""

  @parameterized.product(
      (
          dict(shape=(2, 4, 8), use_step=False),
          dict(shape=(2, 4, 3, 8), use_step=False),
          dict(shape=(2, 1, 8), use_step=True),
      ),
      training=(False, True),
  )
  def test_fast_path_used_on_last_axis(self, shape, use_step, training):
    for input_dtype in (mx.float32, mx.bfloat16, mx.float16):
      with self.subTest(dtype=input_dtype):
        layer = sl.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=10000.0,
            axis=-1,
            only_advance_position_for_valid_timesteps=use_step,
        ).make()
        x = self.random_sequence(*shape, dtype=input_dtype, random_mask=True)

        def apply(values, layer=layer, x=x):
          x_in = sl.MaskedSequence(values, x.mask)
          if use_step:
            state = layer.get_initial_state(
                shape[0], x.channel_spec, training=training
            )
            return layer.step(x_in, state, training=training)[0]
          return layer.layer(x_in, training=training)

        with mock.patch.object(mx.fast, 'rope', wraps=mx.fast.rope) as fast:
          y = apply(x.values)
          self.assertEqual(fast.call_count, 1)
        self.assertEqual(y.dtype, input_dtype)

        grad = mx.grad(
            lambda v, apply=apply: apply(v).values.astype(mx.float32).sum()
        )(x.values)
        self.assertEqual(grad.shape, x.shape)
        self.assertTrue(np.isfinite(np.array(grad.astype(mx.float32))).all())

  # The slow path computes the rotation in float32 and rounds once, while
  # `mx.fast.rope` computes in the input dtype. For inputs of magnitude below 4,
  # the observed maximum differences are 4.2e-7 (float32), 1.6e-2 (bfloat16, 1
  # ULP) and 2.0e-3 (float16, 1 ULP); each `atol` allows 2 to 3 times that.
  @parameterized.product(
      (
          dict(dtype=mx.float32, atol=1e-6),
          dict(dtype=mx.bfloat16, atol=3.2e-2),
          dict(dtype=mx.float16, atol=4e-3),
      ),
      interleaved=(False, True),
      training=(False, True),
  )
  def test_fast_path_matches_slow_path(
      self, dtype, atol, interleaved, training
  ):
    # With every timestep valid, only_advance_position_for_valid_timesteps=True
    # computes the same positions 0..T-1 as False, but takes the slow path
    # because `layer` does not know that the positions are consecutive.
    shape = (2, 16, 8)
    rng = np.random.default_rng(0)
    values = mx.array(rng.normal(size=shape).astype(np.float32)).astype(dtype)
    cotangent = mx.array(rng.normal(size=shape).astype(np.float32))
    mask = mx.ones(shape[:2], dtype=mx.bool_)

    outputs = {}
    grads = {}
    for use_fast_path in (True, False):
      layer = sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=10000.0,
          interleaved=interleaved,
          only_advance_position_for_valid_timesteps=not use_fast_path,
      ).make()

      def apply(v, layer=layer):
        return layer.layer(sl.MaskedSequence(v, mask), training=training).values

      with mock.patch.object(mx.fast, 'rope', wraps=mx.fast.rope) as fast:
        outputs[use_fast_path] = apply(values)
        self.assertEqual(fast.call_count, int(use_fast_path))
      grads[use_fast_path] = mx.grad(
          lambda v, apply=apply: (apply(v).astype(mx.float32) * cotangent).sum()
      )(values)

    for name, results in (('output', outputs), ('grad', grads)):
      with self.subTest(name):
        fast = np.array(results[True].astype(mx.float32))
        slow = np.array(results[False].astype(mx.float32))
        self.assertEqual(results[True].dtype, dtype)
        self.assertEqual(results[False].dtype, dtype)
        np.testing.assert_allclose(fast, slow, rtol=0, atol=atol)

  def test_slow_path_warns_once(self):
    x_4d = self.random_sequence(2, 3, 4, 6)
    x_3d = self.random_sequence(2, 3, 6)

    def run_slow_paths(name):
      sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=10000.0,
          axis=-2,
          only_advance_position_for_valid_timesteps=False,
          name=name,
      ).make().layer(x_4d, training=False)
      sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=10000.0,
          position_offset=0.5,
          only_advance_position_for_valid_timesteps=False,
          name=name,
      ).make().layer(x_3d, training=False)
      sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=10000.0,
          only_advance_position_for_valid_timesteps=True,
          name=name,
      ).make().layer(x_3d, training=False)

    names = ('query_rope', 'key_rope', None)
    reasons = ('non_last_axis', 'fractional_offset', 'non_contiguous')
    with mock.patch.object(position, '_WARNED_ROPE_SLOW_PATH', set()):
      with self.assertLogs(position._LOG, level='WARNING') as logs:
        for name in names:
          # The second run repeats each (name, reason) pair and logs nothing.
          run_slow_paths(name)
          run_slow_paths(name)
      expected = list(itertools.product(names, reasons))
      self.assertLen(logs.output, len(expected))
      for output, (name, reason) in zip(logs.output, expected, strict=True):
        self.assertIn(f'name={name}', output)
        self.assertIn(f'reason={reason}', output)
        self.assertIn('mx.fast.rope', output)


if __name__ == '__main__':
  test_utils.main()
