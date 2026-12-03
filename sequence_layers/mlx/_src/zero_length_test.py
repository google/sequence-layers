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
"""Zero-length sequence unit tests across all MLX SequenceLayers."""

from collections.abc import Mapping
from typing import Any, override

import mlx.core as mx
import mlx.utils
import numpy as np
import sequence_layers.mlx as sl
from sequence_layers.mlx import test_utils
from sequence_layers.mlx._src import types
from sequence_layers.specs._src import zero_length_behaviors as spec


def _clone_params(params: Any) -> Any:
  """Copies a parameter tree with independent `mx.array` leaves."""
  return mlx.utils.tree_map(
      lambda a: mx.array(a) if isinstance(a, mx.array) else a, params
  )


def _non_trainable_params(layer: types.SequenceLayer) -> dict[str, np.ndarray]:
  """Returns NumPy snapshots of all frozen `mx.array` parameters on `layer`."""
  trainable_keys = {
      k for k, _ in mlx.utils.tree_flatten(layer.trainable_parameters())
  }
  return {
      k: np.array(v)
      for k, v in mlx.utils.tree_flatten(layer.parameters())
      if k not in trainable_keys and isinstance(v, mx.array)
  }


class ZeroLengthSequenceTest(
    test_utils.SequenceLayerTest,
    spec.ZeroLengthBehaviorTest,
):
  """Tests all MLX layers with zero-length (mask-zero and time-zero) inputs."""

  @override
  def _as_numpy_array(self, value: Any) -> np.ndarray | None:
    if isinstance(value, mx.array):
      if value.dtype == mx.bfloat16:
        value = value.astype(mx.float32)
      return np.array(value)
    if isinstance(value, np.ndarray):
      return np.asarray(value)
    return None

  def _assert_vjp_finite(
      self,
      l: types.SequenceLayer,
      x: types.Sequence,
      constants: Mapping[str, Any],
      *,
      training: bool = False,
      expect_zero_grad: bool = False,
  ) -> None:
    """Asserts finite input and parameter VJPs of `l.layer` on `x`.

    Args:
      l: The layer to differentiate.
      x: The input sequence.
      constants: Constants passed to `l.layer`.
      training: Whether to run `l.layer` in training mode.
      expect_zero_grad: Whether to also assert that all gradients are exactly
        zero, as they are when every timestep of `x` is invalid.
    """
    consts = dict(constants) if constants else None
    y_dtype = l.get_output_dtype(x.dtype, constants=consts)
    if not mx.issubdtype(y_dtype, mx.inexact):
      return

    x_is_inexact = mx.issubdtype(x.dtype, mx.inexact)
    orig_trainable_params = _clone_params(l.trainable_parameters())
    has_trainable_params = bool(mlx.utils.tree_flatten(orig_trainable_params))
    if not x_is_inexact and not has_trainable_params:
      return

    orig_all_params = _clone_params(l.parameters())

    def loss_fn(params: Any, x_vals: mx.array) -> mx.array:
      l.update(_clone_params(orig_all_params))
      l.update(params)
      y = l.layer(type(x)(x_vals, x.mask), training=training, constants=consts)
      # Zero cotangents at invalid timesteps even when y is a MaskedSequence.
      return mx.sum(mx.where(y.expanded_mask(), y.values, 0))

    try:
      if x_is_inexact:
        _, (params_grad, x_grad) = mx.value_and_grad(loss_fn, argnums=(0, 1))(
            orig_trainable_params, x.values
        )
        self.assertEqual(x_grad.shape, x.shape)
        grads: Any = (params_grad, x_grad)
      else:
        _, grads = mx.value_and_grad(loss_fn, argnums=0)(
            orig_trainable_params, x.values
        )
    finally:
      l.update(_clone_params(orig_all_params))
    self._assert_values_all_finite(grads)
    if expect_zero_grad:
      for grad in self._array_leaves(grads):
        np.testing.assert_array_equal(grad, np.zeros_like(grad), strict=True)

  @override
  def _check_logical_zero_extra(
      self,
      l: types.SequenceLayer,
      x_zero_lengths: types.Sequence,
      zero_mask: mx.array,
      constants_zero: Mapping[str, Any],
  ) -> None:
    # Verify raw (unmasked) VJP gradients and parameter gradients are finite.
    x_vjp = (
        sl.Sequence(mx.ones_like(x_zero_lengths.values), zero_mask)
        if isinstance(l, sl.Log)
        else x_zero_lengths
    )
    self._assert_vjp_finite(l, x_vjp, constants_zero)

  @override
  def _check_physical_zero_extra(
      self,
      l: types.SequenceLayer,
      x_empty: types.Sequence,
      constants_empty: Mapping[str, Any],
  ) -> None:
    self._assert_vjp_finite(l, x_empty, constants_empty)

  @override
  def _run_training_zero_length_case(self, case: spec.ZeroLengthCase) -> None:
    x_init = self._make_case_sequence(
        case.input_shape, case.input_dtype(self.xp)
    )
    constants: dict[str, Any] = {}
    if case.constants_spec is not None:
      for name, (c_shape, c_dtype_fn) in case.constants_spec.items():
        constants[name] = self._make_case_sequence(c_shape, c_dtype_fn(self.xp))

    config = case.make_config(self.sl, self.xp, self.nn)
    l = config.make()
    _ = l.layer(x_init, training=True, constants=constants or None)
    init_stats = _non_trainable_params(l)

    is_stream_synced_constants = isinstance(
        l, self._stream_synced_constant_types()
    )

    # Logical zero-length (lengths == 0) in training mode, including unmasked
    # NaN values at invalid timesteps (DESIGN.md Rule 4) and VJP finiteness.
    zero_mask = self._make_zero_mask(x_init.mask)
    if is_stream_synced_constants:
      constants_zero = {
          k: sl.Sequence(v.values, self._make_zero_mask(v.mask)).mask_invalid()
          for k, v in constants.items()
      }
    else:
      constants_zero = constants
    x_nan = sl.Sequence(
        mx.full(x_init.shape, float('nan'), dtype=x_init.dtype), zero_mask
    )
    y_zero = l.layer(
        x_nan, training=True, constants=constants_zero or None
    ).mask_invalid()
    self.verify_masked(y_zero)
    self._assert_values_all_finite(y_zero.values)
    self._assert_values_all_finite(l.parameters())
    zero_stats = _non_trainable_params(l)
    self.assertEqual(zero_stats.keys(), init_stats.keys())
    for k in init_stats:
      np.testing.assert_array_equal(zero_stats[k], init_stats[k], strict=True)

    # The masked loss is constant (0) on zero_mask, so gradients are zero.
    for vjp_vals in (
        mx.zeros_like(x_init.values),
        mx.full(x_init.shape, 1e20, dtype=x_init.dtype),
    ):
      self._assert_vjp_finite(
          l,
          sl.Sequence(vjp_vals, zero_mask),
          constants_zero,
          training=True,
          expect_zero_grad=True,
      )

    # Physical zero-length (time == 0) in training mode.
    x_empty = x_init[:, :0]
    constants_empty = (
        {k: v[:, :0] for k, v in constants.items()}
        if is_stream_synced_constants
        else constants
    )
    y_spec = l.get_output_spec(
        x_empty.channel_spec, constants=constants_empty or None
    )
    y_empty = l.layer(
        x_empty, training=True, constants=constants_empty or None
    ).mask_invalid()
    self.assertEqual(y_empty.shape, (x_empty.shape[0], 0, *y_spec.shape))
    self.verify_masked(y_empty)
    self._assert_values_all_finite(y_empty.values)
    self._assert_values_all_finite(l.parameters())
    empty_stats = _non_trainable_params(l)
    self.assertEqual(empty_stats.keys(), init_stats.keys())
    for k in init_stats:
      np.testing.assert_array_equal(empty_stats[k], init_stats[k], strict=True)

    self._assert_vjp_finite(l, x_empty, constants_empty, training=True)

  @override
  def _step_flushed_sequence(
      self,
      l: types.SequenceLayer,
      x_empty: types.Sequence,
      x_flushed: types.Sequence,
      constants_empty: Mapping[str, Any],
      constants_flushed: Mapping[str, Any],
      *,
      stream_constants: bool,
  ) -> tuple[types.Sequence, Any]:
    del x_empty, constants_empty
    return test_utils._step_by_step(  # pylint: disable=protected-access
        l,
        x_flushed,
        block_size=l.block_size,
        constants=constants_flushed or None,
        stream_constants=stream_constants,
    )


if __name__ == '__main__':
  test_utils.main()
