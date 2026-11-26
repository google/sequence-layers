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
"""Shared behavior test suite for conditioning sequence layers."""

# pylint: disable=abstract-method

import abc
import itertools
import math
from typing import Any, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import conditioning as spec

IDENTITY = spec.Conditioning.Projection.IDENTITY
LINEAR = spec.Conditioning.Projection.LINEAR
LINEAR_AFFINE = spec.Conditioning.Projection.LINEAR_AFFINE
ADD = spec.Conditioning.Combination.ADD
CONCAT = spec.Conditioning.Combination.CONCAT
AFFINE = spec.Conditioning.Combination.AFFINE
AFFINE_SHIFT = spec.Conditioning.Combination.AFFINE_SHIFT
AFFINE_SCALE = spec.Conditioning.Combination.AFFINE_SCALE
MUL = spec.Conditioning.Combination.MUL
CONCAT_BEFORE = spec.Conditioning.Combination.CONCAT_BEFORE


def _to_np_f64(xp: Any, arr: Any) -> np.ndarray:
  """Converts a backend array (including bfloat16/float16) to float64 NumPy."""
  if hasattr(arr, 'dtype') and arr.dtype in (xp.bfloat16, xp.float16):
    arr = arr.astype(xp.float32)
  return np.asarray(arr, dtype=np.float64)


# `(x_channel_shape, c_channel_shape, expected_channel_shape)` for IDENTITY
# projection with ADD combination.
_IDENTITY_ADD_SHAPES = (
    ((), (), ()),
    ((), (5,), (5,)),
    ((), (2, 5), (2, 5)),
    ((2,), (), (2,)),
    ((2, 5), (), (2, 5)),
    ((5,), (5,), (5,)),
    ((5,), (2, 5), (2, 5)),
    ((2, 5), (5,), (2, 5)),
    ((3, 1, 5), (2, 5), (3, 2, 5)),
    ((2, 5), (3, 1, 5), (3, 2, 5)),
)

# Same layout for IDENTITY projection with CONCAT or CONCAT_BEFORE.
_IDENTITY_CONCAT_SHAPES = (
    ((), (), (2,)),
    ((), (5,), (6,)),
    ((), (2, 5), (2, 6)),
    ((2,), (), (3,)),
    ((2, 5), (), (2, 6)),
    ((5,), (7,), (12,)),
    ((5,), (2, 7), (2, 12)),
    ((2, 5), (7,), (2, 12)),
    ((3, 1, 5), (2, 7), (3, 2, 12)),
    ((2, 5), (3, 1, 7), (3, 2, 12)),
)

# `(x_channel_shape, c_channel_shape, expected_concat_channel_shape)` for
# LINEAR / LINEAR_AFFINE projections. CONCAT and CONCAT_BEFORE produce the
# listed shape; every other combination keeps x's channel shape.
_PROJECTED_SHAPES = (
    ((), (), (2,)),
    ((), (5,), (2,)),
    ((), (2, 5), (2,)),
    ((2,), (), (4,)),
    ((2, 5), (), (2, 10)),
    ((5,), (7,), (10,)),
    ((7,), (2, 5), (14,)),
    ((2, 5), (7,), (2, 10)),
    ((3, 1, 5), (2, 7), (3, 1, 10)),
    ((2, 7), (3, 1, 5), (2, 14)),
)

# `(projection, combination)` pairs whose output keeps x's channel shape.
_SHAPE_PRESERVING = (
    (LINEAR, ADD),
    (LINEAR, MUL),
    (LINEAR_AFFINE, AFFINE),
    (LINEAR, AFFINE_SHIFT),
    (LINEAR, AFFINE_SCALE),
)

# `(projection, combination, x_channel_shape, c_channel_shape,
# expected_channel_shape)`.
_CHANNEL_SHAPE_CASES = (
    tuple((IDENTITY, ADD) + case for case in _IDENTITY_ADD_SHAPES)
    + tuple(
        (IDENTITY, combination, *case)
        for combination, case in itertools.product(
            (CONCAT, CONCAT_BEFORE), _IDENTITY_CONCAT_SHAPES
        )
    )
    + tuple(
        (projection, combination, x, c, x)
        for (projection, combination), (x, c, _) in itertools.product(
            _SHAPE_PRESERVING, _PROJECTED_SHAPES
        )
    )
    + tuple(
        (LINEAR, combination, *case)
        for combination, case in itertools.product(
            (CONCAT, CONCAT_BEFORE), _PROJECTED_SHAPES
        )
    )
)

# `(x_channel_shape, c_channel_shape, projection_channel_shape)` for LINEAR
# projection with ADD; the output keeps x's channel shape.
_PROJECTION_ADD_SHAPES = (
    ((), (), ()),
    ((), (5,), ()),
    ((), (2, 5), ()),
    ((2,), (), (1,)),
    ((2, 5), (), (5,)),
    ((5,), (7,), (1,)),
    ((7,), (2, 5), (1,)),
    ((2, 5), (7,), (2, 1)),
    ((3, 1, 5), (2, 7), (1, 1, 1)),
    ((2, 7), (3, 1, 5), (1, 1)),
)

# Same layout for AFFINE, AFFINE_SHIFT and AFFINE_SCALE.
_PROJECTION_AFFINE_SHAPES = (
    ((), (), ()),
    ((), (5,), ()),
    ((), (2, 5), ()),
    ((2,), (), (1,)),
    ((2, 5), (), (1, 1)),
    ((5,), (7,), (1,)),
    ((7,), (2, 5), (1,)),
    ((2, 5), (7,), (1, 1)),
    ((3, 1, 5), (2, 7), (1, 1, 1)),
    ((2, 7), (3, 1, 5), (1, 1)),
)

# `(x_channel_shape, c_channel_shape, projection_channel_shape,
# expected_channel_shape)` for LINEAR projection with CONCAT or CONCAT_BEFORE.
_PROJECTION_CONCAT_SHAPES = (
    ((), (), (2,), (3,)),
    ((), (5,), (2,), (3,)),
    ((), (2, 5), (2,), (3,)),
    ((2,), (), (1,), (3,)),
    ((2, 5), (), (2, 1), (2, 6)),
    ((5,), (7,), (1,), (6,)),
    ((7,), (2, 5), (1,), (8,)),
    ((2, 5), (7,), (2, 1), (2, 6)),
    ((3, 1, 5), (2, 7), (3, 1, 1), (3, 1, 6)),
    ((2, 7), (3, 1, 5), (2, 1), (2, 8)),
)

# `(projection, combination, x_channel_shape, c_channel_shape,
# projection_channel_shape, expected_channel_shape)`.
_PROJECTION_CHANNEL_SHAPE_CASES = (
    tuple((LINEAR, ADD, x, c, p, x) for x, c, p in _PROJECTION_ADD_SHAPES)
    + tuple(
        (projection, combination, x, c, p, x)
        for (projection, combination), (x, c, p) in itertools.product(
            (
                (LINEAR_AFFINE, AFFINE),
                (LINEAR, AFFINE_SHIFT),
                (LINEAR, AFFINE_SCALE),
            ),
            _PROJECTION_AFFINE_SHAPES,
        )
    )
    + tuple(
        (LINEAR, combination, *case)
        for combination, case in itertools.product(
            (CONCAT, CONCAT_BEFORE), _PROJECTION_CONCAT_SHAPES
        )
    )
)


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Abstract tests for conditioning ModuleSpec protocol."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class BaseConditioningTest(test_utils_spec.SequenceLayerTest):
  """Base class for shared conditioning behavior tests."""

  @abc.abstractmethod
  def conditioning_params(self, layer: Any) -> dict[str, Any]:
    """Returns initialized projection parameters (empty or kernel/bias)."""

  def _float_tensor(self, values: Any) -> Any:
    return self.xp.array(np.asarray(values, dtype=np.float32))

  def _assert_conditioning_contract(
      self,
      projection: spec.Conditioning.Projection,
      combination: spec.Conditioning.Combination,
      x_channel_shape: tuple[int, ...],
      c_channel_shape: tuple[int, ...],
      expected_channel_shape: tuple[int, ...],
      *,
      tensor_constant: bool = False,
      streaming: bool = False,
      projection_channel_shape: tuple[int, ...] | None = None,
      **verify_kwargs: Any,
  ) -> None:
    """Checks output shape, contract and parameter shapes of a Conditioning.

    Args:
      projection: The projection to configure.
      combination: The combination to configure.
      x_channel_shape: Channel shape of the input sequence.
      c_channel_shape: Channel shape of the conditioning constant.
      expected_channel_shape: Expected output channel shape.
      tensor_constant: Whether the conditioning is a `[batch, ...]` tensor
        rather than a sequence.
      streaming: `Conditioning.Config.streaming`.
      projection_channel_shape: `Conditioning.Config.projection_channel_shape`;
        when set, it replaces x's channel shape in the expected parameter
        shapes.
      **verify_kwargs: Extra arguments for `verify_contract`.
    """
    batch_size, time = 2, 16
    x = self.random_sequence(batch_size, time, *x_channel_shape, low_length=8)
    if tensor_constant:
      rng = np.random.default_rng(42)
      c = self.xp.array(
          rng.standard_normal((batch_size,) + c_channel_shape).astype(
              np.float32
          )
      )
    else:
      c = self.random_sequence(batch_size, time, *c_channel_shape, low_length=8)
    constants = {'test': c}
    layer = self.sl.Conditioning.Config(
        'test',
        projection,
        combination,
        streaming=streaming,
        projection_channel_shape=projection_channel_shape,
        name='conditioning',
    ).make()
    layer = self.init_layer(layer, x, constants=constants)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, 'conditioning')
    self.assertEqual(
        layer.get_output_shape(x.channel_shape, constants=constants),
        expected_channel_shape,
    )
    self.verify_contract(
        layer,
        x,
        training=False,
        pad_constants=True,
        constants=constants,
        **verify_kwargs,
    )

    params = self.conditioning_params(layer)
    if projection == IDENTITY:
      self.assertEmpty(params)
      return
    target_channel_shape = (
        x_channel_shape
        if projection_channel_shape is None
        else projection_channel_shape
    )
    param_c_shape = c_channel_shape if c_channel_shape else (1,)
    if projection == LINEAR_AFFINE:
      param_x_shape = (2,) + target_channel_shape
    else:
      param_x_shape = target_channel_shape if target_channel_shape else (1,)
    self.assertEqual(set(params.keys()), {'kernel', 'bias'})
    self.assertEqual(
        tuple(params['kernel'].shape), param_c_shape + param_x_shape
    )
    self.assertEqual(tuple(params['bias'].shape), param_x_shape)
    self.assertEqual(params['kernel'].dtype, self.xp.float32)
    self.assertEqual(params['bias'].dtype, self.xp.float32)

  def _assert_identity_conditioning(
      self,
      combination: spec.Conditioning.Combination,
      x: Any,
      c: Any,
      expected: Any,
  ) -> None:
    """Checks the `layer` output of IDENTITY projection against `expected`."""
    constants = {'test': c}
    layer = self.init_layer(
        self.sl.Conditioning.Config('test', IDENTITY, combination).make(),
        x,
        constants=constants,
    )
    y = layer.layer(x, training=False, constants=constants).mask_invalid()
    self.assertSequencesClose(y, expected)


class ConditioningTest(BaseConditioningTest):
  """Shared behavior tests for Conditioning."""

  def test_config_defaults(self):
    self.assertConfigDefaults(
        self.sl.Conditioning.Config,
        {
            'projection_channel_shape': None,
            'streaming': False,
            'compute_dtype': None,
            'affine_scale_offset': 1.0,
            'name': None,
        },
        conditioning_name='cond',
        projection=IDENTITY,
        combination=ADD,
    )
    config = self.sl.Conditioning.Config(
        'cond', LINEAR, ADD, projection_channel_shape=[2, 1]
    )
    self.assertEqual(config.projection_channel_shape, (2, 1))
    self.assertIsInstance(hash(config), int)
    self.assertIs(
        self.sl.Conditioning.Projection,
        spec.Conditioning.Projection,
    )
    self.assertIs(
        self.sl.Conditioning.Combination,
        spec.Conditioning.Combination,
    )

  @parameterized.parameters(*_CHANNEL_SHAPE_CASES)
  def test_conditioning_sequence(self, *case):
    self._assert_conditioning_contract(*case)

  @parameterized.parameters(
      (IDENTITY, CONCAT, (2, 5), tuple(), (2, 6)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), tuple(), (2, 6)),
      (LINEAR, ADD, (5,), (7,), (5,)),
      (LINEAR_AFFINE, AFFINE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SCALE, (5,), (7,), (5,)),
      (LINEAR, AFFINE_SHIFT, (5,), (7,), (5,)),
  )
  def test_conditioning_sequence_streaming(self, *case):
    self._assert_conditioning_contract(
        *case, streaming=True, stream_constants=True
    )

  @parameterized.parameters(*_PROJECTION_CHANNEL_SHAPE_CASES)
  def test_projection_channel_shape(
      self,
      projection,
      combination,
      x_channel_shape,
      c_channel_shape,
      projection_channel_shape,
      expected_channel_shape,
  ):
    self._assert_conditioning_contract(
        projection,
        combination,
        x_channel_shape,
        c_channel_shape,
        expected_channel_shape,
        projection_channel_shape=projection_channel_shape,
        atol=1e-5,
    )

  @parameterized.parameters(*_CHANNEL_SHAPE_CASES)
  def test_conditioning_tensor(self, *case):
    self._assert_conditioning_contract(*case, tensor_constant=True)

  @parameterized.parameters(
      (IDENTITY, ADD, (5,), (6,)),
      (IDENTITY, ADD, (3, 4, 5), (2, 5)),
      (IDENTITY, CONCAT, (2, 5), (3, 7)),
      (IDENTITY, CONCAT_BEFORE, (2, 5), (3, 7)),
  )
  def test_conditioning_invalid_shapes(
      self, projection, combination, x_channel_shape, c_channel_shape
  ):
    batch_size, time = 2, 16
    x = self.random_sequence(batch_size, time, *x_channel_shape, low_length=8)
    c = self.random_sequence(batch_size, time, *c_channel_shape, low_length=8)
    layer = self.sl.Conditioning.Config(
        'test', projection, combination, name='conditioning_layer'
    ).make()
    constants = {'test': c}
    layer = self.init_layer(layer, x, constants=constants, bind_only=True)
    s0 = layer.get_initial_state(
        x.shape[0], x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises(ValueError):
      layer.get_output_shape(x.channel_shape, constants=constants)
    with self.assertRaises((ValueError, TypeError)):
      layer.layer(x, training=False, constants=constants)
    with self.assertRaises((ValueError, TypeError)):
      layer.step(x, s0, training=False, constants=constants)

  def test_condition_sequence_add_combination(self):
    x = self.sl.Sequence(
        self._float_tensor([
            [[1, 2, 3], [4, 5, 6], [0, 0, 0]],
            [[0, 0, 0], [2, 4, 6], [3, 5, 7]],
        ]),
        self.xp.array([[True, True, False], [False, True, True]]),
    )
    c = self.sl.Sequence(
        self._float_tensor([
            [
                [[0, 0, 0], [0, 0, 0]],
                [[-1, -2, -3], [-5, -6, -7]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            [
                [[-4, -3, -2], [-8, -7, -6]],
                [[0, 0, 0], [0, 0, 0]],
                [[-2, -4, -6], [-1, -3, -5]],
            ],
        ]),
        self.xp.array([[False, True, False], [True, False, True]]),
    )
    expected = self.sl.Sequence(
        self._float_tensor([
            [
                [[0, 0, 0], [0, 0, 0]],
                [[4 - 1, 5 - 2, 6 - 3], [4 - 5, 5 - 6, 6 - 7]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            [
                [[0, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [0, 0, 0]],
                [[3 - 2, 5 - 4, 7 - 6], [3 - 1, 5 - 3, 7 - 5]],
            ],
        ]),
        self.xp.array([[False, True, False], [False, False, True]]),
    )
    self._assert_identity_conditioning(ADD, x, c, expected)

  def test_condition_tensor_add_combination(self):
    x = self.sl.Sequence(
        self._float_tensor([
            [[1, 2, 3], [4, 5, 6], [0, 0, 0]],
            [[0, 0, 0], [2, 4, 6], [3, 5, 7]],
        ]),
        self.xp.array([[True, True, False], [False, True, True]]),
    )
    c = self._float_tensor(
        [[[-1, -2, -3], [-5, -6, -7]], [[-4, -3, -2], [-8, -7, -6]]]
    )
    expected = self.sl.Sequence(
        self._float_tensor([
            [
                [[1 - 1, 2 - 2, 3 - 3], [1 - 5, 2 - 6, 3 - 7]],
                [[4 - 1, 5 - 2, 6 - 3], [4 - 5, 5 - 6, 6 - 7]],
                [[0, 0, 0], [0, 0, 0]],
            ],
            [
                [[0, 0, 0], [0, 0, 0]],
                [[2 - 4, 4 - 3, 6 - 2], [2 - 8, 4 - 7, 6 - 6]],
                [[3 - 4, 5 - 3, 7 - 2], [3 - 8, 5 - 7, 7 - 6]],
            ],
        ]),
        self.xp.array([[True, True, False], [False, True, True]]),
    )
    self._assert_identity_conditioning(ADD, x, c, expected)

  def test_condition_sequence_concat_combinations(self):
    x = self.sl.Sequence(
        self._float_tensor([
            [
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1], [8, 7, 6, 5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[2, 4, 6, 8], [1, 3, 5, 7]],
            ],
        ]),
        self.xp.array([[False, True, False], [True, False, True]]),
    )
    c = self.sl.Sequence(
        self._float_tensor([
            [[-1, -2], [-3, -4], [-5, -6]],
            [[-1, -3], [-3, -5], [-7, -9]],
        ]),
        self.xp.array([[True, True, False], [False, True, True]]),
    )
    expected_mask = self.xp.array([[False, True, False], [False, False, True]])
    zeros = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
    for combination, expected_values in (
        (
            CONCAT,
            [
                [zeros, [[1, 2, 3, 4, -3, -4], [5, 6, 7, 8, -3, -4]], zeros],
                [zeros, zeros, [[2, 4, 6, 8, -7, -9], [1, 3, 5, 7, -7, -9]]],
            ],
        ),
        (
            CONCAT_BEFORE,
            [
                [zeros, [[-3, -4, 1, 2, 3, 4], [-3, -4, 5, 6, 7, 8]], zeros],
                [zeros, zeros, [[-7, -9, 2, 4, 6, 8], [-7, -9, 1, 3, 5, 7]]],
            ],
        ),
    ):
      with self.subTest(combination=combination):
        expected = self.sl.Sequence(
            self._float_tensor(expected_values), expected_mask
        )
        self._assert_identity_conditioning(combination, x, c, expected)

  def test_condition_tensor_concat_combinations(self):
    x = self.sl.Sequence(
        self._float_tensor([
            [
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[1, 2, 3, 4], [5, 6, 7, 8]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            [
                [[4, 3, 2, 1], [8, 7, 6, 5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
                [[2, 4, 6, 8], [1, 3, 5, 7]],
            ],
        ]),
        self.xp.array([[False, True, False], [True, False, True]]),
    )
    c = self._float_tensor([[-1, -2], [-3, -4]])
    zeros = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]
    for combination, expected_values in (
        (
            CONCAT,
            [
                [zeros, [[1, 2, 3, 4, -1, -2], [5, 6, 7, 8, -1, -2]], zeros],
                [
                    [[4, 3, 2, 1, -3, -4], [8, 7, 6, 5, -3, -4]],
                    zeros,
                    [[2, 4, 6, 8, -3, -4], [1, 3, 5, 7, -3, -4]],
                ],
            ],
        ),
        (
            CONCAT_BEFORE,
            [
                [zeros, [[-1, -2, 1, 2, 3, 4], [-1, -2, 5, 6, 7, 8]], zeros],
                [
                    [[-3, -4, 4, 3, 2, 1], [-3, -4, 8, 7, 6, 5]],
                    zeros,
                    [[-3, -4, 2, 4, 6, 8], [-3, -4, 1, 3, 5, 7]],
                ],
            ],
        ),
    ):
      with self.subTest(combination=combination):
        expected = self.sl.Sequence(self._float_tensor(expected_values), x.mask)
        self._assert_identity_conditioning(combination, x, c, expected)

  def test_conditioned_values_2d_sequences(self):
    x = self.sl.Sequence(
        self._float_tensor([[1, 2, 3], [4, 5, 6]]),
        self.xp.array([[False, True, False], [True, False, True]]),
    )
    c = self.sl.Sequence(
        self._float_tensor([[2, 4, 6], [3, 5, 7]]),
        self.xp.array([[True, True, False], [False, True, True]]),
    )
    expected_mask = self.xp.array([[False, True, False], [False, False, True]])
    for combination, expected_values in (
        (ADD, [[0, 2 + 4, 0], [0, 0, 6 + 7]]),
        (CONCAT, [[[0, 0], [2, 4], [0, 0]], [[0, 0], [0, 0], [6, 7]]]),
        (CONCAT_BEFORE, [[[0, 0], [4, 2], [0, 0]], [[0, 0], [0, 0], [7, 6]]]),
    ):
      with self.subTest(combination=combination):
        expected = self.sl.Sequence(
            self._float_tensor(expected_values), expected_mask
        )
        self._assert_identity_conditioning(combination, x, c, expected)

  def test_complex_affine_scale_offset_dtype(self):
    x = self.random_sequence(2, 4, 3, dtype=self.xp.float32)
    c = self.random_sequence(2, 4, 3, dtype=self.xp.float32)
    constants = {'test': c}

    # A complex offset promotes AFFINE and AFFINE_SCALE outputs to complex64
    # and leaves combinations that ignore the offset at float32.
    for projection, combination, expected_dtype in (
        (LINEAR_AFFINE, AFFINE, self.xp.complex64),
        (LINEAR, AFFINE_SCALE, self.xp.complex64),
        (LINEAR, ADD, self.xp.float32),
    ):
      layer = self.init_layer(
          self.sl.Conditioning.Config(
              'test',
              projection,
              combination,
              affine_scale_offset=1.0 + 0.5j,
          ).make(),
          x,
          constants=constants,
      )
      self.assertEqual(
          layer.get_output_dtype(self.xp.float32, constants=constants),
          expected_dtype,
      )
      y = layer.layer(x, training=False, constants=constants)
      self.assertEqual(y.dtype, expected_dtype)

  @parameterized.product(
      tuple(test_utils_spec.standard_dtype_configs())
      + (
          {
              'param_dtype': lambda xp: xp.float32,
              'input_dtype': lambda xp: xp.bfloat16,
              'compute_dtype': lambda xp: None,
          },
      ),
      projection_and_combination=(
          (IDENTITY, ADD),
          (LINEAR, ADD),
          (LINEAR_AFFINE, AFFINE),
      ),
  )
  def test_dtypes(
      self,
      param_dtype,
      input_dtype,
      compute_dtype,
      projection_and_combination,
  ):
    projection, combination = projection_and_combination
    param_dt = param_dtype(self.xp)
    input_dt = input_dtype(self.xp)
    compute_dt = compute_dtype(self.xp)
    x = self.random_sequence(2, 6, 4, low_length=3, dtype=input_dt)
    c = self.random_sequence(2, 6, 4, low_length=3, dtype=input_dt)
    constants = {'test': c}
    layer = self.sl.Conditioning.Config(
        'test',
        projection,
        combination,
        param_dtype=param_dt,
        compute_dtype=compute_dt,
        name='conditioning',
    ).make()
    layer = self.init_layer(layer, x, constants=constants)

    if projection == IDENTITY:
      expected_dtype = input_dt
    else:
      if compute_dt is not None:
        proj_dt = compute_dt
      elif input_dt == self.xp.float32 or param_dt == self.xp.float32:
        proj_dt = self.xp.float32
      else:
        proj_dt = self.xp.bfloat16
      expected_dtype = (
          self.xp.float32
          if (input_dt == self.xp.float32 or proj_dt == self.xp.float32)
          else self.xp.bfloat16
      )

    self.assertEqual(
        layer.get_output_dtype(input_dt, constants=constants), expected_dtype
    )
    self.assertEqual(layer.get_output_dtype(input_dt), expected_dtype)
    low_precision_grad = (
        param_dt != self.xp.float32
        or input_dt != self.xp.float32
        or (compute_dt is not None and compute_dt != self.xp.float32)
    )
    self.verify_contract(
        layer,
        x,
        training=False,
        pad_constants=True,
        constants=constants,
        atol=2e-2 if expected_dtype != self.xp.float32 else 1e-5,
        rtol=2e-2 if expected_dtype != self.xp.float32 else 1e-5,
        grad_atol=1e-1 if low_precision_grad else 1e-5,
        grad_rtol=1e-1 if low_precision_grad else 1e-5,
    )

  def test_missing_constants_and_invalid_combination_pairs(self):
    x = self.random_sequence(2, 4, 3)
    c = self.random_sequence(2, 4, 3)
    constants = {'test': c}

    for streaming in (False, True):
      layer = self.init_layer(
          self.sl.Conditioning.Config(
              'test', IDENTITY, ADD, streaming=streaming
          ).make(),
          x,
          constants=constants,
      )
      for bad_constants in (None, {}, {'other': c}, {'test': 'not_an_array'}):
        with self.assertRaises(ValueError):
          layer.get_initial_state(
              2, x.channel_spec, training=False, constants=bad_constants
          )
        with self.assertRaises(ValueError):
          layer.layer(x, training=False, constants=bad_constants)

    # Incompatible batch/time shapes in layer and step raise ValueError.
    layer_ns = self.init_layer(
        self.sl.Conditioning.Config('test', IDENTITY, ADD).make(),
        x,
        constants=constants,
    )
    c_bad_time = self.random_sequence(2, 5, 3)
    with self.assertRaises(ValueError):
      layer_ns.layer(x, training=False, constants={'test': c_bad_time})
    c_bad_batch = self.random_sequence(3, 4, 3)
    state = layer_ns.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    with self.assertRaises((ValueError, TypeError)):
      layer_ns.step(x, state, training=False, constants={'test': c_bad_batch})

    # Incompatible (projection, combination) pairs raise ValueError.
    for proj, comb in (
        (IDENTITY, AFFINE),
        (IDENTITY, AFFINE_SHIFT),
        (IDENTITY, AFFINE_SCALE),
        (LINEAR, AFFINE),
        (LINEAR_AFFINE, ADD),
    ):
      bad_layer = self.init_layer(
          self.sl.Conditioning.Config('test', proj, comb).make(),
          x,
          constants=constants,
          bind_only=True,
      )
      with self.assertRaises(ValueError):
        bad_layer.get_output_dtype(self.xp.float32)
      with self.assertRaises(ValueError):
        bad_layer.get_output_shape(x.channel_shape, constants=constants)
      with self.assertRaises(ValueError):
        bad_layer.layer(x, training=False, constants=constants)

  def test_receptive_field_per_step(self):
    for proj, comb in (
        (IDENTITY, ADD),
        (LINEAR, CONCAT),
        (LINEAR_AFFINE, AFFINE),
    ):
      for streaming in (False, True):
        layer = self.sl.Conditioning.Config(
            'test', proj, comb, streaming=streaming
        ).make()
        self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})
        self.assertEqual(layer.receptive_field, (0, 0))

  def test_output_spec_before_init_and_imputed_param_shapes(self):
    x = self.random_sequence(2, 4, 2, 5, dtype=self.xp.bfloat16)
    c = self.random_sequence(2, 4, 3, 7, dtype=self.xp.bfloat16)
    constants = {'cond': c}
    layer = self.sl.Conditioning.Config(
        'cond',
        LINEAR_AFFINE,
        AFFINE,
        param_dtype=self.xp.float32,
        compute_dtype=self.xp.bfloat16,
    ).make()

    # Pre-allocation shape/dtype queries (including list input_shape).
    self.assertEqual(
        layer.get_output_shape([2, 5], constants=constants), (2, 5)
    )
    self.assertEqual(
        layer.get_output_dtype(self.xp.bfloat16, constants=constants),
        self.xp.bfloat16,
    )
    out_spec = layer.get_output_spec(x.channel_spec, constants=constants)
    self.assertEqual(tuple(out_spec.shape), (2, 5))
    self.assertEqual(out_spec.dtype, self.xp.bfloat16)

    layer = self.init_layer(layer, x, constants=constants)
    params = self.conditioning_params(layer)
    self.assertEqual(tuple(params['kernel'].shape), (3, 7, 2, 2, 5))
    self.assertEqual(tuple(params['bias'].shape), (2, 2, 5))

  def test_step_past_end_of_conditioning(self):
    # Conditioning has length 3, while x has length 6 stepped in chunks of 2.
    x_vals = np.arange(2 * 6 * 2, dtype=np.float32).reshape(2, 6, 2)
    x = self.sl.Sequence(
        self.xp.array(x_vals),
        self.xp.array(np.ones((2, 6), dtype=bool)),
    )
    c_vals = np.full((2, 3, 2), 10.0, dtype=np.float32)
    c = self.sl.Sequence(
        self.xp.array(c_vals),
        self.xp.array(np.ones((2, 3), dtype=bool)),
    )
    constants = {'c': c}
    layer = self.init_layer(
        self.sl.Conditioning.Config('c', IDENTITY, ADD, streaming=False).make(),
        x[:, :3],
        constants=constants,
    )
    state = layer.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    parts = []
    for start, end in ((0, 2), (2, 4), (4, 6)):
      y_chunk, state = layer.step(
          x[:, start:end], state, training=False, constants=constants
      )
      self.assertEqual(y_chunk.shape, (2, 2, 2))
      parts.append(y_chunk)
    y = self.sl.Sequence.concatenate_sequences(parts).mask_invalid()

    expected_mask = np.array([[True, True, True, False, False, False]] * 2)
    np.testing.assert_array_equal(np.asarray(y.mask), expected_mask)
    expected_vals = np.zeros_like(x_vals)
    expected_vals[:, :3, :] = x_vals[:, :3, :] + 10.0
    np.testing.assert_allclose(
        _to_np_f64(self.xp, y.values), expected_vals, rtol=1e-5, atol=1e-5
    )

  def test_zero_length(self):
    x_init = self.random_sequence(2, 2, 4)
    c_init = self.random_sequence(2, 4, 4)
    x_empty = self.sl.Sequence(
        self.xp.zeros((2, 0, 4), dtype=self.xp.float32),
        self.xp.zeros((2, 0), dtype=self.xp.bool_),
    )
    c_empty = self.sl.Sequence(
        self.xp.zeros((2, 0, 4), dtype=self.xp.float32),
        self.xp.zeros((2, 0), dtype=self.xp.bool_),
    )

    # (a) streaming=True with empty conditioning
    l_stream = self.init_layer(
        self.sl.Conditioning.Config('c', LINEAR, ADD, streaming=True).make(),
        x_init,
        constants={'c': c_init[:, :2]},
    )
    y_l_stream = l_stream.layer(
        x_empty, training=False, constants={'c': c_empty}
    )
    self.assertEqual(y_l_stream.shape, (2, 0, 4))
    s_stream = l_stream.get_initial_state(
        2, x_empty.channel_spec, training=False, constants={'c': c_empty}
    )
    y_s_stream, _ = l_stream.step(
        x_empty, s_stream, training=False, constants={'c': c_empty}
    )
    self.assertEqual(y_s_stream.shape, (2, 0, 4))

    # (b) streaming=False with non-empty and empty conditioning in step
    l_nonstream = self.init_layer(
        self.sl.Conditioning.Config(
            'c', LINEAR_AFFINE, AFFINE, streaming=False
        ).make(),
        x_init,
        constants={'c': c_init[:, :2]},
    )
    for c_case in (c_init, c_empty):
      s0 = l_nonstream.get_initial_state(
          2, x_empty.channel_spec, training=False, constants={'c': c_case}
      )
      y_s, _ = l_nonstream.step(
          x_empty, s0, training=False, constants={'c': c_case}
      )
      self.assertEqual(y_s.shape, (2, 0, 4))

  @parameterized.parameters(
      (ADD, (5,), (2, 5)),
      (CONCAT, (2,), (2, 7)),
      (CONCAT_BEFORE, (2,), (2, 7)),
  )
  def test_condition_tensor_zero_length_sequence(
      self, combination, c_channel_shape, expected_channel_shape
  ):
    """A tensor condition broadcasts over a physically empty time axis."""
    batch_size = 2
    x = self.random_sequence(batch_size, 4, 2, 5)
    constants = {
        'test': self.xp.array(
            np.ones((batch_size,) + c_channel_shape, dtype=np.float32)
        )
    }
    layer = self.init_layer(
        self.sl.Conditioning.Config(
            'test', IDENTITY, combination, name='conditioning_layer'
        ).make(),
        x,
        constants=constants,
    )

    x_empty = x[:, :0]
    y_layer = layer.layer(x_empty, training=False, constants=constants)
    state = layer.get_initial_state(
        batch_size, x_empty.channel_spec, training=False, constants=constants
    )
    y_step, _ = layer.step(x_empty, state, training=False, constants=constants)
    for y in (y_layer, y_step):
      self.assertEqual(y.shape, (batch_size, 0) + expected_channel_shape)
      self.assertEqual(y.mask.shape, (batch_size, 0))

  def test_default_kernel_init_is_nonzero(self):
    x = self.random_sequence(2, 3, 64)
    c = self.random_sequence(2, 3, 64)
    layer = self.init_layer(
        self.sl.Conditioning.Config('c', LINEAR, ADD).make(),
        x,
        constants={'c': c},
    )
    kernel = _to_np_f64(self.xp, self.conditioning_params(layer)['kernel'])
    expected_std = 1.0 / math.sqrt(64.0)
    np.testing.assert_allclose(kernel.std(), expected_std, atol=0.03)

  def test_invalid_dtypes_and_scalar_constant_rejected(self):
    x_float = self.random_sequence(2, 4, 3, dtype=self.xp.float32)
    c_float = self.random_sequence(2, 4, 3, dtype=self.xp.float32)
    x_int = self.sl.Sequence(
        self.xp.array(np.ones((2, 4, 3), dtype=np.int32)),
        self.xp.array(np.ones((2, 4), dtype=bool)),
    )
    c_int = self.sl.Sequence(
        self.xp.array(np.ones((2, 4, 3), dtype=np.int32)),
        self.xp.array(np.ones((2, 4), dtype=bool)),
    )
    x_bool = self.sl.Sequence(
        self.xp.array(np.ones((2, 4, 3), dtype=bool)),
        self.xp.array(np.ones((2, 4), dtype=bool)),
    )
    c_bool = self.sl.Sequence(
        self.xp.array(np.ones((2, 4, 3), dtype=bool)),
        self.xp.array(np.ones((2, 4), dtype=bool)),
    )

    # 0D scalar array constant is rejected (must have at least a batch axis).
    scalar_layer = self.init_layer(
        self.sl.Conditioning.Config('c', IDENTITY, ADD).make(),
        x_float,
        constants={'c': c_float},
        bind_only=True,
    )
    scalar_const = {'c': self.xp.array(np.float32(1.0))}
    with self.assertRaises(ValueError):
      scalar_layer.get_output_shape((3,), constants=scalar_const)
    with self.assertRaises(ValueError):
      scalar_layer.get_initial_state(
          2, x_float.channel_spec, training=False, constants=scalar_const
      )
    with self.assertRaises(ValueError):
      scalar_layer.layer(x_float, training=False, constants=scalar_const)

    # LINEAR and LINEAR_AFFINE require floating-point or complex x and c.
    for proj, comb in ((LINEAR, ADD), (LINEAR_AFFINE, AFFINE)):
      lin_layer = self.init_layer(
          self.sl.Conditioning.Config('c', proj, comb).make(),
          x_float,
          constants={'c': c_float},
          bind_only=True,
      )
      for bad_dt in (self.xp.int32, self.xp.bool_):
        with self.assertRaises(ValueError):
          lin_layer.get_output_dtype(bad_dt, constants={'c': c_float})
        with self.assertRaises(ValueError):
          lin_layer.get_output_dtype(
              self.xp.float32,
              constants={
                  'c': c_int if bad_dt == self.xp.int32 else c_bool,
              },
          )
      with self.assertRaises(ValueError):
        self.init_layer(
            self.sl.Conditioning.Config('c', proj, comb).make(),
            x_int,
            constants={'c': c_float},
        )

    # IDENTITY + ADD/MUL reject boolean x or c while allowing int32;
    # IDENTITY + CONCAT allows boolean x and c.
    for comb in (ADD, MUL):
      id_arith = self.init_layer(
          self.sl.Conditioning.Config('c', IDENTITY, comb).make(),
          x_float,
          constants={'c': c_float},
          bind_only=True,
      )
      with self.assertRaises(ValueError):
        id_arith.get_output_dtype(self.xp.bool_, constants={'c': c_float})
      with self.assertRaises(ValueError):
        id_arith.get_output_dtype(self.xp.float32, constants={'c': c_bool})
      with self.assertRaises(ValueError):
        id_arith.layer(x_bool, training=False, constants={'c': c_bool})

    id_int = self.init_layer(
        self.sl.Conditioning.Config('c', IDENTITY, ADD).make(),
        x_int,
        constants={'c': c_int},
    )
    self.assertEqual(
        id_int.layer(x_int, training=False, constants={'c': c_int}).dtype,
        self.xp.int32,
    )
    id_cat = self.init_layer(
        self.sl.Conditioning.Config('c', IDENTITY, CONCAT).make(),
        x_bool,
        constants={'c': c_bool},
    )
    self.assertEqual(
        id_cat.layer(x_bool, training=False, constants={'c': c_bool}).dtype,
        self.xp.bool_,
    )
