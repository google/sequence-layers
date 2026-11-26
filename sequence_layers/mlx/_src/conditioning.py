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
"""Conditioning sequence layers for MLX."""

import dataclasses
from typing import override

import mlx.core as mx
from sequence_layers.mlx import initializers
from sequence_layers.mlx import typing
from sequence_layers.mlx._src import types
from sequence_layers.mlx._src import utils
from sequence_layers.specs._src import conditioning as spec

__all__ = (
    # go/keep-sorted start
    'Conditioning',
    # go/keep-sorted end
)


def _sequence_unstack(
    seq: types.Sequence,
) -> tuple[types.Sequence, types.Sequence]:
  """Splits an affine conditioning sequence along channel axis 2."""
  seq_type = type(seq)
  return (
      seq_type(seq.values[:, :, 0], seq.mask),
      seq_type(seq.values[:, :, 1], seq.mask),
  )


def _batched_time_slice(
    x: types.Sequence,
    begin: typing.Int[typing.ArrayT, 'B'],
    size: int,
) -> types.Sequence:
  """Slices `size` steps from per-batch `begin`, masking past-end steps."""
  time = x.shape[1]
  if not time:
    return x.pad_time(0, size, valid=False)

  available = mx.maximum(time - begin, 0)
  valid_size = mx.minimum(size, available)
  steps = mx.arange(size, dtype=mx.int32)[None, :]
  time_indices = mx.minimum(begin[:, None] + steps, max(0, time - 1))
  valid_mask = steps < valid_size[:, None]
  mask = mx.logical_and(
      valid_mask, mx.take_along_axis(x.mask, time_indices, axis=1)
  )
  val_indices = time_indices.reshape(time_indices.shape + (1,) * (x.ndim - 2))
  values = mx.take_along_axis(x.values, val_indices, axis=1)
  return type(x)(values, mask)


def _get_conditioning(
    layer: types.SequenceLayer,
    conditioning_name: str,
    constants: types.Constants | None,
) -> mx.array | types.Sequence:
  """Reads and validates the conditioning signal from `constants`."""
  if constants is None:
    raise ValueError(
        f'{layer} requires the conditioning to be provided via '
        f'constants, got: {constants}'
    )
  conditioning = constants.get(conditioning_name)
  if conditioning is None:
    raise ValueError(
        f'{layer} expected {conditioning_name} to be present in '
        f'constants, got: {constants}'
    )
  if not isinstance(conditioning, (mx.array, types.Sequence)):
    raise ValueError(
        f'Unexpected conditioning "{conditioning_name}" having '
        f'type: {type(conditioning)}: {conditioning=}'
    )
  if isinstance(conditioning, mx.array) and conditioning.ndim < 1:
    raise ValueError(
        f'Expected conditioning tensor "{conditioning_name}" to have at least'
        f' a batch dimension, got shape {conditioning.shape}.'
    )
  return conditioning


def _tensor_to_fake_sequence(t: mx.array) -> types.MaskedSequence:
  """Wraps a [batch, *channels] tensor as a [batch, 1, *channels] sequence."""
  return types.MaskedSequence(
      mx.expand_dims(t, axis=1),
      mx.ones((t.shape[0], 1), dtype=mx.bool_),
  )


def _promote_with_python_scalar(
    dtype: types.DType, scalar: complex
) -> types.DType:
  """Matches JAX weak-type `result_type(dtype, scalar)` for scale offset."""
  if isinstance(scalar, complex):
    return mx.result_type(dtype, mx.complex64)
  if isinstance(scalar, float) and not mx.issubdtype(dtype, mx.inexact):
    return mx.result_type(dtype, mx.float32)
  return dtype


def _add_affine_offset(values: mx.array, offset: complex) -> mx.array:
  """Adds `offset` to `values` preserving weak-type dtype promotion."""
  out_dt = _promote_with_python_scalar(values.dtype, offset)
  return values.astype(out_dt) + mx.array(offset, dtype=out_dt)


def _projection_equation_and_shapes(
    input_shape: types.Shape,
    cond_channel_shape: types.Shape,
    projection: spec.Conditioning.Projection,
    projection_channel_shape: types.ShapeLike | None,
) -> tuple[str, types.Shape, types.Shape]:
  """Builds the `DenseShaped` einsum equation and parameter shapes."""
  proj_shape = (
      tuple(projection_channel_shape)
      if projection_channel_shape is not None
      else tuple(input_shape)
  )
  output_shape = (
      (2,) + proj_shape
      if projection == spec.Conditioning.Projection.LINEAR_AFFINE
      else proj_shape
  )
  in_dims = ''.join(chr(ord('a') + i) for i in range(len(cond_channel_shape)))
  out_dims = ''.join(
      chr(ord('a') + i + len(cond_channel_shape))
      for i in range(len(output_shape))
  )
  in_w_dims = in_dims if in_dims else 'I'
  out_w_dims = out_dims if out_dims else 'O'
  in_k_shape = tuple(cond_channel_shape) if cond_channel_shape else (1,)
  out_k_shape = output_shape if output_shape else (1,)
  equation = f'...{in_dims},{in_w_dims}{out_w_dims}->...{out_dims}'
  return equation, in_k_shape + out_k_shape, out_k_shape


class Conditioning(
    types.SequenceLayer,
    spec.Conditioning[types.Sequence, types.ChannelSpec],
):
  """Conditions sequence `x` on conditioning signal `c` from `constants`.

  Computes `Combine(x, Project(c))` time-synchronously, reading `c` from
  `constants[conditioning_name]` as either a `Sequence` or a [batch, ...] array
  broadcast across time.

  During `step()`, `streaming=False` slices a `Sequence` conditioning signal
  using a per-batch time index in `state`, whereas `streaming=True` expects `c`
  to be stepped in lockstep with `x` and carries empty state `()`.
  """

  Projection = spec.Conditioning.Projection  # pylint: disable=invalid-name
  Combination = spec.Conditioning.Combination  # pylint: disable=invalid-name

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conditioning.Config):
    """Configuration for Conditioning."""

    # Key in constants holding the conditioning Sequence or [batch, ...] array.
    conditioning_name: str
    # Projection applied to the conditioning signal before combination.
    projection: spec.Conditioning.Projection
    # Combination applied between x and the projected conditioning signal.
    combination: spec.Conditioning.Combination
    # Target channel shape when projection is LINEAR or LINEAR_AFFINE. Defaults
    # to x.channel_shape when None.
    projection_channel_shape: types.ShapeLike | None = None
    # If true, expects the conditioning Sequence to be streamed in lockstep with
    # x during step().
    streaming: bool = False
    compute_dtype: types.DType | None = None
    param_dtype: types.DType = mx.float32
    kernel_init: types.Initializer = initializers.lecun_normal()
    bias_init: types.Initializer = initializers.zeros_init()
    # Additive offset applied to the scale in AFFINE and AFFINE_SCALE.
    affine_scale_offset: complex = 1.0
    name: str | None = None

    @override
    def make(self) -> 'Conditioning':
      return Conditioning(self)

  config: Config
  kernel: mx.array | None
  bias: mx.array | None

  def __init__(self, config: Config):
    super().__init__()
    self.config = config
    self.kernel = None
    self.bias = None

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (0, 0)}

  def _validate(self) -> None:
    if (
        self.config.combination == self.Combination.AFFINE
        and self.config.projection != self.Projection.LINEAR_AFFINE
    ):
      raise ValueError('AFFINE combination requires LINEAR_AFFINE projection.')
    if (
        self.config.combination == self.Combination.AFFINE_SHIFT
        and self.config.projection != self.Projection.LINEAR
    ):
      raise ValueError('AFFINE_SHIFT combination requires LINEAR projection.')
    if (
        self.config.combination == self.Combination.AFFINE_SCALE
        and self.config.projection != self.Projection.LINEAR
    ):
      raise ValueError('AFFINE_SCALE combination requires LINEAR projection.')
    if (
        self.config.combination != self.Combination.AFFINE
        and self.config.projection == self.Projection.LINEAR_AFFINE
    ):
      raise ValueError('LINEAR_AFFINE projection requires AFFINE combination.')

  def _get_conditioning_channel_shape(
      self, constants: types.Constants | None
  ) -> types.Shape:
    conditioning = _get_conditioning(
        self, self.config.conditioning_name, constants
    )
    if isinstance(conditioning, types.Sequence):
      return conditioning.channel_shape
    return tuple(conditioning.shape[1:])

  def _get_conditioning_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None,
  ) -> types.DType:
    if constants is None or self.config.conditioning_name not in constants:
      return input_dtype
    return _get_conditioning(
        self, self.config.conditioning_name, constants
    ).dtype

  def _projected_condition_shape(
      self, input_shape: types.Shape, condition_shape: types.Shape
  ) -> types.Shape:
    proj_shape = (
        tuple(self.config.projection_channel_shape)
        if self.config.projection_channel_shape is not None
        else input_shape
    )
    match self.config.projection:
      case self.Projection.IDENTITY:
        return condition_shape
      case self.Projection.LINEAR:
        return proj_shape
      case self.Projection.LINEAR_AFFINE:
        return (2,) + proj_shape
      case _:
        raise ValueError(
            f'Unsupported projection: {self.config.projection}; expected one'
            f' of {[m.name for m in self.Projection]}.'
        )

  def _build(
      self,
      input_spec: types.ChannelSpec,
      *,
      constants: types.Constants | None = None,
  ) -> None:
    """Initializes missing `kernel` and `bias` and checks preloaded shapes."""
    self._validate()
    if self.config.projection == self.Projection.IDENTITY:
      return
    cond_channel_shape = self._get_conditioning_channel_shape(constants)
    _, kernel_shape, bias_shape = _projection_equation_and_shapes(
        tuple(input_spec.shape),
        cond_channel_shape,
        self.config.projection,
        self.config.projection_channel_shape,
    )
    for param_name, param, expected_shape in (
        ('kernel', self.kernel, kernel_shape),
        ('bias', self.bias, bias_shape),
    ):
      if param is not None and tuple(param.shape) != tuple(expected_shape):
        raise ValueError(
            f'{type(self).__name__}(name={self.name}) has {param_name} shape'
            f' {tuple(param.shape)}, expected {tuple(expected_shape)}.'
        )
    if self.kernel is None:
      self.kernel = types.asarray(
          self.config.kernel_init(None, kernel_shape, self.config.param_dtype)
      )
    if self.bias is None:
      self.bias = types.asarray(
          self.config.bias_init(None, bias_shape, self.config.param_dtype)
      )

  @override
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    self._validate()
    conditioning_dtype = self._get_conditioning_dtype(input_dtype, constants)
    requires_inexact = self.config.projection in (
        self.Projection.LINEAR,
        self.Projection.LINEAR_AFFINE,
    ) or self.config.combination in (
        self.Combination.AFFINE,
        self.Combination.AFFINE_SCALE,
    )
    if requires_inexact:
      if not mx.issubdtype(input_dtype, mx.inexact) or not mx.issubdtype(
          conditioning_dtype, mx.inexact
      ):
        raise ValueError(
            f'{type(self).__name__} with {self.config.projection=} and'
            f' {self.config.combination=} requires floating-point or complex'
            f' dtypes, got {input_dtype=} and {conditioning_dtype=}.'
        )
    elif self.config.combination in (
        self.Combination.ADD,
        self.Combination.AFFINE_SHIFT,
        self.Combination.MUL,
    ) and (input_dtype == mx.bool_ or conditioning_dtype == mx.bool_):
      raise ValueError(
          f'{type(self).__name__} with {self.config.combination=} does not'
          ' support boolean input dtype.'
      )
    match self.config.projection:
      case self.Projection.IDENTITY:
        projected_dtype = conditioning_dtype
      case self.Projection.LINEAR | self.Projection.LINEAR_AFFINE:
        if self.config.compute_dtype is not None:
          projected_dtype = utils.get_promoted_dtype(
              dtype=self.config.compute_dtype
          )
        else:
          projected_dtype = utils.get_promoted_dtype(
              conditioning_dtype, self.config.param_dtype
          )
      case _:
        raise ValueError(
            f'Unsupported projection: {self.config.projection}; expected one'
            f' of {[m.name for m in self.Projection]}.'
        )
    if self.config.combination in (
        self.Combination.AFFINE,
        self.Combination.AFFINE_SCALE,
    ):
      projected_dtype = _promote_with_python_scalar(
          projected_dtype, self.config.affine_scale_offset
      )
    return mx.result_type(input_dtype, projected_dtype)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    self._validate()
    in_shape = tuple(input_shape)
    cond_shape = self._get_conditioning_channel_shape(constants)
    proj_shape = self._projected_condition_shape(in_shape, cond_shape)
    match self.config.combination:
      case (
          self.Combination.ADD
          | self.Combination.MUL
          | self.Combination.AFFINE_SHIFT
          | self.Combination.AFFINE_SCALE
      ):
        return tuple(mx.broadcast_shapes(in_shape, proj_shape))
      case self.Combination.CONCAT | self.Combination.CONCAT_BEFORE:
        input_inner = in_shape[-1] if in_shape else 1
        proj_inner = proj_shape[-1] if proj_shape else 1
        outer = tuple(mx.broadcast_shapes(in_shape[:-1], proj_shape[:-1]))
        return outer + (input_inner + proj_inner,)
      case self.Combination.AFFINE:
        return tuple(mx.broadcast_shapes(in_shape, proj_shape[1:]))
      case _:
        raise ValueError(
            f'Unsupported combination: {self.config.combination}; expected one'
            f' of {[m.name for m in self.Combination]}.'
        )

  def _project(
      self, x: types.Sequence, conditioning: types.Sequence
  ) -> types.Sequence:
    self._validate()
    if self.config.projection == self.Projection.IDENTITY:
      return conditioning
    equation, _, _ = _projection_equation_and_shapes(
        x.channel_shape,
        conditioning.channel_shape,
        self.config.projection,
        self.config.projection_channel_shape,
    )
    assert self.kernel is not None and self.bias is not None
    kernel = self.kernel
    bias = self.bias
    dtype = utils.get_promoted_dtype(
        conditioning.dtype,
        self.config.param_dtype,
        dtype=self.config.compute_dtype,
    )
    return conditioning.apply_values(
        lambda v: utils.einsum_project(
            v, kernel, bias, equation=equation, dtype=dtype
        )
    )

  def _combine(
      self, x: types.Sequence, conditioning: types.Sequence
  ) -> types.Sequence:
    self._validate()
    offset = self.config.affine_scale_offset
    match self.config.combination:
      case self.Combination.ADD | self.Combination.AFFINE_SHIFT:
        return utils.sequence_broadcast_add(x, conditioning)
      case self.Combination.CONCAT:
        return utils.sequence_broadcast_concat(x, conditioning)
      case self.Combination.CONCAT_BEFORE:
        return utils.sequence_broadcast_concat(conditioning, x)
      case self.Combination.AFFINE:
        scale, shift = _sequence_unstack(conditioning)
        scale = scale.apply_values(lambda v: _add_affine_offset(v, offset))
        return utils.sequence_broadcast_affine(x, scale, shift)
      case self.Combination.AFFINE_SCALE:
        scale = conditioning.apply_values(
            lambda v: _add_affine_offset(v, offset)
        )
        return utils.sequence_broadcast_product(x, scale)
      case self.Combination.MUL:
        return utils.sequence_broadcast_product(x, conditioning)
      case _:
        raise ValueError(
            f'Unsupported combination: {self.config.combination}; expected one'
            f' of {[m.name for m in self.Combination]}.'
        )

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del input_spec, training
    conditioning = _get_conditioning(
        self, self.config.conditioning_name, constants
    )
    if isinstance(conditioning, types.Sequence) and not self.config.streaming:
      return mx.zeros((batch_size,), dtype=mx.int32)
    return ()

  @override
  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    self._build(x.channel_spec, constants=constants)
    conditioning = _get_conditioning(
        self, self.config.conditioning_name, constants
    )
    if not isinstance(conditioning, types.Sequence):
      conditioning = _tensor_to_fake_sequence(conditioning)
    try:
      bcast_shape = mx.broadcast_shapes(x.shape[:2], conditioning.shape[:2])
      utils.assert_is_compatible_with(x.shape[:2], bcast_shape)
    except ValueError as exc:
      raise ValueError(
          f'Conditioning(name={self.name}, '
          f'conditioning_name={self.config.conditioning_name}): incompatible'
          ' shapes'
      ) from exc
    return self._combine(x, self._project(x, conditioning))

  @override
  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training
    self._build(x.channel_spec, constants=constants)
    conditioning = _get_conditioning(
        self, self.config.conditioning_name, constants
    )
    conditioning_batch_shape = conditioning.shape[:1]
    utils.assert_is_compatible_with(x.shape[:1], conditioning_batch_shape)
    if not isinstance(conditioning, types.Sequence):
      conditioning = _tensor_to_fake_sequence(conditioning)
    elif not self.config.streaming:
      time_index = state
      step_size = x.shape[1]
      conditioning = _batched_time_slice(conditioning, time_index, step_size)
      state = time_index + step_size
    return self._combine(x, self._project(x, conditioning)), state
