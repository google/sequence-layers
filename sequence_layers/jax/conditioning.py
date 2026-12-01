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
"""Conditioning layers."""

import abc
from collections.abc import Callable
import dataclasses
from typing import Any, cast, override

import flax
import flax.linen as nn
import jax
from jax.experimental import checkify
import jax.numpy as jnp
from sequence_layers.jax import dense
from sequence_layers.jax import meta
from sequence_layers.jax import simple
from sequence_layers.jax import utils
from sequence_layers.jax._src import types
from sequence_layers.specs._src import conditioning as spec

__all__ = (
    # go/keep-sorted start
    'Conditioning',
    'NoiseConditioning',
    'SequenceConditioning',
    # go/keep-sorted end
)


# Projection from [in_features] to [out_features].
# Kernel matrix is [in_features, out_features].
linear_conditioning_default_kernel_init = nn.linear.default_kernel_init

# Projection from [in_features] to [2, out_features].
# Kernel matrix is [in_features, 2, out_features].
linear_affine_conditioning_default_kernel_init = nn.initializers.lecun_normal(
    in_axis=-3, out_axis=-1, batch_axis=-2
)


def _get_conditioning_kernel_init(
    kernel_init: nn.initializers.Initializer,
    input_channel_shape: types.Shape,
    output_proj_shape: types.Shape,
    is_affine: bool = False,
) -> nn.initializers.Initializer:
  """Returns an initializer tailored to input and output shapes if default."""
  if kernel_init in (
      linear_conditioning_default_kernel_init,
      linear_affine_conditioning_default_kernel_init,
      nn.linear.default_kernel_init,
  ):
    num_in = len(input_channel_shape) if input_channel_shape else 1
    num_out = len(output_proj_shape) if output_proj_shape else 1
    in_axis = (
        tuple(range(-num_out - num_in, -num_out))
        if num_in > 1
        else -num_out - 1
    )
    if is_affine:
      batch_axis = -num_out
      num_proj_out = num_out - 1
      out_axis = (
          tuple(range(-num_proj_out, 0))
          if num_proj_out > 1
          else (-1 if num_proj_out == 1 else ())
      )
    else:
      batch_axis = ()
      out_axis = tuple(range(-num_out, 0)) if num_out > 1 else -1
    return nn.initializers.lecun_normal(
        in_axis=in_axis, out_axis=out_axis, batch_axis=batch_axis
    )
  return kernel_init


def _get_sequence_conditioning_kernel_init(
    kernel_init: nn.initializers.Initializer | None,
    input_c_channel_shape: types.Shape,
    projection_channel_shape: types.Shape,
    is_affine: bool = False,
) -> nn.initializers.Initializer:
  """Returns a sequence initializer tailored to shapes if None."""
  if kernel_init is not None:
    return kernel_init
  num_in = len(input_c_channel_shape)
  num_out = len(projection_channel_shape)
  # Axis 0 is num_steps; for LINEAR_AFFINE, axis 1 + num_in is the stacked 2.
  out_start = 1 + num_in + (1 if is_affine else 0)
  batch_axis = (0, 1 + num_in) if is_affine else 0
  in_axis = (
      tuple(range(1, 1 + num_in)) if num_in > 1 else (1 if num_in == 1 else ())
  )
  out_axis = (
      tuple(range(out_start, out_start + num_out))
      if num_out > 1
      else (out_start if num_out == 1 else ())
  )
  return nn.initializers.lecun_normal(
      in_axis=in_axis,
      out_axis=out_axis,
      batch_axis=batch_axis,
  )


def _get_conditioning(
    layer: types.SequenceLayer,
    conditioning_name: str,
    constants: types.Constants | None,
) -> jax.Array | types.Sequence:
  """Gets the conditioning from constants and does basic validation."""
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
  elif not isinstance(conditioning, types.ARRAY_LIKE_TYPES) and not isinstance(
      conditioning, types.Sequence
  ):
    raise ValueError(
        f'Unexpected conditioning "{conditioning_name}" having '
        f'type: {type(conditioning)}: {conditioning=}'
    )
  if (
      not isinstance(conditioning, types.Sequence)
      and jnp.ndim(conditioning) == 0
  ):
    raise ValueError(
        f'Conditioning "{conditioning_name}" must have at least a batch'
        f' dimension, got scalar {conditioning=}.'
    )

  return cast(jax.Array | types.Sequence, conditioning)


@checkify.checkify
def _check_step_bounds(start_time, end_time, num_steps):
  """Check that step indices are within range."""
  checkify.check(start_time >= 0, 'Out of range step index (< 0).')
  checkify.check(
      end_time <= num_steps, 'Out of range step index (> num_steps).'
  )


class BaseConditioning(types.SequenceLayer, metaclass=abc.ABCMeta):
  """Base class for conditioning types."""

  Projection = spec.Conditioning.Projection  # pylint: disable=invalid-name
  Combination = spec.Conditioning.Combination  # pylint: disable=invalid-name

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (0, 0)}

  def _projected_condition_shape(
      self, input_shape: types.Shape, condition_shape: types.Shape
  ) -> types.Shape:
    projection_channel_shape = self._projection_channel_shape
    if projection_channel_shape is None:
      projection_channel_shape = input_shape

    match self._projection:
      case self.Projection.IDENTITY:
        return condition_shape
      case self.Projection.LINEAR:
        return projection_channel_shape
      case self.Projection.LINEAR_AFFINE:
        return (2,) + projection_channel_shape
      case _:
        raise ValueError(f'Unsupported projection: {self._projection}')

  @abc.abstractmethod
  def _get_conditioning_channel_shape(
      self,
      constants: types.Constants | None,
  ) -> types.Shape:
    pass

  @abc.abstractmethod
  def _get_conditioning_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None,
  ) -> types.DType:
    pass

  @property
  @abc.abstractmethod
  def _projection(self) -> Projection:
    pass

  @property
  @abc.abstractmethod
  def _projection_channel_shape(self) -> types.Shape | None:
    pass

  @property
  @abc.abstractmethod
  def _combination(self) -> Combination:
    pass

  @property
  @abc.abstractmethod
  def _compute_dtype(self) -> types.DType | None:
    pass

  @property
  @abc.abstractmethod
  def _param_dtype(self) -> types.DType:
    pass

  @property
  @abc.abstractmethod
  def affine_scale_offset(self) -> complex:
    pass

  @property
  @abc.abstractmethod
  def _kernel_init(self) -> nn.initializers.Initializer:
    pass

  @property
  @abc.abstractmethod
  def _kernel_sharding(self) -> types.Sharding | None:
    pass

  @property
  @abc.abstractmethod
  def _bias_init(self) -> nn.initializers.Initializer:
    pass

  @property
  @abc.abstractmethod
  def _bias_sharding(self) -> types.Sharding | None:
    pass

  @property
  @abc.abstractmethod
  def _use_bias(self) -> bool:
    pass

  def _validate(self):
    if (
        self._combination == self.Combination.AFFINE
        and self._projection != self.Projection.LINEAR_AFFINE
    ):
      raise ValueError('AFFINE combination requires LINEAR_AFFINE projection.')
    if (
        self._combination == self.Combination.AFFINE_SHIFT
        and self._projection != self.Projection.LINEAR
    ):
      raise ValueError('AFFINE_SHIFT combination requires LINEAR projection.')
    if (
        self._combination == self.Combination.AFFINE_SCALE
        and self._projection != self.Projection.LINEAR
    ):
      raise ValueError('AFFINE_SCALE combination requires LINEAR projection.')
    if (
        self._combination != self.Combination.AFFINE
        and self._projection == self.Projection.LINEAR_AFFINE
    ):
      raise ValueError('LINEAR_AFFINE projection requires AFFINE combination.')

  @override
  @nn.nowrap
  def get_output_dtype(
      self,
      input_dtype: types.DType,
      *,
      constants: types.Constants | None = None,
  ) -> types.DType:
    self._validate()
    conditioning_dtype = self._get_conditioning_dtype(input_dtype, constants)
    requires_inexact = self._projection in (
        self.Projection.LINEAR,
        self.Projection.LINEAR_AFFINE,
    ) or self._combination in (
        self.Combination.AFFINE,
        self.Combination.AFFINE_SCALE,
    )
    if requires_inexact:
      if not utils.is_inexact(input_dtype) or not utils.is_inexact(
          conditioning_dtype
      ):
        raise ValueError(
            f'{type(self).__name__} with {self._projection=} and'
            f' {self._combination=} requires floating-point or complex dtypes,'
            f' got {input_dtype=} and {conditioning_dtype=}.'
        )
    elif self._combination in (
        self.Combination.ADD,
        self.Combination.AFFINE_SHIFT,
        self.Combination.MUL,
    ) and (
        jnp.dtype(input_dtype) == jnp.bool_
        or jnp.dtype(conditioning_dtype) == jnp.bool_
    ):
      raise ValueError(
          f'{type(self).__name__} with {self._combination=} does not support'
          ' boolean input dtype.'
      )
    match self._projection:
      case self.Projection.IDENTITY:
        projected_dtype = conditioning_dtype
      case self.Projection.LINEAR | self.Projection.LINEAR_AFFINE:
        if self._compute_dtype is not None:
          projected_dtype = utils.get_promoted_dtype(dtype=self._compute_dtype)
        else:
          projected_dtype = utils.get_promoted_dtype(
              conditioning_dtype, self._param_dtype
          )
      case _:
        raise ValueError(f'Unsupported projection: {self._projection}')
    if self._combination in (
        self.Combination.AFFINE,
        self.Combination.AFFINE_SCALE,
    ):
      projected_dtype = jnp.result_type(
          projected_dtype, self.affine_scale_offset
      )
    return jnp.result_type(input_dtype, projected_dtype)

  @override
  def get_output_shape(
      self,
      input_shape: types.ShapeLike,
      *,
      constants: types.Constants | None = None,
  ) -> types.Shape:
    self._validate()
    input_shape = tuple(input_shape)
    conditioning_channel_shape = self._get_conditioning_channel_shape(constants)
    projected_conditioning_shape = self._projected_condition_shape(
        input_shape, conditioning_channel_shape
    )
    match self._combination:
      case (
          self.Combination.ADD
          | self.Combination.MUL
          | self.Combination.AFFINE_SHIFT
          | self.Combination.AFFINE_SCALE
      ):
        return jnp.broadcast_shapes(input_shape, projected_conditioning_shape)
      case self.Combination.CONCAT | self.Combination.CONCAT_BEFORE:
        input_inner_dim = input_shape[-1] if input_shape else 1
        projected_conditioning_inner_dim = (
            projected_conditioning_shape[-1]
            if projected_conditioning_shape
            else 1
        )
        output_inner_dim = input_inner_dim + projected_conditioning_inner_dim
        output_outer_shape = jnp.broadcast_shapes(
            input_shape[:-1], projected_conditioning_shape[:-1]
        )
        return output_outer_shape + (output_inner_dim,)
      case self.Combination.AFFINE:
        projected_conditioning_shape = projected_conditioning_shape[1:]
        return jnp.broadcast_shapes(input_shape, projected_conditioning_shape)
      case _:
        raise ValueError(f'Unsupported combination: {self._combination}')

  def _project_and_combine(
      self, x: types.Sequence, conditioning: types.Sequence, training: bool
  ):
    return self._combine(x, self._project(x, conditioning, training))

  @nn.compact
  def _project(
      self, x: types.Sequence, conditioning: types.Sequence, training: bool
  ) -> types.Sequence:
    self._validate()
    projection_channel_shape = self._projection_channel_shape
    if projection_channel_shape is None:
      projection_channel_shape = x.channel_shape
    match self._projection:
      case self.Projection.IDENTITY:
        return conditioning
      case self.Projection.LINEAR:
        kernel_init = _get_conditioning_kernel_init(
            self._kernel_init,
            conditioning.channel_shape,
            projection_channel_shape,
        )
        return (
            dense.DenseShaped.Config(
                projection_channel_shape,
                use_bias=self._use_bias,
                param_dtype=self._param_dtype,
                compute_dtype=self._compute_dtype,
                kernel_init=kernel_init,
                kernel_sharding=self._kernel_sharding,
                bias_init=self._bias_init,
                bias_sharding=self._bias_sharding,
                projectable=True,
                name='dense',
            )
            .make()
            .layer(conditioning, training=training)
        )
      case self.Projection.LINEAR_AFFINE:
        kernel_init = _get_conditioning_kernel_init(
            self._kernel_init,
            conditioning.channel_shape,
            (2,) + projection_channel_shape,
            is_affine=True,
        )
        return (
            dense.DenseShaped.Config(
                (2,) + projection_channel_shape,
                use_bias=self._use_bias,
                param_dtype=self._param_dtype,
                compute_dtype=self._compute_dtype,
                kernel_init=kernel_init,
                kernel_sharding=self._kernel_sharding,
                bias_init=self._bias_init,
                bias_sharding=self._bias_sharding,
                projectable=True,
                name='dense',
            )
            .make()
            .layer(conditioning, training=training)
        )
      case _:
        raise ValueError(f'Unsupported projection: {self._projection}')

  @nn.nowrap
  def _combine(
      self, x: types.Sequence, conditioning: types.Sequence
  ) -> types.Sequence:
    self._validate()

    def _affine_fn(x, conditioning):
      scale, shift = utils.sequence_unstack(conditioning, axis=2)
      scale = scale.apply_values(lambda v: v + self.affine_scale_offset)
      return utils.sequence_broadcast_affine(x, scale, shift)

    def _affine_scale_fn(x, conditioning):
      scale = conditioning.apply_values(lambda v: v + self.affine_scale_offset)
      return utils.sequence_broadcast_product(x, scale)

    match self._combination:
      case self.Combination.ADD:
        combine_fn = utils.sequence_broadcast_add
      case self.Combination.CONCAT:
        combine_fn = utils.sequence_broadcast_concat
      case self.Combination.CONCAT_BEFORE:
        combine_fn = lambda x, c: utils.sequence_broadcast_concat(c, x)
      case self.Combination.AFFINE:
        combine_fn = _affine_fn
      case self.Combination.AFFINE_SHIFT:
        combine_fn = utils.sequence_broadcast_add
      case self.Combination.AFFINE_SCALE:
        combine_fn = _affine_scale_fn
      case self.Combination.MUL:
        combine_fn = utils.sequence_broadcast_product
      case _:
        raise ValueError(f'Unsupported combination: {self._combination}')
    return combine_fn(x, conditioning)


def _tensor_to_fake_sequence(t: jax.Array) -> types.MaskedSequence:
  batch_size = t.shape[0]
  return types.MaskedSequence(
      t[:, jnp.newaxis],
      jnp.full([batch_size, 1], True),
  )


class Conditioning(
    BaseConditioning,
    spec.Conditioning[types.Sequence, types.ChannelSpec],
):
  """Conditions the sequence x on a conditioning sequence c.

  Conditioning is done in a time-synchronized way, where each time step of x is
  conditioned on the corresponding time step of c.

  Conditioning is defined as Combine(x, Project(c)), where supported projection
  and combination functions are available in Projection and Combination enums
  above.

  All valid broadcasts between x and c channel_shapes are supported, e.g.:
    - Projection=IDENTITY, Combination=ADD:
      - (x: [b, t_x, 3], c: [b, t_c, 3]) -> c_x: [b, t_x, 3]
      - (x: [b, t_x, 3, 1, 5], c: [b, t_c, 2, 5]) -> c_x: [b, t_x, 3, 2, 5]
    - Projection=IDENTITY, Combination=CONCAT:
      - (x: [b, t_x, 3], c: [b, t_c, 7]) -> c_x: [b, t_x, 10]
      - (x: [b, t_x, 3, 1, 5], c: [b, t_c, 2, 7]) -> c_x: [b, t_x, 3, 2, 12]
    - Projection=LINEAR, Combination=ADD:
      - (x: [b, t_x, 3], c: [b, t_c, 7]) -> c_x: [b, t_x, 3]
      - (x: [b, t_x, 3, 1, 5], c: [b, t_c, 2, 7]) -> c_x: [b, t_x, 3, 1, 5]
    - Projection=LINEAR, Combination=CONCAT:
      - (x: [b, t_x, 3], c: [b, t_c, 7]) -> c_x: [b, t_x, 6]
      - (x: [b, t_x, 3, 1, 5], c: [b, t_c, 2, 7]) -> c_x: [b, t_x, 3, 1, 10]

  Where t_x = t_c. For t_x != t_c, see UpsampleConditioning.
  TODO(rryan): Implement UpsampleConditioning.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig, spec.Conditioning.Config):
    """Config for Conditioning."""

    # The name of the conditioning sequence or array in the constants
    # dictionary.
    conditioning_name: str
    # The type of projection to perform to project the conditioning before
    # combination.
    projection: BaseConditioning.Projection
    # The type of combination to perform between the projected conditioning and
    # the input sequence.
    combination: BaseConditioning.Combination
    # If projection is LINEAR or LINEAR_AFFINE, the channel shape to project the
    # conditioning to. If unspecified, projects to the input sequence's channel
    # shape.
    projection_channel_shape: types.ShapeLike | None = None
    # If true, the conditioning sequence is expected to be streamed at the same
    # block_size as the input sequence.
    streaming: bool = False
    # Whether to use a bias in the projection.
    use_bias: bool = True
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Initializer for the kernel.
    kernel_init: nn.initializers.Initializer = (
        linear_conditioning_default_kernel_init
    )
    # Optional sharding for the kernel. Any axes that are present in the input
    # spec are marked as FANIN.
    kernel_sharding: types.Sharding | None = None
    # Initializer for the bias, if used and not gated by another config option.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An offset to add to the affine scale when `combination` is AFFINE or
    # AFFINE_SCALE. Typically 1.0 is used with parameter initializations near 0,
    # as this is close to an identity function and allows the network to learn
    # residual scaling adjustments more easily.
    affine_scale_offset: complex = 1.0
    # An optional name for the layer.
    name: str | None = None

    @override
    def make(self) -> 'Conditioning':
      return Conditioning(self, name=self.name)

  config: Config

  @property
  def _conditioning_name(self) -> str:
    return self.config.conditioning_name

  @override
  def _get_conditioning_channel_shape(
      self,
      constants: types.Constants | None,
  ) -> types.Shape:
    conditioning = _get_conditioning(self, self._conditioning_name, constants)
    if isinstance(conditioning, types.Sequence):
      return conditioning.channel_shape
    else:
      return conditioning.shape[1:]

  @property
  @override
  def _projection(self) -> BaseConditioning.Projection:
    return self.config.projection

  @property
  @override
  def _projection_channel_shape(self) -> types.Shape | None:
    pcs = self.config.projection_channel_shape
    return None if pcs is None else tuple(pcs)

  @property
  @override
  def _combination(self) -> BaseConditioning.Combination:
    return self.config.combination

  @property
  @override
  def _use_bias(self) -> bool:
    return self.config.use_bias

  @property
  @override
  def _compute_dtype(self) -> types.DType | None:
    return self.config.compute_dtype

  @property
  @override
  def _param_dtype(self) -> types.DType:
    return self.config.param_dtype

  @property
  @override
  def affine_scale_offset(self) -> complex:
    return self.config.affine_scale_offset

  @property
  @override
  def _kernel_init(self) -> nn.initializers.Initializer:
    if (
        self.config.kernel_init in (
            linear_conditioning_default_kernel_init,
            nn.linear.default_kernel_init,
        )
        and self._projection == self.Projection.LINEAR_AFFINE
    ):
      return linear_affine_conditioning_default_kernel_init
    return self.config.kernel_init

  @property
  @override
  def _kernel_sharding(self) -> types.Sharding | None:
    return self.config.kernel_sharding

  @property
  @override
  def _bias_init(self) -> nn.initializers.Initializer:
    return self.config.bias_init

  @property
  @override
  def _bias_sharding(self) -> types.Sharding | None:
    return self.config.bias_sharding

  @override
  def _get_conditioning_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None,
  ) -> types.DType:
    if constants is None or self._conditioning_name not in constants:
      return input_dtype
    return _get_conditioning(self, self._conditioning_name, constants).dtype

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    conditioning = _get_conditioning(self, self._conditioning_name, constants)
    if isinstance(conditioning, types.Sequence) and not self.config.streaming:
      return utils.PositionCounterState.initial(batch_size)
    else:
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
    conditioning = _get_conditioning(self, self._conditioning_name, constants)
    if not isinstance(conditioning, types.Sequence):
      conditioning = _tensor_to_fake_sequence(conditioning)
    broadcasted_shape = jnp.broadcast_shapes(
        x.shape[:2], conditioning.shape[:2]
    )
    try:
      utils.assert_is_compatible_with(x.shape[:2], broadcasted_shape)
    except ValueError as e:
      raise ValueError(
          f'Conditioning(name={self.name}, '
          f'conditioning_name={self._conditioning_name}): incompatible shapes'
      ) from e
    return self._project_and_combine(x, conditioning, training)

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
    conditioning = _get_conditioning(self, self._conditioning_name, constants)
    conditioning_batch_shape = conditioning.shape[:1]
    utils.assert_is_compatible_with(x.shape[:1], conditioning_batch_shape)
    if not isinstance(conditioning, types.Sequence):
      conditioning = _tensor_to_fake_sequence(conditioning)
    elif not self.config.streaming:
      if conditioning.shape[0] != x.shape[0]:
        batch_size = x.shape[0]
        conditioning = type(conditioning)(
            jnp.broadcast_to(
                conditioning.values, (batch_size,) + conditioning.shape[1:]
            ),
            jnp.broadcast_to(
                conditioning.mask, (batch_size, conditioning.shape[1])
            ),
        )
      # If not streaming, time slice the conditioning.
      step_size = x.shape[1]
      conditioning = utils.batched_time_slice(
          conditioning, state.position, step_size
      )
      _, state = state.advance_steps(step_size)
    conditioned_x = self._project_and_combine(x, conditioning, training)
    return conditioned_x, state


class NoiseConditioning(BaseConditioning):
  """Conditions the sequence x on a sampled noise sequence.

  Conditioning is done in a time-synchronized way, where each timestep of x is
  conditioned on the corresponding timestep of a sampled noise sequence c.

  Conditioning is defined as Combine(x, Project(c)), where supported projection
  and combination functions are available in Projection and Combination enums
  on BaseConditioning.

  In layer-wise execution, noise is sampled in a single batch from the
  configured Flax RNG collection. In step-wise execution, get_initial_state
  splits a per-example PRNG key into the layer state (stored as uint32 key data
  with leading batch dimension) and step evolves that state on each non-empty
  step, so consecutive steps draw independent noise without requiring new Flax
  RNGs on each step. Because JAX does not provide a streaming RNG equivalent to
  batched sampling, layer-wise and step-wise outputs are not numerically
  equivalent for non-degenerate noise distributions.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for NoiseConditioning."""

    # Channel shape of the sampled noise sequence (excluding batch and time).
    noise_channel_shape: types.ShapeLike
    # NoiseSampler used to generate per-timestep conditioning noise.
    noise_sampler: simple.NoiseSampler
    # Projection applied to the sampled noise before combination.
    projection: BaseConditioning.Projection
    # Combination applied between the input sequence and projected noise.
    combination: BaseConditioning.Combination
    # Target channel shape when projection is LINEAR or LINEAR_AFFINE. If
    # unspecified, projects to the input sequence channel shape.
    projection_channel_shape: types.ShapeLike | None = None
    # Flax RNG collection used to draw random noise samples.
    rng_collection: str = 'dropout'
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Initializer for the projection kernel.
    kernel_init: nn.initializers.Initializer = nn.linear.default_kernel_init
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    # Initializer for the projection bias.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # Offset added to the affine scale when combination is AFFINE or
    # AFFINE_SCALE.
    affine_scale_offset: complex = 1.0
    # An optional name for the layer.
    name: str | None = None

    def __post_init__(self):
      super().__post_init__()
      if any(d <= 0 for d in self.noise_channel_shape):
        raise ValueError(
            'All dimensions in noise_channel_shape must be positive, got:'
            f' {self.noise_channel_shape}'
        )

    def make(self) -> 'NoiseConditioning':
      return NoiseConditioning(self, name=self.name)

  config: Config

  def _get_conditioning_channel_shape(
      self,
      constants: types.Constants | None,
  ) -> types.Shape:
    del constants
    return tuple(self.config.noise_channel_shape)

  @property
  def _projection(self) -> BaseConditioning.Projection:
    return self.config.projection

  @property
  def _projection_channel_shape(self) -> types.Shape | None:
    if self.config.projection_channel_shape is None:
      return None
    return tuple(self.config.projection_channel_shape)

  @property
  def _combination(self) -> BaseConditioning.Combination:
    return self.config.combination

  @property
  def _use_bias(self) -> bool:
    return True

  @property
  def _compute_dtype(self) -> types.DType | None:
    return self.config.compute_dtype

  @property
  def _param_dtype(self) -> types.DType:
    return self.config.param_dtype

  @property
  def affine_scale_offset(self) -> complex:
    return self.config.affine_scale_offset

  @property
  def _kernel_init(self) -> nn.initializers.Initializer:
    return self.config.kernel_init

  @property
  def _kernel_sharding(self) -> types.Sharding | None:
    return self.config.kernel_sharding

  @property
  def _bias_init(self) -> nn.initializers.Initializer:
    return self.config.bias_init

  @property
  def _bias_sharding(self) -> types.Sharding | None:
    return self.config.bias_sharding

  def _get_conditioning_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None,
  ) -> types.DType:
    del constants
    if not utils.is_floating(input_dtype):
      raise ValueError(
          'NoiseConditioning requires a floating-point input dtype, got'
          f' {input_dtype=}.'
      )
    return input_dtype

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del input_spec, training, constants
    rng = self.make_rng(self.config.rng_collection)
    return jax.random.key_data(jax.random.split(rng, batch_size))

  def _get_noise_sequence(self, x: types.Sequence) -> types.Sequence:
    noise_shape = x.shape[:2] + tuple(self.config.noise_channel_shape)
    rng = self.make_rng(self.config.rng_collection)
    samples = self.config.noise_sampler.sample(
        types.ShapeDType(noise_shape, x.dtype), rng
    )
    return types.Sequence(samples, x.mask).mask_invalid()

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del constants
    conditioning = self._get_noise_sequence(x)
    return self._project_and_combine(x, conditioning, training)

  @types.check_step
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del constants
    if (
        not isinstance(state, types.ARRAY_LIKE_TYPES)
        or state.ndim < 2
        or state.shape[0] != x.shape[0]
    ):
      raise ValueError(
          'Expected state to be a batched PRNG key data array with leading '
          f'dimension {x.shape[0]}, got: {state}'
      )
    if x.shape[1] == 0:
      noise_shape = x.shape[:2] + tuple(self.config.noise_channel_shape)
      samples = jnp.zeros(noise_shape, dtype=x.dtype)
    else:
      per_example_spec = types.ShapeDType(
          (x.shape[1],) + tuple(self.config.noise_channel_shape), x.dtype
      )

      def _sample_one(key_data: jax.Array) -> tuple[jax.Array, jax.Array]:
        next_key, step_key = jax.random.split(
            jax.random.wrap_key_data(key_data)
        )
        sample = self.config.noise_sampler.sample(per_example_spec, step_key)
        return jax.random.key_data(next_key), sample

      state, samples = jax.vmap(_sample_one)(jnp.asarray(state))
    conditioning = types.Sequence(samples, x.mask).mask_invalid()
    return self._project_and_combine(x, conditioning, training), state


class SequenceConditioning(BaseConditioning):
  """Conditions sequence x on sequence/array c with step-dependent projections.

  This layer behaves similarly to other time-varying layers in time_varying.py,
  using step-dependent parameters up to num_steps.

  Conditioning is done in a time-synchronized way:
    - If c is a sequence, it must have a matching time dimension (T_c == T_x),
      and each time step x[t] is conditioned on c[t] using the step-dependent
      projection W[t], b[t].
    - If c is an array shaped [B, C] (static conditioning), c is broadcast
      across all time steps of x, while still being projected using the
      step-dependent projection parameters W[t], b[t] at each time step t.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types.SequenceLayerConfig):
    """Config for SequenceConditioning."""

    # The name of the conditioning sequence or array in the constants
    # dictionary.
    conditioning_name: str
    # The number of valid timesteps for the SequenceConditioning layer.
    num_steps: int
    # The type of projection to perform to project the conditioning before
    # combination.
    projection: BaseConditioning.Projection
    # The type of combination to perform between the projected conditioning and
    # the input sequence.
    combination: BaseConditioning.Combination
    # If projection is LINEAR or LINEAR_AFFINE, the channel shape to project the
    # conditioning to. If unspecified, projects to the input sequence's channel
    # shape.
    projection_channel_shape: types.Shape | None = None
    # If true, the conditioning sequence is expected to be streamed at the same
    # block_size as the input sequence.
    streaming: bool = False
    # Whether to use a bias in the projection.
    use_bias: bool = True
    # An optional activation to apply after the projection.
    activation: Callable[[jax.Array], jax.Array] | None = None
    # The dtype of the layer's computations.
    compute_dtype: types.DType | None = None
    # The dtype of the layer's parameters.
    param_dtype: types.DType = jnp.float32
    # Precision config to use for numerical operations.
    precision: nn.linear.PrecisionLike = None
    # Initializer for the kernel. If None, defaults to lecun_normal over the
    # conditioning input and output channel dimensions.
    kernel_init: nn.initializers.Initializer | None = None
    # Optional sharding for the kernel.
    kernel_sharding: types.Sharding | None = None
    # Initializer for the bias, if used and not gated by another config option.
    bias_init: nn.initializers.Initializer = nn.initializers.zeros_init()
    # Optional sharding for the bias.
    bias_sharding: types.Sharding | None = None
    # An offset to add to the affine scale when `combination` is AFFINE or
    # AFFINE_SCALE. Typically 1.0 is used with parameter initializations near 0.
    affine_scale_offset: complex = 1.0
    # An optional name for the layer.
    name: str | None = None
    # Whether the kernel is projectable.
    projectable: bool = True
    # Extra kwargs to pass to `utils.shard_initializer` when creating the
    # kernel initializer.
    kernel_init_kwargs: flax.core.FrozenDict[str, Any] | None = None

    def __post_init__(self):
      super().__post_init__()
      if self.projection_channel_shape is not None:
        object.__setattr__(
            self,
            'projection_channel_shape',
            tuple(self.projection_channel_shape),
        )

    def make(self) -> 'SequenceConditioning':
      return SequenceConditioning(self, name=self.name)

  config: Config

  @property
  def receptive_field_per_step(self) -> dict[int, types.ReceptiveField]:
    return {0: (0, 0)}

  @property
  def _conditioning_name(self) -> str:
    return self.config.conditioning_name

  @property
  def _projection(self) -> BaseConditioning.Projection:
    return self.config.projection

  @property
  def _projection_channel_shape(self) -> types.Shape | None:
    return self.config.projection_channel_shape

  @property
  def _combination(self) -> BaseConditioning.Combination:
    return self.config.combination

  @property
  def _use_bias(self) -> bool:
    return self.config.use_bias

  def _get_conditioning_channel_shape(
      self,
      constants: types.Constants | None,
  ) -> types.Shape:
    conditioning = _get_conditioning(self, self._conditioning_name, constants)
    if isinstance(conditioning, types.Sequence):
      return conditioning.channel_shape
    else:
      return conditioning.shape[1:]

  @property
  def _compute_dtype(self) -> types.DType | None:
    return self.config.compute_dtype

  @property
  def _param_dtype(self) -> types.DType:
    return self.config.param_dtype

  @property
  def affine_scale_offset(self) -> complex:
    return self.config.affine_scale_offset

  @property
  def _kernel_init(self) -> nn.initializers.Initializer:
    return self.config.kernel_init or nn.linear.default_kernel_init

  @property
  def _kernel_sharding(self) -> types.Sharding | None:
    return self.config.kernel_sharding

  @property
  def _bias_init(self) -> nn.initializers.Initializer:
    return self.config.bias_init

  @property
  def _bias_sharding(self) -> types.Sharding | None:
    return self.config.bias_sharding

  def _get_conditioning_dtype(
      self,
      input_dtype: types.DType,
      constants: types.Constants | None,
  ) -> types.DType:
    if constants is None or self._conditioning_name not in constants:
      return input_dtype
    return _get_conditioning(self, self._conditioning_name, constants).dtype

  def get_initial_state(
      self,
      batch_size: int,
      input_spec: types.ChannelSpec,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.State:
    del batch_size, input_spec, training, constants
    # TODO(b/338656992): Support continuous batching by removing the unbatched
    # state.
    return jnp.array(0, dtype=jnp.int32)

  @types.check_layer
  def layer(
      self,
      x: types.Sequence,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> types.Sequence:
    del training
    num_steps = self.config.num_steps
    time_delta = x.shape[1]
    _check_step_bounds(0, time_delta, num_steps)

    cond_input = _get_conditioning(self, self._conditioning_name, constants)
    if not isinstance(cond_input, types.Sequence):
      cond_seq = _tensor_to_fake_sequence(cond_input)
    else:
      if cond_input.shape[1] == 1 and time_delta > 1:
        raise ValueError(
            f'SequenceConditioning(name={self.name}, '
            f'conditioning_name={self._conditioning_name}): a conditioning '
            'sequence must match the input time dimension; pass static '
            'conditioning as a [batch, channels] array instead of a 1-step '
            f'sequence. Got {cond_input.shape=}, {x.shape=}.'
        )
      cond_seq = cond_input

    broadcasted_shape = jnp.broadcast_shapes(x.shape[:2], cond_seq.shape[:2])
    try:
      utils.assert_is_compatible_with(x.shape[:2], broadcasted_shape)
    except ValueError as e:
      raise ValueError(
          f'SequenceConditioning(name={self.name}, '
          f'conditioning_name={self._conditioning_name}): incompatible shapes'
      ) from e

    # Project conditioning with step-dependent weights starting at step 0.
    projected_c = self._project_step(
        x, cond_seq, start_time=0, time_delta=time_delta
    )

    # Combine x with projected conditioning.
    conditioned_x = self._combine(x, projected_c)

    # Invalidate out-of-range steps with NaNs.
    steps_valid = jnp.arange(time_delta) < num_steps
    steps_valid = steps_valid.reshape(
        (1,) + steps_valid.shape + (1,) * (conditioned_x.ndim - 2)
    )
    # Emit NaN only on valid timesteps past num_steps; keep invalid padded
    # timesteps at 0 so downstream layers do not produce 0 * NaN = NaN
    # gradients.
    out_of_bounds = jnp.where(
        conditioned_x.expanded_mask(),
        jnp.full_like(conditioned_x.values, jnp.nan),
        jnp.zeros_like(conditioned_x.values),
    )
    ret_values = jnp.where(steps_valid, conditioned_x.values, out_of_bounds)
    return types.Sequence(ret_values, conditioned_x.mask)

  @types.check_step
  @nn.compact
  def step(
      self,
      x: types.Sequence,
      state: types.State,
      *,
      training: bool,
      constants: types.Constants | None = None,
  ) -> tuple[types.Sequence, types.State]:
    del training

    num_steps = self.config.num_steps
    time_delta = x.shape[1]
    start_time = state
    end_time = start_time + time_delta
    _check_step_bounds(start_time, end_time, num_steps)

    cond_input = _get_conditioning(self, self._conditioning_name, constants)
    cond_batch_shape = cond_input.shape[:1]
    utils.assert_is_compatible_with(x.shape[:1], cond_batch_shape)

    if not isinstance(cond_input, types.Sequence):
      cond_seq = _tensor_to_fake_sequence(cond_input)
    elif not self.config.streaming:
      # If not streaming, time slice the conditioning.
      time_index = jnp.full([cond_input.shape[0]], start_time, dtype=jnp.int32)
      cond_seq = utils.batched_time_slice(cond_input, time_index, time_delta)
    else:
      cond_seq = cond_input

    # Project conditioning with step-dependent weights.
    projected_c = self._project_step(
        x, cond_seq, start_time=start_time, time_delta=time_delta
    )

    # Combine x with projected conditioning.
    conditioned_x = self._combine(x, projected_c)

    # Invalidate out-of-range steps with NaNs.
    steps_valid = (start_time + jnp.arange(time_delta)) < num_steps
    steps_valid = steps_valid.reshape(
        (1,) + steps_valid.shape + (1,) * (conditioned_x.ndim - 2)
    )
    # Emit NaN only on valid timesteps past num_steps; keep invalid padded
    # timesteps at 0 so downstream layers do not produce 0 * NaN = NaN
    # gradients.
    out_of_bounds = jnp.where(
        conditioned_x.expanded_mask(),
        jnp.full_like(conditioned_x.values, jnp.nan),
        jnp.zeros_like(conditioned_x.values),
    )
    ret_values = jnp.where(steps_valid, conditioned_x.values, out_of_bounds)
    conditioned_x = types.Sequence(ret_values, conditioned_x.mask)

    next_state = state + time_delta
    return conditioned_x, next_state

  @nn.compact
  def _project_step(
      self,
      x: types.Sequence,
      c: types.Sequence,
      start_time: types.State,
      time_delta: int,
  ) -> types.Sequence:
    self._validate()
    if self._projection == self.Projection.IDENTITY:
      return c

    input_c_channel_shape = c.channel_shape
    projection_channel_shape = self._projection_channel_shape
    if projection_channel_shape is None:
      projection_channel_shape = x.channel_shape

    output_proj_shape = (
        (2,) + projection_channel_shape
        if self._projection == self.Projection.LINEAR_AFFINE
        else projection_channel_shape
    )

    num_steps = self.config.num_steps
    kernel_shape = (num_steps, *input_c_channel_shape, *output_proj_shape)
    kernel_axes_types = (
        (meta.AxisType.CHANNEL,)
        + (meta.AxisType.FANIN,) * len(input_c_channel_shape)
        + (None,) * len(output_proj_shape)
    )
    kernel_init = _get_sequence_conditioning_kernel_init(
        self.config.kernel_init,
        input_c_channel_shape,
        projection_channel_shape,
        is_affine=self._projection == self.Projection.LINEAR_AFFINE,
    )
    kernel_init = utils.shard_initializer(
        kernel_init,
        self._kernel_sharding,
        **{
            'axes_types': kernel_axes_types,
            'projectable': self.config.projectable,
            **(self.config.kernel_init_kwargs or {}),
        },
    )
    kernel = self.param('kernel', kernel_init, kernel_shape, self._param_dtype)

    if self.config.use_bias:
      bias_shape = (num_steps, *output_proj_shape)
      bias_init = utils.shard_initializer(self._bias_init, self._bias_sharding)
      bias = self.param('bias', bias_init, bias_shape, self._param_dtype)
    else:
      bias = None

    # Slice step kernel and bias.
    slice_size = min(num_steps, time_delta)
    step_kernel = jax.lax.dynamic_slice_in_dim(
        kernel, start_index=start_time, slice_size=slice_size, axis=0
    )
    if pad_amount := max(0, time_delta - step_kernel.shape[0]):
      step_kernel = jnp.pad(
          step_kernel,
          ((0, pad_amount),)
          + ((0, 0),) * (len(input_c_channel_shape) + len(output_proj_shape)),
      )

    if bias is not None:
      step_bias = jax.lax.dynamic_slice_in_dim(
          bias, start_index=start_time, slice_size=slice_size, axis=0
      )
      if pad_amount:
        step_bias = jnp.pad(
            step_bias,
            ((0, pad_amount),) + ((0, 0),) * len(output_proj_shape),
        )
    else:
      step_bias = None

    c_values = c.values
    if c_values.shape[1] == 1 and time_delta != 1:
      c_values = jnp.broadcast_to(
          c_values, (c_values.shape[0], time_delta) + input_c_channel_shape
      )

    c_values, step_kernel, step_bias = nn.dtypes.promote_dtype(
        c_values, step_kernel, step_bias, dtype=self._compute_dtype
    )

    input_einsum_dims = ''.join(
        [chr(ord('a') + i) for i in range(len(input_c_channel_shape))]
    )
    output_einsum_dims = ''.join([
        chr(ord('a') + i + len(input_c_channel_shape))
        for i in range(len(output_proj_shape))
    ])
    input_weight_dims = input_einsum_dims
    output_weight_dims = output_einsum_dims
    if not input_weight_dims:
      input_weight_dims = 'I'
      step_kernel = jnp.expand_dims(step_kernel, axis=1)
      c_values = jnp.expand_dims(c_values, axis=-1)
    if not output_weight_dims:
      output_weight_dims = 'O'
      step_kernel = jnp.expand_dims(step_kernel, axis=-1)

    equation = f'BT{input_weight_dims},T{input_weight_dims}{output_weight_dims}->BT{output_weight_dims}'
    ret = jnp.einsum(
        equation, c_values, step_kernel, precision=self.config.precision
    )
    if not output_einsum_dims:
      ret = jnp.squeeze(ret, axis=-1)

    if step_bias is not None:
      step_bias_reshaped = jnp.reshape(
          step_bias.astype(ret.dtype), (1, time_delta) + output_proj_shape
      )
      ret = ret + step_bias_reshaped

    if self.config.activation is not None:
      ret = self.config.activation(ret)

    out_mask = (
        jnp.broadcast_to(c.mask, (c.mask.shape[0], time_delta))
        if c.mask.shape[1] == 1 and time_delta != 1
        else c.mask
    )
    return types.Sequence(ret, out_mask)
