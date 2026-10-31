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
"""Basic sequence types."""

import abc
import contextvars
import dataclasses
import enum
import fractions
import functools
import importlib
import io
import math
import pprint
import reprlib
import sys
import types
import typing
from typing import Any, Callable, Concatenate, Generic, Iterable, MutableMapping, ParamSpec, Protocol, Self, Sequence as TypingSequence, TypeAlias, TypeVar, override

from absl import logging
from flax import linen as nn
from flax import struct
import jax
from jax import numpy as jnp
import jaxtyping
import numpy as np
from sequence_layers.jax import sharding as sharding_lib
from sequence_layers.jax import typing as jt
from sequence_layers.specs._src import types as spec
import typeguard


__all__ = (
    # go/keep-sorted start
    'ArrayLike',
    'ChannelSpec',
    'Constants',
    'DType',
    'EinsumFactoryT',
    'Emits',
    'Emitting',
    'ExpandedMaskT',
    'HashableArray',
    'JnpEinsumT',
    'MASK_DTYPE',
    'MaskT',
    'MaskedSequence',
    'PaddingMode',
    'PaddingModeString',
    'PreservesShape',
    'PreservesType',
    'QuantizationProviderT',
    'ReceptiveField',
    'Sequence',
    'SequenceLayer',
    'SequenceLayerConfig',
    'SequenceT',
    'Shape',
    'ShapeDType',
    'ShapeLike',
    'Sharding',
    'State',
    'Stateless',
    'StatelessEmitting',
    'StatelessPointwise',
    'StatelessPointwiseFunctor',
    'Steppable',
    'ValuesT',
    'check_layer',
    'check_layer_with_emits',
    'check_step',
    'check_step_with_emits',
    'register_config_repr_alias',
    'validate_padding',
    # go/keep-sorted end
)

UNCONSTRAINED = sharding_lib.UNCONSTRAINED
DimSharding = sharding_lib.DimSharding

# Sharding is the *args to jax.sharding.PartitionSpec.
Sharding = sharding_lib.Sharding

# Sequence type aliases:
MASK_DTYPE = np.bool_

# A rank 2+ tensor of any type.
ValuesT = TypeVar('ValuesT', bound=jt.Shaped[jt.ArrayT, 'B T *C'])
NewValuesT = TypeVar('NewValuesT', bound=jt.Shaped[jt.ArrayT, 'B T *C'])

# A boolean batched mask tensor. True indicates a given timepoint is valid, and
# False indicates it is invalid.
MaskT = TypeVar('MaskT', bound=jt.Bool[jt.ArrayT, 'B T'])
NewMaskT = TypeVar('NewMaskT', bound=jt.Bool[jt.ArrayT, 'B T'])

# An integer batched lengths tensor.
LengthsT = TypeVar('LengthsT', bound=jt.Int[jt.ArrayT, 'B'])

# A rank 2 boolean tensor with unit dimensions inserted to match their
# corresponding values (e.g. for broadcasting).
ExpandedMaskT = TypeVar('ExpandedMaskT', bound=jt.Bool[jt.ArrayT, 'B T *C'])

# A "self" type alias to allow Sequence and subclasses to return their own
# Sequence subtype.
# TODO(rryan): Remove when PEP-0673 lands.
SequenceSelf = TypeVar('SequenceSelf', bound='Sequence')

# Args and keyword args for Sequence.apply_values.
ApplyValuesParams = ParamSpec('ApplyValuesParams')
ApplyValuesMaskedParams = ParamSpec('ApplyValuesMaskedParams')

# Args and keyword args for Sequence.apply.
ApplyParams = ParamSpec('ApplyParams')
ApplyMaskedParams = ParamSpec('ApplyMaskedParams')

# Einsum factory types.
JnpEinsumT = Callable[[str, Any, Any], Any]
EinsumFactoryT = Callable[..., JnpEinsumT]


class QuantizationProviderT(Protocol):
  """Interface provided by quantization libraries for model integration."""

  @abc.abstractmethod
  def create_weight_with_eqn(
      self,
      module: nn.Module,
      name: str,
      eqn: str,
      init_fn: Callable[..., Any],
      *init_args: Any,
      **init_kwargs: Any,
  ) -> Any:
    """Create a weight, may or may not be quantized.

    This function should be called in place of `self.param(name, init_fn)`, so
    that the quantization library can intercept the weight creation.

    Args:
      module: The module that is creating the weight, usually `self`.
      name: The name of the weight.
      eqn: The einsum equation.
      init_fn: The initialization function.
      *init_args: The arguments to the initialization function.
      **init_kwargs: The keyword arguments to the initialization function.

    Returns:
      The original weight, if quantization is not needed, or anything, e.g., a
      custom QuantizedWeight, if quantization is needed.
    """

  @abc.abstractmethod
  def get_einsum(
      self,
      module: nn.Module,
  ) -> JnpEinsumT:
    """Return a quantized einsum function.

    Args:
      module: The module that is requesting the einsum, usually `self`.

    Returns:
      The jnp.einsum function, if quantization is not needed, or a custom
      einsum function that takes QuantizedWeight, if quantization is needed.
    """


class _JnpScalarType(Protocol):
  """A `jnp` scalar type such as `jnp.float32` (mirrors JAX's private `_ScalarType`)."""

  @property
  def dtype(self) -> np.dtype:
    ...

  @property
  def __numpy_dtype__(self) -> np.dtype:
    ...

  def __call__(self, x: Any, /) -> jax.Array:
    ...


# SequenceLayer type aliases:
State = jt.AnyPyTree
ShapeLike = list[int] | tuple[int, ...]
Shape = tuple[int, ...]
_DTypeT = TypeVar('_DTypeT', bound=np.generic)
DType: TypeAlias = np.dtype[_DTypeT] | _JnpScalarType
ShapeDType = jax.ShapeDtypeStruct
Constants = MutableMapping[str, jt.AnyPyTree]
Emits = jt.AnyPyTree
ChannelSpec = ShapeDType
ArrayLike = jax.Array | jax.core.Tracer | jax.core.ShapedArray | np.ndarray


def _to_tuple(x: complex | list[Any]) -> complex | tuple[Any, ...]:
  """Replaces lists in a pytree of complex with tuples."""
  if isinstance(x, list):
    return tuple(_to_tuple(i) for i in x)
  return x


@dataclasses.dataclass(frozen=True)
class HashableArray(spec.HashableArray):
  """Hashable multidimensional array of tuples."""

  data: complex | tuple[Any, ...]
  dtype: np.dtype

  @classmethod
  @override
  def from_array(cls, x: np.ndarray) -> 'HashableArray':
    """Creates a HashableArray from a numpy-like array."""
    x = np.asarray(x)
    return cls(_to_tuple(x.tolist()), x.dtype)

  @override
  def to_array(self) -> np.ndarray:
    """Converts HashableArray back to a numpy array."""
    return np.asarray(self.data, dtype=self.dtype)


# Receptive field:
# - (start, end) integer input time steps.
# - Allow floats to accommodate -/+ inf indicating unlimited start/end.
# - None for cases with no receptive field.
ReceptiveField = tuple[float | int, float | int] | None

ARRAY_LIKE_TYPES = (
    jax.Array,
    jax.core.Tracer,
    np.ndarray,
    jax.core.ShapedArray,
)

PaddingMode = spec.PaddingMode
PaddingModeString = spec.PaddingModeString


def validate_padding(padding: str) -> PaddingModeString:
  """Checks that the provided padding string matches the PaddingMode enum."""
  if padding not in [mode.value for mode in PaddingMode]:
    raise ValueError(
        'Expected padding of "valid", "same", "causal_valid",'
        ' "reverse_causal_valid", "causal", "reverse_causal", or "semicausal".'
        f' Got {padding}'
    )
  return typing.cast(PaddingModeString, padding)


def validate_explicit_padding(padding: TypingSequence[int]) -> tuple[int, int]:
  """Checks that padding is a 2-element sequence of non-negative numbers."""
  padding = tuple(padding)

  if len(padding) != 2:
    raise ValueError(
        f'Expected explicit padding to be a 2 element sequence. Got: {padding}.'
    )

  if padding[0] < 0 or padding[1] < 0:
    raise ValueError(
        f'Expected explicit padding to be non-negative. Got: {padding}.'
    )

  return padding


def validate_receptive_field(receptive_field: ReceptiveField) -> None:
  """Checks that the provided receptive field is valid."""
  if receptive_field is None:
    return
  start, end = receptive_field
  if start > end:
    raise ValueError(f'Invalid receptive field: {start=} > {end=}.')
  if isinstance(start, float) and not np.isinf(start):
    raise ValueError(f'Invalid receptive field: non-inf float {start=}.')
  if isinstance(end, float) and not np.isinf(end):
    raise ValueError(f'Invalid receptive field: non-inf float {end=}.')


def validate_receptive_field_per_step(
    receptive_field_per_step: dict[int, ReceptiveField],
) -> None:
  """Checks that the provided receptive field per step is valid."""
  steps = sorted(receptive_field_per_step.keys())
  if steps != list(range(len(steps))):
    raise ValueError(
        'receptive field steps must be a contiguous range starting from 0:'
        f' {steps=}'
    )
  for rf in receptive_field_per_step.values():
    validate_receptive_field(rf)


def sequence_mask(lengths: LengthsT, maxlen: int) -> jt.Bool[jax.Array, 'B T']:
  return (
      jnp.arange(maxlen)[jnp.newaxis, :] < jnp.asarray(lengths)[:, jnp.newaxis]
  )


class Sequence(
    struct.PyTreeNode, Generic[ValuesT, MaskT], spec.Sequence[ValuesT, MaskT]
):
  """A generic sequence container that preserves masking information."""

  values: ValuesT
  mask: MaskT

  def __post_init__(self):
    """Applies type and shape checks for values and mask."""
    values_arraylike = isinstance(self.values, ARRAY_LIKE_TYPES)
    mask_arraylike = isinstance(self.mask, ARRAY_LIKE_TYPES)

    # NOTE: We can't have `tuple` in the bad types, as e.g. PartitionSpec
    #   inherits from it. We can't have `int` because `bool` inherits from `int`
    #   and JAX passes booleans during pytree unflattening passes.
    bad_types = (list, set, Sequence, MaskedSequence)
    if isinstance(self.values, bad_types) or isinstance(self.mask, bad_types):
      raise jaxtyping.TypeCheckError(
          'Sequence values and mask must be array-like. Got values:'
          f' {type(self.values)} and mask: {type(self.mask)}'
      )

    if isinstance(self.values, ShapeDType) != isinstance(self.mask, ShapeDType):
      raise jaxtyping.TypeCheckError(
          'Either Sequence values and mask must be either both ShapeDType or'
          f' neither of them. Got values: {type(self.values)} and mask:'
          f' {type(self.mask)}'
      )

    if not values_arraylike or not mask_arraylike:
      # Avoid checking types if the values and mask are not array-like. This
      # happens e.g. during various passes that JAX does during
      # compilation/optimization.
      return

    # Check mask dtype is correct.
    #
    # Allow JAX float0 types, which are used in jvp/linearization of booleans.
    # go/jax-integer-autodiff
    if self.mask.dtype not in (MASK_DTYPE, jax.dtypes.float0):
      raise jaxtyping.TypeCheckError(
          f'Sequence mask dtype ({self.mask.dtype}) is not {MASK_DTYPE}.'
      )

    if self.mask.ndim < 2 or self.values.ndim < 2:
      raise jaxtyping.TypeCheckError(
          f'Expected values rank ({self.values.ndim}) and mask rank'
          f' ({self.mask.ndim}) to be at least 2.'
      )

    # Since Sequence is a struct.PyTree, and we pass Sequence through
    # transformations like scan, values and mask might get stacked to have a
    # higher rank batch dimension. For this reason, all we do here is check that
    # the values and mask shapes are coherent (mask shape is a prefix of values
    # shape).
    # TODO(rryan): We may want to allow broadcastable shapes at some point.
    if self.values.shape[: self.mask.ndim] != self.mask.shape:
      raise jaxtyping.TypeCheckError(
          f'Sequence values shape ({self.values.shape}) does not match mask'
          f' shape ({self.mask.shape}).'
      )

  @property
  @override
  def shape(self) -> Shape:
    """Returns the shape of the sequence values."""
    return self.values.shape

  @property
  @override
  def ndim(self) -> int:
    """Returns the rank of the sequence values."""
    return self.values.ndim

  @property
  @override
  def channel_shape(self) -> Shape:
    """Returns the channel shape (the shape without batch and time)."""
    return self.values.shape[2:]

  @property
  @override
  def channel_spec(self) -> ChannelSpec:
    """Returns a "spec" for this sequence (the channel shape and dtype)."""
    return ChannelSpec(self.channel_shape, self.dtype)

  @property
  @override
  def dtype(self) -> np.dtype:
    """Returns the dtype of the sequence values."""
    return self.values.dtype

  @classmethod
  @override
  def from_lengths(
      cls, values: ValuesT, lengths: LengthsT, is_masked: bool = False
  ) -> 'Sequence':
    """Returns a Sequence for values, with masking information from lengths."""
    values_arr = jnp.asarray(values)
    mask = sequence_mask(lengths, maxlen=values_arr.shape[1])
    return (
        MaskedSequence(values_arr, mask)
        if is_masked
        else Sequence(values_arr, mask)
    )

  @classmethod
  @override
  def from_values(cls, values: ValuesT) -> 'MaskedSequence':
    """Returns a MaskedSequence for values, assuming every timestep is valid."""
    if values.ndim < 2:
      raise ValueError(f'Expected {values.ndim=} to be at least 2.')
    return MaskedSequence(values, jnp.ones(values.shape[:2], jnp.bool_))

  @classmethod
  @override
  def concatenate_sequences(cls, sequences: Iterable['Sequence']) -> 'Sequence':
    """Concatenates sequences and their masks on the time axis."""
    values = []
    masks = []
    all_masked = True
    for sequence in sequences:
      if not isinstance(sequence, MaskedSequence):
        all_masked = False
      values.append(sequence.values)
      masks.append(sequence.mask)
    if all_masked:
      sequence_type = MaskedSequence
    else:
      sequence_type = Sequence
    return sequence_type(
        jnp.concatenate(values, axis=1), jnp.concatenate(masks, axis=1)
    )

  @override
  def expanded_mask(self) -> ExpandedMaskT:
    """Returns the Sequence mask with dimensions expanded to match values."""
    return self.mask.reshape(self.mask.shape + (1,) * (self.values.ndim - 2))

  @override
  def concatenate(self, other: 'Sequence') -> 'Sequence':
    """Concatenates this sequence with other on the time dimension."""
    values = jnp.concatenate([self.values, other.values], axis=1)
    mask = jnp.concatenate([self.mask, other.mask], axis=1)

    # Preserve mask state if both sequences are masked.
    return_type = type(self) if type(self) is type(other) else Sequence
    return return_type(values, mask)

  @override
  def apply_values(
      self,
      values_fn: Callable[Concatenate[ValuesT, ApplyValuesParams], NewValuesT],
      *args: ApplyValuesParams.args,
      **kwargs: ApplyValuesParams.kwargs,
  ) -> 'Sequence[NewValuesT, MaskT]':
    """Transforms values with values_fn, assuming result is unmasked."""
    return Sequence(values_fn(self.values, *args, **kwargs), self.mask)

  @override
  def apply_values_masked(
      self,
      values_fn: Callable[
          Concatenate[ValuesT, ApplyValuesMaskedParams], NewValuesT
      ],
      *args: ApplyValuesMaskedParams.args,
      **kwargs: ApplyValuesMaskedParams.kwargs,
  ) -> 'Sequence[NewValuesT, MaskT]':
    """Transforms values with values_fn, preserving masked state."""
    return type(self)(values_fn(self.values, *args, **kwargs), self.mask)

  @override
  def apply(
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, ApplyParams], tuple[NewValuesT, NewMaskT]
      ],
      *args: ApplyParams.args,
      **kwargs: ApplyParams.kwargs,
  ) -> 'Sequence[NewValuesT, NewMaskT]':
    """Transforms values/mask with apply_fn, assuming result is unmasked."""
    values, mask = apply_fn(self.values, self.mask, *args, **kwargs)
    return Sequence(values, mask)

  @override
  def apply_masked(
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, ApplyMaskedParams],
          tuple[NewValuesT, NewMaskT],
      ],
      *args: ApplyMaskedParams.args,
      **kwargs: ApplyMaskedParams.kwargs,
  ) -> 'Sequence[NewValuesT, NewMaskT]':
    """Transforms values/mask with apply_fn, preserving masked state."""
    values, mask = apply_fn(self.values, self.mask, *args, **kwargs)
    return type(self)(values, mask)

  @override
  def astype(
      self,
      dtype: DType | None,
  ) -> Self:
    """Returns a copy of this sequence with its values cast to dtype."""
    return type(self)(self.values.astype(dtype), self.mask)

  @override
  def lengths(self) -> jt.Int[jt.ArrayT, 'B']:
    """Returns the number of valid timesteps per batch item."""
    return jnp.sum(self.mask.astype(jnp.int32), axis=1)

  @override
  def __getitem__(
      self,
      the_slice: slice | tuple[int | slice | None | types.EllipsisType, ...],
  ) -> Self:
    """Slices the Sequence values and mask with the provided slice."""
    if isinstance(the_slice, slice):
      the_slice = (the_slice,)
    if not all(isinstance(dim, slice) for dim in the_slice[:2]):
      raise ValueError(
          'Sequence[...] must only be used to slice, not index, batch and time '
          'dimensions. Got: %s'
          % repr(the_slice)
      )
    return type(self)(
        self.values.__getitem__(the_slice), self.mask.__getitem__(the_slice[:2])
    )

  @override
  def pad_time(
      self,
      pad_left: int | jax.Array | np.integer,
      pad_right: int | jax.Array | np.integer,
      valid: bool,
      pad_value: jt.Scalar | None = None,
  ) -> Self:
    """Pads this sequence with timesteps on the left and right.

    Args:
      pad_left: Amount to pad on the left.
      pad_right: Amount to pad on the right.
      valid: Whether padded values are considered valid (i.e. unmasked).
      pad_value: An optional pad value to use for padding.

    Returns:
      A sequence of the same time with the padded values appended.
    """
    values_rank = self.values.ndim
    pad_value = 0.0 if pad_value is None else pad_value
    if not pad_left and not pad_right:
      return self
    # jnp.pad's stub omits np.integer from PadValueLike.
    time_pad = typing.cast(list[int | jax.Array], [pad_left, pad_right])
    values = jnp.pad(
        self.values,
        [[0, 0], time_pad] + [[0, 0]] * (values_rank - 2),
        constant_values=jnp.asarray(pad_value).astype(self.values.dtype),
    )
    mask = jnp.pad(
        self.mask,
        [[0, 0], time_pad],
        constant_values=valid,
    )
    return_type = type(self)
    # If padding invalid timesteps with a non-zero value, the result is not
    # a MaskedSequence, even if the input was.
    if isinstance(self, MaskedSequence) and not valid and pad_value != 0.0:
      return_type = Sequence
    return typing.cast(Self, return_type(values, mask))

  def reverse_time(self) -> Self:
    """Reverses the sequence along the time dimension.

    Note that this only reverses the physical array with no assumptions about
    whether the sequence is contiguous / ragged.

    Returns:
      The sequence with values and mask reversed along the time dimension of the
      physical array.
    """
    return type(self)(
        jnp.flip(self.values, axis=1), jnp.flip(self.mask, axis=1)
    )

  def pad_to_multiple(self, block_size: int | jax.Array | np.integer) -> Self:
    pad_length = (
        self.shape[1] + block_size - 1
    ) // block_size * block_size - self.shape[1]
    return self.pad_time(pad_left=0, pad_right=pad_length, valid=False)

  @override
  def mask_invalid(self, mask_value: complex | None = None) -> 'Sequence':
    """Returns a sequence with invalid timesteps replaced with mask_value."""
    return mask_invalid(self, mask_value)

  @override
  def unmask(self) -> 'Sequence':
    """Returns an unmasked version of this sequence with unchanged values."""
    # We are already an unmasked sequence.
    return self


class MaskedSequence(
    Generic[ValuesT, MaskT],
    Sequence[ValuesT, MaskT],
    spec.MaskedSequence[ValuesT, MaskT],
):
  """Sequence whose invalid timesteps are masked to zero."""

  @override
  def apply_values_masked(
      self,
      values_fn: Callable[
          Concatenate[ValuesT, ApplyValuesMaskedParams], NewValuesT
      ],
      *args: ApplyValuesMaskedParams.args,
      **kwargs: ApplyValuesMaskedParams.kwargs,
  ) -> 'MaskedSequence[NewValuesT, MaskT]':
    return typing.cast(
        MaskedSequence,
        super().apply_values_masked(values_fn, *args, **kwargs),
    )

  @override
  def apply_masked(
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, ApplyMaskedParams],
          tuple[NewValuesT, NewMaskT],
      ],
      *args: ApplyMaskedParams.args,
      **kwargs: ApplyMaskedParams.kwargs,
  ) -> 'MaskedSequence[NewValuesT, NewMaskT]':
    return typing.cast(
        MaskedSequence,
        super().apply_masked(apply_fn, *args, **kwargs),
    )

  @override
  def mask_invalid(self, mask_value: complex | None = None) -> 'Sequence':
    """Returns a sequence with invalid timesteps replaced with mask_value."""
    if mask_value is None:
      return self
    else:
      return mask_invalid(self, mask_value)

  @override
  def unmask(self) -> Sequence:
    """Returns an unmasked version of this sequence with unchanged values."""
    return Sequence(self.values, self.mask)


def mask_invalid(
    sequence: Sequence,
    mask_value: complex | None = None,
) -> 'Sequence':
  """Returns a sequence whose invalid timesteps are replaced with mask_value."""
  expanded_mask = sequence.expanded_mask()
  if mask_value is None:
    masked_values = jnp.zeros_like(sequence.values)
    result_type = MaskedSequence
  else:
    masked_values = jnp.full(
        sequence.values.shape, mask_value, sequence.values.dtype
    )
    result_type = Sequence
  masked_values = jnp.where(expanded_mask, sequence.values, masked_values)
  return result_type(masked_values, sequence.mask)


class MetaSequenceT(abc.ABCMeta):
  """A metaclass for SequenceT to support jaxtyping-style type parameters."""

  def __getitem__(cls, item):
    dtype, shape = item
    axes = shape.split(' ')
    if len(axes) < 2:
      raise ValueError(
          'Shape spec must contain at least two components for the batch and'
          f' time dimensions, got: {shape}.'
      )

    values_dtype = dtype[jt.ArrayT, shape]
    batch_time = ' '.join(axes[:2])
    mask_dtype = jt.Bool[jt.ArrayT, batch_time]
    return (
        Sequence[values_dtype, mask_dtype]
        | MaskedSequence[values_dtype, mask_dtype]
    )


class SequenceT(Sequence, metaclass=MetaSequenceT):
  pass


def _sequence_checker_fn(value, origin_type, args, memo):
  """Checks that Sequence's values/mask adheres to the type spec."""
  del origin_type

  if not isinstance(value, Sequence):
    raise TypeError(f'{value} is not a Sequence.')

  values_dtype, mask_dtype = args

  try:
    typeguard.check_type_internal(
        value.values,
        values_dtype,
        memo=memo,
    )
  except typeguard.TypeCheckError as exc:
    exc.append_path_element('values')
    raise

  try:
    typeguard.check_type_internal(
        value.mask,
        mask_dtype,
        memo=memo,
    )
  except typeguard.TypeCheckError as exc:
    exc.append_path_element('mask')
    raise


def _sequence_checker_lookup_fn(
    origin_type: Any, args: tuple[Any, ...], extras: tuple[Any, ...]
):
  """Lookup function to register Sequence type checker in typeguard."""
  del args
  del extras
  return (
      _sequence_checker_fn
      if origin_type in (Sequence, MaskedSequence)
      else None
  )


def _add_custom_checker_lookup_fn(lookup_fn):
  """Add custom Sequence checker lookup function to typeguard."""
  if hasattr(typeguard, 'checker_lookup_functions'):
    # Recent `typeguard` has different API.
    checker_lookup_fns = typeguard.checker_lookup_functions
  elif hasattr(typeguard, 'config') and hasattr(
      typeguard.config, 'checker_lookup_functions'
  ):
    # TODO(rryan): Remove once typeguard is updated
    checker_lookup_fns = getattr(typeguard.config, 'checker_lookup_functions')
  else:
    # This typeguard version (e.g. 2.13.3) doesn't support custom checkers.
    return
  for i, f in enumerate(checker_lookup_fns):
    # Check qualname instead of equality, to avoid many copies when reloading
    # modules from colab.
    if f.__qualname__ == lookup_fn.__qualname__:
      # replace
      checker_lookup_fns[i : i + 1] = [lookup_fn]
      break
  else:  # prepend
    checker_lookup_fns[:0] = [lookup_fn]


_add_custom_checker_lookup_fn(_sequence_checker_lookup_fn)


class Steppable(spec.Steppable[Sequence, Sequence, ChannelSpec], abc.ABC):
  """A sequence processing layer that can be executed layerwise or stepwise.

  # Step-wise execution:

  A SequenceLayer supports step-wise execution if its `supports_step` property
  is true. Most built-in SequenceLayers support step-wise processing by default,
  but may support processing features that are not causal and therefore cannot
  be executed step-by-step (e.g. non-causal convolutions, bidirectional RNNs,
  etc.).

  When executing step-wise, use the `step` or `step_with_emits` method to
  process a block of inputs (a `Sequence` shaped `[b, block_size * n, ...]`) and
  a `state` input whose structure matches `get_initial_state`.

  This produces:
  - An output `Sequence` shaped  `[b, block_size * n * output_ratio, ...]`
    whose `...` shape matches `get_output_shape`.
  - A `state` output whose structure matches `get_initial_state`.
  - (Optionally) an `emits` output.

  The output `Sequence` is the primary output of the step, while the `emits`
  represent "auxiliary" outputs that are produced by the layer (for example,
  debug output).

  # Layer-wise execution:

  When executing layer-wise, use the `layer` or `layer_with_emits` method to
  process inputs (a `Sequence` shaped `[b, t, ...]`).

  This produces:
  - An output `Sequence` shaped  `[b,  t * output_ratio, ...]`
    whose `...` shape matches `get_output_shape`.
  - (Optionally) an `emits` output.

  The output `Sequence` is the primary output of the layer, while the `emits`
  represent "auxiliary" outputs that are produced by the layer (for example,
  debug output).

  # Latency

  SequenceLayers have an input and output "latency" to describe their latency
  characteristics. Latency is the number of input or output timesteps from
  step-wise excecution that are input or output before the step-wise output of
  the layer matches the layer-wise output of the layer.

  An invariant that all layers must maintain is that for the layer-wise output
  and step-wise output:

  ```
  y_layer = l.layer(x, training=training)

  # Pad x with input_latency timesteps to process the entire sequence:
  x = x.pad_time(0, l.input_latency, valid=False)

  y_step, _, _ = utils.step_by_step_dynamic(l, x, training=training)
  ```

  The step-wise output is equivalent to the layer-wise output after dropping the
  initial latency timesteps of the step-wise output:

  ```
  y_layer == y_step[:, l.output_latency:]
  ```
  """

  path: str  # Provided by nn.Module.

  @property
  @override
  def block_size(self) -> int:
    """The block size multiple required by the layer.

    Sequences (`[b, t, ...]`) passed to `step` will come in multiples of
    `block_size` timesteps. In other words, `t % block_size == 0`.

    Returns:
      The layer's block size.
    """
    return 1

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    """The number of output frames for one input frame."""
    return fractions.Fraction(1)

  @property
  @override
  def supports_step(self) -> bool:
    """Returns whether this layer supports the SequenceLayer.step method."""
    return True

  @property
  @override
  def input_latency(self) -> int:
    """Returns the input latency of this layer.

    Input latency is defined as the number of input timesteps before the
    step-wise output of the layer matches its layer-wise output.
    """
    return 0

  @property
  @override
  def output_latency(self) -> int:
    """Returns the output latency of this layer.

    Output latency is defined as the number of output timesteps before the
    step-wise output of the layer matches its layer-wise output.
    """
    # Layers can only produce discrete delays, so truncate the output latency
    # to integer here.
    return int(self.input_latency * self.output_ratio)

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    """Returns the accumulated input latency of this layer."""
    return math.ceil(input_latency / self.output_ratio) + self.input_latency

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    """Returns the accumulated output latency of this layer."""
    output_ratio = self.output_ratio
    if required_delay := -output_latency % (1 / output_ratio):
      path = '/'.join(self.path)
      raise ValueError(
          f'Input to {self.__class__.__name__}(path={path!r}) has a step-wise'
          f' incoming {output_latency=} which is not divisible'
          f" by the layer's {output_ratio=}. Insert a delay of"
          f' -output_latency % (1/output_ratio)={required_delay} before the'
          ' layer to compensate.'
      )

    # After the above check, we know the accumulated output latency is divisible
    # by the output ratio.
    return int(output_latency * output_ratio) + self.output_latency

  @property
  @override
  def receptive_field(self) -> ReceptiveField:
    """Returns the range of the receptive field of this layer.

    A (start, end) tuple indicating the input time step range
    `[ti + start, ti + end]` that affects the output step `to`, where `ti` is
    the first step of the input block corresponding to `to`, i.e.,
    `ti = to // output_ratio`.

    For cases where the receptive field varies across steps, we return the
    union of the receptive fields. For example, with 2x downsampling and 2x
    upsampling, the receptive field is [0, 1] at even steps and [-1, 0] at odd
    steps. This property would return [-1, 1]. The `receptive_field_per_step`
    property is a helper to compute the overall receptive field of a layer and
    the receptive field of a composition of layers.

    Infinite receptive field is represented with +/-np.inf. E.g., RNNs have
    (-np.inf, 0) receptive field.

    No receptive field is represented as None. E.g., Conv1DTranspose with
    kernel_size=1, stride=2, produces None receptive field for every other step.
    """

    # To avoid circular dependency, the logic here is copied from utils.py, can
    # we dedup?
    rf_per_step = self.receptive_field_per_step
    validate_receptive_field_per_step(rf_per_step)

    # Only pick the steps that have receptive field.
    rf_list = {s: rf for s, rf in rf_per_step.items() if rf is not None}
    if not rf_list:
      # No receptive field if all steps have no receptive field.
      return None

    # Compute the overall union of the receptive fields.
    min_start = np.inf
    max_end = -np.inf
    for start, end in rf_list.values():
      min_start = min(min_start, start)
      max_end = max(max_end, end)
    return min_start, max_end

  # Should we cache this property? To compute the overall receptive field of a
  # a composition of layers, we traverse all the possible paths to the input
  # sequence in a brute force BFS manner. To avoid recomputing this property
  # over and over, we can cache it.
  @property
  @override
  def receptive_field_per_step(self) -> dict[int, ReceptiveField]:
    """Returns the range of the receptive field of this layer per step.

    For the cases that receptive field varies across steps, and repeats every
    `n` steps, this property provides the per step receptive field, where steps
    should be a contiguous range starting from 0. E.g., with 2x down-sampling
    and 2x up-sampling, the receptive field at even steps is [0, 1] and at odd
    steps is [-1, 0], so we get {0: [-1, 1], 1: [0, 1]}.

    This serves as a helper to compute the overall receptive field of the layer
    and the receptive field of composition of layers.

    In most layers, the receptive field does not vary across steps, and this
    property returns a single receptive field for step 0, i.e., {0: (p, f)}.
    """
    layer_name = type(self).__name__
    raise NotImplementedError(
        f'receptive_field_per_step is not implemented by {layer_name}'
    )

  @abc.abstractmethod
  @override
  def layer(
      self, x: Sequence, *, training: bool, constants: Constants | None = None
  ) -> Sequence:
    """Process this layer layer-wise.

    Args:
      x: Input sequence with values shaped [b, t_i, ...].
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the source sequence to attend to.

    Returns:
      y: The outputs corresponding to this layer with values shaped
        [b, t_o, ...] where `t_o == t_i * output_ratio`. t_o may have been
        truncated to only represent valid frames.
    """

  @override
  def layer_with_emits(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, Emits]:
    """Process this layer layer-wise, producing emitted tensors.

    This is like `layer`, except it has an additional return value which is the
    "emitted" tensors for the layer. The emitted tensors are a structure of
    tensors whose whose values are `ArrayLike`s or `Sequence`s.

    Args:
      x: Input sequence with values shaped [b, t_i, ...].
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the key/value sequence to attend to.

    Returns:
      y: The outputs corresponding to this layer with values shaped
        [b, t_o, ...] where `t_o == t_i * output_ratio`. t_o may have been
        truncated to only represent valid frames.
      emits: A nest of emitted tensors or Sequences.
    """
    outputs = self.layer(x, training=training, constants=constants)
    return outputs, ()

  def __call__(
      self, x: Sequence, training: bool, constants: Constants | None = None
  ) -> Sequence:
    """For Flax-compatibility, define __call__ as an alias for layer."""
    return self.layer(x, training=training, constants=constants)

  @abc.abstractmethod
  @override
  def step(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State]:
    """Process this layer step-wise, producing emitted tensors.

    Args:
      x: Input sequence with values shaped [b, t_i, ...], where t_i is a
        multiple of block_size.
      state: A structure of state tensors matching get_initial_state. The
        previous state for this layer.
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the key/value sequence to attend to.

    Returns:
      y: The outputs corresponding to this step with values shaped [b, t_o, ...]
        where `t_o == t_i * output_ratio`.
      state: A structure of state tensors matching get_initial_state. The
        new state for this layer.
    """

  @override
  def step_with_emits(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State, Emits]:
    """Process this layer step-wise, producing emitted tensors.

    This is like `step`, except it has an additional return value which is the
    "emitted" tensors for the step. The emitted tensors are a structure of
    tensors whose values are `ArrayLike`s or `Sequence`s.

    Args:
      x: Input sequence with values shaped [b, t_i, ...], where t_i is a
        multiple of block_size.
      state: A structure of state tensors matching get_initial_state. The
        previous state for this layer.
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the key/value sequence to attend to.

    Returns:
      y: The outputs corresponding to this step with values shaped [b, t_o, ...]
        where `t_o == t_i * output_ratio`.
      state: A structure of state tensors matching get_initial_state. The
        new state for this layer.
      emits: A nest of emitted tensors or Sequences.
    """
    outputs, state = self.step(x, state, training=training, constants=constants)
    return outputs, state, ()

  @abc.abstractmethod
  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ChannelSpec,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> State:
    """Returns the initial state for this SequenceLayer.

    Args:
      batch_size: The batch size to create state for.
      input_spec: An input ChannelSpec representing the channel shape and dtype
        of the input that will be stepped.
      training: Whether we are in training mode.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the source sequence to attend to.

    Returns:
      An integer, TensorShape or structure of integer/TensorShapes.
    """

  @abc.abstractmethod
  @override
  def get_output_shape(
      self, input_shape: ShapeLike, *, constants: Constants | None = None
  ) -> Shape:
    """Returns the output shape this layer produces for an input shape.

    Args:
      input_shape: A shape representing the channels dimension of the input
        sequence (i.e. not including the batch or time dimension).
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the source sequence to attend to.

    Returns:
      A shape representing the output channels dimensions (i.e. not including
      the batch or time dimension).
    """

  @override
  @nn.nowrap
  def get_output_shape_for_sequence(
      self,
      x: Sequence,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    """Returns the output shape this layer produces for the provided Sequence.

    A convenience wrapper around get_output_shape.

    Args:
      x: Sequence. An input sequence.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the source sequence to attend to.

    Returns:
      A shape representing the output channels dimensions (i.e. not including
      the batch or time dimension).
    """
    return self.get_output_shape(x.channel_shape, constants=constants)

  @nn.nowrap
  def get_output_spec_for_sequence(
      self, x: Sequence, *, constants: Constants | None = None
  ) -> ChannelSpec:
    """Returns the output spec this layer produces for the provided Sequence.

    A convenience wrapper around get_output_spec.

    Args:
      x: Sequence. An input sequence.
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the source sequence to attend to.

    Returns:
      A ChannelSpec which represents the output channels dimensions (i.e. not
      including the batch or time dimension) and dtype.
    """
    return self.get_output_spec(x.channel_spec, constants=constants)

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self, input_dtype: DType, *, constants: Constants | None = None
  ) -> DType:
    """Returns the layer's output dtype for the specified input dtype."""

  @override
  @nn.nowrap
  def get_output_spec(
      self,
      input_spec: ChannelSpec,
      *,
      constants: Constants | None = None,
  ) -> ChannelSpec:
    """Returns the output spec this layer produces for the provided input spec.

    Args:
      input_spec: A ChannelSpec which represents the channels shape and dtype of
        the input sequence (i.e. not including the batch or time dimension).
      constants: A dictionary of constant name to ArrayLike or sl.Sequence.
        Values or sequences that are "constant" with respect to the
        SequenceLayer, but may affect its processing. For example, for an
        attention layer this may contain the source sequence to attend to.

    Returns:
      A ChannelSpec which represents the output channels dimensions (i.e. not
      including the batch or time dimension) and dtype.
    """
    shape = self.get_output_shape(input_spec.shape, constants=constants)
    dtype = self.get_output_dtype(input_spec.dtype, constants=constants)
    return ChannelSpec(shape, dtype)


def _check_step_common(layer: Steppable, x: Sequence) -> None:
  """Checks layer is steppable and step input is a multiple of block size."""
  if not layer.supports_step:
    raise ValueError(f'{layer.__class__.__name__} does not support step().')

  block_size = layer.block_size

  if x.shape[1] % block_size != 0:
    raise ValueError(
        f'{layer.__class__.__name__} received input with shape'
        f' {x.shape=} which is not a multiple of {block_size=}.'
    )


def _check_output_spec(
    layer: Steppable, x: Sequence, y: Sequence, constants: Constants | None
):
  """Checks the layer output matches get_output_spec."""
  expected_output_spec = layer.get_output_spec(
      x.channel_spec, constants=constants
  )
  if y.dtype != expected_output_spec.dtype:
    logging.warning(
        '%s produced output (%s) for input (%s) whose dtype does not match'
        ' get_output_spec (%s)',
        layer.__class__.__name__,
        y.channel_spec,
        x.channel_spec,
        expected_output_spec,
    )

  if y.channel_shape != expected_output_spec.shape:
    raise ValueError(
        f'{layer.__class__.__name__} produced output ({y.channel_spec}) for'
        f' input ({x.channel_spec}), whose shape does not match get_output_spec'
        f' ({expected_output_spec}).'
    )


def _check_output_ratio(layer: Steppable, x: Sequence, y: Sequence):
  output_ratio = layer.output_ratio
  expected_output_length = x.shape[1] * output_ratio
  if y.shape[1] != expected_output_length:
    raise ValueError(
        f'{layer.__class__.__name__} produced output ({y.shape}) for input'
        f' ({x.shape}), whose length does not equal'
        f' {expected_output_length} ({output_ratio=}).'
    )


_FnT = TypeVar('_FnT', bound=Callable[..., Any])


def check_layer(layer_fn: _FnT) -> _FnT:
  """A decorator that validates layer inputs and outputs."""

  @functools.wraps(layer_fn)
  def check_layer_fn(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> Sequence:
    y = layer_fn(self, x, training=training, constants=constants)
    _check_output_spec(self, x, y, constants)

    return y

  return typing.cast(_FnT, check_layer_fn)


def check_layer_with_emits(layer_with_emits_fn: _FnT) -> _FnT:
  """A decorator that validates layer_with_emits inputs and outputs."""

  @functools.wraps(layer_with_emits_fn)
  def check_layer_with_emits_fn(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, Emits]:
    y, emits = layer_with_emits_fn(
        self, x, training=training, constants=constants
    )
    _check_output_spec(self, x, y, constants)

    return y, emits

  return typing.cast(_FnT, check_layer_with_emits_fn)


def check_step(step_fn: _FnT) -> _FnT:
  """A decorator that validates step inputs and outputs."""

  @functools.wraps(step_fn)
  def check_step_fn(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State]:

    _check_step_common(self, x)

    # TODO(rryan): Validate state pytree does not change.
    y, state = step_fn(self, x, state, training=training, constants=constants)
    _check_output_spec(self, x, y, constants)
    _check_output_ratio(self, x, y)

    return y, state

  return typing.cast(_FnT, check_step_fn)


def check_step_with_emits(step_with_emits_fn: _FnT) -> _FnT:
  """A decorator that validates step_with_emits inputs and outputs."""

  @functools.wraps(step_with_emits_fn)
  def check_step_with_emits_fn(
      self: Steppable,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State, Emits]:
    _check_step_common(self, x)

    # TODO(rryan): Validate state pytree does not change.
    y, state, emits = step_with_emits_fn(
        self, x, state, training=training, constants=constants
    )
    _check_output_spec(self, x, y, constants)
    _check_output_ratio(self, x, y)

    return y, state, emits

  return typing.cast(_FnT, check_step_with_emits_fn)


class SequenceLayer(
    nn.Module,
    Steppable,
    spec.SequenceLayer[Sequence, Sequence, ChannelSpec],
    abc.ABC,
):
  """Base Module for Sequence Layers."""


class PreservesType(spec.PreservesType):
  """A mix-in for layers that do not change the input dtype."""

  @override
  @nn.nowrap
  def get_output_dtype(
      self, input_dtype: DType, *, constants: Constants | None = None
  ) -> DType:
    del constants
    return input_dtype


class PreservesShape(spec.PreservesShape):
  """A mix-in for layers that do not change the input shape."""

  @override
  @nn.nowrap
  def get_output_shape(
      self, input_shape: ShapeLike, *, constants: Constants | None = None
  ) -> Shape:
    del constants
    return tuple(input_shape)


class Emitting(
    SequenceLayer, spec.Emitting[Sequence, Sequence, ChannelSpec], abc.ABC
):
  """A SequenceLayer that emits auxiliary tensors.

  This is a convenience subclass that implements step and layer in terms of
  step_with_emits and layer_with_emits, so that implementors need only implement
  two of the four methods. For emits that are substantially expensive to compute
  subclasses can choose to implement all four and save computation in those that
  do not produce emits.
  """

  @override
  def step(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State]:
    output, state, _ = self.step_with_emits(
        x, state, training=training, constants=constants
    )
    return output, state

  @abc.abstractmethod
  @override
  def step_with_emits(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State, Emits]:
    pass

  @override
  def layer(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> Sequence:
    outputs, _ = self.layer_with_emits(
        x, training=training, constants=constants
    )
    return outputs

  @abc.abstractmethod
  @override
  def layer_with_emits(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, Emits]:
    pass


class Stateless(
    SequenceLayer, spec.Stateless[Sequence, Sequence, ChannelSpec], abc.ABC
):
  """A SequenceLayer with no state over time required for step-wise processing.

  Sub-classes must only implement:
  - layer
  - get_output_shape
  - get_output_dtype
  """

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, ReceptiveField]:
    return {0: (0, 0)}

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ChannelSpec,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> State:
    del batch_size
    del input_spec
    del training
    del constants
    return ()

  @override
  def step(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State]:
    return self.layer(x, training=training, constants=constants), state

  @abc.abstractmethod
  @override
  def get_output_shape(
      self, input_shape: ShapeLike, *, constants: Constants | None = None
  ) -> Shape:
    pass

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self, input_dtype: DType, *, constants: Constants | None = None
  ) -> DType:
    pass

  @abc.abstractmethod
  @override
  def layer(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> 'Sequence':
    pass


class StatelessEmitting(
    Emitting, spec.StatelessEmitting[Sequence, Sequence, ChannelSpec], abc.ABC
):
  """A SequenceLayer with no state over time that emits auxiliary tensors.

  Sub-classes must only implement:
  - layer_with_emits
  - get_output_shape
  - get_output_dtype
  """

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, ReceptiveField]:
    return {0: (0, 0)}

  @override
  def step_with_emits(
      self,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State, Emits]:
    outputs, emits = self.layer_with_emits(
        x, training=training, constants=constants
    )
    return outputs, state, emits

  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ChannelSpec,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> State:
    del batch_size
    del input_spec
    del training
    del constants
    return ()

  @abc.abstractmethod
  @override
  def get_output_shape(
      self, input_shape: ShapeLike, *, constants: Constants | None = None
  ) -> Shape:
    pass

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self, input_dtype: DType, *, constants: Constants | None = None
  ) -> DType:
    pass

  @abc.abstractmethod
  @override
  def layer_with_emits(
      self,
      x: Sequence[ValuesT, MaskT],
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence[ValuesT, MaskT], Emits]:
    pass


class StatelessPointwise(
    PreservesShape,
    Stateless,
    spec.StatelessPointwise[Sequence, Sequence, ChannelSpec],
    abc.ABC,
):
  """A SequenceLayer that has no state and operates pointwise on its input."""


class StatelessPointwiseFunctor(
    StatelessPointwise,
    spec.StatelessPointwiseFunctor[Sequence, Sequence, ChannelSpec],
    abc.ABC,
):
  """A stateless SequenceLayer for simple pointwise processing fns."""

  @abc.abstractmethod
  @override
  def fn(self, values: ValuesT, mask: MaskT) -> tuple[ValuesT, MaskT]:
    """Transforms each scalar in values independently."""
    pass

  @property
  @override
  def mask_required(self):
    """Returns true if fn can change the sequence's masked state.

    If fn(0) -> 0, then mask_required() is False.
    """
    return True

  @check_layer
  @override
  def layer(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> Sequence:
    del training
    # If mask is not required, use Sequence.apply_masked, which preserves x's
    # type (i.e. a MaskedSequence stays a MaskedSequence).
    if self.mask_required:
      y = x.apply(self.fn)
    else:
      y = x.apply_masked(self.fn)
    return y


# Maps a module name (a key of `sys.modules`) to the alias it is conventionally
# imported as. Used to prefix `SequenceLayerConfig` constructors and non-literal
# leaf values (functions, dtypes, initializers, enums) in config reprs so that
# they are copy-pastable Python, e.g.
# `sl.Dense.Config(features=8, activation=jax.nn.gelu)`.
_CONFIG_REPR_ALIASES: dict[str, str] = {
    'sequence_layers.jax': 'sl',
    'sequence_layers.jax.initializers': 'sl.initializers',
    'jax.numpy': 'jnp',
    'jax.nn': 'jax.nn',
    'jax.lax': 'jax.lax',
    'flax.linen.initializers': 'nn.initializers',
    'numpy': 'np',
}

_OMIT_DEFAULT_REPR_FIELDS: contextvars.ContextVar[bool] = (
    contextvars.ContextVar('_OMIT_DEFAULT_REPR_FIELDS', default=True)
)


class _Verbatim(str):
  """A string whose `repr` is itself, so `!r` and `pprint` emit it unquoted."""

  def __repr__(self) -> str:
    return super().__str__()


def register_config_repr_alias(module_name: str, alias: str) -> None:
  """Registers an import alias used to prefix `SequenceLayerConfig` reprs.

  Any `SequenceLayerConfig` class or non-literal leaf value (such as a function,
  dtype, initializer, or `Enum` member) whose qualified name is reachable from
  `module_name` (i.e. `getattr`-ing its qualified name from the module yields
  the exact object) is rendered as `{alias}.{qualname}`. For example, if
  `my_project.layers` (conventionally imported as `ml`) exposes `MyLayer` with a
  nested `Config`:

    sl.register_config_repr_alias('my_project.layers', 'ml')
    repr(ml.MyLayer.Config(x=1))  # -> 'ml.MyLayer.Config(x=1)'

  Pre-registered aliases: `sequence_layers.jax` (`sl`),
  `sequence_layers.jax.initializers` (`sl.initializers`), `jax.numpy` (`jnp`),
  `jax.nn` (`jax.nn`), `jax.lax` (`jax.lax`), `flax.linen.initializers`
  (`nn.initializers`), and `numpy` (`np`).

  Args:
    module_name: The fully qualified module name (a key of `sys.modules`).
    alias: The name the module is conventionally imported as.
  """
  _CONFIG_REPR_ALIASES[module_name] = alias


def _resolve_qualname(module_name: str, qualname: str) -> Any:
  """Returns `module_name.qualname` if it is importable, otherwise None."""
  obj = sys.modules.get(module_name)
  for attr in qualname.split('.'):
    if obj is None:
      return None
    obj = getattr(obj, attr, None)
  return obj


def _config_repr_name(obj: Any) -> Any:
  """Returns a copy-pastable `_Verbatim` name for `obj`, or `obj` unchanged."""
  if isinstance(obj, np.dtype):
    return _Verbatim(f'jnp.dtype({obj.name!r})')
  if (
      repr_name := getattr(obj, '__dict__', {}).get('_sl_config_repr_name')
  ) is not None:
    return _Verbatim(repr_name)

  if isinstance(obj, enum.Enum):
    qualname: str | None = f'{type(obj).__qualname__}.{obj.name}'
  else:
    qualname = getattr(obj, '__qualname__', None)

  if isinstance(qualname, str):
    # `test_fn.<locals>.Layer.Config` -> `Layer.Config`.
    qualname = qualname.rpartition('<locals>.')[2]
    # Only prefix with an alias if the name actually resolves to `obj`.
    for module_name, alias in _CONFIG_REPR_ALIASES.items():
      if _resolve_qualname(module_name, qualname) is obj:
        return _Verbatim(f'{alias}.{qualname}')
    if isinstance(obj, type) and issubclass(obj, SequenceLayerConfig):
      return _Verbatim(qualname)
  return obj


def _format_config_value(value: Any) -> Any:
  """Wraps leaf values (including inside plain containers) for config reprs."""
  if isinstance(value, SequenceLayerConfig):
    return value
  # Exact type checks preserve NamedTuples (e.g. PartitionSpec, ChannelSpec).
  # pylint: disable=unidiomatic-typecheck
  if type(value) is tuple:
    return tuple(_format_config_value(v) for v in value)
  if type(value) is list:
    return [_format_config_value(v) for v in value]
  if type(value) is dict:
    return {
        _format_config_value(k): _format_config_value(v)
        for k, v in value.items()
    }
  # pylint: enable=unidiomatic-typecheck
  return _config_repr_name(value)


def _is_default_field_value(field: dataclasses.Field[Any], value: Any) -> bool:
  """Returns whether `value` is equal to `field`'s default value."""
  if field.default is not dataclasses.MISSING:
    default = field.default
  elif field.default_factory is not dataclasses.MISSING:
    default = field.default_factory()
  else:
    return False
  if value is default:
    return True
  if isinstance(value, (np.ndarray, jax.Array)):
    try:
      return bool(np.array_equal(value, default))
    except Exception:  # pylint: disable=broad-exception-caught
      return False
  try:
    return bool(value == default)
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _config_repr_fields(
    config: 'SequenceLayerConfig',
) -> list[dataclasses.Field[Any]]:
  """Returns the fields that should be rendered in `config`'s repr.

  By default, only constructor arguments with non-default values are rendered,
  so that the repr is concise and evaluating it re-creates an equal config. When
  called inside `SequenceLayerConfig.verbose_repr()`, all `init=True, repr=True`
  fields are returned, including those at their default values.

  Args:
    config: The config to render.
  """
  if not dataclasses.is_dataclass(config):
    return []
  omit_defaults = _OMIT_DEFAULT_REPR_FIELDS.get()
  return [
      field
      for field in dataclasses.fields(config)
      if field.init
      and field.repr
      and not (
          omit_defaults
          and _is_default_field_value(field, getattr(config, field.name))
      )
  ]


class SequenceLayerConfig(spec.SequenceLayerConfig, abc.ABC):
  """Base class for SequenceLayer configuration objects.

  Requires a no-argument make() method which returns a SequenceLayer.

  This generic type allows users of SequenceLayers to abstract away the details
  of the specific SequenceLayer in use. This allows easy swapping of
  implementations based on behaviors (steppability, output ratio, latency,
  etc.).

  The repr (and str) of a config is a copy-pastable Python expression that
  re-creates it, e.g. `sl.Serial.Config(layers=(sl.Dense.Config(features=8),))`.
  Fields with default values are omitted (use `config.verbose_repr()` to include
  them, e.g. when logging). The constructor name is derived from the config's
  `__qualname__` (so a `Config` nested in `MyLayer` renders as
  `MyLayer.Config`), prefixed with an alias registered via
  `register_config_repr_alias` if the config is reachable from that module.
  To override the name, e.g. for a config that is not nested in its layer, pass
  `repr_name` as a class keyword:

    @dataclasses.dataclass(frozen=True)
    class MyLayerConfig(sl.SequenceLayerConfig, repr_name='ml.MyLayerConfig'):
      ...
  """

  def __init_subclass__(cls, *, repr_name: str | None = None, **kwargs: Any):
    super().__init_subclass__(**kwargs)
    if repr_name is not None:
      # Read via cls.__dict__ so that subclasses do not inherit the override.
      cls._sl_config_repr_name = repr_name
    # `@dataclasses.dataclass` (which runs after `__init_subclass__`) only
    # generates a `__repr__` if the class does not define one itself. Setting
    # these here makes every subclass use the base class implementations,
    # unless the subclass explicitly defines its own.
    if '__repr__' not in cls.__dict__:
      cls.__repr__ = SequenceLayerConfig.__repr__
    # Guard against mixins defining `__str__` earlier in the MRO.
    if '__str__' not in cls.__dict__:
      cls.__str__ = SequenceLayerConfig.__str__

  @reprlib.recursive_repr()
  def __repr__(self) -> str:
    args = ', '.join(
        f'{field.name}={_format_config_value(getattr(self, field.name))!r}'
        for field in _config_repr_fields(self)
    )
    return f'{_config_repr_name(type(self))}({args})'

  def __str__(self) -> str:
    # Delegate (rather than alias) so that custom `__repr__`s are respected.
    return repr(self)

  def verbose_repr(self, *, multiline: bool = False, width: int = 80) -> str:
    """Returns a repr including fields at their default values.

    Unlike `repr(config)`, which omits default-valued fields for concision,
    `verbose_repr()` renders every `init=True, repr=True` field on this config
    and any nested `SequenceLayerConfig`s. This is useful when logging configs
    so that the recorded values do not depend on future default changes.

    Args:
      multiline: If True, formats with `pprint.pformat` across multiple lines
        when exceeding `width`.
      width: Maximum line width when `multiline=True`.
    """
    token = _OMIT_DEFAULT_REPR_FIELDS.set(False)
    try:
      if multiline:
        return pprint.pformat(self, width=width)
      return repr(self)
    finally:
      _OMIT_DEFAULT_REPR_FIELDS.reset(token)

  def __treescope_repr__(self, path: str | None, subtree_renderer: Any) -> Any:
    """Renders this config in Treescope with the same name as `__repr__`."""
    # Only called by Treescope, so it has already been imported.
    rendering_parts = importlib.import_module('treescope.rendering_parts')
    children = rendering_parts.build_field_children(
        self,
        path,
        subtree_renderer,
        fields_or_attribute_names=_config_repr_fields(self),
    )
    return rendering_parts.build_foldable_tree_node_from_children(
        prefix=f'{_config_repr_name(type(self))}(',
        children=children,
        suffix=')',
        path=path,
    )

  @abc.abstractmethod
  @override
  def make(self) -> SequenceLayer:
    """Builds a SequenceLayer from this config."""
    pass

  @override
  def copy(self, **kwargs) -> Self:
    """Create a copy of this config.

    Args:
      **kwargs: Keywords which correspond to attributes in the config copy, that
        should be overridden with their respective provided values.

    Returns:
      A new instance of this config, possibly with overridden attributes.

    Raises:
      AttributeError: The provided kwargs are not valid fields of this config.
      TypeError: The implementation does not support this config type. In this
        base implementation, only dataclasses with hashable fields are supported
        (a proxy for immutability, to avoid accidental mutation via e.g. shared
        child configs).
    """
    if not dataclasses.is_dataclass(self) or isinstance(self, type):
      raise TypeError(f'SequenceLayerConfig {self=} is not a dataclass.')

    unhashable = dict()
    for field in dataclasses.fields(self):
      value = getattr(self, field.name)
      if not value.__hash__:
        unhashable[field.name] = value
    if unhashable:
      raise TypeError(
          f'SequenceLayerConfig {self=} has unhashable fields: {unhashable}.'
      )

    try:
      return typing.cast(Self, dataclasses.replace(self, **kwargs))
    except TypeError as type_error:
      raise AttributeError(
          'Failed to copy SequenceLayerConfig. Make sure that the kwargs keys '
          f"({list(kwargs.keys())}) you're passing to copy() are all fields "
          f'in the SequenceLayerConfig being copied: {self}, {kwargs=}'
      ) from type_error


def _pprint_config(
    printer: Any,
    config: SequenceLayerConfig,
    stream: Any,
    indent: int,
    allowance: int,
    context: dict[int, int],
    level: int,
) -> None:
  """Formats a config across multiple lines for `pprint`.

  Mirrors `pprint`'s built-in dataclass support, which only applies to
  dataclasses using the dataclass-generated `__repr__`. Relies on private
  `pprint` internals, so falls back to the single-line repr if they change.

  Args:
    printer: The pretty printer.
    config: The config to format.
    stream: The stream to write to.
    indent: The current indentation level.
    allowance: The number of characters to reserve after the config.
    context: Ids of the objects currently being formatted (for recursion
      detection).
    level: The current nesting depth.
  """
  name = _config_repr_name(type(config))
  items = [
      (field.name, _format_config_value(getattr(config, field.name)))
      for field in _config_repr_fields(config)
  ]
  # Format into a buffer so that a failure doesn't leave partial output.
  buffer = io.StringIO()
  try:
    buffer.write(f'{name}(')
    printer._format_namespace_items(  # pylint: disable=protected-access  # No public pprint extension API.
        items,
        buffer,
        indent + len(name) + 1,
        allowance,
        dict(context),  # Copied so that a failure can't corrupt it.
        level,
    )
    buffer.write(')')
  except Exception:  # pylint: disable=broad-exception-caught
    stream.write(repr(config))
  else:
    stream.write(buffer.getvalue())


def _register_pprint_config() -> None:
  """Registers `_pprint_config`, if `pprint`'s internals are as expected."""
  # `pprint` looks up formatters by `type(obj).__repr__`. Every config shares
  # `SequenceLayerConfig.__repr__` (see `SequenceLayerConfig.__init_subclass__`)
  # unless it defines its own, so a single entry covers all of them.
  pretty_printer: Any = pprint.PrettyPrinter
  # pylint: disable=protected-access  # No public pprint extension API.
  try:
    dispatch = pretty_printer._dispatch
    format_items = pretty_printer._format_namespace_items
  except AttributeError:
    return
  # pylint: enable=protected-access
  if isinstance(dispatch, dict) and callable(format_items):
    dispatch[SequenceLayerConfig.__repr__] = _pprint_config


_register_pprint_config()
