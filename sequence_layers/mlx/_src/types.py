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
"""Basic sequence types and hierarchy for MLX."""


# Layer signatures use the generic `Sequence` defined below without type
# arguments (e.g. `x: Sequence`), matching the JAX backend.

import abc
import dataclasses
import fractions
import functools
import logging
import math
import types
from typing import (
    Any,
    Callable,
    Concatenate,
    Iterable,
    MutableMapping,
    Self,
    TypeVar,
    cast,
    overload,
    override,
)

from mlx import nn
import mlx.core as mx
import numpy as np
from sequence_layers.mlx import typing
from sequence_layers.specs._src import types as spec

# Type aliases.
MASK_DTYPE = mx.bool_

# Bounds for the type parameters below, matching the JAX TypeVars.
# A rank 2+ tensor of any type.
_ValuesArray = typing.Shaped[typing.ArrayT, 'B T *C']
# A boolean batched mask tensor. True indicates a given timepoint is valid, and
# False indicates it is invalid.
_MaskArray = typing.Bool[typing.ArrayT, 'B T']
# An integer batched lengths tensor.
_LengthsArray = typing.Int[typing.ArrayT, 'B']

# Same as `sequence_layers.jax`, for annotations like
# `sl.Sequence[..., sl.MaskT]`. Keep the bounds equal to the `Sequence` class
# parameters'.
ValuesT = TypeVar('ValuesT', bound=_ValuesArray)
MaskT = TypeVar('MaskT', bound=_MaskArray)

Shape = tuple[int, ...]
ShapeLike = list[int] | tuple[int, ...]
DType = mx.Dtype
State = typing.AnyPyTree
Constants = MutableMapping[str, typing.AnyPyTree]
Emits = typing.AnyPyTree

# Receptive field.
ReceptiveField = tuple[float | int, float | int] | None


def _to_tuple(x: complex | list[Any]) -> complex | tuple[Any, ...]:
  """Replaces lists in a pytree of complex with tuples."""
  if isinstance(x, list):
    return tuple(_to_tuple(i) for i in x)
  return x


@dataclasses.dataclass(frozen=True)
class HashableArray(spec.HashableArray):
  """Hashable multidimensional array of tuples."""

  data: complex | tuple[Any, ...]
  dtype: Any

  @classmethod
  @override
  def from_array(cls, x: Any) -> 'HashableArray':
    """Creates a HashableArray from a numpy-like array."""
    x = np.asarray(x)
    return cls(_to_tuple(x.tolist()), x.dtype)

  @override
  def to_array(self) -> np.ndarray:
    """Converts HashableArray back to a numpy array."""
    return np.asarray(self.data, dtype=self.dtype)


__all__ = (
    # go/keep-sorted start
    'ChannelSpec',
    'Constants',
    'DType',
    'Emits',
    'Emitting',
    'HashableArray',
    'Initializer',
    'MASK_DTYPE',
    'MaskT',
    'MaskedSequence',
    'PaddingMode',
    'PaddingModeString',
    'PreservesShape',
    'PreservesType',
    'ReceptiveField',
    'Sequence',
    'SequenceLayer',
    'SequenceLayerConfig',
    'Shape',
    'ShapeDType',
    'ShapeLike',
    'State',
    'Stateless',
    'StatelessEmitting',
    'StatelessPointwise',
    'StatelessPointwiseFunctor',
    'Steppable',
    'ValuesT',
    'asarray',
    'check_layer',
    'check_layer_with_emits',
    'check_step',
    'check_step_with_emits',
    # go/keep-sorted end
)


class ShapeDType:
  """Lightweight replacement for jax.ShapeDtypeStruct."""

  def __init__(self, shape: Shape, dtype: DType):
    self.shape = shape
    self.dtype = dtype

  @override
  def __repr__(self) -> str:
    return f'ShapeDType(shape={self.shape}, dtype={self.dtype})'

  @override
  def __eq__(self, other: object) -> bool:
    if not isinstance(other, ShapeDType):
      return NotImplemented
    return self.shape == other.shape and self.dtype == other.dtype

  def __hash__(self) -> int:
    return hash((self.shape, self.dtype))


ChannelSpec = ShapeDType

Initializer = spec.Initializer
PaddingMode = spec.PaddingMode
PaddingModeString = spec.PaddingModeString


@overload
def asarray[ArrayT: mx.array](x: ArrayT) -> ArrayT:
  ...


@overload
def asarray(x: Any) -> mx.array:
  ...


def asarray(x: Any) -> mx.array:
  """Converts input to an MLX array if it isn't already one.

  MLX has no `mx.asarray`; use this as the analog of `jnp.asarray`. Unlike
  `mx.array(x)`, it returns `x` itself, without copying, if `x` is already an
  `mx.array`.

  Args:
    x: An `mx.array` or anything `mx.array` accepts.

  Returns:
    `x` if it is an `mx.array`, else `mx.array(x)`.
  """
  return x if isinstance(x, mx.array) else mx.array(x)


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


def sequence_mask[LengthsT: _LengthsArray](
    lengths: LengthsT, maxlen: int
) -> mx.array:
  """Generates a boolean mask for sequences based on lengths."""
  return mx.arange(maxlen)[None, :] < asarray(lengths)[:, None]  # pylint: disable=unsubscriptable-object


class Sequence[ValuesT: _ValuesArray, MaskT: _MaskArray](
    spec.Sequence[ValuesT, MaskT]
):
  """A generic sequence container that preserves masking information."""

  values: ValuesT
  mask: MaskT

  def __init__(self, values: ValuesT, mask: MaskT):
    self.values = asarray(values)
    self.mask = asarray(mask)

  @property
  @override
  def shape(self) -> Shape:
    """Returns the shape of the sequence values."""
    return tuple(self.values.shape)

  @property
  @override
  def ndim(self) -> int:
    """Returns the rank of the sequence values."""
    return self.values.ndim

  @property
  @override
  def channel_shape(self) -> Shape:
    """Returns the channel shape (the shape without batch and time)."""
    return tuple(self.values.shape[2:])

  @property
  @override
  def channel_spec(self) -> ChannelSpec:
    """Returns a "spec" for this sequence (the channel shape and dtype)."""
    return ChannelSpec(self.channel_shape, self.dtype)

  @property
  @override
  def dtype(self) -> DType:
    """Returns the dtype of the sequence values."""
    return self.values.dtype

  @classmethod
  @override
  def from_lengths[LengthsT: _LengthsArray](
      cls,
      values: ValuesT,
      lengths: LengthsT,
      is_masked: bool = False,
  ) -> 'Sequence':
    """Constructs a sequence from values and per-batch element lengths."""
    values_arr = asarray(values)
    mask = sequence_mask(lengths, maxlen=values_arr.shape[1])
    return (
        MaskedSequence(values_arr, mask)
        if is_masked
        else Sequence(values_arr, mask)
    )

  @classmethod
  @override
  def from_values(cls, values: ValuesT) -> 'MaskedSequence':
    """Returns a MaskedSequence assuming every timestep is valid."""
    if values.ndim < 2:
      raise ValueError(f'Expected {values.ndim=} to be at least 2.')
    array_values = asarray(values)
    return MaskedSequence(
        array_values, mx.ones(array_values.shape[:2], dtype=mx.bool_)
    )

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
    seq_type = MaskedSequence if all_masked else Sequence
    return seq_type(
        mx.concatenate(values, axis=1),
        mx.concatenate(masks, axis=1),
    )

  @override
  def expanded_mask(self) -> mx.array:
    """Returns the Sequence mask expanded to match values rank."""
    return self.mask.reshape(self.mask.shape + (1,) * (self.values.ndim - 2))

  @override
  def apply_values[NewValuesT: _ValuesArray, **P](
      self,
      values_fn: Callable[Concatenate[ValuesT, P], NewValuesT],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, MaskT]':
    """Transforms values with values_fn, assuming result is unmasked."""
    return Sequence(values_fn(self.values, *args, **kwargs), self.mask)

  @override
  def apply_values_masked[NewValuesT: _ValuesArray, **P](
      self,
      values_fn: Callable[Concatenate[ValuesT, P], NewValuesT],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, MaskT]':
    """Transforms values with values_fn, preserving masked state."""
    return type(self)(values_fn(self.values, *args, **kwargs), self.mask)

  @override
  def apply[NewValuesT: _ValuesArray, NewMaskT: _MaskArray, **P](
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, P], tuple[NewValuesT, NewMaskT]
      ],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, NewMaskT]':
    """Transforms values/mask with apply_fn, assuming result is unmasked."""
    values, mask = apply_fn(self.values, self.mask, *args, **kwargs)
    return Sequence(values, mask)

  @override
  def apply_masked[NewValuesT: _ValuesArray, NewMaskT: _MaskArray, **P](
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, P], tuple[NewValuesT, NewMaskT]
      ],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, NewMaskT]':
    """Transforms values/mask with apply_fn, preserving masked state."""
    values, mask = apply_fn(self.values, self.mask, *args, **kwargs)
    return type(self)(values, mask)

  @override
  def astype(self, dtype: DType | None) -> Self:
    """Returns a copy with values cast to dtype."""
    if dtype is None:
      return self
    return type(self)(self.values.astype(dtype), self.mask)

  @override
  def lengths(self) -> mx.array:
    """Returns the number of valid timesteps per batch item."""
    return mx.sum(self.mask.astype(mx.int32), axis=1)

  @override
  def __getitem__(
      self,
      the_slice: slice | tuple[int | slice | None | types.EllipsisType, ...],
  ) -> Self:
    """Slices the Sequence values and mask."""
    if isinstance(the_slice, slice):
      the_slice = (the_slice,)
    if not all(isinstance(dim, slice) for dim in the_slice[:2]):
      raise ValueError(
          'Sequence[...] must only be used to slice, not index, batch and time '
          'dimensions. Got: %s'
          % repr(the_slice)
      )
    return type(self)(
        self.values.__getitem__(the_slice),
        self.mask.__getitem__(the_slice[:2]),
    )

  @override
  def pad_time(
      self,
      pad_left: int,
      pad_right: int,
      valid: bool,
      pad_value: complex | typing.Scalar | None = None,
  ) -> Self:
    """Pads this sequence with timesteps on the left and right."""
    if not pad_left and not pad_right:
      return self
    pad_val = 0.0 if pad_value is None else pad_value
    if isinstance(pad_val, np.generic):
      pad_val = pad_val.item()
    values_rank = self.values.ndim
    values = mx.pad(
        self.values,
        [(0, 0), (pad_left, pad_right)] + [(0, 0)] * (values_rank - 2),
        constant_values=mx.array(pad_val, dtype=self.values.dtype),
    )
    mask = mx.pad(
        self.mask,
        [(0, 0), (pad_left, pad_right)],
        constant_values=valid,
    )
    return_type: type[Sequence[Any, Any]] = type(self)
    if isinstance(self, MaskedSequence) and not valid and bool(pad_val != 0.0):
      return_type = Sequence
    return cast(Self, return_type(values, mask))

  @override
  def concatenate(self, other: 'Sequence') -> 'Sequence':
    """Concatenates with other on the time dimension."""
    values = mx.concatenate([self.values, other.values], axis=1)
    mask = mx.concatenate([self.mask, other.mask], axis=1)
    if type(self) is type(other):
      return type(self)(values, mask)
    return Sequence(values, mask)

  @override
  def mask_invalid(
      self, mask_value: complex | None = None
  ) -> 'Sequence[ValuesT, MaskT]':
    """Returns a sequence with invalid timesteps replaced."""
    raise NotImplementedError('Replaced below.')

  @override
  def unmask(self) -> 'Sequence[ValuesT, MaskT]':
    """Returns an unmasked version with unchanged values."""
    return self


class MaskedSequence[ValuesT: _ValuesArray, MaskT: _MaskArray](
    Sequence[ValuesT, MaskT], spec.MaskedSequence[ValuesT, MaskT]
):
  """Sequence whose invalid timesteps are masked to zero."""

  @override
  def apply_values_masked[NewValuesT: _ValuesArray, **P](
      self,
      values_fn: Callable[Concatenate[ValuesT, P], NewValuesT],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'MaskedSequence[NewValuesT, MaskT]':
    return type(self)(values_fn(self.values, *args, **kwargs), self.mask)

  @override
  def apply_masked[NewValuesT: _ValuesArray, NewMaskT: _MaskArray, **P](
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, P], tuple[NewValuesT, NewMaskT]
      ],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'MaskedSequence[NewValuesT, NewMaskT]':
    values, mask = apply_fn(self.values, self.mask, *args, **kwargs)
    return type(self)(values, mask)

  @override
  def mask_invalid(
      self, mask_value: complex | None = None
  ) -> Sequence[ValuesT, MaskT]:
    if mask_value is None:
      return self
    return mask_invalid(self, mask_value)

  @override
  def unmask(self) -> Sequence[ValuesT, MaskT]:
    return Sequence(self.values, self.mask)


def mask_invalid[V: _ValuesArray, M: _MaskArray](
    self: Sequence[V, M],
    mask_value: complex | None = None,
) -> Sequence[V, M]:
  """Returns a sequence with invalid timesteps replaced."""
  expanded_mask = self.expanded_mask()
  if mask_value is None:
    masked_values = mx.zeros_like(self.values)
    result_type: type[Sequence[V, M]] = MaskedSequence
  else:
    assert mask_value is not None  # Narrowed by the if branch above.
    masked_values = mx.full(
        self.values.shape,
        mask_value,
        self.values.dtype,
    )
    result_type: type[Sequence[V, M]] = Sequence
  masked_values = mx.where(expanded_mask, self.values, masked_values)
  return result_type(cast(V, masked_values), self.mask)


# Defined outside of Sequence so mask_invalid can return MaskedSequence.
Sequence.mask_invalid = mask_invalid


# ---------------------------------------------------------------------------
# Steppable ABC
# ---------------------------------------------------------------------------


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

  @property
  @override
  def block_size(self) -> int:
    return 1

  @property
  @override
  def output_ratio(self) -> fractions.Fraction:
    return fractions.Fraction(1)

  @property
  @override
  def supports_step(self) -> bool:
    return True

  @override
  def get_output_shape_for_sequence(
      self,
      x: Sequence,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    """Returns the output shape this layer produces for the provided Sequence."""
    return self.get_output_shape(x.channel_shape, constants=constants)

  @property
  @override
  def name(self) -> str | None:
    """Returns the name of the layer."""
    return self.config.name if hasattr(self, 'config') else None

  @property
  @override
  def input_latency(self) -> int:
    return 0

  @property
  @override
  def output_latency(self) -> int:
    return int(self.input_latency * self.output_ratio)

  @override
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    return math.ceil(input_latency / self.output_ratio) + self.input_latency

  @override
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    output_ratio = self.output_ratio
    if required_delay := -output_latency % (1 / output_ratio):
      path = (
          '/'.join(self.path)
          if hasattr(self, 'path')
          else self.__class__.__name__
      )
      raise ValueError(
          f'Input to {self.__class__.__name__}(path={path!r}) has a step-wise'
          f' incoming {output_latency=} which is not divisible'
          f" by the layer's {output_ratio=}. Insert a delay of"
          f' -output_latency % (1/output_ratio)={required_delay} before the'
          ' layer to compensate.'
      )
    return int(output_latency * output_ratio) + self.output_latency

  @property
  @override
  def receptive_field(self) -> ReceptiveField:
    """Returns the range of the receptive field of this layer."""
    rf_per_step = self.receptive_field_per_step
    validate_receptive_field_per_step(rf_per_step)
    rf_list = {s: rf for s, rf in rf_per_step.items() if rf is not None}
    if not rf_list:
      return None
    min_start: float | int = np.inf
    max_end: float | int = -np.inf
    for start, end in rf_list.values():
      min_start = min(min_start, start)
      max_end = max(max_end, end)
    return min_start, max_end

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, ReceptiveField]:
    """Returns the range of the receptive field of this layer per step."""
    raise NotImplementedError(
        f'receptive_field_per_step is not implemented by {type(self).__name__}'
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
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing. For example, for an attention layer this may
        contain the source sequence to attend to.

    Returns:
      y: The outputs corresponding to this layer with values shaped
        [b, t_o, ...] where `t_o == t_i * output_ratio`. t_o may have been
        truncated to only represent valid frames.
    """

  @override
  def layer_with_emits(
      self, x: Sequence, *, training: bool, constants: Constants | None = None
  ) -> tuple[Sequence, Emits]:
    """Process this layer layer-wise, producing emitted arrays.

    This is like `layer`, except it has an additional return value which is the
    "emitted" arrays for the layer. The emitted arrays are a structure of
    arrays whose values are arrays or `Sequence`s.

    Args:
      x: Input sequence with values shaped [b, t_i, ...].
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing. For example, for an attention layer this may
        contain the key/value sequence to attend to.

    Returns:
      y: The outputs corresponding to this layer with values shaped
        [b, t_o, ...] where `t_o == t_i * output_ratio`. t_o may have been
        truncated to only represent valid frames.
      emits: A nest of emitted arrays or Sequences.
    """
    return self.layer(x, training=training, constants=constants), ()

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
    """Process this layer step-wise.

    Args:
      x: Input sequence with values shaped [b, t_i, ...], where t_i is a
        multiple of block_size.
      state: A structure of state arrays matching get_initial_state. The
        previous state for this layer.
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing. For example, for an attention layer this may
        contain the key/value sequence to attend to.

    Returns:
      y: The outputs corresponding to this step with values shaped [b, t_o, ...]
        where `t_o == t_i * output_ratio`.
      state: A structure of state arrays matching get_initial_state. The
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
    """Process this layer step-wise, producing emitted arrays.

    This is like `step`, except it has an additional return value which is the
    "emitted" arrays for the step. The emitted arrays are a structure of
    arrays whose values are arrays or `Sequence`s.

    Args:
      x: Input sequence with values shaped [b, t_i, ...], where t_i is a
        multiple of block_size.
      state: A structure of state arrays matching get_initial_state. The
        previous state for this layer.
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing. For example, for an attention layer this may
        contain the key/value sequence to attend to.

    Returns:
      y: The outputs corresponding to this step with values shaped [b, t_o, ...]
        where `t_o == t_i * output_ratio`.
      state: A structure of state arrays matching get_initial_state. The
        new state for this layer.
      emits: A nest of emitted arrays or Sequences.
    """
    y, state = self.step(x, state, training=training, constants=constants)
    return y, state, ()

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
      training: Python bool. Whether we are in training mode.
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing. For example, for an attention layer this may
        contain the source sequence to attend to.

    Returns:
      An integer, shape, or structure of integer/shapes.
    """

  @abc.abstractmethod
  @override
  def get_output_shape(
      self,
      input_shape: ShapeLike,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    """Returns the output channel shape this layer produces for an input channel shape.

    Args:
      input_shape: A shape representing the channels dimension of the input
        sequence (i.e. not including the batch or time dimension).
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing. For example, for an attention layer this may
        contain the source sequence to attend to.

    Returns:
      A shape representing the output channels dimensions (i.e. not including
      the batch or time dimension).
    """

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self,
      input_dtype: DType,
      *,
      constants: Constants | None = None,
  ) -> DType:
    """Returns the layer's output dtype for the specified input dtype.

    Args:
      input_dtype: The dtype of the input features.
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing.

    Returns:
      The dtype of the output features.
    """

  @override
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
      constants: A dictionary of constant name to array or sl.Sequence. Values
        or sequences that are "constant" with respect to the SequenceLayer, but
        may affect its processing.

    Returns:
      The ChannelSpec of the output features.
    """
    shape = self.get_output_shape(input_spec.shape, constants=constants)
    dtype = self.get_output_dtype(input_spec.dtype, constants=constants)
    return ChannelSpec(shape, dtype)


# ---------------------------------------------------------------------------
# Check decorators
# ---------------------------------------------------------------------------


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
    layer: Steppable,
    x: Sequence,
    y: Sequence,
    expected_output_spec: ChannelSpec,
) -> None:
  """Checks the layer output matches expected_output_spec."""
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
        f'{layer.__class__.__name__} produced output'
        f' ({y.channel_spec}) for input ({x.channel_spec}),'
        ' whose shape does not match get_output_spec'
        f' ({expected_output_spec}).'
    )


def _check_output_ratio(layer: Steppable, x: Sequence, y: Sequence):
  """Checks that the output length of a layer matches the expected length."""
  expected_length = x.shape[1] * layer.output_ratio
  if y.shape[1] != expected_length:
    raise ValueError(
        f'{layer.__class__.__name__} produced output ({y.shape})'
        f' for input ({x.shape}), whose length does not equal'
        f' {expected_length} (output_ratio={layer.output_ratio}).'
    )


def _check_is_sequence(layer: Steppable, x: Any) -> None:
  """Checks that the layer input is a Sequence."""
  if not isinstance(x, Sequence):
    raise ValueError(
        f'{layer.__class__.__name__} expected a Sequence input, got'
        f' {type(x).__name__}.'
    )


def check_layer[F: Callable[..., Any]](layer_fn: F) -> F:
  """Validates layer inputs and outputs."""

  @functools.wraps(layer_fn)
  def wrapper(
      self: Steppable,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> Sequence:
    _check_is_sequence(self, x)
    expected_output_spec = self.get_output_spec(
        x.channel_spec, constants=constants
    )
    y = layer_fn(self, x, training=training, constants=constants)
    _check_output_spec(self, x, y, expected_output_spec)
    return y

  return cast(F, wrapper)


def check_layer_with_emits[F: Callable[..., Any]](layer_with_emits_fn: F) -> F:
  """Validates layer_with_emits inputs and outputs."""

  @functools.wraps(layer_with_emits_fn)
  def wrapper(
      self: Steppable,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, Emits]:
    _check_is_sequence(self, x)
    expected_output_spec = self.get_output_spec(
        x.channel_spec, constants=constants
    )
    y, emits = layer_with_emits_fn(
        self, x, training=training, constants=constants
    )
    _check_output_spec(self, x, y, expected_output_spec)
    return y, emits

  return cast(F, wrapper)


def check_step[F: Callable[..., Any]](step_fn: F) -> F:
  """Validates step inputs and outputs."""

  @functools.wraps(step_fn)
  def wrapper(
      self: Steppable,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State]:
    _check_is_sequence(self, x)
    _check_step_common(self, x)
    expected_output_spec = self.get_output_spec(
        x.channel_spec, constants=constants
    )
    y, state = step_fn(self, x, state, training=training, constants=constants)
    _check_output_spec(self, x, y, expected_output_spec)
    _check_output_ratio(self, x, y)
    return y, state

  return cast(F, wrapper)


def check_step_with_emits[F: Callable[..., Any]](step_with_emits_fn: F) -> F:
  """Validates step_with_emits inputs and outputs."""

  @functools.wraps(step_with_emits_fn)
  def wrapper(
      self: Steppable,
      x: Sequence,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, State, Emits]:
    _check_is_sequence(self, x)
    _check_step_common(self, x)
    expected_output_spec = self.get_output_spec(
        x.channel_spec, constants=constants
    )
    y, state, emits = step_with_emits_fn(
        self, x, state, training=training, constants=constants
    )
    _check_output_spec(self, x, y, expected_output_spec)
    _check_output_ratio(self, x, y)
    return y, state, emits

  return cast(F, wrapper)


# ---------------------------------------------------------------------------
# SequenceLayer — MLX base
# ---------------------------------------------------------------------------


class SequenceLayer(
    nn.Module,
    Steppable,
    spec.SequenceLayer[Sequence, Sequence, ChannelSpec],
    abc.ABC,
):
  """Base Module for Sequence Layers."""


class SequenceLayerConfig(spec.SequenceLayerConfig, abc.ABC):
  """Base class for SequenceLayer configuration objects."""

  def __post_init__(self) -> None:
    """Normalizes field values after the dataclass `__init__`.

    Converts mutable inputs to immutable ones, so e.g. `Serial.Config([a, b])`
    equals `Serial.Config((a, b))`. Subclasses can extend `__post_init__` to
    validate fields, calling `super().__post_init__()` first.

    Normalizations:
      - Lists become tuples.
    """
    if dataclasses.is_dataclass(self):
      for field in dataclasses.fields(self):
        value = getattr(self, field.name, None)
        if isinstance(value, list):
          # The dataclass is frozen, so assign through `object.__setattr__`.
          object.__setattr__(self, field.name, tuple(value))

  @abc.abstractmethod
  @override
  def make(self) -> SequenceLayer:
    """Builds a SequenceLayer from this config."""

  @override
  def copy(self, **kwargs) -> Self:
    """Returns a copy of the config with updated fields."""
    if not dataclasses.is_dataclass(self):
      raise TypeError(f'{type(self).__name__} is not a dataclass.')

    for field in dataclasses.fields(self):
      value = getattr(self, field.name)
      try:
        hash(value)
      except TypeError as e:
        raise TypeError(
            f'Field {field.name=} of {self=} with {value=} is not hashable.'
            ' All fields of SequenceLayerConfig must be immutable/hashable so'
            ' shallow copying the config is safe.'
        ) from e

    try:
      return cast(Self, dataclasses.replace(cast(Any, self), **kwargs))
    except TypeError as e:
      raise AttributeError(*e.args) from e


# ---------------------------------------------------------------------------
# Mixins
# ---------------------------------------------------------------------------


class PreservesType(spec.PreservesType):
  """A mix-in for layers that do not change the input dtype."""

  @override
  def get_output_dtype(
      self,
      input_dtype: DType,
      *,
      constants: Constants | None = None,
  ) -> DType:
    del constants
    return input_dtype


class PreservesShape(spec.PreservesShape):
  """A mix-in for layers that do not change the input shape."""

  @override
  def get_output_shape(
      self,
      input_shape: ShapeLike,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    del constants
    return tuple(input_shape)


# ---------------------------------------------------------------------------
# Stateless variants
# ---------------------------------------------------------------------------


class Stateless(
    SequenceLayer, spec.Stateless[Sequence, Sequence, ChannelSpec], abc.ABC
):
  """A SequenceLayer with no state over time required for step-wise processing.

  Sub-classes must also implement:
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

  @abc.abstractmethod
  @override
  def get_output_shape(
      self,
      input_shape: ShapeLike,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    ...

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self,
      input_dtype: DType,
      *,
      constants: Constants | None = None,
  ) -> DType:
    ...

  @abc.abstractmethod
  @override
  def layer(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> Sequence:
    ...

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
  def fn(self, values: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
    """Transforms each scalar in values independently."""

  @property
  @override
  def mask_required(self) -> bool:
    """Returns true if fn can change the sequence's masked state.

    If fn(0) -> 0, then mask_required() is False.
    """
    return True

  @override
  @check_layer
  def layer(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> Sequence:
    del training
    if self.mask_required:
      y = x.apply(self.fn)
    else:
      y = x.apply_masked(self.fn)
    # Ensure MaskedSequence -> Sequence conversion for apply.
    if isinstance(y, MaskedSequence) and self.mask_required:
      y = Sequence(y.values, y.mask)
    return cast(Sequence, y)


# ---------------------------------------------------------------------------
# Emitting variants
# ---------------------------------------------------------------------------


class Emitting(
    SequenceLayer,
    spec.Emitting[Sequence, Sequence, ChannelSpec],
    abc.ABC,
):
  """A SequenceLayer that emits auxiliary arrays.

  This is a convenience subclass that implements step and layer in terms of
  step_with_emits and layer_with_emits, so that implementors need only implement
  two of the four methods. For emits that are substantially expensive to compute
  subclasses can choose to implement all four and save computation in those that
  do not produce emits.
  """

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
    ...

  @abc.abstractmethod
  @override
  def get_output_shape(
      self,
      input_shape: ShapeLike,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    ...

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self,
      input_dtype: DType,
      *,
      constants: Constants | None = None,
  ) -> DType:
    ...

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
    ...

  @abc.abstractmethod
  @override
  def layer_with_emits(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, Emits]:
    ...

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


class StatelessEmitting(
    Emitting,
    spec.StatelessEmitting[Sequence, Sequence, ChannelSpec],
    abc.ABC,
):
  """A SequenceLayer with no state over time that emits auxiliary arrays.

  Sub-classes must implement:
  - layer_with_emits
  - get_output_shape
  - get_output_dtype
  """

  @property
  @override
  def receptive_field_per_step(self) -> dict[int, ReceptiveField]:
    return {0: (0, 0)}

  @abc.abstractmethod
  @override
  def get_output_shape(
      self,
      input_shape: ShapeLike,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    ...

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self,
      input_dtype: DType,
      *,
      constants: Constants | None = None,
  ) -> DType:
    ...

  @abc.abstractmethod
  @override
  def layer_with_emits(
      self,
      x: Sequence,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[Sequence, Emits]:
    ...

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
