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
"""Signatures for the types module.

See the corresponding _behaviors module for behaviors.

If you are adding a new class or method to be implemented per backend, make
sure to add it to the ModuleSpec protocol.
"""

import abc
from collections.abc import Sequence as TypingSequence
import dataclasses
import enum
import fractions
import types
from typing import (
    Any,
    Callable,
    Concatenate,
    Iterable,
    Literal,
    MutableMapping,
    Protocol,
    Self,
    override,
    runtime_checkable,
)

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike

Array = jt.Shaped[Any, '...']

# Type aliases for generic usage
Shape = tuple[int, ...]
ShapeLike = list[int] | tuple[int, ...]
DType = Any  # Can be numpy, jax, or mlx dtype
Sharding = Any  # JAX sharding spec
ReceptiveField = tuple[float | int, float | int] | None


@dataclasses.dataclass(frozen=True)
class HashableArray(abc.ABC):
  """Abstract base class for hashable multidimensional arrays."""

  data: complex | tuple[Any, ...]
  dtype: Any

  @classmethod
  @abc.abstractmethod
  def from_array(cls, x: np.ndarray) -> 'HashableArray':
    """Creates a HashableArray from a numpy array."""

  @abc.abstractmethod
  def to_array(self) -> Any:
    """Returns the array representation."""


class ChannelSpec(Protocol):
  """Protocol for channel specifications."""

  @property
  def shape(self) -> Shape:
    """The shape of the channel."""

  @property
  def dtype(self) -> Any:
    """The dtype of the channel."""

  def __init__(self, shape: Shape, dtype: Any):
    ...


ShapeDType = ChannelSpec

State = Any
Constants = MutableMapping[str, jt.PyTree[Array]]
Emits = jt.PyTree[Array]


@runtime_checkable
class Initializer(Protocol):
  """Protocol for initializer functions."""

  @abc.abstractmethod
  def __call__(
      self,
      key: Any,
      shape: TypingSequence[int],
      dtype: DType = ...,
  ) -> Array:
    """Returns an array of the given shape and dtype."""


class PaddingMode(enum.Enum):
  """Supported padding modes."""

  # In VALID padding mode, no padding is applied.
  #
  # Key properties:
  # * The physical length of an input array to a VALID padded function shrinks,
  #   dropping any timesteps whose inputs are computed from implicit edge
  #   padding.
  # * An output timestep is valid when all of its input timesteps are also
  #   valid.
  VALID = 'valid'

  # In SAME padding mode, the input sequence is padded such that the output
  # length is equal to the input length before applying striding.
  #
  # Key properties:
  # * The input length is equal to the output length, before applying striding.
  # * Padding of `effective_kernel_size - 1` is applied. Half is applied to the
  #   front and half to the back. If `effective_kernel_size` is even, the extra
  #   padding is added to the end.
  # * An output timestep is valid when its corresponding input timestep is
  #   valid.
  SAME = 'same'

  # In CAUSAL_VALID padding mode, the input sequence is padded such that the
  # output length is equal to the input length before applying striding. Padding
  # is applied such that the output timestep `to` can only depend on input
  # timesteps at or before `ti` where `ti * output_ratio = to`.
  #
  # Key properties:
  # * As in SAME padding, the input length is equal to the output length, before
  #   applying striding.
  # * Padding of `effective_kernel_size - 1` is applied to the front of the
  #   sequence.
  # * As in VALID padding, an output timestep is valid iff all of its input
  #   timesteps are also valid.
  CAUSAL_VALID = 'causal_valid'

  # In REVERSE_CAUSAL_VALID padding mode, the input sequence is padded such that
  # the output length is equal to the input length before applying striding.
  # Padding is applied such that the output timestep `to` can only depend on
  # input timesteps at or after `ti` where `ti * output_ratio = to`.
  #
  # Key properties:
  # * As in SAME padding, the input length is equal to the output length, before
  #   applying striding.
  # * Padding of `effective_kernel_size - 1` is applied to the back of the
  #   sequence.
  REVERSE_CAUSAL_VALID = 'reverse_causal_valid'

  # In CAUSAL padding mode, the input sequence is padded such that the output
  # length is equal to the input length before applying striding. Padding is
  # applied such that the output timestep `to` can only depend on input
  # timesteps at or before `ti` where `ti * output_ratio = to`.
  #
  # Key properties:
  # * As in SAME padding, the input length is equal to the output length, before
  #   applying striding.
  # * Padding of `effective_kernel_size - 1` is applied to the front of the
  #   sequence.
  # * As in SAME padding, an output timestep is valid when its corresponding
  #   input timestep is valid.
  CAUSAL = 'causal'

  # In REVERSE_CAUSAL padding mode, the input sequence is padded such that the
  # output length is equal to the input length before applying striding. Padding
  # is applied such that the output timestep `to` can only depend on input
  # timesteps at or after `ti` where `ti * output_ratio = to`.
  #
  # Key properties:
  # * As in SAME padding, the input length is equal to the output length, before
  #   applying striding.
  # * Padding of `effective_kernel_size - 1` is applied to the back of the
  #   sequence.
  # * As in SAME padding, an output timestep is valid when its corresponding
  #   input timestep is valid.
  REVERSE_CAUSAL = 'reverse_causal'

  # In SEMICAUSAL padding mode, the input sequence is padded such that the
  # output length is equal to the input length before applying striding. Padding
  # is applied such that the output timestep `to` can only depend on input
  # timesteps at or before `ti` where `ti * output_ratio = to`.
  #
  # Key properties:
  # * As in SAME padding, the input length is equal to the output length, before
  #   applying striding.
  # * Padding of `effective_kernel_size - stride` is applied to the front of the
  #   sequence, and padding of `stride - 1` timesteps is applied to the back of
  #   the sequence for a total of `effective_kernel_size - 1` timesteps of
  #   padding. If `effective_kernel_size` < `stride`, then padding of
  #   `effective_kernel_size - 1` is applied to the back of the sequence.
  # * As in SAME padding, an output timestep is valid when its corresponding
  #   input timestep is valid.
  SEMICAUSAL = 'semicausal'

  # In SEMICAUSAL_FULL padding mode, the input sequence is padded such that the
  # output of the corresponding overlap-add or transpose convolution is of the
  # same size as the input sequence and perfect reconstruction can be achieved.
  # The reconstructed signal is of the same length or of length rounded up to
  # cover the full input sequence.
  SEMICAUSAL_FULL = 'semicausal_full'


PaddingModeString = Literal[
    'valid',
    'same',
    'causal_valid',
    'reverse_causal_valid',
    'causal',
    'reverse_causal',
    'semicausal',
    'semicausal_full',
]


class Sequence[ValuesT: Array, MaskT: Array](metaclass=abc.ABCMeta):
  """A generic sequence container that preserves masking information.

  Note: This class can hold non-backend-specific arrays (like `np.ndarray`) to
  maintain consistency with JAX. Backend implementations should handle them
  gracefully, for example by converting to backend-native arrays just-in-time
  when backend-specific operations require it.
  """

  values: ValuesT
  mask: MaskT

  def __init__(self, values: ValuesT, mask: MaskT):
    raise NotImplementedError('Subclasses must implement __init__')

  @property
  @abc.abstractmethod
  def shape(self) -> Shape:
    """The shape of the sequence as (batch, time, ...channels)."""

  @property
  @abc.abstractmethod
  def ndim(self) -> int:
    """The number of dimensions of the sequence values."""

  @property
  @abc.abstractmethod
  def channel_shape(self) -> Shape:
    """The shape of the channels in the sequence."""

  @property
  @abc.abstractmethod
  def channel_spec(self) -> ChannelSpec:
    """The channel specification of the sequence."""

  @property
  @abc.abstractmethod
  def dtype(self) -> DType:
    """The dtype of the sequence values."""

  @classmethod
  @abc.abstractmethod
  def from_values(cls, values: ValuesT) -> Self:
    """Creates a Sequence from values with a default mask."""

  @classmethod
  @abc.abstractmethod
  def from_lengths[LengthsT: Array](
      cls,
      values: ValuesT,
      lengths: LengthsT,
      is_masked: bool = False,
  ) -> Self:
    """Creates a Sequence from values and lengths."""

  @classmethod
  @abc.abstractmethod
  def concatenate_sequences(cls, sequences: Iterable[Self]) -> Self:
    """Concatenates multiple sequences into one."""

  @abc.abstractmethod
  def expanded_mask(self) -> Any:
    """Returns the mask expanded to the shape of the values."""

  @abc.abstractmethod
  def apply_values[NewValuesT: Array, **P](
      self,
      values_fn: Callable[Concatenate[ValuesT, P], NewValuesT],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, MaskT]':
    """Applies a function to the sequence values."""

  @abc.abstractmethod
  def apply_values_masked[NewValuesT: Array, **P](
      self,
      values_fn: Callable[Concatenate[ValuesT, P], NewValuesT],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, MaskT]':
    """Applies a function to the sequence values, respecting the mask."""

  @abc.abstractmethod
  def apply[NewValuesT: Array, NewMaskT: Array, **P](
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, P], tuple[NewValuesT, NewMaskT]
      ],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, NewMaskT]':
    """Applies a function to both values and mask."""

  @abc.abstractmethod
  def apply_masked[NewValuesT: Array, NewMaskT: Array, **P](
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, P], tuple[NewValuesT, NewMaskT]
      ],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'Sequence[NewValuesT, NewMaskT]':
    """Applies a function to values and mask, respecting the mask."""

  @abc.abstractmethod
  def astype(self, dtype: DType | None) -> Self:
    """Returns a copy of the sequence with a new dtype."""

  @abc.abstractmethod
  def lengths(self) -> Any:
    """Returns the lengths of the sequences in the batch."""

  @abc.abstractmethod
  def __getitem__(
      self,
      the_slice: slice | tuple[int | slice | None | types.EllipsisType, ...],
  ) -> Self:
    ...

  @abc.abstractmethod
  def pad_time(
      self,
      pad_left: int,
      pad_right: int,
      valid: bool,
      pad_value: Any | None = None,
  ) -> Self:
    """Pads the sequence along the time dimension."""

  @abc.abstractmethod
  def concatenate(self, other: Self) -> Self:
    """Concatenates another sequence to this one."""

  @abc.abstractmethod
  def mask_invalid(
      self, mask_value: Any | None = None
  ) -> 'Sequence[ValuesT, MaskT]':
    """Returns a MaskedSequence with invalid timesteps zeroed."""

  @abc.abstractmethod
  def unmask(self) -> 'Sequence[ValuesT, MaskT]':
    """Returns a Sequence with no masking applied."""


class MaskedSequence[ValuesT: Array, MaskT: Array](Sequence[ValuesT, MaskT]):
  """A sequence whose invalid timesteps are masked to zero."""

  @abc.abstractmethod
  @override
  def apply_values_masked[NewValuesT: Array, **P](
      self,
      values_fn: Callable[Concatenate[ValuesT, P], NewValuesT],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'MaskedSequence[NewValuesT, MaskT]':
    ...

  @abc.abstractmethod
  @override
  def apply_masked[NewValuesT: Array, NewMaskT: Array, **P](
      self,
      apply_fn: Callable[
          Concatenate[ValuesT, MaskT, P], tuple[NewValuesT, NewMaskT]
      ],
      *args: P.args,
      **kwargs: P.kwargs,
  ) -> 'MaskedSequence[NewValuesT, NewMaskT]':
    ...


class SequenceLayerConfig(metaclass=abc.ABCMeta):
  """Configuration for a SequenceLayer.

  Concrete configs are `@dataclasses.dataclass(frozen=True)` classes (enforced
  by `test_utils.ModuleSpecTest`); `copy` relies on this.
  """

  def make(self) -> Any:
    """Creates the sequence layer."""
    raise NotImplementedError('Subclasses must implement make().')

  def copy(self, **kwargs: Any) -> Any:
    """Returns a copy of the config with the given fields replaced.

    Args:
      **kwargs: Fields and their replacement values.

    Raises:
      AttributeError: A kwarg is not a field of the config.
      TypeError: The config is not a dataclass, or contains unhashable fields.
    """
    raise NotImplementedError('Subclasses must implement copy().')


class Steppable[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](metaclass=abc.ABCMeta):
  """A sequence processing layer that can be executed layerwise or stepwise.

  The backend must implement:
  - layer_with_emits
  - step_with_emits
  """

  @property
  @abc.abstractmethod
  def name(self) -> str | None:
    """The name of this layer."""

  @property
  @abc.abstractmethod
  def block_size(self) -> int:
    """The block size this layer processes at once."""

  @property
  @abc.abstractmethod
  def output_ratio(self) -> fractions.Fraction:
    """The ratio of output timesteps to input timesteps."""

  @property
  @abc.abstractmethod
  def supports_step(self) -> bool:
    """Returns True if the layer supports stepwise processing."""

  @property
  @abc.abstractmethod
  def input_latency(self) -> int:
    """The number of future timesteps required for the current output."""

  @property
  @abc.abstractmethod
  def output_latency(self) -> int:
    """The number of timesteps the output is delayed."""

  @abc.abstractmethod
  def get_accumulated_input_latency(self, input_latency: int) -> int:
    """Calculates the total input latency including previous layers."""

  @abc.abstractmethod
  def get_accumulated_output_latency(self, output_latency: int) -> int:
    """Calculates the total output latency including previous layers."""

  @abc.abstractmethod
  def layer(
      self, x: InputT, *, training: bool, constants: Constants | None = None
  ) -> OutputT:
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

  @abc.abstractmethod
  def layer_with_emits(
      self,
      x: InputT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, Emits]:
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

  @abc.abstractmethod
  def step(
      self,
      x: InputT,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, State]:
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

  @abc.abstractmethod
  def step_with_emits(
      self,
      x: InputT,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, State, Emits]:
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

  @abc.abstractmethod
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ChannelSpecT,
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
  def get_output_shape_for_sequence(
      self,
      x: InputT,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    """Returns the output shape this layer produces for the provided Sequence."""

  @abc.abstractmethod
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

  @abc.abstractmethod
  def get_output_spec(
      self,
      input_spec: ChannelSpecT,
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

  @property
  @abc.abstractmethod
  def receptive_field(self) -> ReceptiveField:
    """Returns the range of the receptive field of this layer.

    A `(start, end)` tuple indicating the input time step range
    `[ti + start, ti + end]` that affects the output step `to`, where `ti` is
    the first step of the input block corresponding to `to`, i.e.,
    `ti = to // output_ratio`.

    For cases where the receptive field varies across steps, this returns the
    union (min/max) of the per-step receptive fields. For example, with 2x
    downsampling and 2x upsampling the receptive field is `(0, 1)` at even
    steps and `(-1, 0)` at odd steps; this property would return `(-1, 1)`.

    Returns:
      A `(start, end)` tuple, or `None`. Infinite receptive field is
      represented with `+/-inf` (e.g. RNNs have `(-inf, 0)`). `None`
      indicates no receptive field (e.g. `Conv1DTranspose` with
      `kernel_size=1, stride=2` produces `None` for every other step).
    """

  @property
  @abc.abstractmethod
  def receptive_field_per_step(self) -> dict[int, ReceptiveField]:
    """Returns the range of the receptive field of this layer per step.

    Keys are contiguous output steps starting from `0`. When the receptive
    field does not vary across steps, returns `{0: (start, end)}`.
    """


class SequenceLayer[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](Steppable[InputT, OutputT, ChannelSpecT], metaclass=abc.ABCMeta):
  """Base class for Sequence Layers."""


# ---------------------------------------------------------------------------
# Mixins
# ---------------------------------------------------------------------------


class PreservesType:
  """A mix-in for layers that do not change the input dtype."""

  @abc.abstractmethod
  def get_output_dtype(
      self,
      input_dtype: DType,
      *,
      constants: Constants | None = None,
  ) -> DType:
    """Returns the output dtype, which is the same as the input dtype."""


class PreservesShape:
  """A mix-in for layers that do not change the input channel shape."""

  @abc.abstractmethod
  def get_output_shape(
      self,
      input_shape: ShapeLike,
      *,
      constants: Constants | None = None,
  ) -> Shape:
    """Returns the output shape, which is the same as the input shape."""


# ---------------------------------------------------------------------------
# Stateless variants
# ---------------------------------------------------------------------------


class Stateless[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](SequenceLayer[InputT, OutputT, ChannelSpecT]):
  """A layer with no state over time required for step-wise processing.

  The backend must implement:
  - get_initial_state
  - step
  Further sub-classes must only implement:
  - layer
  - get_output_shape
  - get_output_dtype
  """

  @abc.abstractmethod
  @override
  def get_output_shape(
      self, input_shape: ShapeLike, *, constants: Constants | None = None
  ) -> Shape:
    ...

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self, input_dtype: DType, *, constants: Constants | None = None
  ) -> DType:
    ...

  @abc.abstractmethod
  @override
  def layer(
      self,
      x: InputT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> OutputT:
    ...

  @abc.abstractmethod
  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ChannelSpecT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> State:
    ...

  @abc.abstractmethod
  @override
  def step(
      self,
      x: InputT,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, State]:
    ...


class StatelessPointwise[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](
    PreservesShape,
    Stateless[InputT, OutputT, ChannelSpecT],
    metaclass=abc.ABCMeta,
):
  """Stateless layer that operates pointwise (preserves shape)."""


class StatelessPointwiseFunctor[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](StatelessPointwise[InputT, OutputT, ChannelSpecT]):
  """Stateless pointwise layer defined by a fn(values, mask).

  The backend must implement:
  - layer
  Further sub-classes must only implement:
  - fn
  - mask_required
  """

  @abc.abstractmethod
  def fn(self, values: Any, mask: Any) -> tuple[Any, Any]:
    """Transforms each scalar in values independently."""

  @property
  @abc.abstractmethod
  def mask_required(self) -> bool:
    """Returns true if fn can change the sequence's masked state.

    If fn(0) -> 0, then mask_required() is False.
    """

  @abc.abstractmethod
  @override
  def layer(
      self,
      x: InputT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> OutputT:
    ...


# ---------------------------------------------------------------------------
# Emitting variants
# ---------------------------------------------------------------------------


class Emitting[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](SequenceLayer[InputT, OutputT, ChannelSpecT]):
  """A Steppable layer that emits auxiliary arrays.

  This is a convenience subclass that implements step and layer in terms of
  step_with_emits and layer_with_emits.

  The backend must implement:
  - step
  - layer
  Further sub-classes must only implement:
  - step_with_emits
  - layer_with_emits
  """

  @abc.abstractmethod
  @override
  def step(
      self,
      x: InputT,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, State]:
    ...

  @abc.abstractmethod
  @override
  def layer(
      self,
      x: InputT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> OutputT:
    ...

  @abc.abstractmethod
  @override
  def step_with_emits(
      self,
      x: InputT,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, State, Emits]:
    ...

  @abc.abstractmethod
  @override
  def layer_with_emits(
      self,
      x: InputT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, Emits]:
    ...


class StatelessEmitting[
    InputT: Sequence,
    OutputT: Sequence,
    ChannelSpecT: ChannelSpec,
](Emitting[InputT, OutputT, ChannelSpecT]):
  """A Steppable layer with no state over time that emits auxiliary arrays.

  The backend must implement:
  - get_initial_state
  - step_with_emits
  Further sub-classes must only implement:
  - layer_with_emits
  - get_output_shape
  - get_output_dtype
  """

  @abc.abstractmethod
  @override
  def get_initial_state(
      self,
      batch_size: int,
      input_spec: ChannelSpecT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> State:
    ...

  @abc.abstractmethod
  @override
  def step_with_emits(
      self,
      x: InputT,
      state: State,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, State, Emits]:
    ...

  @abc.abstractmethod
  @override
  def get_output_shape(
      self, input_shape: ShapeLike, *, constants: Constants | None = None
  ) -> Shape:
    ...

  @abc.abstractmethod
  @override
  def get_output_dtype(
      self, input_dtype: DType, *, constants: Constants | None = None
  ) -> DType:
    ...

  @abc.abstractmethod
  @override
  def layer_with_emits(
      self,
      x: InputT,
      *,
      training: bool,
      constants: Constants | None = None,
  ) -> tuple[OutputT, Emits]:
    ...


# pylint: disable=invalid-name
# pylint: disable=missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for sequence_layers.<backend>.types."""

  @property
  def ShapeDType(self) -> type[ChannelSpec]:
    ...

  @property
  def ChannelSpec(self) -> type[ChannelSpec]:
    ...

  @property
  def HashableArray(self) -> type[HashableArray]:
    ...

  @property
  def Sequence(self) -> type[Sequence[Any, Any]]:
    ...

  @property
  def MaskedSequence(self) -> type[MaskedSequence[Any, Any]]:
    ...

  @property
  def SequenceLayer(self) -> type[SequenceLayer[Any, Any, Any]]:
    ...

  @property
  def SequenceLayerConfig(self) -> type[SequenceLayerConfig]:
    ...

  @property
  def Steppable(self) -> type[Steppable[Any, Any, Any]]:
    ...

  @property
  def PreservesShape(self) -> type[PreservesShape]:
    ...

  @property
  def Stateless(self) -> type[Stateless[Any, Any, Any]]:
    ...

  @property
  def StatelessPointwise(self) -> type[StatelessPointwise[Any, Any, Any]]:
    ...

  @property
  def StatelessPointwiseFunctor(
      self,
  ) -> type[StatelessPointwiseFunctor[Any, Any, Any]]:
    ...

  @property
  def PreservesType(self) -> type[PreservesType]:
    ...

  @property
  def Emitting(self) -> type[Emitting[Any, Any, Any]]:
    ...

  @property
  def StatelessEmitting(self) -> type[StatelessEmitting[Any, Any, Any]]:
    ...

  @property
  def ReceptiveField(self) -> Any:
    ...

  # Initializer is a Protocol class; use Any because type[Proto] requires a
  # concrete class (PEP 544).
  @property
  def Initializer(self) -> Any:
    ...

  @property
  def PaddingMode(self) -> type[PaddingMode]:
    ...


__all__ = [
    *(
        name
        for name, attr in ModuleSpec.__dict__.items()
        if isinstance(attr, property)
    ),
    'ModuleSpec',
]
