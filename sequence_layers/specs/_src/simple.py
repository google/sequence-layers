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
"""Specification for the simple (generally stateless) layers module.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, Protocol, runtime_checkable

import numpy as np
from sequence_layers.specs._src import types as types_spec

# PEP 484: complex covers any Python scalar number.
_Broadcastable = complex | np.ndarray | types_spec.HashableArray

# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


class Identity[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Identity pass-through of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Identity."""

    name: str | None = None


# ---------------------------------------------------------------------------
# Activations (StatelessPointwiseFunctor)
# ---------------------------------------------------------------------------


class Relu[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A Relu layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Relu."""

    name: str | None = None


class Gelu[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A Gaussian Error Linear Unit (GELU) layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Gelu."""

    # If true, uses the tanh approximation of GELU; otherwise the exact form.
    approximate: bool = True
    name: str | None = None


class Abs[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Absolute value layer. Complex inputs produce real magnitudes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Abs."""

    name: str | None = None


class Exp[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """An exp layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Exp."""

    name: str | None = None


class Log[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A log layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Log."""

    name: str | None = None


class Swish[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A Swish (SiLU) layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Swish."""

    name: str | None = None


class Tanh[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A tanh layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Tanh."""

    name: str | None = None


class Sigmoid[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A sigmoid layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Sigmoid."""

    name: str | None = None


class LeakyRelu[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A Leaky Relu layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for LeakyRelu."""

    negative_slope: complex = 0.01
    name: str | None = None


class Elu[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """An elu activation layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Elu."""

    alpha: complex = 1.0
    name: str | None = None


class Softmax[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A softmax layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Softmax."""

    # The channel axis to normalize over. The batch and time axes are invalid.
    axis: int = -1
    name: str | None = None


class Softplus[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A softplus layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Softplus."""

    name: str | None = None


# ---------------------------------------------------------------------------
# Value manipulation
# ---------------------------------------------------------------------------


class Cast[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Cast input values to the specified type."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Cast."""

    dtype: types_spec.DType
    name: str | None = None


class Scale[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Scales the input by a provided constant or array."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Scale."""

    # The value to scale the input by, broadcastable to the input channel
    # shape. It is cast to the input dtype.
    scale: _Broadcastable
    name: str | None = None


class Add[SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Adds the provided constant or array to the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Add."""

    # The value to add to the input, broadcastable to the input channel shape.
    # It is cast to the input dtype.
    shift: _Broadcastable
    name: str | None = None


class MaskInvalid[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Masks the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for MaskInvalid."""

    name: str | None = None


# ---------------------------------------------------------------------------
# Gated units
# ---------------------------------------------------------------------------


class GatedUnit[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes a generalized Gated Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for GatedUnit."""

    feature_activation: Callable[[Any], Any] | None
    gate_activation: Callable[[Any], Any] | None
    name: str | None = None
    # If true, splits interleaved (feature, gate) pairs along the last axis
    # rather than contiguous halves.
    interleave: bool = False


class GatedLinearUnit[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes a Gated Linear Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for GatedLinearUnit."""

    name: str | None = None


class GatedTanhUnit[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes a Gated Tanh Unit, reducing the input channels by 2x."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for GatedTanhUnit."""

    name: str | None = None


# ---------------------------------------------------------------------------
# Shape manipulation
# ---------------------------------------------------------------------------


class Flatten[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Flattens the channel dimensions of the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Flatten."""

    name: str | None = None


class Reshape[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Reshapes the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Reshape."""

    # The new channel shape. Can't contain -1, and must have the same number of
    # elements as the input channel shape.
    output_shape: Sequence[int]
    name: str | None = None


class ExpandDims[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Inserts unit dimensions into the channel shape of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for ExpandDims."""

    # The axis or axes in the channel shape to expand dims on.
    # Negative axes index the output channel shape, as in np.expand_dims.
    # For example, axis (0, -2) maps [b, t, c, d] to [b, t, 1, c, 1, d].
    axis: int | Sequence[int]
    name: str | None = None


class Squeeze[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Squeezes unit channel dimensions of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Squeeze."""

    # The axis or axes to squeeze, indexing the full [batch, time, ...] shape
    # (so the first channel axis is 2). None squeezes all unit channel axes.
    axis: int | Sequence[int] | None = None
    name: str | None = None


class Transpose[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Transposes (i.e., permutes) the channels dimension of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Transpose."""

    # A permutation of range(2, ndim), indexing the full [batch, time, ...]
    # shape. None reverses the channel axes.
    axes: Sequence[int] | None = None
    name: str | None = None


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class OneHot[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes one-hot vector of the input."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for OneHot."""

    depth: int
    # The output dtype. Each backend defaults to its float32.
    compute_dtype: types_spec.DType = None
    name: str | None = None


class Embedding[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes embeddings of integer input codes."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Embedding."""

    # Dimensionality of the embedded values.
    dimension: int
    # The number of embeddings. Inputs are expected in [0, num_embeddings).
    num_embeddings: int
    # The dtype of the embeddings output by the layer. None uses param_dtype.
    compute_dtype: types_spec.DType | None = None
    # The dtype of the embedding table. Each backend defaults to its float32.
    param_dtype: types_spec.DType = None
    # Initializer for the [num_embeddings, dimension] embedding table, called
    # as init(key, shape, dtype). Each backend supplies its default.
    embedding_init: types_spec.Initializer | None = None
    name: str | None = None


# ---------------------------------------------------------------------------
# Regularization
# ---------------------------------------------------------------------------


class Dropout[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
    ArrayT: types_spec.Array,
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes dropout in training; the identity otherwise."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Dropout."""

    rate: float = 0.0
    # Dimensions along which the same dropout mask is shared.
    broadcast_dims: Sequence[int] = ()
    name: str | None = None

  @abc.abstractmethod
  def apply_dropout(
      self,
      x: ArrayT,
      training: bool,
      constants: types_spec.Constants | None = None,
  ) -> ArrayT:
    """Applies dropout to array x."""


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


class Downsample1D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.PreservesShape,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A 1D downsampling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Downsample1D."""

    rate: int
    name: str | None = None


class Upsample1D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.PreservesShape,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A 1D upsampling layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Upsample1D."""

    rate: int
    name: str | None = None


class Upsample2D[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A 2D upsampling layer for [batch, time, frequency, channels] inputs."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Upsample2D."""

    # The (time, frequency) upsampling rates. An int applies to both axes.
    rate: int | Sequence[int]
    name: str | None = None


# ---------------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------------


class CheckpointName[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwiseFunctor[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies a checkpoint name to the sequence values."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for CheckpointName."""

    checkpoint_name: str
    name: str | None = None


class Lambda[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """A SequenceLayer that wraps a stateless Python function.

  The receptive field of the function in the time dimension should be 1. The
  function may change the channel shape and dtype of the input.
  """

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Lambda."""

    # If sequence_input is True, maps a Sequence to a Sequence; otherwise maps
    # the values array to an array.
    fn: Callable[..., Any]
    sequence_input: bool = False
    # If true, the output of fn is assumed to have changed the masked status of
    # its inputs.
    mask_required: bool = True
    # The input spec get_output_shape / get_output_dtype take the missing dtype
    # / shape from.
    expected_input_spec: types_spec.ChannelSpec | None = None
    # Whether to validate that inputs match expected_input_spec when provided.
    validate_input_spec: bool = True
    name: str | None = None


class Logging[
    SequenceT: types_spec.Sequence, ShapeDTypeT: types_spec.ChannelSpec
](
    types_spec.PreservesType,
    types_spec.StatelessPointwise[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Logs the arguments to get_initial_state, step, and layer."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Logging."""

    prefix: str = ''
    # If true, logs array values; otherwise logs only their shapes and dtypes.
    dump_tensors: bool = False
    _: dataclasses.KW_ONLY
    layer_format_str: str = (
        '{prefix} layer():\n'
        '\tx={x}\n\ttraining={training}\n\tconstants={constants}'
    )
    get_initial_state_format_str: str = (
        '{prefix} get_initial_state():\n'
        '\tbatch_size={batch_size}\n\tinput_spec={input_spec}\n\t'
        'training={training}\n\tconstants={constants}'
    )
    step_format_str: str = (
        '{prefix} step():\n'
        '\tx={x}\n\tstate={state}\n'
        '\ttraining={training}\n\tconstants={constants}'
    )


# ---------------------------------------------------------------------------
# Specification for the simple layers in sequence_layers.<backend>.
# ---------------------------------------------------------------------------


# pylint: disable=invalid-name
# pylint: disable=missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for the simple layers in sequence_layers.<backend>."""

  @property
  def Identity(self) -> type[Identity[Any, Any]]:
    ...

  @property
  def Relu(self) -> type[Relu[Any, Any]]:
    ...

  @property
  def Gelu(self) -> type[Gelu[Any, Any]]:
    ...

  @property
  def Abs(self) -> type[Abs[Any, Any]]:
    ...

  @property
  def Exp(self) -> type[Exp[Any, Any]]:
    ...

  @property
  def Log(self) -> type[Log[Any, Any]]:
    ...

  @property
  def Swish(self) -> type[Swish[Any, Any]]:
    ...

  @property
  def Tanh(self) -> type[Tanh[Any, Any]]:
    ...

  @property
  def Sigmoid(self) -> type[Sigmoid[Any, Any]]:
    ...

  @property
  def LeakyRelu(self) -> type[LeakyRelu[Any, Any]]:
    ...

  @property
  def Elu(self) -> type[Elu[Any, Any]]:
    ...

  @property
  def Softmax(self) -> type[Softmax[Any, Any]]:
    ...

  @property
  def Softplus(self) -> type[Softplus[Any, Any]]:
    ...

  @property
  def Cast(self) -> type[Cast[Any, Any]]:
    ...

  @property
  def Scale(self) -> type[Scale[Any, Any]]:
    ...

  @property
  def Add(self) -> type[Add[Any, Any]]:
    ...

  @property
  def MaskInvalid(self) -> type[MaskInvalid[Any, Any]]:
    ...

  @property
  def GatedUnit(self) -> type[GatedUnit[Any, Any]]:
    ...

  @property
  def GatedLinearUnit(self) -> type[GatedLinearUnit[Any, Any]]:
    ...

  @property
  def GatedTanhUnit(self) -> type[GatedTanhUnit[Any, Any]]:
    ...

  @property
  def Flatten(self) -> type[Flatten[Any, Any]]:
    ...

  @property
  def Reshape(self) -> type[Reshape[Any, Any]]:
    ...

  @property
  def ExpandDims(self) -> type[ExpandDims[Any, Any]]:
    ...

  @property
  def Squeeze(self) -> type[Squeeze[Any, Any]]:
    ...

  @property
  def Transpose(self) -> type[Transpose[Any, Any]]:
    ...

  @property
  def OneHot(self) -> type[OneHot[Any, Any]]:
    ...

  @property
  def Embedding(self) -> type[Embedding[Any, Any]]:
    ...

  @property
  def Dropout(self) -> type[Dropout[Any, Any, Any]]:
    ...

  @property
  def Downsample1D(self) -> type[Downsample1D[Any, Any]]:
    ...

  @property
  def Upsample1D(self) -> type[Upsample1D[Any, Any]]:
    ...

  @property
  def Upsample2D(self) -> type[Upsample2D[Any, Any]]:
    ...

  @property
  def CheckpointName(self) -> type[CheckpointName[Any, Any]]:
    ...

  @property
  def Lambda(self) -> type[Lambda[Any, Any]]:
    ...

  @property
  def Logging(self) -> type[Logging[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
