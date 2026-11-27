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
"""Specifications for digital signal processing (DSP) sequence layers.

See the corresponding _behaviors module for behaviors.
"""

import abc
from collections.abc import Callable
import dataclasses
from typing import Any, Literal, Protocol, runtime_checkable

from sequence_layers.specs._src import types as types_spec

FFTPaddingString = Literal['center', 'right']


class Delay[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesShape,
    types_spec.PreservesType,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Delays its input sequence by `length` invalid timesteps."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Delay."""

    length: int
    # If true, delays both layer() and step(); if false, delays only step().
    delay_layer_output: bool = True
    name: str | None = None


class Lookahead[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesShape,
    types_spec.PreservesType,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Drops the first `length` timesteps from its input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Lookahead."""

    length: int
    # If true, layer() right-pads with invalid steps to preserve time length.
    preserve_length_in_layer: bool = False
    name: str | None = None


class Window[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesShape,
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies a window function along a channel axis."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Window."""

    axis: int
    # Window callable, or None for no window; backends default to hann_window.
    window_fn: Callable[..., Any] | None = None
    name: str | None = None


class Frame[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Produces a sequence of overlapping frames of the input sequence."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for Frame."""

    frame_length: int
    frame_step: int
    # Time padding mode, or an explicit (left, right) pair summing to
    # frame_length - 1.
    padding: tuple[int, int] | types_spec.PaddingModeString = (
        'reverse_causal_valid'
    )
    # If true, explicit tuple padding initializes streaming state with
    # mask=False (like causal/same) instead of mask=True.
    explicit_padding_is_same_like: bool = False
    name: str | None = None


class OverlapAdd[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Overlap-adds framed windows of `[b, t, frame_length, ...]`."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for OverlapAdd."""

    frame_length: int
    frame_step: int
    # Time padding mode ('valid', 'causal', or 'semicausal_full').
    padding: types_spec.PaddingModeString = 'valid'
    name: str | None = None


class FFT[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies an FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for FFT."""

    # Transform size; None uses the input size along axis.
    fft_length: int | None = None
    axis: int = -1
    # How inputs are padded or trimmed to fft_length ('right' or 'center').
    padding: FFTPaddingString = 'right'
    name: str | None = None


class IFFT[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies an inverse FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for IFFT."""

    fft_length: int | None = None
    # Output length along axis after padding or trimming; None keeps input size.
    frame_length: int | None = None
    axis: int = -1
    # How outputs are padded or trimmed to frame_length ('right' or 'center').
    padding: FFTPaddingString = 'right'
    name: str | None = None


class RFFT[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies a real FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for RFFT."""

    # Transform size; None uses the input size along axis.
    fft_length: int | None = None
    axis: int = -1
    # How inputs are padded or trimmed to fft_length ('right' or 'center').
    padding: FFTPaddingString = 'right'
    name: str | None = None


class IRFFT[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Applies an inverse real FFT along a channel dimension."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for IRFFT."""

    # Real transform size; None uses 2 * (input_size - 1) along axis.
    fft_length: int | None = None
    # Output length along axis after padding or trimming; None uses fft_length.
    frame_length: int | None = None
    axis: int = -1
    # How outputs are padded or trimmed to frame_length ('right' or 'center').
    padding: FFTPaddingString = 'right'
    name: str | None = None


class STFT[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes the Short-Time Fourier Transform of input signals."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for STFT."""

    frame_length: int
    frame_step: int
    fft_length: int
    # Window callable, or None for no window; backends default to hann_window.
    window_fn: Callable[..., Any] | None = None
    time_padding: types_spec.PaddingModeString = 'reverse_causal_valid'
    # How frames are padded or trimmed to fft_length ('right' or 'center').
    fft_padding: FFTPaddingString = 'right'
    # If true, outputs real magnitudes instead of complex spectra.
    output_magnitude: bool = False
    name: str | None = None


class InverseSTFT[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.SequenceLayer[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Computes the inverse Short-Time Fourier Transform of input signals."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for InverseSTFT."""

    frame_length: int
    frame_step: int
    fft_length: int
    # Synthesis window callable, or None; backends default to hann_window.
    window_fn: Callable[..., Any] | None = None
    # Overlap-add padding mode ('causal', 'valid', or 'semicausal_full').
    time_padding: types_spec.PaddingModeString = 'causal'
    # How IRFFT outputs are padded or trimmed to frame_length ('right' or
    # 'center').
    fft_padding: FFTPaddingString = 'right'
    name: str | None = None


class LinearToMelSpectrogram[
    SequenceT: types_spec.Sequence,
    ShapeDTypeT: types_spec.ChannelSpec,
](
    types_spec.PreservesType,
    types_spec.Stateless[SequenceT, SequenceT, ShapeDTypeT],
    metaclass=abc.ABCMeta,
):
  """Converts a linear-scale magnitude spectrogram to mel scale."""

  @dataclasses.dataclass(frozen=True)
  class Config(types_spec.SequenceLayerConfig):
    """Configuration for LinearToMelSpectrogram."""

    num_mel_bins: int
    sample_rate: float
    lower_edge_hertz: float
    upper_edge_hertz: float
    name: str | None = None


@runtime_checkable
class ModuleSpec(Protocol):
  """Protocol for DSP symbols on a `sequence_layers.<backend>` module."""

  # pylint: disable=invalid-name,missing-function-docstring

  @property
  def Delay(self) -> type[Delay[Any, Any]]:
    ...

  @property
  def FFT(self) -> type[FFT[Any, Any]]:
    ...

  @property
  def Frame(self) -> type[Frame[Any, Any]]:
    ...

  @property
  def IFFT(self) -> type[IFFT[Any, Any]]:
    ...

  @property
  def IRFFT(self) -> type[IRFFT[Any, Any]]:
    ...

  @property
  def InverseSTFT(self) -> type[InverseSTFT[Any, Any]]:
    ...

  @property
  def LinearToMelSpectrogram(self) -> type[LinearToMelSpectrogram[Any, Any]]:
    ...

  @property
  def Lookahead(self) -> type[Lookahead[Any, Any]]:
    ...

  @property
  def OverlapAdd(self) -> type[OverlapAdd[Any, Any]]:
    ...

  @property
  def RFFT(self) -> type[RFFT[Any, Any]]:
    ...

  @property
  def STFT(self) -> type[STFT[Any, Any]]:
    ...

  @property
  def Window(self) -> type[Window[Any, Any]]:
    ...


__all__ = [
    name
    for name, attr in ModuleSpec.__dict__.items()
    if isinstance(attr, property)
] + ['ModuleSpec']
