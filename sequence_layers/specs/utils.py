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
"""Specification for `sequence_layers.<backend>.utils`."""

import abc
import enum
import fractions
from typing import Any, Protocol, runtime_checkable


@enum.unique
class CombinationMode(enum.Enum):
  """The type of combination to perform across parallel sequence branches."""

  # Broadcasts inputs together and stacks them on the first channel axis:
  #
  # Examples:
  # x=() y=() -> (2)
  # x=() y=(2) -> (2, 2)
  # x=(3) y=(3) -> (2, 3)
  # x=(5) y=(3, 5) -> (2, 3, 5)
  STACK = 1

  # Broadcasts inputs together and concatenates them on the final channel axis:
  #
  # Examples:
  # x=() y=() -> (2)
  # x=() y=(2) -> (3)
  # x=(3) y=(3) -> (6)
  # x=(5) y=(3, 5) -> (3, 10)
  CONCAT = 2
  # Broadcasts inputs together and adds them.
  #
  # Examples:
  # x=() y=() -> ()
  # x=() y=(2) -> (2)
  # x=(3) y=(3) -> (3)
  # x=(5) y=(3, 5) -> (3, 5)
  ADD = 3
  # Broadcasts inputs together and averages them.
  #
  # Examples:
  # x=() y=() -> ()
  # x=() y=(2) -> (2)
  # x=(3) y=(3) -> (3)
  # x=(5) y=(3, 5) -> (3, 5)
  MEAN = 4
  # Broadcasts inputs together and multiplies them.
  #
  # Examples:
  # x=() y=() -> ()
  # x=() y=(2) -> (2)
  # x=(3) y=(3) -> (3)
  # x=(5) y=(3, 5) -> (3, 5)
  PRODUCT = 5


def get_required_stepwise_delay(
    output_ratio: fractions.Fraction, input_latency: int
) -> int:
  """Returns the delay that aligns input latency to the downsampling factor.

  When combining upsampling and downsampling layers with latency, layer/step
  equivalence requires inserting delays. This function returns the correct
  amount of step-wise delay to insert.

  Args:
    output_ratio: The output ratio of the layer.
    input_latency: The accumulated input latency of layers preceding the layer.

  Returns:
    The smallest non-negative delay such that `input_latency + delay` is a
    multiple of the downsampling factor `1 / output_ratio`. This is always 0
    when `output_ratio` is an integer (upsampling or no resampling).

  Raises:
    ValueError: If `output_ratio` is not positive.
    NotImplementedError: If `output_ratio` is neither an integer nor the
      reciprocal of an integer.
  """
  if output_ratio <= 0:
    raise ValueError(
        f'get_required_stepwise_delay expects positive {output_ratio=}'
    )
  if 1 not in output_ratio.as_integer_ratio():
    raise NotImplementedError(
        'get_required_stepwise_delay expects integer upsampling or'
        f' downsampling, got {output_ratio=}'
    )
  return int(-input_latency % (1 / output_ratio))


# pylint: disable=invalid-name,missing-function-docstring
@runtime_checkable
class ModuleSpec(Protocol):
  """Specification for `sequence_layers.<backend>.utils`."""

  @property
  def CombinationMode(self) -> type[CombinationMode]:
    ...

  @abc.abstractmethod
  def get_input_latency(
      self, config: Any, accumulated_input_latency: int = 0
  ) -> int:
    ...

  @abc.abstractmethod
  def get_output_latency(
      self, config: Any, accumulated_output_latency: int = 0
  ) -> int:
    ...

  @abc.abstractmethod
  def get_output_ratio(self, config: Any) -> fractions.Fraction:
    ...

  @abc.abstractmethod
  def get_required_stepwise_delay(
      self, output_ratio: fractions.Fraction, input_latency: int
  ) -> int:
    ...


__all__ = [
    'CombinationMode',
    'ModuleSpec',
    'get_required_stepwise_delay',
]
