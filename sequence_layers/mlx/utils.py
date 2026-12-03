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
"""Public utility functions for MLX sequence layers."""

import fractions

from sequence_layers.mlx._src import types
from sequence_layers.specs import utils as spec

__all__ = (
    # go/keep-sorted start
    'CombinationMode',
    'get_input_latency',
    'get_output_latency',
    'get_output_ratio',
    'get_required_stepwise_delay',
    # go/keep-sorted end
)

CombinationMode = spec.CombinationMode


def get_input_latency(
    config: types.SequenceLayerConfig, accumulated_input_latency: int = 0
) -> int:
  """Returns the input latency of the provided SequenceLayerConfig."""
  layer = config.make()
  return layer.get_accumulated_input_latency(accumulated_input_latency)


def get_output_latency(
    config: types.SequenceLayerConfig, accumulated_output_latency: int = 0
) -> int:
  """Returns the output latency of the provided SequenceLayerConfig."""
  layer = config.make()
  return layer.get_accumulated_output_latency(accumulated_output_latency)


def get_output_ratio(config: types.SequenceLayerConfig) -> fractions.Fraction:
  """Returns the output ratio of the provided SequenceLayerConfig."""
  layer = config.make()
  return layer.output_ratio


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
  return spec.get_required_stepwise_delay(output_ratio, input_latency)
