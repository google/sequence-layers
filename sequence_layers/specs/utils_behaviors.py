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
"""Shared behavior tests for `sequence_layers.<backend>.utils`."""

# pylint: disable=abstract-method

import fractions
from typing import Any, override

from absl.testing import parameterized
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs import utils as spec


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Tests that `<backend>.utils` implements `specs.utils.ModuleSpec`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl.utils: spec.ModuleSpec}


class UtilsTest(test_utils_spec.SequenceLayerTest):
  """Shared behavior tests for `sequence_layers.<backend>.utils`."""

  def test_combination_mode_identity_and_members(self):
    mode_cls = self.sl.utils.CombinationMode
    self.assertIs(mode_cls, spec.CombinationMode)
    self.assertIs(self.sl.CombinationMode, spec.CombinationMode)
    self.assertEqual(
        [(m.name, m.value) for m in mode_cls],
        [
            ('STACK', 1),
            ('CONCAT', 2),
            ('ADD', 3),
            ('MEAN', 4),
            ('PRODUCT', 5),
        ],
    )

  @parameterized.named_parameters(
      # Hand-derived from int(-input_latency % (1 / output_ratio)):
      ('downsample_4_lat_0', fractions.Fraction(1, 4), 0, 0),
      ('downsample_4_lat_3', fractions.Fraction(1, 4), 3, 1),
      ('downsample_4_lat_4', fractions.Fraction(1, 4), 4, 0),
      ('downsample_4_lat_5', fractions.Fraction(1, 4), 5, 3),
      ('downsample_2_lat_3', fractions.Fraction(1, 2), 3, 1),
      ('upsample_2_lat_3', fractions.Fraction(2, 1), 3, 0),
      ('upsample_4_lat_7', fractions.Fraction(4, 1), 7, 0),
  )
  def test_get_required_stepwise_delay_literals(
      self,
      output_ratio: fractions.Fraction,
      input_latency: int,
      expected_delay: int,
  ):
    actual = self.sl.utils.get_required_stepwise_delay(
        output_ratio, input_latency
    )
    self.assertEqual(actual, expected_delay)

  @parameterized.named_parameters(
      ('rational_2_3', fractions.Fraction(2, 3)),
      ('rational_3_2', fractions.Fraction(3, 2)),
  )
  def test_get_required_stepwise_delay_rejects_non_integer_ratios(
      self, output_ratio: fractions.Fraction
  ):
    with self.assertRaisesRegex(
        NotImplementedError, 'integer upsampling or downsampling'
    ):
      self.sl.utils.get_required_stepwise_delay(output_ratio, 3)

  @parameterized.named_parameters(
      ('zero', fractions.Fraction(0, 1)),
      ('negative_integer', fractions.Fraction(-2, 1)),
      ('negative_reciprocal', fractions.Fraction(-1, 2)),
  )
  def test_get_required_stepwise_delay_rejects_non_positive_ratios(
      self, output_ratio: fractions.Fraction
  ):
    with self.assertRaisesRegex(ValueError, 'expects positive'):
      self.sl.utils.get_required_stepwise_delay(output_ratio, 3)

  def test_get_input_latency_literals_and_validation(self):
    utils = self.sl.utils
    scale_config = self.sl.Scale.Config(scale=0.5)
    self.assertEqual(utils.get_input_latency(scale_config), 0)
    self.assertEqual(utils.get_input_latency(scale_config, 4), 4)

    # Conv1D(kernel_size=3, strides=2, 'reverse_causal_valid') has
    # output_ratio=1/2 and input_latency=2 -> ceil(3 / (1/2)) + 2 = 8.
    conv_config = self.sl.Conv1D.Config(
        filters=4, kernel_size=3, strides=2, padding='reverse_causal_valid'
    )
    self.assertEqual(utils.get_input_latency(conv_config), 2)
    self.assertEqual(utils.get_input_latency(conv_config, 3), 8)

    # Upsample1D(rate=2) has output_ratio=2, input_latency=0 -> ceil(3 / 2) = 2.
    up_config = self.sl.Upsample1D.Config(rate=2)
    self.assertEqual(utils.get_input_latency(up_config, 3), 2)

    serial_config = self.sl.Serial.Config([
        self.sl.Conv1D.Config(
            filters=4, kernel_size=4, padding='reverse_causal_valid'
        ),
        self.sl.Scale.Config(scale=0.5),
    ])
    self.assertEqual(utils.get_input_latency(serial_config), 3)
    self.assertEqual(utils.get_input_latency(serial_config, 2), 5)

    # Mismatched Residual body (input_latency 3) vs Identity shortcut (0).
    mismatched_residual = self.sl.Residual.Config([
        self.sl.Conv1D.Config(
            filters=4, kernel_size=4, padding='reverse_causal_valid'
        )
    ])
    with self.assertRaisesRegex(ValueError, 'same input latency'):
      utils.get_input_latency(mismatched_residual)

  def test_get_output_latency_literals_and_validation(self):
    utils = self.sl.utils
    scale_config = self.sl.Scale.Config(scale=0.5)
    self.assertEqual(utils.get_output_latency(scale_config), 0)
    self.assertEqual(utils.get_output_latency(scale_config, 4), 4)

    serial_config = self.sl.Serial.Config([
        self.sl.Lookahead.Config(3),
        self.sl.Scale.Config(scale=0.5),
    ])
    self.assertEqual(utils.get_output_latency(serial_config), 3)
    self.assertEqual(utils.get_output_latency(serial_config, 2), 5)

    matched_residual = self.sl.Residual.Config(
        [self.sl.Lookahead.Config(3)],
        shortcut_layers=[self.sl.Lookahead.Config(3)],
    )
    self.assertEqual(utils.get_output_latency(matched_residual), 3)
    self.assertEqual(utils.get_output_latency(matched_residual, 2), 5)

    mismatched_residual = self.sl.Residual.Config([self.sl.Lookahead.Config(3)])
    with self.assertRaisesRegex(ValueError, 'same output latency'):
      utils.get_output_latency(mismatched_residual)

    # MaxPooling1D with strides=2 has output_ratio=1/2, requiring even latency.
    pool_config = self.sl.MaxPooling1D.Config(
        pool_size=2, strides=2, padding='causal'
    )
    self.assertEqual(utils.get_output_latency(pool_config, 2), 1)
    with self.assertRaisesRegex(ValueError, 'not divisible'):
      utils.get_output_latency(pool_config, 1)

  def test_get_output_ratio_literals(self):
    utils = self.sl.utils
    self.assertEqual(
        utils.get_output_ratio(self.sl.Scale.Config(scale=0.5)),
        fractions.Fraction(1, 1),
    )
    self.assertEqual(
        utils.get_output_ratio(self.sl.Downsample1D.Config(rate=3)),
        fractions.Fraction(1, 3),
    )
    self.assertEqual(
        utils.get_output_ratio(self.sl.Upsample1D.Config(rate=4)),
        fractions.Fraction(4, 1),
    )
    rational_serial = self.sl.Serial.Config([
        self.sl.Upsample1D.Config(rate=2),
        self.sl.Downsample1D.Config(rate=3),
    ])
    self.assertEqual(
        utils.get_output_ratio(rational_serial),
        fractions.Fraction(2, 3),
    )
