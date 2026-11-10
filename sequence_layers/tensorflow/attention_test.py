# Copyright 2023 Google LLC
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
"""Tests for sequence_layers.tensorflow.attention."""

import itertools

from absl.testing import parameterized
import sequence_layers.tensorflow as sl
from sequence_layers.tensorflow import test_util
from sequence_layers.tensorflow import utils
import tensorflow.compat.v2 as tf


class AdditiveAttentionTest(
    test_util.SequenceLayerTest, parameterized.TestCase
):

  @parameterized.parameters(
      (1, 2),
      (3, 5),
  )
  def test_additive_attention(self, num_heads, units_per_head):
    x = None
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.AdditiveAttention(
          source_name, num_heads=num_heads, units_per_head=units_per_head
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    channels = 3
    for time in range(5 * l.block_size, 7 * l.block_size):
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants),
          tf.TensorShape([num_heads, source_channels]),
      )
      self.verify_contract(l, x, training=False, constants=constants)
      # Projection for queries / keys, plus a combination matrix.
      self.assertLen(l.variables, 4)
      self.assertLen(l.trainable_variables, 4)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/additive_attention/v:0',
              'test/additive_attention/query_projection/kernel:0',
              'test/additive_attention/source_projection/kernel:0',
              'test/additive_attention/source_projection/bias:0',
          ],
      )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_additive_attention_emit_outputs(self):
    num_heads, units_per_head = 3, 5
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    l = sl.AdditiveAttention(
        source_name, num_heads=num_heads, units_per_head=units_per_head
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}
    time, channels = 7, 3
    x = self.random_sequence(batch_size, time, channels)
    _, emits = l.layer_with_emits(x, training=False, constants=constants)
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, time, num_heads, source_time],
    )

    # Only run three timesteps of the sequence.
    x = x[:, :3]
    _, _, emits = l.step_with_emits(
        x,
        l.get_initial_state(x, constants=constants),
        training=False,
        constants=constants,
    )
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, 3, num_heads, source_time],
    )

  @parameterized.parameters(*test_util.SUPPORTED_PRECISION_POLICIES)
  def test_additive_attention_precision_policy(self, precision_policy):
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(precision_policy):
      batch_size, source_time, source_channels = 2, 11, 2
      source_name = 'source'
      with tf.name_scope('test'):
        l = sl.AdditiveAttention(source_name, num_heads=3, units_per_head=5)

      source = self.random_sequence(
          batch_size, source_time, source_channels, dtype=utils.compute_dtype()
      )
      constants = {source_name: source}

      x = self.random_sequence(batch_size, 5, 3, dtype=utils.compute_dtype())
      rtol, atol = test_util.rtol_atol_for_dtype(x.values.dtype)
      _, y_np = self.verify_contract(
          l, x, training=True, constants=constants, rtol=rtol, atol=atol
      )
      self.assertEqual(y_np.dtype, utils.compute_dtype())
      for variable in l.variables:
        self.assertEqual(variable.dtype, utils.variable_dtype())


class GmmAttentionTest(test_util.SequenceLayerTest, parameterized.TestCase):

  @parameterized.parameters(
      (1, 2, True),
      (1, 2, False),
      (3, 5, True),
      (3, 5, False),
  )
  def test_gmm_attention(self, num_heads, units_per_head, monotonic):
    x = None
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.GmmAttention(
          source_name,
          num_heads=num_heads,
          units_per_head=units_per_head,
          num_components=5,
          monotonic=monotonic,
          init_offset_bias=1.0,
          init_scale_bias=1.0,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    channels = 3
    for time in range(5 * l.block_size, 7 * l.block_size):
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants),
          tf.TensorShape([num_heads, source_channels]),
      )
      self.verify_contract(l, x, training=False, constants=constants)
      # Two dense layers for computing GMM parameters.
      self.assertLen(l.variables, 4)
      self.assertLen(l.trainable_variables, 4)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/gmm_attention/gmm_mlp_hidden/kernel:0',
              'test/gmm_attention/gmm_mlp_hidden/bias:0',
              'test/gmm_attention/gmm_mlp_output/kernel:0',
              'test/gmm_attention/gmm_mlp_output/bias:0',
          ],
      )

    # Use flex for Einsum.
    self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_gmm_attention_emit_outputs(self):
    num_heads, units_per_head, monotonic = 3, 5, True
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    l = sl.GmmAttention(
        source_name,
        num_heads=num_heads,
        units_per_head=units_per_head,
        num_components=5,
        monotonic=monotonic,
        init_offset_bias=1.0,
        init_scale_bias=1.0,
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}
    time, channels = 7, 3
    x = self.random_sequence(batch_size, time, channels)
    _, emits = l.layer_with_emits(x, training=False, constants=constants)
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, time, num_heads, source_time],
    )

    # Only run three timesteps of the sequence.
    x = x[:, :3]
    _, _, emits = l.step_with_emits(
        x,
        l.get_initial_state(x, constants=constants),
        training=False,
        constants=constants,
    )
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, 3, num_heads, source_time],
    )

  @parameterized.parameters(*test_util.SUPPORTED_PRECISION_POLICIES)
  def test_gmm_attention_precision_policy(self, precision_policy):
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(precision_policy):
      batch_size, source_time, source_channels = 2, 11, 2
      source_name = 'source'
      with tf.name_scope('test'):
        l = sl.GmmAttention(
            source_name,
            num_heads=3,
            units_per_head=5,
            num_components=5,
            monotonic=True,
        )

      source = self.random_sequence(
          batch_size, source_time, source_channels, dtype=utils.compute_dtype()
      )
      constants = {source_name: source}

      x = self.random_sequence(batch_size, 5, 3, dtype=utils.compute_dtype())
      rtol, atol = test_util.rtol_atol_for_dtype(x.values.dtype)
      _, y_np = self.verify_contract(
          l, x, training=True, constants=constants, rtol=rtol, atol=atol
      )
      self.assertEqual(y_np.dtype, utils.compute_dtype())
      for variable in l.variables:
        self.assertEqual(variable.dtype, utils.variable_dtype())


class DotProductAttentionTest(
    test_util.SequenceLayerTest, parameterized.TestCase
):

  @parameterized.parameters(
      (1, 2),
      (3, 5),
  )
  def test_dot_product_attention(self, num_heads, units_per_head):
    x = None
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.DotProductAttention(
          source_name, num_heads=num_heads, units_per_head=units_per_head
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    channels = 3
    for time in range(5 * l.block_size, 7 * l.block_size):
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants),
          tf.TensorShape([num_heads, units_per_head]),
      )
      self.verify_contract(l, x, training=False, constants=constants)
      # Two bias-less dense layers for q and kv projections.
      self.assertLen(l.variables, 2)
      self.assertLen(l.trainable_variables, 2)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/dot_product_attention/key_value_projection/kernel:0',
              'test/dot_product_attention/query_projection/kernel:0',
          ],
      )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_dot_product_attention_emit_outputs(self):
    num_heads, units_per_head = 3, 5
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    l = sl.DotProductAttention(
        source_name, num_heads=num_heads, units_per_head=units_per_head
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}
    time, channels = 7, 3
    x = self.random_sequence(batch_size, time, channels)
    _, emits = l.layer_with_emits(x, training=False, constants=constants)
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, time, num_heads, source_time],
    )

    # Only run three timesteps of the sequence.
    x = x[:, :3]
    _, _, emits = l.step_with_emits(
        x,
        l.get_initial_state(x, constants=constants),
        training=False,
        constants=constants,
    )
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, 3, num_heads, source_time],
    )

  @parameterized.parameters(True, False)
  def test_dot_product_attention_dropout(
      self, broadcast_dropout_across_queries
  ):
    source_name = 'source'
    l = sl.DotProductAttention(
        source_name,
        num_heads=3,
        units_per_head=5,
        attention_probabilities_dropout_rate=0.99999,
        broadcast_dropout_across_queries=broadcast_dropout_across_queries,
    )
    source = self.random_sequence(2, 4, 5)
    constants = {source_name: source}
    x = self.random_sequence(2, 12, 3, random_mask=True)
    y_dropout = l.layer(x, training=True, constants=constants)
    y_no_dropout = l.layer(x, training=False, constants=constants)
    y_no_dropout2 = l.layer(x, training=False, constants=constants)

    y_dropout, y_no_dropout, y_no_dropout2 = self.evaluate(
        [y_dropout, y_no_dropout, y_no_dropout2]
    )

    self.assertAllEqual(y_dropout.values, tf.zeros_like(y_dropout.values))
    self.assertSequencesClose(y_no_dropout, y_no_dropout2)

  def test_dot_product_attention_logits_soft_cap(self):
    num_heads, units_per_head = 3, 5
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.DotProductAttention(
          source_name,
          num_heads=num_heads,
          units_per_head=units_per_head,
          attention_logits_soft_cap=50.0,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    time, channels = 6 * l.block_size, 3
    x = self.random_sequence(batch_size, time, channels)
    self.assertEqual(
        l.get_output_shape_for_sequence(x, constants),
        tf.TensorShape([num_heads, units_per_head]),
    )
    self.verify_contract(l, x, training=False, constants=constants)
    # Two bias-less dense layers for q and kv projections.
    self.assertLen(l.variables, 2)
    self.assertLen(l.trainable_variables, 2)
    self.assertCountEqual(
        [v.name for v in l.variables],
        [
            'test/dot_product_attention/key_value_projection/kernel:0',
            'test/dot_product_attention/query_projection/kernel:0',
        ],
    )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, constants=constants, use_flex=True)

  @parameterized.parameters(*test_util.SUPPORTED_PRECISION_POLICIES)
  def test_dot_product_attention_precision_policy(self, precision_policy):
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(precision_policy):
      batch_size, source_time, source_channels = 2, 11, 2
      source_name = 'source'
      with tf.name_scope('test'):
        l = sl.DotProductAttention(source_name, num_heads=3, units_per_head=5)

      source = self.random_sequence(
          batch_size, source_time, source_channels, dtype=utils.compute_dtype()
      )
      constants = {source_name: source}

      x = self.random_sequence(batch_size, 5, 3, dtype=utils.compute_dtype())
      rtol, atol = test_util.rtol_atol_for_dtype(x.values.dtype)
      _, y_np = self.verify_contract(
          l, x, training=True, constants=constants, rtol=rtol, atol=atol
      )
      self.assertEqual(y_np.dtype, utils.compute_dtype())
      for variable in l.variables:
        self.assertEqual(variable.dtype, utils.variable_dtype())

  @parameterized.parameters(
      itertools.product(
          ('mixed_bfloat16', 'float32'),
          (None, 2),
      )
  )
  def test_dot_product_attention_chunked(
      self,
      policy: str,
      key_chunk_size: int | None,
  ):
    x = None
    constants = {}
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(policy):
      compute_dtype = utils.compute_dtype()
      batch_size, num_heads, units_per_head, source_channels = 2, 3, 5, 2
      query_chunk_size = 3
      source_name = 'source'

      with tf.name_scope('test'):
        l = sl.DotProductAttention(
            source_name,
            num_heads=num_heads,
            units_per_head=units_per_head,
            query_chunk_size=query_chunk_size,
            key_chunk_size=key_chunk_size,
        )
      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, 1)

      channels = 12
      # Sweep from one less than a multiple of key_chunk_size to one more
      # than a multiple of key_chunk_size.
      for source_time in range(10, 13):
        source = self.random_sequence(
            batch_size, source_time, source_channels, dtype=compute_dtype
        )
        constants = {source_name: source}

        # Sweep from one less than a multiple of query_chunk_size to one more
        # than a multiple of query_chunk_size.
        for time in range(5 * l.block_size, 8 * l.block_size):
          x = self.random_sequence(
              batch_size, time, channels, random_mask=False, dtype=compute_dtype
          )
          self.assertEqual(
              l.get_output_shape_for_sequence(x, constants),
              tf.TensorShape([num_heads, units_per_head]),
          )

          y_layer_chunked = l.layer(x, training=False, constants=constants)
          l._query_chunk_size = None  # pyrefly: ignore[bad-assignment]
          l._key_chunk_size = None  # pyrefly: ignore[bad-assignment]
          y_layer_no_chunk = l.layer(x, training=False, constants=constants)
          l._query_chunk_size = query_chunk_size  # pyrefly: ignore[bad-assignment]
          l._key_chunk_size = key_chunk_size  # pyrefly: ignore[bad-assignment]

          self.assertEqual(
              y_layer_chunked.values.shape,
              [batch_size, time, num_heads, units_per_head],
          )

          self.assertEqual(
              y_layer_no_chunk.values.shape,
              [batch_size, time, num_heads, units_per_head],
          )

          rtol, atol = test_util.rtol_atol_for_dtype(compute_dtype)
          self.assertSequencesClose(
              y_layer_chunked, y_layer_no_chunk, rtol=rtol, atol=atol
          )
          self.verify_contract(
              l, x, training=False, constants=constants, rtol=rtol, atol=atol
          )
          # Two bias-less dense layers for q and kv projections.
          self.assertLen(l.variables, 2)
          self.assertLen(l.trainable_variables, 2)
          self.assertCountEqual(
              [v.name for v in l.variables],
              [
                  'test/dot_product_attention/key_value_projection/kernel:0',
                  'test/dot_product_attention/query_projection/kernel:0',
              ],
          )
      # Use flex for Einsum.
      if policy == 'float32':
        self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]


class DotProductSelfAttentionTest(
    test_util.SequenceLayerTest, parameterized.TestCase
):

  @parameterized.parameters(
      (1, 2),
      (3, 5),
  )
  def test_dot_product_attention_query_key_value_network(
      self, num_heads, units_per_head
  ):
    x = None
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.DotProductAttention(
          source_name,
          num_heads=num_heads,
          units_per_head=units_per_head,
          query_network=sl.AddTimingSignal(),
          key_network=sl.AddTimingSignal(),
          # Doesn't really make sense, but just testing something stateful.
          value_network=sl.AddTimingSignal(),
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    channels = 3
    for time in range(5 * l.block_size, 7 * l.block_size):
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants),
          tf.TensorShape([num_heads, units_per_head]),
      )
      self.verify_contract(l, x, training=False, constants=constants)
      # Two bias-less dense layers for q and kv projections.
      self.assertLen(l.variables, 2)
      self.assertLen(l.trainable_variables, 2)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/dot_product_attention/key_value_projection/kernel:0',
              'test/dot_product_attention/query_projection/kernel:0',
          ],
      )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_dot_product_attention_query_key_value_network_supports_step(self):
    l = sl.DotProductAttention(
        'source',
        num_heads=3,
        units_per_head=5,
        query_network=sl.AddTimingSignal(),
        key_network=sl.AddTimingSignal(),
        value_network=sl.AddTimingSignal(),
    )
    self.assertTrue(l.supports_step)

    l = sl.DotProductAttention(
        'source',
        num_heads=3,
        units_per_head=5,
        query_network=test_util.NonSteppableLayer(),
        key_network=sl.AddTimingSignal(),
        value_network=sl.AddTimingSignal(),
    )
    self.assertFalse(l.supports_step)

    l = sl.DotProductAttention(
        'source',
        num_heads=3,
        units_per_head=5,
        query_network=sl.AddTimingSignal(),
        key_network=test_util.NonSteppableLayer(),
        value_network=sl.AddTimingSignal(),
    )
    # Even if key / value network not steppable, we can still step.
    self.assertTrue(l.supports_step)

    l = sl.DotProductAttention(
        'source',
        num_heads=3,
        units_per_head=5,
        query_network=sl.AddTimingSignal(),
        key_network=sl.AddTimingSignal(),
        value_network=test_util.NonSteppableLayer(),
    )
    # Even if key / value network not steppable, we can still step.
    self.assertTrue(l.supports_step)

  @parameterized.parameters(
      # max_past_horizon > 0, max_future_horizon == 0
      (1, 2, 3, 0, False, False),
      (3, 5, 3, 0, False, False),
      (1, 2, 3, 0, True, False),
      (3, 5, 3, 0, True, False),
      (1, 2, 3, 0, False, True),
      (3, 5, 3, 0, False, True),
      (1, 2, 3, 0, True, True),
      (3, 5, 3, 0, True, True),
      # max_past_horizon > 0, max_future_horizon > 0
      (3, 5, 3, 2, False, False),
      (3, 5, 3, 2, False, True),
      # max_past_horizon == -1, max_future_horizon > 0
      (3, 5, -1, 2, False, False),
      (3, 5, -1, 2, False, True),
      # max_past_horizon > 0, max_future_horizon == -1
      (3, 5, 3, -1, False, False),
      (3, 5, 3, -1, False, True),
      # max_past_horizon == -1, max_future_horizon == -1 (unmasked)
      (3, 5, -1, -1, False, False),
      (3, 5, -1, -1, False, True),
  )
  def test_dot_product_self_attention(
      self,
      num_heads,
      units_per_head,
      max_past_horizon,
      max_future_horizon,
      relative,
      random_mask,
  ):
    x = None
    batch_size = 2
    with tf.name_scope('test'):
      l = sl.DotProductSelfAttention(
          num_heads=num_heads,
          units_per_head=units_per_head,
          max_horizon=max_past_horizon,
          max_future_horizon=max_future_horizon,
          use_relative_position_embedding=relative,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    channels = 1
    # Sweep time dimension shorter and longer than max_horizon.
    for time in range(1, 6):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(
            batch_size, time, channels, random_mask=random_mask
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            tf.TensorShape([num_heads, units_per_head]),
        )
        self.verify_contract(l, x, training=False)
        # A bias-less dense layer for qkv projection.
        self.assertLen(l.variables, 2 if relative else 1)
        self.assertLen(l.trainable_variables, 2 if relative else 1)
        self.assertCountEqual(
            [v.name for v in l.variables],
            [
                'test/dot_product_self_attention/query_key_value_projection/kernel:0'
            ]
            + (
                [
                    'test/dot_product_self_attention/shaw_relative_position_embedding/embedding:0'
                ]
                if relative
                else []
            ),
        )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_dot_product_self_attention_logits_soft_cap(self):
    batch_size, num_heads, units_per_head = 2, 3, 5

    with tf.name_scope('test'):
      l = sl.DotProductSelfAttention(
          num_heads=num_heads,
          units_per_head=units_per_head,
          max_horizon=3,
          max_future_horizon=10,
          attention_logits_soft_cap=50.0,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    time, channels = 5, 1

    x = self.random_sequence(batch_size, time, channels, random_mask=False)
    self.assertEqual(
        l.get_output_shape_for_sequence(x),
        tf.TensorShape([num_heads, units_per_head]),
    )
    self.verify_contract(l, x, training=False)
    # A bias-less dense layer for qkv projection.
    self.assertLen(l.variables, 1)
    self.assertLen(l.trainable_variables, 1)
    self.assertCountEqual(
        [v.name for v in l.variables],
        ['test/dot_product_self_attention/query_key_value_projection/kernel:0'],
    )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, use_flex=True)

  @parameterized.parameters(
      # Fully unmasked.
      (-1, -1, 8, True, 16),
      (-1, -1, 8, False, 16),
      # Causal, fully unmasked past.
      (-1, 0, 8, True, 16),
      (-1, 0, 8, False, 16),
      # No past, fully unmasked future.
      (0, -1, 8, True, 16),
      # Limited past and future.
      (4, 4, 8, True, 16),
      (4, 4, 8, False, 16),
      # Causal, limited past context (streaming capable).
      (8, 0, 8, False, 16),  # Causal / streaming.
  )
  def test_t5_relative_position_bias(
      self,
      max_past_horizon,
      max_future_horizon,
      num_buckets,
      bidirectional,
      max_distance,
  ):
    x = None
    batch_size, num_heads, units_per_head = 2, 3, 5
    with tf.name_scope('test'):
      relative_embedding = sl.T5RelativePositionEmbedding(
          num_buckets=num_buckets,
          bidirectional=bidirectional,
          max_distance=max_distance,
          num_heads=num_heads,
      )
      l = sl.DotProductSelfAttention(
          num_heads=num_heads,
          units_per_head=units_per_head,
          max_horizon=max_past_horizon,
          max_future_horizon=max_future_horizon,
          relative_position_embedding=relative_embedding,
          use_relative_position_embedding=True,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    channels = 1
    for time in range(15, 20):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(batch_size, time, channels, random_mask=False)
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            tf.TensorShape([num_heads, units_per_head]),
        )
        self.verify_contract(l, x, training=False)
        # A bias-less dense layer for qkv projection.
        self.assertLen(l.variables, 2)
        self.assertLen(l.trainable_variables, 2)
        self.assertCountEqual(
            [v.name for v in l.variables],
            [
                'test/dot_product_self_attention/query_key_value_projection/kernel:0',
                'test/t5_relative_position_embedding/rel_embedding/embeddings:0',
            ],
        )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  @parameterized.parameters(True, False)
  def test_dot_product_self_attention_dropout(
      self, broadcast_dropout_across_queries
  ):
    with tf.name_scope('test'):
      l = sl.DotProductSelfAttention(
          num_heads=8,
          units_per_head=3,
          max_horizon=-1,
          max_future_horizon=-1,
          use_relative_position_embedding=False,
          attention_probabilities_dropout_rate=0.99999,
          broadcast_dropout_across_queries=broadcast_dropout_across_queries,
      )
    x = self.random_sequence(2, 12, 3, random_mask=True)
    y_dropout = l.layer(x, training=True)
    y_no_dropout = l.layer(x, training=False)
    y_no_dropout2 = l.layer(x, training=False)

    y_dropout, y_no_dropout, y_no_dropout2 = self.evaluate(
        [y_dropout, y_no_dropout, y_no_dropout2]
    )

    self.assertAllEqual(y_dropout.values, tf.zeros_like(y_dropout.values))
    self.assertSequencesClose(y_no_dropout, y_no_dropout2)

  def test_dot_product_self_attention_emit_outputs(self):
    num_heads, units_per_head, max_horizon = 3, 5, 10
    l = sl.DotProductSelfAttention(
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_horizon=max_horizon,
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    batch_size, time, channels = 2, 7, 11
    x = self.random_sequence(batch_size, time, channels)
    _, emits = l.layer_with_emits(x, training=False)
    emit_specs = l.get_emit_specs_for_sequence(x)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, time, num_heads, time],
    )

    # Only run three timesteps of the sequence. The combination weights
    # are 3 + max_horizon.
    x = x[:, :3]
    _, _, emits = l.step_with_emits(x, l.get_initial_state(x), training=False)
    emit_specs = l.get_emit_specs_for_sequence(x)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, 3, num_heads, 3 + max_horizon],
    )

  @parameterized.parameters(
      itertools.product(
          (True, False),
          (-1, 3),
          (-1, 0, 5),
          ('mixed_bfloat16', 'float32'),
          (None, 2),
      )
  )
  def test_dot_product_self_attention_chunked(
      self,
      relative_embedding: bool,
      past_horizon: int,
      future_horizon: int,
      policy: str,
      key_chunk_size: int | None,
  ):
    x = None
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(policy):
      compute_dtype = utils.compute_dtype()
      batch_size, num_heads, units_per_head = 2, 3, 5
      query_chunk_size = 3
      with tf.name_scope('test'):
        relative_position_embedding = None
        if relative_embedding:
          relative_position_embedding = sl.T5RelativePositionEmbedding(
              num_buckets=32,
              num_heads=num_heads,
              max_distance=128,
              bidirectional=False,
          )
        l = sl.DotProductSelfAttention(
            num_heads=num_heads,
            units_per_head=units_per_head,
            max_horizon=past_horizon,
            max_future_horizon=future_horizon,
            query_chunk_size=query_chunk_size,
            key_chunk_size=key_chunk_size,
            use_relative_position_embedding=relative_embedding,
            relative_position_embedding=relative_position_embedding,
        )
      self.assertEqual(l.block_size, 1)
      self.assertEqual(l.output_ratio, 1)

      channels = 1
      for time in range(5 * l.block_size, 8 * l.block_size):
        x = self.random_sequence(
            batch_size, time, channels, random_mask=False, dtype=compute_dtype
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            tf.TensorShape([num_heads, units_per_head]),
        )

        y_layer_chunked = l.layer(x, training=False)
        l._query_chunk_size = None
        l._key_chunk_size = None
        y_layer_no_chunk = l.layer(x, training=False)
        l._query_chunk_size = query_chunk_size
        l._key_chunk_size = key_chunk_size

        self.assertEqual(
            y_layer_chunked.values.shape,
            [batch_size, time, num_heads, units_per_head],
        )

        self.assertEqual(
            y_layer_no_chunk.values.shape,
            [batch_size, time, num_heads, units_per_head],
        )

        rtol, atol = test_util.rtol_atol_for_dtype(compute_dtype)
        self.assertSequencesClose(
            y_layer_chunked, y_layer_no_chunk, rtol=rtol, atol=atol
        )
        self.verify_contract(
            l,
            x,
            training=False,
            rtol=rtol,
            atol=atol,
        )
        # A bias-less dense layer for qkv projection and optional relative
        # position embeddings.
        self.assertLen(l.variables, 2 if relative_embedding else 1)
        self.assertLen(l.trainable_variables, 2 if relative_embedding else 1)
        expected_variables = [
            'test/dot_product_self_attention/query_key_value_projection/kernel:0'
        ]
        if relative_embedding:
          expected_variables.append(
              'test/t5_relative_position_embedding/rel_embedding/embeddings:0'
          )
        self.assertCountEqual([v.name for v in l.variables], expected_variables)
      # Use flex for Einsum.
      if policy == 'float32':
        self.verify_tflite_step(l, x, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  @parameterized.parameters(
      (1, 2, False),
      (3, 5, False),
      (1, 2, True),
      (3, 5, True),
  )
  def test_dot_product_self_attention_query_key_value_network(
      self,
      num_heads,
      units_per_head,
      random_mask,
  ):
    x = None
    batch_size = 2
    with tf.name_scope('test'):
      l = sl.DotProductSelfAttention(
          num_heads=num_heads,
          units_per_head=units_per_head,
          max_horizon=3,
          max_future_horizon=0,
          use_relative_position_embedding=False,
          key_network=sl.AddTimingSignal(),
          query_network=sl.AddTimingSignal(),
          # Doesn't really make sense, but just testing something stateful.
          value_network=sl.AddTimingSignal(),
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)
    self.assertTrue(l.supports_step)

    channels = 1
    # Sweep time dimension shorter and longer than max_horizon.
    for time in range(1, 6):
      with self.subTest(f'time{time}'):
        x = self.random_sequence(
            batch_size, time, channels, random_mask=random_mask
        )
        self.assertEqual(
            l.get_output_shape_for_sequence(x),
            tf.TensorShape([num_heads, units_per_head]),
        )
        self.verify_contract(l, x, training=False)
        # A bias-less dense layer for qkv projection.
        self.assertCountEqual(
            [v.name for v in l.variables],
            [
                'test/dot_product_self_attention/query_key_value_projection/kernel:0'
            ],
        )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_dot_product_self_attention_query_key_value_network_supports_step(
      self,
  ):
    l = sl.DotProductSelfAttention(
        num_heads=3,
        units_per_head=5,
        max_horizon=3,
        query_network=sl.AddTimingSignal(),
        key_network=sl.AddTimingSignal(),
        value_network=sl.AddTimingSignal(),
    )
    self.assertTrue(l.supports_step)

    l = sl.DotProductSelfAttention(
        num_heads=3,
        units_per_head=5,
        max_horizon=3,
        query_network=test_util.NonSteppableLayer(),
        key_network=sl.AddTimingSignal(),
        value_network=sl.AddTimingSignal(),
    )
    self.assertFalse(l.supports_step)

    l = sl.DotProductSelfAttention(
        num_heads=3,
        units_per_head=5,
        max_horizon=3,
        query_network=sl.AddTimingSignal(),
        key_network=test_util.NonSteppableLayer(),
        value_network=sl.AddTimingSignal(),
    )
    self.assertFalse(l.supports_step)

    l = sl.DotProductSelfAttention(
        num_heads=3,
        units_per_head=5,
        max_horizon=3,
        query_network=sl.AddTimingSignal(),
        key_network=sl.AddTimingSignal(),
        value_network=test_util.NonSteppableLayer(),
    )
    self.assertFalse(l.supports_step)

  @parameterized.parameters(*test_util.SUPPORTED_PRECISION_POLICIES)
  def test_dot_product_self_attention_precision_policy(self, precision_policy):
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(precision_policy):
      with tf.name_scope('test'):
        l = sl.DotProductSelfAttention(
            num_heads=3, units_per_head=5, max_horizon=12
        )

      x = self.random_sequence(2, 5, 3, dtype=utils.compute_dtype())
      rtol, atol = test_util.rtol_atol_for_dtype(x.values.dtype)
      _, y_np = self.verify_contract(l, x, training=True, rtol=rtol, atol=atol)
      self.assertEqual(y_np.dtype, utils.compute_dtype())
      for variable in l.variables:
        self.assertEqual(variable.dtype, utils.variable_dtype())


class LocationSensitiveAttentionTest(
    test_util.SequenceLayerTest, parameterized.TestCase
):

  @parameterized.parameters(
      (1, 2, 'same'),
      (1, 2, 'valid'),
      (3, 5, 'same'),
  )
  def test_location_sensitive_attention(
      self, num_heads, units_per_head, padding
  ):
    x = None
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.LocationSensitiveAttention(
          source_name,
          num_heads=num_heads,
          units_per_head=units_per_head,
          location_num_filters=3,
          location_filter_size=7,
          location_filter_padding=padding,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    channels = 3
    for i in range(5 * l.block_size, 7 * l.block_size):
      time = i + 1
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants),
          tf.TensorShape([num_heads, source_channels]),
      )
      self.verify_contract(l, x, training=False, constants=constants)
      # Projection for queries / keys, plus a combination matrix.
      self.assertLen(l.variables, 6)
      self.assertLen(l.trainable_variables, 6)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/location_sensitive_attention/v:0',
              'test/location_sensitive_attention/location_projection:0',
              'test/location_sensitive_attention/location_filters/depthwise_kernel:0',
              'test/location_sensitive_attention/query_projection/kernel:0',
              'test/location_sensitive_attention/source_projection/kernel:0',
              'test/location_sensitive_attention/source_projection/bias:0',
          ],
      )
    # Use flex for Einsum.
    self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def test_location_sensitive_attention_emit_outputs(self):
    num_heads, units_per_head = 1, 5
    batch_size, source_time, source_channels = 2, 11, 2
    source_name = 'source'
    l = sl.LocationSensitiveAttention(
        source_name,
        num_heads=num_heads,
        units_per_head=units_per_head,
        location_num_filters=3,
        location_filter_size=7,
    )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}
    time, channels = 7, 3
    x = self.random_sequence(batch_size, time, channels)
    _, emits = l.layer_with_emits(
        x,
        initial_state=l.get_initial_state(x, constants=constants),
        training=False,
        constants=constants,
    )
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, time, num_heads, source_time],
    )

    # Only run three timesteps of the sequence.
    x = x[:, :3]
    _, _, emits = l.step_with_emits(
        x,
        l.get_initial_state(x, constants=constants),
        training=False,
        constants=constants,
    )
    emit_specs = l.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits)
    self.assertEqual(
        emits.probabilities.values.shape.as_list(),
        [batch_size, 3, num_heads, source_time],
    )

  @parameterized.parameters(*test_util.SUPPORTED_PRECISION_POLICIES)
  def test_location_sensitive_attention_precision_policy(
      self, precision_policy
  ):
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(precision_policy):
      batch_size, source_time, source_channels = 2, 11, 2
      source_name = 'source'
      with tf.name_scope('test'):
        l = sl.LocationSensitiveAttention(
            source_name,
            num_heads=3,
            units_per_head=5,
            location_num_filters=3,
            location_filter_size=7,
        )

      source = self.random_sequence(
          batch_size, source_time, source_channels, dtype=utils.compute_dtype()
      )
      constants = {source_name: source}

      x = self.random_sequence(batch_size, 5, 3, dtype=utils.compute_dtype())
      rtol, atol = test_util.rtol_atol_for_dtype(x.values.dtype)
      _, y_np = self.verify_contract(
          l, x, training=True, constants=constants, rtol=rtol, atol=atol
      )
      self.assertEqual(y_np.dtype, utils.compute_dtype())
      for variable in l.variables:
        self.assertEqual(variable.dtype, utils.variable_dtype())


class DynamicConvolutionAttentionTest(
    test_util.SequenceLayerTest, parameterized.TestCase
):

  @parameterized.parameters(0, 10, 11)
  def test_dynamic_convolution_attention(self, source_time):
    x = None
    num_heads = 1
    batch_size, source_channels = 2, 2
    source_name = 'source'
    with tf.name_scope('test'):
      l = sl.DynamicConvolutionAttention(
          source_name,
          max_forward_step=3,
          prior_alpha=1.0,
          prior_beta=1.0,
          num_static_filters=4,
          num_dynamic_filters=8,
          dynamic_filter_hidden_dim=2,
      )
    self.assertEqual(l.block_size, 1)
    self.assertEqual(l.output_ratio, 1)

    source = self.random_sequence(batch_size, source_time, source_channels)
    constants = {source_name: source}

    channels = 3
    for i in range(5 * l.block_size, 7 * l.block_size):
      time = i + 1
      x = self.random_sequence(batch_size, time, channels)
      self.assertEqual(
          l.get_output_shape_for_sequence(x, constants),
          tf.TensorShape([num_heads, source_channels]),
      )
      self.verify_contract(l, x, training=False, constants=constants)
      self.assertLen(l.variables, 8)
      self.assertLen(l.trainable_variables, 8)
      self.assertCountEqual(
          [v.name for v in l.variables],
          [
              'test/dynamic_convolution_attention/v/kernel:0',
              'test/dynamic_convolution_attention/v/bias:0',
              'test/dynamic_convolution_attention/dynamic_location_filters_einsum_dense0/kernel:0',
              'test/dynamic_convolution_attention/dynamic_location_filters_einsum_dense0/bias:0',
              'test/dynamic_convolution_attention/dynamic_location_filters_einsum_dense1/kernel:0',
              'test/dynamic_convolution_attention/dynamic_location_filters_einsum_dense1/bias:0',
              'test/dynamic_convolution_attention/static_location_filters/kernel:0',
              'test/dynamic_convolution_attention/static_location_filters/bias:0',
          ],
      )

    if source_time > 0:
      # Use flex for Einsum; TFLite requires non-empty source tensors.
      self.verify_tflite_step(l, x, constants=constants, use_flex=True)  # pyrefly: ignore[bad-argument-type]

  def _make_layer(
      self, source_name: str = 'source'
  ) -> sl.DynamicConvolutionAttention:
    return sl.DynamicConvolutionAttention(
        source_name,
        max_forward_step=3,
        prior_alpha=1.0,
        prior_beta=1.0,
        num_static_filters=4,
        num_dynamic_filters=8,
        dynamic_filter_hidden_dim=2,
    )

  def _compute_gradients(
      self,
      layer: sl.DynamicConvolutionAttention,
      x: sl.Sequence,
      source: sl.Sequence,
      *,
      stepwise: bool,
      use_tf_function: bool,
  ):
    # Build variables before tracing tf.function.
    layer.layer(x, training=True, constants={'source': source})

    def grad_fn(x_values, source_values):
      x_seq = sl.Sequence(x_values, x.mask)
      constants = {'source': sl.Sequence(source_values, source.mask)}
      with tf.GradientTape() as tape:
        tape.watch([x_values, source_values])
        if stepwise:
          y, _, _ = utils.step_by_step_dynamic(
              layer, x_seq, training=True, constants=constants
          )
        else:
          y = layer.layer(x_seq, training=True, constants=constants)
        loss = tf.reduce_sum(y.values)
      return tape.gradient(
          loss, (x_values, source_values, layer.trainable_variables)
      )

    if use_tf_function:
      grad_fn = tf.function(grad_fn)
    return grad_fn(x.values, source.values)

  def test_dynamic_convolution_attention_zero_length_source(self):
    layer = self._make_layer()
    # Batch item 0 has length 0; batch item 1 has length 3. Fill masked source
    # positions with NaN to verify they never leak into outputs or emits.
    source_mask = tf.sequence_mask([0, 3], maxlen=5, dtype=sl.MASK_DTYPE)
    source_values = tf.where(
        source_mask[:, :, tf.newaxis] > 0, tf.ones([2, 5, 2]), float('nan')
    )
    constants = {'source': sl.Sequence(source_values, source_mask)}
    x = sl.Sequence(tf.ones([2, 4, 3]), tf.ones([2, 4], dtype=sl.MASK_DTYPE))

    initial_state = layer.get_initial_state(x, constants=constants)
    self.assertAllEqual(
        initial_state.values,
        [
            [[0.0], [0.0], [0.0], [0.0], [0.0]],
            [[1.0], [0.0], [0.0], [0.0], [0.0]],
        ],
    )

    y_layer, emits_layer = layer.layer_with_emits(
        x, training=False, constants=constants
    )
    y_step, final_state, emits_step = utils.step_by_step_dynamic(
        layer, x, training=False, constants=constants
    )
    emit_specs = layer.get_emit_specs_for_sequence(x, constants=constants)
    self.assertEmitsCompatible(emit_specs, emits_layer)
    self.assertEmitsCompatible(emit_specs, emits_step)
    self.assertSequencesClose(y_layer, y_step)
    self.assertSequencesClose(
        emits_layer.probabilities, emits_step.probabilities
    )
    self.assertAllEqual(final_state.values[0], tf.zeros([5, 1]))

    # Batch item 0 (length 0) produces zero context vectors and probabilities.
    self.assertAllEqual(y_layer.values[0], tf.zeros([4, 1, 2]))
    self.assertAllEqual(
        emits_layer.probabilities.values[0], tf.zeros([4, 1, 5])
    )

    # Batch item 1 (length 3) attends only to valid source steps (all 1.0s).
    self.assertAllClose(y_layer.values[1], tf.ones([4, 1, 2]))
    self.assertAllEqual(
        emits_layer.probabilities.values[1, :, :, 3:], tf.zeros([4, 1, 2])
    )

    self.verify_contract(layer, x, training=True, constants=constants)
    self.verify_tflite_step(layer, x, constants=constants, use_flex=True)

  @parameterized.product(
      (
          {'source_time': 0, 'fill_value': 0.0},
          {'source_time': 5, 'fill_value': 1.0},
          {'source_time': 5, 'fill_value': float('nan')},
      ),
      stepwise=(False, True),
      use_tf_function=(False, True),
  )
  def test_dynamic_convolution_attention_zero_length_source_gradients(
      self,
      source_time: int,
      fill_value: float,
      stepwise: bool,
      use_tf_function: bool,
  ):
    layer = self._make_layer()
    x = self.random_sequence(2, 4, 3, low_length=1)
    source = sl.Sequence(
        tf.fill([2, source_time, 2], fill_value),
        tf.zeros([2, source_time], dtype=sl.MASK_DTYPE),
    )

    x_grad, source_grad, var_grads = self._compute_gradients(
        layer, x, source, stepwise=stepwise, use_tf_function=use_tf_function
    )

    for grad in [x_grad, source_grad, *var_grads]:
      self.assertIsNotNone(grad)
      self.assertAllEqual(grad, tf.zeros_like(grad))

  @parameterized.product(
      stepwise=(False, True),
      use_tf_function=(False, True),
  )
  def test_dynamic_convolution_attention_mixed_source_length_gradients(
      self, stepwise: bool, use_tf_function: bool
  ):
    layer = self._make_layer()
    x = sl.Sequence(tf.ones([2, 4, 3]), tf.ones([2, 4], dtype=sl.MASK_DTYPE))
    source_mask = tf.sequence_mask([0, 3], maxlen=5, dtype=sl.MASK_DTYPE)
    source_values = tf.where(
        source_mask[:, :, tf.newaxis] > 0, tf.ones([2, 5, 2]), float('nan')
    )
    source = sl.Sequence(source_values, source_mask)

    x_grad, source_grad, var_grads = self._compute_gradients(
        layer, x, source, stepwise=stepwise, use_tf_function=use_tf_function
    )

    for grad in [x_grad, source_grad, *var_grads]:
      self.assertIsNotNone(grad)
      self.assertAllFinite(grad)
    self.assertAllEqual(source_grad[0], tf.zeros([5, 2]))
    self.assertAllEqual(source_grad[1, 3:], tf.zeros([2, 2]))

  @parameterized.parameters(*test_util.SUPPORTED_PRECISION_POLICIES)
  def test_dynamic_convolution_attention_precision_policy(
      self, precision_policy
  ):
    if not tf.executing_eagerly():
      self.skipTest('Mixed precision is TF2 only.')
    with test_util.keras_precision_policy_scope(precision_policy):
      batch_size, source_time, source_channels = 2, 11, 2
      source_name = 'source'
      with tf.name_scope('test'):
        l = sl.DynamicConvolutionAttention(
            source_name,
            max_forward_step=3,
            prior_alpha=1.0,
            prior_beta=1.0,
            num_static_filters=4,
            num_dynamic_filters=8,
            dynamic_filter_hidden_dim=2,
        )

      source = self.random_sequence(
          batch_size, source_time, source_channels, dtype=utils.compute_dtype()
      )
      constants = {source_name: source}

      x = self.random_sequence(batch_size, 5, 3, dtype=utils.compute_dtype())
      rtol, atol = test_util.rtol_atol_for_dtype(x.values.dtype)
      _, y_np = self.verify_contract(
          l, x, training=True, constants=constants, rtol=rtol, atol=atol
      )
      self.assertEqual(y_np.dtype, utils.compute_dtype())
      for variable in l.variables:
        self.assertEqual(variable.dtype, utils.variable_dtype())


if __name__ == '__main__':
  tf.test.main()
