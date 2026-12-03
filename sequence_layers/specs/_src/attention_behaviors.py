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
"""Shared behavior tests for attention sequence layers."""

# pylint: disable=abstract-method

from collections.abc import Callable
import dataclasses
import itertools
import math
from typing import Any, Literal, override

from absl.testing import parameterized
import numpy as np
from sequence_layers import specs
from sequence_layers.specs import test_utils as test_utils_spec
from sequence_layers.specs._src import attention as spec

# Named functions building the projections accepted by both self- and
# cross-attention.
_CROSS_PROJECTIONS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ('separate', lambda sl: sl.SeparateQueryKeyValueProjection()),
    ('query_and_kv', lambda sl: sl.QueryAndKeyValueProjection()),
    ('query_and_shared_kv', lambda sl: sl.QueryAndSharedKeyValueProjection()),
)

# _CROSS_PROJECTIONS with and without grouped key/value heads.
_GQA_PROJECTION_CASES = tuple(
    dict(proj_fn=proj_fn, num_heads=num_heads, num_kv_heads=kv_heads)
    for (_, proj_fn), (num_heads, kv_heads) in itertools.product(
        _CROSS_PROJECTIONS, ((3, None), (6, 3))
    )
)

_ATTENTION_SINKS = ('none', 'embeddings', 'scalars')


def _with_default_block_size(kwargs: dict[str, Any]) -> dict[str, Any]:
  """Adds `block_size = max(1, future, past - 1)` unless `kwargs` sets it."""
  past = kwargs.get('max_past_horizon', 1)
  future = kwargs.get('max_future_horizon', 0)
  return {'block_size': max(1, future, past - 1)} | kwargs


class _AttentionBehaviorTest(test_utils_spec.SequenceLayerTest):
  """Helpers and tests shared by every attention layer.

  Subclasses set `layer_name` and override `_config` and `_constants` when the
  layer needs extra config fields or a source sequence.
  """

  layer_name: str = ''
  default_name: str = ''
  # Whether the config has max_past_horizon and max_future_horizon.
  has_horizons: bool = True
  # Whether the source constant is streamed alongside x in step mode.
  streams_source: bool = False
  # Whether a non-steppable key or value network makes the layer non-steppable.
  kv_networks_must_step: bool = True
  # Sequence lengths checked by _check_layer.
  contract_times: tuple[int, ...] = (1, 2, 3, 11, 12)

  def _assert_param_shapes(
      self,
      layer: Any,
      x: Any,
      /,
      *,
      input_projection: Any,
      constants: Any = None,
      num_sink_embeddings: int = 0,
      use_sink_scalars: bool = False,
  ) -> None:
    """Optional backend hook checking parameter shapes and dtypes."""
    del layer, x, input_projection, constants
    del num_sink_embeddings, use_sink_scalars

  def _layer_cls(self) -> Any:
    return getattr(self.sl, self.layer_name)

  def _default_config_kwargs(self) -> dict[str, Any]:
    """Optional backend hook returning config fields `_config` starts from."""
    return {}

  def _cast_params(self, layer: Any, dtype: Any) -> Any:
    """Optional backend hook casting `layer`'s float32 parameters to `dtype`.

    Backends that compute in `config.param_dtype` regardless of cast parameter
    dtypes skip `test_bf16_mode`.

    Args:
      layer: An initialized layer with float32 parameters.
      dtype: The dtype to cast the parameters to.

    Returns:
      The layer with cast parameters.
    """
    del layer, dtype
    self.skipTest('Layers compute in the config param_dtype.')

  def _config(self, **kwargs: Any) -> Any:
    return self._layer_cls().Config(**(self._default_config_kwargs() | kwargs))

  def _constants(self, x: Any) -> dict[str, Any] | None:
    """Returns the constants the layer needs to run on `x`."""
    del x
    return None

  def _horizon(self, past: int, future: int = 0) -> dict[str, int]:
    """Returns horizon config kwargs, or none for layers without horizons."""
    if not self.has_horizons:
      return {}
    return dict(max_past_horizon=past, max_future_horizon=future)

  def _rope(self) -> Any:
    return self.sl.ApplyRotaryPositionalEncoding.Config(max_wavelength=10000.0)

  def _resolve_dtype(self, dt: Any) -> Any:
    return dt(self.xp) if callable(dt) else dt

  def _dtype_variants(self) -> dict[str, dict[str, Any]]:
    """Returns the config kwargs of each variant checked by `test_dtypes`."""
    return self._shared_dtype_variants(
        num_heads=2, units_per_head=6, **self._horizon(1, 3)
    )

  def _shared_dtype_variants(self, **base: Any) -> dict[str, dict[str, Any]]:
    return {
        'per_dim_scale': base | dict(per_dim_scale=True),
        'soft_cap': base | dict(attention_logits_soft_cap=50.0),
        'rope': (
            base | dict(query_network=self._rope(), key_network=self._rope())
        ),
    }

  def _validation_kwargs(self) -> dict[str, Any]:
    """Returns a valid config that `test_validation` perturbs."""
    return dict(
        num_heads=4,
        units_per_head=4,
        query_network=self._rope(),
        **self._horizon(3),
    )

  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    """Returns config overrides that must raise `ValueError`."""
    downsample = self.sl.Downsample1D.Config(rate=2)
    return [
        dict(num_heads=0),
        dict(num_heads=-1),
        dict(units_per_head=0),
        dict(units_per_head=-1),
        dict(attention_logits_soft_cap=-1.0),
        dict(attention_probabilities_dropout_rate=-0.1),
        dict(attention_probabilities_dropout_rate=1.5),
        dict(query_network=downsample),
        dict(key_network=downsample),
        dict(value_network=downsample),
    ]

  def _unimplemented_config_kwargs(self) -> list[dict[str, Any]]:
    """Returns config overrides that must raise `NotImplementedError`."""
    return []

  def _step_sequence_manually(
      self,
      layer: Any,
      x: Any,
      *,
      block_size: int = 1,
      constants: dict[str, Any] | None = None,
      stream_constants: bool = False,
      with_emits: bool = False,
  ) -> Any:
    """Steps `layer` over `x` in blocks of `block_size` frames.

    `x` (and, with `stream_constants`, each constant) is padded with invalid
    frames to a whole number of blocks, and each step receives the matching
    slice of every streamed constant.

    Args:
      layer: The layer to step.
      x: The input sequence.
      block_size: The number of frames per step.
      constants: Optional constants.
      stream_constants: Whether to slice `constants` along time with `x`.
      with_emits: Whether to step with `step_with_emits`.

    Returns:
      The concatenated step outputs.
    """
    batch_size, total_time = x.shape[:2]
    if total_time == 0:
      state = layer.get_initial_state(
          batch_size, x.channel_spec, training=False, constants=constants
      )
      return layer.step(x, state, training=False, constants=constants)[0]
    x = x.pad_time(0, -total_time % block_size, valid=False)
    total_time = x.shape[1]
    if stream_constants and constants is not None:
      constants = {
          k: v.pad_time(0, max(0, total_time - v.shape[1]), valid=False)
          for k, v in constants.items()
      }

    def constants_at(t: int) -> dict[str, Any] | None:
      if constants is None or not stream_constants:
        return constants
      return {k: v[:, t : t + block_size] for k, v in constants.items()}

    state = layer.get_initial_state(
        batch_size, x.channel_spec, training=False, constants=constants_at(0)
    )
    step = layer.step_with_emits if with_emits else layer.step
    outputs = []
    for t in range(0, total_time, block_size):
      y_t, state, *_ = step(
          x[:, t : t + block_size],
          state,
          training=False,
          constants=constants_at(t),
      )
      outputs.append(y_t)
    return self.sl.Sequence.concatenate_sequences(outputs)

  def _assert_layer_matches_blocked_step(
      self,
      layer: Any,
      x: Any,
      *,
      block_size: int,
      with_emits: bool,
      constants: dict[str, Any] | None = None,
      stream_constants: bool = False,
  ) -> None:
    """Asserts `layer()` matches stepping `block_size` frames at a time."""
    if with_emits:
      y_layer, _ = layer.layer_with_emits(
          x, training=False, constants=constants
      )
    else:
      y_layer = layer.layer(x, training=False, constants=constants)
    y_step = self._step_sequence_manually(
        layer,
        x.pad_time(0, layer.input_latency, valid=False),
        block_size=block_size,
        constants=constants,
        stream_constants=stream_constants,
        with_emits=with_emits,
    )
    start = layer.output_latency
    self.assertSequencesClose(
        y_layer, y_step[:, start : start + x.shape[1]], atol=1e-4, rtol=1e-4
    )

  def _verify(
      self,
      layer: Any,
      x: Any,
      *,
      grad_tol: float = 1e-5,
      **kwargs: Any,
  ) -> Any:
    """Runs `verify_contract` on `x` with the constants from `_constants`.

    Outputs use the backend's default `verify_contract` tolerances.

    Args:
      layer: The layer to verify.
      x: The input sequence.
      grad_tol: The gradient tolerance.
      **kwargs: Further `verify_contract` arguments.

    Returns:
      The output of `layer` on `x`.
    """
    if self.streams_source:
      kwargs.update(stream_constants=True, pad_constants=True)
    return self.verify_contract(
        layer,
        x,
        training=False,
        constants=self._constants(x),
        grad_atol=grad_tol,
        grad_rtol=grad_tol,
        **kwargs,
    )

  def _check_layer(
      self,
      *,
      random_mask: bool = False,
      channels: int = 3,
      times: tuple[int, ...] | None = None,
      test_2x_step: bool = True,
      **config_kwargs: Any,
  ) -> Any:
    """Checks layer properties and the contract on each length in `times`.

    Args:
      random_mask: Whether inputs get random masks instead of random lengths.
      channels: The number of input channels.
      times: Input lengths to verify, defaulting to `contract_times`.
      test_2x_step: Forwarded to `verify_contract`.
      **config_kwargs: Config fields of the layer under test.

    Returns:
      The initialized layer.
    """
    layer = self._config(name=self.default_name, **config_kwargs).make()
    x = self.random_sequence(2, 1, channels)
    constants = self._constants(x)
    layer = self.init_layer(layer, x, constants=constants)
    past = config_kwargs.get('max_past_horizon', 0)
    future = config_kwargs.get('max_future_horizon', 0)

    self.assertEqual(layer.block_size, 1)
    self.assertEqual(layer.output_ratio, 1)
    self.assertEqual(layer.name, self.default_name)
    self.assertEqual(
        layer.get_output_shape((channels,), constants=constants),
        (config_kwargs['num_heads'], config_kwargs['units_per_head']),
    )
    self.assertEqual(layer.supports_step, past >= 0 and future >= 0)
    self.assertEqual(layer.input_latency, max(0, future))
    self._assert_param_shapes(
        layer,
        x,
        input_projection=layer.config.input_projection,
        constants=constants,
        num_sink_embeddings=config_kwargs.get('num_sink_embeddings', 0),
        use_sink_scalars=config_kwargs.get('use_sink_scalars', False),
    )
    for time in times or self.contract_times:
      with self.subTest(f'time{time}'):
        x = self.random_sequence(2, time, channels, random_mask=random_mask)
        self._verify(layer, x, test_2x_step=test_2x_step)
    return layer

  @parameterized.parameters(
      *test_utils_spec.standard_dtype_configs(expected=True),
      # Without compute_dtype, bfloat16 parameters and inputs compute in
      # bfloat16.
      dict(
          param_dtype=lambda xp: xp.bfloat16,
          input_dtype=lambda xp: xp.bfloat16,
          compute_dtype=lambda xp: None,
          expected_dtype=lambda xp: xp.bfloat16,
      ),
  )
  def test_dtypes(
      self,
      param_dtype: Any,
      input_dtype: Any,
      compute_dtype: Any,
      expected_dtype: Any,
  ):
    p_dt = self._resolve_dtype(param_dtype)
    i_dt = self._resolve_dtype(input_dtype)
    c_dt = self._resolve_dtype(compute_dtype)
    e_dt = self._resolve_dtype(expected_dtype)
    # Gradient tolerances match JAX get_grad_tols.
    if p_dt == self.xp.float32 and (c_dt is None or c_dt == self.xp.float32):
      grad_tol = 1e-5
    else:
      grad_tol = 1e-1
    for variant, kwargs in self._dtype_variants().items():
      with self.subTest(variant):
        x = self.random_sequence(2, 11, 3, random_mask=True, dtype=i_dt)
        constants = self._constants(x)
        layer = self._config(param_dtype=p_dt, compute_dtype=c_dt, **kwargs)
        layer = self.init_layer(layer.make(), x, constants=constants)
        self._assert_param_shapes(
            layer,
            x,
            input_projection=layer.config.input_projection,
            constants=constants,
        )
        self.assertEqual(
            layer.get_output_dtype(i_dt, constants=constants), e_dt
        )
        self._verify(layer, x, grad_tol=grad_tol)

  def test_bf16_mode(self):
    # With compute_dtype=None, float32 parameters cast to bfloat16 after
    # initialization (as when restoring a bfloat16 checkpoint) compute in
    # bfloat16.
    x = self.random_sequence(2, 5, 3, random_mask=True, dtype=self.xp.bfloat16)
    constants = self._constants(x)
    for variant, kwargs in self._dtype_variants().items():
      layer = self.init_layer(
          self._config(**kwargs).make(), x, constants=constants
      )
      layer = self._cast_params(layer, self.xp.bfloat16)
      with self.subTest(variant):
        y = layer.layer(x, training=False, constants=constants)
        self.assertEqual(y.dtype, self.xp.bfloat16)

  def test_query_key_value_network_supports_step(self):
    x = self.random_sequence(2, 1, 3)
    constants = self._constants(x)
    networks = dict.fromkeys(
        ('query_network', 'key_network', 'value_network'),
        self.sl.AddTimingSignal.Config(),
    )
    base = dict(num_heads=3, units_per_head=5, **self._horizon(3), **networks)
    layer = self.init_layer(self._config(**base).make(), x, constants=constants)
    self.assertTrue(layer.supports_step)

    for field_name in networks:
      with self.subTest(field_name):
        config = self._config(
            **base | {field_name: self.test_utils.NonSteppableLayer.Config()}
        )
        layer = self.init_layer(config.make(), x, constants=constants)
        # Layers that project the whole source in get_initial_state step
        # past non-steppable key and value networks.
        self.assertEqual(
            layer.supports_step,
            field_name != 'query_network' and not self.kv_networks_must_step,
        )

  @parameterized.parameters(True, False)
  def test_dropout_eval_determinism(
      self, broadcast_dropout_across_queries: bool
  ):
    x = self.random_sequence(2, 8, 3, random_mask=True)
    constants = self._constants(x)
    layer = self._config(
        num_heads=4,
        units_per_head=3,
        attention_probabilities_dropout_rate=0.99999,
        broadcast_dropout_across_queries=broadcast_dropout_across_queries,
        **self._horizon(3),
    ).make()
    layer = self.init_layer(layer, x, constants=constants)
    y = layer.layer(x, training=False, constants=constants)
    # Dropping out nearly every weight would zero the output.
    self.assertGreater(float(np.max(np.abs(np.asarray(y.values)))), 1e-4)
    self.assertSequencesClose(
        y, layer.layer(x, training=False, constants=constants)
    )

  def test_zero_length_and_all_false_mask(self):
    layer = self._config(
        num_heads=2, units_per_head=4, **self._horizon(3)
    ).make()
    x_init = self.random_sequence(2, 2, 4)
    layer = self.init_layer(layer, x_init, constants=self._constants(x_init))

    x_all_false = self.sl.Sequence(
        self.xp.zeros((2, 4, 4), dtype=self.xp.float32),
        self.xp.zeros((2, 4), dtype=self.xp.bool_),
    )
    self._verify(
        layer, x_all_false, test_gradients=False, test_receptive_field=False
    )

    x_empty = self.random_sequence(2, 0, 4, random_mask=False)
    constants = self._constants(x_empty)
    for mode, y in (
        ('layer', layer.layer(x_empty, training=False, constants=constants)),
        (
            'step',
            self._step_sequence_manually(
                layer,
                x_empty,
                constants=constants,
                stream_constants=self.streams_source,
            ),
        ),
    ):
      with self.subTest(mode):
        self.assertEqual(y.values.shape, (2, 0, 2, 4))
        self.assertEqual(y.mask.shape, (2, 0))

  def test_validation(self):
    base = self._config(**self._validation_kwargs())
    self.assertEqual(dataclasses.replace(base), base)
    x = self.random_sequence(2, 4, 3, random_mask=False)
    constants = self._constants(x)
    layer = self.init_layer(base.make(), x, constants=constants)

    # Direct Layer(config) construction behaves identically to config.make().
    layer_direct = self.init_layer(
        self._layer_cls()(base), x, constants=constants
    )
    self.assertEqual(
        layer_direct.get_output_shape((3,), constants=constants),
        layer.get_output_shape((3,), constants=constants),
    )

    # Reject non-rank-3 inputs in get_output_shape, get_initial_state, and
    # layer().
    for bad_shape in ((), (2, 3)):
      with self.assertRaises(ValueError):
        layer.get_output_shape(bad_shape, constants=constants)
      with self.assertRaises(ValueError):
        layer.get_initial_state(
            2,
            self.sl.ShapeDType(bad_shape, self.xp.float32),
            training=False,
            constants=constants,
        )
      x_bad_rank = self.sl.Sequence.from_values(
          self.xp.array(np.ones((2, 4) + bad_shape), dtype=self.xp.float32)
      )
      with self.assertRaises(ValueError):
        self.init_layer(base.make(), x_bad_rank, constants=constants).layer(
            x_bad_rank, training=False, constants=constants
        )

    # Reject bool and complex64 inputs and a non-floating compute_dtype.
    for bad_dt in (self.xp.bool_, self.xp.complex64):
      with self.assertRaises(ValueError):
        layer.get_output_dtype(bad_dt, constants=constants)
      with self.assertRaises(ValueError):
        layer.get_initial_state(
            2,
            self.sl.ShapeDType((3,), bad_dt),
            training=False,
            constants=constants,
        )
      x_bad_dt = self.sl.Sequence.from_values(
          self.xp.array(np.ones((2, 4, 3)), dtype=bad_dt)
      )
      with self.assertRaises(ValueError):
        self.init_layer(base.make(), x_bad_dt, constants=constants).layer(
            x_bad_dt, training=False, constants=constants
        )
    layer_bad_compute = self.init_layer(
        dataclasses.replace(base, compute_dtype=self.xp.int32).make(),
        x,
        bind_only=True,
    )
    with self.assertRaises(ValueError):
      layer_bad_compute.get_output_dtype(self.xp.float32, constants=constants)

    # Promote int32 inputs to the float32 parameter dtype.
    x_int = self.sl.Sequence.from_values(
        self.xp.array(np.ones((2, 4, 3)), dtype=self.xp.int32)
    )
    layer_int = self.init_layer(base.make(), x_int, constants=constants)
    self.assertEqual(
        layer_int.get_output_dtype(self.xp.int32, constants=constants),
        self.xp.float32,
    )
    y_layer = layer_int.layer(x_int, training=False, constants=constants)
    self.assertEqual(y_layer.dtype, self.xp.float32)
    y_step = self._step_sequence_manually(
        layer_int,
        x_int,
        constants=constants,
        stream_constants=self.streams_source,
    )
    self.assertEqual(y_step.dtype, self.xp.float32)

    for exc_type, overrides in (
        (ValueError, self._invalid_config_kwargs()),
        (NotImplementedError, self._unimplemented_config_kwargs()),
    ):
      for kwargs in overrides:
        with self.subTest(kwargs=kwargs), self.assertRaises(exc_type):
          self.init_layer(
              dataclasses.replace(base, **kwargs).make(), x, constants=constants
          )


class _HorizonAttentionTest(_AttentionBehaviorTest):
  """Tests shared by attention layers with past and future horizons."""

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    sep = self.sl.SeparateQueryKeyValueProjection()
    return super()._invalid_config_kwargs() + [
        dict(num_kv_heads=0, input_projection=sep),
        dict(num_kv_heads=-1, input_projection=sep),
        dict(num_kv_heads=3, input_projection=sep),
        dict(num_sink_embeddings=-1),
        dict(num_sink_embeddings=1, use_sink_scalars=True),
    ]

  @override
  def _unimplemented_config_kwargs(self) -> list[dict[str, Any]]:
    return [
        dict(num_sink_embeddings=1, use_kv_cache_ringbuffer=True),
        dict(use_sink_scalars=True, use_kv_cache_ringbuffer=True),
    ]

  @parameterized.product(
      _GQA_PROJECTION_CASES, attention_sinks=_ATTENTION_SINKS
  )
  def test_projection_config(
      self,
      proj_fn: Callable[[Any], Any],
      num_heads: int,
      num_kv_heads: int | None,
      attention_sinks: Literal['none', 'embeddings', 'scalars'],
  ):
    self._check_layer(
        times=(11,),
        random_mask=True,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        units_per_head=5,
        input_projection=proj_fn(self.sl),
        max_past_horizon=3,
        max_future_horizon=3,
        per_dim_scale=True,
        num_sink_embeddings=2 if attention_sinks == 'embeddings' else 0,
        use_sink_scalars=attention_sinks == 'scalars',
    )

  @parameterized.product(
      config=(
          dict(
              num_heads=1,
              units_per_head=2,
              max_past_horizon=3,
              max_future_horizon=0,
          ),
          dict(
              num_heads=3,
              units_per_head=5,
              max_past_horizon=3,
              max_future_horizon=0,
          ),
          dict(
              num_heads=3,
              units_per_head=5,
              max_past_horizon=3,
              max_future_horizon=2,
          ),
          dict(
              num_heads=3,
              units_per_head=5,
              max_past_horizon=3,
              max_future_horizon=5,
          ),
      ),
      random_mask=(False, True),
  )
  def test_use_kv_cache_ringbuffer(
      self, config: dict[str, Any], random_mask: bool
  ):
    self._check_layer(
        random_mask=random_mask,
        test_2x_step=False,
        per_dim_scale=True,
        use_kv_cache_ringbuffer=True,
        **config,
    )

  @parameterized.product(num_kv_heads=(1, 2), max_future_horizon=(0, 2))
  def test_use_kv_cache_ringbuffer_gqa(
      self, num_kv_heads: int, max_future_horizon: int
  ):
    self._check_layer(
        times=(1, 4, 9),
        random_mask=True,
        test_2x_step=False,
        num_heads=4,
        num_kv_heads=num_kv_heads,
        units_per_head=6,
        max_past_horizon=4,
        max_future_horizon=max_future_horizon,
        per_dim_scale=True,
        use_kv_cache_ringbuffer=True,
        input_projection=self.sl.SeparateQueryKeyValueProjection(),
    )

  def test_future_horizon_popped_query_mask_during_flush(self):
    # With max_future_horizon > 0, step outputs must carry the mask of the
    # popped (delayed) queries, not the mask of the current input step.
    max_future = 2
    layer = self._config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        max_future_horizon=max_future,
    ).make()
    mask = np.array(
        [[True, False, True, True, True], [True, True, True, False, False]]
    )
    x = self.sl.Sequence(
        self.random_sequence(2, 5, 3, random_mask=False).values,
        self.xp.array(mask, dtype=self.xp.bool_),
    ).mask_invalid()
    constants = self._constants(x)
    layer = self.init_layer(layer, x, constants=constants)
    y_layer = layer.layer(x, training=False, constants=constants)

    # Flush with max_future invalid steps: the first max_future outputs are
    # warmup (all invalid) and the rest carry mask, even where the flush
    # inputs are invalid.
    y_step = self._step_sequence_manually(
        layer,
        x.pad_time(0, max_future, valid=False),
        constants=constants,
        stream_constants=self.streams_source,
    )
    np.testing.assert_array_equal(
        np.asarray(y_step.mask),
        np.concatenate([np.zeros((2, max_future), dtype=bool), mask], axis=1),
    )
    self.assertSequencesClose(
        y_layer.mask_invalid(),
        y_step[:, max_future:].mask_invalid(),
        atol=1e-4,
        rtol=1e-4,
    )

  @parameterized.parameters(
      dict(num_sink_embeddings=1), dict(use_sink_scalars=True)
  )
  def test_zero_fully_masked_with_sinks_raises(
      self, num_sink_embeddings: int = 0, use_sink_scalars: bool = False
  ):
    layer = self._config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=2,
        zero_fully_masked=True,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
    ).make()
    x = self.random_sequence(2, 4, 3)
    constants = self._constants(x)
    with self.assertRaisesRegex(
        ValueError, 'zero_fully_masked and sink_key_logits are incompatible.'
    ):
      layer = self.init_layer(layer, x, constants=constants)
      layer.layer(x, training=False, constants=constants)


class _SelfAttentionTest(_HorizonAttentionTest):
  """Tests shared by `DotProductSelfAttention` and its local variant."""

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    return super()._invalid_config_kwargs() + [
        dict(
            num_kv_heads=2,
            input_projection=self.sl.CombinedQueryKeyValueProjection(),
        ),
    ]

  @parameterized.product(
      share_kv_projection=(False, True), attention_sinks=_ATTENTION_SINKS
  )
  def test_combined_projection_config(
      self,
      share_kv_projection: bool,
      attention_sinks: Literal['none', 'embeddings', 'scalars'],
  ):
    self._check_layer(
        times=(11,),
        random_mask=True,
        num_heads=3,
        units_per_head=5,
        input_projection=self.sl.CombinedQueryKeyValueProjection(
            share_kv_projection=share_kv_projection
        ),
        max_past_horizon=3,
        max_future_horizon=3,
        per_dim_scale=True,
        num_sink_embeddings=2 if attention_sinks == 'embeddings' else 0,
        use_sink_scalars=attention_sinks == 'scalars',
    )


class ModuleSpecTest(test_utils_spec.ModuleSpecTest):
  """Verifies backend exports against `specs._src.attention.ModuleSpec`."""

  @override
  def module_spec_pairs(self, backend_sl: specs.ModuleSpec) -> dict[Any, Any]:
    return {backend_sl: spec.ModuleSpec}


class DotProductSelfAttentionTest(_SelfAttentionTest):
  """Shared behavior tests for `DotProductSelfAttention`."""

  layer_name = 'DotProductSelfAttention'
  default_name = 'dot_product_self_attention'

  @override
  def _dtype_variants(self) -> dict[str, dict[str, Any]]:
    base = dict(num_heads=4, units_per_head=4, max_past_horizon=-1)
    return self._shared_dtype_variants(**base) | {
        'causal': base,
        'past3_future3': base | dict(max_past_horizon=3, max_future_horizon=3),
        'past0_future_unbounded': (
            base | dict(max_past_horizon=0, max_future_horizon=-1)
        ),
    }

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    return super()._invalid_config_kwargs() + [
        dict(max_past_horizon=-2),
        dict(max_future_horizon=-2),
        dict(max_past_horizon=0, max_future_horizon=0),
    ]

  @parameterized.parameters(
      # max_past_horizon > 0, max_future_horizon == 0. Steppable.
      (1, 2, 3, 0, False, 0, False),
      (1, 2, 3, 0, True, 0, False),
      (3, 5, 3, 0, False, 0, False),
      (3, 5, 3, 0, True, 0, False),
      # max_past_horizon > 0, max_future_horizon > 0. Steppable.
      (3, 5, 3, 2, False, 0, False),
      (3, 5, 3, 2, True, 0, False),
      (3, 5, 3, 5, False, 0, False),
      (3, 5, 3, 5, True, 0, False),
      # max_past_horizon == -1, max_future_horizon > 0. Not steppable.
      (3, 5, -1, 2, False, 0, False),
      (3, 5, -1, 2, True, 0, False),
      # max_past_horizon > 0, max_future_horizon == -1. Not steppable.
      (3, 5, 3, -1, False, 0, False),
      (3, 5, 3, -1, True, 0, False),
      # max_past_horizon == -1, max_future_horizon == -1. Not steppable.
      (3, 5, -1, -1, False, 0, False),
      (3, 5, -1, -1, True, 0, False),
      # max_past_horizon > 0, max_future_horizon > 0, with attention sinks.
      (3, 5, 3, 2, False, 1, False),
      (3, 5, 3, 2, True, 1, False),
      (3, 5, 3, 2, False, 0, True),
      (3, 5, 3, 2, True, 0, True),
  )
  def test_dot_product_self_attention(
      self,
      num_heads: int,
      units_per_head: int,
      max_past_horizon: int,
      max_future_horizon: int,
      random_mask: bool,
      num_sink_embeddings: int,
      use_sink_scalars: bool,
  ):
    self._check_layer(
        random_mask=random_mask,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        per_dim_scale=True,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
    )

  @parameterized.product(
      # (num_heads, units_per_head, max_past_horizon, max_future_horizon).
      config=(
          (1, 2, 3, 0),
          (3, 6, 3, 0),
          (3, 6, 3, 2),
          (3, 6, -1, 2),
          (3, 6, 3, -1),
          (3, 6, -1, -1),
      ),
      random_mask=(False, True),
  )
  def test_rotary_positional_encoding(
      self, config: tuple[int, int, int, int], random_mask: bool
  ):
    num_heads, units_per_head, past, future = config
    self._check_layer(
        random_mask=random_mask,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=past,
        max_future_horizon=future,
        per_dim_scale=True,
        query_network=self._rope(),
        key_network=self._rope(),
        value_network=self._rope(),
    )

  def test_receptive_field_per_step_literals(self):
    cases = [
        (3, 0, {0: (-3, 0)}),
        (4, 2, {0: (-4, 2)}),
        (-1, 0, {0: (-math.inf, 0)}),
        (0, -1, {0: (0, math.inf)}),
        (-1, -1, {0: (-math.inf, math.inf)}),
    ]
    for past, future, expected in cases:
      with self.subTest(past=past, future=future):
        layer = self.sl.DotProductSelfAttention.Config(
            num_heads=2,
            units_per_head=4,
            max_past_horizon=past,
            max_future_horizon=future,
        ).make()
        self.assertEqual(layer.receptive_field_per_step, expected)

  def test_zero_fully_masked(self):
    x_vals = self.xp.array(np.ones((1, 4, 2)), dtype=self.xp.float32)
    # Timestep 0 is invalid; with causal attention (future=0), query 0 sees zero
    # valid keys, whereas queries 1..3 see valid keys.
    x_mask = self.xp.array([[False, True, True, True]], dtype=self.xp.bool_)
    x = self.sl.Sequence(x_vals, x_mask).mask_invalid()

    def make(zero_fully_masked: bool) -> Any:
      layer = self.sl.DotProductSelfAttention.Config(
          num_heads=1,
          units_per_head=2,
          max_past_horizon=4,
          max_future_horizon=0,
          input_projection=self.sl.CombinedQueryKeyValueProjection(
              qkv_kernel_init=self.sl.initializers.ones_init()
          ),
          zero_fully_masked=zero_fully_masked,
      ).make()
      return self.init_layer(layer, x)

    l_zero = make(zero_fully_masked=True)
    for y in (
        l_zero.layer(x, training=False),
        self._step_sequence_manually(l_zero, x),
    ):
      np.testing.assert_allclose(np.asarray(y.values[:, 0]), 0.0, atol=1e-6)
      np.testing.assert_allclose(np.asarray(y.values[:, 1:]), 2.0, atol=1e-5)

    # Negative control: with zero_fully_masked=False, query 0 sees all 4 keys
    # masked in layer mode (t=0 invalid, t=1..3 future-masked) and uniformly
    # averages values [0.0, 2.0, 2.0, 2.0] -> 1.5.
    y_nonzero = make(zero_fully_masked=False).layer(x, training=False)
    np.testing.assert_allclose(
        np.asarray(y_nonzero.values[:, 0]), 1.5, atol=1e-5
    )

  def test_step_combines_key_and_value_network_masks(self):
    # Projection is all-ones: input scalar [100.0, 1.0, 2.0] maps to Q=K=V.
    # key_network masks index 0 of each stepped chunk while leaving
    # value_network valid, so step([100.0, 1.0]) followed by step([2.0]) leaves
    # only t=1 (value 1.0) valid in the KV buffer -> exact context = 1.0.
    def mask_first_timestep(seq: Any) -> Any:
      if seq.shape[1] == 0:
        return seq
      new_mask = self.xp.concatenate(
          [
              self.xp.zeros(seq.mask[:, :1].shape, dtype=self.xp.bool_),
              seq.mask[:, 1:],
          ],
          axis=1,
      )
      return self.sl.Sequence(seq.values, new_mask)

    ones_proj = self.sl.CombinedQueryKeyValueProjection(
        qkv_kernel_init=self.sl.initializers.ones_init()
    )
    key_masker = self.sl.Lambda.Config(
        fn=mask_first_timestep, sequence_input=True
    )
    l = self.sl.DotProductSelfAttention.Config(
        num_heads=1,
        units_per_head=1,
        max_past_horizon=4,
        max_future_horizon=0,
        query_scale=1.0,
        input_projection=ones_proj,
        key_network=key_masker,
    ).make()
    vals = self.xp.array([[[100.0], [1.0], [2.0]]], dtype=self.xp.float32)
    mask = self.xp.array(np.ones((1, 3)), dtype=self.xp.bool_)
    x = self.sl.Sequence(vals, mask)
    l = self.init_layer(l, x)

    state = l.get_initial_state(1, x.channel_spec, training=False)
    _, state = l.step(x[:, :2], state, training=False)
    y_last, _ = l.step(x[:, 2:], state, training=False)
    np.testing.assert_allclose(
        np.asarray(y_last.values),
        np.array([[[[1.0]]]], dtype=np.float32),
        atol=1e-5,
    )

  def test_gqa_numpy_oracle(self):
    # Independent NumPy softmax oracle for Grouped Query Attention (num_heads=4,
    # num_kv_heads=2, units_per_head=2, causal horizon=2).
    rng = np.random.default_rng(1234)
    q_w = rng.standard_normal((3, 4, 2)).astype(np.float32)
    k_w = rng.standard_normal((3, 2, 2)).astype(np.float32)
    v_w = rng.standard_normal((3, 2, 2)).astype(np.float32)

    def make_init(arr: np.ndarray):
      def _init(*args: Any, **kwargs: Any) -> Any:
        # JAX passes (key, shape, dtype); MLX passes (key, shape, dtype) where
        # shape is 2-D (in, out) on MLX vs 3-D (in, heads, dim) on JAX.
        shape = args[1]
        dtype = (
            args[2] if len(args) > 2 else kwargs.get('dtype', self.xp.float32)
        )
        return self.xp.array(arr.reshape(shape), dtype=dtype)

      return _init

    proj = self.sl.SeparateQueryKeyValueProjection(
        q_kernel_init=make_init(q_w),
        k_kernel_init=make_init(k_w),
        v_kernel_init=make_init(v_w),
    )
    l_gqa = self.sl.DotProductSelfAttention.Config(
        num_heads=4,
        num_kv_heads=2,
        units_per_head=2,
        max_past_horizon=2,
        max_future_horizon=0,
        input_projection=proj,
    ).make()

    x_np = rng.standard_normal((2, 5, 3)).astype(np.float32)
    mask_np = np.array(
        [[True, True, False, True, True], [True, False, True, True, True]],
        dtype=bool,
    )
    x_np_masked = np.where(mask_np[:, :, None], x_np, 0.0)
    x = self.sl.Sequence(
        self.xp.array(x_np_masked, dtype=self.xp.float32),
        self.xp.array(mask_np, dtype=self.xp.bool_),
    )
    l_gqa = self.init_layer(l_gqa, x)
    y_layer = l_gqa.layer(x, training=False)
    y_step = self._step_sequence_manually(l_gqa, x)

    # Pure-NumPy reference with KV heads repeated 2x -> 4 heads.
    q_ref = np.einsum('btc,cnh->btnh', x_np_masked, q_w) / np.sqrt(2.0)
    k_ref = np.repeat(np.einsum('btc,ckh->btkh', x_np_masked, k_w), 2, axis=2)
    v_ref = np.repeat(np.einsum('btc,ckh->btkh', x_np_masked, v_w), 2, axis=2)
    v_ref = np.where(mask_np[:, :, None, None], v_ref, 0.0)
    logits = np.einsum('binh,bjnh->bnij', q_ref, k_ref)
    idx = np.arange(5)
    vis = ((idx[:, None] - idx[None, :]) >= 0) & (
        (idx[:, None] - idx[None, :]) <= 2
    )
    full_vis = mask_np[:, None, None, :] & vis[None, None, :, :]
    logits_masked = np.where(full_vis, logits, -1e9)
    logits_max = np.max(logits_masked, axis=-1, keepdims=True)
    probs = np.exp(logits_masked - logits_max)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ctx_ref = np.einsum('bnij,bjnh->binh', probs, v_ref)
    ctx_ref = np.where(mask_np[:, :, None, None], ctx_ref, 0.0)

    np.testing.assert_allclose(
        np.asarray(y_layer.mask_invalid().values), ctx_ref, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(y_step.mask_invalid().values), ctx_ref, atol=1e-5, rtol=1e-5
    )

  def test_emits(self):
    max_past_horizon = 10
    x = self.random_sequence(2, 15, 11)
    layer = self.sl.DotProductSelfAttention.Config(
        num_heads=3, units_per_head=5, max_past_horizon=max_past_horizon
    ).make()
    layer = self.init_layer(layer, x)

    y_emit, emits = layer.layer_with_emits(x, training=False)
    self.assertSequencesClose(y_emit, layer.layer(x, training=False))
    self.assertEqual(emits.probabilities.shape, (2, 15, 3, 15))

    # Step probabilities cover the KV buffer followed by the step's own keys.
    x = x[:, :3]
    state = layer.get_initial_state(2, x.channel_spec, training=False)
    y_step_emit, _, step_emits = layer.step_with_emits(x, state, training=False)
    self.assertSequencesClose(
        y_step_emit, layer.step(x, state, training=False)[0]
    )
    self.assertEqual(
        step_emits.probabilities.shape, (2, 3, 3, 3 + max_past_horizon)
    )

  def test_soft_cap_zero_and_projection_replace(self):
    for proj in (
        self.sl.CombinedQueryKeyValueProjection(),
        self.sl.SeparateQueryKeyValueProjection(),
        self.sl.QueryAndKeyValueProjection(),
        self.sl.QueryAndSharedKeyValueProjection(),
    ):
      self.assertEqual(dataclasses.replace(proj), proj)

    # Soft cap 0.0 is treated as disabled without producing NaNs.
    x = self.random_sequence(2, 4, 3, random_mask=False)
    layer = self.sl.DotProductSelfAttention.Config(
        num_heads=4,
        units_per_head=4,
        max_past_horizon=4,
        attention_logits_soft_cap=0.0,
    ).make()
    y = self.init_layer(layer, x).layer(x, training=False)
    self.assertFalse(bool(np.isnan(np.asarray(y.values)).any()))


class LocalDotProductSelfAttentionTest(_SelfAttentionTest):
  """Shared behavior tests for `LocalDotProductSelfAttention`."""

  layer_name = 'LocalDotProductSelfAttention'
  default_name = 'local_dot_product_self_attention'

  @override
  def _config(self, **kwargs: Any) -> Any:
    return super()._config(**_with_default_block_size(kwargs))

  @override
  def _dtype_variants(self) -> dict[str, dict[str, Any]]:
    base = dict(
        num_heads=3,
        units_per_head=4,
        block_size=1,
        max_past_horizon=3,
        max_future_horizon=3,
    )
    return self._shared_dtype_variants(**base) | {
        'past2_future0': base | dict(max_past_horizon=2, max_future_horizon=0),
        'block3': base | dict(block_size=3),
    }

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    return super()._invalid_config_kwargs() + [
        dict(block_size=0),
        dict(block_size=-1),
        dict(max_past_horizon=0),
        dict(max_future_horizon=-1),
    ]

  @parameterized.parameters(
      (1, 2, 3, 0, False, 0, False),
      (1, 2, 3, 0, True, 0, False),
      (3, 5, 3, 0, False, 0, False),
      (3, 5, 3, 0, True, 0, False),
      (3, 5, 3, 2, False, 0, False),
      (3, 5, 3, 2, True, 0, False),
      (3, 5, 3, 5, False, 0, False),
      (3, 5, 3, 5, True, 0, False),
      (3, 5, 3, 2, False, 1, False),
      (3, 5, 3, 2, True, 1, False),
      (3, 5, 3, 2, False, 0, True),
      (3, 5, 3, 2, True, 0, True),
  )
  def test_local_dot_product_self_attention(
      self,
      num_heads: int,
      units_per_head: int,
      max_past_horizon: int,
      max_future_horizon: int,
      random_mask: bool,
      num_sink_embeddings: int,
      use_sink_scalars: bool,
  ):
    self._check_layer(
        random_mask=random_mask,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        per_dim_scale=True,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
    )

  @parameterized.product(
      # (num_heads, units_per_head, max_future_horizon).
      config=((1, 2, 0), (3, 6, 0), (3, 6, 2), (3, 6, 5)),
      random_mask=(False, True),
  )
  def test_rotary_positional_encoding(
      self, config: tuple[int, int, int], random_mask: bool
  ):
    num_heads, units_per_head, future = config
    self._check_layer(
        random_mask=random_mask,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=3,
        max_future_horizon=future,
        per_dim_scale=True,
        query_network=self._rope(),
        key_network=self._rope(),
        value_network=self._rope(),
    )

  def test_experimental_attention_probabilities_dropout_config(self):
    dropout_config = self.sl.Dropout.Config(rate=0.5)
    layer = self.sl.LocalDotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        block_size=2,
        max_past_horizon=4,
        experimental_attention_probabilities_dropout_config=dropout_config,
        name='local_dot_product_self_attention_dropout_config',
    ).make()
    x = self.random_sequence(2, 8, 8)
    layer = self.init_layer(layer, x)
    self.verify_contract(layer, x, training=False, atol=1e-4, rtol=1e-4)

  def test_config_positional_and_required_fields(self):
    # Positional order: (num_heads, units_per_head, block_size,
    # max_past_horizon).
    config = self.sl.LocalDotProductSelfAttention.Config(2, 4, 3, 5)
    self.assertEqual(config.num_heads, 2)
    self.assertEqual(config.units_per_head, 4)
    self.assertEqual(config.block_size, 3)
    self.assertEqual(config.max_past_horizon, 5)
    self.assertEqual(config.make().receptive_field_per_step, {0: (-5, 0)})

    with self.assertRaises(TypeError):
      # Missing required block_size.
      getattr(self.sl.LocalDotProductSelfAttention, 'Config')(
          num_heads=2, units_per_head=4, max_past_horizon=5
      )

  def test_emits(self):
    x = self.random_sequence(2, 11, 6, random_mask=True)
    for num_sink_embeddings, use_sink_scalars, num_sinks in (
        (0, False, 0),
        (2, False, 2),
        (0, True, 1),
    ):
      with self.subTest(
          num_sink_embeddings=num_sink_embeddings,
          use_sink_scalars=use_sink_scalars,
      ):
        layer = self.sl.LocalDotProductSelfAttention.Config(
            num_heads=3,
            units_per_head=4,
            block_size=3,
            max_past_horizon=4,
            max_future_horizon=2,
            num_sink_embeddings=num_sink_embeddings,
            use_sink_scalars=use_sink_scalars,
        ).make()
        layer = self.init_layer(layer, x)
        y_emit, emits = layer.layer_with_emits(x, training=False)
        self.assertSequencesClose(y_emit, layer.layer(x, training=False))
        # Window width W = max_past_horizon + block_size + max_future_horizon
        # = 4 + 3 + 2 = 9, plus num_sinks.
        self.assertEqual(emits.probabilities.shape, (2, 11, 3, 9 + num_sinks))
        np.testing.assert_array_equal(
            np.asarray(emits.probabilities.mask), np.asarray(x.mask)
        )


class DotProductAttentionTest(_AttentionBehaviorTest):
  """Shared behavior tests for `DotProductAttention`."""

  layer_name = 'DotProductAttention'
  default_name = 'dot_product_attention'
  has_horizons = False
  kv_networks_must_step = False
  contract_times = (11, 12)

  @override
  def _config(self, **kwargs: Any) -> Any:
    return super()._config(**{'source_name': 'source'} | kwargs)

  @override
  def _constants(self, x: Any) -> dict[str, Any]:
    """Returns a 2-channel source of 11 frames with random lengths.

    Every source has a valid frame, so outputs depend on the queries, which
    the receptive field check in `verify_contract` requires.
    """
    source = self.random_sequence(
        x.shape[0], 11, 2, dtype=x.dtype, low_length=1
    )
    return {'source': source}

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    return super()._invalid_config_kwargs() + [
        dict(source_name=''),
        dict(input_projection=self.sl.CombinedQueryKeyValueProjection()),
    ]

  @parameterized.parameters((1, 2), (3, 5))
  def test_dot_product_attention(self, num_heads: int, units_per_head: int):
    layer = self._check_layer(
        num_heads=num_heads, units_per_head=units_per_head, per_dim_scale=True
    )
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})

  @parameterized.parameters((1, 2), (3, 6))
  def test_rotary_positional_encoding(
      self, num_heads: int, units_per_head: int
  ):
    self._check_layer(
        num_heads=num_heads,
        units_per_head=units_per_head,
        query_network=self._rope(),
        key_network=self._rope(),
        value_network=self._rope(),
    )

  @parameterized.named_parameters(*_CROSS_PROJECTIONS)
  def test_projection_config(self, proj_fn: Callable[[Any], Any]):
    self._check_layer(
        times=(10,),
        num_heads=3,
        units_per_head=5,
        input_projection=proj_fn(self.sl),
        per_dim_scale=True,
    )

  def test_zero_fully_masked(self):
    src_masked = self.sl.Sequence(
        self.random_sequence(2, 5, 3, random_mask=False).values,
        self.xp.zeros((2, 5), dtype=self.xp.bool_),
    )
    constants = {'source': src_masked}
    x = self.random_sequence(2, 4, 3, random_lengths=False)
    # With all 5 source frames masked, zero_fully_masked zeroes the attention
    # probabilities and outputs; otherwise softmax spreads the probabilities
    # uniformly as 1 / 5.
    for zero_fully_masked, expected_probs in ((True, 0.0), (False, 0.2)):
      with self.subTest(zero_fully_masked=zero_fully_masked):
        layer = self._config(
            num_heads=2,
            units_per_head=4,
            zero_fully_masked=zero_fully_masked,
        ).make()
        layer = self.init_layer(layer, x, constants=constants)
        y, emits = layer.layer_with_emits(
            x, training=False, constants=constants
        )
        np.testing.assert_allclose(
            np.asarray(emits.probabilities_by_source['source'].values),
            expected_probs,
            atol=1e-6,
        )
        y_step = self._step_sequence_manually(layer, x, constants=constants)
        self.assertSequencesClose(y, y_step)
        if zero_fully_masked:
          np.testing.assert_allclose(np.asarray(y.values), 0.0, atol=1e-6)

  def test_invalid_source_raises(self):
    x = self.random_sequence(2, 4, 3, random_mask=False)
    layer = self.init_layer(
        self._config(num_heads=2, units_per_head=4).make(),
        x,
        constants=self._constants(x),
    )
    # Reject a missing source and non-Sequence, non-rank-3, bool, and
    # complex64 sources.
    for constants in (
        {},
        {'source': self.xp.array(np.ones((2, 5, 3)), dtype=self.xp.float32)},
        {
            'source': self.sl.Sequence.from_values(
                self.xp.array(np.ones((2, 5)), dtype=self.xp.float32)
            )
        },
        {
            'source': self.sl.Sequence.from_values(
                self.xp.array(np.ones((2, 5, 3)), dtype=self.xp.bool_)
            )
        },
        {
            'source': self.sl.Sequence.from_values(
                self.xp.array(np.ones((2, 5, 3)), dtype=self.xp.complex64)
            )
        },
    ):
      with self.subTest(constants=constants), self.assertRaises(ValueError):
        layer.layer(x, training=False, constants=constants)

  def test_emits(self):
    x = self.random_sequence(2, 7, 3)
    constants = self._constants(x)
    layer = self._config(num_heads=3, units_per_head=5).make()
    layer = self.init_layer(layer, x, constants=constants)

    y_emit, emits = layer.layer_with_emits(
        x, training=False, constants=constants
    )
    self.assertSequencesClose(
        y_emit, layer.layer(x, training=False, constants=constants)
    )
    self.assertEqual(
        emits.probabilities_by_source['source'].shape, (2, 7, 3, 11)
    )

    x = x[:, :3]
    state = layer.get_initial_state(
        2, x.channel_spec, training=False, constants=constants
    )
    y_step_emit, _, step_emits = layer.step_with_emits(
        x, state, training=False, constants=constants
    )
    self.assertSequencesClose(
        y_step_emit,
        layer.step(x, state, training=False, constants=constants)[0],
    )
    self.assertEqual(
        step_emits.probabilities_by_source['source'].shape, (2, 3, 3, 11)
    )


class _BaseStreamingAttentionTest(_HorizonAttentionTest):
  """Tests shared by `Streaming` and `StreamingLocal` attention."""

  streams_source = True
  contract_times = (11, 12)

  @override
  def _config(self, **kwargs: Any) -> Any:
    return super()._config(**{'source_name': 'source'} | kwargs)

  @override
  def _constants(self, x: Any) -> dict[str, Any]:
    """Returns a 2-channel source sharing `x`'s length and mask."""
    batch_size, time = x.shape[:2]
    values = self.random_sequence(
        batch_size, time, 2, random_lengths=False, dtype=x.dtype
    ).values
    return {'source': self.sl.Sequence(values, x.mask).mask_invalid()}

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    return super()._invalid_config_kwargs() + [
        dict(source_name=''),
        dict(input_projection=self.sl.CombinedQueryKeyValueProjection()),
        dict(max_past_horizon=0),
        dict(max_future_horizon=-1),
    ]

  @parameterized.parameters(
      (1, 2, 3, 0, 0, False),
      (3, 5, 3, 0, 0, False),
      (3, 5, 3, 2, 0, False),
      (3, 5, 3, 5, 0, False),
      (3, 5, 3, 5, 1, False),
      (3, 5, 3, 5, 0, True),
  )
  def test_streaming_attention(
      self,
      num_heads: int,
      units_per_head: int,
      max_past_horizon: int,
      max_future_horizon: int,
      num_sink_embeddings: int,
      use_sink_scalars: bool,
  ):
    layer = self._check_layer(
        random_mask=True,
        num_heads=num_heads,
        units_per_head=units_per_head,
        max_past_horizon=max_past_horizon,
        max_future_horizon=max_future_horizon,
        per_dim_scale=True,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
    )
    self.assertEqual(layer.receptive_field_per_step, {0: (0, 0)})

  @parameterized.parameters(True, False)
  def test_no_query_delay_buffer(self, use_rope: bool):
    max_future_horizon = 3
    if use_rope:
      rope = self.sl.ApplyRotaryPositionalEncoding.Config(
          max_wavelength=10000.0,
          only_advance_position_for_valid_timesteps=True,
          positions_in_at_least_fp32=False,
      )
      networks = dict(query_network=rope, key_network=rope)
    else:
      networks = {}
    layer = self._config(
        num_heads=3,
        units_per_head=6,
        max_past_horizon=2,
        max_future_horizon=max_future_horizon,
        use_query_delay_buffer=False,
        **networks,
    ).make()
    x = self.random_sequence(2, 16, 3, random_mask=True)
    constants = self._constants(x)
    layer = self.init_layer(layer, x, constants=constants)
    self.assertTrue(layer.supports_step)
    self.assertEqual(layer.input_latency, 0)
    self.assertEqual(layer.output_latency, 0)

    # Without the query delay buffer, the caller delays the queries by
    # max_future_horizon steps while the source streams undelayed.
    y_layer = layer.layer(x, training=False, constants=constants)
    y_step = self._step_sequence_manually(
        layer,
        x.pad_time(max_future_horizon, 0, valid=False),
        constants=constants,
        stream_constants=True,
    )
    self.assertSequencesClose(
        y_layer.mask_invalid(),
        y_step[:, max_future_horizon:].mask_invalid(),
    )

  def test_source_dtypes(self):
    x = self.random_sequence(2, 4, 3, random_mask=False)
    constants = self._constants(x)
    config = self._config(num_heads=4, units_per_head=4, max_past_horizon=3)

    # A float32 source keeps the bfloat16 output dtype in layer and step modes.
    x_bf16 = self.random_sequence(
        2, 4, 3, random_mask=False, dtype=self.xp.bfloat16
    )
    layer = self.init_layer(
        dataclasses.replace(config, param_dtype=self.xp.bfloat16).make(),
        x_bf16,
        constants=constants,
    )
    y = layer.layer(x_bf16, training=False, constants=constants)
    self.assertEqual(y.dtype, self.xp.bfloat16)
    y_step = self._step_sequence_manually(
        layer, x_bf16, constants=constants, stream_constants=True
    )
    self.assertEqual(y_step.dtype, self.xp.bfloat16)

    for bad_dt in (self.xp.bool_, self.xp.complex64):
      bad_constants = {
          'source': self.sl.Sequence.from_values(
              self.xp.array(np.ones((2, 4, 3)), dtype=bad_dt)
          )
      }
      with self.subTest(bad_dt=bad_dt), self.assertRaises(ValueError):
        layer = self.init_layer(config.make(), x, constants=bad_constants)
        layer.layer(x, training=False, constants=bad_constants)


class StreamingDotProductAttentionTest(_BaseStreamingAttentionTest):
  """Shared behavior tests for `StreamingDotProductAttention`."""

  layer_name = 'StreamingDotProductAttention'
  default_name = 'streaming_dot_product_attention'

  def test_config_rejects_block_size_and_requires_max_past_horizon(self):
    config = self.sl.StreamingDotProductAttention.Config('src', 2, 4, 3)
    self.assertEqual(config.max_past_horizon, 3)

    with self.assertRaises(TypeError):
      getattr(self.sl.StreamingDotProductAttention, 'Config')(
          source_name='src', num_heads=2, units_per_head=4
      )
    with self.assertRaises(TypeError):
      getattr(self.sl.StreamingDotProductAttention, 'Config')(
          source_name='src',
          num_heads=2,
          units_per_head=4,
          max_past_horizon=3,
          block_size=2,
      )


class StreamingLocalDotProductAttentionTest(_BaseStreamingAttentionTest):
  """Shared behavior tests for `StreamingLocalDotProductAttention`."""

  layer_name = 'StreamingLocalDotProductAttention'
  default_name = 'streaming_local_dot_product_attention'

  @override
  def _config(self, **kwargs: Any) -> Any:
    return super()._config(**_with_default_block_size(kwargs))

  @override
  def _invalid_config_kwargs(self) -> list[dict[str, Any]]:
    return super()._invalid_config_kwargs() + [
        dict(block_size=0),
        dict(block_size=-1),
    ]

  def test_config_requires_block_size_in_fourth_slot(self):
    config = self.sl.StreamingLocalDotProductAttention.Config('src', 2, 4, 3, 5)
    self.assertEqual(config.block_size, 3)
    self.assertEqual(config.max_past_horizon, 5)

    with self.assertRaises(TypeError):
      getattr(self.sl.StreamingLocalDotProductAttention, 'Config')(
          source_name='src',
          num_heads=2,
          units_per_head=4,
          max_past_horizon=5,
      )

  def test_emits(self):
    x = self.random_sequence(2, 11, 3, random_mask=True)
    constants = self._constants(x)
    for num_sink_embeddings, use_sink_scalars, num_sinks in (
        (0, False, 0),
        (2, False, 2),
        (0, True, 1),
    ):
      with self.subTest(
          num_sink_embeddings=num_sink_embeddings,
          use_sink_scalars=use_sink_scalars,
      ):
        layer = self.sl.StreamingLocalDotProductAttention.Config(
            source_name='source',
            num_heads=3,
            units_per_head=4,
            block_size=3,
            max_past_horizon=4,
            max_future_horizon=2,
            num_sink_embeddings=num_sink_embeddings,
            use_sink_scalars=use_sink_scalars,
        ).make()
        layer = self.init_layer(layer, x, constants=constants)
        y_emit, emits = layer.layer_with_emits(
            x, training=False, constants=constants
        )
        self.assertSequencesClose(
            y_emit, layer.layer(x, training=False, constants=constants)
        )
        probs = emits.probabilities_by_source['source']
        self.assertEqual(probs.shape, (2, 11, 3, 9 + num_sinks))
        np.testing.assert_array_equal(
            np.asarray(probs.mask), np.asarray(x.mask)
        )
