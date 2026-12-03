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
"""Cross-backend numerical tests: JAX (Linen) vs MLX.

Verifies that both backends produce numerically identical outputs for all
ported layer types when initialised from the same random Linen parameters.
"""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import mlx.core as mx
import numpy as np
from sequence_layers.jax._src import types as jax_types
from sequence_layers.mlx import basic_types as bt
from sequence_layers.mlx import export
from sequence_layers.mlx import weight_converter

Sequence = bt.Sequence
ShapeDType = bt.ShapeDType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compare_stateless_float(
    test_case,
    config,
    input_shape,
    *,
    batch_size=2,
    time=8,
    atol=1e-5,
    rtol=1e-5,
    seed=42,
):
  """Compare a stateless layer that requires no parameters (float inputs)."""
  rng = np.random.RandomState(seed)
  values = rng.randn(batch_size, time, *input_shape).astype(np.float32)
  mask = np.ones((batch_size, time), dtype=bool)

  # JAX.
  jax_model = config.make()
  x_jax = jax_types.Sequence(
      jnp.array(values), jnp.array(mask, dtype=jnp.bool_)
  )
  variables = jax_model.init(jax.random.PRNGKey(0), x_jax, training=False)
  jax_out = np.array(jax_model.apply(variables, x_jax, training=False).values)

  # MLX.
  mlx_model = config.make(backend='mlx')
  x_mx = Sequence(mx.array(values), mx.array(mask, dtype=mx.bool_))
  mlx_out = np.array(mlx_model.layer(x_mx, training=False).values)

  np.testing.assert_allclose(
      mlx_out,
      jax_out,
      atol=atol,
      rtol=rtol,
      err_msg=f'{config.__class__.__qualname__}: outputs differ',
  )


def _compare_parametric_float(
    test_case,
    config,
    input_shape,
    *,
    batch_size=2,
    time=8,
    atol=1e-5,
    rtol=1e-5,
    seed=42,
):
  """Compare a parametric layer with float inputs (Conv, Dense, Norm, etc.)."""
  rng = np.random.RandomState(seed)
  values = rng.randn(batch_size, time, *input_shape).astype(np.float32)
  mask = np.ones((batch_size, time), dtype=bool)

  # JAX: init + run.
  jax_model = config.make()
  x_jax = jax_types.Sequence(
      jnp.array(values), jnp.array(mask, dtype=jnp.bool_)
  )
  variables = jax_model.init(jax.random.PRNGKey(0), x_jax, training=False)
  jax_params = variables['params']
  jax_out = np.array(
      jax_model.apply({'params': jax_params}, x_jax, training=False).values
  )

  # MLX: create, load weights, run.
  mlx_model = config.make(backend='mlx')
  weight_converter.load_linen_params(
      mlx_model,
      jax_params,
      config,
      input_spec=ShapeDType(input_shape, mx.float32),
  )
  x_mx = Sequence(mx.array(values), mx.array(mask, dtype=mx.bool_))
  mlx_out = np.array(mlx_model.layer(x_mx, training=False).values)

  np.testing.assert_allclose(
      mlx_out,
      jax_out,
      atol=atol,
      rtol=rtol,
      err_msg=f'{config.__class__.__qualname__}: outputs differ',
  )


# ---------------------------------------------------------------------------
# Test Classes
# ---------------------------------------------------------------------------


def _compare_step_mode(
    test_case,
    config,
    input_shape,
    *,
    batch_size=1,
    num_steps=6,
    block_size=1,
    atol=1e-5,
    rtol=1e-5,
    seed=42,
    constants_fn=None,
    stream_constants_fn=None,
):
  """Compare JAX and MLX step-by-step outputs with shared weights.

  Args:
    test_case: A TestCase instance.
    config: A SequenceLayerConfig.
    input_shape: Channel shape, e.g. (8,).
    batch_size: Batch dimension.
    num_steps: Number of step invocations.
    block_size: Number of timesteps per step. Must match the layer's block_size
      for layers that require it (e.g. Frame, OverlapAdd).
    atol: Absolute tolerance.
    rtol: Relative tolerance.
    seed: Random seed.
    constants_fn: For static cross-attention. Returns (jax_constants,
      mlx_constants) given (batch_size, rng).
    stream_constants_fn: For streaming cross-attention. Returns (jax_constants,
      mlx_constants) given (batch_size, time, rng). Each has shape [batch, time,
      features]. Will be sliced per step.
  """
  rng = np.random.RandomState(seed)
  step_values = [
      rng.randn(batch_size, block_size, *input_shape).astype(np.float32)
      for _ in range(num_steps)
  ]
  step_masks = [
      np.ones((batch_size, block_size), dtype=bool) for _ in range(num_steps)
  ]
  total_time = num_steps * block_size

  jax_constants = None
  mlx_constants = None
  jax_stream_constants = None
  mlx_stream_constants = None

  if constants_fn is not None:
    jax_constants, mlx_constants = constants_fn(batch_size, rng)

  if stream_constants_fn is not None:
    jax_stream_constants, mlx_stream_constants = stream_constants_fn(
        batch_size, total_time, rng
    )

  # --- JAX init + step ---
  jax_model = config.make()
  # Init with a full sequence to get params.
  full_values = np.concatenate(step_values, axis=1)
  full_mask = np.ones((batch_size, total_time), dtype=bool)
  x_init = jax_types.Sequence(
      jnp.array(full_values), jnp.array(full_mask, dtype=jnp.bool_)
  )
  init_constants = jax_constants
  if init_constants is None and jax_stream_constants is not None:
    init_constants = jax_stream_constants
  variables = jax_model.init(
      jax.random.PRNGKey(0),
      x_init,
      training=False,
      constants=init_constants,
  )
  jax_params = variables.get('params', {})
  jax_variables = {'params': jax_params} if jax_params else variables

  jax_spec = jax.ShapeDtypeStruct(input_shape, jnp.float32)
  jax_state = jax_model.apply(
      jax_variables,
      batch_size,
      jax_spec,
      training=False,
      constants=init_constants,
      method=jax_model.get_initial_state,
  )

  jax_outputs = []
  for i in range(num_steps):
    x_jax = jax_types.Sequence(
        jnp.array(step_values[i]),
        jnp.array(step_masks[i], dtype=jnp.bool_),
    )
    step_c = jax_constants
    if jax_stream_constants is not None:
      s = i * block_size
      e = s + block_size
      step_c = {
          k: jax_types.Sequence(v.values[:, s:e], v.mask[:, s:e])
          for k, v in jax_stream_constants.items()
      }
    y_jax, jax_state = jax_model.apply(
        jax_variables,
        x_jax,
        jax_state,
        training=False,
        constants=step_c,
        method=jax_model.step,
    )
    jax_outputs.append(np.array(y_jax.values))

  # --- MLX init + step ---
  mlx_model = config.make(backend='mlx')
  mlx_init_constants = mlx_constants
  if mlx_init_constants is None and mlx_stream_constants is not None:
    mlx_init_constants = mlx_stream_constants
  if jax_params:
    weight_converter.load_linen_params(
        mlx_model,
        jax_params,
        config,
        input_spec=ShapeDType(input_shape, mx.float32),
        constants=mlx_init_constants,
    )
  # Skip _materialize_deferred for param-less layers — no deferred weights.

  mlx_spec = ShapeDType(input_shape, mx.float32)
  # Slice stream constants to time=1 for get_initial_state.
  state_constants = mlx_constants
  if mlx_stream_constants is not None:
    state_constants = {
        k: Sequence(v.values[:, :1], v.mask[:, :1])
        for k, v in mlx_stream_constants.items()
    }
  mlx_state = mlx_model.get_initial_state(
      batch_size,
      mlx_spec,
      training=False,
      constants=state_constants,
  )

  mlx_outputs = []
  for i in range(num_steps):
    x_mx = Sequence(
        mx.array(step_values[i]),
        mx.array(step_masks[i], dtype=mx.bool_),
    )
    step_c = mlx_constants
    if mlx_stream_constants is not None:
      s = i * block_size
      e = s + block_size
      step_c = {
          k: Sequence(v.values[:, s:e], v.mask[:, s:e])
          for k, v in mlx_stream_constants.items()
      }
    y_mx, mlx_state = mlx_model.step(
        x_mx, mlx_state, training=False, constants=step_c
    )
    mx.eval(y_mx.values)
    mlx_outputs.append(np.array(y_mx.values))

  # --- Compare ---
  for i, (jax_out, mlx_out) in enumerate(zip(jax_outputs, mlx_outputs)):
    np.testing.assert_allclose(
        mlx_out,
        jax_out,
        atol=atol,
        rtol=rtol,
        err_msg=f'{config.__class__.__qualname__} step {i}: outputs differ',
    )


def _compare_parametric_float_masked(
    test_case,
    config,
    input_shape,
    *,
    batch_size=2,
    time=8,
    atol=1e-5,
    rtol=1e-5,
    seed=42,
):
  """Like _compare_parametric_float but with partially-masked inputs."""
  rng = np.random.RandomState(seed)
  values = rng.randn(batch_size, time, *input_shape).astype(np.float32)
  # Create a mask where ~25% of timesteps are invalid.
  mask = rng.rand(batch_size, time) > 0.25

  # JAX.
  jax_model = config.make()
  x_jax = jax_types.Sequence(
      jnp.array(values), jnp.array(mask, dtype=jnp.bool_)
  )
  variables = jax_model.init(jax.random.PRNGKey(0), x_jax, training=False)
  jax_params = variables.get('params', {})
  jax_variables = {'params': jax_params} if jax_params else variables
  jax_out = jax_model.apply(jax_variables, x_jax, training=False)
  jax_values = np.array(jax_out.values)
  jax_mask = np.array(jax_out.mask)

  # MLX.
  mlx_model = config.make(backend='mlx')
  if jax_params:
    weight_converter.load_linen_params(
        mlx_model,
        jax_params,
        config,
        input_spec=ShapeDType(input_shape, mx.float32),
    )
  else:
    export._materialize_deferred(
        mlx_model,
        batch_size=1,
        input_spec=ShapeDType(input_shape, mx.float32),
    )
  x_mx = Sequence(mx.array(values), mx.array(mask, dtype=mx.bool_))
  mlx_out = mlx_model.layer(x_mx, training=False)
  mlx_values = np.array(mlx_out.values)
  mlx_mask = np.array(mlx_out.mask)

  # Compare valid timesteps only.
  out_mask = jax_mask
  if jax_values.shape != mlx_values.shape:
    test_case.fail(
        f'{config.__class__.__qualname__}: shape mismatch'
        f' jax={jax_values.shape} vs mlx={mlx_values.shape}'
    )

  # Flatten and compare only valid positions.
  for b in range(batch_size):
    for t in range(out_mask.shape[1]):
      if out_mask[b, t]:
        np.testing.assert_allclose(
            mlx_values[b, t],
            jax_values[b, t],
            atol=atol,
            rtol=rtol,
            err_msg=(
                f'{config.__class__.__qualname__} batch={b} time={t}:'
                ' valid outputs differ'
            ),
        )

  # Masks should match.
  np.testing.assert_array_equal(
      mlx_mask,
      jax_mask,
      err_msg=f'{config.__class__.__qualname__}: masks differ',
  )


def _compare_integration_float(
    test_case,
    config,
    input_shape,
    *,
    batch_size=2,
    time=8,
    atol=1e-3,
    rtol=1e-3,
    seed=42,
    constants_fn=None,
):
  """Compare a full model (layer mode) between JAX and MLX."""
  rng = np.random.RandomState(seed)
  values = rng.randn(batch_size, time, *input_shape).astype(np.float32)
  mask = np.ones((batch_size, time), dtype=bool)

  jax_constants = None
  mlx_constants = None
  if constants_fn is not None:
    jax_constants, mlx_constants = constants_fn(batch_size, time, rng)

  # JAX.
  jax_model = config.make()
  x_jax = jax_types.Sequence(
      jnp.array(values), jnp.array(mask, dtype=jnp.bool_)
  )
  variables = jax_model.init(
      jax.random.PRNGKey(0), x_jax, training=False, constants=jax_constants
  )
  jax_params = variables['params']
  jax_out = jax_model.apply(
      {'params': jax_params},
      x_jax,
      training=False,
      constants=jax_constants,
  )
  jax_values = np.array(jax_out.values)

  # MLX.
  mlx_model = config.make(backend='mlx')
  weight_converter.load_linen_params(
      mlx_model,
      jax_params,
      config,
      input_spec=ShapeDType(input_shape, mx.float32),
      constants=mlx_constants,
  )
  x_mx = Sequence(mx.array(values), mx.array(mask, dtype=mx.bool_))
  mlx_out = mlx_model.layer(x_mx, training=False, constants=mlx_constants)
  mlx_values = np.array(mlx_out.values)

  test_case.assertEqual(
      jax_values.shape,
      mlx_values.shape,
      f'Shape mismatch: jax={jax_values.shape} vs mlx={mlx_values.shape}',
  )
  np.testing.assert_allclose(
      mlx_values,
      jax_values,
      atol=atol,
      rtol=rtol,
      err_msg='Integration test: JAX vs MLX outputs differ',
  )
  return jax_params, jax_constants, mlx_constants


def _compare_integration_step(
    test_case,
    config,
    input_shape,
    jax_params,
    *,
    batch_size=2,
    num_steps=8,
    atol=1e-3,
    rtol=1e-3,
    seed=42,
    jax_constants=None,
    mlx_constants=None,
):
  """Compare step-by-step output of a full model between JAX and MLX."""
  rng = np.random.RandomState(seed + 1)
  step_values = [
      rng.randn(batch_size, 1, *input_shape).astype(np.float32)
      for _ in range(num_steps)
  ]
  step_masks = [np.ones((batch_size, 1), dtype=bool) for _ in range(num_steps)]

  # JAX step.
  jax_model = config.make()
  jax_spec = jax.ShapeDtypeStruct(input_shape, jnp.float32)
  jax_state = jax_model.apply(
      {'params': jax_params},
      batch_size,
      jax_spec,
      training=False,
      constants=jax_constants,
      method=jax_model.get_initial_state,
  )
  jax_outputs = []
  for i in range(num_steps):
    x_jax = jax_types.Sequence(
        jnp.array(step_values[i]),
        jnp.array(step_masks[i], dtype=jnp.bool_),
    )
    y_jax, jax_state = jax_model.apply(
        {'params': jax_params},
        x_jax,
        jax_state,
        training=False,
        constants=jax_constants,
        method=jax_model.step,
    )
    jax_outputs.append(np.array(y_jax.values))

  # MLX step.
  mlx_model = config.make(backend='mlx')
  weight_converter.load_linen_params(
      mlx_model,
      jax_params,
      config,
      input_spec=ShapeDType(input_shape, mx.float32),
      constants=mlx_constants,
  )
  mlx_spec = ShapeDType(input_shape, mx.float32)
  mlx_state = mlx_model.get_initial_state(
      batch_size, mlx_spec, constants=mlx_constants
  )
  mlx_outputs = []
  for i in range(num_steps):
    x_mx = Sequence(
        mx.array(step_values[i]),
        mx.array(step_masks[i], dtype=mx.bool_),
    )
    y_mx, mlx_state = mlx_model.step(x_mx, mlx_state, constants=mlx_constants)
    mx.eval(y_mx.values)
    mlx_outputs.append(np.array(y_mx.values))

  for i, (jax_out, mlx_out) in enumerate(zip(jax_outputs, mlx_outputs)):
    np.testing.assert_allclose(
        mlx_out,
        jax_out,
        atol=atol,
        rtol=rtol,
        err_msg=f'Integration step {i}: JAX vs MLX outputs differ',
    )


if __name__ == '__main__':
  absltest.main()
