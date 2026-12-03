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
"""Convert Linen-trained params to MLX model weights.

Handles the structural differences between Linen (JAX/Flax) and MLX:
  - Linen Dense kernel [in, out] → MLX nn.Linear weight [out, in]
  - Linen Repeat stacked params [N, ...] → per-copy params [...]
  - Linen Partitioned wrappers → unwrapped arrays
"""

import mlx.core as mx
import numpy as np


def _load_config(mlx_module, linen_params, config, batch_stats=None):
  """Recursively load params guided by config type."""
  from sequence_layers.jax import combinators as jax_comb
  from sequence_layers.jax import conditioning as jax_cond

  if isinstance(config, jax_comb.Serial.Config):
    _load_serial(mlx_module, linen_params, config, batch_stats)
  elif isinstance(config, jax_comb.Parallel.Config):
    _load_parallel(mlx_module, linen_params, config, batch_stats)
  elif isinstance(config, jax_comb.Repeat.Config):
    _load_repeat(mlx_module, linen_params, config, batch_stats)
  elif isinstance(config, jax_comb.Residual.Config):
    _load_residual(mlx_module, linen_params, config, batch_stats)
  elif isinstance(config, jax_cond.Conditioning.Config):
    _load_conditioning(mlx_module, linen_params, config)
  # Stateless layers (Flatten, Identity, RoPE, pooling, etc.) have no params.


def _load_serial(mlx_serial, linen_params, config, batch_stats=None):
  """Load Serial: walk layers_{i} in Linen, model.layers[i] in MLX."""
  for i, layer_config in enumerate(config.layers):
    key = f'layers_{i}'
    child_params = linen_params.get(key, {})
    child_bs = batch_stats.get(key, {}) if batch_stats else None
    _load_config(
        mlx_serial.layers[i],
        child_params,
        layer_config,
        batch_stats=child_bs,
    )


def _load_parallel(mlx_parallel, linen_params, config, batch_stats=None):
  """Load Parallel: walk layers_{i}, same as Serial."""
  for i, layer_config in enumerate(config.layers):
    key = f'layers_{i}'
    child_params = linen_params.get(key, {})
    child_bs = batch_stats.get(key, {}) if batch_stats else None
    _load_config(
        mlx_parallel.layers[i],
        child_params,
        layer_config,
        batch_stats=child_bs,
    )


def _load_repeat(mlx_repeat, linen_params, config, batch_stats=None):
  """Load Repeat: slice stacked Linen params for each MLX copy."""
  child_params = linen_params.get('child_layer', {})
  child_bs = batch_stats.get('child_layer', {}) if batch_stats else None

  # Linen Repeat stacks all child params with leading [num_repeats].
  # Slice axis 0 for each copy.
  for i in range(config.num_repeats):
    sliced = _slice_params(child_params, i)
    sliced_bs = _slice_params(child_bs, i) if child_bs else None
    _load_config(
        mlx_repeat.layers[i],
        sliced,
        config.layer,
        batch_stats=sliced_bs,
    )


def _slice_params(params, index):
  """Slice the leading axis of all arrays in a param dict."""
  result = {}
  for key, value in params.items():
    if isinstance(value, dict):
      result[key] = _slice_params(value, index)
    elif isinstance(value, np.ndarray):
      result[key] = value[index]
    else:
      result[key] = value
  return result


def _load_residual(mlx_residual, linen_params, config, batch_stats=None):
  """Load Residual: body is layers_{i}, shortcut is shortcut_layer."""
  # Body is a Serial inside the Residual.
  body = mlx_residual.body
  for i, layer_config in enumerate(config.layers):
    key = f'layers_{i}'
    child_params = linen_params.get(key, {})
    child_bs = batch_stats.get(key, {}) if batch_stats else None
    _load_config(
        body.layers[i],
        child_params,
        layer_config,
        batch_stats=child_bs,
    )

  # Shortcut (usually Identity — no params).
  if config.shortcut_layers:
    shortcut_params = linen_params.get('shortcut_layer', {})
    shortcut_bs = batch_stats.get('shortcut_layer', {}) if batch_stats else None
    for i, sc_config in enumerate(config.shortcut_layers):
      sc_key = f'layers_{i}'
      sc_bs = shortcut_bs.get(sc_key, {}) if shortcut_bs else None
      _load_config(
          mlx_residual.shortcut,
          shortcut_params.get(sc_key, {}),
          sc_config,
          batch_stats=sc_bs,
      )


def _load_conditioning(mlx_cond, linen_params, config):
  """Load Conditioning: projection Dense kernel/bias from 'dense' subdict.

  Linen Conditioning creates a DenseShaped under the name 'dense' for
  LINEAR and LINEAR_AFFINE projections. The kernel shape matches directly
  (input_kernel_shape + output_kernel_shape) since we use the same einsum
  equation.
  """
  from sequence_layers.jax import conditioning as jax_cond

  projection = config.projection
  if projection == jax_cond.BaseConditioning.Projection.IDENTITY:
    return  # No params for identity projection.

  dense_params = linen_params.get('dense', {})
  kernel = dense_params.get('kernel')
  if kernel is not None:
    mlx_cond.kernel = mx.array(kernel)
    mlx_cond._proj_initialized = True
  bias = dense_params.get('bias')
  if bias is not None:
    mlx_cond.bias = mx.array(bias)
