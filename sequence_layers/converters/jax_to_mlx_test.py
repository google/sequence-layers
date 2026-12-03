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
"""Tests for jax_to_mlx: config conversion and Linen parameter loading."""

import collections
from collections.abc import Mapping
import dataclasses
import functools
import math
import re
from typing import Any, Literal, cast, override

from absl.testing import absltest
from absl.testing import parameterized
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import mlx.core as mx
import mlx.nn as mlx_nn
import mlx.utils
import numpy as np
from sequence_layers.converters import jax_to_mlx
from sequence_layers.jax import attention as jax_attention
from sequence_layers.jax import combinators as jax_combinators
from sequence_layers.jax import conditioning as jax_conditioning
from sequence_layers.jax import convolution as jax_convolution
from sequence_layers.jax import dense as jax_dense
from sequence_layers.jax import dsp as jax_dsp
from sequence_layers.jax import normalization as jax_normalization
from sequence_layers.jax import pooling as jax_pooling
from sequence_layers.jax import position as jax_position
from sequence_layers.jax import signal as jax_signal
from sequence_layers.jax import simple as jax_simple
from sequence_layers.jax import utils as jax_utils
from sequence_layers.jax._src import types as jax_types
from sequence_layers.mlx import initializers as mlx_initializers
from sequence_layers.mlx import signal as mlx_signal
from sequence_layers.mlx import test_utils as mlx_test_utils
from sequence_layers.mlx._src import attention as mlx_attention
from sequence_layers.mlx._src import combinators as mlx_combinators
from sequence_layers.mlx._src import conditioning as mlx_conditioning
from sequence_layers.mlx._src import convolution as mlx_convolution
from sequence_layers.mlx._src import dense as mlx_dense
from sequence_layers.mlx._src import dsp as mlx_dsp
from sequence_layers.mlx._src import normalization as mlx_normalization
from sequence_layers.mlx._src import pooling as mlx_pooling
from sequence_layers.mlx._src import position as mlx_position
from sequence_layers.mlx._src import simple as mlx_simple
from sequence_layers.mlx._src import types as mlx_types


def _times_three_plus_one(v):
  # Backend-agnostic: works on jax.Array and mx.array alike.
  return v * 3.0 + 1.0


class _UnhashableDouble:
  """A callable that defines __eq__ without __hash__, so it is unhashable."""

  def __eq__(self, other: object) -> bool:
    return isinstance(other, _UnhashableDouble)

  def __call__(self, v):
    return 2.0 * v


_ROPE_10K = jax_position.ApplyRotaryPositionalEncoding.Config(
    max_wavelength=10000.0
)


def _jax_sequence(values: np.ndarray, mask: np.ndarray) -> jax_types.Sequence:
  return jax_types.Sequence(jnp.asarray(values), jnp.asarray(mask))


def _jax_apply(layer, variables, x: jax_types.Sequence) -> jax_types.Sequence:
  # Annotates the Sequence that apply returns for this layer.
  return layer.apply(variables, x, training=False)


def _assert_parameters_visible(
    mlx_layer: mlx_nn.Module,
    jax_params: Mapping[str, Any],
    jax_batch_stats: Mapping[str, Any] | None = None,
) -> None:
  """Checks that MLX `parameters()` has each Linen leaf, up to transpose."""
  jax_leaves = jax.tree_util.tree_leaves(nn.unbox(jax_params))
  if jax_batch_stats is not None:
    jax_leaves = jax_leaves + jax.tree_util.tree_leaves(
        nn.unbox(jax_batch_stats)
    )
  flat_mlx = cast(
      list[tuple[str, mx.array]], mlx.utils.tree_flatten(mlx_layer.parameters())
  )
  mlx_leaves = [v for _, v in flat_mlx]
  if len(mlx_leaves) != len(jax_leaves):
    raise AssertionError(
        f'MLX parameters() exposed {len(mlx_leaves)} leaves vs'
        f' {len(jax_leaves)} JAX Linen parameter leaves.'
    )
  mlx_shapes = sorted(tuple(sorted(a.shape)) for a in mlx_leaves)
  jax_shapes = sorted(tuple(sorted(a.shape)) for a in jax_leaves)
  if mlx_shapes != jax_shapes:
    raise AssertionError(
        f'MLX parameter sorted-dim shapes {mlx_shapes} != JAX {jax_shapes}.'
    )


# For each simple layer: a JAX config with non-default fields where possible,
# and the MLX config that convert_config should return, written out by hand.
_SIMPLE_CONVERSION_CASES = {
    'Abs': (
        jax_simple.Abs.Config(name='abs'),
        mlx_simple.Abs.Config(name='abs'),
    ),
    'Add': (
        jax_simple.Add.Config(shift=np.array([1.0, -2.0]), name='add'),
        mlx_simple.Add.Config(shift=np.array([1.0, -2.0]), name='add'),
    ),
    'Cast': (
        jax_simple.Cast.Config(jnp.bfloat16, name='cast'),
        mlx_simple.Cast.Config(mx.bfloat16, name='cast'),
    ),
    'CheckpointName': (
        jax_simple.CheckpointName.Config('ckpt', name='cn'),
        mlx_simple.CheckpointName.Config('ckpt', name='cn'),
    ),
    'Downsample1D': (
        jax_simple.Downsample1D.Config(rate=3, name='down'),
        mlx_simple.Downsample1D.Config(rate=3, name='down'),
    ),
    'Dropout': (
        # rng_collection is JAX-only and is dropped.
        jax_simple.Dropout.Config(
            rate=0.25, broadcast_dims=(1,), rng_collection='noise', name='do'
        ),
        mlx_simple.Dropout.Config(rate=0.25, broadcast_dims=(1,), name='do'),
    ),
    'Elu': (
        jax_simple.Elu.Config(alpha=0.5, name='elu'),
        mlx_simple.Elu.Config(alpha=0.5, name='elu'),
    ),
    'Embedding': (
        # embedding_sharding, embedding_param_name, and projectable are
        # JAX-only and are dropped.
        jax_simple.Embedding.Config(
            dimension=8,
            num_embeddings=16,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            embedding_init=nn.initializers.zeros_init(),
            embedding_sharding=(None, 'model'),
            embedding_param_name='table',
            projectable=False,
            name='emb',
        ),
        mlx_simple.Embedding.Config(
            dimension=8,
            num_embeddings=16,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            embedding_init=mlx_initializers.zeros,
            name='emb',
        ),
    ),
    'Exp': (
        jax_simple.Exp.Config(name='exp'),
        mlx_simple.Exp.Config(name='exp'),
    ),
    'ExpandDims': (
        jax_simple.ExpandDims.Config(axis=(0, -1), name='ed'),
        mlx_simple.ExpandDims.Config(axis=(0, -1), name='ed'),
    ),
    'Flatten': (
        jax_simple.Flatten.Config(name='flat'),
        mlx_simple.Flatten.Config(name='flat'),
    ),
    'GatedLinearUnit': (
        jax_simple.GatedLinearUnit.Config(name='glu'),
        mlx_simple.GatedLinearUnit.Config(name='glu'),
    ),
    'GatedTanhUnit': (
        jax_simple.GatedTanhUnit.Config(name='gtu'),
        mlx_simple.GatedTanhUnit.Config(name='gtu'),
    ),
    'GatedUnit': (
        jax_simple.GatedUnit.Config(
            jax.nn.swish, None, name='gu', interleave=True
        ),
        mlx_simple.GatedUnit.Config(
            mlx_nn.silu, None, name='gu', interleave=True
        ),
    ),
    'Gelu': (
        jax_simple.Gelu.Config(approximate=False, name='gelu'),
        mlx_simple.Gelu.Config(approximate=False, name='gelu'),
    ),
    'Identity': (
        jax_simple.Identity.Config(name='id'),
        mlx_simple.Identity.Config(name='id'),
    ),
    'Lambda': (
        jax_simple.Lambda.Config(
            jnp.tanh,
            mask_required=False,
            expected_input_spec=jax.ShapeDtypeStruct((3,), jnp.int32),
            name='lambda',
        ),
        mlx_simple.Lambda.Config(
            mx.tanh,
            mask_required=False,
            expected_input_spec=mlx_types.ShapeDType((3,), mx.int32),
            name='lambda',
        ),
    ),
    'LeakyRelu': (
        jax_simple.LeakyRelu.Config(negative_slope=0.2, name='lrelu'),
        mlx_simple.LeakyRelu.Config(negative_slope=0.2, name='lrelu'),
    ),
    'Log': (
        jax_simple.Log.Config(name='log'),
        mlx_simple.Log.Config(name='log'),
    ),
    'Logging': (
        jax_simple.Logging.Config(
            prefix='p', dump_tensors=True, layer_format_str='{prefix}'
        ),
        mlx_simple.Logging.Config(
            prefix='p', dump_tensors=True, layer_format_str='{prefix}'
        ),
    ),
    'MaskInvalid': (
        jax_simple.MaskInvalid.Config(name='mi'),
        mlx_simple.MaskInvalid.Config(name='mi'),
    ),
    'OneHot': (
        jax_simple.OneHot.Config(depth=7, compute_dtype=jnp.int32, name='oh'),
        mlx_simple.OneHot.Config(depth=7, compute_dtype=mx.int32, name='oh'),
    ),
    'Relu': (
        jax_simple.Relu.Config(name='relu'),
        mlx_simple.Relu.Config(name='relu'),
    ),
    'Reshape': (
        jax_simple.Reshape.Config(output_shape=[2, 3], name='rs'),
        mlx_simple.Reshape.Config(output_shape=[2, 3], name='rs'),
    ),
    'Scale': (
        jax_simple.Scale.Config(scale=2.5, name='scale'),
        mlx_simple.Scale.Config(scale=2.5, name='scale'),
    ),
    'Sigmoid': (
        jax_simple.Sigmoid.Config(name='sig'),
        mlx_simple.Sigmoid.Config(name='sig'),
    ),
    'Softmax': (
        jax_simple.Softmax.Config(axis=-2, name='sm'),
        mlx_simple.Softmax.Config(axis=-2, name='sm'),
    ),
    'Softplus': (
        jax_simple.Softplus.Config(name='sp'),
        mlx_simple.Softplus.Config(name='sp'),
    ),
    'Squeeze': (
        jax_simple.Squeeze.Config(axis=-1, name='sq'),
        mlx_simple.Squeeze.Config(axis=-1, name='sq'),
    ),
    'Swish': (
        jax_simple.Swish.Config(name='swish'),
        mlx_simple.Swish.Config(name='swish'),
    ),
    'Tanh': (
        jax_simple.Tanh.Config(name='tanh'),
        mlx_simple.Tanh.Config(name='tanh'),
    ),
    'Transpose': (
        jax_simple.Transpose.Config(axes=(3, 2), name='tr'),
        mlx_simple.Transpose.Config(axes=(3, 2), name='tr'),
    ),
    'Upsample1D': (
        jax_simple.Upsample1D.Config(rate=2, name='up1'),
        mlx_simple.Upsample1D.Config(rate=2, name='up1'),
    ),
    'Upsample2D': (
        jax_simple.Upsample2D.Config(rate=(2, 3), name='up2'),
        mlx_simple.Upsample2D.Config(rate=(2, 3), name='up2'),
    ),
}

# For each convolution layer: a JAX config with non-default fields (including
# JAX-only sharding fields that are dropped) and the expected MLX config.
_CONV_CONVERSION_CASES = {
    'Conv1D': (
        jax_convolution.Conv1D.Config(
            filters=8,
            kernel_size=5,
            strides=2,
            dilation_rate=3,
            padding='semicausal',
            groups=2,
            use_bias=True,
            activation=jax.nn.swish,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.ones_init(),
            kernel_sharding=(None, None, 'model'),
            bias_sharding=('model',),
            name='c1d',
        ),
        mlx_convolution.Conv1D.Config(
            filters=8,
            kernel_size=5,
            strides=2,
            dilation_rate=3,
            padding='semicausal',
            groups=2,
            use_bias=True,
            activation=mlx_nn.silu,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='c1d',
        ),
    ),
    'Conv1DTranspose': (
        jax_convolution.Conv1DTranspose.Config(
            filters=4,
            kernel_size=3,
            strides=2,
            dilation_rate=2,
            padding='causal',
            groups=2,
            use_bias=False,
            activation=jnp.tanh,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.ones_init(),
            kernel_sharding=(None, None, 'model'),
            name='ct1d',
        ),
        mlx_convolution.Conv1DTranspose.Config(
            filters=4,
            kernel_size=3,
            strides=2,
            dilation_rate=2,
            padding='causal',
            groups=2,
            use_bias=False,
            activation=mx.tanh,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='ct1d',
        ),
    ),
    'Conv2D': (
        jax_convolution.Conv2D.Config(
            filters=8,
            kernel_size=(3, 5),
            strides=(2, 1),
            dilation_rate=(1, 2),
            time_padding='causal',
            spatial_padding=(1, 2),
            groups=2,
            use_bias=False,
            activation=jax.nn.gelu,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.ones_init(),
            name='c2d',
        ),
        mlx_convolution.Conv2D.Config(
            filters=8,
            kernel_size=(3, 5),
            strides=(2, 1),
            dilation_rate=(1, 2),
            time_padding='causal',
            spatial_padding=(1, 2),
            groups=2,
            use_bias=False,
            activation=mlx_nn.gelu_approx,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='c2d',
        ),
    ),
    'Conv2DTranspose': (
        jax_convolution.Conv2DTranspose.Config(
            filters=6,
            kernel_size=(3, 2),
            strides=(2, 3),
            dilation_rate=(1, 2),
            time_padding='causal',
            spatial_padding='valid',
            groups=2,
            use_bias=True,
            activation=jax.nn.elu,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.ones_init(),
            name='ct2d',
        ),
        mlx_convolution.Conv2DTranspose.Config(
            filters=6,
            kernel_size=(3, 2),
            strides=(2, 3),
            dilation_rate=(1, 2),
            time_padding='causal',
            spatial_padding='valid',
            groups=2,
            use_bias=True,
            activation=mlx_nn.elu,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='ct2d',
        ),
    ),
    'DepthwiseConv1D': (
        jax_convolution.DepthwiseConv1D.Config(
            kernel_size=4,
            strides=2,
            depth_multiplier=3,
            dilation_rate=2,
            padding='causal_valid',
            use_bias=False,
            activation=jax.nn.sigmoid,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.ones_init(),
            name='dw1d',
        ),
        mlx_convolution.DepthwiseConv1D.Config(
            kernel_size=4,
            strides=2,
            depth_multiplier=3,
            dilation_rate=2,
            padding='causal_valid',
            use_bias=False,
            activation=mx.sigmoid,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='dw1d',
        ),
    ),
}


class _FakeQuantizationProvider:
  """Minimal JAX quantization provider, which the converter must reject."""

  def create_weight_with_eqn(
      self, module, name, eqn, init_fn, *init_args, **init_kwargs
  ):
    del module, name, eqn
    return init_fn(*init_args, **init_kwargs)

  def get_einsum(self, module):
    del module
    return jnp.einsum


_DENSE_CONVERSION_CASES = {
    'Dense': (
        jax_dense.Dense.Config(
            features=12,
            use_bias=False,
            activation=jax.nn.gelu,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            kernel_sharding=(None, 'model'),
            bias_init=nn.initializers.ones_init(),
            bias_sharding=('model',),
            name='dense',
            projectable=False,
        ),
        mlx_dense.Dense.Config(
            features=12,
            use_bias=False,
            activation=mlx_nn.gelu_approx,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='dense',
        ),
    ),
    'EinsumDense': (
        jax_dense.EinsumDense.Config(
            equation='...nh,dnh->...d',
            output_shape=[16],
            bias_axes='d',
            activation=jax.nn.swish,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            kernel_sharding=('model', None, None),
            bias_init=nn.initializers.ones_init(),
            bias_sharding=('model',),
            name='einsum_dense',
        ),
        mlx_dense.EinsumDense.Config(
            equation='...nh,dnh->...d',
            output_shape=(16,),
            bias_axes='d',
            activation=mlx_nn.silu,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            name='einsum_dense',
        ),
    ),
}

_NORM_CONVERSION_CASES = {
    'BatchNormalization': (
        jax_normalization.BatchNormalization.Config(
            axis=-2,
            momentum=0.9,
            epsilon=1e-4,
            use_bias=False,
            use_scale=True,
            bias_init=nn.initializers.ones_init(),
            scale_init=nn.initializers.zeros_init(),
            sharding=('model',),
            use_fast_variance=False,
            guard_against_excess_precision=True,
            param_dtype=jnp.float16,
            name='bn',
        ),
        mlx_normalization.BatchNormalization.Config(
            axis=-2,
            momentum=0.9,
            epsilon=1e-4,
            use_bias=False,
            use_scale=True,
            bias_init=mlx_initializers.ones,
            scale_init=mlx_initializers.zeros,
            use_fast_variance=False,
            param_dtype=mx.float16,
            name='bn',
        ),
    ),
    'GroupNormalization': (
        jax_normalization.GroupNormalization.Config(
            num_groups=4,
            axis=-2,
            epsilon=1e-5,
            cumulative=True,
            use_bias=False,
            use_scale=True,
            bias_init=nn.initializers.ones_init(),
            scale_init=nn.initializers.zeros_init(),
            sharding=('model',),
            guard_against_excess_precision=True,
            param_dtype=jnp.bfloat16,
            name='gn',
        ),
        mlx_normalization.GroupNormalization.Config(
            num_groups=4,
            axis=-2,
            epsilon=1e-5,
            cumulative=True,
            use_bias=False,
            use_scale=True,
            bias_init=mlx_initializers.ones,
            scale_init=mlx_initializers.zeros,
            param_dtype=mx.bfloat16,
            name='gn',
        ),
    ),
    'L2Normalize': (
        jax_normalization.L2Normalize.Config(
            axis=[-1, -2], epsilon=1e-8, name='l2'
        ),
        mlx_normalization.L2Normalize.Config(
            axis=(-1, -2), epsilon=1e-8, name='l2'
        ),
    ),
    'LayerNormalization': (
        jax_normalization.LayerNormalization.Config(
            axis=[-1, -2],
            epsilon=1e-5,
            use_bias=False,
            use_scale=True,
            bias_init=nn.initializers.ones_init(),
            scale_init=nn.initializers.zeros_init(),
            sharding=('model',),
            reductions_in_at_least_fp32=False,
            guard_against_excess_precision=True,
            param_dtype=jnp.bfloat16,
            name='ln',
        ),
        mlx_normalization.LayerNormalization.Config(
            axis=(-1, -2),
            epsilon=1e-5,
            use_bias=False,
            use_scale=True,
            bias_init=mlx_initializers.ones,
            scale_init=mlx_initializers.zeros,
            reductions_in_at_least_fp32=False,
            param_dtype=mx.bfloat16,
            name='ln',
        ),
    ),
    'RMSNormalization': (
        jax_normalization.RMSNormalization.Config(
            axis=[-1, -2],
            epsilon=1e-5,
            use_scale=True,
            scale_init=nn.initializers.zeros_init(),
            sharding=('model',),
            reductions_in_at_least_fp32=False,
            guard_against_excess_precision=True,
            param_dtype=jnp.float16,
            name='rms',
        ),
        mlx_normalization.RMSNormalization.Config(
            axis=(-1, -2),
            epsilon=1e-5,
            use_scale=True,
            scale_init=mlx_initializers.zeros,
            reductions_in_at_least_fp32=False,
            param_dtype=mx.float16,
            name='rms',
        ),
    ),
}

_POSITION_CONVERSION_CASES = {
    'AddTimingSignal': (
        jax_position.AddTimingSignal.Config(
            min_timescale=2.0,
            max_timescale=5000.0,
            trainable_scale=True,
            axes=(0, 2),
            sharding=('model',),
            param_dtype=jnp.bfloat16,
            only_advance_position_for_valid_timesteps=False,
            name='ats',
        ),
        mlx_position.AddTimingSignal.Config(
            min_timescale=2.0,
            max_timescale=5000.0,
            trainable_scale=True,
            axes=(0, 2),
            param_dtype=mx.bfloat16,
            only_advance_position_for_valid_timesteps=False,
            name='ats',
        ),
    ),
    'ApplyRotaryPositionalEncoding': (
        jax_position.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=20000.0,
            axis=-2,
            only_advance_position_for_valid_timesteps=False,
            positions_in_at_least_fp32=False,
            positions_name='pos',
            position_offset=2.5,
            position_scale=4.0,
            interleaved=True,
            name='rope',
        ),
        mlx_position.ApplyRotaryPositionalEncoding.Config(
            max_wavelength=20000.0,
            axis=-2,
            only_advance_position_for_valid_timesteps=False,
            positions_in_at_least_fp32=False,
            positions_name='pos',
            position_offset=2.5,
            position_scale=4.0,
            interleaved=True,
            name='rope',
        ),
    ),
}

_CONDITIONING_CONVERSION_CASES = {
    'Conditioning': (
        jax_conditioning.Conditioning.Config(
            conditioning_name='cond',
            projection=jax_conditioning.Conditioning.Projection.LINEAR_AFFINE,
            combination=jax_conditioning.Conditioning.Combination.AFFINE,
            projection_channel_shape=[2, 4],
            streaming=True,
            compute_dtype=jnp.bfloat16,
            param_dtype=jnp.float16,
            kernel_init=nn.initializers.zeros_init(),
            kernel_sharding=('data', 'model'),
            bias_init=nn.initializers.ones_init(),
            bias_sharding=('model',),
            affine_scale_offset=1.0 + 0.5j,
            name='cond_layer',
        ),
        mlx_conditioning.Conditioning.Config(
            conditioning_name='cond',
            projection=mlx_conditioning.Conditioning.Projection.LINEAR_AFFINE,
            combination=mlx_conditioning.Conditioning.Combination.AFFINE,
            projection_channel_shape=(2, 4),
            streaming=True,
            compute_dtype=mx.bfloat16,
            param_dtype=mx.float16,
            kernel_init=mlx_initializers.zeros,
            bias_init=mlx_initializers.ones,
            affine_scale_offset=1.0 + 0.5j,
            name='cond_layer',
        ),
    ),
}

_COMBINATORS_CONVERSION_CASES = {
    'Serial': (
        jax_combinators.Serial.Config(
            layers=[
                jax_simple.Identity.Config(name='id'),
                jax_simple.Scale.Config(2.0, name='s'),
            ],
            share_scope=[False, True],
            name='ser',
        ),
        mlx_combinators.Serial.Config(
            layers=(
                mlx_simple.Identity.Config(name='id'),
                mlx_simple.Scale.Config(2.0, name='s'),
            ),
            name='ser',
        ),
    ),
    'Parallel': (
        jax_combinators.Parallel.Config(
            layers=[jax_simple.Scale.Config(2.0)],
            combination=jax_utils.CombinationMode.MEAN,
            share_scope=True,
            name='par',
        ),
        mlx_combinators.Parallel.Config(
            layers=(mlx_simple.Scale.Config(2.0),),
            combination=mlx_combinators.CombinationMode.MEAN,
            name='par',
        ),
    ),
    'ParallelChannels': (
        jax_combinators.ParallelChannels.Config(
            child_layer=jax_simple.Scale.Config(3.0, name='s'),
            num_groups=2,
            combination=jax_utils.CombinationMode.CONCAT,
            name='pc',
        ),
        mlx_combinators.ParallelChannels.Config(
            child_layer=mlx_simple.Scale.Config(3.0, name='s'),
            num_groups=2,
            combination=mlx_combinators.CombinationMode.CONCAT,
            name='pc',
        ),
    ),
    'Residual': (
        jax_combinators.Residual.Config(
            layers=[jax_simple.Scale.Config(2.0, name='body_s')],
            shortcut_layers=[jax_simple.Add.Config(1.0, name='sc_a')],
            share_scope=[True],
            name='res',
        ),
        mlx_combinators.Residual.Config(
            layers=(mlx_simple.Scale.Config(2.0, name='body_s'),),
            shortcut_layers=(mlx_simple.Add.Config(1.0, name='sc_a'),),
            name='res',
        ),
    ),
    'Repeat': (
        jax_combinators.Repeat.Config(
            layer=jax_simple.Scale.Config(2.0, name='rep_s'),
            num_repeats=3,
            remat=True,
            prevent_cse=True,
            unroll_layer=True,
            unroll_step=True,
            name='rep',
        ),
        mlx_combinators.Repeat.Config(
            layer=mlx_simple.Scale.Config(2.0, name='rep_s'),
            num_repeats=3,
            name='rep',
        ),
    ),
}

_DSP_CONVERSION_CASES = {
    'Delay': (
        jax_dsp.Delay.Config(length=3, delay_layer_output=False, name='del'),
        mlx_dsp.Delay.Config(length=3, delay_layer_output=False, name='del'),
    ),
    'FFT': (
        jax_dsp.FFT.Config(
            fft_length=16, axis=-1, padding='center', name='fft'
        ),
        mlx_dsp.FFT.Config(
            fft_length=16, axis=-1, padding='center', name='fft'
        ),
    ),
    'Frame': (
        jax_dsp.Frame.Config(
            frame_length=8,
            frame_step=4,
            padding=(4, 3),
            explicit_padding_is_same_like=True,
            name='fr',
        ),
        mlx_dsp.Frame.Config(
            frame_length=8,
            frame_step=4,
            padding=(4, 3),
            explicit_padding_is_same_like=True,
            name='fr',
        ),
    ),
    'IFFT': (
        jax_dsp.IFFT.Config(
            frame_length=12,
            axis=-1,
            padding='right',
            name='ifft',
        ),
        mlx_dsp.IFFT.Config(
            frame_length=12,
            axis=-1,
            padding='right',
            name='ifft',
        ),
    ),
    'IRFFT': (
        jax_dsp.IRFFT.Config(
            fft_length=16,
            frame_length=12,
            axis=-1,
            padding='center',
            name='irfft',
        ),
        mlx_dsp.IRFFT.Config(
            fft_length=16,
            frame_length=12,
            axis=-1,
            padding='center',
            name='irfft',
        ),
    ),
    'InverseSTFT': (
        jax_dsp.InverseSTFT.Config(
            frame_length=8,
            frame_step=4,
            fft_length=8,
            window_fn=jax_signal.hamming_window,
            time_padding='causal',
            fft_padding='right',
            name='istft',
        ),
        mlx_dsp.InverseSTFT.Config(
            frame_length=8,
            frame_step=4,
            fft_length=8,
            window_fn=mlx_signal.hamming_window,
            time_padding='causal',
            fft_padding='right',
            name='istft',
        ),
    ),
    'LinearToMelSpectrogram': (
        jax_dsp.LinearToMelSpectrogram.Config(
            num_mel_bins=16,
            sample_rate=16000.0,
            lower_edge_hertz=80.0,
            upper_edge_hertz=7600.0,
            name='mel',
        ),
        mlx_dsp.LinearToMelSpectrogram.Config(
            num_mel_bins=16,
            sample_rate=16000.0,
            lower_edge_hertz=80.0,
            upper_edge_hertz=7600.0,
            name='mel',
        ),
    ),
    'Lookahead': (
        jax_dsp.Lookahead.Config(
            length=2, preserve_length_in_layer=True, name='look'
        ),
        mlx_dsp.Lookahead.Config(
            length=2, preserve_length_in_layer=True, name='look'
        ),
    ),
    'OverlapAdd': (
        jax_dsp.OverlapAdd.Config(
            frame_length=8, frame_step=4, padding='causal', name='ola'
        ),
        mlx_dsp.OverlapAdd.Config(
            frame_length=8, frame_step=4, padding='causal', name='ola'
        ),
    ),
    'RFFT': (
        jax_dsp.RFFT.Config(
            fft_length=16, axis=-1, padding='right', name='rfft'
        ),
        mlx_dsp.RFFT.Config(
            fft_length=16, axis=-1, padding='right', name='rfft'
        ),
    ),
    'STFT': (
        jax_dsp.STFT.Config(
            frame_length=960,
            frame_step=480,
            fft_length=960,
            window_fn=jax_signal.hann_window,
            time_padding='reverse_causal',
            fft_padding='right',
            output_magnitude=True,
            name='stft',
        ),
        mlx_dsp.STFT.Config(
            frame_length=960,
            frame_step=480,
            fft_length=960,
            window_fn=mlx_signal.hann_window,
            time_padding='reverse_causal',
            fft_padding='right',
            output_magnitude=True,
            name='stft',
        ),
    ),
    'Window': (
        jax_dsp.Window.Config(
            axis=-1, window_fn=jax_signal.hamming_window, name='win'
        ),
        mlx_dsp.Window.Config(
            axis=-1, window_fn=mlx_signal.hamming_window, name='win'
        ),
    ),
}

_POOLING_CONVERSION_CASES = {
    'AveragePooling1D': (
        jax_pooling.AveragePooling1D.Config(
            pool_size=3,
            strides=2,
            dilation_rate=2,
            padding='reverse_causal',
            masked_average=True,
            name='ap1',
        ),
        mlx_pooling.AveragePooling1D.Config(
            pool_size=3,
            strides=2,
            dilation_rate=2,
            padding='reverse_causal',
            masked_average=True,
            name='ap1',
        ),
    ),
    'AveragePooling2D': (
        jax_pooling.AveragePooling2D.Config(
            pool_size=(2, 2),
            strides=(2, 2),
            dilation_rate=(1, 1),
            time_padding='semicausal',
            spatial_padding='valid',
            masked_average=False,
            name='ap2',
        ),
        mlx_pooling.AveragePooling2D.Config(
            pool_size=(2, 2),
            strides=(2, 2),
            dilation_rate=(1, 1),
            time_padding='semicausal',
            spatial_padding='valid',
            masked_average=False,
            name='ap2',
        ),
    ),
    'MaxPooling1D': (
        jax_pooling.MaxPooling1D.Config(
            pool_size=3, strides=2, padding='causal', name='max1'
        ),
        mlx_pooling.MaxPooling1D.Config(
            pool_size=3, strides=2, padding='causal', name='max1'
        ),
    ),
    'MaxPooling2D': (
        jax_pooling.MaxPooling2D.Config(
            pool_size=(3, 2),
            strides=(1, 2),
            dilation_rate=(2, 1),
            time_padding='causal',
            spatial_padding='same',
            name='max2',
        ),
        mlx_pooling.MaxPooling2D.Config(
            pool_size=(3, 2),
            strides=(1, 2),
            dilation_rate=(2, 1),
            time_padding='causal',
            spatial_padding='same',
            name='max2',
        ),
    ),
    'MinPooling1D': (
        jax_pooling.MinPooling1D.Config(
            pool_size=3, strides=2, padding='semicausal', name='min1'
        ),
        mlx_pooling.MinPooling1D.Config(
            pool_size=3, strides=2, padding='semicausal', name='min1'
        ),
    ),
    'MinPooling2D': (
        jax_pooling.MinPooling2D.Config(
            pool_size=2,
            strides=2,
            time_padding='reverse_causal',
            spatial_padding=(1, 0),
            name='min2',
        ),
        mlx_pooling.MinPooling2D.Config(
            pool_size=2,
            strides=2,
            time_padding='reverse_causal',
            spatial_padding=(1, 0),
            name='min2',
        ),
    ),
}

_CONVERSION_CASES = (
    _SIMPLE_CONVERSION_CASES
    | _CONV_CONVERSION_CASES
    | _DENSE_CONVERSION_CASES
    | _NORM_CONVERSION_CASES
    | _POSITION_CONVERSION_CASES
    | _CONDITIONING_CONVERSION_CASES
    | _COMBINATORS_CONVERSION_CASES
    | _DSP_CONVERSION_CASES
    | _POOLING_CONVERSION_CASES
)


class ConvertConfigTest(parameterized.TestCase):

  def test_cases_cover_every_simple_layer(self):
    self.assertSameElements(_SIMPLE_CONVERSION_CASES, mlx_simple.__all__)

  def test_cases_cover_every_convolution_layer(self):
    self.assertSameElements(_CONV_CONVERSION_CASES, mlx_convolution.__all__)

  def test_cases_cover_every_normalization_layer(self):
    self.assertSameElements(_NORM_CONVERSION_CASES, mlx_normalization.__all__)

  def test_cases_cover_every_position_layer(self):
    self.assertSameElements(_POSITION_CONVERSION_CASES, mlx_position.__all__)

  def test_cases_cover_every_conditioning_layer(self):
    self.assertSameElements(
        _CONDITIONING_CONVERSION_CASES, mlx_conditioning.__all__
    )

  def test_cases_cover_every_configurable_combinator(self):
    configurable = [
        name
        for name in mlx_combinators.__all__
        if hasattr(getattr(mlx_combinators, name), 'Config')
    ]
    self.assertSameElements(_COMBINATORS_CONVERSION_CASES, configurable)

  def test_cases_cover_every_dsp_layer(self):
    self.assertSameElements(_DSP_CONVERSION_CASES, mlx_dsp.__all__)

  def test_dsp_inverse_stft_window_fn_conversion(self):
    jax_config = jax_dsp.InverseSTFT.Config(
        frame_length=960,
        frame_step=480,
        fft_length=960,
        window_fn=jax_signal.inverse_stft_window_fn(
            480, jax_signal.hann_window
        ),
        time_padding='causal',
    )
    mlx_config = jax_to_mlx.convert_config(jax_config)
    self.assertIsInstance(mlx_config, mlx_dsp.InverseSTFT.Config)
    assert mlx_config.window_fn is not None
    np.testing.assert_allclose(
        mlx_config.window_fn(960, dtype=mx.float32),
        mlx_signal.inverse_stft_window_fn(480, mlx_signal.hann_window)(
            960, dtype=mx.float32
        ),
        atol=1e-6,
    )

  def test_dsp_partial_window_fn_conversion(self):
    cases = (
        (
            'hann_periodic',
            functools.partial(jax_signal.hann_window, periodic=False),
            mlx_signal.hann_window,
            {'periodic': False},
            1e-6,
        ),
        (
            'hamming_jnp_dtype',
            functools.partial(
                jax_signal.hamming_window, periodic=False, dtype=jnp.float16
            ),
            mlx_signal.hamming_window,
            {'periodic': False, 'dtype': mx.float16},
            1e-3,
        ),
        (
            'hann_str_dtype',
            functools.partial(jax_signal.hann_window, dtype='float16'),
            mlx_signal.hann_window,
            {'dtype': mx.float16},
            1e-3,
        ),
    )
    for name, jax_fn, expected_fn, expected_kw, atol in cases:
      with self.subTest(name):
        mlx_cfg = jax_to_mlx.convert_config(
            jax_dsp.Window.Config(axis=-1, window_fn=jax_fn)
        )
        self.assertIsInstance(mlx_cfg.window_fn, functools.partial)
        self.assertIs(mlx_cfg.window_fn.func, expected_fn)
        self.assertEqual(mlx_cfg.window_fn.keywords, expected_kw)
        np.testing.assert_allclose(mlx_cfg.window_fn(16), jax_fn(16), atol=atol)

  def test_dsp_unsupported_window_fn_raises(self):
    for name, bad_fn in (
        ('get_window_fn', jax_signal.get_window_fn('hann')),
        (
            'partial_get_window_fn',
            functools.partial(jax_signal.get_window_fn('hann'), periodic=False),
        ),
    ):
      with self.subTest(name):
        with self.assertRaisesRegex(ValueError, 'Unsupported JAX window_fn'):
          jax_to_mlx.convert_config(
              jax_dsp.Window.Config(axis=-1, window_fn=bad_fn)
          )

  def test_cases_cover_every_pooling_layer(self):
    self.assertSameElements(_POOLING_CONVERSION_CASES, mlx_pooling.__all__)

  @parameterized.named_parameters(
      (name, jax_config, expected)
      for name, (jax_config, expected) in sorted(_CONVERSION_CASES.items())
  )
  def test_convert_config(self, jax_config, expected):
    mlx_config = jax_to_mlx.convert_config(jax_config)
    self.assertIs(type(mlx_config), type(expected))
    self.assertEqual(mlx_config, expected)

  def test_dtype_cases_cover_every_simple_dtype_field(self):
    # The fields test_converted_dtypes_are_mlx_dtypes sets.
    dtype_fields = set()
    for name in mlx_simple.__all__:
      for field in dataclasses.fields(getattr(mlx_simple, name).Config):
        if field.name.endswith(('dtype', 'expected_input_spec')):
          dtype_fields.add(f'{name}.{field.name}')
    self.assertEqual(
        dtype_fields,
        {
            'Cast.dtype',
            'Embedding.compute_dtype',
            'Embedding.param_dtype',
            'Lambda.expected_input_spec',
            'OneHot.compute_dtype',
        },
    )

  @parameterized.named_parameters(
      ('jnp_type', jnp.bfloat16, mx.bfloat16),
      ('np_dtype', np.dtype('float16'), mx.float16),
      ('np_type', np.int32, mx.int32),
      ('name', 'uint8', mx.uint8),
      # Canonicalized: tests run without jax_enable_x64.
      ('canonicalized', jnp.float64, mx.float32),
  )
  def test_converted_dtypes_are_mlx_dtypes(self, jax_dtype, expected):
    mlx_configs = {
        'Cast.dtype': jax_to_mlx.convert_config(
            jax_simple.Cast.Config(jax_dtype)
        ),
        'OneHot.compute_dtype': jax_to_mlx.convert_config(
            jax_simple.OneHot.Config(3, compute_dtype=jax_dtype)
        ),
        'Embedding.compute_dtype': jax_to_mlx.convert_config(
            jax_simple.Embedding.Config(
                dimension=2, num_embeddings=3, compute_dtype=jax_dtype
            )
        ),
        'Embedding.param_dtype': jax_to_mlx.convert_config(
            jax_simple.Embedding.Config(
                dimension=2, num_embeddings=3, param_dtype=jax_dtype
            )
        ),
        'Lambda.expected_input_spec': jax_to_mlx.convert_config(
            jax_simple.Lambda.Config(
                jnp.abs,
                expected_input_spec=jax.ShapeDtypeStruct((2,), jax_dtype),
            )
        ),
    }
    for path, mlx_config in mlx_configs.items():
      with self.subTest(path):
        value = getattr(mlx_config, path.split('.')[1])
        if isinstance(value, mlx_types.ShapeDType):
          value = value.dtype
        # The type itself, so that an __eq__ across dtype kinds cannot pass.
        self.assertIs(type(value), mx.Dtype)
        self.assertEqual(value, expected)

  def test_converted_none_dtype_stays_none(self):
    # Embedding's compute_dtype=None means "use param_dtype" on both backends.
    mlx_config = jax_to_mlx.convert_config(
        jax_simple.Embedding.Config(
            dimension=2, num_embeddings=3, compute_dtype=None
        )
    )
    self.assertIsNone(mlx_config.compute_dtype)
    self.assertIs(type(mlx_config.param_dtype), mx.Dtype)

  @parameterized.named_parameters(
      (name, jax_config)
      for name, (jax_config, _) in sorted(_CONV_CONVERSION_CASES.items())
  )
  def test_converted_conv_dtypes_are_mlx_dtypes(self, jax_config):
    mlx_config = jax_to_mlx.convert_config(jax_config)
    self.assertIs(type(mlx_config.param_dtype), mx.Dtype)
    if jax_config.compute_dtype is None:
      self.assertIsNone(mlx_config.compute_dtype)
    else:
      self.assertIs(type(mlx_config.compute_dtype), mx.Dtype)

  def test_mlx_config_is_returned_unchanged(self):
    mlx_config = mlx_simple.Scale.Config(scale=2.0)
    self.assertIs(jax_to_mlx.convert_config(mlx_config), mlx_config)

  def test_mlx_src_config_resolves_to_jax_registered_converter(self):
    # Registering only a JAX config class still serves its mlx._src.* peer.
    saved = jax_to_mlx._MLX_CONVERTERS.pop(mlx_simple.Embedding.Config)  # pylint: disable=protected-access
    try:
      mlx_config = mlx_simple.Embedding.Config(dimension=4, num_embeddings=6)
      table = np.arange(24, dtype=np.float32).reshape(6, 4)
      mlx_layer = mlx_config.make()
      jax_to_mlx.load_linen_params(mlx_layer, {'embedding': table}, mlx_config)
      np.testing.assert_array_equal(np.array(mlx_layer.embedding), table)
    finally:
      jax_to_mlx.register_converter(mlx_simple.Embedding.Config, saved)

  def test_parameter_visibility_rejects_private_attribute(self):
    # MLX nn.Module.parameters() omits _-prefixed attributes; the shared
    # parity harness catches any converter or layer that stores weights there.
    class PrivateParamModule(mlx_nn.Module):

      def __init__(self):
        super().__init__()
        self._hidden = mx.zeros((4, 3))

    with self.assertRaises(AssertionError):
      _assert_parameters_visible(
          PrivateParamModule(), {'hidden': np.zeros((4, 3), dtype=np.float32)}
      )

  def test_unregistered_config_raises(self):
    # Affine is JAX-only.
    with self.assertRaisesRegex(ValueError, 'No MLX config converter'):
      jax_to_mlx.convert_config(jax_simple.Affine.Config())

  def test_unsupported_conv_options_raise(self):
    with self.assertRaisesRegex(ValueError, 'use_weight_norm=True'):
      jax_to_mlx.convert_config(
          jax_convolution.Conv1D.Config(
              filters=4, kernel_size=3, use_weight_norm=True
          )
      )
    constraint = jax_normalization.L2WeightNormalization.Config()
    with self.assertRaisesRegex(ValueError, 'kernel_constraint'):
      jax_to_mlx.convert_config(
          jax_convolution.Conv1D.Config(
              filters=4, kernel_size=3, kernel_constraint=constraint
          )
      )

  @parameterized.named_parameters(
      ('conv1d', jax_convolution.Conv1D.Config(filters=4, kernel_size=3)),
      (
          'depthwise_conv1d',
          jax_convolution.DepthwiseConv1D.Config(kernel_size=3),
      ),
      (
          'conv1d_transpose',
          jax_convolution.Conv1DTranspose.Config(filters=4, kernel_size=3),
      ),
      ('conv2d', jax_convolution.Conv2D.Config(filters=4, kernel_size=3)),
      (
          'conv2d_transpose',
          jax_convolution.Conv2DTranspose.Config(filters=4, kernel_size=3),
      ),
  )
  def test_conv_precision_raises(self, jax_config):
    # MLX has no matmul precision setting, so a non-default JAX precision has
    # no MLX equivalent. The default, precision=None, converts.
    self.assertIsNone(jax_config.precision)
    jax_to_mlx.convert_config(jax_config)
    with self.assertRaisesRegex(ValueError, r"precision='highest'"):
      jax_to_mlx.convert_config(
          dataclasses.replace(jax_config, precision='highest')
      )

  def test_cases_cover_every_dense_layer(self):
    self.assertSameElements(_DENSE_CONVERSION_CASES, mlx_dense.__all__)

  @parameterized.named_parameters(
      (name, jax_config)
      for name, (jax_config, _) in sorted(_DENSE_CONVERSION_CASES.items())
  )
  def test_converted_dense_dtypes_are_mlx_dtypes(self, jax_config):
    mlx_config = jax_to_mlx.convert_config(jax_config)
    self.assertIs(type(mlx_config.param_dtype), mx.Dtype)
    if jax_config.compute_dtype is None:
      self.assertIsNone(mlx_config.compute_dtype)
    else:
      self.assertIs(type(mlx_config.compute_dtype), mx.Dtype)

  @parameterized.parameters(
      # MLX has no matmul precision setting; precision=None converts.
      ('precision', jax.lax.Precision.HIGHEST, 'precision=.*HIGHEST'),
      ('einsum_factory', lambda: jnp.einsum, 'einsum_factory'),
      (
          'quantization_provider',
          _FakeQuantizationProvider(),
          'quantization_provider',
      ),
  )
  def test_unsupported_dense_options_raise(self, option, value, error):
    for jax_config in (
        jax_dense.Dense.Config(features=4),
        jax_dense.EinsumDense.Config(
            equation='...a,ab->...b', output_shape=(4,)
        ),
    ):
      with self.subTest(type(jax_config).__qualname__):
        with self.assertRaisesRegex(ValueError, error):
          jax_to_mlx.convert_config(
              dataclasses.replace(jax_config, **{option: value})
          )

  def test_dense_kernel_constraint_raises(self):
    l2_norm = jax_normalization.L2WeightNormalization.Config()
    with self.assertRaisesRegex(ValueError, 'kernel_constraint'):
      jax_to_mlx.convert_config(
          jax_dense.Dense.Config(features=4, kernel_constraint=l2_norm)
      )

  def test_registered_config_converter_is_used(self):
    class FakeJaxConfig:
      pass

    expected = mlx_simple.Identity.Config(name='registered')
    jax_to_mlx.register_config_converter(FakeJaxConfig, lambda c: expected)
    self.addCleanup(jax_to_mlx._CONFIG_CONVERTERS.pop, FakeJaxConfig)  # pylint: disable=protected-access
    self.assertIs(jax_to_mlx.convert_config(FakeJaxConfig()), expected)

  @parameterized.named_parameters(
      (
          'gelu',
          jax_simple.Gelu.Config(in_at_least_fp32=True),
          'Gelu.Config.in_at_least_fp32',
      ),
      (
          'softmax',
          jax_simple.Softmax.Config(in_at_least_fp32=True),
          'Softmax.Config.in_at_least_fp32',
      ),
      (
          'gated_linear_unit',
          jax_simple.GatedLinearUnit.Config(in_at_least_fp32=True),
          'GatedLinearUnit.Config.in_at_least_fp32',
      ),
      (
          'stft_use_dft_matrix',
          jax_dsp.STFT.Config(
              frame_length=8, frame_step=4, fft_length=8, use_dft_matrix=True
          ),
          'STFT.Config.use_dft_matrix',
      ),
  )
  def test_non_default_jax_only_field_raises(self, jax_config, field):
    with self.assertRaisesRegex(ValueError, rf'{re.escape(field)}=True'):
      jax_to_mlx.convert_config(jax_config)

  def test_default_jax_only_field_converts(self):
    # Negative control for test_non_default_jax_only_field_raises. The Dropout
    # and Embedding cases in _CONVERSION_CASES cover fields that conversion
    # drops whatever their value.
    self.assertEqual(
        jax_to_mlx.convert_config(
            jax_simple.Gelu.Config(in_at_least_fp32=False, name='g')
        ),
        mlx_simple.Gelu.Config(name='g'),
    )

  def test_ignored_fields_argument_drops_jax_only_field(self):
    convert = jax_to_mlx._dataclass_converter(  # pylint: disable=protected-access
        mlx_simple.Gelu.Config, ignored_fields=('in_at_least_fp32',)
    )
    self.assertEqual(
        convert(jax_simple.Gelu.Config(in_at_least_fp32=True)),
        mlx_simple.Gelu.Config(),
    )

  def test_embedding_default_init_has_unit_norm_rows(self):
    # flax.linen.linear.default_embed_init draws N(0, 1 / dimension) entries, so
    # each embedding has an expected squared norm of 1. For dimension 64 the
    # entry stddev is 1/8; LeCun normal (fan_in = num_embeddings) would give
    # 1/sqrt(2048) ~ 0.022.
    jax_config = jax_simple.Embedding.Config(dimension=64, num_embeddings=2048)
    mlx_config = jax_to_mlx.convert_config(jax_config)
    table = np.array(mlx_config.embedding_init(None, (2048, 64), mx.float32))
    self.assertEqual(table.shape, (2048, 64))
    self.assertAlmostEqual(float(table.std()), 0.125, delta=0.005)
    self.assertAlmostEqual(float(table.mean()), 0.0, delta=0.005)

  def test_convert_value_containers(self):
    pair_cls = collections.namedtuple('Pair', ('config', 'dtype'))
    arr = np.array([1.0, 2.0], dtype=np.float32)
    converted = jax_to_mlx._convert_value({  # pylint: disable=protected-access
        'nested': jax_simple.Relu.Config(name='r'),
        'pair': pair_cls(jax_simple.Identity.Config(), jnp.bfloat16),
        'dtype': jnp.float16,
        'arr': arr,
        'items': [jnp.int8],
    })
    self.assertEqual(converted['nested'], mlx_simple.Relu.Config(name='r'))
    self.assertEqual(
        converted['pair'], pair_cls(mlx_simple.Identity.Config(), mx.bfloat16)
    )
    self.assertIsInstance(converted['pair'], pair_cls)
    self.assertEqual(converted['dtype'], mx.float16)
    self.assertIs(converted['arr'], arr)
    self.assertEqual(converted['items'], [mx.int8])


class MapInitializerTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('normal', nn.initializers.normal(0.5), 0.5),
      # Uniform on [0, 0.3) has stddev 0.3 / sqrt(12).
      ('uniform', nn.initializers.uniform(0.3), 0.3 / np.sqrt(12.0)),
      # variance_scaling(2.0, 'fan_out', 'normal') on [1000, 50]: 2 / 50.
      (
          'variance_scaling',
          nn.initializers.variance_scaling(2.0, 'fan_out', 'normal'),
          0.2,
      ),
  )
  def test_mapped_initializer_stddev(self, jax_init, expected_stddev):
    mlx_init = jax_to_mlx.map_initializer(jax_init)
    sample = np.array(mlx_init(mx.random.key(0), (1000, 50), mx.float32))
    self.assertEqual(sample.dtype, np.float32)
    self.assertAlmostEqual(
        float(sample.std()), expected_stddev, delta=0.03 * expected_stddev
    )

  @parameterized.named_parameters(
      ('zeros', nn.initializers.zeros, 0.0),
      ('zeros_init', nn.initializers.zeros_init(), 0.0),
      ('ones', nn.initializers.ones, 1.0),
      ('ones_init', nn.initializers.ones_init(), 1.0),
  )
  def test_constant_initializers(self, jax_init, value):
    mlx_init = jax_to_mlx.map_initializer(jax_init)
    np.testing.assert_array_equal(
        np.array(mlx_init(None, (2, 3), mx.float16)),
        np.full((2, 3), value, np.float16),
    )

  @parameterized.named_parameters(
      ('normal', nn.initializers.normal(0.5), mlx_initializers.normal(0.5)),
      (
          'uniform',
          nn.initializers.uniform(0.3),
          mlx_initializers.uniform(0.3),
      ),
      (
          'truncated_normal',
          nn.initializers.truncated_normal(0.2, lower=-1.0, upper=3.0),
          mlx_initializers.truncated_normal(0.2, lower=-1.0, upper=3.0),
      ),
      (
          # flax.linen.linear.default_embed_init is
          # variance_scaling(1.0, 'fan_in', 'normal', out_axis=0).
          'default_embed_init',
          nn.linear.default_embed_init,
          mlx_initializers.variance_scaling(
              1.0, 'fan_in', 'normal', out_axis=0
          ),
      ),
      (
          'lecun_normal',
          nn.initializers.lecun_normal(),
          mlx_initializers.variance_scaling(1.0, 'fan_in', 'truncated_normal'),
      ),
      (
          'glorot_uniform_custom_axes',
          nn.initializers.glorot_uniform(in_axis=0, out_axis=(1, 2)),
          mlx_initializers.variance_scaling(
              1.0, 'fan_avg', 'uniform', in_axis=0, out_axis=(1, 2)
          ),
      ),
      (
          'he_normal',
          nn.initializers.he_normal(),
          mlx_initializers.variance_scaling(2.0, 'fan_in', 'truncated_normal'),
      ),
  )
  def test_mapped_initializer_matches_mlx_factory(self, jax_init, expected):
    # Equal samples from the same key show that the JAX initializer's
    # arguments were read and passed to the right MLX factory.
    mlx_init = jax_to_mlx.map_initializer(jax_init)
    key = mx.random.key(0)
    np.testing.assert_array_equal(
        np.array(mlx_init(key, (4, 6, 8), mx.float32)),
        np.array(expected(key, (4, 6, 8), mx.float32)),
    )

  def test_zero_d_jax_array_args(self):
    key = mx.random.key(0)
    cases = [
        (
            nn.initializers.normal(jnp.asarray(0.5)),
            mlx_initializers.normal(0.5),
        ),
        (
            nn.initializers.uniform(jnp.asarray(0.3)),
            mlx_initializers.uniform(0.3),
        ),
        (
            nn.initializers.variance_scaling(
                jnp.asarray(2.0), 'fan_in', 'normal'
            ),
            mlx_initializers.variance_scaling(2.0, 'fan_in', 'normal'),
        ),
    ]
    for jax_init, expected in cases:
      mlx_init = jax_to_mlx.map_initializer(jax_init)
      np.testing.assert_array_equal(
          np.array(mlx_init(key, (4, 6), mx.float32)),
          np.array(expected(key, (4, 6), mx.float32)),
      )

  @parameterized.named_parameters(
      ('normal', nn.initializers.normal(0.5, dtype=jnp.bfloat16), mx.bfloat16),
      (
          'variance_scaling',
          nn.initializers.lecun_normal(dtype=jnp.float16),
          mx.float16,
      ),
      # Canonicalized: tests run without jax_enable_x64.
      ('canonicalized', nn.initializers.uniform(dtype=jnp.float64), mx.float32),
      # No dtype given: the MLX factory default.
      ('default', nn.initializers.normal(0.5), mx.float32),
  )
  def test_mapped_initializer_default_dtype(self, jax_init, expected):
    # Called without a dtype, the MLX initializer uses the JAX one's default.
    mlx_init = jax_to_mlx.map_initializer(jax_init)
    self.assertEqual(mlx_init(mx.random.key(0), (4, 8)).dtype, expected)
    # A dtype passed at call time overrides it.
    self.assertEqual(
        mlx_init(mx.random.key(0), (4, 8), mx.float32).dtype, mx.float32
    )

  def test_mlx_initializer_is_returned_unchanged(self):
    mlx_init = mlx_initializers.lecun_normal()
    self.assertIs(jax_to_mlx.map_initializer(mlx_init), mlx_init)
    self.assertIs(
        jax_to_mlx.map_initializer(mlx_initializers.ones),
        mlx_initializers.ones,
    )

  @parameterized.named_parameters(
      ('constant', nn.initializers.constant(3.0)),
      ('lambda', lambda key, shape, dtype=None: jnp.zeros(shape, dtype)),
      ('orthogonal', nn.initializers.orthogonal()),
  )
  def test_unsupported_initializer_raises(self, init):
    with self.assertRaisesRegex(ValueError, 'Unsupported initializer'):
      jax_to_mlx.map_initializer(init)


class MapActivationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('abs', jnp.abs),
      ('elu', jax.nn.elu),
      ('exp', jnp.exp),
      ('gelu', jax.nn.gelu),
      ('leaky_relu', jax.nn.leaky_relu),
      ('log', jnp.log),
      ('log_sigmoid', jax.nn.log_sigmoid),
      ('log_softmax', jax.nn.log_softmax),
      ('relu', jax.nn.relu),
      ('relu6', jax.nn.relu6),
      ('sigmoid', jax.nn.sigmoid),
      ('softmax', jax.nn.softmax),
      ('softplus', jax.nn.softplus),
      ('swish', jax.nn.swish),
      ('tanh', jnp.tanh),
  )
  def test_mapped_activation_matches_jax(self, jax_fn):
    x = np.random.default_rng(0).normal(scale=4.0, size=(3, 7))
    x = x.astype(np.float32)
    if jax_fn is jnp.log:
      x = np.abs(x) + 0.1
    mlx_fn = jax_to_mlx.map_activation(jax_fn)
    assert mlx_fn is not None
    self.assertIsNot(mlx_fn, jax_fn)
    np.testing.assert_allclose(
        np.array(mlx_fn(mx.array(x))),
        np.asarray(jax_fn(jnp.asarray(x))),
        rtol=1e-5,
        atol=1e-6,
    )

  def test_gelu_uses_tanh_approximation(self):
    # At x = 1.0, tanh-approximated GELU is 0.84119199, whereas exact erf GELU
    # is 0.84134475 (differing by 1.53e-4).
    mlx_fn = jax_to_mlx.map_activation(jax.nn.gelu)
    assert mlx_fn is not None
    y = mlx_fn(mx.array(1.0, dtype=mx.float32))
    self.assertEqual(y.dtype, mx.float32)
    np.testing.assert_allclose(
        np.array(y), np.float32(0.84119199), rtol=0.0, atol=1e-6
    )
    self.assertFalse(
        np.allclose(np.array(y), np.float32(0.84134475), rtol=0.0, atol=1e-6)
    )

  @parameterized.named_parameters(
      ('jax_silu', jax.nn.silu, mlx_nn.silu),
      ('jax_swish', jax.nn.swish, mlx_nn.silu),
      ('jax_tanh', jax.nn.tanh, mx.tanh),
      ('flax_relu', nn.relu, mlx_nn.relu),
      ('flax_gelu', nn.gelu, mlx_nn.gelu_approx),
      ('flax_swish', nn.swish, mlx_nn.silu),
      ('flax_tanh', nn.tanh, mx.tanh),
  )
  def test_alias_maps_to_mlx_function(self, alias, expected):
    self.assertIs(jax_to_mlx.map_activation(alias), expected)

  def test_non_jax_callable_is_returned_unchanged(self):
    scale_two = lambda x: 2.0 * x
    partial_py = functools.partial(_times_three_plus_one)
    for fn in (
        _times_three_plus_one,
        scale_two,
        partial_py,
        _UnhashableDouble(),
        mlx_nn.silu,
        mx.tanh,
    ):
      with self.subTest(fn=fn):
        self.assertIs(jax_to_mlx.map_activation(fn), fn)
    self.assertIsNone(jax_to_mlx.map_activation(None))
    self.assertIs(
        jax_to_mlx.convert_config(jax_simple.Lambda.Config(scale_two)).fn,
        scale_two,
    )

  @parameterized.named_parameters(
      ('jnp_sin', jnp.sin),
      ('jax_hard_swish', jax.nn.hard_swish),
      ('flax_prelu', nn.PReLU()),
      (
          'functools_partial_gelu',
          functools.partial(jax.nn.gelu, approximate=False),
      ),
      (
          'jax_partial_gelu',
          jax.tree_util.Partial(jax.nn.gelu, approximate=False),
      ),
      ('jax_partial_gelu_no_args', jax.tree_util.Partial(jax.nn.gelu)),
      ('sl_jax_callable', jax_simple.Identity.Config),
  )
  def test_unsupported_jax_or_flax_callable_raises(self, fn):
    with self.assertRaisesRegex(ValueError, 'Unsupported JAX/Flax activation'):
      jax_to_mlx.map_activation(fn)
    with self.assertRaisesRegex(ValueError, 'Unsupported JAX/Flax activation'):
      jax_to_mlx.convert_config(jax_simple.GatedUnit.Config(fn, jax.nn.sigmoid))


class ToMxDtypeTest(parameterized.TestCase):

  @parameterized.parameters(
      (jnp.float32, mx.float32),
      (jnp.bfloat16, mx.bfloat16),
      (jnp.float16, mx.float16),
      (jnp.int32, mx.int32),
      (jnp.uint8, mx.uint8),
      (jnp.bool_, mx.bool_),
      (np.dtype('int8'), mx.int8),
      (np.complex64, mx.complex64),
      ('float32', mx.float32),
      (mx.int16, mx.int16),
  )
  def test_to_mx_dtype(self, dtype, expected):
    self.assertEqual(jax_to_mlx.to_mx_dtype(dtype), expected)

  @parameterized.parameters(
      (jnp.float64, 'float32', mx.float32),
      (np.float64, 'float32', mx.float32),
      (jnp.int64, 'int32', mx.int32),
      (jnp.uint64, 'uint32', mx.uint32),
      (jnp.complex128, 'complex64', mx.complex64),
  )
  def test_to_mx_dtype_applies_jax_canonicalization(
      self, dtype, jax_name, expected
  ):
    # Tests run without jax_enable_x64, so JAX creates 32-bit arrays for
    # 64-bit dtypes, and the MLX dtype matches them. Ignoring the JAX setting
    # would give the 64-bit MLX dtype (MLX has float64, int64, and uint64).
    self.assertEqual(jnp.zeros(1, dtype).dtype.name, jax_name)
    self.assertEqual(jax_to_mlx.to_mx_dtype(dtype), expected)

  def test_unsupported_dtype_raises(self):
    with self.assertRaisesRegex(ValueError, 'MLX does not support'):
      jax_to_mlx.to_mx_dtype(np.dtype('U3'))

  def test_to_mx_dtype_with_x64_enabled(self):
    with jax.enable_x64(True):
      self.assertEqual(jax_to_mlx.to_mx_dtype(jnp.float64), mx.float64)
      with self.assertRaisesRegex(ValueError, 'MLX does not support'):
        jax_to_mlx.to_mx_dtype(jnp.complex128)


class LoadLinenParamsTest(parameterized.TestCase):

  def _init_jax(self, jax_config, x):
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), x, training=False)
    return jax_layer, variables

  def test_embedding_table_is_loaded(self):
    jax_config = jax_simple.Embedding.Config(dimension=4, num_embeddings=10)
    table = np.arange(40, dtype=np.float32).reshape(10, 4)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(mlx_layer, {'embedding': table}, jax_config)
    np.testing.assert_array_equal(np.array(mlx_layer.embedding), table)

  def test_embedding_custom_param_name_uses_jax_config(self):
    jax_config = jax_simple.Embedding.Config(
        dimension=4, num_embeddings=10, embedding_param_name='table'
    )
    table = np.arange(40, dtype=np.float32).reshape(10, 4)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(mlx_layer, {'table': table}, jax_config)
    np.testing.assert_array_equal(np.array(mlx_layer.embedding), table)

  def test_embedding_loads_with_mlx_config(self):
    mlx_config = mlx_simple.Embedding.Config(dimension=4, num_embeddings=10)
    table = np.arange(40, dtype=np.float32).reshape(10, 4)
    mlx_layer = mlx_config.make()
    jax_to_mlx.load_linen_params(mlx_layer, {'embedding': table}, mlx_config)
    np.testing.assert_array_equal(np.array(mlx_layer.embedding), table)

  def test_embedding_missing_param_raises(self):
    jax_config = jax_simple.Embedding.Config(
        dimension=4, num_embeddings=10, embedding_param_name='table'
    )
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    with self.assertRaisesRegex(ValueError, "parameter 'table'"):
      jax_to_mlx.load_linen_params(
          mlx_layer, {'embedding': np.zeros((10, 4), np.float32)}, jax_config
      )

  def test_embedding_wrong_shape_raises(self):
    jax_config = jax_simple.Embedding.Config(dimension=4, num_embeddings=10)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    with self.assertRaisesRegex(ValueError, r'shape \(10, 4\)'):
      jax_to_mlx.load_linen_params(
          mlx_layer, {'embedding': np.zeros((4, 10), np.float32)}, jax_config
      )

  def test_embedding_from_flax_partitioned_params(self):
    jax_config = jax_simple.Embedding.Config(
        dimension=4, num_embeddings=10, embedding_sharding=(None, 'model')
    )
    x = _jax_sequence(np.zeros((1, 3), np.int32), np.ones((1, 3), bool))
    _, variables = self._init_jax(jax_config, x)
    params = variables['params']
    self.assertIsInstance(params['embedding'], flax.core.meta.AxisMetadata)
    self.assertNotIsInstance(
        nn.unbox(params['embedding']), flax.core.meta.AxisMetadata
    )
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    params_before = jax_to_mlx.collect_all_params(mlx_layer)
    jax_to_mlx.load_linen_params(mlx_layer, params, jax_config)
    self.assertEmpty(
        jax_to_mlx.check_unupdated_params(mlx_layer, params_before)
    )
    np.testing.assert_array_equal(
        np.array(mlx_layer.embedding), np.asarray(nn.unbox(params['embedding']))
    )

  def test_check_unupdated_params_flags_untouched_parameter(self):
    # Negative control: an untouched parameter is reported as unupdated.
    mlx_layer = jax_to_mlx.convert_config(
        jax_simple.Embedding.Config(dimension=4, num_embeddings=10)
    ).make()
    params_before = jax_to_mlx.collect_all_params(mlx_layer)
    self.assertEqual(
        jax_to_mlx.check_unupdated_params(mlx_layer, params_before),
        [('embedding',)],
    )

  def test_conv1d_kernel_and_bias_are_loaded(self):
    jax_config = jax_convolution.Conv1D.Config(filters=4, kernel_size=3)
    # JAX shape: (kernel_size=3, in_features=2, filters=4)
    kernel = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    bias = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
    for config in (jax_config, jax_to_mlx.convert_config(jax_config)):
      mlx_layer = jax_to_mlx.convert_config(config).make()
      jax_to_mlx.load_linen_params(
          mlx_layer, {'kernel': kernel, 'bias': bias}, config
      )
      # MLX shape: (filters=4, kernel_size=3, in_features=2)
      np.testing.assert_array_equal(
          np.array(mlx_layer.kernel), np.transpose(kernel, (2, 0, 1))
      )
      np.testing.assert_array_equal(np.array(mlx_layer.bias), bias)

  def test_conv2d_transpose_flips_spatial_axes_and_transposes(self):
    jax_config = jax_convolution.Conv2DTranspose.Config(
        filters=4, kernel_size=(2, 3), groups=2, use_bias=False
    )
    # JAX shape: (kt=2, kh=3, in_per_group=2, filters=4)
    kernel = np.arange(48, dtype=np.float32).reshape(2, 3, 2, 4)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(mlx_layer, {'kernel': kernel}, jax_config)
    expected = np.transpose(np.flip(kernel, axis=(0, 1)), (3, 0, 1, 2))
    np.testing.assert_array_equal(np.array(mlx_layer.kernel), expected)
    self.assertNotIn('bias', mlx_layer)

  def test_conv1d_from_flax_partitioned_params(self):
    jax_config = jax_convolution.Conv1D.Config(
        filters=4,
        kernel_size=3,
        kernel_sharding=(None, None, 'model'),
        bias_sharding=('model',),
    )
    x = _jax_sequence(np.zeros((1, 5, 2), np.float32), np.ones((1, 5), bool))
    _, variables = self._init_jax(jax_config, x)
    params = variables['params']
    self.assertIsInstance(params['kernel'], flax.core.meta.AxisMetadata)
    self.assertIsInstance(params['bias'], flax.core.meta.AxisMetadata)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(
        mlx_layer,
        params,
        jax_config,
        input_spec=mlx_types.ShapeDType((2,), mx.float32),
    )
    np.testing.assert_array_equal(
        np.array(mlx_layer.kernel),
        np.transpose(np.asarray(nn.unbox(params['kernel'])), (2, 0, 1)),
    )
    np.testing.assert_array_equal(
        np.array(mlx_layer.bias), np.asarray(nn.unbox(params['bias']))
    )

  def test_conv_validation_errors_raise(self):
    jax_config = jax_convolution.Conv1D.Config(filters=4, kernel_size=3)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    with self.assertRaisesRegex(ValueError, "parameter 'kernel'"):
      jax_to_mlx.load_linen_params(mlx_layer, {}, jax_config)
    with self.assertRaisesRegex(ValueError, 'spatial dimensions'):
      jax_to_mlx.load_linen_params(
          mlx_layer, {'kernel': np.zeros((5, 2, 4), np.float32)}, jax_config
      )
    with self.assertRaisesRegex(ValueError, '4 output filters'):
      jax_to_mlx.load_linen_params(
          mlx_layer, {'kernel': np.zeros((3, 2, 6), np.float32)}, jax_config
      )
    with self.assertRaisesRegex(ValueError, 'positive input channels'):
      jax_to_mlx.load_linen_params(
          mlx_layer, {'kernel': np.zeros((3, 0, 4), np.float32)}, jax_config
      )
    with self.assertRaisesRegex(ValueError, "parameter 'bias'"):
      jax_to_mlx.load_linen_params(
          mlx_layer, {'kernel': np.zeros((3, 2, 4), np.float32)}, jax_config
      )
    with self.assertRaisesRegex(
        ValueError, r"parameter 'bias' of shape \(4,\)"
    ):
      jax_to_mlx.load_linen_params(
          mlx_layer,
          {
              'kernel': np.zeros((3, 2, 4), np.float32),
              'bias': np.zeros((2,), np.float32),
          },
          jax_config,
      )
    no_bias_config = jax_convolution.Conv1D.Config(
        filters=4, kernel_size=3, use_bias=False
    )
    with self.assertRaisesRegex(
        ValueError, r"Unexpected convolution parameters \['bias'\]"
    ):
      jax_to_mlx.load_linen_params(
          jax_to_mlx.convert_config(no_bias_config).make(),
          {
              'kernel': np.zeros((3, 2, 4), np.float32),
              'bias': np.zeros((4,), np.float32),
          },
          no_bias_config,
      )
    dw_config = jax_convolution.DepthwiseConv1D.Config(
        kernel_size=3, depth_multiplier=2
    )
    dw_layer = jax_to_mlx.convert_config(dw_config).make()
    # Invalid depthwise kernel shapes: in_per_group != 1, non-positive
    # output channels, and output channels not divisible by depth_multiplier.
    for bad_shape in ((3, 2, 4), (3, 1, 0), (3, 1, 3)):
      with self.subTest(depthwise_kernel_shape=bad_shape):
        with self.assertRaisesRegex(
            ValueError, r"depthwise convolution parameter 'kernel'"
        ):
          jax_to_mlx.load_linen_params(
              dw_layer,
              {'kernel': np.zeros(bad_shape, np.float32)},
              dw_config,
          )

  def test_conv_unsupported_options_and_params_raise(self):
    jax_config = jax_convolution.Conv1D.Config(filters=4, kernel_size=3)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    params = {
        'kernel': np.zeros((3, 2, 4), np.float32),
        'bias': np.zeros((4,), np.float32),
    }
    weight_norm_config = jax_convolution.Conv1D.Config(
        filters=4, kernel_size=3, use_weight_norm=True
    )
    with self.assertRaisesRegex(NotImplementedError, 'use_weight_norm=True'):
      jax_to_mlx.load_linen_params(mlx_layer, params, weight_norm_config)
    constraint_config = jax_convolution.Conv1D.Config(
        filters=4,
        kernel_size=3,
        kernel_constraint=jax_normalization.L2WeightNormalization.Config(),
    )
    with self.assertRaisesRegex(NotImplementedError, 'kernel_constraint'):
      jax_to_mlx.load_linen_params(mlx_layer, params, constraint_config)
    with self.assertRaisesRegex(
        ValueError, r"Unexpected convolution parameters \['scale'\]"
    ):
      jax_to_mlx.load_linen_params(
          mlx_layer,
          {**params, 'scale': np.ones((4,), np.float32)},
          jax_config,
      )

  @parameterized.named_parameters(
      (name, jax_config)
      for name, (jax_config, _) in sorted(_SIMPLE_CONVERSION_CASES.items())
      if name != 'Embedding'
  )
  def test_parameterless_layers_load_empty_params(self, jax_config):
    for config in (jax_config, jax_to_mlx.convert_config(jax_config)):
      mlx_layer = jax_to_mlx.convert_config(config).make()
      jax_to_mlx.load_linen_params(
          mlx_layer, {}, config, skip_materialization=True
      )
      self.assertEmpty(jax_to_mlx.collect_all_params(mlx_layer))

  def test_downsample1d_materializes_with_constants(self):
    jax_config = jax_simple.Downsample1D.Config(rate=3)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    src = mlx_types.Sequence(
        mx.ones((2, 5, 4), dtype=mx.float32),
        mx.ones((2, 5), dtype=mx.bool_),
    )
    jax_to_mlx.load_linen_params(
        mlx_layer,
        {},
        jax_config,
        input_spec=mlx_types.ShapeDType((4,), mx.float32),
        constants={'src': src},
    )
    self.assertEmpty(jax_to_mlx.collect_all_params(mlx_layer))

  def test_non_steppable_layer_materializes_with_layer(self):
    # Materialization calls layer() on one block when the layer does not
    # support step(). Sequence constants are sliced to batch 1 and the block
    # size, and array constants to batch 1.
    src = mlx_types.Sequence(
        mx.ones((2, 5, 4), dtype=mx.float32),
        mx.ones((2, 5), dtype=mx.bool_),
    )
    emb = mx.ones((2, 6), dtype=mx.float32)
    seen_shapes: list[
        tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    ] = []

    class NonSteppableLazyLayer(
        mlx_types.PreservesType, mlx_types.PreservesShape, mlx_types.Stateless
    ):

      @dataclasses.dataclass(frozen=True)
      class Config(mlx_types.SequenceLayerConfig):

        @override
        def make(self) -> 'NonSteppableLazyLayer':
          return NonSteppableLazyLayer(self)

      weight: mx.array | None

      def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.weight = None

      @property
      @override
      def block_size(self) -> int:
        return 3

      @property
      @override
      def supports_step(self) -> bool:
        return False

      @override
      def layer(
          self,
          x: mlx_types.Sequence,
          *,
          training: bool,
          constants: mlx_types.Constants | None = None,
      ) -> mlx_types.Sequence:
        del training
        assert constants is not None
        seen_shapes.append((
            x.values.shape,
            constants['src'].values.shape,
            constants['emb'].shape,
        ))
        if self.weight is None:
          self.weight = mx.zeros(x.channel_spec.shape, dtype=mx.float32)
        return x

      @override
      def step(
          self,
          x: mlx_types.Sequence,
          state: mlx_types.State,
          *,
          training: bool,
          constants: mlx_types.Constants | None = None,
      ) -> tuple[mlx_types.Sequence, mlx_types.State]:
        raise AssertionError('step must not run when supports_step is False')

    jax_to_mlx.register_converter(
        NonSteppableLazyLayer.Config, {'weight': ('weight', False)}
    )
    self.addCleanup(
        jax_to_mlx._MLX_CONVERTERS.pop, NonSteppableLazyLayer.Config  # pylint: disable=protected-access
    )
    non_step_config = NonSteppableLazyLayer.Config()
    non_step_layer = non_step_config.make()
    expected_weight = np.array([1.5, -2.5, 3.5, 0.5], dtype=np.float32)
    jax_to_mlx.load_linen_params(
        non_step_layer,
        {'weight': expected_weight},
        non_step_config,
        input_spec=mlx_types.ShapeDType((4,), mx.float32),
        constants={'src': src, 'emb': emb},
    )
    self.assertEqual(seen_shapes, [((1, 3, 4), (1, 3, 4), (1, 6))])
    assert non_step_layer.weight is not None
    np.testing.assert_array_equal(
        np.array(non_step_layer.weight), expected_weight
    )

  def test_unregistered_config_raises(self):
    with self.assertRaisesRegex(ValueError, 'No converter registered'):
      jax_to_mlx.load_linen_params(
          mlx_simple.Identity.Config().make(),
          {},
          jax_simple.Affine.Config(),
          skip_materialization=True,
      )

  def test_dict_transpose_dotted_path_and_batch_stats(self):
    class DummyLayer(mlx_nn.Module):

      def __init__(self):
        super().__init__()
        self.sub = mlx_nn.Linear(2, 3, bias=False)
        self.running_mean = mx.zeros((3,), dtype=mx.float32)

    class DictConfig:
      pass

    class StatsConfig:
      pass

    def load_stats(mod, params, cfg, batch_stats=None):
      del params, cfg
      assert batch_stats is not None
      self.assertIsInstance(batch_stats['mean'], np.ndarray)
      mod.running_mean = mx.array(batch_stats['mean'])

    jax_to_mlx.register_converter(DictConfig, {'kernel': ('sub.weight', True)})
    jax_to_mlx.register_converter(StatsConfig, load_stats)
    self.addCleanup(jax_to_mlx._MLX_CONVERTERS.pop, DictConfig)  # pylint: disable=protected-access
    self.addCleanup(jax_to_mlx._MLX_CONVERTERS.pop, StatsConfig)  # pylint: disable=protected-access

    layer = DummyLayer()
    kernel = np.arange(6, dtype=np.float32).reshape(2, 3)
    jax_to_mlx.load_linen_params(
        layer, {'kernel': kernel}, DictConfig(), skip_materialization=True
    )
    np.testing.assert_array_equal(np.array(layer.sub.weight), kernel.T)

    mean = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    jax_to_mlx.load_linen_params(
        layer,
        {},
        StatsConfig(),
        batch_stats={'mean': nn.Partitioned(jnp.asarray(mean), names=('c',))},
        skip_materialization=True,
    )
    np.testing.assert_array_equal(np.array(layer.running_mean), mean)

  @parameterized.named_parameters(
      (
          'dense',
          jax_dense.Dense.Config(
              features=4,
              kernel_sharding=(None, 'model'),
              bias_sharding=('model',),
          ),
          (3,),
          (3, 4),
          (4,),
      ),
      (
          'einsum_dense',
          jax_dense.EinsumDense.Config(
              equation='...nh,dnh->...d',
              output_shape=(5,),
              bias_axes='d',
              kernel_sharding=('model', None, None),
              bias_sharding=('model',),
          ),
          (2, 3),
          (5, 2, 3),
          (5,),
      ),
  )
  def test_dense_kernel_and_bias_are_loaded(
      self, jax_config, input_shape, kernel_shape, bias_shape
  ):
    def assert_loaded(config, params):
      mlx_layer = jax_to_mlx.convert_config(config).make()
      jax_to_mlx.load_linen_params(mlx_layer, params, config)
      if isinstance(mlx_layer, mlx_dense.Dense):
        assert mlx_layer.linear is not None
        kernel, bias = mlx_layer.linear.weight.T, mlx_layer.linear.bias
      else:
        kernel, bias = mlx_layer.kernel, mlx_layer.bias
      np.testing.assert_array_equal(
          np.array(kernel), np.asarray(nn.unbox(params['kernel']))
      )
      np.testing.assert_array_equal(
          np.array(bias), np.asarray(nn.unbox(params['bias']))
      )

    raw_params = {
        'kernel': (
            np.arange(math.prod(kernel_shape), dtype=np.float32).reshape(
                kernel_shape
            )
        ),
        'bias': np.arange(math.prod(bias_shape), dtype=np.float32) - 2.5,
    }
    for config in (jax_config, jax_to_mlx.convert_config(jax_config)):
      with self.subTest(config=type(config).__module__):
        assert_loaded(config, raw_params)

    # Flax init boxes sharded params in `AxisMetadata`; they load unboxed.
    x = _jax_sequence(
        np.zeros((1, 3, *input_shape), np.float32), np.ones((1, 3), bool)
    )
    _, variables = self._init_jax(jax_config, x)
    params = variables['params']
    self.assertIsInstance(params['kernel'], flax.core.meta.AxisMetadata)
    self.assertIsInstance(params['bias'], flax.core.meta.AxisMetadata)
    assert_loaded(jax_config, params)

  def test_einsum_dense_biased_none_output_dim_is_loaded(self):
    # Bias on an inferred (None) output axis absent from kernel ('a'=5).
    jax_config = jax_dense.EinsumDense.Config(
        equation='...ab,bc->...ac', output_shape=(None, 11), bias_axes='a'
    )
    kernel = np.arange(77, dtype=np.float32).reshape(7, 11)
    bias = np.arange(5, dtype=np.float32).reshape(5, 1)
    for input_spec, skip_materialization in (
        (None, False),
        (mlx_types.ShapeDType((5, 7), mx.float32), False),
        (None, True),
    ):
      mlx_layer = jax_to_mlx.convert_config(jax_config).make()
      jax_to_mlx.load_linen_params(
          mlx_layer,
          {'kernel': kernel, 'bias': bias},
          jax_config,
          input_spec=input_spec,
          skip_materialization=skip_materialization,
      )
      assert mlx_layer.kernel is not None
      assert mlx_layer.bias is not None
      np.testing.assert_array_equal(np.array(mlx_layer.kernel), kernel)
      np.testing.assert_array_equal(np.array(mlx_layer.bias), bias)

    # Mismatched materialized bias shape must still raise.
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    with self.assertRaisesRegex(
        ValueError, "Expected EinsumDense parameter 'bias' of shape \\(3, 1\\)"
    ):
      jax_to_mlx.load_linen_params(
          mlx_layer,
          {'kernel': kernel, 'bias': bias},
          jax_config,
          input_spec=mlx_types.ShapeDType((3, 7), mx.float32),
      )

  def test_invalid_dense_params_raise(self):
    dense_bias = jax_dense.Dense.Config(features=4)
    dense_no_bias = jax_dense.Dense.Config(features=4, use_bias=False)
    einsum_bias = jax_dense.EinsumDense.Config(
        equation='...a,abc->...bc', output_shape=(4, 3), bias_axes='b'
    )
    einsum_no_bias = jax_dense.EinsumDense.Config(
        equation='...nh,dnh->...d', output_shape=(5,)
    )
    input_spec_5 = {'input_spec': mlx_types.ShapeDType((5,), mx.float32)}
    skip = {'skip_materialization': True}
    dense_kernel_shape = (
        r"Expected Dense parameter 'kernel' of shape \(in_features, 4\)"
    )
    # (config, param shapes, extra `load_linen_params` kwargs, error regex).
    cases: tuple[tuple[Any, dict[str, Any], dict[str, Any], str], ...] = (
        (dense_no_bias, {}, {}, "Expected Dense parameter 'kernel'"),
        (dense_no_bias, {'kernel': (3, 4, 1)}, {}, dense_kernel_shape),
        (dense_no_bias, {'kernel': (3, 5)}, {}, dense_kernel_shape),
        (
            dense_no_bias,
            {'kernel': (3, 4)},
            input_spec_5,
            r"Expected Dense parameter 'kernel' of shape \(5, 4\)",
        ),
        (dense_bias, {'kernel': (3, 4)}, {}, "Expected Dense parameter 'bias'"),
        (
            dense_bias,
            {'kernel': (3, 4), 'bias': (5,)},
            {},
            r"Expected Dense parameter 'bias' of shape \(4,\)",
        ),
        (
            dense_no_bias,
            {'kernel': (3, 4), 'bias': (4,)},
            {},
            r"Unexpected Dense parameters \['bias'\]; expected \['kernel'\]",
        ),
        (
            dense_bias,
            {'kernel': (3, 4), 'bias': (4,), 'scale': (4,)},
            {},
            r"Unexpected Dense parameters \['scale'\]",
        ),
        (einsum_bias, {}, {}, "Expected EinsumDense parameter 'kernel'"),
        (
            einsum_bias,
            {'kernel': (2, 4)},
            {},
            "Invalid EinsumDense parameter 'kernel' shape",
        ),
        (
            einsum_bias,
            {'kernel': (2, 9, 3)},
            skip,
            "conflicts with.*on axis 'b'",
        ),
        (
            einsum_bias,
            {'kernel': (2, 4, 3)},
            {},
            "Expected EinsumDense parameter 'bias'",
        ),
        (
            einsum_bias,
            {'kernel': (2, 4, 3), 'bias': (4, 3)},
            skip,
            "Expected EinsumDense parameter 'bias' size 1 on non-bias",
        ),
        (
            einsum_no_bias,
            {'kernel': (5, 2, 3), 'bias': (5,)},
            {},
            r"Unexpected EinsumDense parameters \['bias'\]; expected",
        ),
        (
            einsum_bias,
            {'kernel': (2, 4, 3), 'bias': (4, 1), 'scale': (4,)},
            {},
            r"Unexpected EinsumDense parameters \['scale'\]",
        ),
    )
    for config, shapes, kwargs, error in cases:
      with self.subTest(config=type(config).__qualname__, shapes=shapes):
        with self.assertRaisesRegex(ValueError, error):
          jax_to_mlx.load_linen_params(
              jax_to_mlx.convert_config(config).make(),
              {k: np.zeros(shape, np.float32) for k, shape in shapes.items()},
              config,
              **kwargs,
          )

  def test_unsupported_dense_options_raise_on_load(self):
    dense = jax_dense.Dense.Config(features=4)
    einsum = jax_dense.EinsumDense.Config(
        equation='...a,ab->...b', output_shape=(4,)
    )
    dense_params = {
        'kernel': np.zeros((3, 4), np.float32),
        'bias': np.zeros((4,), np.float32),
    }
    einsum_params = {'kernel': np.zeros((3, 4), np.float32)}
    provider = _FakeQuantizationProvider()
    # (option, config of the MLX layer, params, config with the option set).
    cases = (
        (
            'kernel_constraint',
            dense,
            dense_params,
            dataclasses.replace(
                dense,
                kernel_constraint=(
                    jax_normalization.L2WeightNormalization.Config()
                ),
            ),
        ),
        (
            'einsum_factory',
            dense,
            dense_params,
            dataclasses.replace(dense, einsum_factory=lambda: jnp.einsum),
        ),
        (
            'quantization_provider',
            dense,
            dense_params,
            dataclasses.replace(dense, quantization_provider=provider),
        ),
        (
            'einsum_factory',
            einsum,
            einsum_params,
            dataclasses.replace(einsum, einsum_factory=lambda: jnp.einsum),
        ),
        (
            'quantization_provider',
            einsum,
            einsum_params,
            dataclasses.replace(einsum, quantization_provider=provider),
        ),
    )
    for option, config, params, unsupported_config in cases:
      with self.subTest(config=type(config).__qualname__, option=option):
        with self.assertRaisesRegex(NotImplementedError, option):
          jax_to_mlx.load_linen_params(
              jax_to_mlx.convert_config(config).make(),
              params,
              unsupported_config,
          )

  def test_norm_skip_materialization_preserves_loaded_weights(self):
    x = mlx_types.Sequence(
        mx.ones((2, 3, 4), dtype=mx.float32),
        mx.ones((2, 3), dtype=mx.bool_),
    )
    scale = np.array([2.0, -3.0, 4.0, -5.0], dtype=np.float32)
    bias = np.array([0.5, -1.5, 2.5, -3.5], dtype=np.float32)
    mean = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
    var = np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32)
    affine = {'scale': scale, 'bias': bias}
    for jax_config, params, batch_stats, expected in (
        (jax_normalization.LayerNormalization.Config(), affine, None, affine),
        (
            jax_normalization.GroupNormalization.Config(num_groups=2),
            affine,
            None,
            affine,
        ),
        (
            jax_normalization.RMSNormalization.Config(),
            {'scale': scale},
            None,
            {'scale': scale},
        ),
        (
            jax_normalization.BatchNormalization.Config(),
            {'BatchNorm_0': affine},
            {'BatchNorm_0': {'mean': mean, 'var': var}},
            affine | {'mean': mean, 'var': var},
        ),
    ):
      with self.subTest(layer=type(jax_config).__qualname__):
        mlx_layer = jax_to_mlx.convert_config(jax_config).make()
        jax_to_mlx.load_linen_params(
            mlx_layer,
            params,
            jax_config,
            batch_stats=batch_stats,
            skip_materialization=True,
        )
        self.assertCountEqual(
            dict(mlx.utils.tree_flatten(mlx_layer.trainable_parameters())),
            set(expected) - {'mean', 'var'},
        )
        _ = mlx_layer.layer(x, training=False)
        for key, value in expected.items():
          np.testing.assert_array_equal(
              np.array(getattr(mlx_layer, key)), value
          )

  def test_batch_norm_load_validates_before_mutating(self):
    bn_config = jax_normalization.BatchNormalization.Config()
    mlx_bn = jax_to_mlx.convert_config(bn_config).make()
    with self.assertRaisesRegex(ValueError, "BatchNormalization 'bias'"):
      jax_to_mlx.load_linen_params(
          mlx_bn,
          {
              'BatchNorm_0': {
                  'scale': np.ones(3, np.float32),
                  'bias': np.zeros(4, np.float32),
              }
          },
          bn_config,
          batch_stats={
              'BatchNorm_0': {
                  'mean': np.zeros(3, np.float32),
                  'var': np.ones(3, np.float32),
              }
          },
          skip_materialization=True,
      )
    self.assertIsNone(mlx_bn.scale)
    self.assertIsNone(mlx_bn.bias)
    self.assertIsNone(mlx_bn.mean)
    self.assertIsNone(mlx_bn.var)

  def test_norm_mixed_sign_axes_materialize_without_input_spec(self):
    x_np = np.random.default_rng(7).normal(size=(2, 3, 4, 5)).astype(np.float32)
    mask_np = np.ones((2, 3), dtype=bool)
    jax_x = _jax_sequence(x_np, mask_np)
    mlx_x = mlx_types.Sequence(mx.array(x_np), mx.array(mask_np))
    configs = (
        jax_normalization.L2Normalize.Config(axis=(2, -1)),
        jax_normalization.LayerNormalization.Config(
            axis=(2, -1),
            scale_init=nn.initializers.normal(0.5),
            bias_init=nn.initializers.normal(0.2),
        ),
        jax_normalization.RMSNormalization.Config(
            axis=(2, -1),
            scale_init=nn.initializers.normal(0.5),
        ),
    )
    for jax_config in configs:
      with self.subTest(layer=type(jax_config).__qualname__):
        jax_layer = jax_config.make()
        variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
        jax_y = _jax_apply(jax_layer, variables, jax_x)
        mlx_layer = jax_to_mlx.convert_config(jax_config).make()
        jax_to_mlx.load_linen_params(
            mlx_layer,
            variables.get('params', {}),
            jax_config,
            input_spec=None,
        )
        mlx_y = mlx_layer.layer(mlx_x, training=False)
        np.testing.assert_allclose(
            np.array(mlx_y.values),
            np.asarray(jax_y.values),
            rtol=1e-5,
            atol=1e-5,
        )

  def test_norm_load_errors(self):
    scale = np.ones((4,), np.float32)
    cases = (
        (
            jax_normalization.BatchNormalization.Config(),
            {'BatchNorm_0': {'scale': np.ones(3), 'bias': np.zeros(3)}},
            True,
            'batch_stats',
        ),
        (
            jax_normalization.LayerNormalization.Config(use_scale=False),
            {'scale': np.ones(3, np.float32), 'bias': np.zeros(3, np.float32)},
            False,
            "Unexpected 'scale'",
        ),
        (
            jax_normalization.LayerNormalization.Config(),
            {'scale': np.ones((2, 4), np.float32), 'bias': scale},
            True,
            r"'scale' with 1 positive dimension\(s\)",
        ),
        (
            jax_normalization.LayerNormalization.Config(axis=(-2, -1)),
            {'scale': scale, 'bias': scale},
            True,
            r"'scale' with 2 positive dimension\(s\)",
        ),
        (
            jax_normalization.LayerNormalization.Config(),
            {'scale': scale, 'bias': np.zeros((3,), np.float32)},
            True,
            r"'bias' of shape \(4,\), got \(3,\)",
        ),
        (
            jax_normalization.RMSNormalization.Config(),
            {'scale': np.ones((0,), np.float32)},
            True,
            r"'scale' with 1 positive dimension\(s\)",
        ),
        (
            jax_normalization.GroupNormalization.Config(num_groups=3),
            {'scale': scale, 'bias': scale},
            True,
            'divisible by num_groups=3',
        ),
    )
    for jax_config, params, skip_materialization, regex in cases:
      with self.subTest(f'{type(jax_config).__qualname__}: {regex}'):
        mlx_layer = jax_to_mlx.convert_config(jax_config).make()
        with self.assertRaisesRegex(ValueError, regex):
          jax_to_mlx.load_linen_params(
              mlx_layer,
              params,
              jax_config,
              skip_materialization=skip_materialization,
          )

    bn = jax_normalization.BatchNormalization.Config
    affine = {'scale': np.ones(3, np.float32), 'bias': np.zeros(3, np.float32)}
    stats = {'mean': np.zeros(3, np.float32), 'var': np.ones(3, np.float32)}
    bn_cases = (
        (
            bn(),
            {'BatchNorm_0': affine},
            {'BatchNorm_0': {'mean': stats['mean']}},
            r"to contain 'mean' and 'var', got \['mean'\]",
        ),
        (
            bn(),
            {'BatchNorm_0': affine},
            {'BatchNorm_0': np.zeros(3, np.float32)},
            r"to contain 'mean' and 'var', got <class 'numpy.ndarray'>",
        ),
        (
            bn(),
            {'BatchNorm_0': np.ones(3, np.float32)},
            {'BatchNorm_0': stats},
            r"params\['BatchNorm_0'\], got \['BatchNorm_0'\]",
        ),
        (
            bn(use_scale=False),
            {},
            {'BatchNorm_0': stats},
            r"params\['BatchNorm_0'\], got \[\]",
        ),
        (
            bn(use_bias=False),
            {'Other': affine},
            {'BatchNorm_0': stats},
            r"params\['BatchNorm_0'\], got \['Other'\]",
        ),
        (
            bn(),
            {'BatchNorm_0': {'bias': affine['bias']}},
            {'BatchNorm_0': stats},
            r"parameter 'scale' in params\['BatchNorm_0'\], got \['bias'\]",
        ),
    )
    for jax_config, params, batch_stats, regex in bn_cases:
      with self.subTest(regex):
        with self.assertRaisesRegex(ValueError, regex):
          jax_to_mlx.load_linen_params(
              jax_to_mlx.convert_config(jax_config).make(),
              params,
              jax_config,
              batch_stats=batch_stats,
              skip_materialization=True,
          )

  def test_add_timing_signal_loads_scale_and_validates(self):
    jax_config = jax_position.AddTimingSignal.Config(
        trainable_scale=True, param_dtype=jnp.bfloat16
    )
    for config in (jax_config, jax_to_mlx.convert_config(jax_config)):
      mlx_layer = jax_to_mlx.convert_config(config).make()
      jax_to_mlx.load_linen_params(
          mlx_layer, {'scale': np.array(0.5, dtype=np.float32)}, config
      )
      assert mlx_layer.scale is not None
      self.assertEqual(mlx_layer.scale.shape, ())
      self.assertEqual(mlx_layer.scale.dtype, mx.bfloat16)
      np.testing.assert_allclose(
          np.array(mlx_layer.scale.astype(mx.float32)),
          np.array(0.5, dtype=np.float32),
      )

    with self.assertRaisesRegex(
        ValueError, r"Missing AddTimingSignal parameters \['scale'\]"
    ):
      mlx_layer = jax_to_mlx.convert_config(jax_config).make()
      jax_to_mlx.load_linen_params(mlx_layer, {}, jax_config)

    fixed_config = jax_position.AddTimingSignal.Config(trainable_scale=False)
    with self.assertRaisesRegex(
        ValueError, r"Unexpected AddTimingSignal parameters \['scale'\]"
    ):
      mlx_fixed = jax_to_mlx.convert_config(fixed_config).make()
      jax_to_mlx.load_linen_params(
          mlx_fixed, {'scale': np.array(1.0, dtype=np.float32)}, fixed_config
      )

  def test_position_load_errors(self):
    scale = np.array(1.0, dtype=np.float32)
    trainable = jax_position.AddTimingSignal.Config(trainable_scale=True)
    fixed = jax_position.AddTimingSignal.Config(trainable_scale=False)
    rope = jax_position.ApplyRotaryPositionalEncoding.Config(
        max_wavelength=10000.0
    )
    cases = (
        (
            trainable,
            {'scale': np.ones((1,), np.float32)},
            r"'scale' of shape \(\), got \(1,\)",
        ),
        (
            trainable,
            {'scale': scale, 'bias': scale},
            r"Unexpected AddTimingSignal parameters \['bias'\]",
        ),
        (
            fixed,
            {'bias': scale},
            r"Unexpected AddTimingSignal parameters \['bias'\]",
        ),
        (
            rope,
            {'scale': scale},
            r"Unexpected ApplyRotaryPositionalEncoding parameters \['scale'\]",
        ),
        (
            trainable,
            [scale],
            'Expected AddTimingSignal parameters to be a Mapping, got list',
        ),
        (
            fixed,
            [scale],
            'Expected AddTimingSignal parameters to be a Mapping, got list',
        ),
        (
            rope,
            [scale],
            (
                'Expected ApplyRotaryPositionalEncoding parameters to be a'
                ' Mapping, got list'
            ),
        ),
    )
    for jax_config, params, regex in cases:
      with self.subTest(regex):
        with self.assertRaisesRegex(ValueError, regex):
          jax_to_mlx.load_linen_params(
              jax_to_mlx.convert_config(jax_config).make(), params, jax_config
          )

  def test_conditioning_loads_without_input_spec_and_validates(self):
    jax_config = jax_conditioning.Conditioning.Config(
        'cond',
        jax_conditioning.Conditioning.Projection.LINEAR_AFFINE,
        jax_conditioning.Conditioning.Combination.AFFINE,
        projection_channel_shape=(3,),
    )
    kernel = np.arange(30, dtype=np.float32).reshape(5, 2, 3)
    bias = np.arange(6, dtype=np.float32).reshape(2, 3)
    for config in (jax_config, jax_to_mlx.convert_config(jax_config)):
      mlx_layer = jax_to_mlx.convert_config(config).make()
      jax_to_mlx.load_linen_params(
          mlx_layer, {'dense': {'kernel': kernel, 'bias': bias}}, config
      )
      assert mlx_layer.kernel is not None and mlx_layer.bias is not None
      np.testing.assert_array_equal(np.array(mlx_layer.kernel), kernel)
      np.testing.assert_array_equal(np.array(mlx_layer.bias), bias)

    with self.assertRaisesRegex(
        ValueError, r"Missing Conditioning parameters \['dense'\]"
    ):
      mlx_layer = jax_to_mlx.convert_config(jax_config).make()
      jax_to_mlx.load_linen_params(mlx_layer, {}, jax_config)

    identity_config = jax_conditioning.Conditioning.Config(
        'cond',
        jax_conditioning.Conditioning.Projection.IDENTITY,
        jax_conditioning.Conditioning.Combination.ADD,
    )
    with self.assertRaisesRegex(ValueError, 'IDENTITY'):
      mlx_identity = jax_to_mlx.convert_config(identity_config).make()
      jax_to_mlx.load_linen_params(
          mlx_identity,
          {'dense': {'kernel': kernel, 'bias': bias}},
          identity_config,
      )

  def test_conditioning_load_errors(self):
    projection = jax_conditioning.Conditioning.Projection
    combination = jax_conditioning.Conditioning.Combination
    affine_c3 = jax_conditioning.Conditioning.Config(
        'cond',
        projection.LINEAR_AFFINE,
        combination.AFFINE,
        projection_channel_shape=(3,),
    )
    affine = jax_conditioning.Conditioning.Config(
        'cond', projection.LINEAR_AFFINE, combination.AFFINE
    )
    linear = jax_conditioning.Conditioning.Config(
        'cond', projection.LINEAR, combination.ADD
    )
    identity = jax_conditioning.Conditioning.Config(
        'cond', projection.IDENTITY, combination.ADD
    )

    def zeros(*shape: int) -> np.ndarray:
      return np.zeros(shape, np.float32)

    def dense(kernel: np.ndarray, bias: np.ndarray) -> dict[str, Any]:
      return {'dense': {'kernel': kernel, 'bias': bias}}

    k523, b23 = zeros(5, 2, 3), zeros(2, 3)
    # Each case is (name, config, params, preloaded (kernel, bias), regex).
    cases = (
        (
            'not_mapping',
            affine_c3,
            [k523],
            (None, None),
            'Expected Conditioning parameters to be a Mapping, got list',
        ),
        (
            'identity_not_mapping',
            identity,
            [k523],
            (None, None),
            'Expected IDENTITY Conditioning parameters to be a Mapping',
        ),
        (
            'unexpected_top_level',
            affine_c3,
            dense(k523, b23) | {'extra': b23},
            (None, None),
            r"Unexpected Conditioning parameters \['extra'\]",
        ),
        (
            'dense_not_mapping',
            affine_c3,
            {'dense': [k523, b23]},
            (None, None),
            'Expected Conditioning dense parameters to be a Mapping, got list',
        ),
        (
            'unexpected_nested',
            affine_c3,
            {'dense': {'kernel': k523, 'bias': b23, 'scale': b23}},
            (None, None),
            r"Unexpected Conditioning dense parameters \['scale'\]",
        ),
        (
            'missing_kernel',
            affine_c3,
            {'dense': {'bias': b23}},
            (None, None),
            r"Missing Conditioning dense parameters \['kernel'\]",
        ),
        (
            'missing_bias',
            affine_c3,
            {'dense': {'kernel': k523}},
            (None, None),
            r"Missing Conditioning dense parameters \['bias'\]",
        ),
        (
            'zero_sized_kernel',
            affine_c3,
            dense(zeros(0, 2, 3), b23),
            (None, None),
            'Expected nonempty Conditioning dense kernel/bias',
        ),
        (
            'zero_sized_bias',
            linear,
            dense(zeros(5, 0), zeros(0)),
            (None, None),
            'Expected nonempty Conditioning dense kernel/bias',
        ),
        (
            'incompatible_kernel_bias',
            affine_c3,
            dense(zeros(5, 2, 4), b23),
            (None, None),
            'Incompatible Conditioning dense kernel/bias shapes',
        ),
        (
            'affine_leading_dim',
            affine,
            dense(zeros(5, 3, 3), zeros(3, 3)),
            (None, None),
            'Expected LINEAR_AFFINE Conditioning bias leading dim 2',
        ),
        (
            'projection_channel_shape',
            affine_c3,
            dense(zeros(5, 2, 4), zeros(2, 4)),
            (None, None),
            r'Expected Conditioning bias shape \(2, 3\), got \(2, 4\)',
        ),
        (
            'materialized_kernel',
            linear,
            dense(zeros(5, 4), zeros(4)),
            (zeros(6, 4), None),
            r'Expected Conditioning kernel shape \(6, 4\), got \(5, 4\)',
        ),
        (
            'materialized_bias',
            linear,
            dense(zeros(5, 4), zeros(4)),
            (None, zeros(3)),
            r'Expected Conditioning bias shape \(3,\), got \(4,\)',
        ),
    )
    for name, jax_config, params, (kernel, bias), regex in cases:
      with self.subTest(name):
        mlx_layer = jax_to_mlx.convert_config(jax_config).make()
        if kernel is not None:
          mlx_layer.kernel = mx.array(kernel)
        if bias is not None:
          mlx_layer.bias = mx.array(bias)
        with self.assertRaisesRegex(ValueError, regex):
          jax_to_mlx.load_linen_params(mlx_layer, params, jax_config)

  def test_conditioning_loads_with_batched_constants(self):
    jax_config = jax_conditioning.Conditioning.Config(
        'cond',
        jax_conditioning.Conditioning.Projection.LINEAR,
        jax_conditioning.Conditioning.Combination.ADD,
    )
    rng = np.random.default_rng(0)
    kernel = rng.standard_normal((5, 4)).astype(np.float32)
    bias = rng.standard_normal((4,)).astype(np.float32)
    cond = rng.standard_normal((3, 5)).astype(np.float32)
    x = rng.standard_normal((3, 2, 4)).astype(np.float32)
    # The tensor constant broadcasts over time.
    expected = x + (cond @ kernel + bias)[:, None, :]
    cond_seq = mlx_types.Sequence(
        mx.array(np.repeat(cond[:, None, :], 2, axis=1)),
        mx.ones((3, 2), dtype=mx.bool_),
    )
    for cond_value in (mx.array(cond), cond_seq):
      for input_spec in (None, mlx_types.ShapeDType((4,), mx.float32)):
        with self.subTest(
            sequence=isinstance(cond_value, mlx_types.Sequence),
            input_spec=input_spec,
        ):
          constants = {'cond': cond_value}
          mlx_layer = jax_to_mlx.convert_config(jax_config).make()
          # Materialization uses a batch-1 dummy input, so it must slice the
          # batch-3 constants.
          jax_to_mlx.load_linen_params(
              mlx_layer,
              {'dense': {'kernel': kernel, 'bias': bias}},
              jax_config,
              input_spec=input_spec,
              constants=constants,
          )
          np.testing.assert_array_equal(np.array(mlx_layer.kernel), kernel)
          np.testing.assert_array_equal(np.array(mlx_layer.bias), bias)
          y = mlx_layer.layer(
              mlx_types.Sequence(mx.array(x), mx.ones((3, 2), dtype=mx.bool_)),
              training=False,
              constants=constants,
          )
          np.testing.assert_allclose(
              np.array(y.values), expected, rtol=1e-5, atol=1e-5
          )


class CrossBackendEquivalenceTest(parameterized.TestCase):
  """Compares a JAX layer with its converted MLX layer and loaded params."""

  def _run(
      self,
      jax_config,
      values: np.ndarray,
      mask: np.ndarray,
      *,
      input_spec=None,
      check_step: bool = False,
      train_batch_stats: bool = False,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (jax_values, jax_mask, mlx_values, mlx_mask), invalid zeroed."""
    jax_x = _jax_sequence(values, mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    if train_batch_stats:
      # One JAX training pass populates non-trivial `batch_stats`.
      _, mutated = jax_layer.apply(
          variables,
          jax_x,
          training=True,
          method=jax_layer.layer,
          mutable=['batch_stats'],
      )
      variables = {**variables, 'batch_stats': mutated['batch_stats']}
    jax_y = _jax_apply(jax_layer, variables, jax_x).mask_invalid()

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    if input_spec is None:
      input_spec = mlx_types.ShapeDType(
          values.shape[2:], mx.array(values).dtype
      )
    jax_to_mlx.load_linen_params(
        mlx_layer,
        variables.get('params', {}),
        jax_config,
        input_spec=input_spec,
        batch_stats=variables.get('batch_stats'),
    )
    _assert_parameters_visible(
        mlx_layer,
        variables.get('params', {}),
        variables.get('batch_stats'),
    )
    mlx_x = mlx_types.Sequence(mx.array(values), mx.array(mask))
    mlx_y = mlx_layer.layer(mlx_x, training=False).mask_invalid()
    self.assertEqual(mlx_y.dtype, jax_to_mlx.to_mx_dtype(jax_y.dtype))
    if check_step and mlx_layer.supports_step:
      x_padded = mlx_x.pad_time(0, mlx_layer.input_latency, valid=False)
      mlx_y_step, _ = mlx_test_utils._step_by_step(  # pylint: disable=protected-access
          mlx_layer, x_padded, block_size=mlx_layer.block_size
      )
      mlx_y_step = mlx_y_step[:, mlx_layer.output_latency :].mask_invalid()
      t_len = mlx_y.shape[1]
      np.testing.assert_array_equal(
          np.array(mlx_y_step.mask[:, :t_len]), np.array(mlx_y.mask)
      )
      np.testing.assert_allclose(
          np.array(mlx_y_step.values[:, :t_len].astype(mx.float32)),
          np.array(mlx_y.values.astype(mx.float32)),
          rtol=1e-5,
          atol=1e-5,
      )
    return (
        np.asarray(jax_y.values.astype(jnp.float32)),
        np.asarray(jax_y.mask),
        np.array(mlx_y.values.astype(mx.float32)),
        np.array(mlx_y.mask),
    )

  def _assert_equivalent(
      self, jax_config, values, mask, *, rtol=1e-5, atol=1e-6, **kwargs
  ):
    jax_values, jax_mask, mlx_values, mlx_mask = self._run(
        jax_config, values, mask, **kwargs
    )
    np.testing.assert_array_equal(mlx_mask, jax_mask)
    np.testing.assert_allclose(mlx_values, jax_values, rtol=rtol, atol=atol)
    return mlx_values

  def _float_input(self, shape=(2, 5, 4)) -> tuple[np.ndarray, np.ndarray]:
    values = np.random.default_rng(1).normal(size=shape).astype(np.float32)
    mask = np.array([[True] * 3 + [False] * (shape[1] - 3), [True] * shape[1]])
    return values, mask

  def _token_input(self) -> tuple[np.ndarray, np.ndarray]:
    values = np.array([[1, 9, 0, 3, 3], [7, 2, 2, 5, 8]], np.int32)
    mask = np.array([[True, True, True, False, False], [True] * 5])
    return values, mask

  @parameterized.named_parameters(
      ('default_init', {}),
      (
          'normal_init_custom_param_name',
          {
              'embedding_init': nn.initializers.normal(0.5),
              'embedding_param_name': 'table',
          },
      ),
      ('bfloat16_compute', {'compute_dtype': jnp.bfloat16}),
      ('bfloat16_param', {'param_dtype': jnp.bfloat16}),
  )
  def test_embedding(self, kwargs):
    jax_config = jax_simple.Embedding.Config(
        dimension=6, num_embeddings=10, **kwargs
    )
    values, mask = self._token_input()
    jax_values, _, mlx_values, _ = self._run(
        jax_config, values, mask, input_spec=mlx_types.ShapeDType((), mx.int32)
    )
    np.testing.assert_allclose(mlx_values, jax_values, rtol=1e-5, atol=1e-6)

    # Independent oracle: the output is the JAX table indexed by the tokens.
    jax_x = _jax_sequence(values, mask)
    variables = jax_config.make().init(
        jax.random.PRNGKey(0), jax_x, training=False
    )
    table = np.asarray(
        nn.unbox(variables['params'][jax_config.embedding_param_name]),
        np.float32,
    )
    if jax_config.compute_dtype is not None:
      table = table.astype(jnp.bfloat16).astype(np.float32)
    expected = np.where(mask[..., None], table[values], 0.0)
    np.testing.assert_array_equal(mlx_values, expected)

  def test_embedding_without_loading_differs(self):
    # Negative control: a fresh MLX table does not match the JAX one.
    jax_config = jax_simple.Embedding.Config(dimension=6, num_embeddings=10)
    values, mask = self._token_input()
    jax_x = _jax_sequence(values, mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    jax_y = _jax_apply(jax_layer, variables, jax_x)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    mlx_y = mlx_layer.layer(
        mlx_types.Sequence(mx.array(values), mx.array(mask)), training=False
    )
    self.assertFalse(
        np.allclose(np.array(mlx_y.values), np.asarray(jax_y.values))
    )

  def test_scale(self):
    values, mask = self._float_input()
    scale = np.array([2.5, -1.0, 0.0, 4.0], np.float32)
    mlx_values = self._assert_equivalent(
        jax_simple.Scale.Config(scale=scale), values, mask
    )
    np.testing.assert_allclose(
        mlx_values, np.where(mask[..., None], values * scale, 0.0), rtol=1e-6
    )

  def test_add(self):
    values, mask = self._float_input()
    shift = np.array([1.5, -2.0, 0.0, 3.25], np.float32)
    mlx_values = self._assert_equivalent(
        jax_simple.Add.Config(shift=shift), values, mask
    )
    np.testing.assert_allclose(
        mlx_values, np.where(mask[..., None], values + shift, 0.0), rtol=1e-6
    )

  def test_one_hot(self):
    values, mask = self._token_input()
    mlx_values = self._assert_equivalent(
        jax_simple.OneHot.Config(depth=10), values, mask
    )
    expected = np.where(
        mask[..., None], np.eye(10, dtype=np.float32)[values], 0.0
    )
    np.testing.assert_array_equal(mlx_values, expected)

  @parameterized.named_parameters(
      ('flatten_2d', jax_simple.Flatten.Config(), (4, 3), (12,)),
      ('reshape', jax_simple.Reshape.Config(output_shape=(2, 4)), (8,), (2, 4)),
      ('expand_dims', jax_simple.ExpandDims.Config(axis=-1), (8,), (8, 1)),
      (
          'expand_dims_multi_axis',
          jax_simple.ExpandDims.Config(axis=(0, -1)),
          (4, 3),
          (1, 4, 3, 1),
      ),
      ('squeeze_all', jax_simple.Squeeze.Config(), (8, 1), (8,)),
      (
          'squeeze_axis',
          jax_simple.Squeeze.Config(axis=-1),
          (1, 8, 1),
          (1, 8),
      ),
      ('transpose_default', jax_simple.Transpose.Config(), (4, 3), (3, 4)),
      (
          'transpose_axes',
          jax_simple.Transpose.Config(axes=(4, 2, 3)),
          (2, 3, 4),
          (4, 2, 3),
      ),
  )
  def test_shape_ops(self, jax_config, channel_shape, expected_channel_shape):
    values, mask = self._float_input(shape=(2, 5) + channel_shape)
    mlx_values = self._assert_equivalent(jax_config, values, mask)
    self.assertEqual(mlx_values.shape, (2, 5) + expected_channel_shape)

  @parameterized.named_parameters(
      (
          'downsample_2',
          jax_simple.Downsample1D.Config(rate=2),
          (2, 12, 8),
          (2, 6, 8),
      ),
      (
          'downsample_3',
          jax_simple.Downsample1D.Config(rate=3),
          (2, 12, 8),
          (2, 4, 8),
      ),
      (
          'downsample_3_ragged',
          jax_simple.Downsample1D.Config(rate=3),
          (2, 5, 8),
          (2, 2, 8),
      ),
      (
          'downsample_4',
          jax_simple.Downsample1D.Config(rate=4),
          (2, 12, 16),
          (2, 3, 16),
      ),
      (
          'upsample_2',
          jax_simple.Upsample1D.Config(rate=2),
          (2, 12, 8),
          (2, 24, 8),
      ),
      (
          'upsample_3',
          jax_simple.Upsample1D.Config(rate=3),
          (2, 12, 8),
          (2, 36, 8),
      ),
  )
  def test_sampling_1d(self, jax_config, shape, expected_shape):
    values, mask = self._float_input(shape=shape)
    mlx_values = self._assert_equivalent(jax_config, values, mask)
    self.assertEqual(mlx_values.shape, expected_shape)

  def test_lambda_backend_agnostic_fn(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.Lambda.Config(_times_three_plus_one), values, mask
    )
    np.testing.assert_allclose(
        mlx_values,
        np.where(mask[..., None], values * 3.0 + 1.0, 0.0),
        rtol=1e-6,
    )

  def test_lambda_jax_activation(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.Lambda.Config(jnp.tanh), values, mask
    )
    np.testing.assert_allclose(
        mlx_values,
        np.where(mask[..., None], np.tanh(values), 0.0),
        rtol=1e-5,
        atol=1e-6,
    )

  def test_dropout_eval_is_identity(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.Dropout.Config(rate=0.5, broadcast_dims=(1,)), values, mask
    )
    np.testing.assert_array_equal(
        mlx_values, np.where(mask[..., None], values, 0.0)
    )

  def test_upsample2d(self):
    values, mask = self._float_input(shape=(2, 5, 3, 2))
    mlx_values = self._assert_equivalent(
        jax_simple.Upsample2D.Config(rate=(2, 3)), values, mask
    )
    upsampled_mask = np.repeat(mask, 2, axis=1)
    expected = np.repeat(np.repeat(values, 2, axis=1), 3, axis=2)
    np.testing.assert_array_equal(
        mlx_values, np.where(upsampled_mask[..., None, None], expected, 0.0)
    )

  @parameterized.named_parameters(
      ('gated_unit', jax_simple.GatedUnit.Config(jax.nn.swish, jax.nn.sigmoid)),
      (
          'gated_unit_interleave',
          jax_simple.GatedUnit.Config(
              jax.nn.swish, jax.nn.sigmoid, interleave=True
          ),
      ),
      ('gated_unit_no_gate', jax_simple.GatedUnit.Config(jnp.tanh, None)),
      ('gated_unit_geglu', jax_simple.GatedUnit.Config(None, jax.nn.gelu)),
      ('gated_linear_unit', jax_simple.GatedLinearUnit.Config()),
      ('gated_tanh_unit', jax_simple.GatedTanhUnit.Config()),
  )
  def test_gated_units(self, jax_config):
    values, mask = self._float_input()
    self._assert_equivalent(jax_config, values, mask)

  def test_gated_unit_interleave_oracle(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.GatedUnit.Config(
            jax.nn.swish, jax.nn.sigmoid, interleave=True
        ),
        values,
        mask,
    )
    feature = values[..., 0::2].astype(np.float64)
    gate = values[..., 1::2].astype(np.float64)
    expected = (
        (feature / (1.0 + np.exp(-feature))) / (1.0 + np.exp(-gate))
    ).astype(np.float32)
    np.testing.assert_allclose(
        mlx_values,
        np.where(mask[..., None], expected, 0.0),
        rtol=1e-5,
        atol=1e-6,
    )
    half_feature, half_gate = np.split(values.astype(np.float64), 2, axis=-1)
    non_interleaved = (
        (half_feature / (1.0 + np.exp(-half_feature)))
        / (1.0 + np.exp(-half_gate))
    ).astype(np.float32)
    self.assertFalse(
        np.allclose(mlx_values, np.where(mask[..., None], non_interleaved, 0.0))
    )

  def test_gated_unit_geglu_oracle(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.GatedUnit.Config(None, jax.nn.gelu), values, mask
    )
    feature, gate = np.split(values.astype(np.float64), 2, axis=-1)
    inner = math.sqrt(2.0 / math.pi) * (gate + 0.044715 * gate**3)
    expected = (feature * 0.5 * gate * (1.0 + np.tanh(inner))).astype(
        np.float32
    )
    np.testing.assert_allclose(
        mlx_values,
        np.where(mask[..., None], expected, 0.0),
        rtol=1e-5,
        atol=1e-6,
    )

  def test_gated_tanh_unit_oracle(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.GatedTanhUnit.Config(), values, mask
    )
    feature, gate = np.split(values, 2, axis=-1)
    expected = np.tanh(feature) / (1.0 + np.exp(-gate))
    np.testing.assert_allclose(
        mlx_values,
        np.where(mask[..., None], expected, 0.0),
        rtol=1e-5,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      (
          'embedding',
          jax_simple.Embedding.Config(
              dimension=6, num_embeddings=10, embedding_param_name='table'
          ),
          True,
          (2, 6),
      ),
      (
          'downsample1d',
          jax_simple.Downsample1D.Config(rate=2),
          False,
          (2, 6, 4),
      ),
      (
          'upsample1d',
          jax_simple.Upsample1D.Config(rate=2),
          False,
          (2, 4, 4),
      ),
      (
          'upsample2d',
          jax_simple.Upsample2D.Config(rate=(2, 3)),
          False,
          (2, 4, 3, 2),
      ),
      (
          'gated_unit_interleave',
          jax_simple.GatedUnit.Config(
              jax.nn.swish, jax.nn.sigmoid, interleave=True
          ),
          False,
          (2, 6, 4),
      ),
  )
  def test_step_equivalence(self, jax_config, is_tokens, shape):
    if is_tokens:
      values = np.array(
          [[1, 9, 0, 3, 3, 4], [7, 2, 2, 5, 8, 1]], dtype=np.int32
      )
      mask = np.array([[True, True, True, True, False, False], [True] * 6])
    else:
      values, mask = self._float_input(shape=shape)

    jax_x = _jax_sequence(values, mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    bound_jax = jax_layer.bind(variables)

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    mlx_spec = mlx_types.ShapeDType(values.shape[2:], mx.array(values).dtype)
    jax_to_mlx.load_linen_params(
        mlx_layer,
        variables.get('params', {}),
        jax_config,
        input_spec=mlx_spec,
    )

    batch_size, time_steps = values.shape[:2]
    block_size = mlx_layer.block_size
    self.assertEqual(block_size, bound_jax.block_size)

    jax_spec = jax_types.ShapeDType(values.shape[2:], jax_x.values.dtype)
    jax_state = bound_jax.get_initial_state(
        batch_size, jax_spec, training=False
    )
    mlx_state = mlx_layer.get_initial_state(
        batch_size, mlx_spec, training=False
    )
    mlx_x = mlx_types.Sequence(mx.array(values), mx.array(mask))

    mlx_blocks = []
    for start in range(0, time_steps, block_size):
      jax_block, jax_state = bound_jax.step(
          jax_x[:, start : start + block_size], jax_state, training=False
      )
      mlx_block, mlx_state = mlx_layer.step(
          mlx_x[:, start : start + block_size], mlx_state, training=False
      )
      jax_block = jax_block.mask_invalid()
      mlx_block = mlx_block.mask_invalid()
      np.testing.assert_array_equal(
          np.array(mlx_block.mask), np.asarray(jax_block.mask)
      )
      np.testing.assert_allclose(
          np.array(mlx_block.values.astype(mx.float32)),
          np.asarray(jax_block.values.astype(jnp.float32)),
          rtol=1e-5,
          atol=1e-6,
      )
      mlx_blocks.append(mlx_block)

    mlx_step_values = np.concatenate(
        [np.array(b.values.astype(mx.float32)) for b in mlx_blocks], axis=1
    )
    mlx_step_mask = np.concatenate(
        [np.array(b.mask) for b in mlx_blocks], axis=1
    )
    mlx_layer_y = mlx_layer.layer(mlx_x, training=False).mask_invalid()
    np.testing.assert_array_equal(mlx_step_mask, np.array(mlx_layer_y.mask))
    np.testing.assert_allclose(
        mlx_step_values,
        np.array(mlx_layer_y.values.astype(mx.float32)),
        rtol=1e-5,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      ('relu', jax_simple.Relu.Config()),
      ('swish', jax_simple.Swish.Config()),
      ('tanh', jax_simple.Tanh.Config()),
      ('sigmoid', jax_simple.Sigmoid.Config()),
      ('gelu_approximate', jax_simple.Gelu.Config(approximate=True)),
      ('gelu_exact', jax_simple.Gelu.Config(approximate=False)),
      ('elu', jax_simple.Elu.Config(alpha=0.5)),
      ('leaky_relu', jax_simple.LeakyRelu.Config(negative_slope=0.2)),
      ('softplus', jax_simple.Softplus.Config()),
      ('softmax', jax_simple.Softmax.Config()),
      ('abs', jax_simple.Abs.Config()),
      ('cast', jax_simple.Cast.Config(jnp.bfloat16)),
      ('checkpoint_name', jax_simple.CheckpointName.Config('ckpt')),
      ('exp', jax_simple.Exp.Config()),
      ('identity', jax_simple.Identity.Config()),
      ('logging', jax_simple.Logging.Config(prefix='test')),
      ('mask_invalid', jax_simple.MaskInvalid.Config()),
  )
  def test_pointwise_activation(self, jax_config):
    values, mask = self._float_input()
    self._assert_equivalent(jax_config, values, mask)

  def test_log(self):
    values, mask = self._float_input()
    self._assert_equivalent(jax_simple.Log.Config(), np.abs(values) + 0.1, mask)

  def test_swish_oracle(self):
    values, mask = self._float_input()
    mlx_values = self._assert_equivalent(
        jax_simple.Swish.Config(), values, mask
    )
    expected = values / (1.0 + np.exp(-values))
    np.testing.assert_allclose(
        mlx_values,
        np.where(mask[..., None], expected, 0.0),
        rtol=1e-5,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      (
          'conv1d_causal_stride2_groups2',
          jax_convolution.Conv1D.Config(
              filters=6,
              kernel_size=3,
              strides=2,
              padding='causal',
              groups=2,
              bias_init=nn.initializers.normal(0.1),
              activation=jax.nn.swish,
          ),
      ),
      (
          'conv1d_causal_valid',
          jax_convolution.Conv1D.Config(
              filters=4,
              kernel_size=3,
              padding='causal_valid',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_valid_dilated',
          jax_convolution.Conv1D.Config(
              filters=4,
              kernel_size=3,
              dilation_rate=2,
              padding='valid',
              use_bias=False,
          ),
      ),
      (
          'conv1d_same',
          jax_convolution.Conv1D.Config(
              filters=4,
              kernel_size=4,
              strides=2,
              padding='same',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_reverse_causal',
          jax_convolution.Conv1D.Config(
              filters=4,
              kernel_size=3,
              strides=2,
              padding='reverse_causal',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_semicausal',
          jax_convolution.Conv1D.Config(
              filters=4,
              kernel_size=3,
              strides=2,
              padding='semicausal',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_semicausal_full',
          jax_convolution.Conv1D.Config(
              filters=4,
              kernel_size=3,
              strides=2,
              padding='semicausal_full',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'depthwise_conv1d',
          jax_convolution.DepthwiseConv1D.Config(
              kernel_size=3,
              strides=2,
              depth_multiplier=2,
              dilation_rate=2,
              padding='causal',
              bias_init=nn.initializers.normal(0.1),
              activation=jax.nn.relu,
          ),
      ),
      (
          'conv1d_transpose_causal_groups2',
          jax_convolution.Conv1DTranspose.Config(
              filters=6,
              kernel_size=3,
              strides=2,
              padding='causal',
              groups=2,
              bias_init=nn.initializers.normal(0.1),
              activation=jnp.tanh,
          ),
      ),
      (
          'conv1d_transpose_causal_dilated',
          jax_convolution.Conv1DTranspose.Config(
              filters=4,
              kernel_size=3,
              strides=2,
              dilation_rate=2,
              padding='causal',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_transpose_same_dilated',
          jax_convolution.Conv1DTranspose.Config(
              filters=4,
              kernel_size=3,
              strides=2,
              dilation_rate=2,
              padding='same',
              use_bias=False,
          ),
      ),
      (
          'conv1d_transpose_semicausal_full',
          jax_convolution.Conv1DTranspose.Config(
              filters=4,
              kernel_size=4,
              strides=2,
              padding='semicausal_full',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_transpose_valid',
          jax_convolution.Conv1DTranspose.Config(
              filters=4,
              kernel_size=4,
              strides=2,
              padding='valid',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
  )
  def test_convolution_1d(self, jax_config):
    values, mask = self._float_input(shape=(2, 8, 4))
    self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

  @parameterized.named_parameters(
      (
          'conv1d_causal',
          jax_convolution.Conv1D.Config(
              filters=6,
              kernel_size=3,
              padding='causal',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_causal_valid',
          jax_convolution.Conv1D.Config(
              filters=6,
              kernel_size=3,
              padding='causal_valid',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'depthwise_conv1d_causal',
          jax_convolution.DepthwiseConv1D.Config(
              kernel_size=3,
              depth_multiplier=2,
              padding='causal',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv1d_transpose_causal',
          jax_convolution.Conv1DTranspose.Config(
              filters=6,
              kernel_size=3,
              strides=2,
              padding='causal',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
  )
  def test_convolution_sparse_mask(self, jax_config):
    values = np.random.default_rng(7).normal(size=(2, 8, 4)).astype(np.float32)
    # Interior False timesteps precede valid True timesteps within the causal
    # receptive field, testing invalid-input zeroing and mask propagation.
    mask = np.array([
        [True, False, True, True, False, True, True, False],
        [False, True, True, False, True, False, True, True],
    ])
    self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

  @parameterized.named_parameters(
      (
          'conv2d_causal_groups2',
          jax_convolution.Conv2D.Config(
              filters=6,
              kernel_size=(3, 3),
              strides=(2, 1),
              dilation_rate=(1, 2),
              time_padding='causal',
              spatial_padding='same',
              groups=2,
              bias_init=nn.initializers.normal(0.1),
              activation=jax.nn.gelu,
          ),
      ),
      (
          'conv2d_explicit_spatial_padding',
          jax_convolution.Conv2D.Config(
              filters=4,
              kernel_size=(2, 3),
              strides=(1, 2),
              time_padding='valid',
              spatial_padding=(1, 2),
              use_bias=False,
          ),
      ),
      (
          'conv2d_transpose_causal_groups2',
          jax_convolution.Conv2DTranspose.Config(
              filters=6,
              kernel_size=(3, 2),
              strides=(2, 2),
              time_padding='causal',
              spatial_padding='same',
              groups=2,
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv2d_semicausal_full',
          jax_convolution.Conv2D.Config(
              filters=4,
              kernel_size=(3, 2),
              strides=(2, 1),
              time_padding='semicausal_full',
              spatial_padding='same',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv2d_transpose_causal_dilated',
          jax_convolution.Conv2DTranspose.Config(
              filters=4,
              kernel_size=(3, 2),
              strides=(2, 2),
              dilation_rate=(2, 2),
              time_padding='causal',
              spatial_padding='same',
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv2d_transpose_explicit_spatial_padding',
          jax_convolution.Conv2DTranspose.Config(
              filters=4,
              kernel_size=(2, 3),
              strides=(2, 2),
              time_padding='causal',
              spatial_padding=(1, 2),
              bias_init=nn.initializers.normal(0.1),
          ),
      ),
      (
          'conv2d_transpose_valid',
          jax_convolution.Conv2DTranspose.Config(
              filters=4,
              kernel_size=(2, 3),
              strides=(2, 1),
              time_padding='valid',
              spatial_padding='valid',
              use_bias=False,
          ),
      ),
  )
  def test_convolution_2d(self, jax_config):
    values, mask = self._float_input(shape=(2, 6, 5, 4))
    self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

  def test_conv1d_oracle(self):
    # Independent NumPy sliding-window oracle for causal dilated Conv1D.
    jax_config = jax_convolution.Conv1D.Config(
        filters=3,
        kernel_size=2,
        strides=1,
        dilation_rate=2,
        padding='causal',
        bias_init=nn.initializers.normal(0.2),
    )
    values, mask = self._float_input(shape=(2, 5, 4))
    mlx_values = self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

    jax_x = _jax_sequence(values, mask)
    variables = jax_config.make().init(
        jax.random.PRNGKey(0), jax_x, training=False
    )
    kernel = np.asarray(nn.unbox(variables['params']['kernel']), np.float64)
    bias = np.asarray(nn.unbox(variables['params']['bias']), np.float64)

    # Zero invalid input positions and prepend (ek - 1) = 2 causal zeros.
    masked_in = np.where(mask[..., None], values.astype(np.float64), 0.0)
    padded_in = np.pad(masked_in, ((0, 0), (2, 0), (0, 0)))
    expected = np.zeros((2, 5, 3), dtype=np.float64)
    for t in range(5):
      expected[:, t, :] = (
          padded_in[:, t, :] @ kernel[0]
          + padded_in[:, t + 2, :] @ kernel[1]
          + bias
      )
    expected = np.where(mask[..., None], expected, 0.0).astype(np.float32)
    np.testing.assert_allclose(mlx_values, expected, rtol=1e-5, atol=1e-5)

  def test_conv1d_transpose_oracle(self):
    # Independent NumPy scatter-add oracle for causal Conv1DTranspose.
    jax_config = jax_convolution.Conv1DTranspose.Config(
        filters=3,
        kernel_size=3,
        strides=2,
        padding='causal',
        bias_init=nn.initializers.normal(0.2),
    )
    values, mask = self._float_input(shape=(2, 4, 2))
    mlx_values = self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

    jax_x = _jax_sequence(values, mask)
    variables = jax_config.make().init(
        jax.random.PRNGKey(0), jax_x, training=False
    )
    kernel = np.asarray(nn.unbox(variables['params']['kernel']), np.float64)
    bias = np.asarray(nn.unbox(variables['params']['bias']), np.float64)

    # JAX Conv1DTranspose uses lax.conv_general_dilated with lhs_dilation=2
    # and explicit causal padding=(ek - 1, stride - 1) = (2, 1), which means
    # input step t scatters kernel[::-1][k] to output step 2 * t + k.
    masked_in = np.where(mask[..., None], values.astype(np.float64), 0.0)
    flipped_kernel = kernel[::-1]
    full_out = np.zeros((2, 4 * 2 + 1, 3), dtype=np.float64)
    for t in range(4):
      for k in range(3):
        full_out[:, 2 * t + k, :] += masked_in[:, t, :] @ flipped_kernel[k]
    out_mask = np.repeat(mask, 2, axis=1)
    expected = np.where(
        out_mask[..., None], full_out[:, :8, :] + bias, 0.0
    ).astype(np.float32)
    np.testing.assert_allclose(mlx_values, expected, rtol=1e-5, atol=1e-5)

  def test_conv1d_transpose_without_flip_differs(self):
    # Negative control: loading the unflipped JAX kernel into MLX
    # Conv1DTranspose produces the wrong time-reversed impulse response.
    jax_config = jax_convolution.Conv1DTranspose.Config(
        filters=2, kernel_size=3, strides=2, padding='causal', use_bias=False
    )
    values, mask = self._float_input(shape=(2, 4, 2))
    jax_x = _jax_sequence(values, mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    jax_y = _jax_apply(jax_layer, variables, jax_x).mask_invalid()

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    raw_k = np.asarray(nn.unbox(variables['params']['kernel']))
    mlx_layer.kernel = mx.array(np.transpose(raw_k, (2, 0, 1)))
    mlx_y = mlx_layer.layer(
        mlx_types.Sequence(mx.array(values), mx.array(mask)), training=False
    ).mask_invalid()
    self.assertFalse(
        np.allclose(np.array(mlx_y.values), np.asarray(jax_y.values), atol=1e-3)
    )

  # Dense with bias is compared against a NumPy oracle in the next test.
  @parameterized.named_parameters(
      (
          'dense_no_bias_rank4',
          jax_dense.Dense.Config(features=6, use_bias=False),
          (2, 4, 5, 7),
          1e-5,
      ),
      (
          'einsum_multihead_with_bias',
          jax_dense.EinsumDense.Config(
              equation='...nh,dnh->...d',
              output_shape=(6,),
              bias_axes='d',
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 3, 4),
          1e-5,
      ),
      (
          'einsum_broadcast_bias',
          jax_dense.EinsumDense.Config(
              equation='...a,abc->...bc',
              output_shape=(4, 3),
              bias_axes='b',
              activation=jax.nn.swish,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 6),
          1e-5,
      ),
      (
          'dense_param_bf16',
          jax_dense.Dense.Config(
              features=5,
              compute_dtype=jnp.bfloat16,
              param_dtype=jnp.bfloat16,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 4),
          2e-2,
      ),
      (
          'dense_param_fp16',
          jax_dense.Dense.Config(
              features=5,
              compute_dtype=jnp.float16,
              param_dtype=jnp.float16,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 4),
          2e-2,
      ),
      (
          'einsum_biased_none_output_dim',
          jax_dense.EinsumDense.Config(
              equation='...ab,bc->...ac',
              output_shape=(None, 11),
              bias_axes='a',
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 4, 5, 7),
          1e-5,
      ),
  )
  def test_dense_and_einsum_dense(self, jax_config, shape, tol):
    values, mask = self._float_input(shape=shape)
    self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=tol, atol=tol
    )

  def test_dense_oracle_and_untransposed_negative_control(self):
    # Square (4, 4) kernel so forgetting .T still multiplies without a shape
    # error, catching the transpose bug cleanly.
    jax_config = jax_dense.Dense.Config(
        features=4, bias_init=nn.initializers.normal(0.2)
    )
    values, mask = self._float_input(shape=(2, 5, 4))
    mlx_values = self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

    jax_x = _jax_sequence(values, mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    kernel = np.asarray(nn.unbox(variables['params']['kernel']), np.float64)
    bias = np.asarray(nn.unbox(variables['params']['bias']), np.float64)
    expected = np.where(
        mask[..., None], values.astype(np.float64) @ kernel + bias, 0.0
    ).astype(np.float32)
    np.testing.assert_allclose(mlx_values, expected, rtol=1e-5, atol=1e-5)

    # Negative control: assigning untransposed kernel produces wrong outputs.
    bad_mlx = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(bad_mlx, variables['params'], jax_config)
    assert bad_mlx.linear is not None
    bad_mlx.linear.weight = mx.array(
        np.asarray(nn.unbox(variables['params']['kernel']))
    )
    bad_y = bad_mlx.layer(
        mlx_types.Sequence(mx.array(values), mx.array(mask)), training=False
    ).mask_invalid()
    self.assertFalse(np.allclose(np.array(bad_y.values), expected, atol=1e-3))

  @parameterized.named_parameters(
      (
          'l2_single_axis',
          jax_normalization.L2Normalize.Config(),
          (2, 5, 16),
          True,
          1e-5,
      ),
      (
          'l2_multiaxis',
          jax_normalization.L2Normalize.Config(axis=[-1, -2], epsilon=1e-6),
          (2, 5, 3, 4),
          True,
          1e-5,
      ),
      (
          'layernorm_single_axis',
          jax_normalization.LayerNormalization.Config(
              scale_init=nn.initializers.normal(0.5),
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 6),
          True,
          1e-5,
      ),
      (
          'layernorm_multiaxis_no_scale',
          jax_normalization.LayerNormalization.Config(
              axis=[-1, -2],
              use_scale=False,
              bias_init=nn.initializers.normal(0.3),
          ),
          (2, 4, 3, 5),
          True,
          1e-5,
      ),
      (
          'rmsnorm_single_axis',
          jax_normalization.RMSNormalization.Config(
              scale_init=nn.initializers.normal(0.5),
          ),
          (2, 5, 6),
          True,
          1e-5,
      ),
      (
          'rmsnorm_multiaxis_fp32_off',
          jax_normalization.RMSNormalization.Config(
              axis=[-1, -2],
              reductions_in_at_least_fp32=False,
              scale_init=nn.initializers.normal(0.5),
          ),
          (2, 4, 3, 5),
          True,
          1e-5,
      ),
      (
          'groupnorm_non_cumulative',
          jax_normalization.GroupNormalization.Config(
              num_groups=3,
              cumulative=False,
              scale_init=nn.initializers.normal(0.5),
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 6),
          False,
          1e-5,
      ),
      (
          'groupnorm_cumulative_rank4',
          jax_normalization.GroupNormalization.Config(
              num_groups=2,
              axis=-2,
              cumulative=True,
              scale_init=nn.initializers.normal(0.5),
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 5, 4, 3),
          True,
          1e-5,
      ),
  )
  def test_normalizations(self, jax_config, shape, check_step, tol):
    values, mask = self._float_input(shape=shape)
    self._assert_equivalent(
        jax_config, values, mask, check_step=check_step, rtol=tol, atol=tol
    )

  @parameterized.named_parameters(
      ('unnamed_default', None, True, True),
      ('named_bn', 'bn_custom', True, True),
      ('no_affine', 'bn_no_affine', False, False),
  )
  def test_batch_normalization_trained_stats_equivalence(
      self, name, use_scale, use_bias
  ):
    jax_config = jax_normalization.BatchNormalization.Config(
        axis=-1,
        momentum=0.5,
        epsilon=1e-3,
        use_scale=use_scale,
        use_bias=use_bias,
        scale_init=nn.initializers.normal(0.5),
        bias_init=nn.initializers.normal(0.2),
        name=name,
    )
    values, mask = self._float_input(shape=(2, 5, 4))
    self._assert_equivalent(
        jax_config, values, mask, train_batch_stats=True, rtol=1e-5, atol=1e-5
    )

  @parameterized.named_parameters(
      (
          'ats_axes_trainable_phys',
          jax_position.AddTimingSignal.Config(
              min_timescale=2.0,
              max_timescale=500.0,
              trainable_scale=True,
              axes=(1,),
              only_advance_position_for_valid_timesteps=False,
          ),
          (2, 6, 3, 5),
      ),
      (
          'rope_interleaved_last_axis',
          jax_position.ApplyRotaryPositionalEncoding.Config(
              max_wavelength=10000.0,
              interleaved=True,
              only_advance_position_for_valid_timesteps=False,
          ),
          (2, 6, 3, 4),
      ),
      (
          'rope_inner_axis_offset_scale',
          jax_position.ApplyRotaryPositionalEncoding.Config(
              max_wavelength=10000.0,
              axis=-2,
              interleaved=True,
              position_offset=2.5,
              position_scale=0.5,
              only_advance_position_for_valid_timesteps=True,
          ),
          (2, 6, 4, 3),
      ),
      (
          'rope_int_offset_scale_fast_path',
          jax_position.ApplyRotaryPositionalEncoding.Config(
              max_wavelength=10000.0,
              axis=-1,
              position_offset=-3.0,
              position_scale=4.0,
              only_advance_position_for_valid_timesteps=False,
          ),
          (2, 6, 3, 4),
      ),
  )
  def test_positions(self, jax_config, shape):
    values = np.random.default_rng(5).normal(size=shape).astype(np.float32)
    mask = np.array(
        [
            [False, True, True, False, True, False],
            [True, False, True, True, False, True],
        ],
        dtype=bool,
    )
    self._assert_equivalent(
        jax_config, values, mask, check_step=True, rtol=1e-5, atol=1e-5
    )

  def test_add_timing_signal_custom_scale_and_negative_control(self):
    jax_config = jax_position.AddTimingSignal.Config(trainable_scale=True)
    values = np.random.default_rng(9).normal(size=(2, 5, 4)).astype(np.float32)
    mask = np.array(
        [[False, True, True, False, True], [True, True, False, True, False]],
        dtype=bool,
    )
    jax_x = _jax_sequence(values, mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    trained_vars = {
        **variables,
        'params': {'scale': jnp.array(0.25, dtype=jnp.float32)},
    }
    jax_y = _jax_apply(jax_layer, trained_vars, jax_x).mask_invalid()

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(mlx_layer, trained_vars['params'], jax_config)
    _assert_parameters_visible(mlx_layer, trained_vars['params'])
    mlx_x = mlx_types.Sequence(mx.array(values), mx.array(mask))
    mlx_y = mlx_layer.layer(mlx_x, training=False).mask_invalid()
    np.testing.assert_allclose(
        np.array(mlx_y.values), np.asarray(jax_y.values), rtol=1e-5, atol=1e-5
    )

    # Negative control: skipping parameter loading keeps scale == 1.0.
    unloaded_mlx = jax_to_mlx.convert_config(jax_config).make()
    unloaded_y = unloaded_mlx.layer(mlx_x, training=False).mask_invalid()
    self.assertFalse(
        np.allclose(
            np.array(unloaded_y.values), np.asarray(jax_y.values), atol=1e-2
        )
    )

  @parameterized.named_parameters(
      (
          'identity_add_nonstreaming',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.IDENTITY,
              jax_conditioning.Conditioning.Combination.ADD,
              streaming=False,
          ),
          (2, 6, 8),
          (2, 6, 8),
          False,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_affine_scale_nonstreaming',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR,
              jax_conditioning.Conditioning.Combination.AFFINE_SCALE,
              streaming=False,
              bias_init=nn.initializers.normal(0.2),
              affine_scale_offset=0.5,
          ),
          (2, 6, 4),
          (2, 6, 6),
          False,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_add_streaming',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR,
              jax_conditioning.Conditioning.Combination.ADD,
              streaming=True,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 6, 4),
          (2, 6, 5),
          False,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_affine_rank4_input_streaming',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR_AFFINE,
              jax_conditioning.Conditioning.Combination.AFFINE,
              streaming=True,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 6, 2, 4),
          (2, 6, 5),
          False,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_proj_channel_shape_nonstreaming',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR,
              jax_conditioning.Conditioning.Combination.CONCAT_BEFORE,
              projection_channel_shape=(2, 1),
              streaming=False,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 6, 2, 3),
          (2, 6, 4),
          False,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_affine_tensor_constant',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR_AFFINE,
              jax_conditioning.Conditioning.Combination.AFFINE,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 6, 4),
          (2, 5),
          True,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_scalar_cond_channel',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR,
              jax_conditioning.Conditioning.Combination.MUL,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 6, 4),
          (2, 6),
          False,
          jnp.float32,
          mx.float32,
          1e-5,
      ),
      (
          'linear_bf16_in_f32_param',
          jax_conditioning.Conditioning.Config(
              'cond',
              jax_conditioning.Conditioning.Projection.LINEAR_AFFINE,
              jax_conditioning.Conditioning.Combination.AFFINE,
              param_dtype=jnp.float32,
              bias_init=nn.initializers.normal(0.2),
          ),
          (2, 6, 4),
          (2, 6, 3),
          False,
          jnp.bfloat16,
          mx.bfloat16,
          2e-2,
      ),
  )
  def test_conditioning_layer_and_step_equivalence(
      self, jax_config, x_shape, c_shape, tensor_cond, jax_dtype, mlx_dtype, tol
  ):
    rng = np.random.default_rng(17)
    x_vals = rng.standard_normal(x_shape).astype(np.float32)
    c_vals = rng.standard_normal(c_shape).astype(np.float32)
    x_mask = np.array(
        [
            [True, True, False, True, True, False],
            [False, True, True, True, False, True],
        ],
        dtype=bool,
    )
    jax_x = jax_types.Sequence(
        jnp.asarray(x_vals, dtype=jax_dtype),
        jnp.asarray(x_mask),
    )
    mlx_x = mlx_types.Sequence(
        mx.array(x_vals).astype(mlx_dtype),
        mx.array(x_mask),
    )
    if tensor_cond:
      jax_c: Any = jnp.asarray(c_vals, dtype=jax_dtype)
      mlx_c: Any = mx.array(c_vals).astype(mlx_dtype)
    else:
      c_mask = np.array(
          [
              [True, False, True, True, True, False],
              [True, True, False, True, True, True],
          ],
          dtype=bool,
      )
      jax_c = jax_types.Sequence(
          jnp.asarray(c_vals, dtype=jax_dtype),
          jnp.asarray(c_mask),
      )
      mlx_c = mlx_types.Sequence(
          mx.array(c_vals).astype(mlx_dtype),
          mx.array(c_mask),
      )

    jax_layer = jax_config.make()
    variables = jax_layer.init(
        jax.random.PRNGKey(0), jax_x, training=False, constants={'cond': jax_c}
    )
    jax_out: Any = jax_layer.apply(
        variables, jax_x, training=False, constants={'cond': jax_c}
    )
    jax_y = jax_out.mask_invalid()

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(
        mlx_layer, variables.get('params', {}), jax_config
    )
    _assert_parameters_visible(mlx_layer, variables.get('params', {}))

    mlx_constants = {'cond': mlx_c}
    mlx_y = mlx_layer.layer(
        mlx_x, training=False, constants=mlx_constants
    ).mask_invalid()
    mlx_y_step, _ = mlx_test_utils._step_by_step(  # pylint: disable=protected-access
        mlx_layer,
        mlx_x,
        constants=mlx_constants,
        stream_constants=jax_config.streaming and not tensor_cond,
    )
    mlx_y_step = mlx_y_step.mask_invalid()

    np.testing.assert_array_equal(np.array(mlx_y.mask), np.asarray(jax_y.mask))
    np.testing.assert_array_equal(
        np.array(mlx_y_step.mask), np.asarray(jax_y.mask)
    )
    np.testing.assert_allclose(
        np.array(mlx_y.values.astype(mx.float32)),
        np.asarray(jax_y.values.astype(jnp.float32)),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(
        np.array(mlx_y_step.values.astype(mx.float32)),
        np.asarray(jax_y.values.astype(jnp.float32)),
        rtol=tol,
        atol=tol,
    )

  def test_conditioning_without_loading_differs(self):
    jax_config = jax_conditioning.Conditioning.Config(
        'cond',
        jax_conditioning.Conditioning.Projection.LINEAR_AFFINE,
        jax_conditioning.Conditioning.Combination.AFFINE,
        bias_init=nn.initializers.normal(0.5),
    )
    values, mask = self._float_input(shape=(2, 5, 4))
    c_vals, c_mask = self._float_input(shape=(2, 5, 3))
    jax_x = _jax_sequence(values, mask)
    jax_c = _jax_sequence(c_vals, c_mask)
    jax_layer = jax_config.make()
    variables = jax_layer.init(
        jax.random.PRNGKey(0), jax_x, training=False, constants={'cond': jax_c}
    )
    jax_out: Any = jax_layer.apply(
        variables, jax_x, training=False, constants={'cond': jax_c}
    )
    jax_y = jax_out.mask_invalid()

    unloaded_mlx = jax_to_mlx.convert_config(jax_config).make()
    mlx_y = unloaded_mlx.layer(
        mlx_types.Sequence(mx.array(values), mx.array(mask)),
        training=False,
        constants={
            'cond': mlx_types.Sequence(mx.array(c_vals), mx.array(c_mask))
        },
    ).mask_invalid()
    self.assertFalse(
        np.allclose(np.array(mlx_y.values), np.asarray(jax_y.values), atol=1e-2)
    )

  @parameterized.named_parameters(
      (
          'serial_share_scope_nested',
          jax_combinators.Serial.Config(
              [
                  jax_convolution.Conv1D.Config(
                      filters=4,
                      kernel_size=2,
                      strides=2,
                      padding='causal',
                      bias_init=nn.initializers.normal(0.2),
                      name='conv1',
                  ),
                  jax_convolution.Conv1D.Config(
                      filters=4,
                      kernel_size=2,
                      strides=1,
                      padding='causal',
                      bias_init=nn.initializers.normal(0.2),
                      name='conv2',
                  ),
                  jax_combinators.Serial.Config(
                      [
                          jax_normalization.RMSNormalization.Config(name='rms'),
                          jax_dense.Dense.Config(
                              3,
                              bias_init=nn.initializers.normal(0.2),
                              name='dense',
                          ),
                      ],
                      share_scope=(True, False),
                  ),
              ],
              share_scope=(True, False, True),
              name='serial',
          ),
          (2, 6, 3),
      ),
      (
          'residual_with_shortcut_and_share_scope',
          jax_combinators.Residual.Config(
              [
                  jax_normalization.LayerNormalization.Config(name='ln'),
                  jax_dense.Dense.Config(
                      5, bias_init=nn.initializers.normal(0.2), name='body_d'
                  ),
              ],
              shortcut_layers=[
                  jax_dense.Dense.Config(
                      5, bias_init=nn.initializers.normal(0.2), name='sc_d'
                  ),
              ],
              share_scope=(False, True),
              name='res',
          ),
          (2, 6, 4),
      ),
      (
          'repeat_named_child_and_nested',
          jax_combinators.Repeat.Config(
              jax_combinators.Serial.Config(
                  [
                      jax_combinators.Repeat.Config(
                          jax_convolution.Conv1D.Config(
                              4,
                              kernel_size=3,
                              padding='reverse_causal_valid',
                              bias_init=nn.initializers.normal(0.2),
                              name='inner_conv',
                          ),
                          num_repeats=2,
                          name='inner_rep',
                      ),
                      jax_dense.Dense.Config(
                          4, bias_init=nn.initializers.normal(0.2), name='d'
                      ),
                  ],
                  name='block',
              ),
              num_repeats=2,
              name='outer_rep',
          ),
          (2, 6, 4),
      ),
      (
          'parallel_channels_spectrostream_shape',
          jax_combinators.Serial.Config(
              [
                  jax_combinators.ParallelChannels.Config(
                      jax_combinators.Serial.Config([
                          jax_convolution.Conv1D.Config(
                              3,
                              kernel_size=3,
                              strides=2,
                              padding='causal',
                              bias_init=nn.initializers.normal(0.2),
                              name='enc_conv',
                          ),
                      ]),
                      num_groups=2,
                      combination=jax_utils.CombinationMode.CONCAT,
                  ),
                  jax_dense.Dense.Config(
                      4,
                      bias_init=nn.initializers.normal(0.2),
                      name='bottleneck',
                  ),
              ],
              share_scope=[True, False],
              name='encoder',
          ),
          (2, 6, 4),
      ),
      (
          'parallel_mean_broadcast',
          jax_combinators.Parallel.Config(
              [
                  jax_dense.Dense.Config(
                      1, bias_init=nn.initializers.normal(0.2)
                  ),
                  jax_convolution.Conv1D.Config(
                      4,
                      kernel_size=2,
                      padding='causal',
                      bias_init=nn.initializers.normal(0.2),
                      name='branch_conv',
                  ),
              ],
              combination=jax_utils.CombinationMode.MEAN,
          ),
          (2, 6, 3),
      ),
      (
          'serial_share_scope_multi_leaf',
          jax_combinators.Serial.Config(
              [
                  jax_normalization.RMSNormalization.Config(),
                  jax_dense.Dense.Config(
                      3, bias_init=nn.initializers.normal(0.2)
                  ),
              ],
              share_scope=True,
          ),
          (2, 6, 4),
      ),
      (
          'parallel_share_scope_multi_leaf',
          jax_combinators.Parallel.Config(
              [
                  jax_convolution.Conv1D.Config(
                      4, kernel_size=2, padding='causal', use_bias=False
                  ),
                  jax_normalization.LayerNormalization.Config(
                      bias_init=nn.initializers.normal(0.2)
                  ),
              ],
              combination=jax_utils.CombinationMode.ADD,
              share_scope=True,
          ),
          (2, 6, 4),
      ),
      (
          'residual_share_scope_multi_leaf',
          jax_combinators.Residual.Config(
              [
                  jax_normalization.LayerNormalization.Config(use_bias=False),
                  jax_dense.Dense.Config(
                      4, bias_init=nn.initializers.normal(0.2)
                  ),
              ],
              shortcut_layers=[jax_dense.Dense.Config(4, name='sc_d')],
              share_scope=True,
          ),
          (2, 6, 4),
      ),
      (
          'residual_identity_shortcut',
          jax_combinators.Residual.Config([
              jax_dense.Dense.Config(4, bias_init=nn.initializers.normal(0.2)),
              jax_simple.Relu.Config(),
          ]),
          (2, 6, 4),
      ),
      (
          'serial_batch_norm',
          jax_combinators.Serial.Config([
              jax_dense.Dense.Config(4, bias_init=nn.initializers.normal(0.2)),
              jax_normalization.BatchNormalization.Config(),
          ]),
          (2, 6, 4),
      ),
      (
          'serial_batch_norm_share_scope',
          jax_combinators.Serial.Config(
              [
                  jax_dense.Dense.Config(
                      4, bias_init=nn.initializers.normal(0.2)
                  ),
                  jax_normalization.BatchNormalization.Config(
                      bias_init=nn.initializers.normal(0.2)
                  ),
              ],
              share_scope=(False, True),
          ),
          (2, 6, 4),
      ),
      (
          'parallel_batch_norm_share_scope',
          jax_combinators.Parallel.Config(
              [
                  jax_dense.Dense.Config(
                      4, bias_init=nn.initializers.normal(0.2)
                  ),
                  jax_normalization.BatchNormalization.Config(
                      bias_init=nn.initializers.normal(0.2)
                  ),
              ],
              combination=jax_utils.CombinationMode.ADD,
              share_scope=(False, True),
          ),
          (2, 6, 4),
      ),
      (
          'residual_batch_norm_share_scope',
          jax_combinators.Residual.Config(
              [
                  jax_dense.Dense.Config(
                      4, bias_init=nn.initializers.normal(0.2)
                  ),
                  jax_normalization.BatchNormalization.Config(
                      bias_init=nn.initializers.normal(0.2)
                  ),
              ],
              share_scope=(False, True),
          ),
          (2, 6, 4),
      ),
      (
          'repeat_batch_norm',
          jax_combinators.Repeat.Config(
              jax_normalization.BatchNormalization.Config(), num_repeats=2
          ),
          (2, 6, 4),
      ),
  )
  def test_combinators_layer_and_step_equivalence(self, jax_config, x_shape):
    values, mask = self._float_input(shape=x_shape)
    jax_x = _jax_sequence(values, mask)
    mlx_x = mlx_types.Sequence(mx.array(values), mx.array(mask))

    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    jax_bound = jax_layer.bind(variables)
    jax_y = jax_bound.layer(jax_x, training=False).mask_invalid()

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    self.assertEqual(mlx_layer.input_latency, jax_bound.input_latency)
    self.assertEqual(mlx_layer.output_latency, jax_bound.output_latency)
    self.assertEqual(mlx_layer.block_size, jax_bound.block_size)
    self.assertEqual(mlx_layer.output_ratio, jax_bound.output_ratio)

    # Load without passing input_spec and verify all leaves are immediately
    # visible on mlx_layer.parameters() before layer() runs.
    jax_to_mlx.load_linen_params(
        mlx_layer,
        variables.get('params', {}),
        jax_config,
        batch_stats=variables.get('batch_stats'),
    )
    if isinstance(mlx_layer, mlx_combinators.Repeat):
      # JAX nn.scan stacks num_repeats along axis 0 into one leaf per
      # parameter while MLX exposes per-repeat submodule leaves; verify total
      # parameter scalar count matches before layer() runs.
      flat_mlx = cast(
          list[tuple[str, mx.array]],
          mlx.utils.tree_flatten(mlx_layer.parameters()),
      )
      self.assertNotEmpty(flat_mlx)
      jax_total = sum(
          a.size
          for a in jax.tree_util.tree_leaves(
              nn.unbox(
                  (variables.get('params', {}), variables.get('batch_stats'))
              )
          )
      )
      mlx_total = sum(v.size for _, v in flat_mlx)
      self.assertEqual(mlx_total, jax_total)
    else:
      _assert_parameters_visible(
          mlx_layer,
          variables.get('params', {}),
          variables.get('batch_stats'),
      )

    mlx_y = mlx_layer.layer(mlx_x, training=False).mask_invalid()
    x_padded = mlx_x.pad_time(0, mlx_layer.input_latency, valid=False)
    mlx_y_step, _ = mlx_test_utils._step_by_step(  # pylint: disable=protected-access
        mlx_layer,
        x_padded,
        block_size=mlx_layer.block_size,
    )
    mlx_y_step = mlx_y_step[:, mlx_layer.output_latency :].mask_invalid()

    np.testing.assert_array_equal(np.array(mlx_y.mask), np.asarray(jax_y.mask))
    np.testing.assert_array_equal(
        np.array(mlx_y_step.mask), np.asarray(jax_y.mask)
    )
    np.testing.assert_allclose(
        np.array(mlx_y.values), np.asarray(jax_y.values), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.array(mlx_y_step.values),
        np.asarray(jax_y.values),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_share_scope_unread_parameter_raises(self):
    jax_config = jax_combinators.Serial.Config(
        [
            jax_normalization.RMSNormalization.Config(),
            jax_dense.Dense.Config(3),
        ],
        share_scope=True,
    )
    values, mask = self._float_input(shape=(2, 6, 4))
    params = jax_config.make().init(
        jax.random.PRNGKey(0), _jax_sequence(values, mask), training=False
    )['params']
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    # Negative control: the parameters as Linen created them load cleanly.
    jax_to_mlx.load_linen_params(mlx_layer, params, jax_config)
    with self.assertRaisesRegex(ValueError, "No shared child.*'extra'"):
      jax_to_mlx.load_linen_params(
          mlx_layer, {**params, 'extra': np.zeros((4,))}, jax_config
      )

  def test_share_scope_duplicate_owner_raises(self):
    # Flax would raise `NameInUseError` for two shared `Dense` children, so
    # both children's loaders read the same 'kernel' and 'bias'.
    jax_config = jax_combinators.Serial.Config(
        [jax_dense.Dense.Config(4), jax_dense.Dense.Config(4)],
        share_scope=True,
    )
    params = {
        'kernel': np.ones((4, 4), dtype=np.float32),
        'bias': np.zeros((4,), dtype=np.float32),
    }
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    with self.assertRaisesRegex(
        ValueError, "parameter '(kernel|bias)' was loaded by both child 0 and"
    ):
      jax_to_mlx.load_linen_params(mlx_layer, params, jax_config)
    # Negative control: a single shared child owns both parameters.
    single_config = jax_combinators.Serial.Config(
        [jax_dense.Dense.Config(4)], share_scope=True
    )
    jax_to_mlx.load_linen_params(
        jax_to_mlx.convert_config(single_config).make(), params, single_config
    )

  def test_combinator_load_errors(self):
    identity = jax_simple.Identity.Config()
    serial = jax_combinators.Serial.Config([identity])
    parallel = jax_combinators.Parallel.Config([identity])
    residual = jax_combinators.Residual.Config([identity])
    residual_with_shortcut = jax_combinators.Residual.Config(
        [identity], shortcut_layers=[identity]
    )
    repeat = jax_combinators.Repeat.Config(
        jax_dense.Dense.Config(4), num_repeats=2
    )
    stacked_dense = {
        'kernel': np.zeros((2, 4, 4), np.float32),
        'bias': np.zeros((2, 4), np.float32),
    }
    extra = np.zeros((4,), np.float32)
    cases = (
        (
            jax_combinators.Serial.Config(
                [identity, identity], share_scope=[True]
            ),
            {},
            (
                'share_scope must be a bool or a sequence of the same length'
                ' as layers: 1 != 2'
            ),
        ),
        (
            serial,
            {'extra': extra},
            r"Unexpected Serial parameters \['extra'\]",
        ),
        (
            parallel,
            {'extra': extra},
            r"Unexpected Parallel parameters \['extra'\]",
        ),
        (
            residual,
            {'shortcut_layer': {'extra': extra}},
            r"Unexpected Residual parameters \['shortcut_layer'\]",
        ),
        (
            residual_with_shortcut,
            {'shortcut_layer': {'extra': extra}},
            r"Unexpected Residual shortcut_layer parameters \['extra'\]",
        ),
        (
            serial,
            extra,
            'Expected Serial parameters to be a Mapping, got ndarray',
        ),
        (
            residual,
            extra,
            'Expected Residual parameters to be a Mapping, got ndarray',
        ),
        (
            repeat,
            extra,
            'Expected Repeat parameters to be a Mapping, got ndarray',
        ),
        (
            repeat,
            {'wrong': stacked_dense},
            (
                r"Unexpected Repeat parameters \['wrong'\]; expected"
                r" \['child_layer'\]"
            ),
        ),
        (
            repeat,
            {'child_layer': stacked_dense, 'extra': extra},
            r"Unexpected Repeat parameters \['extra'\]",
        ),
        (
            repeat,
            {'child_layer': extra},
            (
                "Expected Repeat parameter scope 'child_layer' to be a Mapping,"
                ' got ndarray'
            ),
        ),
        (
            repeat,
            {'child_layer': {**stacked_dense, 'kernel': np.zeros((3, 4, 4))}},
            r'leading dim 2, got shape \(3, 4, 4\)',
        ),
        (
            repeat,
            {'child_layer': {**stacked_dense, 'kernel': np.float32(0.0)}},
            r'leading dim 2, got shape \(\)',
        ),
    )
    for jax_config, params, regex in cases:
      with self.subTest(regex):
        with self.assertRaisesRegex(ValueError, regex):
          jax_to_mlx.load_linen_params(
              jax_to_mlx.convert_config(jax_config).make(), params, jax_config
          )
    # Negative control: the stacked parameters as Linen creates them load.
    jax_to_mlx.load_linen_params(
        jax_to_mlx.convert_config(repeat).make(),
        {'child_layer': stacked_dense},
        repeat,
    )

  @parameterized.named_parameters(
      (
          'stft_960_480_reverse_causal',
          jax_dsp.STFT.Config(
              frame_length=960,
              frame_step=480,
              fft_length=960,
              window_fn=jax_signal.hann_window,
              time_padding='reverse_causal',
              fft_padding='right',
              output_magnitude=False,
          ),
          (2, 1920),
          False,
      ),
      (
          'inverse_stft_960_480_causal_inv_hann',
          jax_dsp.InverseSTFT.Config(
              frame_length=960,
              frame_step=480,
              fft_length=960,
              window_fn=jax_signal.inverse_stft_window_fn(
                  480, jax_signal.hann_window
              ),
              time_padding='causal',
              fft_padding='right',
          ),
          (2, 5, 481),
          True,
      ),
      (
          'window_hamming',
          jax_dsp.Window.Config(axis=-1, window_fn=jax_signal.hamming_window),
          (2, 6, 8),
          False,
      ),
      (
          'window_partial_hamming_symmetric',
          jax_dsp.Window.Config(
              axis=-1,
              window_fn=functools.partial(
                  jax_signal.hamming_window, periodic=False
              ),
          ),
          (2, 6, 8),
          False,
      ),
      (
          'stft_partial_hann_symmetric_fp16_window',
          jax_dsp.STFT.Config(
              frame_length=16,
              frame_step=8,
              fft_length=16,
              window_fn=functools.partial(
                  jax_signal.hann_window, periodic=False, dtype=jnp.float16
              ),
              time_padding='causal',
              output_magnitude=False,
          ),
          (2, 32),
          False,
      ),
      (
          'frame_explicit_same_like',
          jax_dsp.Frame.Config(
              frame_length=8,
              frame_step=4,
              padding=(4, 3),
              explicit_padding_is_same_like=True,
          ),
          (2, 16, 3),
          False,
      ),
      (
          'fft_center',
          jax_dsp.FFT.Config(fft_length=16, axis=-1, padding='center'),
          (2, 4, 12),
          True,
      ),
      (
          'stft_inverse_stft_roundtrip',
          jax_combinators.Serial.Config([
              jax_dsp.STFT.Config(
                  frame_length=8,
                  frame_step=4,
                  fft_length=8,
                  time_padding='semicausal',
                  output_magnitude=False,
              ),
              jax_dsp.InverseSTFT.Config(
                  frame_length=8,
                  frame_step=4,
                  fft_length=8,
                  time_padding='causal',
              ),
          ]),
          (2, 16),
          False,
      ),
      (
          'mel_spectrogram_and_window_pipeline',
          jax_combinators.Serial.Config([
              jax_dsp.STFT.Config(
                  frame_length=16,
                  frame_step=8,
                  fft_length=16,
                  window_fn=jax_signal.hamming_window,
                  time_padding='causal',
                  output_magnitude=True,
              ),
              jax_dsp.LinearToMelSpectrogram.Config(
                  num_mel_bins=6,
                  sample_rate=16000.0,
                  lower_edge_hertz=80.0,
                  upper_edge_hertz=7600.0,
              ),
          ]),
          (2, 32),
          False,
      ),
  )
  def test_dsp_layer_equivalence(self, jax_config, x_shape, is_complex):
    rng = np.random.default_rng(42)
    if is_complex:
      values = (
          rng.standard_normal(x_shape) + 1j * rng.standard_normal(x_shape)
      ).astype(np.complex64)
    else:
      values = rng.standard_normal(x_shape).astype(np.float32)
    mask = np.ones(x_shape[:2], dtype=bool)
    mask[1, -1] = False

    jax_x = _jax_sequence(values, mask)
    mlx_x = mlx_types.Sequence(mx.array(values), mx.array(mask))

    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    jax_bound = jax_layer.bind(variables)
    jax_y = jax_bound.layer(jax_x, training=False).mask_invalid()

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(
        mlx_layer, variables.get('params', {}), jax_config
    )
    self.assertEqual(mlx_layer.input_latency, jax_bound.input_latency)
    self.assertEqual(mlx_layer.output_latency, jax_bound.output_latency)
    self.assertEqual(mlx_layer.block_size, jax_bound.block_size)
    self.assertEqual(mlx_layer.output_ratio, jax_bound.output_ratio)

    mlx_y = mlx_layer.layer(mlx_x, training=False).mask_invalid()
    np.testing.assert_array_equal(np.array(mlx_y.mask), np.asarray(jax_y.mask))
    np.testing.assert_allclose(
        np.array(mlx_y.values), np.asarray(jax_y.values), rtol=1e-4, atol=1e-4
    )
    if mlx_layer.supports_step:
      x_step = mlx_x
      if mlx_layer.input_latency:
        x_step = x_step.pad_time(0, mlx_layer.input_latency, valid=False)
      rem = x_step.shape[1] % mlx_layer.block_size
      if rem:
        x_step = x_step.pad_time(0, mlx_layer.block_size - rem, valid=False)
      mlx_y_step, _ = mlx_test_utils._step_by_step(  # pylint: disable=protected-access
          mlx_layer, x_step, block_size=mlx_layer.block_size
      )
      out_lat = mlx_layer.output_latency
      mlx_y_step = mlx_y_step[
          :, out_lat : out_lat + jax_y.shape[1]
      ].mask_invalid()
      np.testing.assert_array_equal(
          np.array(mlx_y_step.mask), np.asarray(jax_y.mask)
      )
      np.testing.assert_allclose(
          np.array(mlx_y_step.values),
          np.asarray(jax_y.values),
          rtol=1e-4,
          atol=1e-4,
      )

  @parameterized.named_parameters(
      (
          'max1d_causal_pool1_masks_invalid',
          jax_pooling.MaxPooling1D.Config(pool_size=1, padding='causal'),
          (2, 7, 3),
      ),
      (
          'max1d_valid_pool2_stride2',
          jax_pooling.MaxPooling1D.Config(
              pool_size=2, strides=2, padding='valid'
          ),
          (2, 8, 8),
      ),
      (
          'min1d_reverse_causal',
          jax_pooling.MinPooling1D.Config(
              pool_size=3, strides=2, padding='reverse_causal'
          ),
          (2, 9, 4),
      ),
      (
          'avg1d_masked_causal',
          jax_pooling.AveragePooling1D.Config(
              pool_size=3, strides=2, padding='causal', masked_average=True
          ),
          (2, 9, 4),
      ),
      (
          'avg2d_dilated_masked',
          jax_pooling.AveragePooling2D.Config(
              pool_size=(2, 2),
              strides=(2, 1),
              dilation_rate=(2, 2),
              time_padding='causal',
              spatial_padding=(1, 1),
              masked_average=True,
          ),
          (2, 9, 6, 2),
      ),
      (
          'max2d_causal_same_dilated',
          jax_pooling.MaxPooling2D.Config(
              pool_size=(3, 2),
              dilation_rate=(2, 1),
              time_padding='causal',
              spatial_padding='same',
          ),
          (2, 9, 5, 3),
      ),
      (
          'min2d_semicausal_explicit_spatial',
          jax_pooling.MinPooling2D.Config(
              pool_size=(2, 3),
              strides=(2, 1),
              time_padding='semicausal',
              spatial_padding=(1, 1),
          ),
          (2, 9, 4, 2),
      ),
  )
  def test_pooling_layer_matches_jax(self, jax_config, x_shape):
    rng = np.random.default_rng(7)
    values = rng.standard_normal(x_shape).astype(np.float32) + 5.0
    mask = np.ones(x_shape[:2], dtype=bool)
    mask[0, -2:] = False
    mask[1, -3:] = False

    jax_x = _jax_sequence(values, mask)
    mlx_x = mlx_types.Sequence(mx.array(values), mx.array(mask))

    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(0), jax_x, training=False)
    jax_bound = jax_layer.bind(variables)
    jax_y_raw = jax_bound.layer(jax_x, training=False)

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(
        mlx_layer, variables.get('params', {}), jax_config
    )
    self.assertEqual(mlx_layer.supports_step, jax_layer.supports_step)

    mlx_y_raw = mlx_layer.layer(mlx_x, training=False)
    np.testing.assert_array_equal(
        np.array(mlx_y_raw.mask), np.asarray(jax_y_raw.mask)
    )
    # Compare values before masking so pad values at invalid steps also match
    # JAX, including when pool_size == 1.
    np.testing.assert_allclose(
        np.array(mlx_y_raw.values),
        np.asarray(jax_y_raw.values),
        rtol=1e-5,
        atol=1e-5,
    )


class LambdaParityTest(parameterized.TestCase):
  """Compares JAX and MLX Lambdas built from backend-specific functions."""

  def test_expected_input_spec_bitcast_matches_jax(self):
    """A bitcasting, shape-dependent Lambda matches the JAX spec and values."""
    fft_bins = 9
    num_audio_channels = 2

    def mlx_slice_and_bitcast(v: mx.array) -> mx.array:
      assert v.ndim in (3, 4)
      if v.ndim == 3:
        v = v[..., np.newaxis]
      if v.shape[3] == 1 and num_audio_channels > 1:
        v = mx.tile(v, [1, 1, 1, num_audio_channels])
      v = v.view(mx.float32)
      assert v.shape[2] == fft_bins, v.shape
      return v[:, :, :-1]

    def jax_slice_and_bitcast(v):
      assert v.ndim in (3, 4)
      if v.ndim == 3:
        v = v[..., jnp.newaxis]
      if v.shape[3] == 1 and num_audio_channels > 1:
        v = jnp.tile(v, [1, 1, 1, num_audio_channels])
      v = v.view(jnp.float32)
      assert v.shape[2] == fft_bins, v.shape
      return v[:, :, :-1]

    mlx_layer = mlx_simple.Lambda.Config(
        mlx_slice_and_bitcast,
        expected_input_spec=mlx_types.ShapeDType((fft_bins,), mx.complex64),
        validate_input_spec=False,
        mask_required=False,
    ).make()
    jax_layer = (
        jax_simple.Lambda.Config(
            jax_slice_and_bitcast,
            expected_input_spec=jax_types.ShapeDType(
                (fft_bins,), jnp.complex64
            ),
            validate_input_spec=False,
            mask_required=False,
        )
        .make()
        .bind({})
    )

    # 1. Mono channel shape (matches expected_input_spec.shape).
    self.assertEqual(
        mlx_layer.get_output_shape((fft_bins,)),
        jax_layer.get_output_shape((fft_bins,)),
    )
    self.assertEqual(mlx_layer.get_output_shape((fft_bins,)), (fft_bins - 1, 4))

    # 2. Stereo channel shape (uses the actual input_shape with
    # expected_input_spec.dtype).
    self.assertEqual(
        mlx_layer.get_output_shape((fft_bins, num_audio_channels)),
        jax_layer.get_output_shape((fft_bins, num_audio_channels)),
    )
    self.assertEqual(
        mlx_layer.get_output_shape((fft_bins, num_audio_channels)),
        (fft_bins - 1, 4),
    )

    # 3. Output dtype (uses expected_input_spec.shape with the actual
    # input_dtype).
    self.assertEqual(mlx_layer.get_output_dtype(mx.complex64), mx.float32)
    self.assertEqual(jax_layer.get_output_dtype(jnp.complex64), jnp.float32)

    # 4. Output spec for stereo input.
    out_spec = mlx_layer.get_output_spec(
        mlx_types.ShapeDType((fft_bins, num_audio_channels), mx.complex64)
    )
    self.assertEqual(out_spec.shape, (fft_bins - 1, 4))
    self.assertEqual(out_spec.dtype, mx.float32)

    # 5. Numerical forward parity on complex64 sequence.
    rng = np.random.default_rng(42)
    raw = (
        rng.standard_normal((2, 3, fft_bins, num_audio_channels)).astype(
            np.float32
        )
        + 1j
        * rng.standard_normal((2, 3, fft_bins, num_audio_channels)).astype(
            np.float32
        )
    ).astype(np.complex64)
    mask = np.array([[True, True, False], [True, False, True]])

    x_mlx = mlx_types.Sequence(mx.array(raw), mx.array(mask))
    x_jax = _jax_sequence(raw, mask)
    y_mlx = mlx_layer.layer(x_mlx, training=False)
    y_jax = jax_layer.layer(x_jax, training=False)

    np.testing.assert_allclose(
        np.asarray(y_mlx.values), np.asarray(y_jax.values), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(
        np.asarray(y_mlx.mask), np.asarray(y_jax.mask)
    )


class AttentionParityTest(parameterized.TestCase):
  """Cross-backend JAX-to-MLX config and weight parity tests for attention."""

  def _run_self_attention_parity(
      self,
      jax_config: Any,
      *,
      batch_size: int = 2,
      time: int = 9,
      channels: int = 6,
      dtype: Literal['float32', 'bfloat16', 'float16'] = 'float32',
      mask: np.ndarray | None = None,
      atol: float = 1e-4,
      rtol: float = 1e-4,
  ) -> None:
    rng = np.random.default_rng(7)
    vals = rng.standard_normal((batch_size, time, channels)).astype(np.float32)
    if mask is None:
      mask = np.ones((batch_size, time), dtype=bool)
      mask[0, -1] = False
      if batch_size > 1 and time > 3:
        mask[1, 2] = False
    vals = np.where(mask[:, :, None], vals, 0.0)

    match dtype:
      case 'float32':
        jnp_dt, mx_dt = jnp.float32, mx.float32
      case 'bfloat16':
        jnp_dt, mx_dt = jnp.bfloat16, mx.bfloat16
      case 'float16':
        jnp_dt, mx_dt = jnp.float16, mx.float16
      case _:
        raise ValueError(f'Unsupported dtype: {dtype!r}')
    jax_x = jax_types.Sequence(
        jnp.asarray(vals, dtype=jnp_dt), jnp.asarray(mask, dtype=jnp.bool_)
    )
    mlx_x = mlx_types.Sequence(
        mx.array(vals).astype(mx_dt), mx.array(mask).astype(mx.bool_)
    )

    jax_layer = jax_config.make()
    variables = jax_layer.init(jax.random.PRNGKey(42), jax_x, training=False)
    jax_bound = jax_layer.bind(variables)
    jax_y = jax_bound.layer(jax_x, training=False)
    jax_y_emits, jax_emits = jax_bound.layer_with_emits(jax_x, training=False)

    mlx_config = jax_to_mlx.convert_config(jax_config)
    mlx_layer = mlx_config.make()
    jax_to_mlx.load_linen_params(mlx_layer, variables['params'], jax_config)

    def masked_f32(seq: jax_types.Sequence | mlx_types.Sequence) -> np.ndarray:
      dt = mx.float32 if isinstance(seq, mlx_types.Sequence) else jnp.float32
      return np.asarray(seq.mask_invalid().values.astype(dt))

    mlx_y = mlx_layer.layer(mlx_x, training=False)
    mlx_y_emits, mlx_emits = mlx_layer.layer_with_emits(mlx_x, training=False)
    np.testing.assert_array_equal(
        np.asarray(mlx_y.mask), np.asarray(jax_y.mask)
    )
    np.testing.assert_allclose(
        masked_f32(mlx_y), masked_f32(jax_y), atol=atol, rtol=rtol
    )
    np.testing.assert_allclose(
        masked_f32(mlx_y_emits), masked_f32(jax_y_emits), atol=atol, rtol=rtol
    )
    self.assertEqual(
        mlx_emits.probabilities.shape, jax_emits.probabilities.shape
    )
    np.testing.assert_array_equal(
        np.asarray(mlx_emits.probabilities.mask),
        np.asarray(jax_emits.probabilities.mask),
    )
    np.testing.assert_allclose(
        masked_f32(mlx_emits.probabilities),
        masked_f32(jax_emits.probabilities),
        atol=atol,
        rtol=rtol,
    )

  @parameterized.named_parameters(
      (
          'combined_basic',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
              use_bias=True,
              per_dim_scale=True,
          ),
      ),
      (
          'combined_shared_kv_future',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=3,
              units_per_head=4,
              max_past_horizon=3,
              max_future_horizon=2,
              use_bias=True,
              input_projection=jax_attention.CombinedQueryKeyValueProjection(
                  share_kv_projection=True
              ),
          ),
      ),
      (
          'separate_gqa_softcap',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=4,
              num_kv_heads=2,
              units_per_head=4,
              max_past_horizon=5,
              use_bias=True,
              attention_logits_soft_cap=30.0,
              input_projection=jax_attention.SeparateQueryKeyValueProjection(),
          ),
      ),
      (
          'query_and_kv_gqa_sink_embeddings',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=4,
              num_kv_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=1,
              num_sink_embeddings=2,
              input_projection=jax_attention.QueryAndKeyValueProjection(),
          ),
      ),
      (
          'query_and_shared_kv_sink_scalars',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=4,
              num_kv_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              use_sink_scalars=True,
              sink_scalars_init=nn.initializers.normal(stddev=0.5),
              input_projection=jax_attention.QueryAndSharedKeyValueProjection(),
          ),
      ),
      (
          'gqa_with_rope',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=4,
              num_kv_heads=2,
              units_per_head=4,
              max_past_horizon=5,
              max_future_horizon=0,
              input_projection=jax_attention.SeparateQueryKeyValueProjection(),
              query_network=_ROPE_10K,
              key_network=_ROPE_10K,
          ),
      ),
      (
          'rope_and_zero_fully_masked',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=3,
              max_future_horizon=0,
              zero_fully_masked=True,
              use_kv_cache_ringbuffer=True,
              query_network=_ROPE_10K,
              key_network=_ROPE_10K,
          ),
      ),
      (
          'local_self_attention_future_sinks',
          jax_attention.LocalDotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              block_size=2,
              max_past_horizon=3,
              max_future_horizon=2,
              use_bias=True,
              per_dim_scale=True,
              use_sink_scalars=True,
              sink_scalars_init=nn.initializers.normal(stddev=0.5),
              query_network=_ROPE_10K,
              key_network=_ROPE_10K,
          ),
      ),
      (
          'local_self_attention_sink_embeddings',
          jax_attention.LocalDotProductSelfAttention.Config(
              num_heads=4,
              num_kv_heads=2,
              units_per_head=4,
              block_size=2,
              max_past_horizon=3,
              max_future_horizon=1,
              per_dim_scale=True,
              num_sink_embeddings=2,
              input_projection=jax_attention.SeparateQueryKeyValueProjection(),
          ),
      ),
      (
          # Flax stores named subnetworks under their names, e.g. 'q_norm'.
          'named_parametric_subnetworks',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=3,
              query_network=jax_normalization.RMSNormalization.Config(
                  scale_init=nn.initializers.normal(stddev=1.0), name='q_norm'
              ),
              key_network=jax_normalization.RMSNormalization.Config(
                  scale_init=nn.initializers.normal(stddev=1.0)
              ),
          ),
      ),
  )
  def test_self_attention_parity(self, jax_config):
    mask = np.array(
        [
            [False, True, True, False, True, True, True, True, False],
            [True, True, False, True, True, True, False, True, True],
        ],
        dtype=bool,
    )
    self._run_self_attention_parity(jax_config, mask=mask)

  def test_bf16_per_dim_scale_192_parity(self):
    jax_config = jax_attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=192,
        max_past_horizon=4,
        per_dim_scale=True,
        param_dtype=jnp.bfloat16,
        compute_dtype=jnp.bfloat16,
    )
    self._run_self_attention_parity(
        jax_config,
        batch_size=1,
        time=5,
        channels=8,
        dtype='bfloat16',
        atol=2e-2,
        rtol=2e-2,
    )
    # Also verify k * scale fused SDPA sink-embedding parity across dtypes.
    for dtype_name, jnp_dt, tol in (
        ('float32', jnp.float32, 1e-4),
        ('bfloat16', jnp.bfloat16, 2e-2),
        ('float16', jnp.float16, 5e-3),
    ):
      with self.subTest(sink_emb_dtype=dtype_name):
        sink_config = jax_attention.DotProductSelfAttention.Config(
            num_heads=4,
            num_kv_heads=2,
            units_per_head=16,
            max_past_horizon=4,
            per_dim_scale=True,
            num_sink_embeddings=2,
            param_dtype=jnp_dt,
            compute_dtype=jnp_dt,
            input_projection=jax_attention.SeparateQueryKeyValueProjection(),
        )
        self._run_self_attention_parity(
            sink_config,
            batch_size=2,
            time=6,
            channels=8,
            dtype=dtype_name,
            atol=tol,
            rtol=tol,
        )

  @parameterized.named_parameters(
      (
          'non_streaming',
          jax_attention.DotProductAttention.Config(
              source_name='enc',
              num_heads=3,
              units_per_head=4,
              use_bias=True,
              per_dim_scale=True,
              attention_logits_soft_cap=25.0,
              zero_fully_masked=True,
              input_projection=jax_attention.SeparateQueryKeyValueProjection(),
          ),
          False,
      ),
      (
          # num_kv_heads == num_heads is plain multi-head attention, which MLX
          # DotProductAttention supports without a num_kv_heads field.
          'non_streaming_num_kv_heads_equals_num_heads',
          jax_attention.DotProductAttention.Config(
              source_name='enc',
              num_heads=4,
              num_kv_heads=4,
              units_per_head=3,
              input_projection=jax_attention.SeparateQueryKeyValueProjection(),
          ),
          False,
      ),
      (
          'streaming_future',
          jax_attention.StreamingDotProductAttention.Config(
              source_name='enc',
              num_heads=3,
              units_per_head=4,
              max_past_horizon=3,
              max_future_horizon=2,
              use_bias=True,
              per_dim_scale=True,
              num_sink_embeddings=1,
              input_projection=jax_attention.QueryAndKeyValueProjection(),
          ),
          True,
      ),
      (
          'streaming_with_rope',
          jax_attention.StreamingDotProductAttention.Config(
              source_name='enc',
              num_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              max_future_horizon=0,
              query_network=_ROPE_10K,
              key_network=_ROPE_10K,
          ),
          True,
      ),
      (
          'streaming_local_shared_kv',
          jax_attention.StreamingLocalDotProductAttention.Config(
              source_name='enc',
              num_heads=2,
              units_per_head=4,
              block_size=2,
              max_past_horizon=3,
              max_future_horizon=1,
              use_bias=True,
              use_kv_cache_ringbuffer=True,
              input_projection=jax_attention.QueryAndSharedKeyValueProjection(),
          ),
          True,
      ),
      (
          'streaming_gqa',
          jax_attention.StreamingDotProductAttention.Config(
              source_name='enc',
              num_heads=4,
              num_kv_heads=2,
              units_per_head=3,
              max_past_horizon=3,
          ),
          True,
      ),
      (
          'streaming_local_gqa',
          jax_attention.StreamingLocalDotProductAttention.Config(
              source_name='enc',
              num_heads=4,
              num_kv_heads=2,
              units_per_head=3,
              block_size=2,
              max_past_horizon=3,
          ),
          True,
      ),
  )
  def test_cross_attention_parity(self, jax_config, stream_source: bool):
    rng = np.random.default_rng(19)
    q_vals = rng.standard_normal((2, 8, 5)).astype(np.float32)
    s_time = 8 if stream_source else 6
    s_vals = rng.standard_normal((2, s_time, 4)).astype(np.float32)
    q_mask = np.ones((2, 8), dtype=bool)
    q_mask[0, 3] = False
    q_mask[1, -1] = False
    s_mask = np.ones((2, s_time), dtype=bool)
    s_mask[0, 2] = False
    q_vals = np.where(q_mask[:, :, None], q_vals, 0.0)
    s_vals = np.where(s_mask[:, :, None], s_vals, 0.0)

    jax_x = _jax_sequence(q_vals, q_mask)
    jax_src = _jax_sequence(s_vals, s_mask)
    mlx_x = mlx_types.Sequence(mx.array(q_vals), mx.array(q_mask))
    mlx_src = mlx_types.Sequence(mx.array(s_vals), mx.array(s_mask))
    jax_consts = {'enc': jax_src}
    mlx_consts = {'enc': mlx_src}

    jax_layer = jax_config.make()
    variables = jax_layer.init(
        jax.random.PRNGKey(5), jax_x, training=False, constants=jax_consts
    )
    jax_bound = jax_layer.bind(variables)
    jax_y = jax_bound.layer(jax_x, training=False, constants=jax_consts)
    jax_y_emits, jax_emits = jax_bound.layer_with_emits(
        jax_x, training=False, constants=jax_consts
    )

    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    # Verify standalone cross-attention loading without passing constants.
    jax_to_mlx.load_linen_params(mlx_layer, variables['params'], jax_config)
    mlx_y = mlx_layer.layer(mlx_x, training=False, constants=mlx_consts)
    mlx_y_emits, mlx_emits = mlx_layer.layer_with_emits(
        mlx_x, training=False, constants=mlx_consts
    )

    np.testing.assert_allclose(
        np.asarray(mlx_y.mask_invalid().values),
        np.asarray(jax_y.mask_invalid().values),
        atol=1e-4,
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(mlx_y_emits.mask_invalid().values),
        np.asarray(jax_y_emits.mask_invalid().values),
        atol=1e-4,
        rtol=1e-4,
    )
    jax_probs = jax_emits.probabilities_by_source['enc']
    mlx_probs = mlx_emits.probabilities_by_source['enc']
    self.assertEqual(mlx_probs.shape, jax_probs.shape)
    np.testing.assert_array_equal(
        np.asarray(mlx_probs.mask), np.asarray(jax_probs.mask)
    )
    np.testing.assert_allclose(
        np.asarray(mlx_probs.mask_invalid().values),
        np.asarray(jax_probs.mask_invalid().values),
        atol=1e-4,
        rtol=1e-4,
    )

  def _run_step_parity(
      self, jax_config: Any, *, step_size: int = 1, num_steps: int = 8
  ) -> None:
    """Checks per-step outputs and probabilities of `step_with_emits`.

    Cross-attention configs stream a source sequence, sliced like the queries,
    as constant `jax_config.source_name`.

    Args:
      jax_config: A JAX self-attention or streaming cross-attention config.
      step_size: Number of timesteps per `step_with_emits` call.
      num_steps: Number of `step_with_emits` calls.
    """
    source_name = getattr(jax_config, 'source_name', None)
    total = num_steps * step_size
    rng = np.random.default_rng(23)
    vals = rng.standard_normal((2, total, 8)).astype(np.float32)
    mask = np.ones((2, total), dtype=bool)
    mask[0, -1] = False
    mask[1, 2] = False
    vals = np.where(mask[:, :, None], vals, 0.0)
    src_vals = rng.standard_normal((2, total, 4)).astype(np.float32)
    src_mask = np.ones((2, total), dtype=bool)
    src_mask[0, 3] = False
    src_vals = np.where(src_mask[:, :, None], src_vals, 0.0)

    def jax_constants(t: slice) -> jax_types.Constants | None:
      if source_name is None:
        return None
      return {source_name: _jax_sequence(src_vals[:, t], src_mask[:, t])}

    def mlx_constants(t: slice) -> mlx_types.Constants | None:
      if source_name is None:
        return None
      return {
          source_name: mlx_types.Sequence(
              mx.array(src_vals[:, t]), mx.array(src_mask[:, t])
          )
      }

    def key_order(probs: np.ndarray) -> np.ndarray:
      # JAX emits a ring-buffer cache in physical slot order, MLX oldest-first.
      if jax_config.use_kv_cache_ringbuffer:
        return np.sort(probs, axis=-1)
      return probs

    everything = slice(None)
    jax_layer = jax_config.make()
    variables = jax_layer.init(
        jax.random.PRNGKey(17),
        _jax_sequence(vals, mask),
        training=False,
        constants=jax_constants(everything),
    )
    jax_bound = jax_layer.bind(variables)
    mlx_layer = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(mlx_layer, variables['params'], jax_config)

    jax_state = jax_bound.get_initial_state(
        2,
        jax_types.ShapeDType((8,), jnp.float32),
        training=False,
        constants=jax_constants(everything),
    )
    mlx_state = mlx_layer.get_initial_state(
        2,
        mlx_types.ShapeDType((8,), mx.float32),
        training=False,
        constants=mlx_constants(everything),
    )
    for start in range(0, total, step_size):
      t = slice(start, start + step_size)
      y_jax, jax_state, jax_emits = jax_bound.step_with_emits(
          _jax_sequence(vals[:, t], mask[:, t]),
          jax_state,
          training=False,
          constants=jax_constants(t),
      )
      y_mlx, mlx_state, mlx_emits = mlx_layer.step_with_emits(
          mlx_types.Sequence(mx.array(vals[:, t]), mx.array(mask[:, t])),
          mlx_state,
          training=False,
          constants=mlx_constants(t),
      )
      if source_name is None:
        self.assertIsInstance(mlx_emits, mlx_attention.SelfAttentionEmits)
        jax_probs = jax_emits.probabilities
        mlx_probs = mlx_emits.probabilities
      else:
        self.assertIsInstance(mlx_emits, mlx_attention.CrossAttentionEmits)
        jax_probs = jax_emits.probabilities_by_source[source_name]
        mlx_probs = mlx_emits.probabilities_by_source[source_name]
      np.testing.assert_array_equal(
          np.asarray(y_mlx.mask), np.asarray(y_jax.mask)
      )
      np.testing.assert_allclose(
          np.asarray(y_mlx.mask_invalid().values),
          np.asarray(y_jax.mask_invalid().values),
          atol=1e-4,
          rtol=1e-4,
      )
      np.testing.assert_array_equal(
          np.asarray(mlx_probs.mask), np.asarray(jax_probs.mask)
      )
      np.testing.assert_allclose(
          key_order(np.asarray(mlx_probs.values)),
          key_order(np.asarray(jax_probs.values)),
          atol=1e-4,
          rtol=1e-4,
      )

  @parameterized.product(
      local=(False, True),
      max_future_horizon=(0, 2),
      step_size=(1, 2),
  )
  def test_fifo_kv_cache_wraparound_and_emits_parity(
      self, local: bool, max_future_horizon: int, step_size: int
  ):
    # Emitted probabilities and step outputs must match JAX in layout and key
    # order (buffered keys oldest first, then the step's keys) while the FIFO
    # KV cache wraps across 8 steps with max_past_horizon=3.
    if local:
      jax_config = jax_attention.LocalDotProductSelfAttention.Config(
          num_heads=2,
          units_per_head=4,
          block_size=1,
          max_past_horizon=3,
          max_future_horizon=max_future_horizon,
          use_kv_cache_ringbuffer=False,
      )
    else:
      jax_config = jax_attention.DotProductSelfAttention.Config(
          num_heads=2,
          units_per_head=4,
          max_past_horizon=3,
          max_future_horizon=max_future_horizon,
          use_kv_cache_ringbuffer=False,
      )
    self._run_step_parity(jax_config, step_size=step_size)

  @parameterized.named_parameters(
      (
          'self_ringbuffer',
          jax_attention.DotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              max_past_horizon=3,
              max_future_horizon=2,
              use_kv_cache_ringbuffer=True,
          ),
          1,
      ),
      (
          'local_self_ringbuffer',
          jax_attention.LocalDotProductSelfAttention.Config(
              num_heads=2,
              units_per_head=4,
              block_size=1,
              max_past_horizon=3,
              max_future_horizon=2,
              use_kv_cache_ringbuffer=True,
          ),
          1,
      ),
      (
          'streaming_sinks',
          jax_attention.StreamingDotProductAttention.Config(
              source_name='enc',
              num_heads=2,
              units_per_head=4,
              max_past_horizon=3,
              use_bias=True,
              per_dim_scale=True,
              num_sink_embeddings=1,
          ),
          2,
      ),
      (
          'streaming_future_ringbuffer',
          jax_attention.StreamingDotProductAttention.Config(
              source_name='enc',
              num_heads=2,
              units_per_head=4,
              max_past_horizon=3,
              max_future_horizon=2,
              use_kv_cache_ringbuffer=True,
              input_projection=jax_attention.QueryAndKeyValueProjection(),
          ),
          1,
      ),
      (
          'streaming_rope_gqa',
          jax_attention.StreamingDotProductAttention.Config(
              source_name='enc',
              num_heads=4,
              num_kv_heads=2,
              units_per_head=4,
              max_past_horizon=4,
              query_network=_ROPE_10K,
              key_network=_ROPE_10K,
          ),
          1,
      ),
      (
          'streaming_local',
          jax_attention.StreamingLocalDotProductAttention.Config(
              source_name='enc',
              num_heads=2,
              units_per_head=4,
              block_size=2,
              max_past_horizon=3,
              max_future_horizon=1,
              use_bias=True,
              input_projection=jax_attention.QueryAndSharedKeyValueProjection(),
          ),
          2,
      ),
      (
          'streaming_local_ringbuffer',
          jax_attention.StreamingLocalDotProductAttention.Config(
              source_name='enc',
              num_heads=2,
              units_per_head=4,
              block_size=1,
              max_past_horizon=3,
              max_future_horizon=1,
              use_kv_cache_ringbuffer=True,
          ),
          1,
      ),
  )
  def test_step_parity(self, jax_config: Any, step_size: int):
    # The KV cache (max_past_horizon + max_future_horizon <= 5 entries) wraps
    # within the 8 steps.
    self._run_step_parity(jax_config, step_size=step_size)

  def test_attention_loader_validates_checkpoint_shapes(self):
    jax_config = jax_attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        input_projection=jax_attention.SeparateQueryKeyValueProjection(),
    )
    x = _jax_sequence(np.zeros((1, 3, 6), np.float32), np.ones((1, 3), bool))
    params = jax_config.make().init(jax.random.PRNGKey(0), x, training=False)[
        'params'
    ]
    kv_in_5 = np.zeros((5, 2, 4), np.float32)
    cases = (
        (
            {
                **params,
                'key_projection': {'kernel': kv_in_5},
                'value_projection': {'kernel': kv_in_5},
            },
            r"'kv_proj' of shape \(6, 16\)",
        ),
        (
            {**params, 'query_projection': {'kernel': np.zeros((6, 3, 4))}},
            r"'query_projection' kernel of shape \(in_features, 2, 4\)",
        ),
        (
            # A transposed [in, units_per_head, num_heads] kernel has the
            # right flattened size.
            {**params, 'query_projection': {'kernel': np.zeros((6, 4, 2))}},
            r"'query_projection' kernel of shape \(in_features, 2, 4\)",
        ),
        (
            # Concatenated K/V widths 12 + 4 match 2 * kv_dim = 16.
            {
                **params,
                'key_projection': {'kernel': np.zeros((6, 3, 4), np.float32)},
                'value_projection': {'kernel': np.zeros((6, 1, 4), np.float32)},
            },
            r"'key_projection' kernel of shape \(in_features, 2, 4\)",
        ),
        (
            {
                **params,
                'query_projection': {
                    **params['query_projection'],
                    'bias': np.zeros((2, 4), np.float32),
                },
            },
            "Unexpected attention projection bias for 'q_bias'",
        ),
        (
            {**params, 'sink_scalars': np.zeros((2,), np.float32)},
            "Unexpected attention parameter 'sink_scalars'",
        ),
    )
    for skip_materialization in (False, True):
      # Negative control: the parameters as Linen created them load cleanly.
      jax_to_mlx.load_linen_params(
          jax_to_mlx.convert_config(jax_config).make(),
          params,
          jax_config,
          skip_materialization=skip_materialization,
      )
      for bad_params, regex in cases:
        with self.subTest(f'{skip_materialization=}: {regex}'):
          mlx_layer = jax_to_mlx.convert_config(jax_config).make()
          with self.assertRaisesRegex(ValueError, regex):
            jax_to_mlx.load_linen_params(
                mlx_layer,
                bad_params,
                jax_config,
                skip_materialization=skip_materialization,
            )

    bias_sep_config = dataclasses.replace(jax_config, use_bias=True)
    bias_sep_params = bias_sep_config.make().init(
        jax.random.PRNGKey(1), x, training=False
    )['params']
    comb_config = jax_attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        use_bias=True,
        input_projection=jax_attention.CombinedQueryKeyValueProjection(),
    )
    comb_params = comb_config.make().init(
        jax.random.PRNGKey(2), x, training=False
    )['params']
    qkv_config = jax_attention.DotProductSelfAttention.Config(
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
        use_bias=True,
        input_projection=jax_attention.QueryAndKeyValueProjection(),
    )
    qkv_params = qkv_config.make().init(
        jax.random.PRNGKey(3), x, training=False
    )['params']
    pds_config = dataclasses.replace(
        jax_config, per_dim_scale=True, num_sink_embeddings=1
    )
    pds_params = pds_config.make().init(
        jax.random.PRNGKey(4), x, training=False
    )['params']
    scal_config = dataclasses.replace(jax_config, use_sink_scalars=True)
    scal_params = scal_config.make().init(
        jax.random.PRNGKey(5), x, training=False
    )['params']

    strict_cases: tuple[tuple[str, Any, Any, str], ...] = (
        (
            'missing_bias_when_use_bias_true',
            bias_sep_config,
            {
                **bias_sep_params,
                'query_projection': {
                    'kernel': bias_sep_params['query_projection']['kernel']
                },
            },
            "Expected attention projection bias for 'q_bias'",
        ),
        (
            'wrong_rank_projection_bias',
            bias_sep_config,
            {
                **bias_sep_params,
                'query_projection': {
                    **bias_sep_params['query_projection'],
                    'bias': np.zeros((8,), np.float32),
                },
            },
            r"bias for 'q_bias' of shape \(2, 4\)",
        ),
        (
            'transposed_projection_bias',
            bias_sep_config,
            {
                **bias_sep_params,
                'query_projection': {
                    **bias_sep_params['query_projection'],
                    'bias': np.zeros((4, 2), np.float32),
                },
            },
            r"bias for 'q_bias' of shape \(2, 4\)",
        ),
        (
            'wrong_stacked_axis_projection_bias',
            qkv_config,
            {
                **qkv_params,
                'key_value_projection': {
                    **qkv_params['key_value_projection'],
                    'bias': np.zeros((3, 2, 4), np.float32),
                },
            },
            r"bias for 'kv_bias' of shape \(2, 2, 4\)",
        ),
        (
            'transposed_combined_qkv_kernel',
            comb_config,
            {
                'query_key_value_projection': {
                    **comb_params['query_key_value_projection'],
                    'kernel': np.zeros((6, 3, 4, 2), np.float32),
                },
            },
            r'kernel of shape \(in_features, 3, 2, 4\)',
        ),
        (
            'unrecognized_kv_projection_keys',
            jax_config,
            {'query_projection': params['query_projection'], 'bogus_kv': {}},
            'Unrecognized KV projection keys',
        ),
        (
            'missing_query_projection',
            jax_config,
            {
                'key_projection': params['key_projection'],
                'value_projection': params['value_projection'],
            },
            "Missing 'query_projection'",
        ),
        (
            'missing_per_dim_scale',
            pds_config,
            {k: v for k, v in pds_params.items() if k != 'per_dim_scale'},
            "Expected attention parameter 'per_dim_scale'",
        ),
        (
            'missing_sink_key_embeddings',
            pds_config,
            {k: v for k, v in pds_params.items() if k != 'sink_key_embeddings'},
            "Expected attention parameter 'sink_key_embeddings'",
        ),
        (
            'missing_sink_scalars',
            scal_config,
            {k: v for k, v in scal_params.items() if k != 'sink_scalars'},
            "Expected attention parameter 'sink_scalars'",
        ),
        (
            'unexpected_qkv_on_non_combined',
            jax_config,
            {
                **params,
                'query_key_value_projection': comb_params[
                    'query_key_value_projection'
                ],
            },
            "Unexpected 'query_key_value_projection'",
        ),
        (
            'missing_qkv_on_combined',
            comb_config,
            params,
            'query_key_value_projection',
        ),
        (
            'unexpected_query_network_when_none',
            jax_config,
            {**params, 'query_network': {'kernel': np.zeros((4, 4))}},
            'query_network',
        ),
        (
            'non_mapping_top_level',
            jax_config,
            [params],
            'Expected DotProductSelfAttention parameters to be a Mapping',
        ),
        (
            'non_mapping_projection_scope',
            jax_config,
            {**params, 'query_projection': np.zeros((6, 2, 4), np.float32)},
            'Expected query_projection parameters to be a Mapping',
        ),
        (
            'zero_dim_kernel_array',
            jax_config,
            {**params, 'query_projection': {'kernel': np.array(1.0)}},
            "Expected rank-3 kernel in 'query_projection'",
        ),
        (
            'extra_subdict_key',
            jax_config,
            {
                **params,
                'query_projection': {
                    **params['query_projection'],
                    'extra': np.zeros((1,), np.float32),
                },
            },
            'Unexpected query_projection parameters',
        ),
    )
    for label, config, bad_p, regex in strict_cases:
      with self.subTest(case=label):
        mlx_layer = jax_to_mlx.convert_config(config).make()
        with self.assertRaisesRegex(ValueError, regex):
          jax_to_mlx.load_linen_params(mlx_layer, bad_p, config)

    # A shared-scope Serial of Dense and attention loads through
    # _SharedScopeParams and matches JAX.
    rng = np.random.default_rng(9)
    x_vals, enc_vals = rng.standard_normal((2, 1, 3, 6)).astype(np.float32)
    seq_mask = np.ones((1, 3), bool)
    jax_x = _jax_sequence(x_vals, seq_mask)
    jax_consts = {'enc': _jax_sequence(enc_vals, seq_mask)}
    mlx_x = mlx_types.Sequence(mx.array(x_vals), mx.array(seq_mask))
    mlx_consts = {
        'enc': mlx_types.Sequence(mx.array(enc_vals), mx.array(seq_mask))
    }
    for attn_config in (
        jax_attention.DotProductSelfAttention.Config(
            num_heads=2, units_per_head=3, max_past_horizon=2
        ),
        jax_attention.DotProductAttention.Config(
            source_name='enc', num_heads=2, units_per_head=3
        ),
    ):
      with self.subTest(shared_scope=type(attn_config).__qualname__):
        shared_serial_config = jax_combinators.Serial.Config(
            layers=[jax_dense.Dense.Config(features=6), attn_config],
            share_scope=True,
        )
        jax_shared = shared_serial_config.make()
        shared_vars = jax_shared.init(
            jax.random.PRNGKey(9), jax_x, training=False, constants=jax_consts
        )
        mlx_shared = jax_to_mlx.convert_config(shared_serial_config).make()
        jax_to_mlx.load_linen_params(
            mlx_shared, shared_vars['params'], shared_serial_config
        )
        jax_y = jax_shared.bind(shared_vars).layer(
            jax_x, training=False, constants=jax_consts
        )
        mlx_y = mlx_shared.layer(mlx_x, training=False, constants=mlx_consts)
        np.testing.assert_allclose(
            np.asarray(mlx_y.values),
            np.asarray(jax_y.values),
            atol=1e-5,
            rtol=1e-5,
        )

  def test_unsupported_jax_only_attention_fields_raise(self):
    class _CustomProjection(jax_attention.QueryKeyValueProjectionConfig):
      pass

    self_attention = functools.partial(
        jax_attention.DotProductSelfAttention.Config,
        num_heads=2,
        units_per_head=4,
        max_past_horizon=3,
    )
    cross_attention = functools.partial(
        jax_attention.DotProductAttention.Config,
        source_name='enc',
        num_heads=4,
        units_per_head=4,
    )

    def no_mlx_field(field: str) -> str:
      return rf'\.{field}=.* has no MLX equivalent'

    unsupported_projection = 'with einsum_factory or quantization_provider'
    for label, jax_config, regex in (
        (
            'per_dim_key_scale',
            self_attention(per_dim_scale=True, per_dim_key_scale=True),
            no_mlx_field('per_dim_key_scale'),
        ),
        (
            'relative_position_embedding',
            self_attention(
                relative_position_embedding=(
                    jax_attention.T5RelativePositionEmbedding.Config(
                        num_buckets=8, bidirectional=False, num_heads=2
                    )
                )
            ),
            no_mlx_field('relative_position_embedding'),
        ),
        (
            'experimental_accumulate_logits_in_float32',
            self_attention(experimental_accumulate_logits_in_float32=True),
            no_mlx_field('experimental_accumulate_logits_in_float32'),
        ),
        (
            'cross_gqa',
            cross_attention(num_kv_heads=2),
            no_mlx_field('num_kv_heads'),
        ),
        (
            'cross_recompute_kv',
            cross_attention(recompute_kv_per_step=True),
            no_mlx_field('recompute_kv_per_step'),
        ),
        (
            'cross_query_positions_name',
            cross_attention(query_positions_name='q_pos'),
            no_mlx_field('query_positions_name'),
        ),
        (
            'cross_sink_embeddings',
            cross_attention(num_sink_embeddings=1),
            no_mlx_field('num_sink_embeddings'),
        ),
        (
            'cross_sink_scalars',
            cross_attention(use_sink_scalars=True),
            no_mlx_field('use_sink_scalars'),
        ),
        (
            'precision',
            self_attention(precision=jax.lax.Precision.HIGHEST),
            no_mlx_field('precision'),
        ),
        (
            'einsum_factory',
            self_attention(
                input_projection=jax_attention.CombinedQueryKeyValueProjection(
                    einsum_factory=lambda: jnp.einsum
                )
            ),
            unsupported_projection,
        ),
        (
            'quantization_provider',
            self_attention(
                input_projection=jax_attention.CombinedQueryKeyValueProjection(
                    quantization_provider=cast(Any, object())
                )
            ),
            unsupported_projection,
        ),
        (
            'unsupported_projection_subclass',
            self_attention(input_projection=_CustomProjection()),
            'Unsupported QKV projection config',
        ),
        (
            'unsupported_projection_object',
            self_attention(input_projection=cast(Any, object())),
            'Unsupported QKV projection config',
        ),
    ):
      with self.subTest(case=label), self.assertRaisesRegex(ValueError, regex):
        jax_to_mlx.convert_config(jax_config)

  def test_sink_initializers_and_stacked_glorot_conversion(self):
    mx.random.seed(7)
    # Default sink_embeddings_init converts nn.linear.default_embed_init to
    # unit-expected-norm variance_scaling (non-zero on fresh MLX models).
    mlx_default_sink = jax_to_mlx.convert_config(
        jax_attention.DotProductSelfAttention.Config(
            num_heads=8,
            units_per_head=32,
            max_past_horizon=4,
            num_sink_embeddings=64,
        )
    ).make()
    assert mlx_default_sink.sink_key_embeddings is not None
    emp_norm_sq = float(
        np.mean(
            np.sum(
                np.array(mlx_default_sink.sink_key_embeddings) ** 2, axis=(1, 2)
            )
        )
    )
    np.testing.assert_allclose(emp_norm_sq, 1.0, rtol=0.15)

    # Custom sink_embeddings_init and sink_scalars_init convert via
    # map_initializer across self-attention and streaming cross-attention.
    mlx_custom_emb = jax_to_mlx.convert_config(
        jax_attention.StreamingDotProductAttention.Config(
            source_name='enc',
            num_heads=2,
            units_per_head=4,
            max_past_horizon=3,
            num_sink_embeddings=2,
            sink_embeddings_init=nn.initializers.ones_init(),
        )
    ).make()
    np.testing.assert_array_equal(
        np.array(mlx_custom_emb.sink_key_embeddings),
        np.ones((2, 2, 4), dtype=np.float32),
    )

    mlx_custom_scal = jax_to_mlx.convert_config(
        jax_attention.DotProductSelfAttention.Config(
            num_heads=4,
            units_per_head=4,
            max_past_horizon=3,
            use_sink_scalars=True,
            sink_scalars_init=nn.initializers.ones_init(),
        )
    ).make()
    np.testing.assert_array_equal(
        np.array(mlx_custom_scal.sink_scalars),
        np.ones((4,), dtype=np.float32),
    )

    # Stacked Glorot normal (mode='fan_avg') converts (-4, (-2, -1), (-3,)) ->
    # (-3, -1, (-2,)), matching JAX variance 2 / (64 + 256) = 0.00625 on both
    # CombinedQueryKeyValueProjection and QueryAndKeyValueProjection.
    jax_glorot_4d = jax.nn.initializers.glorot_normal(
        in_axis=-4, out_axis=(-2, -1), batch_axis=(-3,)
    )
    jax_x = _jax_sequence(
        np.ones((1, 2, 64), dtype=np.float32), np.ones((1, 2), dtype=bool)
    )
    mlx_x = mlx_types.Sequence(
        mx.ones((1, 2, 64), dtype=mx.float32),
        mx.ones((1, 2), dtype=mx.bool_),
    )
    expected_var = 2.0 / (64 + 256)

    jax_qkv_config = jax_attention.DotProductSelfAttention.Config(
        num_heads=8,
        units_per_head=32,
        max_past_horizon=2,
        input_projection=jax_attention.CombinedQueryKeyValueProjection(
            qkv_kernel_init=jax_glorot_4d
        ),
    )
    jax_qkv_vars = jax_qkv_config.make().init(
        jax.random.PRNGKey(0), jax_x, training=False
    )
    jax_qkv_var = float(
        np.var(
            np.asarray(
                nn.unbox(
                    jax_qkv_vars['params']['query_key_value_projection'][
                        'kernel'
                    ]
                )
            )
        )
    )
    mlx_qkv_layer = jax_to_mlx.convert_config(jax_qkv_config).make()
    mlx_qkv_layer.layer(mlx_x, training=False)
    assert mlx_qkv_layer.qkv_proj is not None
    mlx_qkv_var = float(np.var(np.array(mlx_qkv_layer.qkv_proj)))
    np.testing.assert_allclose(jax_qkv_var, expected_var, rtol=0.08)
    np.testing.assert_allclose(mlx_qkv_var, expected_var, rtol=0.08)
    self.assertGreater(abs(mlx_qkv_var - 2.0 / (64 + 3 * 256)), 0.0015)

    jax_kv_config = jax_attention.DotProductAttention.Config(
        source_name='enc',
        num_heads=8,
        units_per_head=32,
        input_projection=jax_attention.QueryAndKeyValueProjection(
            kv_kernel_init=jax_glorot_4d
        ),
    )
    jax_kv_vars = jax_kv_config.make().init(
        jax.random.PRNGKey(1),
        jax_x,
        training=False,
        constants={'enc': jax_x},
    )
    jax_kv_var = float(
        np.var(
            np.asarray(
                nn.unbox(
                    jax_kv_vars['params']['key_value_projection']['kernel']
                )
            )
        )
    )
    mlx_kv_layer = jax_to_mlx.convert_config(jax_kv_config).make()
    mlx_kv_layer.layer(mlx_x, training=False, constants={'enc': mlx_x})
    assert mlx_kv_layer.kv_proj is not None
    mlx_kv_var = float(np.var(np.array(mlx_kv_layer.kv_proj)))
    np.testing.assert_allclose(jax_kv_var, expected_var, rtol=0.08)
    np.testing.assert_allclose(mlx_kv_var, expected_var, rtol=0.08)
    self.assertGreater(abs(mlx_kv_var - 2.0 / (64 + 2 * 256)), 0.0015)

  @parameterized.named_parameters(
      (
          'unstacked_q_kernel',
          dict(in_axis=0, out_axis=(1, 2)),
          dict(in_axis=-3, out_axis=(-2, -1)),
          (64, 256),
      ),
      (
          'stacked_kv_kernel',
          dict(in_axis=0, out_axis=(2, 3), batch_axis=1),
          dict(in_axis=-4, out_axis=(-2, -1), batch_axis=-3),
          (64, 2, 256),
      ),
  )
  def test_projection_kernel_init_positive_axes(
      self,
      positive_axes: dict[str, Any],
      negative_axes: dict[str, Any],
      mlx_shape: tuple[int, ...],
  ):
    # Positive axes index the JAX [in, heads, units] or [in, 2, heads, units]
    # kernel, so they convert like the equivalent negative axes.
    def sample(axes: dict[str, Any]) -> np.ndarray:
      init = jax.nn.initializers.glorot_normal(**axes)
      mlx_proj = jax_to_mlx.convert_config(
          jax_attention.DotProductAttention.Config(
              source_name='enc',
              num_heads=8,
              units_per_head=32,
              input_projection=jax_attention.QueryAndKeyValueProjection(
                  q_kernel_init=init, kv_kernel_init=init
              ),
          )
      ).input_projection
      mlx_init = (
          mlx_proj.kv_kernel_init
          if len(mlx_shape) == 3
          else mlx_proj.q_kernel_init
      )
      return np.array(mlx_init(mx.random.key(0), mlx_shape, mx.float32))

    positive = sample(positive_axes)
    np.testing.assert_array_equal(positive, sample(negative_axes))
    # Glorot variance 2 / (fan_in + fan_out) = 2 / (64 + 256), excluding the
    # stacked K/V axis from fan_out.
    np.testing.assert_allclose(np.var(positive), 2.0 / (64 + 256), rtol=0.08)


class AttentionIntegrationParityTest(parameterized.TestCase):
  """End-to-end multi-layer Transformer and cross-attention parity tests."""

  def _assert_model_layer_and_step_parity(
      self,
      jax_config: Any,
      jax_x: jax_types.Sequence,
      mlx_x: mlx_types.Sequence,
      *,
      jax_consts: jax_types.Constants | None = None,
      mlx_consts: mlx_types.Constants | None = None,
      atol: float = 1e-3,
      rtol: float = 1e-3,
  ) -> None:
    jax_model = jax_config.make()
    variables = jax_model.init(
        jax.random.PRNGKey(0), jax_x, training=False, constants=jax_consts
    )
    jax_bound = jax_model.bind(variables)
    jax_y = jax_bound.layer(jax_x, training=False, constants=jax_consts)

    mlx_model = jax_to_mlx.convert_config(jax_config).make()
    jax_to_mlx.load_linen_params(
        mlx_model,
        variables['params'],
        jax_config,
        input_spec=mlx_x.channel_spec,
        constants=mlx_consts,
    )
    mlx_y = mlx_model.layer(mlx_x, training=False, constants=mlx_consts)
    np.testing.assert_array_equal(
        np.asarray(mlx_y.mask), np.asarray(jax_y.mask)
    )
    np.testing.assert_allclose(
        np.asarray(mlx_y.values), np.asarray(jax_y.values), atol=atol, rtol=rtol
    )

    jax_step, _, _ = jax_utils.step_by_step_static(
        jax_bound, jax_x, training=False, constants=jax_consts, with_emits=False
    )
    state = mlx_model.get_initial_state(
        mlx_x.shape[0], mlx_x.channel_spec, training=False, constants=mlx_consts
    )
    bs = mlx_model.block_size
    outs = []
    for t in range(0, mlx_x.shape[1], bs):
      y_t, state = mlx_model.step(
          mlx_x[:, t : t + bs], state, training=False, constants=mlx_consts
      )
      outs.append(y_t)
    mlx_step = mlx_types.Sequence(
        mx.concatenate([o.values for o in outs], axis=1),
        mx.concatenate([o.mask for o in outs], axis=1),
    )
    np.testing.assert_array_equal(
        np.asarray(mlx_step.mask), np.asarray(jax_step.mask)
    )
    np.testing.assert_allclose(
        np.asarray(mlx_step.values),
        np.asarray(jax_step.values),
        atol=atol,
        rtol=rtol,
    )

  @parameterized.named_parameters(
      (
          'decoder_transformer_repeat_rope',
          jax_combinators.Serial.Config([
              jax_simple.Embedding.Config(num_embeddings=64, dimension=16),
              jax_combinators.Repeat.Config(
                  num_repeats=2,
                  layer=jax_combinators.Serial.Config([
                      jax_combinators.Residual.Config([
                          jax_normalization.RMSNormalization.Config(),
                          jax_attention.DotProductSelfAttention.Config(
                              num_heads=4,
                              units_per_head=4,
                              max_past_horizon=32,
                              max_future_horizon=0,
                              query_network=_ROPE_10K,
                              key_network=_ROPE_10K,
                          ),
                          jax_simple.Flatten.Config(),
                      ]),
                      jax_combinators.Residual.Config([
                          jax_normalization.RMSNormalization.Config(),
                          jax_dense.Dense.Config(
                              features=32, activation=jax.nn.gelu
                          ),
                          jax_dense.Dense.Config(features=16),
                      ]),
                  ]),
              ),
              jax_normalization.RMSNormalization.Config(),
              jax_dense.Dense.Config(features=64),
          ]),
      ),
      (
          'gqa_decoder_rope',
          jax_combinators.Serial.Config([
              jax_simple.Embedding.Config(num_embeddings=64, dimension=16),
              jax_combinators.Residual.Config([
                  jax_normalization.RMSNormalization.Config(),
                  jax_attention.DotProductSelfAttention.Config(
                      num_heads=4,
                      num_kv_heads=2,
                      units_per_head=4,
                      max_past_horizon=32,
                      max_future_horizon=0,
                      input_projection=(
                          jax_attention.SeparateQueryKeyValueProjection()
                      ),
                      query_network=_ROPE_10K,
                      key_network=_ROPE_10K,
                  ),
                  jax_simple.Flatten.Config(),
              ]),
              jax_combinators.Residual.Config([
                  jax_normalization.RMSNormalization.Config(),
                  jax_dense.Dense.Config(features=32, activation=jax.nn.gelu),
                  jax_dense.Dense.Config(features=16),
              ]),
              jax_dense.Dense.Config(features=64),
          ]),
      ),
  )
  def test_token_decoder_models(self, jax_config):
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, 64, size=(2, 6), dtype=np.int32)
    mask = np.ones((2, 6), dtype=bool)
    jax_x = jax_types.Sequence(jnp.asarray(tokens), jnp.asarray(mask))
    mlx_x = mlx_types.Sequence(mx.array(tokens), mx.array(mask))
    self._assert_model_layer_and_step_parity(jax_config, jax_x, mlx_x)

  def test_conv_attention_pooling_model(self):
    dim = 16
    jax_config = jax_combinators.Serial.Config([
        jax_convolution.Conv1D.Config(
            filters=dim, kernel_size=3, padding='causal'
        ),
        jax_simple.Swish.Config(),
        jax_combinators.Residual.Config([
            jax_normalization.RMSNormalization.Config(),
            jax_attention.DotProductSelfAttention.Config(
                num_heads=2,
                units_per_head=dim // 2,
                max_past_horizon=32,
                max_future_horizon=0,
            ),
            jax_simple.Flatten.Config(),
        ]),
        jax_pooling.MaxPooling1D.Config(pool_size=2, padding='causal'),
        jax_dense.Dense.Config(features=dim),
    ])
    rng = np.random.default_rng(43)
    vals = rng.standard_normal((2, 8, 8)).astype(np.float32)
    mask = np.ones((2, 8), dtype=bool)
    self._assert_model_layer_and_step_parity(
        jax_config,
        _jax_sequence(vals, mask),
        mlx_types.Sequence(mx.array(vals), mx.array(mask)),
        atol=5e-3,
        rtol=5e-3,
    )

  def test_encoder_decoder_cross_attention_model(self):
    dim = 16
    jax_config = jax_combinators.Serial.Config([
        jax_combinators.Residual.Config([
            jax_normalization.RMSNormalization.Config(),
            jax_attention.DotProductSelfAttention.Config(
                num_heads=2,
                units_per_head=dim // 2,
                max_past_horizon=32,
                max_future_horizon=0,
            ),
            jax_simple.Flatten.Config(),
        ]),
        jax_combinators.Residual.Config([
            jax_normalization.RMSNormalization.Config(),
            jax_attention.DotProductAttention.Config(
                source_name='encoder',
                num_heads=2,
                units_per_head=dim // 2,
            ),
            jax_simple.Flatten.Config(),
        ]),
        jax_combinators.Residual.Config([
            jax_normalization.RMSNormalization.Config(),
            jax_dense.Dense.Config(features=dim * 2, activation=jax.nn.gelu),
            jax_dense.Dense.Config(features=dim),
        ]),
    ])
    rng = np.random.default_rng(44)
    vals = rng.standard_normal((2, 6, dim)).astype(np.float32)
    enc_vals = rng.standard_normal((2, 8, dim)).astype(np.float32)
    mask = np.ones((2, 6), dtype=bool)
    enc_mask = np.ones((2, 8), dtype=bool)
    jax_consts = {'encoder': _jax_sequence(enc_vals, enc_mask)}
    mlx_consts = {
        'encoder': mlx_types.Sequence(mx.array(enc_vals), mx.array(enc_mask))
    }
    self._assert_model_layer_and_step_parity(
        jax_config,
        _jax_sequence(vals, mask),
        mlx_types.Sequence(mx.array(vals), mx.array(mask)),
        jax_consts=jax_consts,
        mlx_consts=mlx_consts,
    )


if __name__ == '__main__':
  absltest.main()
