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
"""JAX weight initializers, re-exported from `flax.linen.initializers`."""

from flax.linen import initializers as flax_initializers

zeros = flax_initializers.zeros
ones = flax_initializers.ones
zeros_init = flax_initializers.zeros_init
ones_init = flax_initializers.ones_init
normal = flax_initializers.normal
uniform = flax_initializers.uniform
variance_scaling = flax_initializers.variance_scaling
glorot_uniform = flax_initializers.glorot_uniform
glorot_normal = flax_initializers.glorot_normal
lecun_uniform = flax_initializers.lecun_uniform
lecun_normal = flax_initializers.lecun_normal
he_uniform = flax_initializers.he_uniform
he_normal = flax_initializers.he_normal
truncated_normal = flax_initializers.truncated_normal

__all__ = [
    'zeros',
    'ones',
    'zeros_init',
    'ones_init',
    'normal',
    'uniform',
    'variance_scaling',
    'glorot_uniform',
    'glorot_normal',
    'lecun_uniform',
    'lecun_normal',
    'he_uniform',
    'he_normal',
    'truncated_normal',
]
