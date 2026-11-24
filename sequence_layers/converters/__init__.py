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
"""Converters between SequenceLayers backends.

-   `jax_to_mlx`: converts JAX configs to MLX configs (`convert_config`) and
    loads Linen-trained parameters into MLX layers (`load_linen_params`).
    Requires both JAX and MLX.

Import the submodule directly; this package does not import it, so importing
`sequence_layers.converters` alone does not require MLX.
"""
