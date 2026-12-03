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
"""Sequence layers in MLX."""

# (re-export the names for typechecking)
# pylint: disable=useless-import-alias
from sequence_layers.mlx import backend as backend
from sequence_layers.mlx import initializers as initializers
from sequence_layers.mlx import utils as utils

# pylint: disable=wildcard-import
from sequence_layers.mlx._src.attention import *
from sequence_layers.mlx._src.combinators import *
from sequence_layers.mlx._src.conditioning import *
from sequence_layers.mlx._src.convolution import *
from sequence_layers.mlx._src.dense import *
from sequence_layers.mlx._src.dsp import *
from sequence_layers.mlx._src.normalization import *
from sequence_layers.mlx._src.pooling import *
from sequence_layers.mlx._src.position import *
from sequence_layers.mlx._src.simple import *
from sequence_layers.mlx._src.types import *

from sequence_layers.mlx import typing as typing
