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

from sequence_layers.mlx import backend
from sequence_layers.mlx import initializers
from sequence_layers.mlx._src import types

# Shared types
ChannelSpec = types.ChannelSpec
check_layer = types.check_layer
check_layer_with_emits = types.check_layer_with_emits
check_step = types.check_step
check_step_with_emits = types.check_step_with_emits
Constants = types.Constants
DType = types.DType
Emits = types.Emits
Emitting = types.Emitting
HashableArray = types.HashableArray
MaskedSequence = types.MaskedSequence
PreservesShape = types.PreservesShape
PreservesType = types.PreservesType
ReceptiveField = types.ReceptiveField
Sequence = types.Sequence
SequenceLayer = types.SequenceLayer
SequenceLayerConfig = types.SequenceLayerConfig
Shape = types.Shape
ShapeDType = types.ShapeDType
ShapeLike = types.ShapeLike
State = types.State
Stateless = types.Stateless
StatelessEmitting = types.StatelessEmitting
StatelessPointwise = types.StatelessPointwise
StatelessPointwiseFunctor = types.StatelessPointwiseFunctor
Steppable = types.Steppable

__all__ = [
    'backend',
    'initializers',
    'Constants',
    'Sequence',
    'MaskedSequence',
    'SequenceLayer',
    'SequenceLayerConfig',
    'check_layer',
    'check_layer_with_emits',
    'check_step',
    'check_step_with_emits',
    'Stateless',
    'StatelessPointwise',
    'StatelessPointwiseFunctor',
    'StatelessEmitting',
    'Steppable',
    'PreservesShape',
    'PreservesType',
    'ReceptiveField',
    'Shape',
    'ShapeDType',
    'ShapeLike',
    'DType',
    'State',
    'Emits',
    'Emitting',
    'HashableArray',
    'ChannelSpec',
]
