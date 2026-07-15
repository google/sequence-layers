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
"""Pytest collection configuration for the MLX backend.

The MLX backend is being ported incrementally from a raw import. Test files
listed in _UNPORTED_TESTS have not yet been rewritten to conform to the
specs-based architecture and are excluded from pytest collection.

As each module is ported, remove its test file from the set below. When the
set is empty (Goal 13: Final Packaging), delete this file.
"""

import pathlib

# Test files not yet ported from the raw import. Remove entries as modules
# are ported to the specs-based architecture. When empty, delete this file.
_UNPORTED_TESTS: set[str] = {
    'attention_test.py',
    'backend_dispatch_test.py',
    'combinators_test.py',
    'conditioning_test.py',
    'convolution_test.py',
    'cross_backend_test.py',
    'decoder_transformer_test.py',
    'dense_test.py',
    'dsp_test.py',
    'export_test.py',
    'normalization_test.py',
    'pooling_test.py',
    'position_test.py',
    'simple_test.py',
    'weight_converter_test.py',
}


def pytest_ignore_collect(
    collection_path: pathlib.Path,
    config,  # noqa: ARG001
) -> bool | None:
  """Skip unported test files during pytest collection."""
  if collection_path.name in _UNPORTED_TESTS:
    return True
  return None
