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
"""Tests that common Config fields are uniformly documented across JAX layers."""

import ast
import inspect
import sys
import types as pytypes

import sequence_layers.jax as sl
from sequence_layers.jax import test_utils

_EXPECTED_COMMENT_PREFIXES: dict[str, str] = {
    'name': '# An optional name for the layer.',
    'compute_dtype': "# The dtype of the layer's computations",
    'param_dtype': "# The dtype of the layer's parameters.",
    'precision': '# Precision config to use for numerical operations.',
    'sharding': "# Optional sharding for the layer's parameters.",
    'kernel_sharding': '# Optional sharding for the kernel.',
    'bias_sharding': '# Optional sharding for the bias.',
    'scale_sharding': '# Optional sharding for the scale.',
    'embedding_sharding': '# Optional sharding for the embedding table.',
    'per_dim_scale_sharding': (
        '# Optional sharding for the per_dim_scale factor.'
    ),
    'sink_embeddings_sharding': '# Optional sharding for the sink embeddings.',
    'kernel_constraint': '# Optional weight constraint to apply to the kernel.',
    'einsum_factory': (
        '# Optional callable that returns a jnp.einsum-compatible function to'
        ' use'
    ),
    'quantization_provider': (
        '# Optional quantization provider for quantization aware training.'
    ),
}


def _public_config_classes() -> list[type[object]]:
  """Returns all public Config dataclasses in sequence_layers.jax."""
  configs: set[type[object]] = set()
  modules = [
      module
      for name, module in list(sys.modules.items())
      if name.startswith('sequence_layers.jax.')
      and not name.endswith('_test')
      and not name.startswith('sequence_layers.jax.examples')
      and name not in (
          'sequence_layers.jax.test_utils',
          'sequence_layers.jax.attention.test_utils',
      )
      and isinstance(module, pytypes.ModuleType)
  ]
  for module in modules:
    pending = [
        cls
        for name, cls in vars(module).items()
        if inspect.isclass(cls)
        and cls.__module__ == module.__name__
        and not name.startswith('_')
    ]
    while pending:
      cls = pending.pop()
      if issubclass(cls, sl.SequenceLayerConfig) and not inspect.isabstract(
          cls
      ):
        configs.add(cls)
      elif (
          cls.__name__ == 'Config'
          and hasattr(cls, '__dataclass_fields__')
          and not inspect.isabstract(cls)
      ):
        configs.add(cls)
      pending.extend(
          nested
          for name, nested in vars(cls).items()
          if inspect.isclass(nested)
          and not name.startswith('_')
          and nested.__qualname__ == f'{cls.__qualname__}.{name}'
      )
  return sorted(configs, key=lambda c: f'{c.__module__}.{c.__qualname__}')


def _find_class_node(tree: ast.AST, qualname: str) -> ast.ClassDef | None:
  parts = qualname.split('.')
  current: ast.AST = tree
  for part in parts:
    found = None
    for child in ast.iter_child_nodes(current):
      if isinstance(child, ast.ClassDef) and child.name == part:
        found = child
        break
    if found is None:
      return None
    current = found
  return current if isinstance(current, ast.ClassDef) else None


class ConfigDocsTest(test_utils.SequenceLayerTest):
  """Verifies common Config fields carry uniform inline documentation."""

  def test_common_fields_uniformly_documented(self):
    configs = _public_config_classes()
    self.assertNotEmpty(configs)

    module_cache: dict[str, tuple[list[str], ast.Module]] = {}
    violations: list[str] = []

    for cls in configs:
      module = sys.modules[cls.__module__]
      source_file = inspect.getsourcefile(module)
      self.assertIsNotNone(source_file)
      assert source_file is not None
      if source_file not in module_cache:
        with open(source_file, 'r', encoding='utf-8') as f:
          text = f.read()
        module_cache[source_file] = (text.splitlines(), ast.parse(text))

      lines, tree = module_cache[source_file]
      cls_node = _find_class_node(tree, cls.__qualname__)
      self.assertIsNotNone(
          cls_node, f'Could not find AST node for {cls.__qualname__}'
      )
      assert cls_node is not None

      for stmt in cls_node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(
            stmt.target, ast.Name
        ):
          continue
        field_name = stmt.target.id
        if field_name not in _EXPECTED_COMMENT_PREFIXES:
          continue

        expected_prefix = _EXPECTED_COMMENT_PREFIXES[field_name]
        idx = stmt.lineno - 2
        comment_lines: list[str] = []
        while idx >= 0 and lines[idx].lstrip().startswith('#'):
          if lines[idx].strip().startswith('# copybara:'):
            break
          comment_lines.append(lines[idx].strip())
          idx -= 1
        comment_lines.reverse()

        if not comment_lines or not comment_lines[0].startswith(
            expected_prefix
        ):
          violations.append(
              f'{cls.__module__}.{cls.__qualname__}.{field_name} '
              f'(line {stmt.lineno}): expected comment starting with '
              f'{expected_prefix!r}, got {comment_lines!r}'
          )

    self.assertEmpty(
        violations,
        'Found non-uniform Config field documentation:\n'
        + '\n'.join(violations),
    )


if __name__ == '__main__':
  test_utils.main()
