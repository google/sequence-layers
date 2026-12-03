# SequenceLayers Coding Guide: Specifications & Conventions

This guide outlines the coding standards, structural conventions, and toolchain
rules for developing `SequenceLayers`. These guidelines ensure consistent layer
design, strict typing, and cross-backend compatibility (JAX and MLX) across the
codebase.

> [!IMPORTANT] Read `DESIGN.md` (§7) for the architectural rationale behind
> specifications and multi-backend encapsulation.

## Scope

*   **Design Rules (🏛️)**: Universal structural guidelines that apply to all
    layer implementations, configurations, and shared specification interfaces.
*   **Toolchain Rules (🔧)**: Conventions for static analysis, type checking, and
    modern Python features (enforced by `pyrefly` and `pylint`).

## Framework Status

1.  **JAX**: Stable, backward-compat required. Do not change public APIs (names,
    interfaces, type signatures) without explicit justification.
2.  **MLX**: In progress. See Porting Workflow below.

## Porting Workflow

When porting or refactoring across backends, you are likely in one of these
scenarios (or a **Full Port** combining them):

1.  **Interface Extraction**: JAX and MLX implementations exist but don't
    inherit from a shared interface. Find shared config fields, layer classes,
    methods, and arguments. Codify the shared interface in `specs/_src/<m>.py`.
    Both backends should inherit from the spec class (in appropriate MRO order;
    see rule 4), provided it does not break JAX backward compatibility.
2.  **Test Unification**: JAX and MLX implementations exist but don't share
    tests. Given the unified interface in `specs/_src/<m>.py`, refactor shared
    test logic into `specs/_src/<m>_behaviors.py`. *Prefer JAX tests as the
    basis when they cover equivalent features.*
3.  **Full Port / Feature Porting**: A JAX-only layer needs a port to another
    backend (e.g., MLX). **Start by abstracting the tests** (TDD): codify the
    interface in `specs/_src/<m>.py` and tests in `specs/_src/<m>_behaviors.py`
    (preferring JAX tests as basis), then create or update
    `<backend>/_src/<m>{,_test}.py` (e.g., `mlx/_src/<m>{,_test}.py`).
4.  **Backend-specific supersets**: When a backend implements extra features
    beyond the shared spec, common functionality goes in the behaviors file,
    while backend-specific extensions stay in that backend's test file. Consider
    whether extended features could be generalized into the shared spec.

--------------------------------------------------------------------------------

## Design Rules 🏛️

### Architecture

1.  **Up-front readability & purely declarative `specs/`**: Backend files must
    be self-contained. Re-declare all defaults, docstrings, function signatures,
    and Config fields. Users should never need to read `specs/` to understand a
    backend's API.

    Methods and properties on spec ABCs and Protocols are `@abc.abstractmethod`
    with no implementation body (`...` or a docstring only). If `pyrefly`
    reports `[bad-instantiation]` on a mock class in `specs/*_behaviors.py`,
    implement the abstract member on the mock class instead of adding a body to
    `specs/`.

    Exception: where tests instantiate a spec base class, a method may be a
    concrete stub that raises `NotImplementedError` (e.g.,
    `SequenceLayerConfig.make` in `specs/_src/types.py`), while the backend
    version stays `@abc.abstractmethod`.

    `specs/test_utils.py` and `specs/utils.py` may contain concrete code of
    these kinds:

    -   Module-level utilities in `ModuleSpec` that `<backend>/<module>.py`
        exposes as thin wrappers (re-declaring the signature, defaults, and
        docstring, and delegating the body to `spec.<fn>(...)`), e.g.
        `standard_dtype_configs`, `zip_longest`, `named_product`.
    -   `_`-prefixed helpers for `<backend>/<module>.py`, omitted from
        `ModuleSpec`, e.g. `_random_sequence_arrays`. Backends call them with a
        `protected-access` pylint disable.
    -   Helpers on `SequenceLayerTest` that only `specs/*_behaviors.py` call,
        e.g. `assertConfigDefaults`.

    Trivial pass-throughs, e.g. a `make_layer` that only calls `config.make()`,
    don't qualify; call the backend directly.
2.  **Generics and typing**: Spec layer classes are generic (e.g., over
    `SequenceT` and `ShapeDTypeT`); backends specialize them with concrete
    types. `{jax,mlx}/typing.py` share one annotation vocabulary, ports keep
    JAX's shape annotations (`jt.*` in JAX, `typing.*` in MLX; see Toolchain
    rule 4), and backend `_src/types.py` modules alias spec types they reuse
    unchanged (e.g., `PaddingMode = spec.PaddingMode`).
3.  **Rigid signatures / LSP**: Match spec parameter names and signatures
    exactly, preserving `ParamSpec` / `**P` annotations. No `**kwargs`. Include
    all protocol parameters (e.g., `training: bool`) even if unused by a
    particular backend — this maintains Liskov Substitution Principle
    compliance.
4.  **MRO**: The abstract spec class should be the last one inherited. Example:
    `class StatelessEmitting(Emitting, spec.StatelessEmitting)` (except
    `abc.ABC` on intermediate abstract bases; see Toolchain rule 6).
5.  **Construction & lazy allocation**: See `DESIGN.md` (§7) for `config.make()`
    / `Layer(config)`, frozen `Config` dataclasses (checked by
    `SequenceLayerConfigTest.test_configs_are_frozen_dataclasses`), and lazy
    parameter allocation. The backend `SequenceLayerConfig.__post_init__`
    converts list fields to tuples so configs stay hashable;
    `Config.__post_init__` overrides call `super().__post_init__()` first.

    -   Stateful backends (e.g., MLX) create parameters whose shapes come from
        the `Config` in `__init__`.
    -   When `_build` runs on an already-built layer, validate existing
        parameter shapes against the incoming shape. Override `unfreeze()` on
        MLX layers that hold non-trainable state (e.g., `BatchNormalization`
        running statistics) so `model.unfreeze()` keeps them frozen.
6.  **Config specs nested**: In `specs/` files, `Config` classes are nested
    within the layer classes they configure, paralleling the structure in
    backend implementations.
7.  **Config field completeness**: Config fields that are semantically identical
    across backends must be declared in the spec Config. Use the broadest common
    type (e.g., `int` if both JAX and MLX use `int`). Fields that are
    backend-specific (e.g., `kernel_sharding`, `rng_collection`) stay only in
    the backend Config.
8.  **Field name compatibility**: Spec field names must match the existing JAX
    field name for backward compatibility. If a rename is justified, document
    the reason in the spec docstring and provide a backward-compatible alias in
    JAX.
9.  **Inline per-field comments (no `Attributes:` blocks)**: Document fields on
    dataclasses, `Config` classes, and `PyTreeNode` / struct classes using
    detailed inline `#` comments placed directly above each field (as in
    `jax/dense.py`'s `Dense.Config`), rather than listing fields in an
    `Attributes:` section of the class docstring.
10. **Spell out `config` (never `cfg`)**: Always spell out `config` in
    identifier and parameter names (e.g., `config`, `router_config`,
    `expert_config`) rather than abbreviating as `cfg`.
11. **Internal helpers**: See `DESIGN.md` (§7) for the `_src/` vs.
    public-submodule layout. Internal helpers omitted from `__all__` are
    `_`-prefixed when file-local and unprefixed when shared across sibling
    modules.
12. **Follow JAX's structure**: Use JAX's layer names and module split unless
    there is a reason to diverge (e.g., efficiency or a cleaner typed design),
    and explain the divergence in the change description. Where parameter or
    submodule attribute names differ between frameworks, `converters/` maps
    between them.
13. **Strict converter validation**: `convert_config()` and
    `load_linen_params()` raise `ValueError` on unsupported JAX options, missing
    or unexpected parameter keys, non-`Mapping` parameter trees, and zero-sized
    or mismatched-shape weights. When a standalone weight loader assigns weights
    directly and validates shapes against `config`, skip dummy materialization.

### Testing

1.  **Behavior tests via inheritance**: Behavior files
    (`specs/**/*_behaviors.py`) define backend-agnostic test cases, and backend
    test files inherit from them.
    -   No `abc.ABC` in behavior test classes (they won't be discovered by
        pytest since files are named `*_behaviors.py`, not `*_test.py`).
    -   No cross-importing between behavior files. Prefer duplicating small
        helpers or using shared bases in non-behavior modules.
    -   Behavior classes inherit from `test_utils_spec.SequenceLayerTest` (or a
        similar shared base). Backend test classes subclass the backend's
        `test_utils.SequenceLayerTest` first (MRO convention). Shared tests
        access the backend package under test via `self.sl` (e.g.,
        `self.sl.<ClassName>`), provided by `SequenceLayerTest`.
    -   Large modules whose JAX tests are split across files (e.g., 1D/2D
        convolutions or attention) may mirror that split in
        `specs/_src/<m>*_behaviors.py`.
2.  **Backend-native syntax in tests**: In backend test files, use
    backend-specific types (`jnp`, `sl.Sequence`, etc.). Import the backend as
    `sl` (e.g., `import sequence_layers.mlx as sl`).
3.  **Avoid `super()` in diamond test hierarchies**: When dealing with diamond
    inheritance (test base + backend-specific mock), `super()` calls can be
    brittle. Use explicit class delegation (e.g.,
    `backend_sl.Stateless.step(self, ...)`).
4.  **Capture `self.sl` before nested classes**: Capture `backend_sl = self.sl`
    before a nested mock class whenever methods inside that class need the
    backend package, since the inner method's `self` shadows the test's `self`.
5.  **Reach backend ops via `self.xp` and `self.nn`**: Behavior files must not
    import backend libraries directly.
    -   Use `self.xp` for array/dtype ops and `self.nn` for activations. Each
        backend's `SequenceLayerTest` wires these to the name-normalized
        `<backend>.backend.xp` / `.nn` wrappers, since raw `jnp`, `mx`,
        `flax.linen`, and `mlx.nn` APIs differ (e.g. `swish` vs. `silu`). If a
        test needs an op or dtype the `specs/backend.py` protocol lacks, add it
        to the protocol and both wrappers.
    -   The `nn` wrappers give consistent names but keep each framework's native
        behavior (e.g., `gelu` approximates in JAX and is exact in MLX). For
        defined semantics, use layer configs such as
        `Gelu.Config(approximate=...)`.
    -   In `@parameterized` decorators (evaluated at class definition, before
        `self` exists), use `test_utils_spec.standard_dtype_configs(...)` or
        pass accessor lambdas such as `('float16', lambda xp: xp.float16)` or
        `('glorot_uniform', lambda inits: inits.glorot_uniform())` and call them
        in the test body, rather than passing attribute name strings to
        `getattr`.
6.  **`verify_contract` in every behavior test**: Each layer's behavior test
    class should call `self.verify_contract(l, x, training=False)` to verify the
    SequenceLayer Contract (layer-step equivalence, padding invariance, batching
    invariance).
7.  **`test_utils.main()` entry point**: Backend test files end with
    `if __name__ == '__main__': test_utils.main()`, so the test runner is named
    in one place and can be changed there.
8.  **Expected values and negative controls**: In new shared and converter
    tests, check against precomputed expected values or an independent reference
    (e.g., NumPy, or comparing JAX and MLX outputs), rather than calling
    `self.nn.<fn>` or re-deriving the layer's formula. Check that each new
    assertion fails on a known-wrong answer. Keep existing goldens in
    `jax/*_test.py` as they are.
9.  **`ModuleSpecTest`**: Each `<m>_behaviors.py` next to a spec module `<m>.py`
    defines `class ModuleSpecTest(test_utils_spec.ModuleSpecTest)` checking
    `self.sl` against `<m>_spec.ModuleSpec`.
10. **Test each public class and entry point directly**: Cover each public class
    and its supported options directly, even when sibling classes share an
    internal helper (e.g., test `share_scope` on every combinator that exposes
    it).

### ModuleSpec

1.  **Collocation**: Define `ModuleSpec` protocols in the specific spec module
    they describe (e.g., `specs/_src/simple.py`, `specs/_src/types.py`), not in
    `specs/__init__.py`.
2.  **`__all__` from `ModuleSpec`**: Each spec module derives `__all__` from
    `ModuleSpec` properties and adds `'ModuleSpec'` (`specs/__init__.py` exports
    `__all__ = ['ModuleSpec']`). Method-only protocols without module-level
    implementations, such as `specs/initializers.py`, list `'ModuleSpec'` and
    their public type aliases explicitly. Define backend-only `ModuleSpec` names
    in the spec module too, e.g. `ShapeDType = ChannelSpec`.
3.  **Protocol alignment**: Keep protocols aligned with usage in shared tests.
    When exposing new modules or utilities via backend implementations, update
    the relevant `ModuleSpec`.
4.  **Completeness**: Every public spec class or function in a `specs/` module
    must have an entry in `ModuleSpec`, except shared test bases in
    `specs/test_utils.py` that only behavior files subclass (e.g.,
    `ModuleSpecTest`). Helpers meant only to assist downstream backend
    implementations must be `_`-prefixed so they are unambiguously excluded from
    `ModuleSpec` and `__all__`. Group each kind under its own section banner. A
    missing entry for any other public symbol is a bug.
5.  **Top-level composition**: `specs.ModuleSpec` combines every ported module's
    `ModuleSpec` (subclassing flat `_src/` protocols and declaring properties
    for public submodules); add a module once every backend implements it.

--------------------------------------------------------------------------------

## Toolchain Rules 🔧

*Apply to all Python files.*

1.  **PEP 695 syntax**: Use `class Foo[T]:` instead of `TypeVar` +
    `Generic[...]`. Legacy files may use the older syntax.
2.  **Pyrefly priority**: Pyrefly over Pylint for structural correctness and
    type safety. Prefer `from typing import ...` over `import typing` in new
    code. Fix type errors at the source: checks reject added
    `# pyrefly: ignore`, `# type: ignore`, and `# pytype: disable`/`skip-file`
    comments (include a minimal repro in the description if a checker is wrong).
3.  **`@override` mandatory**: Implementations of abstract methods in backends
    must be decorated with `@override` (from `typing`).
4.  **Import naming**:
    -   Import sibling modules of the same backend package without an alias
        (including `from sequence_layers.mlx import typing` in MLX). Fixed
        aliases are `sl` (backend package), `jt` (`jax.typing`), `spec` /
        `<module>_spec` (`specs/` modules), and standard third-party aliases
        (`jnp`, `mx`, `nn`).
    -   Import a module's own spec or behaviors file as `spec`; alias other
        `specs/` imports as `<module>_spec`.
5.  **Lint disable policy**: Broad-scoped disables are only allowed for these
    cases:
    -   Behavior files (`specs/**/*_behaviors.py`):
        `# pylint: disable=abstract-method` at the file level (test classes
        inherit abstract methods implemented in backend test files).
    -   `ModuleSpec` protocols: `# pylint: disable=invalid-name` and `# pylint:
        disable=missing-function-docstring` on or directly above the
        `ModuleSpec` class.
    -   JAX layer implementations (e.g., `jax/dense.py`): `# pylint:
        disable=abstract-method,abstract-class-instantiated` at the file level
        (Pylint cannot see through Flax's metaclass wrappers; compliance is
        guaranteed by Pyrefly and runtime tests).
6.  **Intermediate abstract base classes**: For intermediate partially abstract
    classes (`Stateless`, `StatelessEmitting`, `SequenceLayerConfig`),
    explicitly add **`abc.ABC`** directly to the inheritance list (`class
    Stateless(..., abc.ABC):`). Do **not** use `# pytype:
    disable=ignored-abstractmethod` or `# pylint: disable=abstract-method`
    comments; PyType natively recognizes `abc.ABC` as intentional partial
    abstraction.
7.  **Module deletion hygiene**: When deleting or renaming a module, verify all
    `__init__.py` aliases, `__all__` exports, and BUILD target specifications
    are cleanly updated.

--------------------------------------------------------------------------------

## Validation

**Formatting, linting, static analysis**: Scope to the files you modified only.

1.  **Format**: `pyink <file>`, `isort <file>`.
2.  **Lint**: `pylint <file>` — fix all warnings. Do not claim "false positive"
    without demonstrating it.
3.  **Static analysis**: `pyrefly check <file>`.

> [!IMPORTANT] Do not fix pre-existing errors in files you did not modify.

**Tests**: Run `pytest` (`pip install -e '.[dev,mlx]'`). As a rule of thumb
while iterating (run the full test suite before sending a PR):

What you changed          | Test scope
------------------------- | --------------------------------------------
Type annotations only     | Static analysis
`<backend>/**/*.py` only  | That backend's test files
`specs/_src/*.py`         | Static analysis; backend test files if
                          | abstract methods or signatures changed
`specs/**/*_behaviors.py` | **All** backend test files that inherit them
`converters/*.py`         | `converters/*_test.py`
