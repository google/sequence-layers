# SequenceLayers Coding Guide: Specifications & Conventions

This guide outlines the coding standards, structural conventions, and toolchain
rules for developing `SequenceLayers`. These guidelines ensure consistent layer
design, strict typing, and cross-backend compatibility (JAX, MLX, TF) across the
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
    methods, and arguments. Codify the shared interface in `specs/*.py`. Both
    backends should inherit from the spec class (in appropriate MRO order; see
    rule 4), provided it does not break JAX backward compatibility.
2.  **Test Unification**: JAX and MLX implementations exist but don't share
    tests. Given the unified interface in `specs/*.py`, refactor shared test
    logic into `specs/*_behaviors.py`. *Prefer JAX tests as the basis when they
    cover equivalent features.*
3.  **Full Port / Feature Porting**: A JAX-only layer needs an MLX port. **Start
    by abstracting the tests** (TDD): codify the interface in `specs/*.py` and
    tests in `specs/*_behaviors.py` (preferring JAX tests as basis), then create
    or update `mlx/*(_test).py`.
4.  **Backend-specific supersets**: When a backend implements extra features
    beyond the shared spec, common functionality goes in `specs/*_behaviors.py`,
    while backend-specific extensions stay in `<backend>/*_test.py`. Consider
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

    `specs/test_utils.py` may contain concrete code of these kinds:

    -   Module-level utilities in `ModuleSpec` that `<backend>/test_utils.py`
        exposes as thin wrappers (re-declaring the signature, defaults, and
        docstring, and delegating the body to `spec.<fn>(...)`), e.g.
        `standard_dtype_configs`, `zip_longest`, `named_product`.
    -   `_`-prefixed helpers for `<backend>/test_utils.py`, omitted from
        `ModuleSpec`, e.g. `_random_sequence_arrays`. Backends call them with a
        `protected-access` pylint disable.
    -   Helpers on `SequenceLayerTest` that only `specs/*_behaviors.py` call,
        e.g. `assertConfigDefaults`.

    Trivial pass-throughs, e.g. a `make_layer` that only calls `config.make()`,
    don't qualify; call the backend directly.
2.  **Generics and specialization**: Spec classes (layers and Configs) are
    generic (e.g., over `DTypeT`, `SequenceT`). Backends specialize with
    concrete types.
3.  **Rigid signatures / LSP**: Match spec parameter names and signatures
    exactly. No `**kwargs`. Include all protocol parameters (e.g., `training:
    bool`) even if unused by a particular backend — this maintains Liskov
    Substitution Principle compliance.
4.  **MRO**: The abstract spec class should be the last one inherited. Example:
    `class StatelessEmitting(Emitting, spec.StatelessEmitting)`
5.  **Circular import prevention**: When submodules import root-level aliases
    from `__init__.py`, ensure all root-level alias imports are placed at the
    **top** of `__init__.py`, before importing any submodule classes.
6.  **Decoupled instantiation**: Use `Layer.from_config(config)` factory methods
    on the framework-specific class, not `Config.make(backend=...)`. Spec
    configs remain abstract. Every concrete `Config` is declared as a
    `@dataclasses.dataclass(frozen=True)` (`copy` relies on it; enforced by
    `ModuleSpecTest.test_configs_are_frozen_dataclasses`).
7.  **Deferred initialization for stateless backends**: Backends without eager
    parameter allocation (e.g., MLX) should use lazy submodule creation within
    `_ensure_initialized` rather than maintaining a separate wrapper class. The
    public class accepts a `Config` and lazily creates its internal submodules
    on the first call to `layer()`.
8.  **Config specs nested**: In `specs/` files, `Config` classes are nested
    within the layer classes they configure, paralleling the structure in
    backend implementations.
9.  **Config field completeness**: Config fields that are semantically identical
    across backends must be declared in the spec Config. Use the broadest common
    type (e.g., `int` if both JAX and MLX use `int`). Fields that are
    backend-specific (e.g., `kernel_sharding`, `rng_collection`) stay only in
    the backend Config.
10. **Field name compatibility**: Spec field names must match the existing JAX
    field name for backward compatibility. If a rename is justified, document
    the reason in the spec docstring and provide a backward-compatible alias in
    JAX.
11. **Inline per-field comments (no `Attributes:` blocks)**: Document fields on
    dataclasses, `Config` classes, and `PyTreeNode` / struct classes using
    detailed inline `#` comments placed directly above each field (as in
    `Dense.Config`), rather than listing fields in an `Attributes:` section of
    the class docstring.
12. **Spell out `config` (never `cfg`)**: Always spell out `config` in
    identifier and parameter names (e.g., `config`, `router_config`,
    `expert_config`) rather than abbreviating as `cfg`.

### Testing

1.  **Behavior tests via inheritance**: `specs/*_behaviors.py` defines
    backend-agnostic test cases. `<backend>/*_test.py` inherits from these.
    -   No `abc.ABC` in behavior test classes (they won't be discovered by
        pytest since files are named `*_behaviors.py`, not `*_test.py`).
    -   No cross-importing between behavior files. Prefer duplicating small
        helpers or using shared bases in non-behavior modules.
    -   Inherit from `test_utils.SequenceLayerTest` (or similar shared base). In
        `<backend>/*_test.py`, subclass `test_utils.SequenceLayerTest` first
        (MRO convention).
2.  **Backend-native syntax in tests**: In `<backend>/*_test.py`, use
    backend-specific types (`jnp`, `sl.Sequence`, etc.). Import the backend as
    `sl` (e.g., `import sequence_layers.mlx as sl`).
3.  **Avoid `super()` in diamond test hierarchies**: When dealing with diamond
    inheritance (test base + backend-specific mock), `super()` calls can be
    brittle. Use explicit class delegation (e.g.,
    `backend_sl.types.Stateless.step(self, ...)`).
4.  **Capture `self.sl` before nested classes**: Capture `backend_sl = self.sl`
    in the outer method before defining a local mock class (like `DummyLayer`)
    to avoid scoping issues with static analysis tools.
5.  **Reach backend ops via `self.xp` and `self.nn`**: Shared behavior tests
    (`specs/*_behaviors.py`) must not import backend libraries directly.
    -   Use `self.xp` for array/dtype ops and `self.nn` for activations. Each
        backend's `SequenceLayerTest` wires these to the normalized
        `<backend>.backend.xp` / `.nn` wrappers (rather than raw `jnp`, `mx`,
        `flax.linen`, or `mlx.nn`, whose APIs differ, e.g. `swish` vs. `silu`).
        If a test needs an op or dtype the `specs/backend.py` protocol lacks,
        add it to the protocol and both wrappers.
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
7.  **`test_utils.main()` entry point**: `<backend>/*_test.py` files end with
    `if __name__ == '__main__': test_utils.main()`, not `absltest.main()`, so
    every backend test runs through the backend's own test setup.

### ModuleSpec

1.  **Collocation**: Define `ModuleSpec` protocols in the specific spec module
    they describe (e.g., `specs/simple.py`, `specs/types.py`), not in
    `specs/__init__.py`.
2.  **`__all__` from `ModuleSpec.__dict__`**: Files defining `ModuleSpec` should
    derive `__all__` dynamically to keep exports aligned with the protocol.
3.  **Protocol alignment**: Keep protocols aligned with usage in shared tests.
    When exposing new modules or utilities via backend implementations, update
    the relevant `ModuleSpec`.
4.  **Completeness**: Every public spec class or function in a `specs/` module
    must have an entry in `ModuleSpec`, except shared test bases in
    `specs/test_utils.py` that only `specs/*_behaviors.py` subclass (e.g.,
    `ModuleSpecTest`). Helpers meant only to assist downstream backend
    implementations must be `_`-prefixed so they are unambiguously excluded from
    `ModuleSpec` and `__all__`. Group each kind under its own section banner. A
    missing entry for any other public symbol is a bug.
5.  **Top-level entries track completed ports**: `specs.ModuleSpec` lists only
    submodules that have a spec and an implementation in every backend. The CL
    that ports a module (adding its spec and its last missing backend
    implementation) also adds the module's entry.

--------------------------------------------------------------------------------

## Toolchain Rules 🔧

*Apply to files checked with pyrefly (currently `specs/` and new files).*

1.  **PEP 695 syntax**: Use `class Foo[T]:` instead of `TypeVar` +
    `Generic[...]`. Legacy files may use the older syntax.
2.  **Pyrefly priority**: Pyrefly over Pylint for structural correctness and
    type safety. Use `from typing import ...` (no `import typing`). Fix warnings
    up-front; never add `# type: ignore` without justification. If proposing
    disables, prefer disabling in Pylint over Pyrefly.
3.  **`@override` mandatory**: Implementations of abstract methods in backends
    must be decorated with `@override` (from `typing`).
4.  **Import naming**:
    -   Import other modules of the same backend package without an alias (e.g.,
        `from sequence_layers.jax import backend`). The only aliases are fixed
        conventions: `sl` for the backend package, `spec` / `<module>_spec` for
        `specs/` modules (below), and the usual third-party ones (`jnp`, `mx`,
        `nn`).
    -   In backend implementations (`jax/<module>.py`, `mlx/<module>.py`), if
        the imported specification defines the exact current file's protocol,
        always import as **`spec`** (e.g., `jax/dense.py` imports
        `specs/dense.py as spec`). Secondary specifications must be aliased
        using `<module>_spec` (e.g., `test_utils.py` imports `specs/types.py as
        types_spec`).
5.  **Lint disable policy**: Broad-scoped disables are only allowed for these
    cases:
    -   `specs/*_behaviors.py`: `# pylint: disable=abstract-method` and `#
        pyrefly: ignore-errors[bad-instantiation]` at the file level (test
        classes inherit abstract methods implemented in backend test files).
    -   `ModuleSpec` protocols: `# pylint: disable=invalid-name` and `# pylint:
        disable=missing-function-docstring` at the class level.
    -   JAX layer implementations (e.g., `jax/dense.py`): `# pylint:
        disable=abstract-method,abstract-class-instantiated` at the file level
        (Pylint cannot see through Flax's metaclass wrappers; compliance is
        guaranteed by Pyrefly and runtime tests).
6.  **Intermediate abstract base classes (ADR-010)**: For intermediate partially
    abstract classes (`Stateless`, `StatelessEmitting`, `SequenceLayerConfig`),
    explicitly add **`abc.ABC`** directly to the inheritance list (`class
    Stateless(..., abc.ABC):`). Do **not** use `# pytype:
    disable=ignored-abstractmethod` or `# pylint: disable=abstract-method`
    comments; PyType natively recognizes `abc.ABC` as intentional partial
    abstraction.
7.  **Module deletion hygiene**: When deleting or renaming a module, verify all
    `__init__.py` aliases, `__all__` exports, and BUILD target specifications
    are cleanly updated.
8.  **MLX simplicity parity**: Keep MLX implementations exactly as
    straightforward and declarative as their JAX counterparts without defensive
    duck-typing guards right in constructors (`from_array`, `make`). Handle
    cross-backend conversion cleanly inside `convert_config()`.

--------------------------------------------------------------------------------

## Validation

**Formatting, linting, static analysis**: Scope to the files you modified only.

1.  **Format**: `pyink <file>`, `isort <file>`.
2.  **Lint**: `pylint <file>` — fix all warnings. Do not claim "false positive"
    without demonstrating it.
3.  **Static analysis**: `pyrefly check <file>` — for pyrefly-checked files.

> [!IMPORTANT] Do not fix pre-existing errors in files you did not modify.

**Tests**: Scope depends on what you changed:

What you changed         | Test scope
------------------------ | ----------------------------------------------
`<backend>/*.py` only    | That backend's `*_test.py` files
`specs/*.py` (protocols) | Static analysis usually suffices. Run
                         | `<backend>/*_test.py` if you added or changed
                         | abstract methods/signatures.
`specs/*_behaviors.py`   | **All** inheriting `<backend>/*_test.py` files
