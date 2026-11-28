See [README.md](./README.md) for the overview of `LingXiaoTest.jl` (shared test-only hygiene, `PlasmaBO`/`PlasmaPopulations` dispersion reference, `Batsrus` `.out` verification, doc/figure-hash, and grouped-test runner utilities).

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; checked by [`.github/workflows/CI.yml`](./.github/workflows/CI.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and use explicit imports (`using Pkg: sym`) in `src/` (`ExplicitImports.jl` is enforced in [test/runtests.jl](./test/runtests.jl)).
- Document every exported symbol (checked by `verify_api_coverage` in [test/runtests.jl](./test/runtests.jl)); add internal comments or docstrings only when behavior is not obvious from names and types.
- Keep `run_hygiene_checks` ([src/hygiene.jl](./src/hygiene.jl)) and `run_grouped_tests` ([src/parallel_runner.jl](./src/parallel_runner.jl)) backwards-compatible across all downstream LingXiaoPlasma test suites.
- Commit titles follow `<type>: brief summary` (e.g., `feat:`, `fix:`, `docs:`, `chore:`) with a brief prose body when needed; link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (minimum supported Julia version is `1.11`).
- `LingXiaoTest` is a test-only package (consumed via `[extras]`/`[targets]` in solver repos, never `[deps]`). Keep optional heavy integrations (`AMReX`, `Documenter`, `JET`, `MPI`) in `[weakdeps]` + `ext/`.

# Testing
- Full test suite (`Aqua.jl`, `ExplicitImports.jl`, `PlasmaBO`/`PlasmaPopulations` dispersion helpers, `verify_batsrus_out`, API docstring coverage, figure-hash verification, and `run_grouped_tests`): `julia --project=. -e 'using Pkg; Pkg.test()'`
