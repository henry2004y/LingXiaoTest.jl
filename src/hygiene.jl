"""
    run_hygiene_checks(
        mod::Module;
        ambiguities::Bool = false,
        piracies::Bool = true,
        stale_deps::Bool = true,
        check_extras::Bool = false,
        check_weakdeps::Bool = true,
        check_explicit_imports::Bool = true,
        skip_implicit::Tuple = (Base, Core),
        ignore_stale::Tuple = (),
        aqua_kwargs...,
    )

Run standardized `Aqua.test_all` and `ExplicitImports` hygiene checks on module `mod`.
"""
function run_hygiene_checks(
        mod::Module;
        ambiguities::Bool = false,
        piracies::Bool = true,
        stale_deps::Bool = true,
        check_extras::Bool = false,
        check_weakdeps::Bool = true,
        check_explicit_imports::Bool = true,
        skip_implicit::Tuple = (Base, Core),
        ignore_stale::Tuple = (),
        aqua_kwargs...,
    )
    @testset "Aqua.jl ($(nameof(mod)))" begin
        Aqua.test_all(
            mod;
            ambiguities = ambiguities,
            piracies = piracies,
            stale_deps = stale_deps,
            deps_compat = (check_extras = check_extras, check_weakdeps = check_weakdeps),
            aqua_kwargs...,
        )
    end
    if check_explicit_imports
        @testset "ExplicitImports.jl ($(nameof(mod)))" begin
            @test ExplicitImports.check_no_implicit_imports(mod; skip = skip_implicit) === nothing
            if isempty(ignore_stale)
                @test ExplicitImports.check_no_stale_explicit_imports(mod) === nothing
            else
                @test ExplicitImports.check_no_stale_explicit_imports(
                    mod; ignore = ignore_stale
                ) === nothing
            end
        end
    end
    return nothing
end

"""
    run_advisory_jet(mod::Module; kwargs...)

Run `JET.report_package` on `mod` when `JET` is loaded (via `LingXiaoTestJETExt`).
Returns the `JET` report object, printing any findings without failing by default unless
`strict = true`.
"""
function run_advisory_jet(mod::Module; kwargs...)
    ext = Base.get_extension(@__MODULE__, :LingXiaoTestJETExt)
    if ext === nothing
        error("JET must be loaded (`using JET`) before calling `run_advisory_jet`.")
    end
    return ext._run_advisory_jet(mod; kwargs...)
end

"""
    run_doctests(mod::Module; manual::Bool = false, kwargs...)

Run `Documenter.doctest(mod)` when `Documenter` is loaded (via `LingXiaoTestDocumenterExt`).
"""
function run_doctests(mod::Module; kwargs...)
    ext = Base.get_extension(@__MODULE__, :LingXiaoTestDocumenterExt)
    if ext === nothing
        error("Documenter must be loaded (`using Documenter`) before calling `run_doctests`.")
    end
    return ext._run_doctests(mod; kwargs...)
end

"""
    run_mpi_test(script::AbstractString; ranks::Integer = 2, project::AbstractString = Base.active_project(), env::Dict{String,String} = Dict{String,String}())

Execute an MPI Julia test script using `MPI.mpiexec()` via `LingXiaoTestMPIExt`.
"""
function run_mpi_test(
        script::AbstractString;
        ranks::Integer = 2,
        project::AbstractString = Base.active_project(),
        env::Dict{String, String} = Dict{String, String}(),
    )
    ext = Base.get_extension(@__MODULE__, :LingXiaoTestMPIExt)
    if ext === nothing
        error("MPI must be loaded (`using MPI`) before calling `run_mpi_test`.")
    end
    return ext._run_mpi_test(script; ranks = ranks, project = project, env = env)
end

"""
    verify_api_coverage(mod::Module, docs_dir::AbstractString; ignore::AbstractSet{Symbol} = Set{Symbol}())

Verify that every exported symbol of `mod` (excluding `ignore` and `nameof(mod)`) has a
non-missing docstring and appears in at least one `.md` file under `docs_dir`.
Returns a named tuple `(missing_docstrings, undocumented_in_docs)`.
"""
function verify_api_coverage(
        mod::Module, docs_dir::AbstractString;
        ignore::AbstractSet{Symbol} = Set{Symbol}(),
    )
    md_files = String[]
    if isdir(docs_dir)
        for (root, _, files) in walkdir(docs_dir)
            for f in files
                endswith(f, ".md") && push!(md_files, joinpath(root, f))
            end
        end
    end
    docs_meta = Base.Docs.meta(mod)
    docs_text = join((read(f, String) for f in md_files), "\n")
    exported = filter(s -> s !== nameof(mod) && !(s in ignore), names(mod))
    missing_docstrings = Symbol[]
    undocumented_in_docs = Symbol[]
    for sym in exported
        if !haskey(docs_meta, Base.Docs.Binding(mod, sym))
            push!(missing_docstrings, sym)
        end
        if !occursin(String(sym), docs_text)
            push!(undocumented_in_docs, sym)
        end
    end
    return (; missing_docstrings, undocumented_in_docs)
end

"""
    verify_figure_hashes(figures_toml::AbstractString, root_dir::AbstractString)

Verify SHA-256 checksums recorded under `figures_toml` (either top-level `path => hex` or a
`[hashes]` / `[files]` table mapping relative file paths to hex digests) against files under
`root_dir`. Throws an assertion failure if any tracked file is missing or modified.
"""
function verify_figure_hashes(figures_toml::AbstractString, root_dir::AbstractString)
    data = TOML.parsefile(figures_toml)
    entries = if haskey(data, "hashes") && data["hashes"] isa AbstractDict
        data["hashes"]
    elseif haskey(data, "files") && data["files"] isa AbstractDict
        data["files"]
    else
        data
    end
    checked = 0
    for (relpath, expected) in entries
        expected isa AbstractString || continue
        fullpath = joinpath(root_dir, String(relpath))
        @test isfile(fullpath)
        actual = open(fullpath, "r") do io
            bytes2hex(sha256(io))
        end
        @test lowercase(actual) == lowercase(String(expected))
        checked += 1
    end
    return checked
end

"""
    amrex_mpi_isroot() -> Bool

Return `true` on the AMReX I/O processor rank when the `AMReX` package extension is loaded.
"""
function amrex_mpi_isroot()
    ext = Base.get_extension(@__MODULE__, :LingXiaoTestAMReXExt)
    if ext === nothing
        error("AMReX must be loaded (`using AMReX`) before calling `amrex_mpi_isroot`.")
    end
    return ext._amrex_mpi_isroot()
end

"""
    run_amrex_mpi_test(script::AbstractString; ranks::Integer = 2, project::AbstractString = Base.active_project(), env::Dict{String, String} = Dict{String, String}())

Execute an AMReX-cluster MPI test script via `AMReX_jll.MPICH_jll` `mpiexec`, stripping
`LD_LIBRARY_PATH` and clamping `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` to `1`.
"""
function run_amrex_mpi_test(
        script::AbstractString;
        ranks::Integer = 2,
        project::AbstractString = Base.active_project(),
        env::Dict{String, String} = Dict{String, String}(),
    )
    ext = Base.get_extension(@__MODULE__, :LingXiaoTestAMReXExt)
    if ext === nothing
        error("AMReX must be loaded (`using AMReX`) before calling `run_amrex_mpi_test`.")
    end
    return ext._run_amrex_mpi_test(script; ranks = ranks, project = project, env = env)
end

"""
    verify_simulation_interface(sim::LingXiaoBase.AbstractPlasmaSimulation)

Assert that `sim` implements the core `LingXiaoBase` getters (`simulation_time`,
`simulation_step`, `grid`, `units`).
"""
function verify_simulation_interface(sim::LingXiaoBase.AbstractPlasmaSimulation)
    @test isfinite(LingXiaoBase.simulation_time(sim))
    @test LingXiaoBase.simulation_step(sim) >= 0
    @test LingXiaoBase.grid(sim) !== nothing
    @test LingXiaoBase.units(sim) !== nothing
    return nothing
end
