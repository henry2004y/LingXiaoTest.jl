function _match_group(
        gname::AbstractString,
        gfiles::AbstractVector{<:AbstractString},
        filters::AbstractVector{<:AbstractString}
    )
    isempty(filters) && return collect(String, gfiles)
    lgroup = lowercase(gname)
    for f in filters
        occursin(lowercase(f), lgroup) && return collect(String, gfiles)
    end
    return String[
        file for file in gfiles if any(f -> occursin(lowercase(f), lowercase(file)), filters)
    ]
end

function _filter_groups(
        groups::AbstractVector{<:Pair{<:AbstractString, <:AbstractVector{<:AbstractString}}},
        filters::AbstractVector{<:AbstractString}
    )
    active = Pair{String, Vector{String}}[]
    for (gname, gfiles) in groups
        matched = _match_group(gname, gfiles, filters)
        isempty(matched) || push!(active, String(gname) => matched)
    end
    return active
end

function _worker_count(n_groups::Int, max_workers::Int)
    raw = get(ENV, "JULIA_TEST_WORKERS", "")
    if !isempty(strip(raw))
        n = parse(Int, strip(raw))
        n >= 1 || throw(ArgumentError("JULIA_TEST_WORKERS must be >= 1, got $n"))
        return min(n_groups, n)
    end
    hw = max(1, fld(Sys.CPU_THREADS, 2))
    return min(n_groups, max_workers, hw)
end

function _run_serial_groups(
        test_dir::AbstractString,
        active::Vector{Pair{String, Vector{String}}},
        preload::AbstractVector{<:AbstractString}
    )
    for pfile in preload
        Base.include(Main, joinpath(test_dir, pfile))
    end
    for (gname, gfiles) in active
        @testset "$gname" begin
            for f in gfiles
                t0 = time()
                @testset "$f" begin
                    Base.include(Main, joinpath(test_dir, f))
                end
                println(
                    "  [", gname, "] ", rpad(f, 36),
                    round(time() - t0; digits = 2), "s"
                )
                flush(stdout)
            end
        end
    end
    return nothing
end

function _worker_script(
        test_dir::AbstractString,
        gname::AbstractString,
        gfiles::Vector{String},
        preload::AbstractVector{<:AbstractString},
        pkg_name::AbstractString
    )
    io = IOBuffer()
    println(io, "using Test")
    isempty(pkg_name) || println(io, "using ", pkg_name)
    for pfile in preload
        println(io, "Base.include(Main, ", repr(joinpath(test_dir, pfile)), ")")
    end
    println(io, "@testset ", repr(gname), " begin")
    for f in gfiles
        fpath = joinpath(test_dir, f)
        println(io, "    let t0 = time()")
        println(io, "        @testset ", repr(f), " begin")
        println(io, "            Base.include(Main, ", repr(fpath), ")")
        println(io, "        end")
        println(
            io, "        println(\"  [\", ", repr(gname), ", \"] \", rpad(", repr(f),
            ", 36), round(time() - t0; digits = 2), \"s\")"
        )
        println(io, "        flush(stdout)")
        println(io, "    end")
    end
    println(io, "end")
    return String(take!(io))
end

"""
    run_grouped_tests(test_dir, groups; pkg_name="", preload=String[], args=ARGS, max_workers=4)

Execute `groups` (each a `name => [files...]` pair relative to `test_dir`) using an
affinity-grouped parallel worker pool when multiple groups match and multiple CPU threads
are available, or in-process serially when `JULIA_TEST_WORKERS=1` or only one group runs.

Uses `Base.julia_cmd()` with the active project so `--code-coverage`, `--depwarn`, and
check-bounds flags propagate cleanly to worker subprocesses.
"""
function run_grouped_tests(
        test_dir::AbstractString,
        groups::AbstractVector{<:Pair{<:AbstractString, <:AbstractVector{<:AbstractString}}};
        pkg_name::AbstractString = "",
        preload::AbstractVector{<:AbstractString} = String[],
        args::AbstractVector{<:AbstractString} = ARGS,
        max_workers::Int = 4,
    )
    active = _filter_groups(groups, args)
    if isempty(active)
        @warn "No test groups matched filter arguments" args = args
        @test true
        return nothing
    end

    n_workers = _worker_count(length(active), max_workers)
    if n_workers <= 1 || length(active) <= 1
        t_start = time()
        _run_serial_groups(test_dir, active, preload)
        println("Total suite wall-clock (serial): ", round(time() - t_start; digits = 2), "s")
        return nothing
    end

    threads_per_worker = max(1, min(2, fld(Sys.CPU_THREADS, n_workers)))
    proj = Base.active_project()
    jcmd = Base.julia_cmd()
    t_suite = time()

    println(
        "Running ", length(active), " test groups across ", n_workers,
        " workers (", threads_per_worker, " thread(s)/worker)..."
    )
    flush(stdout)

    results = asyncmap(active; ntasks = n_workers) do (gname, gfiles)
        script = _worker_script(test_dir, gname, gfiles, preload, pkg_name)
        env_map = Dict{String, String}(
            k => v for (k, v) in ENV
        )
        env_map["JULIA_NUM_THREADS"] = string(threads_per_worker)
        env_map["OMP_NUM_THREADS"] = get(env_map, "OMP_NUM_THREADS", "1")
        env_map["OPENBLAS_NUM_THREADS"] = get(env_map, "OPENBLAS_NUM_THREADS", "1")
        env_map["GKSwstype"] = get(env_map, "GKSwstype", "100")
        cmd = setenv(`$jcmd --project=$proj -e $script`, env_map)
        buf = IOBuffer()
        t0 = time()
        ok = success(pipeline(cmd; stdout = buf, stderr = buf))
        dt = time() - t0
        output = String(take!(buf))
        return (gname = gname, ok = ok, dt = dt, output = output, nfiles = length(gfiles))
    end

    total_dt = time() - t_suite
    all_ok = true
    println("\n=== Parallel Test Group Results (wall-clock: ", round(total_dt; digits = 2), "s) ===")
    for r in results
        status = r.ok ? "PASS" : "FAIL"
        println("[", status, "] ", r.gname, " (", r.nfiles, " files, ", round(r.dt; digits = 2), "s)")
        print(r.output)
        endswith(r.output, '\n') || println()
        all_ok &= r.ok
    end
    @testset "Parallel Test Groups" begin
        for r in results
            @testset "$(r.gname)" begin
                @test r.ok
            end
        end
    end
    all_ok || error("One or more parallel test groups failed.")
    return nothing
end

