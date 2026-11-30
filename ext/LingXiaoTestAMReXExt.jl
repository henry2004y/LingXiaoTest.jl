module LingXiaoTestAMReXExt

using AMReX: AMReX
using LingXiaoTest: LingXiaoTest

_amrex_mpi_isroot() = AMReX.parallel_ioprocessor()

function _run_amrex_mpi_test(
        script::AbstractString;
        ranks::Integer = 2,
        project::AbstractString = Base.active_project(),
        env::Dict{String, String} = Dict{String, String}(),
    )
    isfile(script) || throw(ArgumentError("AMReX MPI test script not found: $script"))
    mpiexec = joinpath(AMReX.AMReX_jll.MPICH_jll.artifact_dir, "bin", "mpiexec")
    isfile(mpiexec) || error("MPICH_jll mpiexec not found at $mpiexec")
    env_map = Dict{String, String}(k => v for (k, v) in ENV)
    delete!(env_map, "LD_LIBRARY_PATH")
    env_map["OMP_NUM_THREADS"] = get(env_map, "OMP_NUM_THREADS", "1")
    env_map["OPENBLAS_NUM_THREADS"] = get(env_map, "OPENBLAS_NUM_THREADS", "1")
    for (k, v) in env
        env_map[k] = v
    end
    cmd = setenv(
        `$mpiexec -n $ranks $(Base.julia_cmd()) --startup-file=no --project=$project $script`,
        env_map,
    )
    run(cmd)
    return nothing
end

end # module LingXiaoTestAMReXExt
