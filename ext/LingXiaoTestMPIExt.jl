module LingXiaoTestMPIExt

using MPI: MPI
using LingXiaoTest: LingXiaoTest

function _run_mpi_test(
        script::AbstractString;
        ranks::Integer = 2,
        project::AbstractString = Base.active_project(),
        env::Dict{String, String} = Dict{String, String}(),
    )
    isfile(script) || throw(ArgumentError("MPI test script not found: $script"))
    cmd = MPI.mpiexec() do exe
        addenv(
            `$exe -n $ranks $(Base.julia_cmd()) --project=$project $script`,
            env...,
        )
    end
    run(cmd)
    return nothing
end

end # module LingXiaoTestMPIExt
