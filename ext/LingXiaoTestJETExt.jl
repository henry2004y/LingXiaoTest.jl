module LingXiaoTestJETExt

using JET: JET
using LingXiaoTest: LingXiaoTest

function _run_advisory_jet(
        mod::Module;
        strict::Bool = false,
        kwargs...,
    )
    rep = JET.report_package(mod; kwargs...)
    reports = JET.get_reports(rep)
    nreports = length(reports)
    if nreports > 0
        println(stdout, rep)
    end
    if strict && nreports > 0
        error("JET reported $nreports issues in $(nameof(mod)).")
    end
    return rep
end

end # module LingXiaoTestJETExt
