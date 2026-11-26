module LingXiaoTestDocumenterExt

using Documenter: Documenter
using LingXiaoTest: LingXiaoTest

function _run_doctests(mod::Module; manual::Bool = false, kwargs...)
    return Documenter.doctest(mod; manual = manual, kwargs...)
end

end # module LingXiaoTestDocumenterExt
