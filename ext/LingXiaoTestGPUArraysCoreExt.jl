module LingXiaoTestGPUArraysCoreExt

using GPUArraysCore: GPUArraysCore
using LingXiaoTest: LingXiaoTest

function _verify_allowscalar_free(f)
    return task_local_storage(f, :ScalarIndexing, GPUArraysCore.ScalarDisallowed)
end

end # module LingXiaoTestGPUArraysCoreExt
