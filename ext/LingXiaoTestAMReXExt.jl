module LingXiaoTestAMReXExt

using AMReX: AMReX
using LingXiaoTest: LingXiaoTest

_amrex_mpi_isroot() = AMReX.parallel_ioprocessor()

end # module LingXiaoTestAMReXExt
