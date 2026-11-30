"""
    LingXiaoTest

Shared test-only utilities across LingXiaoPlasma packages: Aqua/ExplicitImports hygiene,
advisory JET static analysis, `PlasmaBO`/`PlasmaPopulations` dispersion references,
`Batsrus` `.out` verification, Documenter/figure-hash checks, and MPI subprocess test runners.
"""
module LingXiaoTest

using Aqua: Aqua
using Batsrus: Batsrus
using ExplicitImports: ExplicitImports
using LingXiaoBase: LingXiaoBase
using PlasmaBO: PlasmaBO, BOHH, BOPBK, DispersionProblem, Wavevector, solve
using PlasmaPopulations: PlasmaPopulations, BiMaxwellian, Electron, Plasma, Population,
    ProductBiKappa, Proton
using SHA: sha256
using TOML: TOML
using Test: @test, @testset

include("hygiene.jl")
include("dispersion.jl")
include("batsrus_verify.jl")
include("parallel_runner.jl")
include("verification.jl")
include("gpu_helpers.jl")

export run_hygiene_checks
export run_advisory_jet
export verify_api_coverage, verify_figure_hashes, verify_simulation_interface, run_doctests
export run_mpi_test, run_amrex_mpi_test, amrex_mpi_isroot
export bohh_growth_rate, bopbk_growth_rate
export maxwellian_em_dispersion, product_bikappa_dispersion
export verify_batsrus_out
export run_grouped_tests
export mms_convergence_rate, verify_convergence_order, check_conservation, @test_zero_alloc
export verify_ka_cpu_parity, verify_allowscalar_free, check_alloc_regression

end # module LingXiaoTest
