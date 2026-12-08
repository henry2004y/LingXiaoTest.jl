using Test
using GPUArraysCore: GPUArraysCore
using LingXiaoTest
using Batsrus
using LingXiaoBase
using PlasmaBO
using PlasmaPopulations
using SHA: sha256

@testset "LingXiaoTest.jl" begin
    LingXiaoTest.run_hygiene_checks(
        LingXiaoTest;
        ambiguities = false,
        check_explicit_imports = true,
        skip_implicit = (Base, Core),
    )

    @testset "PlasmaBO v0.3 dispersion helpers" begin
        n = 1.0e7
        B0 = [0.0, 0.0, 1.0e-8]
        vA = 1.0e-8 / sqrt(PlasmaPopulations.MU0_SI * n * PlasmaPopulations.MP_SI)
        TeV(t) = t * PlasmaPopulations.MP_SI * vA^2 / PlasmaPopulations.E_SI
        _, di = LingXiaoTest.maxwellian_em_dispersion(0.0, 1.0e-5; n = n, B0 = B0)
        kpara = (2 * pi / 10.5) / di
        prob, _ = LingXiaoTest.maxwellian_em_dispersion(
            0.0, kpara;
            n = n, B0 = B0,
            Ti_para_eV = TeV(0.5), Ti_perp_eV = TeV(1.5), Te_eV = TeV(0.01),
        )
        res = LingXiaoTest.bohh_growth_rate(prob)
        oci = PlasmaPopulations.gyrofrequency(Proton, 1.0e-8)
        @test isapprox(abs(res.omega_real) / oci, 0.58057; atol = 0.01)
        @test isapprox(res.gamma / oci, 0.16215; atol = 0.01)

        prob_pbk = LingXiaoTest.product_bikappa_dispersion(0.0, kpara; B0 = B0)
        res_pbk = LingXiaoTest.bopbk_growth_rate(prob_pbk; N = 8)
        @test isfinite(res_pbk.omega_real)
        @test isfinite(res_pbk.gamma)
    end

    @testset "verify_batsrus_out" begin
        mktempdir() do dir
            path = joinpath(dir, "sample.out")
            open(path, "w") do io
                println(io, "test header")
                println(io, "       0   0.000000E+00       2       1       2")
                println(io, "       4       1")
                println(io, "0.0")
                println(io, "x y rho p gamma")
                for i in 1:4
                    row = join((lpad(string(round(v; digits = 4)), 18) for v in (Float64(i), 0.0, 1.0 + i, 0.5)), "")
                    println(io, row)
                end
            end
            bd = LingXiaoTest.verify_batsrus_out(
                path;
                expected_ndim = 2,
                expected_it = 0,
                expected_time = 0.0,
                expected_wnames = ["rho", "p"],
                expected_dims = (4, 1),
            )
            @test bd.head.nw == 2
        end
    end

    @testset "API doc coverage & figure hashes" begin
        cov = LingXiaoTest.verify_api_coverage(
            LingXiaoTest,
            joinpath(@__DIR__, "..", "docs", "src"),
        )
        @test isempty(cov.missing_docstrings)

        mktempdir() do dir
            f = joinpath(dir, "sample.jl")
            write(f, "x = 1 + 1\n")
            digest = bytes2hex(sha256(read(f)))
            toml_path = joinpath(dir, "figures.toml")
            write(toml_path, "[hashes]\n\"sample.jl\" = \"$digest\"\n")
            @test verify_figure_hashes(toml_path, dir) == 1
        end
    end

    @testset "run_grouped_tests" begin
        mktempdir() do dir
            write(joinpath(dir, "t_alpha.jl"), "@test 1 + 1 == 2\n")
            write(joinpath(dir, "t_beta.jl"), "@test 2 * 3 == 6\n")
            groups = [
                "Group A" => ["t_alpha.jl"],
                "Group B" => ["t_beta.jl"],
            ]
            withenv("JULIA_TEST_WORKERS" => "1") do
                run_grouped_tests(dir, groups; args = String[])
                run_grouped_tests(dir, groups; args = ["alpha"])
            end
            withenv("JULIA_TEST_WORKERS" => "2") do
                run_grouped_tests(dir, groups; args = String[])
            end
        end
    end

    @testset "M3A: verification helpers" begin
        hs = [0.5, 0.25, 0.125, 0.0625]
        errs2 = 0.2 .* hs .^ 2
        @test mms_convergence_rate(hs, errs2) ≈ 2.0 atol = 1.0e-12
        res = verify_convergence_order(hs, errs2; expected_order = 2.0, atol = 1.0e-6)
        @test res.passed && res.rate ≈ 2.0 && res.expected_order == 2.0
        res_fail = verify_convergence_order(hs, errs2; expected_order = 5.0, atol = 0.25)
        @test !res_fail.passed
        @test_throws DimensionMismatch mms_convergence_rate([0.5, 0.25], [1.0])
        @test_throws ArgumentError mms_convergence_rate([0.5], [1.0])
        @test_throws ArgumentError mms_convergence_rate([0.5, 0.5], [1.0, 0.25])

        c_ok = check_conservation([10.0, 10.0 + 1.0e-6, 10.0 - 2.0e-6]; rtol = 1.0e-5)
        @test c_ok.passed && isapprox(c_ok.max_abs_drift, 2.0e-6; rtol = 1.0e-8)
        c_zero = check_conservation([0.0, 1.0e-14, -1.0e-14]; atol = 1.0e-12)
        @test c_zero.passed && c_zero.max_rel_drift == 0.0
        c_bad = check_conservation([1.0, 1.1]; rtol = 1.0e-3, atol = 1.0e-12)
        @test !c_bad.passed

        @noinline _sum_tuple(x, y) = x + y
        @test_zero_alloc _sum_tuple(1.5, 2.5)
    end

    @testset "Phase 0: GPU verification helpers" begin
        a64 = [1.0, 2.0, 3.0]
        b64 = [1.0, 2.0 + 1.0e-13, 3.0 - 1.0e-13]
        res64 = verify_ka_cpu_parity(a64, b64)
        @test res64.passed && res64.max_abs_err <= 2.0e-13

        a32 = Float32[1.0, 2.0]
        b32 = Float32[1.0, 2.0 + 1.0f-6]
        res32 = verify_ka_cpu_parity(a32, b32)
        @test res32.passed && res32.max_abs_err <= 2.0e-6

        res_bad = verify_ka_cpu_parity([1.0, 2.0], [1.0, 2.1])
        @test !res_bad.passed

        @test_throws DimensionMismatch verify_ka_cpu_parity([1.0, 2.0], [1.0, 2.0, 3.0])

        nt_ok = verify_ka_cpu_parity((; x = a64, y = 2.0), (; x = b64, y = 2.0 + 1.0e-14))
        @test nt_ok.passed
        t_ok = verify_ka_cpu_parity((a64, 3.0f0), (b64, 3.0f0))
        @test t_ok.passed
        @test_throws ArgumentError verify_ka_cpu_parity((; a = 1.0), (; b = 1.0))

        GPUArraysCore.allowscalar() do
            @test GPUArraysCore.assertscalar("outer_allowed") === nothing
            res_inner = verify_allowscalar_free() do
                @test_throws ErrorException GPUArraysCore.assertscalar("inner_disallowed")
                return 42
            end
            @test res_inner == 42
            @test GPUArraysCore.assertscalar("restored_allowed") === nothing
        end

        alloc_ok = check_alloc_regression(0, 0)
        @test alloc_ok.passed && alloc_ok.delta_bytes == 0
        alloc_tol = check_alloc_regression(64, 0; max_extra_bytes = 64)
        @test alloc_tol.passed && alloc_tol.delta_bytes == 64
        alloc_fail = check_alloc_regression(128, 0)
        @test !alloc_fail.passed && alloc_fail.delta_bytes == 128
        @test_throws ArgumentError check_alloc_regression(0, 0; max_extra_bytes = -1)
    end

    include("test_benchmarks.jl")
end
