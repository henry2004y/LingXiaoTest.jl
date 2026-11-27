using Test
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
end
