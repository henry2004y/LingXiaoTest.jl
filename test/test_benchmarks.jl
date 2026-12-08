@testset "Cross-Model Theory Evaluators & Tiered Contracts" begin
    @testset "Alfvén / Whistler Theory Across Tiers" begin
        alf = LingXiaoBase.CircularAlfvenSpec(; k_di = 0.1)
        @test alfven_whistler_theory(alf, LingXiaoBase.IdealMHDTier()).phase_speed ≈ 1.0
        @test alfven_whistler_theory(alf, LingXiaoBase.HallMHDTier()).omega_r ≈ 0.105125 rtol = 1.0e-3
        @test alfven_whistler_theory(alf, LingXiaoBase.HybridKineticTier()).phase_speed ≈ 1.0 atol = 0.1

        wh = LingXiaoBase.WhistlerWaveSpec(; k_di = 1.0, handedness = 1)
        th_ideal = alfven_whistler_theory(wh, LingXiaoBase.IdealMHDTier())
        th_hall = alfven_whistler_theory(wh, LingXiaoBase.HallMHDTier())
        th_2f = alfven_whistler_theory(wh, LingXiaoBase.MultiFluid5MTier())
        th_kin = alfven_whistler_theory(wh, LingXiaoBase.FullKineticTier())
        @test th_ideal.omega_r ≈ 1.0
        @test th_hall.omega_r ≈ 0.5 * (sqrt(5.0) + 1.0) rtol = 1.0e-12
        @test 1.4 < th_2f.omega_r < th_hall.omega_r + 0.05
        @test isfinite(th_kin.omega_r) && th_kin.omega_r > 1.3
    end

    @testset "IAW & PCAI Theory Evaluators" begin
        iaw = LingXiaoBase.IawLandauSpec()
        th_fl = iaw_theory(iaw, LingXiaoBase.IdealMHDTier())
        th_kin = iaw_theory(iaw, LingXiaoBase.HybridKineticTier())
        @test th_fl.gamma == 0.0
        @test th_fl.omega_r > 0.4
        @test isapprox(th_kin.omega_r, 0.5955; atol = 0.01)
        @test isapprox(th_kin.gamma, -0.0932; atol = 0.01)

        pcai = LingXiaoBase.PcaiSpec()
        @test pcai_theory(pcai, LingXiaoBase.IdealMHDTier()).gamma == 0.0
        th_pcai = pcai_theory(pcai, LingXiaoBase.HybridKineticTier())
        @test isapprox(th_pcai.gamma, 0.162; atol = 0.02)
    end

    @testset "Signal Extractors & Tiered Contracts" begin
        t = collect(range(0.0, 10.0; length = 101))
        omega = 1.618
        gamma = -0.02
        re = exp.(gamma .* t) .* cos.(omega .* t)
        imv = exp.(gamma .* t) .* sin.(omega .* t)
        w = extract_wave_frequency(t, re, imv)
        @test isapprox(w.omega_r, omega; atol = 1.0e-4)
        @test isapprox(w.gamma, gamma; atol = 1.0e-4)

        # Standing wave fallback
        re_stand = exp.(-0.093 .* t) .* cos.(0.596 .* t)
        ws = extract_wave_frequency(t, re_stand)
        @test isapprox(ws.omega_r, 0.596; atol = 0.03)
        @test isapprox(ws.gamma, -0.093; atol = 0.02)

        # Synthetic Ideal MHD vs Hall whistler contract checks
        wh = LingXiaoBase.WhistlerWaveSpec(; profile = :physics, k_di = 1.0)
        res_hall = LingXiaoBase.BenchmarkResult(;
            case_id = :whistler_dispersive_1d,
            profile = :physics,
            solver = "LingXiaoFluid.jl",
            model = "mhd_hall_pe",
            tier = :HallMHDTier,
            timeseries = Dict(
                "t" => t,
                "B_k1_re" => cos.(0.5 * (sqrt(5.0) + 1.0) .* t),
                "B_k1_im" => sin.(0.5 * (sqrt(5.0) + 1.0) .* t),
                "total_energy" => fill(1.0, length(t)),
            ),
        )
        checks_ok = evaluate_contract(wh, res_hall)
        @test all(c -> c.status === :pass, checks_ok)

        # Ideal MHD solver mistakenly producing Hall frequency should FAIL IdealMHD contract
        res_bad_ideal = LingXiaoBase.BenchmarkResult(;
            case_id = :whistler_dispersive_1d,
            profile = :physics,
            solver = "LingXiaoFluid.jl",
            model = "mhd_ideal",
            tier = :IdealMHDTier,
            timeseries = Dict(
                "t" => t,
                "B_k1_re" => cos.(1.618 .* t),
                "B_k1_im" => sin.(1.618 .* t),
            ),
        )
        checks_bad = evaluate_contract(wh, res_bad_ideal)
        @test any(c -> c.name == "whistler_omega_r" && c.status === :fail, checks_bad)

        # Parity check between two matching results
        pchecks = evaluate_parity(wh, res_hall, res_hall)
        @test all(c -> c.status === :pass, pchecks)
    end

    @testset "Phase 2 Theory Evaluators, Extractors & Contracts" begin
        ot = LingXiaoBase.OrszagTang2DSpec(; profile = :physics)
        th_ot_id = orszag_tang_theory(ot, LingXiaoBase.IdealMHDTier())
        th_ot_kin = orszag_tang_theory(ot, LingXiaoBase.FullKineticTier())
        @test th_ot_id.M_s < 1.0 && th_ot_id.M_A ≈ 0.2
        @test !th_ot_id.expect_epar && th_ot_kin.expect_epar

        nx_ot, ny_ot = 16, 16
        xs_ot = collect(range(0.0, ot.L_di; length = nx_ot + 1)[1:nx_ot]) .+ 0.5 * (ot.L_di / nx_ot)
        ys_ot = collect(range(0.0, ot.L_di; length = ny_ot + 1)[1:ny_ot]) .+ 0.5 * (ot.L_di / ny_ot)
        bx_ot = [LingXiaoBase.orszag_tang_ic(x, y, ot).Bx for x in xs_ot, y in ys_ot]
        by_ot = [LingXiaoBase.orszag_tang_ic(x, y, ot).By for x in xs_ot, y in ys_ot]
        bz_ot = fill(ot.B_guide, nx_ot, ny_ot)
        res_ot = LingXiaoBase.BenchmarkResult(;
            case_id = :orszag_tang_2d, profile = :physics, solver = "LingXiaoFluid.jl",
            model = "mhd_ideal", tier = :IdealMHDTier,
            coords = Dict{String, Vector{Float64}}("x" => xs_ot, "y" => ys_ot),
            fields = Dict{String, Array{Float64}}("ni" => ones(nx_ot, ny_ot), "bx" => bx_ot, "by" => by_ot, "bz" => bz_ot, "epar" => zeros(nx_ot, ny_ot)),
            timeseries = Dict("t" => [0.0, 2.5], "total_energy" => [1.0, 1.0]),
            metrics = Dict("max_divB" => 1.0e-5),
        )
        @test all(c -> c.status === :pass, evaluate_contract(ot, res_ot))
        @test all(c -> c.status === :pass, evaluate_parity(ot, res_ot, res_ot))

        ld = LingXiaoBase.LandauDamping1DSpec(; profile = :physics)
        th_ld = landau_damping_theory(ld, LingXiaoBase.FullKineticTier())
        @test isapprox(th_ld.omega_r, 1.41566; atol = 0.005)
        @test isapprox(th_ld.gamma, -0.15336; atol = 0.005)
        th_bg = landau_damping_theory(ld, LingXiaoBase.MultiFluid5MTier(); gamma_e = 5.0 / 3.0)
        @test isapprox(th_bg.omega_r, sqrt(1.0 + (5.0 / 3.0) * 0.25); rtol = 1.0e-12)
        t_ld = collect(range(0.0, 12.0; length = 201))
        res_ld = LingXiaoBase.BenchmarkResult(;
            case_id = :landau_damping_1d, profile = :physics, solver = "LingXiaoBoltzX.jl",
            model = "vlasov_poisson_amrex", tier = :FullKineticTier,
            timeseries = Dict(
                "t" => t_ld,
                "Ex_k1_re" => 0.1 .* exp.(th_ld.gamma .* t_ld) .* cos.(th_ld.omega_r .* t_ld),
                "total_energy" => fill(1.0, length(t_ld)),
            ),
        )
        @test all(c -> c.status === :pass, evaluate_contract(ld, res_ld))
        @test all(c -> c.status === :pass, evaluate_parity(ld, res_ld, res_ld))

        ts_spec = LingXiaoBase.TwoStream1DSpec(; profile = :physics)
        th_ts = two_stream_theory(ts_spec, LingXiaoBase.FullKineticTier())
        @test th_ts.gamma > 0.20
        t_ts = collect(range(0.0, 14.0; length = 141))
        we_ts = min.(1.5, 1.0e-3 .* exp.(2.0 .* th_ts.gamma .* t_ts))
        res_ts = LingXiaoBase.BenchmarkResult(;
            case_id = :two_stream_1d, profile = :physics, solver = "LingXiaoHermite.jl",
            model = "full_kinetic_hermite", tier = :FullKineticTier,
            timeseries = Dict("t" => t_ts, "W_E" => we_ts, "total_energy" => fill(2.0, length(t_ts))),
        )
        @test all(c -> c.status === :pass, evaluate_contract(ts_spec, res_ts))
        @test all(c -> c.status === :pass, evaluate_parity(ts_spec, res_ts, res_ts))

        lw = LingXiaoBase.LunarWake2DSpec(; profile = :physics)
        th_lw = lunar_wake_theory(lw, LingXiaoBase.HybridKineticTier())
        @test th_lw.M_s > 2.0 && 10.0 < th_lw.mach_angle_deg < 45.0
        xr_lw = collect(range(lw.x_lo_di, lw.x_hi_di; length = 25))
        yr_lw = collect(range(-lw.y_half_di, lw.y_half_di; length = 17))
        ni_lw = [hypot(x, y) <= lw.R_body_di ? 0.05 : ((x > 0.0 && abs(y) < 1.0) ? 0.25 : 1.0) for x in xr_lw, y in yr_lw]
        by_lw = [hypot(x, y) > lw.R_body_di && x > 0.0 && abs(y) < 1.0 ? 1.15 : 1.0 for x in xr_lw, y in yr_lw]
        res_lw = LingXiaoBase.BenchmarkResult(;
            case_id = :lunar_wake_2d, profile = :physics, solver = "LingXiaoBoltz.jl",
            model = "hybrid_vlasov", tier = :HybridKineticTier,
            coords = Dict{String, Vector{Float64}}("x" => xr_lw, "y" => yr_lw),
            fields = Dict{String, Array{Float64}}(
                "ni" => ni_lw, "bx" => zeros(25, 17), "by" => by_lw, "bz" => zeros(25, 17),
                "epar" => fill(0.05, 25, 17),
            ),
        )
        @test all(c -> c.status === :pass, evaluate_contract(lw, res_lw))
        @test all(c -> c.status === :pass, evaluate_parity(lw, res_lw, res_lw))
    end
end
