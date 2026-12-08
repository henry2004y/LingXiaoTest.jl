# ==============================================================================
# Physics-Hierarchy Theory Reference Evaluators (Analytic + PlasmaBO)
# ==============================================================================

const _FADDEEVA_N = 32
const _FADDEEVA_L = sqrt(_FADDEEVA_N / sqrt(2.0))
const _FADDEEVA_COEFFS = let N = _FADDEEVA_N, M = 2 * _FADDEEVA_N, L = _FADDEEVA_L
    ks = collect((-M + 1):(M - 1))
    ts = L .* tan.(ks .* (π / (2 * M)))
    fs = exp.(-ts .^ 2) .* (L^2 .+ ts .^ 2)
    ntuple(n -> sum(fs .* cos.(n .* ks .* (π / M))) / (2 * M), N)
end

function _faddeeva_w(z::ComplexF64)::ComplexF64
    if imag(z) < 0.0
        return 2.0 * exp(-z * z) - _faddeeva_w(-z)
    end
    L = _FADDEEVA_L
    Z = (L + im * z) / (L - im * z)
    p = 0.0 + 0.0im
    @inbounds for n in _FADDEEVA_N:-1:1
        p = p * Z + _FADDEEVA_COEFFS[n]
    end
    return 2.0 * p / (L - im * z)^2 + (1.0 / sqrt(π)) / (L - im * z)
end

@inline _plasma_Z(zeta::ComplexF64)::ComplexF64 = im * sqrt(π) * _faddeeva_w(zeta)
@inline _plasma_Zp(zeta::ComplexF64)::ComplexF64 = -2.0 * (1.0 + zeta * _plasma_Z(zeta))

# Exact cold two-fluid parallel electromagnetic dispersion root (polished from Hall root)
# Solves: c^2 k^2 / w^2 = 1 - wpi^2 / (w*(w + s)) - wpe^2 / (w*(w - s*mu))
function _cold_twofluid_parallel_root(
        k_di::Float64, handedness::Int, mi_me::Float64, va_over_c::Float64,
    )::Float64
    s = handedness >= 0 ? 1.0 : -1.0
    w_hall = 0.5 * k_di^2 * (sqrt(1.0 + 4.0 / (k_di * k_di)) + s)
    mu = mi_me
    vac2 = va_over_c * va_over_c
    X = k_di * k_di / vac2
    A = 1.0 / vac2
    B = mu / vac2
    w = w_hall
    for _ in 1:25
        # Polynomial P(w) = w^2*(w + s)*(w - s*mu) - X*(w + s)*(w - s*mu) - A*w*(w - s*mu) - B*w*(w + s)
        # Differentiate via finite step or exact derivative
        t1 = w + s
        t2 = w - s * mu
        p = w * w * t1 * t2 - X * t1 * t2 - A * w * t2 - B * w * t1
        dp = (2.0 * w * t1 * t2 + w * w * (t1 + t2)) - X * (t1 + t2) - A * (t2 + w) - B * (t1 + w)
        dw = p / dp
        w -= dw
        abs(dw) <= 1.0e-14 * max(1.0, abs(w)) && break
    end
    return w
end

function _select_branch_near(omegas::AbstractVector, target_w::Float64)
    # Match frequency closest to target_w (by |Re(w)| or Re(w))
    best_w = omegas[1]
    best_dist = Inf
    for w in omegas
        d = abs(abs(real(w)) - abs(target_w))
        if d < best_dist
            best_dist = d
            best_w = w
        end
    end
    return best_w
end

"""
    alfven_whistler_theory(spec::Union{CircularAlfvenSpec, WhistlerWaveSpec}, tier::AbstractModelTier)

Compute the theoretical dispersion frequency `omega_r` (in `Omega_ci`), damping/growth rate
`gamma` (in `Omega_ci`), and phase speed `phase_speed = omega_r / k_di` (in `v_A`) for the
exact physical closure represented by `tier`.
"""
function alfven_whistler_theory(
        spec::Union{LingXiaoBase.CircularAlfvenSpec, LingXiaoBase.WhistlerWaveSpec},
        tier::LingXiaoBase.AbstractModelTier,
    )
    k = spec.k_di
    s = spec.handedness >= 0 ? 1.0 : -1.0
    if tier isa LingXiaoBase.IdealMHDTier || tier isa LingXiaoBase.AnisoMHDTier
        return (omega_r = k, gamma = 0.0, phase_speed = 1.0, source = :ideal_mhd)
    elseif tier isa LingXiaoBase.HallMHDTier
        w = 0.5 * k * k * (sqrt(1.0 + 4.0 / (k * k)) + s)
        return (omega_r = w, gamma = 0.0, phase_speed = w / k, source = :hall_mhd)
    elseif tier isa LingXiaoBase.MultiFluid5MTier ||
            tier isa LingXiaoBase.MultiFluid6MTier ||
            tier isa LingXiaoBase.MultiFluid10MTier
        w = _cold_twofluid_parallel_root(k, spec.handedness, spec.mi_me, spec.va_over_c)
        return (omega_r = w, gamma = 0.0, phase_speed = w / k, source = :two_fluid)
    else
        # HybridKineticTier, FullKineticTier, CoupledTier:
        # Compare against PlasmaBO kinetic dispersion for finite beta_i, beta_e, and k_di.
        w_hall = 0.5 * k * k * (sqrt(1.0 + 4.0 / (k * k)) + s)
        if k <= 0.15
            return (omega_r = w_hall, gamma = 0.0, phase_speed = w_hall / k, source = :kinetic_mhd_limit)
        end
        n_si = 1.0e7
        B0_si = 1.0e-8
        vA_si = B0_si / sqrt(PlasmaPopulations.MU0_SI * n_si * PlasmaPopulations.MP_SI)
        TeV(beta_s) = 0.5 * beta_s * PlasmaPopulations.MP_SI * vA_si^2 / PlasmaPopulations.E_SI
        oci = PlasmaPopulations.gyrofrequency(Proton, B0_si)
        _, di = maxwellian_em_dispersion(0.0, 1.0e-5; n = n_si, B0 = [0.0, 0.0, B0_si])
        kpara = k / di
        prob, _ = maxwellian_em_dispersion(
            0.0, kpara;
            n = n_si,
            B0 = [0.0, 0.0, B0_si],
            Ti_para_eV = TeV(spec.beta_i),
            Ti_perp_eV = TeV(spec.beta_i),
            Te_eV = TeV(spec.beta_e),
        )
        sol = solve(prob, BOHH(; N = 2, J = 8))
        omegas = (sol.omega isa AbstractArray ? vec(sol.omega) : [sol.omega]) ./ oci
        w_pick = _select_branch_near(omegas, w_hall)
        return (
            omega_r = abs(real(w_pick)),
            gamma = imag(w_pick),
            phase_speed = abs(real(w_pick)) / k,
            source = :plasmabo_bohh,
        )
    end
end

"""
    iaw_theory(spec::IawLandauSpec, tier::AbstractModelTier)

Compute the theoretical ion-acoustic wave frequency `omega_r` (in `Omega_ci`), Landau
damping rate `gamma`, and sound speed `c_s` (in `v_A`) for `tier`.
"""
function iaw_theory(spec::LingXiaoBase.IawLandauSpec, tier::LingXiaoBase.AbstractModelTier)
    Ti = 0.5 * spec.beta_i
    Te = spec.Te_over_Ti * Ti
    k = spec.k_di
    if tier isa LingXiaoBase.IdealMHDTier ||
            tier isa LingXiaoBase.HallMHDTier ||
            tier isa LingXiaoBase.AnisoMHDTier ||
            tier isa LingXiaoBase.MultiFluid5MTier ||
            tier isa LingXiaoBase.MultiFluid6MTier
        # 1D collisionless/adiabatic fluid ion gamma_i = 5/3 (or 3 for 1D CGL); use standard 5/3 fluid sound speed
        cs = sqrt(spec.electron_gamma * Te + (5.0 / 3.0) * Ti)
        return (omega_r = k * cs, gamma = 0.0, c_s = cs, source = :fluid_acoustic)
    elseif tier isa LingXiaoBase.MultiFluid10MTier
        cs = sqrt(spec.electron_gamma * Te + (5.0 / 3.0) * Ti)
        return (omega_r = k * cs, gamma = NaN, c_s = cs, source = :ten_moment_closure)
    else
        # Kinetic dispersion relation: 1 + (Te / (gamma_e * Ti)) * (1 + zeta * Z(zeta)) = 0
        # where zeta = omega / (sqrt(2) * k * v_thi), v_thi = sqrt(Ti).
        tau = spec.Te_over_Ti / spec.electron_gamma
        zeta = ComplexF64(1.4, -0.15)
        for _ in 1:40
            zval = _plasma_Z(zeta)
            zpval = _plasma_Zp(zeta)
            f = 1.0 + tau * (1.0 + zeta * zval)
            df = tau * (zval + zeta * zpval)
            dz = f / df
            zeta -= dz
            abs(dz) <= 1.0e-13 && break
        end
        vthi = sqrt(Ti)
        omega = sqrt(2.0) * k * vthi * zeta
        return (
            omega_r = real(omega),
            gamma = imag(omega),
            c_s = real(omega) / k,
            source = :kinetic_landau,
        )
    end
end

"""
    pcai_theory(spec::PcaiSpec, tier::AbstractModelTier)

Compute the theoretical Proton Cyclotron Anisotropy Instability growth rate `gamma`,
real frequency `omega_r` (in `Omega_ci`), and marginal stability anisotropy threshold
`A_marginal` for `tier`.
"""
function pcai_theory(spec::LingXiaoBase.PcaiSpec, tier::LingXiaoBase.AbstractModelTier)
    A_marg = 1.0 + 0.43 * (spec.beta_par_i)^(-0.42)
    if tier isa LingXiaoBase.IdealMHDTier ||
            tier isa LingXiaoBase.HallMHDTier ||
            tier isa LingXiaoBase.MultiFluid5MTier
        return (omega_r = 0.0, gamma = 0.0, A_marginal = 1.0, source = :isotropic_stable)
    elseif tier isa LingXiaoBase.AnisoMHDTier ||
            tier isa LingXiaoBase.MultiFluid6MTier ||
            tier isa LingXiaoBase.MultiFluid10MTier
        return (omega_r = NaN, gamma = NaN, A_marginal = A_marg, source = :aniso_fluid_relaxation)
    else
        n_si = 1.0e7
        B0_si = 1.0e-8
        vA_si = B0_si / sqrt(PlasmaPopulations.MU0_SI * n_si * PlasmaPopulations.MP_SI)
        TeV(beta_s) = 0.5 * beta_s * PlasmaPopulations.MP_SI * vA_si^2 / PlasmaPopulations.E_SI
        oci = PlasmaPopulations.gyrofrequency(Proton, B0_si)
        _, di = maxwellian_em_dispersion(0.0, 1.0e-5; n = n_si, B0 = [0.0, 0.0, B0_si])
        kpara = spec.k_di / di
        prob, _ = maxwellian_em_dispersion(
            0.0, kpara;
            n = n_si,
            B0 = [0.0, 0.0, B0_si],
            Ti_para_eV = TeV(spec.beta_par_i),
            Ti_perp_eV = TeV(spec.anisotropy * spec.beta_par_i),
            Te_eV = TeV(spec.beta_e),
        )
        res = bohh_growth_rate(prob)
        return (
            omega_r = abs(res.omega_real) / oci,
            gamma = res.gamma / oci,
            A_marginal = A_marg,
            source = :plasmabo_bohh,
        )
    end
end

"""
    brio_wu_theory(spec::BrioWuShockSpec, tier::AbstractModelTier)

Return theoretical Rankine–Hugoniot and wave-structure expectations for the Brio–Wu
shock tube under `tier`.
"""
function brio_wu_theory(spec::LingXiaoBase.BrioWuShockSpec, tier::LingXiaoBase.AbstractModelTier)
    caps = LingXiaoBase.model_capabilities(tier)
    return (
        rho_post_shock_band = (0.15, 0.95),
        rho_min_floor = 0.05,
        rho_max_ceiling = 1.5,
        allow_hall_dispersive = caps.has_hall,
        conservation_rtol = 0.05,
    )
end

"""
    gem_reconnection_theory(spec::GemReconnectionSpec, tier::AbstractModelTier)

Return tier-appropriate reconnection rate (`E_R`) and quadrupolar Hall `B_z` expectations
for the GEM magnetic reconnection benchmark.
"""
function gem_reconnection_theory(
        spec::LingXiaoBase.GemReconnectionSpec,
        tier::LingXiaoBase.AbstractModelTier,
    )
    caps = LingXiaoBase.model_capabilities(tier)
    if !caps.has_hall
        return (
            expected_fast = false,
            E_R_min = 0.0,
            E_R_max = 0.08,
            expect_quadrupolar_bz = false,
        )
    else
        return (
            expected_fast = true,
            E_R_min = 0.06,
            E_R_max = 0.35,
            expect_quadrupolar_bz = true,
        )
    end
end

"""
    magnetosphere_theory(spec::ScaledMagnetosphere2DSpec, tier::AbstractModelTier)

Return tier-appropriate physical standoff bounds and inner-shell field expectations for
the 2D scaled planetary magnetosphere benchmark.
"""
function magnetosphere_theory(
        spec::LingXiaoBase.ScaledMagnetosphere2DSpec,
        tier::LingXiaoBase.AbstractModelTier,
    )
    caps = LingXiaoBase.model_capabilities(tier)
    scale = spec.R_mp_di / 10.0
    is_smoke = spec.profile === :smoke
    return (
        x_bs_range = is_smoke ? (-32.0 * scale, -10.5 * scale) : (-26.0 * scale, -13.0 * scale),
        x_mp_range = (-12.0 * scale, -6.5 * scale),
        max_ni_range = is_smoke ? (1.2, 6.0) : (1.8, 5.0),
        max_B_sheath_range = (5.0, 25.0),
        expect_epar = caps.has_hall || caps.has_charge_separation,
        expect_rhoq = caps.has_charge_separation,
    )
end

@inline _plasma_Zpp(zeta::ComplexF64)::ComplexF64 = -2.0 * (_plasma_Z(zeta) + zeta * _plasma_Zp(zeta))

"""
    orszag_tang_theory(spec::OrszagTang2DSpec, tier::AbstractModelTier)

Return characteristic Mach numbers, initial current-sheet amplitude, and
model-hierarchy expectations for the 2D Orszag–Tang vortex benchmark.
"""
function orszag_tang_theory(
        spec::LingXiaoBase.OrszagTang2DSpec,
        tier::LingXiaoBase.AbstractModelTier,
    )
    caps = LingXiaoBase.model_capabilities(tier)
    cs = sqrt(spec.gamma * 0.5 * (spec.beta_i + spec.beta_e))
    M_s = cs > 0.0 ? spec.du / cs : Inf
    M_A = spec.du
    jz0_max = 3.0 * (2π / spec.L_di) * spec.dB
    return (
        c_s = cs,
        M_s = M_s,
        M_A = M_A,
        jz0_max = jz0_max,
        expect_epar = caps.has_hall || caps.has_charge_separation,
        energy_rtol = 0.08,
        divb_tol = 1.0e-2,
    )
end

"""
    landau_damping_theory(spec::LandauDamping1DSpec, tier::AbstractModelTier; gamma_e=3.0)

Compute the exact 1D1V Vlasov–Poisson electron Langmuir dispersion (`omega_r`, `gamma` in `omega_pe`)
for kinetic/coupled tiers, or the undamped Bohm–Gross frequency for fluid closures.
"""
function landau_damping_theory(
        spec::LingXiaoBase.LandauDamping1DSpec,
        tier::LingXiaoBase.AbstractModelTier;
        gamma_e::Real = 3.0,
    )
    k = spec.k_ld
    if tier isa LingXiaoBase.IdealMHDTier ||
            tier isa LingXiaoBase.HallMHDTier ||
            tier isa LingXiaoBase.AnisoMHDTier ||
            tier isa LingXiaoBase.MultiFluid5MTier ||
            tier isa LingXiaoBase.MultiFluid6MTier
        w_bg = sqrt(1.0 + Float64(gamma_e) * k * k)
        return (omega_r = w_bg, gamma = 0.0, source = :bohm_gross_fluid)
    elseif tier isa LingXiaoBase.MultiFluid10MTier
        w_bg = sqrt(1.0 + Float64(gamma_e) * k * k)
        return (omega_r = w_bg, gamma = NaN, source = :ten_moment_closure)
    else
        # 1 + (1 / k^2) * (1 + zeta * Z(zeta)) = 0 with zeta = omega / (sqrt(2) * k)
        inv_k2 = 1.0 / (k * k)
        zeta = ComplexF64(sqrt(1.0 + 3.0 * k * k) / (sqrt(2.0) * k), -0.15 / (sqrt(2.0) * k))
        for _ in 1:50
            zval = _plasma_Z(zeta)
            zpval = _plasma_Zp(zeta)
            f = 1.0 + inv_k2 * (1.0 + zeta * zval)
            df = inv_k2 * (zval + zeta * zpval)
            dz = f / df
            zeta -= dz
            abs(dz) <= 1.0e-13 && break
        end
        omega = sqrt(2.0) * k * zeta
        return (omega_r = abs(real(omega)), gamma = imag(omega), source = :vlasov_poisson)
    end
end

"""
    two_stream_theory(spec::TwoStream1DSpec, tier::AbstractModelTier)

Solve the symmetric counter-streaming electron bi-Maxwellian Vlasov–Poisson
dispersion relation for the dominant unstable growth rate `gamma` (in `omega_pe`).
"""
function two_stream_theory(
        spec::LingXiaoBase.TwoStream1DSpec,
        tier::LingXiaoBase.AbstractModelTier,
    )
    k = spec.k_norm
    v0 = spec.v0
    vth = spec.vth
    inv_sqrt2_k_vth = 1.0 / (sqrt(2.0) * k * vth)
    coeff = 1.0 / (4.0 * k * k * vth * vth)
    w = ComplexF64(0.0, 0.25)
    for _ in 1:60
        zp = (w - k * v0) * inv_sqrt2_k_vth
        zm = (w + k * v0) * inv_sqrt2_k_vth
        eps = 1.0 - coeff * (_plasma_Zp(zp) + _plasma_Zp(zm))
        deps = -coeff * inv_sqrt2_k_vth * (_plasma_Zpp(zp) + _plasma_Zpp(zm))
        dw = eps / deps
        w -= dw
        abs(dw) <= 1.0e-13 && break
    end
    return (omega_r = abs(real(w)), gamma = imag(w), source = :vlasov_poisson_twostream)
end

"""
    lunar_wake_theory(spec::LunarWake2DSpec, tier::AbstractModelTier)

Return acoustic/magnetosonic Mach numbers, rarefaction Mach cone angles, and
tier-appropriate wake bounds for the 2D unmagnetized absorbing obstacle benchmark.
"""
function lunar_wake_theory(
        spec::LingXiaoBase.LunarWake2DSpec,
        tier::LingXiaoBase.AbstractModelTier,
    )
    caps = LingXiaoBase.model_capabilities(tier)
    cs = sqrt(spec.gamma * 0.5 * (spec.beta_i + spec.beta_e))
    cf = sqrt(1.0 + cs * cs)
    M_s = spec.u_sw / max(cs, 1.0e-12)
    M_f = spec.u_sw / max(cf, 1.0e-12)
    mach_angle_deg = rad2deg(asin(min(1.0, 1.0 / M_s)))
    fast_cone_angle_deg = rad2deg(asin(min(1.0, 1.0 / M_f)))
    return (
        c_s = cs,
        c_f = cf,
        M_s = M_s,
        M_f = M_f,
        mach_angle_deg = mach_angle_deg,
        fast_cone_angle_deg = fast_cone_angle_deg,
        dayside_max_ni = 1.85,
        wake_min_ni_max = 0.70,
        wake_b_min = spec.profile === :smoke ? 0.95 : 1.02,
        expect_epar_wake = caps.has_hall || caps.has_charge_separation || caps.has_ion_kinetics,
    )
end
