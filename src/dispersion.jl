"""
    maxwellian_em_dispersion(kperp::Real, kpara::Real; n::Real = 1.0e7, B0::Vector{Float64} = [0.0, 0.0, 1.0e-8],
        Ti_para_eV::Real = 500.0, Ti_perp_eV::Real = 1500.0, Te_eV::Real = 10.0)

Construct a proton-electron `Plasma` with `BiMaxwellian` VDFs and `Wavevector(kperp, kpara)`
for linear electromagnetic kinetic dispersion analysis with `PlasmaBO.jl` (`v0.3`).
Returns `(prob, di)` where `di` is the proton inertial length.
"""
function maxwellian_em_dispersion(
        kperp::Real,
        kpara::Real;
        n::Real = 1.0e7,
        B0::AbstractVector{<:Real} = [0.0, 0.0, 1.0e-8],
        Ti_para_eV::Real = 500.0,
        Ti_perp_eV::Real = 1500.0,
        Te_eV::Real = 10.0,
    )
    pop_p = Population(
        Proton, BiMaxwellian;
        n = n,
        T_para = Ti_para_eV * PlasmaPopulations.E_SI / PlasmaPopulations.KB_SI,
        T_perp = Ti_perp_eV * PlasmaPopulations.E_SI / PlasmaPopulations.KB_SI,
    )
    pop_e = Population(
        Electron, BiMaxwellian;
        n = n,
        T = Te_eV * PlasmaPopulations.E_SI / PlasmaPopulations.KB_SI,
    )
    plasma = Plasma(pop_p, pop_e; B0 = Float64.(B0))
    di = PlasmaPopulations.inertial_length(Proton, n)
    prob = DispersionProblem(plasma, Wavevector(Float64(kperp), Float64(kpara)))
    return prob, di
end

function _select_leading_mode(omegas::AbstractVector)
    best_gamma = maximum(imag, omegas)
    tol = max(1.0e-12 * max(1.0, abs(best_gamma)), 1.0e-15)
    candidates = filter(w -> imag(w) >= best_gamma - tol, omegas)
    pos = filter(w -> real(w) >= 0, candidates)
    pool = isempty(pos) ? candidates : pos
    _, idx = findmax(imag, pool)
    return pool[idx]
end

"""
    bohh_growth_rate(prob::DispersionProblem; N::Integer = 2, J::Integer = 8, kwargs...)

Solve a linear dispersion `DispersionProblem` using `PlasmaBO.BOHH(; N, J)` and return
`(; omega_real, gamma, solution)` for the leading mode (largest growth rate / first root).
"""
function bohh_growth_rate(prob::DispersionProblem; N::Integer = 2, J::Integer = 8, kwargs...)
    sol = solve(prob, BOHH(; N = N, J = J); kwargs...)
    omegas = sol.omega isa AbstractArray ? vec(sol.omega) : [sol.omega]
    omega = _select_leading_mode(omegas)
    return (; omega_real = real(omega), gamma = imag(omega), solution = sol)
end

"""
    product_bikappa_dispersion(kperp::Real, kpara::Real; n::Real = 1.0e7, B0::AbstractVector{<:Real} = [0.0, 0.0, 1.0e-8],
        vth_i::Real = 2.0e5, vth_e::Real = 4.0e6, kappa_perp::Integer = 4, kappa_para::Integer = 4)

Construct a proton-electron `Plasma` with `ProductBiKappa` distributions compatible with
`PlasmaBO.BOPBK()`.
"""
function product_bikappa_dispersion(
        kperp::Real,
        kpara::Real;
        n::Real = 1.0e7,
        B0::AbstractVector{<:Real} = [0.0, 0.0, 1.0e-8],
        vth_i::Real = 2.0e5,
        vth_e::Real = 4.0e6,
        kappa_perp::Integer = 4,
        kappa_para::Integer = 4,
    )
    pop_p = Population(
        Proton,
        n,
        ProductBiKappa(Float64(vth_i), Float64(vth_i), Int(kappa_perp), Int(kappa_para), 0, 0.0),
    )
    pop_e = Population(
        Electron,
        n,
        ProductBiKappa(Float64(vth_e), Float64(vth_e), Int(kappa_perp), Int(kappa_para), 0, 0.0),
    )
    plasma = Plasma(pop_p, pop_e; B0 = Float64.(B0))
    return DispersionProblem(plasma, Wavevector(Float64(kperp), Float64(kpara)))
end

"""
    bopbk_growth_rate(prob::DispersionProblem; N::Integer = 8, kwargs...)

Solve a `ProductBiKappa` `DispersionProblem` using `PlasmaBO.BOPBK(; N)` and return
`(; omega_real, gamma, solution)`.
"""
function bopbk_growth_rate(prob::DispersionProblem; N::Integer = 8, kwargs...)
    sol = solve(prob, BOPBK(; N = N); kwargs...)
    omegas = sol.omega isa AbstractArray ? vec(sol.omega) : [sol.omega]
    omega = _select_leading_mode(omegas)
    return (; omega_real = real(omega), gamma = imag(omega), solution = sol)
end
