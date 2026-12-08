# ==============================================================================
# Standardized Signal Extractors & Physics-Hierarchy Verification Contracts
# ==============================================================================

"""
    CheckResult

Single contract or cross-model parity check output.
"""
struct CheckResult
    name::String
    category::Symbol
    status::Symbol
    measured::Float64
    expected::String
    message::String
end

function _col_mean(mat::AbstractMatrix{Float64}, cols::Vector{Int})::Vector{Float64}
    nx = size(mat, 1)
    nc = length(cols)
    out = Vector{Float64}(undef, nx)
    @inbounds for i in 1:nx
        s = 0.0
        for c in cols
            s += mat[i, c]
        end
        out[i] = s / nc
    end
    return out
end

@inline _fmt_num(x::Real, d::Int = 4) = isfinite(x) ? string(round(Float64(x); sigdigits = d)) : "NaN"

function _push_check!(
        checks::Vector{CheckResult},
        name::String,
        category::Symbol,
        ok::Bool,
        measured::Real,
        expected::String,
        message::String;
        warn_only::Bool = false,
    )
    st = ok ? :pass : (warn_only ? :warn : :fail)
    push!(checks, CheckResult(name, category, st, Float64(measured), expected, message))
    return checks
end

# ------------------------------------------------------------------------------
# Unified Signal & Field Extractors
# ------------------------------------------------------------------------------

"""
    fit_exponential_mode(t, amp; t_min=-Inf, t_max=Inf) -> NamedTuple

Fit `log(amp)` vs `t` over `[t_min, t_max]` by ordinary least squares, returning
`(; rate, r2, n_pts)`. Returns `NaN` when fewer than 3 positive samples exist.
"""
function fit_exponential_mode(
        t::AbstractVector{<:Real},
        amp::AbstractVector{<:Real};
        t_min::Real = -Inf,
        t_max::Real = Inf,
    )
    length(t) == length(amp) || throw(DimensionMismatch("t and amp lengths must match"))
    ts = Float64[]
    ys = Float64[]
    for (ti, ai) in zip(t, amp)
        tf = Float64(ti)
        af = Float64(ai)
        if tf >= Float64(t_min) && tf <= Float64(t_max) && isfinite(tf) && isfinite(af) && af > 0.0
            push!(ts, tf)
            push!(ys, log(af))
        end
    end
    n = length(ts)
    n >= 3 || return (rate = NaN, r2 = NaN, n_pts = n)
    mt = sum(ts) / n
    my = sum(ys) / n
    stt = 0.0
    sty = 0.0
    syy = 0.0
    for i in 1:n
        dt = ts[i] - mt
        dy = ys[i] - my
        stt += dt * dt
        sty += dt * dy
        syy += dy * dy
    end
    stt > 0.0 || return (rate = NaN, r2 = NaN, n_pts = n)
    slope = sty / stt
    r2 = syy > 0.0 ? (sty * sty) / (stt * syy) : 1.0
    return (rate = slope, r2 = r2, n_pts = n)
end

"""
    extract_wave_frequency(t, mode_re, mode_im=zeros(length(t))) -> NamedTuple

Extract dominant angular frequency `omega_r` (positive magnitude), exponential
growth/damping rate `gamma`, and final/initial amplitude ratio `amp_ratio` from a
complex spatial Fourier mode time series `(mode_re, mode_im)`. When `mode_im` is
identically zero (standing wave), estimates `omega_r` and `gamma` from local peaks
of `abs.(mode_re)`.
"""
function extract_wave_frequency(
        t::AbstractVector{<:Real},
        mode_re::AbstractVector{<:Real},
        mode_im::AbstractVector{<:Real} = zeros(Float64, length(t)),
    )
    n = length(t)
    (length(mode_re) == n && length(mode_im) == n) ||
        throw(DimensionMismatch("t, mode_re, mode_im must have equal lengths"))
    n >= 3 || return (omega_r = NaN, gamma = NaN, amp_ratio = NaN)

    tf = Float64.(t)
    re = Float64.(mode_re)
    imv = Float64.(mode_im)
    amps = hypot.(re, imv)
    amp_ratio = amps[1] > 0.0 ? amps[end] / amps[1] : NaN

    # Standing-wave real-only mode fallback via local maxima of |mode_re| + zero-crossings
    if maximum(abs, imv) <= 1.0e-14 * max(1.0, maximum(abs, re))
        env = abs.(re)
        peaks = Int[]
        if n >= 2 && env[1] > env[2] && env[1] > 1.0e-12
            push!(peaks, 1)
        end
        for i in 2:(n - 1)
            if env[i] > env[i - 1] && env[i] >= env[i + 1] && env[i] > 1.0e-12
                push!(peaks, i)
            end
        end
        zcross_t = Float64[]
        for i in 2:n
            if (re[i - 1] >= 0.0 && re[i] < 0.0) || (re[i - 1] <= 0.0 && re[i] > 0.0)
                frac = abs(re[i - 1]) / max(abs(re[i - 1]) + abs(re[i]), 1.0e-30)
                push!(zcross_t, tf[i - 1] + frac * (tf[i] - tf[i - 1]))
            end
        end
        omega_r = if length(zcross_t) >= 2
            dt_z = zcross_t[end] - zcross_t[1]
            dt_z > 0.0 ? π * (length(zcross_t) - 1) / dt_z : NaN
        elseif length(peaks) >= 2
            dt_span = tf[peaks[end]] - tf[peaks[1]]
            dt_span > 0.0 ? π * (length(peaks) - 1) / dt_span : NaN
        else
            NaN
        end
        # Fit decay/growth rate on interior peaks when >= 2, else all peaks
        int_peaks = filter(>(1), peaks)
        fit_idx = length(int_peaks) >= 3 ? int_peaks : peaks
        gamma_est = if length(fit_idx) >= 3
            fit_exponential_mode(tf[fit_idx], env[fit_idx]).rate
        elseif length(fit_idx) == 2
            log(env[fit_idx[2]] / env[fit_idx[1]]) / max(tf[fit_idx[2]] - tf[fit_idx[1]], 1.0e-12)
        else
            NaN
        end
        env_amp_ratio = length(peaks) >= 2 ? env[peaks[end]] / max(env[peaks[1]], 1.0e-30) : amp_ratio
        return (omega_r = omega_r, gamma = gamma_est, amp_ratio = env_amp_ratio)
    end

    # Complex traveling wave: phase unwrapping + linear regression
    phases = atan.(imv, re)
    unwrapped = similar(phases)
    unwrapped[1] = phases[1]
    for i in 2:n
        dp = phases[i] - phases[i - 1]
        while dp > π
            dp -= 2π
        end
        while dp < -π
            dp += 2π
        end
        unwrapped[i] = unwrapped[i - 1] + dp
    end
    mt = sum(tf) / n
    mp = sum(unwrapped) / n
    stt = 0.0
    stp = 0.0
    for i in 1:n
        dt = tf[i] - mt
        stt += dt * dt
        stp += dt * (unwrapped[i] - mp)
    end
    omega_signed = stt > 0.0 ? stp / stt : NaN
    fit = fit_exponential_mode(tf, amps)
    return (omega_r = abs(omega_signed), gamma = fit.rate, amp_ratio = amp_ratio)
end

"""
    extract_magnetosphere_metrics(res::BenchmarkResult, spec::ScaledMagnetosphere2DSpec)

Compute unified 2D magnetosphere shock/magnetopause/inner-shell metrics from `res`,
reporting both `x_mp_by` (subsolar `By` sign reversal) and `x_mp_bmag` (`|B|/B_imf = sqrt(2)*u_sw`).
"""
function extract_magnetosphere_metrics(
        res::LingXiaoBase.BenchmarkResult,
        spec::LingXiaoBase.ScaledMagnetosphere2DSpec,
    )
    xr = res.coords["x"]
    yr = res.coords["y"]
    ni = res.fields["ni"]
    bx = res.fields["bx"]
    by = res.fields["by"]
    bz = res.fields["bz"]
    epar = get(res.fields, "epar", zeros(Float64, size(ni)))
    rhoq = get(res.fields, "rhoq", zeros(Float64, size(ni)))

    nx, ny = size(ni)
    dx = xr[2] - xr[1]

    j0 = argmin(abs.(yr))
    js = if ny >= 2 && abs(yr[j0]) > 0.1 * abs(yr[2] - yr[1])
        yr[j0] > 0 && j0 > 1 ? [j0 - 1, j0] : [j0, min(ny, j0 + 1)]
    else
        [j0]
    end
    ni_sub = _col_mean(ni, js)
    bx_sub = _col_mean(bx, js)
    by_sub = _col_mean(by, js)
    bz_sub = _col_mean(bz, js)
    bmag_sub = sqrt.(bx_sub .^ 2 .+ by_sub .^ 2 .+ bz_sub .^ 2)

    # Bow-shock location: first upstream crossing of ni >= 1.35
    x_bs = NaN
    for i in 1:(nx - 1)
        xr[i] >= -spec.R_body_di && break
        if ni_sub[i] >= 1.35
            if i > 1 && ni_sub[i - 1] < 1.35
                frac = (1.35 - ni_sub[i - 1]) / max(ni_sub[i] - ni_sub[i - 1], 1.0e-12)
                x_bs = xr[i - 1] + frac * dx
            else
                x_bs = xr[i]
            end
            break
        end
    end

    # Magnetopause location (|B|/B_imf >= sqrt(2) * u_sw from inside out)
    b_mp_thresh = sqrt(2.0) * spec.u_sw
    x_mp_bmag = NaN
    for i in nx:-1:2
        xr[i] >= -spec.R_body_di && continue
        if bmag_sub[i] >= b_mp_thresh && bmag_sub[i - 1] < b_mp_thresh
            frac = (b_mp_thresh - bmag_sub[i - 1]) / max(bmag_sub[i] - bmag_sub[i - 1], 1.0e-12)
            x_mp_bmag = xr[i - 1] + frac * dx
            break
        end
    end

    # Magnetopause location via By sign reversal (southward IMF)
    x_mp_by = NaN
    if spec.imf_sign < 0.0
        for i in 2:nx
            xr[i] >= -spec.R_body_di && break
            if by_sub[i - 1] <= 0.0 && by_sub[i] > 0.0
                alpha = abs(by_sub[i - 1]) / max(1.0e-30, abs(by_sub[i - 1]) + abs(by_sub[i]))
                x_mp_by = xr[i - 1] + alpha * dx
            end
        end
    end

    shell_hi = spec.R_body_di + 3.0 * dx
    max_ni_sheath = 0.0
    max_B_sheath = 0.0
    epar_sq = 0.0
    rhoq_sq = 0.0
    n_sh = 0
    @inbounds for j in 1:ny, i in 1:nx
        r = hypot(xr[i], yr[j])
        bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
        if r > spec.R_collar_di
            ni[i, j] > max_ni_sheath && (max_ni_sheath = ni[i, j])
            r <= 18.0 * (spec.R_mp_di / 10.0) && bmag > max_B_sheath && (max_B_sheath = bmag)
        end
        if spec.R_body_di < r <= shell_hi
            n_sh += 1
            epar_sq += epar[i, j]^2
            rhoq_sq += rhoq[i, j]^2
        end
    end
    rms_epar = n_sh > 0 ? sqrt(epar_sq / n_sh) : NaN
    rms_rhoq = n_sh > 0 ? sqrt(rhoq_sq / n_sh) : NaN

    return (
        x_bs = x_bs,
        x_mp_bmag = x_mp_bmag,
        x_mp_by = x_mp_by,
        max_ni_sheath = max_ni_sheath,
        max_B_sheath = max_B_sheath,
        rms_Epar_shell = rms_epar,
        rms_rhoq_shell = rms_rhoq,
        subsolar = (xr = xr, ni = ni_sub, bmag = bmag_sub, by = by_sub),
    )
end

"""
    extract_gem_metrics(res::BenchmarkResult, spec::GemReconnectionSpec)

Compute GEM reconnection diagnostics (`delta_psi_max`, `E_R_peak`, `max_abs_bz`,
`quadrupole_score`) from `res`.
"""
function extract_gem_metrics(
        res::LingXiaoBase.BenchmarkResult,
        spec::LingXiaoBase.GemReconnectionSpec,
    )
    delta_psi = get(res.timeseries, "delta_psi", Float64[])
    t = get(res.timeseries, "t", Float64[])
    er_ts = get(res.timeseries, "E_R", Float64[])

    delta_psi_max = isempty(delta_psi) ? NaN : maximum(delta_psi) - delta_psi[1]
    e_r_peak = if !isempty(er_ts)
        maximum(abs, er_ts)
    elseif length(delta_psi) >= 2 && length(t) == length(delta_psi)
        rates = [(delta_psi[i] - delta_psi[i - 1]) / max(t[i] - t[i - 1], 1.0e-12) for i in 2:length(t)]
        maximum(rates)
    else
        NaN
    end

    bz = get(res.fields, "bz", zeros(Float64, 0, 0))
    max_abs_bz = isempty(bz) ? 0.0 : maximum(abs, bz)
    quad_score = NaN
    if !isempty(bz) && haskey(res.coords, "x") && haskey(res.coords, "y")
        xr = res.coords["x"]
        yr = res.coords["y"]
        xm = 0.5 * (xr[1] + xr[end])
        ym = 0.5 * (yr[1] + yr[end])
        acc = 0.0
        norm_acc = 0.0
        @inbounds for j in eachindex(yr), i in eachindex(xr)
            s = sign((xr[i] - xm) * (yr[j] - ym))
            acc += s * bz[i, j]
            norm_acc += abs(bz[i, j])
        end
        quad_score = norm_acc > 0.0 ? abs(acc) / norm_acc : 0.0
    end
    return (
        delta_psi_max = delta_psi_max,
        E_R_peak = e_r_peak,
        max_abs_bz = max_abs_bz,
        quadrupole_score = quad_score,
    )
end

function _dft2d_bench(A::AbstractMatrix{Float64})::Matrix{ComplexF64}
    nx, ny = size(A)
    Wx = [cis(-2π * (k - 1) * (j - 1) / nx) for k in 1:nx, j in 1:nx]
    Wy = [cis(-2π * (k - 1) * (j - 1) / ny) for k in 1:ny, j in 1:ny]
    return (Wx * Float64.(A) * transpose(Wy)) ./ (nx * ny)
end

"""
    extract_orszag_tang_metrics(res::BenchmarkResult, spec::OrszagTang2DSpec)

Extract peak current density `max_abs_jz`, out-of-plane `rms_bz_fluct`, `rms_epar`,
omnidirectional magnetic power spectrum `(k_bins, P_B)`, and `high_k_fraction`.
"""
function extract_orszag_tang_metrics(
        res::LingXiaoBase.BenchmarkResult,
        spec::LingXiaoBase.OrszagTang2DSpec,
    )
    bx = get(res.fields, "bx", zeros(Float64, 0, 0))
    by = get(res.fields, "by", zeros(Float64, 0, 0))
    bz = get(res.fields, "bz", zeros(Float64, 0, 0))
    jz = get(res.fields, "jz", zeros(Float64, 0, 0))
    epar = get(res.fields, "epar", zeros(Float64, 0, 0))

    nx, ny = size(bx)
    if isempty(jz) && nx >= 3 && ny >= 3 && haskey(res.coords, "x") && haskey(res.coords, "y")
        xr = res.coords["x"]
        yr = res.coords["y"]
        dx = abs(xr[2] - xr[1])
        dy = abs(yr[2] - yr[1])
        jz_comp = Matrix{Float64}(undef, nx, ny)
        @inbounds for j in 1:ny, i in 1:nx
            ip = i == nx ? 1 : i + 1
            im = i == 1 ? nx : i - 1
            jp = j == ny ? 1 : j + 1
            jm = j == 1 ? ny : j - 1
            jz_comp[i, j] = (by[ip, j] - by[im, j]) / (2.0 * dx) - (bx[i, jp] - bx[i, jm]) / (2.0 * dy)
        end
        jz = jz_comp
    end
    max_abs_jz = isempty(jz) ? NaN : maximum(abs, jz)

    rms_bz_fluct = if !isempty(bz)
        bz_mean = sum(bz) / length(bz)
        sqrt(sum(abs2, bz .- bz_mean) / length(bz))
    else
        NaN
    end
    rms_epar = isempty(epar) ? NaN : sqrt(sum(abs2, epar) / length(epar))

    k_bins = Float64[]
    p_bins = Float64[]
    high_k_fraction = NaN
    if nx >= 4 && ny >= 4 && size(by) == (nx, ny)
        bz_fluc = isempty(bz) ? zeros(Float64, nx, ny) : (bz .- (sum(bz) / length(bz)))
        fbx = _dft2d_bench(bx)
        fby = _dft2d_bench(by)
        fbz = _dft2d_bench(bz_fluc)
        dk = 2π / spec.L_di
        kmax = div(min(nx, ny), 2)
        for ik in 1:kmax
            k_lo = (ik - 0.5) * dk
            k_hi = (ik + 0.5) * dk
            acc = 0.0
            for iy in 1:ny, ix in 1:nx
                kx_i = (ix - 1 <= nx ÷ 2 ? ix - 1 : ix - 1 - nx) * dk
                ky_i = (iy - 1 <= ny ÷ 2 ? iy - 1 : iy - 1 - ny) * dk
                kmag = hypot(kx_i, ky_i)
                if k_lo <= kmag < k_hi
                    acc += abs2(fbx[ix, iy]) + abs2(fby[ix, iy]) + abs2(fbz[ix, iy])
                end
            end
            if acc > 0.0
                push!(k_bins, ik * dk)
                push!(p_bins, acc / dk)
            end
        end
        if !isempty(p_bins)
            tot_p = sum(p_bins)
            hi_p = sum(p_bins[i] for i in eachindex(k_bins) if k_bins[i] > 2.5 * dk; init = 0.0)
            high_k_fraction = tot_p > 0.0 ? hi_p / tot_p : 0.0
        end
    end

    j0 = ny >= 1 ? max(1, div(ny + 1, 2)) : 1
    midplane_by = (nx > 0 && ny >= j0) ? vec(by[:, j0]) : Float64[]

    return (
        max_abs_jz = max_abs_jz,
        rms_bz_fluct = rms_bz_fluct,
        rms_epar = rms_epar,
        k_bins = k_bins,
        P_B = p_bins,
        high_k_fraction = high_k_fraction,
        midplane_by = midplane_by,
    )
end

"""
    extract_landau_metrics(res::BenchmarkResult, spec::LandauDamping1DSpec)

Extract oscillation frequency `omega_r`, damping rate `gamma`, and final/initial
amplitude ratio from a 1D electrostatic Landau damping benchmark result.
"""
function extract_landau_metrics(
        res::LingXiaoBase.BenchmarkResult,
        spec::LingXiaoBase.LandauDamping1DSpec,
    )
    t = get(res.timeseries, "t", Float64[])
    ex_k1 = get(res.timeseries, "Ex_k1_re", Float64[])
    if length(t) >= 4 && length(ex_k1) == length(t)
        return extract_wave_frequency(t, ex_k1)
    elseif length(t) >= 4 && haskey(res.timeseries, "Ex_max") && length(res.timeseries["Ex_max"]) == length(t)
        exm = abs.(res.timeseries["Ex_max"])
        peaks = Int[]
        if exm[1] > exm[2] && exm[1] > 1.0e-12
            push!(peaks, 1)
        end
        for i in 2:(length(exm) - 1)
            if exm[i] > exm[i - 1] && exm[i] >= exm[i + 1] && exm[i] > 1.0e-12
                push!(peaks, i)
            end
        end
        omega_r = length(peaks) >= 2 ? π * (length(peaks) - 1) / max(t[peaks[end]] - t[peaks[1]], 1.0e-12) : NaN
        int_p = filter(>(1), peaks)
        fit_idx = length(int_p) >= 3 ? int_p : peaks
        gamma = length(fit_idx) >= 2 ? fit_exponential_mode(t[fit_idx], exm[fit_idx]).rate : NaN
        return (omega_r = omega_r, gamma = gamma, amp_ratio = exm[end] / max(exm[1], 1.0e-30))
    else
        return (omega_r = NaN, gamma = NaN, amp_ratio = NaN)
    end
end

"""
    extract_two_stream_metrics(res::BenchmarkResult, spec::TwoStream1DSpec)

Extract initial/peak electrostatic energy (`WE_init`, `WE_max`, `growth_factor`),
saturation time `t_sat`, and linear exponential growth rate `gamma` (where `E ~ exp(gamma * t)`).
"""
function extract_two_stream_metrics(
        res::LingXiaoBase.BenchmarkResult,
        spec::LingXiaoBase.TwoStream1DSpec,
    )
    t = get(res.timeseries, "t", Float64[])
    we = get(res.timeseries, "W_E", Float64[])
    if length(t) < 4 || length(we) != length(t)
        return (WE_init = NaN, WE_max = NaN, t_sat = NaN, growth_factor = NaN, gamma = NaN, r2 = NaN)
    end
    we_init = we[1]
    idx_max = argmax(we)
    we_max = we[idx_max]
    t_sat = t[idx_max]
    growth_factor = we_max / max(we_init, 1.0e-30)

    lo_thresh = max(1.5 * we_init, 1.0e-4 * we_max)
    hi_thresh = 0.45 * we_max
    mask = [(i <= idx_max) && (we[i] >= lo_thresh) && (we[i] <= hi_thresh) && (t[i] > 0.5) for i in eachindex(t)]
    if count(mask) < 4
        mask = [(i <= idx_max) && (t[i] >= 0.15 * t_sat) && (t[i] <= 0.75 * t_sat) && (we[i] > 0.0) for i in eachindex(t)]
    end
    fit = if count(mask) >= 3
        fit_exponential_mode(t[mask], sqrt.(max.(we[mask], 1.0e-30)))
    else
        (rate = NaN, r2 = NaN, n_pts = 0)
    end
    return (
        WE_init = we_init,
        WE_max = we_max,
        t_sat = t_sat,
        growth_factor = growth_factor,
        gamma = fit.rate,
        r2 = fit.r2,
    )
end

"""
    extract_lunar_wake_metrics(res::BenchmarkResult, spec::LunarWake2DSpec)

Extract dayside absorption/density ceiling, wake cavity minimum `ni_wake_min`,
diamagnetic wake `by_wake_max`, flank `rms_epar_wake`, and 1D wake cuts from `res`.
"""
function extract_lunar_wake_metrics(
        res::LingXiaoBase.BenchmarkResult,
        spec::LingXiaoBase.LunarWake2DSpec,
    )
    xr = res.coords["x"]
    yr = res.coords["y"]
    ni = res.fields["ni"]
    bx = res.fields["bx"]
    by = res.fields["by"]
    bz = res.fields["bz"]
    epar = get(res.fields, "epar", zeros(Float64, size(ni)))

    nx, ny = size(ni)
    dx = nx >= 2 ? abs(xr[2] - xr[1]) : 1.0

    ni_dayside_max = -Inf
    ni_wake_min = Inf
    by_wake_max = 0.0
    epar_sq = 0.0
    n_epar = 0

    wake_x_hi = min(xr[end] - dx, spec.x_body_di + 3.5 * spec.R_body_di)
    @inbounds for j in 1:ny, i in 1:nx
        x = xr[i]
        y = yr[j]
        dy_b = abs(y - spec.y_body_di)
        if x >= xr[1] + dx && x <= spec.x_body_di - 1.05 * spec.R_body_di && dy_b <= 0.6 * spec.R_body_di
            ni[i, j] > ni_dayside_max && (ni_dayside_max = ni[i, j])
        end
        if x >= spec.x_body_di + 1.15 * spec.R_body_di && x <= wake_x_hi && dy_b <= 0.6 * spec.R_body_di
            ni[i, j] < ni_wake_min && (ni_wake_min = ni[i, j])
            bmag = sqrt(bx[i, j]^2 + by[i, j]^2 + bz[i, j]^2)
            bmag > by_wake_max && (by_wake_max = bmag)
        end
        if x > spec.x_body_di && 0.5 * spec.R_body_di <= dy_b <= 2.5 * spec.R_body_di
            epar_sq += epar[i, j]^2
            n_epar += 1
        end
    end
    isfinite(ni_dayside_max) || (ni_dayside_max = NaN)
    isfinite(ni_wake_min) || (ni_wake_min = NaN)
    rms_epar_wake = n_epar > 0 ? sqrt(epar_sq / n_epar) : NaN

    j0 = argmin(abs.(yr .- spec.y_body_di))
    js = if ny >= 2 && abs(yr[j0] - spec.y_body_di) > 0.1 * abs(yr[2] - yr[1])
        yr[j0] > spec.y_body_di && j0 > 1 ? [j0 - 1, j0] : [j0, min(ny, j0 + 1)]
    else
        [j0]
    end
    ni_axis = _col_mean(ni, js)

    x_cut = min(xr[end] - dx, spec.x_body_di + 2.5 * spec.R_body_di)
    i_cut = argmin(abs.(xr .- x_cut))
    ni_wake_y = Float64.(vec(ni[i_cut, :]))

    return (
        ni_dayside_max = ni_dayside_max,
        ni_wake_min = ni_wake_min,
        by_wake_max = by_wake_max,
        rms_epar_wake = rms_epar_wake,
        axis_x = (xr = xr, ni = ni_axis),
        wake_y = (yr = yr, ni = ni_wake_y),
    )
end

# ------------------------------------------------------------------------------
# Universal Invariants & Tiered Contract Evaluation
# ------------------------------------------------------------------------------

function _check_finiteness_and_conservation!(
        checks::Vector{CheckResult},
        res::LingXiaoBase.BenchmarkResult;
        energy_rtol::Float64 = 0.05,
        divb_tol::Float64 = 1.0e-2,
        check_positivity::Bool = true,
    )
    all_finite = true
    for (_, arr) in res.fields
        if !all(isfinite, arr)
            all_finite = false
            break
        end
    end
    if all_finite
        for (_, v) in res.timeseries
            if !all(isfinite, v)
                all_finite = false
                break
            end
        end
    end
    _push_check!(
        checks, "finiteness", :invariant, all_finite,
        all_finite ? 1.0 : 0.0, "all finite",
        all_finite ? "All fields and timeseries finite" : "NaN/Inf detected in output",
    )

    if check_positivity && haskey(res.fields, "ni") && !isempty(res.fields["ni"])
        min_ni = minimum(res.fields["ni"])
        _push_check!(
            checks, "positivity_ni", :invariant, min_ni > 0.0,
            min_ni, "> 0", "min(ni) = $(_fmt_num(min_ni))",
        )
    end

    if haskey(res.timeseries, "total_energy") && length(res.timeseries["total_energy"]) >= 2
        te = res.timeseries["total_energy"]
        if all(isfinite, te)
            c = check_conservation(te; rtol = energy_rtol, atol = 1.0e-10)
            _push_check!(
                checks, "energy_conservation", :invariant, c.passed,
                c.max_rel_drift, "<= $(_fmt_num(energy_rtol, 3))",
                "max rel energy drift = $(_fmt_num(c.max_rel_drift, 3))",
            )
        else
            _push_check!(
                checks, "energy_conservation", :invariant, false,
                NaN, "<= $(_fmt_num(energy_rtol, 3))",
                "non-finite values in total_energy timeseries",
            )
        end
    end

    if haskey(res.metrics, "max_divB")
        db = res.metrics["max_divB"]
        _push_check!(
            checks, "divB_bound", :invariant, isfinite(db) && db <= divb_tol,
            db, "<= $(_fmt_num(divb_tol, 3))",
            "max|div B| = $(_fmt_num(db, 3))",
        )
    end
    return checks
end

"""
    evaluate_contract(spec::AbstractBenchmarkSpec, res::BenchmarkResult) -> Vector{CheckResult}

Evaluate universal invariants and physics-hierarchy (`ModelTier`) theoretical
expectations for `res` against canonical specification `spec`.
"""
function evaluate_contract(
        spec::LingXiaoBase.CircularAlfvenSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.05)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = alfven_whistler_theory(spec, tier)

    t = get(res.timeseries, "t", Float64[])
    re = get(res.timeseries, "B_k1_re", Float64[])
    imv = get(res.timeseries, "B_k1_im", zeros(Float64, length(re)))
    if length(t) >= 4 && length(re) == length(t)
        w = extract_wave_frequency(t, re, imv)
        tol_w = spec.profile === :smoke ? 0.15 : 0.05
        rel_err = isfinite(w.omega_r) ? abs(w.omega_r - th.omega_r) / max(th.omega_r, 1.0e-12) : Inf
        _push_check!(
            checks, "alfven_omega_r", :theory, rel_err <= tol_w,
            w.omega_r, "$(_fmt_num(th.omega_r)) ± $(round(Int, 100 * tol_w))%",
            "measured ω_r = $(_fmt_num(w.omega_r)) vs theory $(_fmt_num(th.omega_r)) ($(th.source))",
        )
        if isfinite(w.amp_ratio)
            _push_check!(
                checks, "alfven_amplitude", :invariant, 0.70 <= w.amp_ratio <= 1.25,
                w.amp_ratio, "[0.70, 1.25]",
                "|B_k1(end)|/|B_k1(0)| = $(_fmt_num(w.amp_ratio))",
            )
        end
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.WhistlerWaveSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.05)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = alfven_whistler_theory(spec, tier)

    t = get(res.timeseries, "t", Float64[])
    re = get(res.timeseries, "B_k1_re", Float64[])
    imv = get(res.timeseries, "B_k1_im", zeros(Float64, length(re)))
    if length(t) >= 4 && length(re) == length(t)
        w = extract_wave_frequency(t, re, imv)
        tol_w = spec.profile === :smoke ? 0.18 : 0.08
        rel_err = isfinite(w.omega_r) ? abs(w.omega_r - th.omega_r) / max(th.omega_r, 1.0e-12) : Inf
        _push_check!(
            checks, "whistler_omega_r", :theory, rel_err <= tol_w,
            w.omega_r, "$(_fmt_num(th.omega_r)) ± $(round(Int, 100 * tol_w))%",
            "measured ω_r = $(_fmt_num(w.omega_r)) vs theory $(_fmt_num(th.omega_r)) ($(th.source))",
        )
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.IawLandauSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.05)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    eff_eg = haskey(res.params, "electron_gamma") ? Float64(res.params["electron_gamma"]) : spec.electron_gamma
    eff_spec = LingXiaoBase.IawLandauSpec(;
        profile = spec.profile,
        k_di = spec.k_di,
        amp = spec.amp,
        Te_over_Ti = spec.Te_over_Ti,
        beta_i = spec.beta_i,
        electron_gamma = eff_eg,
        standing = spec.standing,
        mi_me = spec.mi_me,
        va_over_c = spec.va_over_c,
        t_end_wci = spec.t_end_wci,
    )
    th = iaw_theory(eff_spec, tier)

    t = get(res.timeseries, "t", Float64[])
    nk1 = get(res.timeseries, "n_k1_re", Float64[])
    if length(t) >= 4 && length(nk1) == length(t)
        w = extract_wave_frequency(t, nk1)
        tol_w = spec.profile === :smoke ? 0.20 : 0.10
        rel_err = isfinite(w.omega_r) ? abs(w.omega_r - th.omega_r) / max(th.omega_r, 1.0e-12) : Inf
        _push_check!(
            checks, "iaw_omega_r", :theory, rel_err <= tol_w,
            w.omega_r, "$(_fmt_num(th.omega_r)) ± $(round(Int, 100 * tol_w))%",
            "measured ω_r = $(_fmt_num(w.omega_r)) vs theory $(_fmt_num(th.omega_r)) ($(th.source))",
        )
        if th.source === :fluid_acoustic
            # Ideal / 5M fluids should have essentially zero Landau damping
            amp_ok = isfinite(w.gamma) ? abs(w.gamma) <= 0.03 : (isfinite(w.amp_ratio) && w.amp_ratio >= 0.85)
            _push_check!(
                checks, "iaw_undamped_fluid", :theory, amp_ok,
                isfinite(w.gamma) ? w.gamma : w.amp_ratio, "γ ≈ 0",
                "fluid IAW damping γ = $(_fmt_num(w.gamma)) (amp_ratio=$(_fmt_num(w.amp_ratio, 3)))",
            )
        elseif th.source === :kinetic_landau && isfinite(w.gamma)
            tol_g = spec.profile === :smoke ? 0.08 : 0.04
            g_ok = abs(w.gamma - th.gamma) <= tol_g
            _push_check!(
                checks, "iaw_landau_gamma", :theory, g_ok,
                w.gamma, "$(_fmt_num(th.gamma)) ± $(_fmt_num(tol_g, 2))",
                "measured γ = $(_fmt_num(w.gamma)) vs kinetic Landau $(_fmt_num(th.gamma))",
            )
        end
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.PcaiSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.05)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = pcai_theory(spec, tier)

    t = get(res.timeseries, "t", Float64[])
    wb = get(res.timeseries, "W_Bperp", Float64[])
    anis = get(res.timeseries, "Tperp_Tpar", Float64[])

    if th.source === :isotropic_stable
        if !isempty(wb)
            max_wb = maximum(wb)
            _push_check!(
                checks, "pcai_ideal_stable", :theory, max_wb <= max(1.0e-3, 5.0 * wb[1]),
                max_wb, "no instability growth",
                "isotropic fluid max W_Bperp = $(_fmt_num(max_wb, 3))",
            )
        end
    elseif th.source === :aniso_fluid_relaxation
        if length(anis) >= 2
            relaxed = anis[end] < anis[1]
            _push_check!(
                checks, "pcai_aniso_relaxation", :theory, relaxed,
                anis[end], "< $(_fmt_num(anis[1], 3))",
                "Tperp/Tpar relaxed $(_fmt_num(anis[1], 3)) -> $(_fmt_num(anis[end], 3))",
            )
        end
    elseif length(t) >= 4 && length(wb) == length(t)
        # Note W_Bperp ~ B_perp^2 grows at 2 * gamma
        t_hi = spec.profile === :smoke ? t[end] : min(t[end], 25.0)
        fit = fit_exponential_mode(t, sqrt.(max.(wb, 1.0e-30)); t_min = min(3.0, 0.2 * t[end]), t_max = t_hi)
        if spec.profile === :smoke
            grew = wb[end] > wb[1]
            _push_check!(
                checks, "pcai_smoke_growth", :theory, grew && (!isfinite(fit.rate) || fit.rate > 0.02),
                fit.rate, "> 0.02 (theory $(_fmt_num(th.gamma)))",
                "smoke W_Bperp: $(_fmt_num(wb[1], 3)) -> $(_fmt_num(wb[end], 3)), γ ≈ $(_fmt_num(fit.rate))",
            )
        else
            tol_g = 0.05
            g_ok = isfinite(fit.rate) && abs(fit.rate - th.gamma) <= tol_g
            _push_check!(
                checks, "pcai_growth_rate", :theory, g_ok,
                fit.rate, "$(_fmt_num(th.gamma)) ± $(_fmt_num(tol_g, 2))",
                "measured γ = $(_fmt_num(fit.rate)) vs PlasmaBO $(_fmt_num(th.gamma)) (R²=$(_fmt_num(fit.r2, 3)))",
            )
            if !isempty(anis)
                _push_check!(
                    checks, "pcai_anisotropy_relaxed", :theory, anis[end] < 0.85 * anis[1],
                    anis[end], "< $(_fmt_num(0.85 * anis[1], 3)) (marginal ~ $(_fmt_num(th.A_marginal, 3)))",
                    "final Tperp/Tpar = $(_fmt_num(anis[end], 3))",
                )
            end
        end
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.BrioWuShockSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.08)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = brio_wu_theory(spec, tier)

    if haskey(res.fields, "ni") && haskey(res.coords, "x")
        ni = vec(res.fields["ni"])
        xr = res.coords["x"]
        nmin, nmax = extrema(ni)
        _push_check!(
            checks, "brio_wu_density_bounds", :invariant,
            nmin >= th.rho_min_floor && nmax <= th.rho_max_ceiling,
            nmax, "[$(_fmt_num(th.rho_min_floor, 3)), $(_fmt_num(th.rho_max_ceiling, 3))]",
            "density range [$(_fmt_num(nmin, 3)), $(_fmt_num(nmax, 3))]",
        )
        mid = length(xr) ÷ 2
        left_ok = abs(ni[1] - spec.rho_L) < 0.05
        right_ok = abs(ni[end] - spec.rho_R) < 0.05
        _push_check!(
            checks, "brio_wu_boundary_states", :invariant, left_ok && right_ok,
            ni[mid], "left=1.0, right=0.125",
            "n(x_lo)=$(_fmt_num(ni[1], 3)), n(x_mid)=$(_fmt_num(ni[mid], 3)), n(x_hi)=$(_fmt_num(ni[end], 3))",
        )
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.GemReconnectionSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.08)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = gem_reconnection_theory(spec, tier)
    gm = extract_gem_metrics(res, spec)

    if isfinite(gm.delta_psi_max)
        _push_check!(
            checks, "gem_reconnected_flux", :invariant, gm.delta_psi_max > 0.0,
            gm.delta_psi_max, "> 0", "Δψ_max = $(_fmt_num(gm.delta_psi_max))",
        )
    end
    if !th.expected_fast
        _push_check!(
            checks, "gem_ideal_hall_bz_null", :theory, gm.max_abs_bz <= 1.0e-3,
            gm.max_abs_bz, "<= 1e-3",
            "Ideal/Resistive max|Bz| = $(_fmt_num(gm.max_abs_bz, 3))",
        )
        if isfinite(gm.E_R_peak)
            _push_check!(
                checks, "gem_slow_rate", :theory, gm.E_R_peak <= th.E_R_max,
                gm.E_R_peak, "<= $(_fmt_num(th.E_R_max, 3))",
                "peak E_R = $(_fmt_num(gm.E_R_peak))",
            )
        end
    else
        if spec.profile === :physics && isfinite(gm.E_R_peak)
            _push_check!(
                checks, "gem_fast_rate", :theory, th.E_R_min <= gm.E_R_peak <= th.E_R_max,
                gm.E_R_peak, "[$(_fmt_num(th.E_R_min, 3)), $(_fmt_num(th.E_R_max, 3))]",
                "peak E_R = $(_fmt_num(gm.E_R_peak))",
            )
        end
        if th.expect_quadrupolar_bz
            _push_check!(
                checks, "gem_quadrupolar_bz", :theory, gm.max_abs_bz > 1.0e-3,
                gm.max_abs_bz, "> 1e-3",
                "Hall max|Bz| = $(_fmt_num(gm.max_abs_bz)) (quad_score=$(_fmt_num(gm.quadrupole_score, 3)))",
            )
        end
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.ScaledMagnetosphere2DSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; check_positivity = false)
    if haskey(res.fields, "ni") && !isempty(res.fields["ni"])
        ni = res.fields["ni"]
        min_global = minimum(ni)
        min_ext = min_global
        if haskey(res.coords, "x") && haskey(res.coords, "y")
            xr = res.coords["x"]
            yr = res.coords["y"]
            if ndims(ni) == 2 && size(ni, 1) == length(xr) && size(ni, 2) == length(yr)
                min_ext = Inf
                @inbounds for j in eachindex(yr), i in eachindex(xr)
                    if hypot(xr[i], yr[j]) > spec.R_body_di && ni[i, j] < min_ext
                        min_ext = ni[i, j]
                    end
                end
                isfinite(min_ext) || (min_ext = min_global)
            end
        end
        _push_check!(
            checks, "positivity_ni", :invariant,
            min_global >= 0.0 && min_ext > 0.0,
            min_ext, "min >= 0, ext > 0",
            "min_ext(ni) = $(_fmt_num(min_ext)), min_all(ni) = $(_fmt_num(min_global))",
        )
    end

    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = magnetosphere_theory(spec, tier)
    mm = extract_magnetosphere_metrics(res, spec)

    if spec.profile === :physics
        _push_check!(
            checks, "ms_x_bs", :theory,
            isfinite(mm.x_bs) && th.x_bs_range[1] <= mm.x_bs <= th.x_bs_range[2],
            mm.x_bs, "[$(_fmt_num(th.x_bs_range[1], 3)), $(_fmt_num(th.x_bs_range[2], 3))]",
            "bow shock x_bs = $(_fmt_num(mm.x_bs, 3)) d_i",
        )
    end
    _push_check!(
        checks, "ms_x_mp_bmag", :theory,
        isfinite(mm.x_mp_bmag) && th.x_mp_range[1] <= mm.x_mp_bmag <= th.x_mp_range[2],
        mm.x_mp_bmag, "[$(_fmt_num(th.x_mp_range[1], 3)), $(_fmt_num(th.x_mp_range[2], 3))]",
        "magnetopause x_mp(|B|) = $(_fmt_num(mm.x_mp_bmag, 3)) d_i (By-rev = $(_fmt_num(mm.x_mp_by, 3)) d_i)",
    )
    sheath_lo = spec.profile === :smoke ? 1.10 : th.max_ni_range[1]
    _push_check!(
        checks, "ms_max_ni_sheath", :theory,
        sheath_lo <= mm.max_ni_sheath <= th.max_ni_range[2],
        mm.max_ni_sheath, "[$(_fmt_num(sheath_lo, 3)), $(_fmt_num(th.max_ni_range[2], 3))]",
        "sheath max(ni/n0) = $(_fmt_num(mm.max_ni_sheath, 3))",
    )
    if !th.expect_epar
        _push_check!(
            checks, "ms_ideal_epar_null", :theory, mm.rms_Epar_shell <= 1.0e-5,
            mm.rms_Epar_shell, "<= 1e-5",
            "Ideal MHD shell rms(E_par) = $(_fmt_num(mm.rms_Epar_shell, 3))",
        )
    end
    if !th.expect_rhoq
        _push_check!(
            checks, "ms_quasineutral_rhoq_null", :theory, mm.rms_rhoq_shell <= 1.0e-5,
            mm.rms_rhoq_shell, "<= 1e-5",
            "quasineutral shell rms(rho_q) = $(_fmt_num(mm.rms_rhoq_shell, 3))",
        )
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.OrszagTang2DSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = orszag_tang_theory(spec, tier)
    _check_finiteness_and_conservation!(checks, res; energy_rtol = th.energy_rtol, divb_tol = th.divb_tol)
    om = extract_orszag_tang_metrics(res, spec)

    if isfinite(om.max_abs_jz)
        jz_lo = 0.5 * th.jz0_max
        _push_check!(
            checks, "ot_current_sheet", :theory, om.max_abs_jz >= jz_lo,
            om.max_abs_jz, ">= $(_fmt_num(jz_lo, 3))",
            "max|Jz| = $(_fmt_num(om.max_abs_jz, 3)) (initial peak $(_fmt_num(th.jz0_max, 3)))",
        )
    end
    if !th.expect_epar && isfinite(om.rms_epar)
        _push_check!(
            checks, "ot_ideal_epar_null", :theory, om.rms_epar <= 1.0e-4,
            om.rms_epar, "<= 1e-4",
            "Ideal MHD rms(E_par) = $(_fmt_num(om.rms_epar, 3))",
        )
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.LandauDamping1DSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.08, check_positivity = false)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    ge = haskey(res.params, "gamma_e") ? Float64(res.params["gamma_e"]) : 3.0
    th = landau_damping_theory(spec, tier; gamma_e = ge)
    lm = extract_landau_metrics(res, spec)

    if isfinite(lm.omega_r)
        tol_w = spec.profile === :smoke ? 0.15 : 0.06
        rel_err = abs(lm.omega_r - th.omega_r) / max(th.omega_r, 1.0e-12)
        _push_check!(
            checks, "landau_omega_r", :theory, rel_err <= tol_w,
            lm.omega_r, "$(_fmt_num(th.omega_r)) ± $(round(Int, 100 * tol_w))%",
            "measured ω_r = $(_fmt_num(lm.omega_r)) vs theory $(_fmt_num(th.omega_r)) ($(th.source))",
        )
    end
    if th.source === :bohm_gross_fluid && (isfinite(lm.gamma) || isfinite(lm.amp_ratio))
        amp_ok = isfinite(lm.gamma) ? abs(lm.gamma) <= 0.04 : (isfinite(lm.amp_ratio) && lm.amp_ratio >= 0.85)
        _push_check!(
            checks, "landau_undamped_fluid", :theory, amp_ok,
            isfinite(lm.gamma) ? lm.gamma : lm.amp_ratio, "|γ| <= 0.04",
            "fluid Bohm-Gross damping γ = $(_fmt_num(lm.gamma)) (amp_ratio=$(_fmt_num(lm.amp_ratio, 3)))",
        )
    elseif th.source === :vlasov_poisson && isfinite(lm.gamma)
        tol_g = spec.profile === :smoke ? 0.08 : 0.035
        g_ok = abs(lm.gamma - th.gamma) <= tol_g
        _push_check!(
            checks, "landau_gamma", :theory, g_ok,
            lm.gamma, "$(_fmt_num(th.gamma)) ± $(_fmt_num(tol_g, 2))",
            "measured γ = $(_fmt_num(lm.gamma)) vs Vlasov-Poisson $(_fmt_num(th.gamma))",
        )
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.TwoStream1DSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; energy_rtol = 0.10, check_positivity = false)
    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = two_stream_theory(spec, tier)
    tm = extract_two_stream_metrics(res, spec)

    if isfinite(tm.growth_factor)
        min_gf = spec.profile === :smoke ? 5.0 : 50.0
        _push_check!(
            checks, "two_stream_growth", :theory, tm.growth_factor >= min_gf,
            tm.growth_factor, ">= $(_fmt_num(min_gf, 2))",
            "W_E growth factor = $(_fmt_num(tm.growth_factor, 3)) (W_E: $(_fmt_num(tm.WE_init, 3)) -> $(_fmt_num(tm.WE_max, 3)) at t=$(_fmt_num(tm.t_sat, 3)))",
        )
    end
    if isfinite(tm.gamma)
        tol_g = spec.profile === :smoke ? 0.14 : 0.06
        g_ok = abs(tm.gamma - th.gamma) <= tol_g
        _push_check!(
            checks, "two_stream_gamma", :theory, g_ok,
            tm.gamma, "$(_fmt_num(th.gamma)) ± $(_fmt_num(tol_g, 2))",
            "measured γ = $(_fmt_num(tm.gamma)) vs Vlasov-Poisson $(_fmt_num(th.gamma)) (R²=$(_fmt_num(tm.r2, 3)))",
        )
    end
    return checks
end

function evaluate_contract(
        spec::LingXiaoBase.LunarWake2DSpec,
        res::LingXiaoBase.BenchmarkResult,
    )::Vector{CheckResult}
    checks = CheckResult[]
    _check_finiteness_and_conservation!(checks, res; check_positivity = false)
    if haskey(res.fields, "ni") && !isempty(res.fields["ni"])
        ni = res.fields["ni"]
        min_global = minimum(ni)
        _push_check!(
            checks, "positivity_ni", :invariant,
            min_global >= 0.0,
            min_global, ">= 0",
            "min(ni) = $(_fmt_num(min_global))",
        )
    end

    tier = LingXiaoBase.tier_from_symbol(res.tier)
    th = lunar_wake_theory(spec, tier)
    lm = extract_lunar_wake_metrics(res, spec)

    if isfinite(lm.ni_wake_min)
        _push_check!(
            checks, "lunar_wake_depletion", :theory, lm.ni_wake_min <= th.wake_min_ni_max,
            lm.ni_wake_min, "<= $(_fmt_num(th.wake_min_ni_max, 3))",
            "wake min(ni/n0) = $(_fmt_num(lm.ni_wake_min, 3))",
        )
    end
    if isfinite(lm.ni_dayside_max)
        _push_check!(
            checks, "lunar_no_bow_shock", :theory, lm.ni_dayside_max <= th.dayside_max_ni,
            lm.ni_dayside_max, "<= $(_fmt_num(th.dayside_max_ni, 3))",
            "dayside max(ni/n0) = $(_fmt_num(lm.ni_dayside_max, 3))",
        )
    end
    if isfinite(lm.by_wake_max)
        _push_check!(
            checks, "lunar_wake_diamagnetic_b", :theory, lm.by_wake_max >= th.wake_b_min,
            lm.by_wake_max, ">= $(_fmt_num(th.wake_b_min, 3))",
            "wake max|B| = $(_fmt_num(lm.by_wake_max, 3))",
        )
    end
    if !th.expect_epar_wake && isfinite(lm.rms_epar_wake)
        _push_check!(
            checks, "lunar_ideal_epar_null", :theory, lm.rms_epar_wake <= 1.0e-4,
            lm.rms_epar_wake, "<= 1e-4",
            "Ideal MHD wake flank rms(E_par) = $(_fmt_num(lm.rms_epar_wake, 3))",
        )
    end
    return checks
end

# ------------------------------------------------------------------------------
# Same-Equation Cross-Algorithm Parity Evaluation
# ------------------------------------------------------------------------------

function _interp_1d_vec(xs::Vector{Float64}, ys::Vector{Float64}, xq::Vector{Float64})::Vector{Float64}
    out = Vector{Float64}(undef, length(xq))
    nx = length(xs)
    for (k, x) in enumerate(xq)
        if x <= xs[1]
            out[k] = ys[1]
        elseif x >= xs[end]
            out[k] = ys[end]
        else
            hi = searchsortedfirst(xs, x)
            lo = hi - 1
            w = (x - xs[lo]) / max(xs[hi] - xs[lo], 1.0e-12)
            out[k] = (1.0 - w) * ys[lo] + w * ys[hi]
        end
    end
    return out
end

"""
    evaluate_parity(spec::AbstractBenchmarkSpec, res_a::BenchmarkResult, res_b::BenchmarkResult;
                    label_a="", label_b="") -> Vector{CheckResult}

Compare two runs from the same physical equation tier (e.g. `Fluid Ideal` vs `LBM`, or
`PIC Hybrid` vs `Boltz`/`BoltzX`) and return `:parity` [`CheckResult`](@ref) entries.
"""
function evaluate_parity(
        spec::LingXiaoBase.AbstractBenchmarkSpec,
        res_a::LingXiaoBase.BenchmarkResult,
        res_b::LingXiaoBase.BenchmarkResult;
        label_a::AbstractString = "$(res_a.solver):$(res_a.model)",
        label_b::AbstractString = "$(res_b.solver):$(res_b.model)",
    )::Vector{CheckResult}
    checks = CheckResult[]
    pair = "$(label_a) vs $(label_b)"

    if spec isa LingXiaoBase.ScaledMagnetosphere2DSpec
        ma = extract_magnetosphere_metrics(res_a, spec)
        mb = extract_magnetosphere_metrics(res_b, spec)
        if isfinite(ma.x_bs) && isfinite(mb.x_bs)
            dx_bs = abs(ma.x_bs - mb.x_bs)
            _push_check!(
                checks, "parity_x_bs ($pair)", :parity, dx_bs <= 4.0,
                dx_bs, "<= 4.0 d_i",
                "|x_bs_A - x_bs_B| = $(_fmt_num(dx_bs, 3)) ($(_fmt_num(ma.x_bs, 3)) vs $(_fmt_num(mb.x_bs, 3)))",
            )
        end
        if isfinite(ma.x_mp_bmag) && isfinite(mb.x_mp_bmag)
            dx_mp = abs(ma.x_mp_bmag - mb.x_mp_bmag)
            _push_check!(
                checks, "parity_x_mp ($pair)", :parity, dx_mp <= 2.0,
                dx_mp, "<= 2.0 d_i",
                "|x_mp_A - x_mp_B| = $(_fmt_num(dx_mp, 3)) ($(_fmt_num(ma.x_mp_bmag, 3)) vs $(_fmt_num(mb.x_mp_bmag, 3)))",
            )
        end
        # Subsolar profile L2 parity
        xq = collect(range(spec.x_lo_di + 2.0, -spec.R_body_di - 1.0; length = 40))
        nia = _interp_1d_vec(ma.subsolar.xr, ma.subsolar.ni, xq)
        nib = _interp_1d_vec(mb.subsolar.xr, mb.subsolar.ni, xq)
        rel_l2 = sqrt(sum((nia .- nib) .^ 2) / max(sum(nia .^ 2), 1.0e-12))
        _push_check!(
            checks, "parity_subsolar_ni_l2 ($pair)", :parity, rel_l2 <= 0.35,
            rel_l2, "<= 0.35",
            "subsolar n_i rel-L2 = $(_fmt_num(rel_l2, 3))",
        )
    elseif spec isa LingXiaoBase.BrioWuShockSpec &&
            haskey(res_a.fields, "ni") && haskey(res_b.fields, "ni")
        xq = collect(range(0.05 * spec.L_di, 0.95 * spec.L_di; length = 80))
        nia = _interp_1d_vec(res_a.coords["x"], vec(res_a.fields["ni"]), xq)
        nib = _interp_1d_vec(res_b.coords["x"], vec(res_b.fields["ni"]), xq)
        rel_l2 = sqrt(sum((nia .- nib) .^ 2) / max(sum(nia .^ 2), 1.0e-12))
        _push_check!(
            checks, "parity_brio_wu_ni_l2 ($pair)", :parity, rel_l2 <= 0.25,
            rel_l2, "<= 0.25",
            "Brio-Wu n_i rel-L2 = $(_fmt_num(rel_l2, 3))",
        )
    elseif (spec isa LingXiaoBase.CircularAlfvenSpec || spec isa LingXiaoBase.WhistlerWaveSpec) &&
            haskey(res_a.timeseries, "B_k1_re") && haskey(res_b.timeseries, "B_k1_re")
        wa = extract_wave_frequency(
            res_a.timeseries["t"], res_a.timeseries["B_k1_re"],
            get(res_a.timeseries, "B_k1_im", zeros(length(res_a.timeseries["t"]))),
        )
        wb = extract_wave_frequency(
            res_b.timeseries["t"], res_b.timeseries["B_k1_re"],
            get(res_b.timeseries, "B_k1_im", zeros(length(res_b.timeseries["t"]))),
        )
        if isfinite(wa.omega_r) && isfinite(wb.omega_r)
            rel_w = abs(wa.omega_r - wb.omega_r) / max(0.5 * (wa.omega_r + wb.omega_r), 1.0e-12)
            _push_check!(
                checks, "parity_omega_r ($pair)", :parity, rel_w <= 0.10,
                rel_w, "<= 10%",
                "|ω_A - ω_B|/ω = $(_fmt_num(rel_w, 3)) ($(_fmt_num(wa.omega_r)) vs $(_fmt_num(wb.omega_r)))",
            )
        end
    elseif spec isa LingXiaoBase.GemReconnectionSpec
        ga = extract_gem_metrics(res_a, spec)
        gb = extract_gem_metrics(res_b, spec)
        if isfinite(ga.delta_psi_max) && isfinite(gb.delta_psi_max) && max(ga.delta_psi_max, gb.delta_psi_max) > 0.0
            rel_psi = abs(ga.delta_psi_max - gb.delta_psi_max) / max(ga.delta_psi_max, gb.delta_psi_max)
            _push_check!(
                checks, "parity_delta_psi ($pair)", :parity, rel_psi <= 0.35,
                rel_psi, "<= 0.35",
                "Δψ_max rel diff = $(_fmt_num(rel_psi, 3)) ($(_fmt_num(ga.delta_psi_max)) vs $(_fmt_num(gb.delta_psi_max)))",
            )
        end
    elseif spec isa LingXiaoBase.OrszagTang2DSpec
        oa = extract_orszag_tang_metrics(res_a, spec)
        ob = extract_orszag_tang_metrics(res_b, spec)
        if isfinite(oa.max_abs_jz) && isfinite(ob.max_abs_jz) && max(oa.max_abs_jz, ob.max_abs_jz) > 0.0
            rel_jz = abs(oa.max_abs_jz - ob.max_abs_jz) / max(oa.max_abs_jz, ob.max_abs_jz)
            _push_check!(
                checks, "parity_ot_jz ($pair)", :parity, rel_jz <= 0.35,
                rel_jz, "<= 0.35",
                "max|Jz| rel diff = $(_fmt_num(rel_jz, 3)) ($(_fmt_num(oa.max_abs_jz, 3)) vs $(_fmt_num(ob.max_abs_jz, 3)))",
            )
        end
        if !isempty(oa.midplane_by) && !isempty(ob.midplane_by) &&
                haskey(res_a.coords, "x") && haskey(res_b.coords, "x")
            xq = collect(range(0.0, spec.L_di; length = 64))
            bya = _interp_1d_vec(res_a.coords["x"], oa.midplane_by, xq)
            byb = _interp_1d_vec(res_b.coords["x"], ob.midplane_by, xq)
            rel_l2 = sqrt(sum((bya .- byb) .^ 2) / max(sum(bya .^ 2), 1.0e-12))
            _push_check!(
                checks, "parity_ot_midplane_by_l2 ($pair)", :parity, rel_l2 <= 0.35,
                rel_l2, "<= 0.35",
                "midplane By rel-L2 = $(_fmt_num(rel_l2, 3))",
            )
        end
    elseif spec isa LingXiaoBase.LandauDamping1DSpec
        la = extract_landau_metrics(res_a, spec)
        lb = extract_landau_metrics(res_b, spec)
        if isfinite(la.omega_r) && isfinite(lb.omega_r)
            rel_w = abs(la.omega_r - lb.omega_r) / max(0.5 * (la.omega_r + lb.omega_r), 1.0e-12)
            _push_check!(
                checks, "parity_landau_omega ($pair)", :parity, rel_w <= 0.10,
                rel_w, "<= 0.10",
                "|ω_A - ω_B|/ω = $(_fmt_num(rel_w, 3)) ($(_fmt_num(la.omega_r)) vs $(_fmt_num(lb.omega_r)))",
            )
        end
        if isfinite(la.gamma) && isfinite(lb.gamma)
            dg = abs(la.gamma - lb.gamma)
            _push_check!(
                checks, "parity_landau_gamma ($pair)", :parity, dg <= 0.06,
                dg, "<= 0.06",
                "|γ_A - γ_B| = $(_fmt_num(dg, 3)) ($(_fmt_num(la.gamma)) vs $(_fmt_num(lb.gamma)))",
            )
        end
    elseif spec isa LingXiaoBase.TwoStream1DSpec
        ta = extract_two_stream_metrics(res_a, spec)
        tb = extract_two_stream_metrics(res_b, spec)
        if isfinite(ta.gamma) && isfinite(tb.gamma) && max(ta.gamma, tb.gamma) > 0.0
            rel_g = abs(ta.gamma - tb.gamma) / max(ta.gamma, tb.gamma)
            _push_check!(
                checks, "parity_twostream_gamma ($pair)", :parity, rel_g <= 0.25,
                rel_g, "<= 0.25",
                "γ rel diff = $(_fmt_num(rel_g, 3)) ($(_fmt_num(ta.gamma)) vs $(_fmt_num(tb.gamma)))",
            )
        end
        if isfinite(ta.WE_max) && isfinite(tb.WE_max) && max(ta.WE_max, tb.WE_max) > 0.0
            rel_we = abs(ta.WE_max - tb.WE_max) / max(ta.WE_max, tb.WE_max)
            _push_check!(
                checks, "parity_twostream_we_max ($pair)", :parity, rel_we <= 0.45,
                rel_we, "<= 0.45",
                "W_E,max rel diff = $(_fmt_num(rel_we, 3)) ($(_fmt_num(ta.WE_max)) vs $(_fmt_num(tb.WE_max)))",
            )
        end
    elseif spec isa LingXiaoBase.LunarWake2DSpec
        la = extract_lunar_wake_metrics(res_a, spec)
        lb = extract_lunar_wake_metrics(res_b, spec)
        if isfinite(la.ni_wake_min) && isfinite(lb.ni_wake_min)
            dn = abs(la.ni_wake_min - lb.ni_wake_min)
            _push_check!(
                checks, "parity_lunar_wake_min ($pair)", :parity, dn <= 0.30,
                dn, "<= 0.30",
                "|ni_min_A - ni_min_B| = $(_fmt_num(dn, 3)) ($(_fmt_num(la.ni_wake_min, 3)) vs $(_fmt_num(lb.ni_wake_min, 3)))",
            )
        end
        yq = collect(range(-spec.y_half_di + 0.2, spec.y_half_di - 0.2; length = 48))
        nya = _interp_1d_vec(la.wake_y.yr, la.wake_y.ni, yq)
        nyb = _interp_1d_vec(lb.wake_y.yr, lb.wake_y.ni, yq)
        rel_l2 = sqrt(sum((nya .- nyb) .^ 2) / max(sum(nya .^ 2), 1.0e-12))
        _push_check!(
            checks, "parity_lunar_wake_profile_l2 ($pair)", :parity, rel_l2 <= 0.35,
            rel_l2, "<= 0.35",
            "wake ni(y) rel-L2 = $(_fmt_num(rel_l2, 3))",
        )
    end
    return checks
end
