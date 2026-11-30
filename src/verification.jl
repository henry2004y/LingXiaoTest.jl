# ==============================================================================
# Shared Verification Helpers: MMS Convergence, Conservation & Zero-Alloc Tests
# ==============================================================================

"""
    mms_convergence_rate(hs::AbstractVector{<:Real}, errs::AbstractVector{<:Real}) -> Float64

Compute the empirical order of convergence as the ordinary least-squares slope of
`log.(errs)` versus `log.(hs)`. Requires `length(hs) == length(errs) >= 2` with
strictly positive, finite step sizes `hs` and errors `errs`.
"""
function mms_convergence_rate(hs::AbstractVector{<:Real}, errs::AbstractVector{<:Real})::Float64
    n = length(hs)
    n == length(errs) || throw(DimensionMismatch("length(hs) == $n != length(errs) == $(length(errs))"))
    n >= 2 || throw(ArgumentError("mms_convergence_rate requires at least 2 points, got $n"))

    lx = Vector{Float64}(undef, n)
    ly = Vector{Float64}(undef, n)
    for i in 1:n
        h = Float64(hs[i])
        e = Float64(errs[i])
        (isfinite(h) && h > 0.0) || throw(ArgumentError("hs[$i] must be positive and finite, got $h"))
        (isfinite(e) && e > 0.0) || throw(ArgumentError("errs[$i] must be positive and finite, got $e"))
        lx[i] = log(h)
        ly[i] = log(e)
    end

    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = 0.0
    sxy = 0.0
    for i in 1:n
        dx = lx[i] - mx
        sxx += dx * dx
        sxy += dx * (ly[i] - my)
    end
    sxx > 0.0 || throw(ArgumentError("hs must contain at least two distinct step sizes"))
    return sxy / sxx
end

"""
    verify_convergence_order(hs, errs; expected_order, atol = 0.25)

Check that the empirical [`mms_convergence_rate`](@ref) matches `expected_order`
within `atol`. Returns `(; passed, rate, expected_order)`.
"""
function verify_convergence_order(
        hs::AbstractVector{<:Real},
        errs::AbstractVector{<:Real};
        expected_order::Real,
        atol::Real = 0.25,
    )
    tol = Float64(atol)
    tol >= 0.0 || throw(ArgumentError("atol must be non-negative, got $tol"))
    rate = mms_convergence_rate(hs, errs)
    exp_ord = Float64(expected_order)
    passed = abs(rate - exp_ord) <= tol
    return (; passed, rate, expected_order = exp_ord)
end

"""
    check_conservation(vals::AbstractVector{<:Real}; rtol = 1e-6, atol = 1e-12)

Check conservation of scalar time series `vals` relative to `first(vals)`.
Returns `(; passed, max_abs_drift, max_rel_drift)`.
"""
function check_conservation(
        vals::AbstractVector{<:Real};
        rtol::Real = 1.0e-6,
        atol::Real = 1.0e-12,
    )
    !isempty(vals) || throw(ArgumentError("vals must be non-empty"))
    rt = Float64(rtol)
    at = Float64(atol)
    (rt >= 0.0 && at >= 0.0) || throw(ArgumentError("tolerances must be non-negative"))

    ref = Float64(first(vals))
    isfinite(ref) || throw(ArgumentError("vals[1] must be finite, got $ref"))
    max_abs_drift = 0.0
    for (idx, raw) in enumerate(vals)
        v = Float64(raw)
        isfinite(v) || throw(ArgumentError("vals[$idx] must be finite, got $v"))
        d = abs(v - ref)
        d > max_abs_drift && (max_abs_drift = d)
    end
    max_rel_drift = abs(ref) > 0.0 ? (max_abs_drift / abs(ref)) : 0.0
    passed = (max_abs_drift <= at) || (abs(ref) > 0.0 && max_rel_drift <= rt)
    return (; passed, max_abs_drift, max_rel_drift)
end

"""
    @test_zero_alloc expr

Warm up `expr` once and assert `@test (@allocated expr) == 0`.
"""
macro test_zero_alloc(ex)
    return quote
        local _f = () -> ($(esc(ex)); nothing)
        _f()
        @test (@allocated _f()) == 0
    end
end
