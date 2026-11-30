# ==============================================================================
# GPU Verification & Emulation Helpers
# ==============================================================================

@inline function _default_parity_tols(::Type{T}) where {T}
    if T === Float32 || T === ComplexF32
        return (1.0e-5, 1.0e-5)
    end
    return (1.0e-12, 1.0e-12)
end

@inline function _parity_check_number(a::Number, b::Number, rt::Float64, at::Float64)
    if !(isfinite(a) && isfinite(b))
        return (false, Inf, Inf)
    end
    err = Float64(abs(a - b))
    ref = max(Float64(abs(a)), Float64(abs(b)))
    rel = ref > 0.0 ? err / ref : 0.0
    ok = (err <= at) || (ref > 0.0 && err <= rt * ref)
    return (ok, err, rel)
end

function _resolve_parity_tols(::Type{T}, rtol, atol) where {T}
    def_rt, def_at = _default_parity_tols(T)
    rt = rtol === nothing ? def_rt : Float64(rtol)
    at = atol === nothing ? def_at : Float64(atol)
    (rt >= 0.0 && at >= 0.0) || throw(ArgumentError("tolerances must be non-negative"))
    return (rt, at)
end

"""
    verify_ka_cpu_parity(cpu_val, gpu_val; rtol = nothing, atol = nothing)

Verify numerical parity between a CPU reference value and a GPU/emulated result. Supports
`AbstractArray`, `Number`, `Tuple`, and `NamedTuple` recursively, copying non-host arrays to
host memory before comparing elementwise. Defaults to `rtol = 1e-5, atol = 1e-5` for
`Float32`/`ComplexF32` and `rtol = 1e-12, atol = 1e-12` otherwise.
Returns `(; passed, max_abs_err, max_rel_err)`.
"""
function verify_ka_cpu_parity(
        cpu_val::AbstractArray,
        gpu_val::AbstractArray;
        rtol::Union{Nothing, Real} = nothing,
        atol::Union{Nothing, Real} = nothing,
    )
    size(cpu_val) == size(gpu_val) || throw(
        DimensionMismatch("size(cpu_val) == $(size(cpu_val)) != size(gpu_val) == $(size(gpu_val))"),
    )
    T = promote_type(eltype(cpu_val), eltype(gpu_val))
    rt, at = _resolve_parity_tols(T, rtol, atol)
    cpu_host = cpu_val isa Array ? cpu_val : Array(cpu_val)
    gpu_host = gpu_val isa Array ? gpu_val : Array(gpu_val)

    passed = true
    max_abs_err = 0.0
    max_rel_err = 0.0
    @inbounds for idx in eachindex(cpu_host, gpu_host)
        ok, err, rel = _parity_check_number(cpu_host[idx], gpu_host[idx], rt, at)
        passed &= ok
        err > max_abs_err && (max_abs_err = err)
        rel > max_rel_err && (max_rel_err = rel)
    end
    return (; passed, max_abs_err, max_rel_err)
end

function verify_ka_cpu_parity(
        cpu_val::Number,
        gpu_val::Number;
        rtol::Union{Nothing, Real} = nothing,
        atol::Union{Nothing, Real} = nothing,
    )
    T = promote_type(typeof(cpu_val), typeof(gpu_val))
    rt, at = _resolve_parity_tols(T, rtol, atol)
    passed, max_abs_err, max_rel_err = _parity_check_number(cpu_val, gpu_val, rt, at)
    return (; passed, max_abs_err, max_rel_err)
end

function verify_ka_cpu_parity(
        cpu_val::Tuple,
        gpu_val::Tuple;
        rtol::Union{Nothing, Real} = nothing,
        atol::Union{Nothing, Real} = nothing,
    )
    length(cpu_val) == length(gpu_val) || throw(
        DimensionMismatch("length(cpu_val) == $(length(cpu_val)) != length(gpu_val) == $(length(gpu_val))"),
    )
    passed = true
    max_abs_err = 0.0
    max_rel_err = 0.0
    for (c, g) in zip(cpu_val, gpu_val)
        res = verify_ka_cpu_parity(c, g; rtol = rtol, atol = atol)
        passed &= res.passed
        res.max_abs_err > max_abs_err && (max_abs_err = res.max_abs_err)
        res.max_rel_err > max_rel_err && (max_rel_err = res.max_rel_err)
    end
    return (; passed, max_abs_err, max_rel_err)
end

function verify_ka_cpu_parity(
        cpu_val::NamedTuple{K},
        gpu_val::NamedTuple{K};
        rtol::Union{Nothing, Real} = nothing,
        atol::Union{Nothing, Real} = nothing,
    ) where {K}
    return verify_ka_cpu_parity(Tuple(cpu_val), Tuple(gpu_val); rtol = rtol, atol = atol)
end

function verify_ka_cpu_parity(
        cpu_val::NamedTuple,
        gpu_val::NamedTuple;
        rtol::Union{Nothing, Real} = nothing,
        atol::Union{Nothing, Real} = nothing,
    )
    _ = (rtol, atol)
    throw(ArgumentError("NamedTuple keys mismatch: $(keys(cpu_val)) vs $(keys(gpu_val))"))
end

"""
    verify_allowscalar_free(f)

Execute `f()` with `GPUArraysCore.allowscalar(false)` via `LingXiaoTestGPUArraysCoreExt`,
restoring the previous scalar-indexing policy on return. Requires `GPUArraysCore` (or `CUDA` /
`JLArrays`) to be loaded.
"""
function verify_allowscalar_free(f)
    ext = Base.get_extension(@__MODULE__, :LingXiaoTestGPUArraysCoreExt)
    if ext === nothing
        error("GPUArraysCore must be loaded (`using GPUArraysCore`) before calling `verify_allowscalar_free`.")
    end
    return ext._verify_allowscalar_free(f)
end

"""
    check_alloc_regression(actual_bytes::Integer, baseline_bytes::Integer; max_extra_bytes::Integer = 0)

Verify that `actual_bytes <= baseline_bytes + max_extra_bytes`.
Returns `(; passed, actual_bytes, baseline_bytes, delta_bytes)`.
"""
function check_alloc_regression(
        actual_bytes::Integer,
        baseline_bytes::Integer;
        max_extra_bytes::Integer = 0,
    )
    act = Int(actual_bytes)
    base = Int(baseline_bytes)
    extra = Int(max_extra_bytes)
    extra >= 0 || throw(ArgumentError("max_extra_bytes must be non-negative, got $extra"))
    return (;
        passed = act <= base + extra,
        actual_bytes = act,
        baseline_bytes = base,
        delta_bytes = act - base,
    )
end
