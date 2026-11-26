"""
    verify_batsrus_out(
        filepath::AbstractString;
        expected_ndim::Union{Nothing, Integer} = nothing,
        expected_it::Union{Nothing, Integer} = nothing,
        expected_time::Union{Nothing, Real} = nothing,
        expected_wnames::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        expected_dims::Union{Nothing, Tuple{Vararg{Integer}}} = nothing,
        rtol::Real = 1.0e-5,
    )

Load a SWMF/BATSRUS ASCII or binary `.out` file at `filepath` using `Batsrus.load` and run
`@test` assertions on its header metadata and finite `x`/`w` arrays. Returns the loaded
`BATS` dataset.
"""
function verify_batsrus_out(
        filepath::AbstractString;
        expected_ndim::Union{Nothing, Integer} = nothing,
        expected_it::Union{Nothing, Integer} = nothing,
        expected_time::Union{Nothing, Real} = nothing,
        expected_wnames::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
        expected_dims::Union{Nothing, Tuple{Vararg{Integer}}} = nothing,
        rtol::Real = 1.0e-5,
    )
    @test isfile(filepath)
    bd = Batsrus.load(filepath)
    @test all(isfinite, bd.x)
    @test all(isfinite, bd.w)
    if expected_ndim !== nothing
        @test bd.head.ndim == expected_ndim
    end
    if expected_it !== nothing
        @test bd.head.it == expected_it
    end
    if expected_time !== nothing
        @test isapprox(bd.head.time, expected_time; rtol = rtol, atol = 1.0e-12)
    end
    if expected_wnames !== nothing
        @test lowercase.(String.(bd.head.wname)) == lowercase.(String.(expected_wnames))
    end
    if expected_dims !== nothing
        @test Tuple(bd.head.nx) == expected_dims
    end
    return bd
end
