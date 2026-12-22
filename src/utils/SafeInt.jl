# Safe count distributions wrap `Distributions.Poisson` and `NegativeBinomial`
# to avoid `InexactError` at very large means.
# A count past the `Int` range is a `BigInt`, so their `eltype` covers both.

const SafeInt = Union{Int, BigInt}

@doc raw"""
Guard shared by every entry point that floors a `SafePoisson` /
`SafeNegativeBinomial` parameter, quantile or summary statistic to an
integer. Raises a clear `DomainError` naming the offending value for a
non-finite input, instead of letting the eventual `floor`/`Int` conversion
fail with an opaque `InexactError` deep in `Distributions.jl` or `Base`.
"""
function _require_finite_for_int(
        x::Real, caller::AbstractString = "_safe_int_floor"
    )
    isfinite(x) || throw(
        DomainError(
            x,
            "$caller: cannot floor a non-finite value to an integer. " *
                "This usually means an upstream rate or mean was Inf or NaN " *
                "(e.g. an explosive prior draw feeding a SafePoisson or " *
                "SafeNegativeBinomial rate)."
        )
    )
    return nothing
end

function _safe_int_floor(x::Real)
    _require_finite_for_int(x)
    Tf = typeof(x)
    if (Tf(typemin(Int)) - one(Tf)) < x < (Tf(typemax(Int)) + one(Tf))
        return floor(Int, x)
    else
        return floor(BigInt, x)
    end
end
