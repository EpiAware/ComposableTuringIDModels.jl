# Poisson distribution that avoids `InexactError` at very large means.

@doc raw"""
A Poisson distribution parameterised by its mean `λ` that avoids `InexactError`
for very large means.

Construction does not validate `λ`, since it may transiently be an
out-of-domain value on the automatic-differentiation path. `rand` validates
instead, raising a `DomainError` naming `λ`.

# Examples
```jldoctest SafePoisson; output = false
using ComposableTuringIDModels, Distributions
d = SafePoisson(exp(48.0))
logpdf(d, 100)
nothing
# output
```
"""
struct SafePoisson{T <: Real} <: DiscreteUnivariateDistribution
    λ::T

    SafePoisson{T}(λ::Real) where {T <: Real} = new{T}(λ)
    SafePoisson(λ::Real) = SafePoisson{eltype(λ)}(λ)
end

SafePoisson() = SafePoisson{Float64}(1.0)

Base.eltype(::Type{<:SafePoisson}) = SafeInt

const _SMALLEST_MEAN = 1.0e-290

_poisson(d::SafePoisson) = Poisson(d.λ; check_args = false)

Distributions.params(d::SafePoisson) = _poisson(d) |> params
Distributions.partype(::SafePoisson{T}) where {T} = T
Distributions.rate(d::SafePoisson) = d.λ
Distributions.mean(d::SafePoisson) = d.λ
Distributions.mode(d::SafePoisson) = floor(d.λ)
Distributions.var(d::SafePoisson) = d.λ
Distributions.skewness(d::SafePoisson) = one(typeof(d.λ)) / sqrt(d.λ)
Distributions.kurtosis(d::SafePoisson) = one(typeof(d.λ)) / d.λ
# A zero count has log density `-λ`.
# Written out, its gradient is also defined at a zero mean, where the general
# form gives `NaN`.
# A mean that is negative or not finite has no counts, where the general form
# raises an error or gives `NaN`.
# A count above zero has the slope `x / λ - 1` in the mean, which overflows for
# a mean close to the smallest number, so that mean counts as zero.
function Distributions.logpdf(d::SafePoisson, x::Real)
    0 <= d.λ < Inf || return oftype(float(d.λ), -Inf)
    iszero(x) && return -float(d.λ)
    d.λ < _SMALLEST_MEAN && return oftype(float(d.λ), -Inf)
    return logpdf(_poisson(d), x)
end
Distributions.pdf(d::SafePoisson, x::Real) = exp(logpdf(d, x))
Distributions.cdf(d::SafePoisson, x::Real) = cdf(_poisson(d), x)
Distributions.ccdf(d::SafePoisson, x::Real) = ccdf(_poisson(d), x)
Distributions.logcdf(d::SafePoisson, x::Real) = logcdf(_poisson(d), x)
Distributions.logccdf(d::SafePoisson, x::Real) = logccdf(_poisson(d), x)
function Distributions.quantile(d::SafePoisson, q::Real)
    _require_finite_for_int(d.λ, "quantile(::SafePoisson, ...)")
    return quantile(_poisson(d), q)
end

Base.minimum(d::SafePoisson) = 0
Base.maximum(d::SafePoisson) = Inf

# Poisson sampling that stays exact for arbitrarily large means.
# Both branches floor to an integer via `_safe_int_floor`, which promotes to
# `BigInt` rather than throwing `InexactError` when the mean exceeds the `Int`
# range, which `Distributions.Poisson`'s own sampler does not handle.
#
# Ahrens-Dieter (1982), "Computer Generation of Poisson Deviates from Modified
# Normal Distributions", ACM TOMS 8(2):163-179.
# Ported from the original `EpiAware` package, which adapted it from
# PoissonRandom.jl.

function _count_rand(rng::AbstractRNG, λ)
    n = 0
    c = randexp(rng)
    while c < λ
        n += 1
        c += randexp(rng)
    end
    return n
end

# Procedure F of the Ahrens-Dieter algorithm.
function _procf(λ, K::SafeInt, s::Float64)
    ω = 0.3989422804014327 / s
    b1 = 0.041666666666666664 / λ
    b2 = 0.3 * b1 * b1
    c3 = 0.14285714285714285 * b1 * b2
    c2 = b2 - 15.0 * c3
    c1 = b1 - 6.0 * b2 + 45.0 * c3
    c0 = 1.0 - b1 + 3.0 * b2 - 15.0 * c3
    if K < 10
        px = -float(λ)
        py = λ^K / factorial(K)
    else
        δ = 0.08333333333333333 / K
        δ -= 4.8 * δ^3
        V = (λ - K) / K
        px = K * log1pmx(V) - δ
        py = 0.3989422804014327 / sqrt(K)
    end
    X = (K - λ + 0.5) / s
    X2 = X^2
    fx = -0.5 * X2
    fy = ω * (((c3 * X2 + c2) * X2 + c1) * X2 + c0)
    return px, py, fx, fy
end

function _ad_rand(rng::AbstractRNG, λ)
    s = sqrt(λ)
    d = 6.0 * λ^2
    L = _safe_int_floor(λ - 1.1484)
    G = λ + s * randn(rng)
    if G >= 0.0
        K = _safe_int_floor(G)
        K >= L && return K
        U = rand(rng)
        d * U >= (λ - K)^3 && return K
        px, py, fx, fy = _procf(λ, K, s)
        fy * (1 - U) <= py * exp(px - fx) && return K
    end
    while true
        E = randexp(rng)
        U = 2.0 * rand(rng) - 1.0
        T = 1.8 + copysign(E, U)
        T <= -0.6744 && continue
        K = _safe_int_floor(λ + s * T)
        px, py, fx, fy = _procf(λ, K, s)
        c = 0.1069 / λ
        @fastmath if c * abs(U) <= py * exp(px + E) - fy * exp(fx + E)
            return K
        end
    end
    return
end

function Base.rand(rng::AbstractRNG, d::SafePoisson)
    _require_finite_for_int(d.λ, "rand(::SafePoisson, ...)")
    d.λ >= zero(d.λ) || throw(
        DomainError(d.λ, "SafePoisson: λ (the mean) must be non-negative.")
    )
    return d.λ < 6 ? _count_rand(rng, d.λ) : _ad_rand(rng, d.λ)
end
