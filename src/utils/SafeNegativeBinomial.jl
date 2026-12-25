# Negative-binomial distribution that avoids `InexactError` at very large
# means, plus the mean/cluster-factor constructor.

@doc raw"""
A negative binomial distribution that avoids `InexactError` at very large
means.
`SafeNegativeBinomial(r, p)` takes the parameters of
`Distributions.NegativeBinomial`.
`params` gives the parameters it was built with, so `(r, p)` here, and the mean
and cluster factor from [`NegativeBinomialMeanClust`](@ref).

The package uses a mean/cluster-factor parameterisation when constructing this
distribution from an expected count (see
[`NegativeBinomialMeanClust`](@ref)).

Construction does not validate the parameters, since these may transiently be
out-of-domain values on the automatic-differentiation path (e.g. built from a
sampled cluster factor while `logpdf` is evaluated). `rand` validates instead,
raising a `DomainError` naming the invalid parameter rather than the opaque
`sqrt`/`Gamma` error a bad value would otherwise surface as.

# Examples
```jldoctest SafeNegativeBinomial; output = false
using ComposableTuringIDModels, Distributions
bigμ = exp(48.0)
σ² = bigμ + 0.05 * bigμ^2
p = bigμ / σ²
r = bigμ * p / (1 - p)
d = SafeNegativeBinomial(r, p)
logpdf(d, 100)
nothing
# output
```
"""
struct SafeNegativeBinomial{D <: DiscreteUnivariateDistribution} <:
    DiscreteUnivariateDistribution
    dist::D
end

function SafeNegativeBinomial(r::Real, p::Real)
    return SafeNegativeBinomial(
        NegativeBinomial(promote(r, p)...; check_args = false)
    )
end

Base.eltype(::Type{<:SafeNegativeBinomial}) = SafeInt

Base.minimum(d::SafeNegativeBinomial) = 0
Base.maximum(d::SafeNegativeBinomial) = Inf
for f in (:params, :partype, :mean, :var, :std, :skewness, :kurtosis)
    @eval Distributions.$f(d::SafeNegativeBinomial) = Distributions.$f(d.dist)
end
# A mean close to zero is treated as in `SafePoisson`. Any count above zero then
# has a log density below -600, which is quicker to look at than the mean.
function Distributions.logpdf(d::SafeNegativeBinomial, x::Real)
    density = logpdf(d.dist, x)
    -Inf < density < -600 || return density
    x > 0 && mean(d.dist) < _SMALLEST_MEAN || return density
    return oftype(density, -Inf)
end
Distributions.pdf(d::SafeNegativeBinomial, x::Real) = exp(logpdf(d, x))
for f in (:cdf, :ccdf, :logcdf, :logccdf)
    @eval function Distributions.$f(d::SafeNegativeBinomial, x::Real)
        return Distributions.$f(d.dist, x)
    end
end
function Distributions.mode(d::SafeNegativeBinomial)
    _require_finite_params(d, "mode(::SafeNegativeBinomial, ...)")
    return mode(d.dist)
end
function Distributions.quantile(d::SafeNegativeBinomial, q::Real)
    _require_finite_params(d, "quantile(::SafeNegativeBinomial, ...)")
    return quantile(d.dist, q)
end
function _require_finite_params(d::SafeNegativeBinomial, caller)
    foreach(x -> _require_finite_for_int(x, caller), params(d.dist))
    return nothing
end

# A negative binomial count is a Poisson count whose rate is a gamma draw.
# `SafePoisson` draws the count, so a large rate does not overflow an `Int`.
function Base.rand(rng::AbstractRNG, d::SafeNegativeBinomial)
    _require_finite_params(d, "rand(::SafeNegativeBinomial, ...)")
    return rand(rng, SafePoisson(_count_rate(rng, d.dist)))
end

function _count_rate(rng::AbstractRNG, d::NegativeBinomial)
    r, p = params(d)
    r > zero(r) || throw(
        DomainError(
            r,
            "SafeNegativeBinomial: r (the shape / number of successes) must " *
                "be positive."
        )
    )
    zero(p) < p <= one(p) || throw(
        DomainError(
            p,
            "SafeNegativeBinomial: p (the success probability) must lie in " *
                "(0, 1]."
        )
    )
    isone(p) && return zero(p)
    return rand(rng, Gamma(r, (1 - p) / p; check_args = false))
end

# By mean and overdispersion the rate stays accurate however close the
# distribution is to a Poisson, where `p` would round to one.
function _count_rate(rng::AbstractRNG, d::Reparameterised{NegativeBinomial})
    μ, α = params(d)
    μ >= zero(μ) || throw(
        DomainError(μ, "SafeNegativeBinomial: the mean must not be negative.")
    )
    α >= zero(α) || throw(
        DomainError(
            α, "SafeNegativeBinomial: the cluster factor must not be negative."
        )
    )
    # With no overdispersion, or too little to invert, the count is a Poisson.
    (iszero(μ) || !isfinite(inv(α))) && return μ
    return rand(rng, Gamma(inv(α), α * μ; check_args = false))
end

@doc raw"""
Construct a [`SafeNegativeBinomial`](@ref) from a mean `μ` and cluster factor
`α` using the variance relationship ``\sigma^2 = \mu + \alpha\,\mu^2``.
With `α = 0` it is a Poisson distribution.

# Arguments

  - `μ`: the mean of the distribution.
  - `α`: the cluster factor relating mean and variance.

# Examples
```jldoctest NegativeBinomialMeanClust; output = false
using ComposableTuringIDModels
NegativeBinomialMeanClust(10.0, 0.1)
nothing
# output
```
"""
function NegativeBinomialMeanClust(μ, α)
    return SafeNegativeBinomial(
        reparameterise(
            NegativeBinomial; mean = μ, overdispersion = α, check_args = false
        )
    )
end
