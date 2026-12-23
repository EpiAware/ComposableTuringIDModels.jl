# Negative-binomial distribution that avoids `InexactError` at very large
# means, plus the mean/cluster-factor constructor.

@doc raw"""
A negative binomial distribution parameterised by `(r, p)` that avoids
`InexactError` at very large means.

The package uses a mean/cluster-factor parameterisation when constructing this
distribution from an expected count (see
[`NegativeBinomialMeanClust`](@ref)).

Construction does not validate `r`/`p`, since these may transiently be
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
struct SafeNegativeBinomial{T <: Real} <: DiscreteUnivariateDistribution
    r::T
    p::T

    SafeNegativeBinomial{T}(r::T, p::T) where {T <: Real} = new{T}(r, p)
end

function SafeNegativeBinomial(r::T, p::T) where {T <: Real}
    return SafeNegativeBinomial{T}(r, p)
end
SafeNegativeBinomial(r::Real, p::Real) = SafeNegativeBinomial(promote(r, p)...)

Base.eltype(::Type{<:SafeNegativeBinomial}) = SafeInt

_negbin(d::SafeNegativeBinomial) =
    NegativeBinomial(d.r, d.p; check_args = false)

Base.minimum(d::SafeNegativeBinomial) = 0
Base.maximum(d::SafeNegativeBinomial) = Inf
Distributions.params(d::SafeNegativeBinomial) = _negbin(d) |> params
Distributions.partype(::SafeNegativeBinomial{T}) where {T} = T
Distributions.succprob(d::SafeNegativeBinomial) = _negbin(d).p
function Distributions.failprob(d::SafeNegativeBinomial{T}) where {T}
    return one(T) - _negbin(d).p
end
Distributions.mean(d::SafeNegativeBinomial) = _negbin(d) |> mean
Distributions.var(d::SafeNegativeBinomial) = _negbin(d) |> var
Distributions.std(d::SafeNegativeBinomial) = _negbin(d) |> std
Distributions.skewness(d::SafeNegativeBinomial) = _negbin(d) |> skewness
Distributions.kurtosis(d::SafeNegativeBinomial) = _negbin(d) |> kurtosis
function Distributions.mode(d::SafeNegativeBinomial)
    _require_finite_for_int(d.r, "mode(::SafeNegativeBinomial, ...)")
    _require_finite_for_int(d.p, "mode(::SafeNegativeBinomial, ...)")
    return _negbin(d) |> mode
end
# A negative mean gives a `p` outside 0 to 1 and has no counts, where the
# general form would favour a count of zero.
function Distributions.logpdf(d::SafeNegativeBinomial, k::Real)
    d.r < 0 || d.p < 0 || d.p > 1 || return logpdf(_negbin(d), k)
    return oftype(float(d.p), -Inf)
end
Distributions.cdf(d::SafeNegativeBinomial, x::Real) = cdf(_negbin(d), x)
Distributions.ccdf(d::SafeNegativeBinomial, x::Real) = ccdf(_negbin(d), x)
Distributions.logcdf(d::SafeNegativeBinomial, x::Real) = logcdf(_negbin(d), x)
Distributions.logccdf(d::SafeNegativeBinomial, x::Real) = logccdf(_negbin(d), x)
function Distributions.quantile(d::SafeNegativeBinomial, q::Real)
    _require_finite_for_int(d.r, "quantile(::SafeNegativeBinomial, ...)")
    _require_finite_for_int(d.p, "quantile(::SafeNegativeBinomial, ...)")
    return quantile(_negbin(d), q)
end

function Base.rand(rng::AbstractRNG, d::SafeNegativeBinomial)
    d.r > zero(d.r) || throw(
        DomainError(
            d.r,
            "SafeNegativeBinomial: r (the shape / number of successes) must " *
                "be positive."
        )
    )
    zero(d.p) < d.p <= one(d.p) || throw(
        DomainError(
            d.p,
            "SafeNegativeBinomial: p (the success probability) must lie in " *
                "(0, 1]."
        )
    )
    if isone(d.p)
        return 0
    else
        return rand(
            rng,
            SafePoisson(
                rand(rng, Gamma(d.r, (1 - d.p) / d.p; check_args = false))
            ),
        )
    end
end

@doc raw"""
Construct a [`SafeNegativeBinomial`](@ref) from a mean `μ` and cluster factor
`α` using the variance relationship ``\sigma^2 = \mu + \alpha\,\mu^2``.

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
    # `ReparameterisedDistributions` solves the native `(r, p)` from the mean
    # and the overdispersion `α`, and the safe distribution takes them over.
    # `to_native` does not validate, as `reparameterise` and `native` do, so an
    # out-of-domain value that a proposal reaches transiently is not an error
    # here: `rand` raises for it instead.
    nb = to_native(NegativeBinomial, Val((:mean, :overdispersion)), (μ, α))
    return SafeNegativeBinomial(nb.r, nb.p)
end
