# The prior of a level, sampled as the level plus `offset`.
#
# The draw, its density and its name are those of `prior`. Only the number that
# a sampler moves is another one, which is taken from the distribution each time
# the model runs, so `offset` can depend on what was drawn before.
# With the mean of the path above its level as the `offset`, that number is the
# average of the path, which data over the whole path inform far better than
# its first value.
struct _SampledAround{D <: UnivariateDistribution, T <: Real} <:
    ContinuousUnivariateDistribution
    prior::D
    offset::T
end

_has_bound(prior) = minimum(prior) > -Inf || maximum(prior) < Inf

for f in (:minimum, :maximum)
    @eval Base.$f(d::_SampledAround) = $f(d.prior)
end
for f in (:mean, :var)
    @eval Statistics.$f(d::_SampledAround) = Statistics.$f(d.prior)
end
for f in (:insupport, :logpdf, :cdf)
    @eval Distributions.$f(d::_SampledAround, x::Real) =
        Distributions.$f(d.prior, x)
end
Statistics.quantile(d::_SampledAround, p::Real) = quantile(d.prior, p)
Base.rand(rng::AbstractRNG, d::_SampledAround) = rand(rng, d.prior)

Bijectors.VectorBijectors.from_linked_vec(d::_SampledAround) =
    Bijectors.VectorBijectors.from_linked_vec(d.prior) ∘
    Bijectors.Shift(-d.offset)
Bijectors.VectorBijectors.to_linked_vec(d::_SampledAround) =
    Bijectors.Shift(d.offset) ∘
    Bijectors.VectorBijectors.to_linked_vec(d.prior)
for f in (:linked_vec_length, :linked_optic_vec)
    @eval Bijectors.VectorBijectors.$f(d::_SampledAround) =
        Bijectors.VectorBijectors.$f(d.prior)
end
