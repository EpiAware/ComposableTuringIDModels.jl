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
Distributions.insupport(d::_SampledAround, x::Real) =
    Distributions.insupport(d.prior, x)
Distributions.logpdf(d::_SampledAround, x::Real) = logpdf(d.prior, x)
Base.rand(rng::AbstractRNG, d::_SampledAround) = rand(rng, d.prior)

struct _LessOffset{F, T}
    link::F
    offset::T
end
(f::_LessOffset)(y::AbstractVector) = f.link(y .- f.offset)
function Bijectors.with_logabsdet_jacobian(f::_LessOffset, y::AbstractVector)
    return Bijectors.with_logabsdet_jacobian(f.link, y .- f.offset)
end
struct _PlusOffset{F, T}
    link::F
    offset::T
end
(f::_PlusOffset)(x::Real) = f.link(x) .+ f.offset
function Bijectors.with_logabsdet_jacobian(f::_PlusOffset, x::Real)
    y, logjac = Bijectors.with_logabsdet_jacobian(f.link, x)
    return y .+ f.offset, logjac
end

Bijectors.VectorBijectors.from_linked_vec(d::_SampledAround) = _LessOffset(
    Bijectors.VectorBijectors.from_linked_vec(d.prior), d.offset
)
Bijectors.VectorBijectors.to_linked_vec(d::_SampledAround) = _PlusOffset(
    Bijectors.VectorBijectors.to_linked_vec(d.prior), d.offset
)
for f in (:linked_vec_length, :linked_optic_vec)
    @eval Bijectors.VectorBijectors.$f(d::_SampledAround) =
        Bijectors.VectorBijectors.$f(d.prior)
end
