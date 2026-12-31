@doc raw"""
A Gaussian process, for a latent process that changes smoothly.

```math
K_{st} = \sigma^2\, k(|s - t| / \ell), \qquad
f = L z, \quad L L^\top = K, \quad z_t \sim \mathrm{Normal}(0, 1)
```

The cost of each evaluation grows with the cube of the length of the series.
[`HilbertSpaceGP`](@ref) approximates the same process and suits a longer one.

A longer series leaves the path at the earlier steps as it is, so
[`forecast`](@ref) continues it from any fit.

A small amount is added to the diagonal of ``K`` to keep its factorisation
stable.
It is `jitter` times ``\sigma^2``, so it stays small beside any ``\sigma``.

A chain holds the length scale as `ℓ`, the standard deviation as `σ` and the
draws as `z`.
[`NormalError`](@ref) has a `σ` too, so wrap the process in
[`PrefixLatentModel`](@ref) when using both.

# Keyword Arguments

  - `length_scale`: prior for the length scale ``\ell``, in time steps. It has
    no default.
  - `marginal_std`: prior for the standard deviation ``\sigma`` of the path.
  - `kernel`: the covariance kernel, `SqExponentialKernel()` by default.
    `Matern52Kernel()` and `Matern32Kernel()` give rougher paths.
  - `jitter`: the share of ``\sigma^2`` added to the diagonal.

# Examples
```jldoctest ExactGP; output = false
using ComposableTuringIDModels, Distributions
gp = ExactGP(; length_scale = truncated(Normal(0, 14); lower = 1))
rand(as_turing_model(gp, 30))
nothing
# output
```

## Fields

The fields are the keyword arguments.
"""
struct ExactGP{
        L <: UnivariateDistribution, S <: UnivariateDistribution,
        K <: Kernel,
    } <: AbstractPriorModel
    "Prior for the length scale ``\\ell``, in time steps."
    length_scale::L
    "Prior for the standard deviation ``\\sigma``."
    marginal_std::S
    "Covariance kernel."
    kernel::K
    "Share of ``\\sigma^2`` added to the diagonal."
    jitter::Float64

    function ExactGP(
            length_scale::UnivariateDistribution,
            marginal_std::UnivariateDistribution, kernel::Kernel, jitter::Real
        )
        jitter > 0 || throw(ArgumentError("jitter must be greater than 0"))
        _check_hyperprior_support(length_scale, marginal_std)
        return new{typeof(length_scale), typeof(marginal_std), typeof(kernel)}(
            length_scale, marginal_std, kernel, Float64(jitter)
        )
    end
end

function ExactGP(;
        length_scale::UnivariateDistribution = _missing_length_scale(),
        marginal_std::UnivariateDistribution = truncated(
            Normal(0.0, 1.0), 0, Inf
        ),
        kernel::Kernel = SqExponentialKernel(), jitter::Real = 1.0e-6
    )
    return ExactGP(length_scale, marginal_std, kernel, jitter)
end

@model function as_turing_model(model::ExactGP, n::Int)
    n > 0 || throw(ArgumentError("n must be greater than 0"))
    ℓ ~ model.length_scale
    σ ~ model.marginal_std
    z ~ filldist(Normal(), n)
    K = σ^2 .* kernel_matrix(model.kernel, 1:n, ℓ)
    # A sampler can reach σ = 0, where K is zero, and the `eps()` keeps the
    # factorisation defined there.
    # The lower triangle is factorised because Julia 1.13 stops finding `rmul!`
    # for two upper triangular matrices once ArrayLayouts is loaded, and
    # Mooncake forward calls it for an upper factor.
    jittered = K + (model.jitter * (σ^2 + eps())) * I
    L = cholesky(Symmetric(jittered, :L)).L
    # The product of a triangular matrix has no Enzyme forward rule and that of
    # a full one does.
    return Matrix(L) * z
end
