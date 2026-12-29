# The Hilbert-space approximation, run by the `HSGP` block of
# ComposableTimeSeries, which needs the spectral density of each kernel.

@doc raw"""
Spectral density ``S(\omega)`` of a covariance `kernel` with unit length scale
and unit variance, at the angular frequency `ω`.

[`HilbertSpaceGP`](@ref) knows a kernel only through this function, so a new
kernel works with it once it has a method.
The densities are those of [riutortmayol2023practical](@citet):

```math
S_{\mathrm{SE}}(\omega) = \sqrt{2\pi}\, e^{-\omega^2 / 2}, \qquad
S_{3/2}(\omega) = \frac{4\, \nu^3}{(\nu^2 + \omega^2)^2}, \; \nu = \sqrt{3},
\qquad
S_{5/2}(\omega) = \frac{16}{3} \frac{\nu^5}{(\nu^2 + \omega^2)^3}, \;
\nu = \sqrt{5}.
```

# Arguments

  - `kernel`: a [`Kernel`](@ref), such as `Matern32Kernel()`.
  - `ω`: the angular frequency, in radians per length scale.

# Examples
```jldoctest spectral_density; output = false
using ComposableTuringIDModels: spectral_density, SqExponentialKernel
spectral_density(SqExponentialKernel(), 0.0) ≈ sqrt(2π)
# output
true
```
"""
spectral_density(::SqExponentialKernel, ω) = sqrt(2π) * exp(-ω^2 / 2)
spectral_density(::Matern32Kernel, ω) = 4 * sqrt(3)^3 / (3 + ω^2)^2
spectral_density(::Matern52Kernel, ω) = 16 / 3 * sqrt(5)^5 / (5 + ω^2)^3

# A negative length scale or standard deviation has no meaning, so a prior that
# allows one is refused here rather than at the first bad draw of a sampler.
function _check_hyperprior_support(length_scale, marginal_std)
    minimum(length_scale) >= 0 || throw(
        ArgumentError(
            "the length scale prior must not put mass below zero"
        )
    )
    minimum(marginal_std) >= 0 || throw(
        ArgumentError(
            "the marginal standard deviation prior must not put mass below " *
                "zero"
        )
    )
    return nothing
end

# A length scale is in time steps, so what is sensible depends on whether a
# step is a day or a week and no default suits both.
function _missing_length_scale()
    throw(
        ArgumentError(
            "a Gaussian process needs a prior for its length scale, in time " *
                "steps, such as `length_scale = truncated(Normal(0, 14); " *
                "lower = 1)` for changes over about two weeks of daily data"
        )
    )
end

@doc raw"""
An approximate Gaussian process, for a latent process that changes smoothly.

```math
f_t = \sum_{j=1}^{m} \phi_j(t)\, w_j(\ell, \sigma)\, \beta_j,
\qquad \beta_j \sim \mathrm{Normal}(0, 1)
```

The path is a weighted sum of `m` fixed waves ``\phi_j``, and the weights
``w_j`` make its covariance close to that of the `kernel`
[riutortmayol2023practical](@citep).
This costs far less than [`ExactGP`](@ref) for a long series.
The waves are computed by
[ComposableTimeSeries](https://github.com/EpiAware/ComposableTimeSeries.jl).

The approximation is good when `m` is at least ``1.75\, L / \ell`` for the
squared-exponential kernel and ``3.42\, L / \ell`` for `Matern32Kernel`, where
``L`` is `c` times half the number of steps.
With too few waves the path varies less than ``\sigma`` says, which biases the
estimate of ``\sigma`` upwards.
A length scale close to the length of the series needs a larger `c` instead.

The waves depend on the number of steps they cover.
To [`forecast`](@ref) the process, set `steps` to the length of the fitted
series plus the horizon.

A chain holds the length scale as `ℓ`, the standard deviation as `σ` and the
weights as `β`.
[`NormalError`](@ref) has a `σ` too, so wrap the process in
[`PrefixLatentModel`](@ref) when using both.

# Keyword Arguments

  - `length_scale`: prior for the length scale ``\ell``, in time steps. It has
    no default.
  - `marginal_std`: prior for the standard deviation ``\sigma`` of the path.
  - `m`: the number of waves.
  - `c`: how far the waves reach beyond the series, at least 1.2 times half its
    length.
  - `kernel`: the covariance kernel, `SqExponentialKernel()` by default.
    `Matern52Kernel()` and `Matern32Kernel()` give rougher paths.
  - `steps`: the number of steps the waves cover, the length of the series by
    default.

# Examples
```jldoctest HilbertSpaceGP; output = false
using ComposableTuringIDModels, Distributions
gp = HilbertSpaceGP(; length_scale = truncated(Normal(0, 14); lower = 1))
rand(as_turing_model(gp, 30))
nothing
# output
```

## Fields

The fields are the keyword arguments.
"""
struct HilbertSpaceGP{
        L <: UnivariateDistribution, S <: UnivariateDistribution,
        K <: Kernel,
    } <: AbstractPriorModel
    "Prior for the length scale ``\\ell``, in time steps."
    length_scale::L
    "Prior for the standard deviation ``\\sigma``."
    marginal_std::S
    "Number of waves."
    m::Int
    "How far the waves reach, as a multiple of half the steps."
    c::Rational{Int}
    "Covariance kernel."
    kernel::K
    "Steps the waves cover, or `nothing` for the length of the series."
    steps::Union{Nothing, Int}

    function HilbertSpaceGP(
            length_scale::UnivariateDistribution,
            marginal_std::UnivariateDistribution, m::Int, c::Real,
            kernel::Kernel, steps::Union{Nothing, Int}
        )
        m > 0 || throw(
            ArgumentError(
                "m (the number of basis functions) must be greater than 0"
            )
        )
        # Closer to the series than this, the edge leaves an error that no
        # number of waves removes, of 6% at 1.2 and 24% at 1.05.
        c >= 1.2 || throw(
            ArgumentError("c (the boundary factor) must be at least 1.2")
        )
        _check_hyperprior_support(length_scale, marginal_std)
        # An exact number tells ComposableTimeSeries that `c` is not fitted, so
        # a gradient does not follow the waves.
        return new{typeof(length_scale), typeof(marginal_std), typeof(kernel)}(
            length_scale, marginal_std, m, rationalize(Int, c), kernel, steps
        )
    end
end

function HilbertSpaceGP(;
        length_scale::UnivariateDistribution = _missing_length_scale(),
        marginal_std::UnivariateDistribution = truncated(
            Normal(0.0, 1.0), 0, Inf
        ),
        m::Int = 20, c::Real = 3 // 2,
        kernel::Kernel = SqExponentialKernel(),
        steps::Union{Nothing, Int} = nothing
    )
    return HilbertSpaceGP(length_scale, marginal_std, m, c, kernel, steps)
end

# A plain function, so that the waves are made when the model is and not each
# time the density is evaluated.
function as_turing_model(model::HilbertSpaceGP, n::Int)
    steps = something(model.steps, n)
    n <= steps || throw(
        ArgumentError(
            "the series has $n steps but this HilbertSpaceGP covers $steps, " *
                "so set `steps` to at least $n"
        )
    )
    kernel = model.kernel
    waves = TS.HSGP(
        ξ -> spectral_density(kernel, 2π * ξ); model.m, n,
        ahead = steps - n, model.c
    )
    return _weighted_waves(
        waves, model.m, model.length_scale, model.marginal_std
    )
end

@model function _weighted_waves(waves, m, length_scale, marginal_std)
    ℓ ~ length_scale
    σ ~ marginal_std
    β ~ filldist(Normal(), m)
    return TS.simulate(waves, (; ℓ, σ, β), nothing)
end
