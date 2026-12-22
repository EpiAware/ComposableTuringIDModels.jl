# This and [`HilbertSpaceGP`](@ref) share the standardised input grid
# (`standardised_index`), so a given length scale means the same thing for both.

@doc raw"""
An **exact Gaussian-process** latent process.

The exact counterpart of [`HilbertSpaceGP`](@ref). Where the Hilbert-space model
approximates the GP by a short weighted sum of fixed basis functions, this model
forms the full ``n \times n`` covariance matrix ``K`` from the covariance
`kernel` and draws the path from it directly, so it is the *exact* GP the
Hilbert-space model approximates:

```math
K_{ij} = \sigma^2\, k(x_i, x_j; \ell), \qquad
f = L z, \quad L L^\top = K + \tau\sigma^2 I,
\quad z_i \sim \mathrm{Normal}(0, 1).
```

The nugget ``\tau`` is *relative*: it scales with ``\sigma^2``, the diagonal of
``K``. A fixed absolute nugget is swamped once the sampler visits a large
``\sigma``, and the Cholesky factorisation then throws on a matrix that is only
numerically indefinite, ending the chain; a nugget with an absolute floor
instead dominates the covariance at small ``\sigma``. Scaling it leaves the
relative variance inflation at ``\tau`` throughout. A floor of
``\tau\,\varepsilon`` is added so the factorisation stays defined at
``\sigma = 0`` exactly, where ``K`` vanishes.

The path is drawn non-centred: standard-normal weights ``z`` are pushed through
the Cholesky factor ``L`` of the covariance. As with [`HilbertSpaceGP`](@ref)
this keeps only ``\ell``, ``\sigma`` and the length-`n` weights ``z`` sampled, a
parameterisation NUTS handles well. Unlike the Hilbert-space model, the
covariance and its Cholesky factorisation depend on the sampled ``\ell`` and
``\sigma``, so they are rebuilt on **every** log-density evaluation at ``O(n^3)``
cost. That is the price of exactness, and the reason the Hilbert-space
approximation exists; this model is the accuracy reference to compare it against,
best suited to short series.

Kernels are the package's own types (`SqExponentialKernel`, `Matern32Kernel`,
`Matern52Kernel`), the same kernels [`HilbertSpaceGP`](@ref) uses. The kernel sees the standardised index
[`standardised_index`](@ref), exactly as in [`HilbertSpaceGP`](@ref), so the
length scale ``\ell`` is scale-free and means the same thing for both models.
That grid depends only on `n`, so — again as in [`HilbertSpaceGP`](@ref) —
[`as_turing_model`](@ref) builds it once and captures it rather than rebuilding
it inside the `@model` body; only the covariance and its factorisation are
per-evaluation work.

## Fields

  - `length_scale`: prior for the length scale ``\ell``; it must put no mass
    below zero, since the covariance is not positive definite at
    ``\ell \le 0``. Checked at construction.
  - `marginal_std`: prior for the marginal standard deviation ``\sigma``; it
    must put no mass below zero. Checked at construction.
  - `kernel`: the covariance kernel, a `Kernel` (default
    `SqExponentialKernel()`).
  - `jitter`: relative diagonal nugget ``\tau`` for a stable Cholesky factor
    (default `1e-6`); the amount added is ``\tau\sigma^2``.
  - `steps`: the number of steps the time axis covers, or `nothing` (the
    default) for the length of the series. Set it to the fitted length plus the
    horizon to [`forecast`](@ref) the process.

## Sampled variables

``\ell`` and ``\sigma`` are sampled under those names, and the `n` weights as
`z`, so a chain reads as `chain[:σ]` and a value is pinned with
`fix(model, (ℓ = 0.5, σ = 0.5))`.

Those names reach the top level of a composed model unprefixed, where `σ`
collides with the `σ` of an error model such as [`NormalError`](@ref) and
`check_model` fails. Wrap the process in [`PrefixLatentModel`](@ref) and its
hyperparameters become `gp.ℓ` and `gp.σ`. [Composable design](@ref) covers
why names are generic and prefixes local.

# Examples
```jldoctest ExactGP; output = false
using ComposableTuringIDModels, Distributions
gp = ExactGP()
mdl = as_turing_model(gp, 30)
rand(mdl)
nothing
# output
```

A rougher prior with a Matérn-3/2 kernel:
```jldoctest ExactGP; output = false
using ComposableTuringIDModels: Matern32Kernel
gp_matern = ExactGP(kernel = Matern32Kernel())
length(as_turing_model(gp_matern, 30)())
nothing
# output
```

Composed with an error model that owns a `σ` of its own, prefixed so the two
scales stay apart:
```jldoctest ExactGP; output = false
using ComposableTuringIDModels: Renewal
using DynamicPPL: VarInfo
composed = IDModel(
    Renewal(;
        generation_time = [0.3, 0.4, 0.3],
        rt = PrefixLatentModel(; model = gp, prefix = "gp"),
        initialisation = Normal()
    ),
    NormalError()
)
keys(VarInfo(as_turing_model(composed, fill(10.0, 20), 20)))
nothing
# output
```
"""
struct ExactGP{
        L <: UnivariateDistribution, S <: UnivariateDistribution,
        K <: Kernel,
    } <: AbstractPriorModel
    "Prior for the length scale ``\\ell``; puts no mass below zero."
    length_scale::L
    "Prior for ``\\sigma``; puts no mass below zero."
    marginal_std::S
    "Covariance kernel, a `Kernel`."
    kernel::K
    "Relative Cholesky nugget: the amount added is ``\\tau\\sigma^2``."
    jitter::Float64
    "Steps the time axis covers, or `nothing` for the length of the series."
    steps::Union{Nothing, Int}

    function ExactGP(
            length_scale::UnivariateDistribution,
            marginal_std::UnivariateDistribution, kernel::Kernel, jitter::Real,
            steps::Union{Nothing, Int}
        )
        jitter > 0 || throw(ArgumentError("jitter must be greater than 0"))
        _check_hyperprior_support(length_scale, marginal_std)
        return new{typeof(length_scale), typeof(marginal_std), typeof(kernel)}(
            length_scale, marginal_std, kernel, Float64(jitter), steps
        )
    end
end

function ExactGP(;
        length_scale::UnivariateDistribution = truncated(
            Normal(0.0, 0.4), _DEFAULT_LENGTH_SCALE_FLOOR, Inf
        ),
        marginal_std::UnivariateDistribution = truncated(
            Normal(0.0, 1.0), 0, Inf
        ),
        kernel::Kernel = SqExponentialKernel(), jitter::Real = 1.0e-6,
        steps::Union{Nothing, Int} = nothing
    )
    return ExactGP(length_scale, marginal_std, kernel, jitter, steps)
end

# Inner Turing model over a prebuilt input grid.
# The grid depends only on `n`, so it is computed once in `as_turing_model`
# rather than on every log-density and gradient evaluation.
@model function _exact_gp_model(
        kernel::Kernel, x, jitter,
        length_scale, marginal_std
    )
    ℓ ~ length_scale
    σ ~ marginal_std
    z ~ filldist(Normal(), length(x))
    # NUTS can sample σ = 0.0 exactly, which stays a valid if degenerate draw
    # because the Gram matrix is scaled rather than asserted positive.
    K = σ^2 .* kernel_matrix(kernel, x, ℓ)
    # The nugget tracks the diagonal of K, which is σ².
    # A fixed absolute nugget is swamped once σ is large, and the factorisation
    # then fails on a matrix that is only numerically indefinite, ending the
    # chain.
    # A nugget with a floor of `jitter` instead swamps the covariance when σ is
    # small, inflating the variance by 100% at σ = 1e-3.
    # The absolute floor of `jitter * eps()` is far below σ² for any
    # representable σ and only keeps the factorisation defined at σ = 0, where K
    # itself vanishes.
    L = cholesky(Symmetric(K + (jitter * (σ^2 + eps())) * I)).L
    # Densify `L` because the triangular BLAS path (`trmv`) has no Enzyme
    # forward rule and a plain `gemv` does.
    gp = Matrix(L) * z
    return gp
end

# A plain function, as in HilbertSpaceGP.jl, so the parameter-independent work
# is hoisted out of the inner `@model`.
function as_turing_model(model::ExactGP, n::Int)
    n > 1 || throw(ArgumentError("n must be greater than 1"))
    x = standardised_index(n; steps = _covered_steps(model.steps, n))
    return _exact_gp_model(
        model.kernel, x, model.jitter,
        model.length_scale, model.marginal_std
    )
end
