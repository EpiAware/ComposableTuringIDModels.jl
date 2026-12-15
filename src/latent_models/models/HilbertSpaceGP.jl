# Both GP models need ℓ > 0 and σ ≥ 0.
# Checking the hyperprior's support at construction rejects an unusable
# hyperprior up front rather than letting the first negative proposal abort a
# chain far from its cause.
# The bound is ≥ 0 rather than > 0 so a prior with an open lower limit at zero
# is accepted.
function _check_hyperprior_support(length_scale, marginal_std)
    ℓ_msg = "the length scale prior must not put mass on ℓ < 0"
    σ_msg = "the marginal standard deviation prior must not put mass on σ < 0"
    minimum(length_scale) >= 0 || throw(ArgumentError(ℓ_msg))
    minimum(marginal_std) >= 0 || throw(ArgumentError(σ_msg))
    return nothing
end

@doc raw"
A **Hilbert-space approximate Gaussian process** (HSGP) latent process.

A Gaussian process places a prior over functions and is a natural latent process
for a smoothly varying quantity such as ``\log R_t``. An exact GP is impractical
inside a sampler: it needs an ``n \times n`` covariance factorisation that costs
``O(n^3)`` per leapfrog step. This model uses the **Hilbert-space basis-function
approximation** of [riutortmayol2023practical](@citep), which writes the GP as a
short weighted sum of fixed basis functions

```math
f(x) \approx \sum_{j=1}^{m} \phi_j(x)\, \sqrt{S(\sqrt{\lambda_j})}\; \beta_j,
\qquad \beta_j \sim \mathrm{Normal}(0, 1),
```

where the eigenfunctions ``\phi_j`` and eigenvalues ``\lambda_j`` of the Laplacian
on the interval ``[-L, L]`` are

```math
\phi_j(x) = \sqrt{\tfrac{1}{L}}\, \sin\!\Big(\sqrt{\lambda_j}\,(x + L)\Big),
\qquad \sqrt{\lambda_j} = \frac{\pi j}{2 L},
```

and ``S`` is the spectral density of the chosen covariance `kernel`. Kernels are
[KernelFunctions.jl](https://juliagaussianprocesses.github.io/KernelFunctions.jl/)
types, so the model reuses the ecosystem-standard kernels rather than defining its
own: `SqExponentialKernel` (the default) gives very smooth paths, while
`Matern32Kernel` / `Matern52Kernel` give progressively rougher ones. The basis
and the spectral weights come from
[ApproximateGPs.jl](https://juliagaussianprocesses.github.io/ApproximateGPs.jl/),
and this model only draws the weights ``\beta`` in Turing. Only the
spectral density changes between kernels; the basis is shared. The
Gaussian-process case study checks the basis against the Gram matrix
[AbstractGPs.jl](https://juliagaussianprocesses.github.io/AbstractGPs.jl/) builds
from the same kernel, and compares this model against [`ExactGP`](@ref).

Only ``\ell``, ``\sigma`` and the ``m`` weights ``\beta`` are sampled; the basis
``\phi_j`` and eigenvalues ``\lambda_j`` depend only on `n`, `m` and the boundary
factor `c`, **not** on any sampled parameter. [`as_turing_model`](@ref) therefore
builds them outside the `@model` body and captures them, so nothing in the basis
is differentiated and each log-density evaluation only reweights and combines a
fixed matrix. (Composed inside another model — a [`Renewal`](@ref) whose `rt`
slot is this GP — the enclosing `@model` reconstructs its submodels on every
evaluation, so the basis is rebuilt *inside* the traced call. It still depends
on no sampled parameter, but it is executed and taped like the rest of the body,
so it is not free; the Gaussian-process case study measures what that costs.)
The latent path is a cheap matrix–vector product of a fixed basis against a
small set of standard-normal weights — a non-centred parameterisation that is
fast and samples well under NUTS, including with
[Mooncake](https://chalk-lab.github.io/Mooncake.jl/) reverse-mode AD.

The accuracy/speed trade-off is controlled by two numbers
[riutortmayol2023practical](@citep): the number of basis functions `m` (more
basis functions resolve shorter length scales, at linear cost) and the boundary
factor `c` (the domain is extended to ``L = c\,S`` beyond the half-range ``S`` of
the standardised inputs, so that boundary effects do not distort the fit).
Because the inputs are standardised to unit standard deviation (see
[`standardised_index`](@ref)), ``\ell`` is scale-free — measured in standard
deviations of the inputs, not raw time steps — so a fixed `m` stays adequate as
the series length changes.

The two act at opposite ends of the length-scale range, and each sets the floor
on accuracy where the other cannot help. A **short** ``\ell`` needs a larger `m`:
the basis has to resolve wiggles finer than ``2L/m``. A **long** ``\ell`` —
comparable to the standardised half-range ``S \approx \sqrt 3`` — needs a larger
`c`, because the approximation is periodic on ``[-L, L]`` and a slowly varying
path feels that boundary; adding basis functions does nothing for it. Below
`c = 1.2` that boundary error cannot be cleared by any `m`, so the constructor
rejects it.

!!! warning \"The defaults are tuned for the squared-exponential kernel\"
    With `m = 20` and `c = 1.5` the squared-exponential covariance is
    reconstructed to a few parts in ten thousand for ``\ell`` between roughly
    0.3 and 0.5, degrading to 1.6% at ``\ell = 0.2`` and 26% at ``\ell = 0.1``
    (where `m` is what fixes it: `m = 60` brings ``\ell = 0.1`` back to three
    parts in ten thousand) and to 1.5% at ``\ell = 0.8`` (where `c` sets the
    floor instead). **The Matérn kernels are markedly worse at the same `m`** —
    their spectral density has an algebraic rather than Gaussian tail, so the
    truncated basis discards more of it. At ``\ell = 0.3`` the `Matern32Kernel`
    error is about 2.5%, roughly 110 times the squared-exponential figure, and
    at ``\ell = 0.5`` it is still 0.6%; `Matern52Kernel` sits between the two.

    A truncated basis loses variance rather than adding it, so where `m` is too
    small the process is systematically **under-dispersed**: at `m = 20` the
    implied marginal standard deviation against a nominal ``\sigma = 1`` is
    0.99/0.96/0.97 (squared-exponential / Matérn-3/2 / Matérn-5/2) at
    ``\ell = 0.2`` and 0.89/0.84/0.86 at ``\ell = 0.1``, which biases the
    inferred ``\sigma`` upward without being visible in a plot of the fit. The
    default ``\ell`` prior puts roughly a fifth of its mass below 0.15, so raise
    `m` for a fit that settles on a short length scale, and raise it further for
    a Matérn kernel. The prior's floor of 0.05 is a numerical guard on the
    spectral density, not a claim that a 20-function basis resolves that scale.

## Fields

  - `length_scale`: prior for the length scale ``\ell``; it must put no mass
    below zero, since ``\ell \le 0`` has no spectral density. Checked at
    construction.
  - `marginal_std`: prior for the marginal standard deviation ``\sigma``; it
    must put no mass below zero. Checked at construction.
  - `m`: number of basis functions.
  - `c`: boundary factor; the GP is approximated on ``[-L, L]`` with
    ``L = c S``.
  - `kernel`: the covariance kernel, a KernelFunctions.jl `Kernel` (default
    `SqExponentialKernel()`).

## Sampled variables

``\ell`` and ``\sigma`` are sampled under those names, and the `m` basis
weights as `β`, so a chain reads as `chain[:σ]` and a value is pinned with
`fix(model, (ℓ = 0.5, σ = 0.5))`.

Those names reach the top level of a composed model unprefixed, where `σ`
collides with the `σ` of an error model such as [`NormalError`](@ref) and
`check_model` fails. Wrap the process in [`PrefixLatentModel`](@ref) and its
hyperparameters become `gp.ℓ` and `gp.σ`. [Composable design](@ref) covers
why names are generic and prefixes local.

# Examples
```jldoctest HilbertSpaceGP; output = false
using ComposableTuringIDModels, Distributions
gp = HilbertSpaceGP()
mdl = as_turing_model(gp, 30)
rand(mdl)
nothing
# output
```

A rougher prior with a Matérn-3/2 kernel:
```jldoctest HilbertSpaceGP; output = false
using KernelFunctions: Matern32Kernel
gp_matern = HilbertSpaceGP(kernel = Matern32Kernel())
length(as_turing_model(gp_matern, 30)())
nothing
# output
```

Composed with an error model that owns a `σ` of its own, prefixed so the two
scales stay apart:
```jldoctest HilbertSpaceGP; output = false
using DynamicPPL: VarInfo
composed = IDModel(
    Renewal(;
        generation_time = [0.3, 0.4, 0.3],
        rt = PrefixLatentModel(; model = gp, prefix = \"gp\"),
        initialisation = Normal()
    ),
    NormalError()
)
keys(VarInfo(as_turing_model(composed, fill(10.0, 20), 20)))
nothing
# output
```
"
struct HilbertSpaceGP{
        L <: UnivariateDistribution, S <: UnivariateDistribution,
        K <: Kernel,
    } <: AbstractPriorModel
    "Prior for the length scale ``\\ell``; puts no mass below zero."
    length_scale::L
    "Prior for ``\\sigma``; puts no mass below zero."
    marginal_std::S
    "Number of basis functions."
    m::Int
    "Boundary factor: the GP is approximated on ``[-L, L]`` with ``L = c S``."
    c::Float64
    "Covariance kernel, a KernelFunctions.jl `Kernel`."
    kernel::K

    function HilbertSpaceGP(
            length_scale::UnivariateDistribution,
            marginal_std::UnivariateDistribution, m::Int, c::Real,
            kernel::Kernel
        )
        m > 0 || throw(
            ArgumentError(
                "m (the number of basis functions) must be greater " *
                    "than 0"
            )
        )
        # Below c = 1.2 the boundary effect leaves an error floor no number of
        # basis functions can clear, at 24% for c = 1.05 and 6% for c = 1.2 as
        # relative Frobenius error against the Gram matrix.
        c >= 1.2 || throw(
            ArgumentError("c (the boundary factor) must be at least 1.2")
        )
        _check_hyperprior_support(length_scale, marginal_std)
        return new{typeof(length_scale), typeof(marginal_std), typeof(kernel)}(
            length_scale, marginal_std, m, Float64(c), kernel
        )
    end
end

# The default prior is truncated at this floor rather than 0 because the Matérn
# spectral density stiffens as ℓ→0, through ν = √(2p+1)/ℓ → ∞.
# In standardised input units 0.05 is well below the ~√3 half-range yet safely
# above the singular limit.
const _DEFAULT_LENGTH_SCALE_FLOOR = 0.05

function HilbertSpaceGP(;
        length_scale::UnivariateDistribution = truncated(
            Normal(0.0, 0.4), _DEFAULT_LENGTH_SCALE_FLOOR, Inf
        ),
        marginal_std::UnivariateDistribution = truncated(
            Normal(0.0, 1.0), 0, Inf
        ),
        m::Int = 20, c::Real = 1.5,
        kernel::Kernel = SqExponentialKernel()
    )
    return HilbertSpaceGP(length_scale, marginal_std, m, c, kernel)
end

@doc raw"
Standardise the integer index ``1:n`` to zero mean and unit standard deviation.

This is the input grid both [`HilbertSpaceGP`](@ref) and [`ExactGP`](@ref) hand
to their covariance kernel, so a given length scale ``\ell`` means the same
thing for both. It also makes ``\ell`` scale-free: the half-range approaches
``\sqrt 3`` as ``n`` grows rather than scaling like ``(n-1)/2``, so a short
``\ell`` stays representable by a fixed number of basis functions ``m``
regardless of series length.

It is public so that a comparison against another Gaussian-process
implementation — an [AbstractGPs.jl](https://juliagaussianprocesses.github.io/AbstractGPs.jl/)
`GP`, say — can be built on the same coordinates rather than on a
reimplementation of this formula. Requires `n > 1`, since the standard deviation
of a single point is zero.

# Arguments

  - `n`: the series length.

# Examples
```jldoctest standardised_index; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: standardised_index
standardised_index(5)
nothing
# output
```
"
function standardised_index(n::Int)
    n > 1 || throw(
        ArgumentError("n must be greater than 1 to standardise the index")
    )
    return (collect(1:n) .- Statistics.mean(1:n)) ./ Statistics.std(1:n)
end

# Inner Turing model over a prebuilt basis.
# Keeping the basis out of the `@model` body computes it once rather than on
# every log-density and gradient evaluation.
@model function _hsgp_model(
        kernel::Kernel, basis, Φ, m, length_scale, marginal_std
    )
    ℓ ~ length_scale
    σ ~ marginal_std
    β ~ filldist(Normal(), m)
    scaled = σ^2 * with_lengthscale(kernel, ℓ)
    weights = spectral_weights(basis, scaled)
    return Φ * (weights .* β)
end

# `as_turing_model` is deliberately a plain function so the fixed basis is built
# out of the differentiated per-evaluation path.
function as_turing_model(model::HilbertSpaceGP, n::Int)
    n > 1 || throw(ArgumentError("n must be greater than 1"))
    x = standardised_index(n)
    approximation = HilbertSpaceApproximation(; m = model.m, c = model.c)
    basis = HilbertSpaceBasis(approximation, x)
    return _hsgp_model(
        model.kernel, basis, basis(x), model.m,
        model.length_scale, model.marginal_std
    )
end
