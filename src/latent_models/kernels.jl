# Covariance kernels for the Gaussian process models.
# Each kernel is a stationary function of the scaled distance
# r = |x - y| / ℓ and has unit variance.
# The values match KernelFunctions.jl with `with_lengthscale(kernel, ℓ)`.

@doc raw"""
Abstract supertype of the stationary covariance kernels used by
[`ExactGP`](@ref) and [`HilbertSpaceGP`](@ref).
"""
abstract type Kernel end

@doc raw"""
Squared-exponential kernel, ``k(r) = \exp(-r^2 / 2)`` for the scaled distance
``r = |x - y| / \ell``.
"""
struct SqExponentialKernel <: Kernel end

@doc raw"""
Matérn-3/2 kernel, ``k(r) = (1 + \sqrt{3} r) \exp(-\sqrt{3} r)`` for the
scaled distance ``r = |x - y| / \ell``.
"""
struct Matern32Kernel <: Kernel end

@doc raw"""
Matérn-5/2 kernel, ``k(r) = (1 + \sqrt{5} r + 5 r^2 / 3) \exp(-\sqrt{5} r)``
for the scaled distance ``r = |x - y| / \ell``.
"""
struct Matern52Kernel <: Kernel end

# Kernel value at scaled distance `r`.
kernel_value(::SqExponentialKernel, r) = exp(-r^2 / 2)

function kernel_value(::Matern32Kernel, r)
    s = sqrt(3) * r
    return (1 + s) * exp(-s)
end

function kernel_value(::Matern52Kernel, r)
    s = sqrt(5) * r
    return (1 + s + s^2 / 3) * exp(-s)
end

@doc raw"""
Gram matrix of `kernel` with length scale `ℓ` over the inputs `x`, with unit
marginal variance.

# Arguments

  - `kernel`: a [`Kernel`](@ref), such as `Matern32Kernel()`.
  - `x`: the input locations, a vector of reals.
  - `ℓ`: the length scale.

# Examples

```jldoctest kernel_matrix; output = false
using ComposableTuringIDModels: kernel_matrix, SqExponentialKernel
K = kernel_matrix(SqExponentialKernel(), [0.0, 0.5, 1.0], 0.7)
size(K)
# output
(3, 3)
```
"""
function kernel_matrix(kernel::Kernel, x::AbstractVector{<:Real}, ℓ)
    return [kernel_value(kernel, abs(xi - xj) / ℓ) for xi in x, xj in x]
end
