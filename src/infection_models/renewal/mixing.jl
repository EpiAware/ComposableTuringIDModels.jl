# Coupling between the strata of a renewal: the fixed forms
# ComposableRecurrences takes directly, and a coupling operator that is itself
# drawn, resolved before the scan.

@doc raw"""
Abstract supertype for **drawn** coupling operators.

A fixed coupling operator is a plain matrix and needs no type. A mixing model is
for the case where the operator is *inferred*, so it has to be rebuilt from
sampled parameters on every draw. Its interface is one method,

```julia
as_turing_model(m::MyMixing, n)  # ⇒ a DynamicPPL.Model returning the operator
```

returning a coupling a [`Renewal`](@ref)'s `mixing` keyword accepts, which is
usually a `strata × strata` matrix. [`Gravity`](@ref) is the worked example.

The renewal draws it before the scan, through the same seam that resolves a
prior-carrying [`AbstractRenewalModifier`](@ref).
Its variables are namespaced under `mixing`, so a fixed and an inferred
coupling differ in the chain and nowhere else.
"""
abstract type AbstractMixingModel <: AbstractComposableModel end

@doc raw"""
Resolve a renewal's `mixing` slot into the coupling passed to
[`renewal_recurrence`](@ref).

A fixed coupling (such as `I`, a matrix, or a ComposableRecurrences coupling)
samples nothing and is returned unchanged.
An [`AbstractMixingModel`](@ref) is drawn as a submodel prefixed with `mixing`.

# Arguments

  - `mixing`: a fixed coupling or an [`AbstractMixingModel`](@ref).
  - `n`: the renewal's [`ModelShape`](@ref).

# Examples
```jldoctest resolve_coupling; output = false
using ComposableTuringIDModels, LinearAlgebra
ComposableTuringIDModels.resolve_coupling(I, 10)()
nothing
# output
```
"""
@model function resolve_coupling(mixing, n)
    return mixing
end

@model function resolve_coupling(model::AbstractMixingModel, n)
    mixing ~ as_turing_submodel(model, n; prefix = true)
    return mixing
end

# The renewal recurrence a generation interval and a coupling make.
# The interval runs lag 1 first, as ComposableRecurrences takes it.
# A `strata × lags` interval is one row per stratum.
# A `strata × strata × lags` coupling carries a generation interval per pair
# of strata (see `pairwise_generation_time`), so it is the kernel and the shared
# interval only sets the seeding window: its length and decay rate.
_renewal_kernel(interval::AbstractVector) = interval
_renewal_kernel(interval::AbstractMatrix) = PerStratum(interval)

@doc raw"""
Build the ComposableRecurrences `Recurrence` for a renewal process from a
generation interval, a resolved coupling and a tuple of resolved modifiers.

A vector `generation_time` is shared across strata, a `strata × lags` matrix
gives one interval per stratum, and a `strata × strata × lags` coupling supplies
one generation interval per ordered pair of strata (see
[`pairwise_generation_time`](@ref)).

# Arguments

  - `generation_time`: discrete generation interval vector or `strata × lags` matrix.
  - `coupling`: resolved coupling operator (e.g. `I`, a matrix, or a 3-D array).
  - `modifiers`: tuple of resolved ComposableRecurrences modifiers.

# Examples
```jldoctest renewal_recurrence; output = false
using ComposableTuringIDModels, LinearAlgebra
rec = ComposableTuringIDModels.renewal_recurrence([0.2, 0.3, 0.5], I, ())
rec([1.5, 1.2, 1.0]; history = [10.0, 12.0, 15.0])
nothing
# output
```
"""
function renewal_recurrence(interval, coupling, modifiers)
    return Recurrence(
        _renewal_kernel(interval); coupling = coupling, modifiers = modifiers
    )
end

function renewal_recurrence(
        interval, coupling::AbstractArray{<:Any, 3}, modifiers
    )
    size(coupling, 3) == _n_lags(interval) || throw(
        DimensionMismatch(
            "the pairwise mixing array has $(size(coupling, 3)) lags but " *
                "the generation interval, which sets the seeding window, " *
                "has $(_n_lags(interval))"
        )
    )
    return Recurrence(Pairwise(coupling); modifiers = modifiers)
end
