# Poisson observation-error model.

@doc raw"""
A Poisson observation-error model.
The data are whole numbers from 0 up, with `missing` where there is no count.

A count above zero is impossible where the expected value is exactly zero, so
it scores `-Inf`, and a sampler that starts there fails.
The usual causes are a delay with no mass at the lag that count needs, or
infections that have died out.
Use a delay that covers the lag, or let infections in from outside with
[`ImportedCases`](@ref).

# Examples
```jldoctest PoissonError; output = false
using ComposableTuringIDModels
poi = PoissonError()
mdl = as_turing_model(poi, missing, fill(10, 10))
rand(mdl)
nothing
# output
```
"""
struct PoissonError <: AbstractObservationErrorModel end

observation_error(::PoissonError, Y_t) = SafePoisson(Y_t)
