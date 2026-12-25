# Shape helpers: the two shapes a component's `n` argument can take.

@doc raw"""
The shape a shape-aware component's `n` argument can take.

`n::Int` asks for a length-`n` path; `n::Dims{2}` asks for an
`(n_strata, n_time)` matrix, which is `size(I_t)` for a stratified infection
process. A bare `Distribution` is the one exception to the contract: it ignores
whichever shape it is asked for and draws a single scalar.

# Examples
```jldoctest ModelShape; output = false
using ComposableTuringIDModels: ModelShape
ModelShape
nothing
# output
```
"""
const ModelShape = Union{Int, Dims{2}}

@doc raw"""
The time-axis length implied by a [`ModelShape`](@ref): `n` itself for a
length-`n` path, the second dimension for an `(n_strata, n_time)` matrix.
"""
_n_time(n::Int) = n
_n_time(n::Dims{2}) = n[2]

@doc raw"""
The number of strata implied by a [`ModelShape`](@ref): `1` for a length-`n`
path, the first dimension for an `(n_strata, n_time)` matrix.
"""
_n_strata(::Int) = 1
_n_strata(n::Dims{2}) = n[1]
