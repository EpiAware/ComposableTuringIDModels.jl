# Null latent model (generates `nothing`).

@doc raw"""
A null latent model that generates `nothing` (no latent variables).

# Examples
```jldoctest Null
using ComposableTuringIDModels
using ComposableTuringIDModels: Null
null = Null()
mdl = as_turing_model(null, 10)
isnothing(mdl())

# output

true
```
"""
struct Null <: AbstractPriorModel end

@model function as_turing_model(model::Null, n::Int)
    return nothing
end
