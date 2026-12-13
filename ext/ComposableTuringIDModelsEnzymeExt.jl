# Enzyme AD-safety machinery: `deepcopy` of missing-bearing conditioning data
# and the rebuild of a partially missing series are marked inactive.
# The `deepcopy` rule is a generic DynamicPPL/Enzyme fix, so it belongs in
# `EpiAwareADTools.jl`.
module ComposableTuringIDModelsEnzymeExt

using ComposableTuringIDModels: ComposableTuringIDModels, MissingObservations
using Enzyme: Enzyme
using Enzyme.EnzymeRules: EnzymeRules

# Rebuilding a partially missing series is data only, and its
# `Union{Missing, T}` vector fails Enzyme's type analysis, so it is inactive.
function EnzymeRules.inactive(
        ::typeof(ComposableTuringIDModels._restore_missing),
        ::MissingObservations
    )
    return nothing
end

# Keep the `T <: Real` bound. `Union{Missing, Any}` collapses to `Any`, so a
# wider signature would also match `deepcopy(::Vector{Any})` and silently zero a
# real tangent.
function EnzymeRules.inactive(
        ::typeof(deepcopy),
        ::AbstractArray{Union{Missing, T}}
    ) where {T <: Real}
    return nothing
end

end # module ComposableTuringIDModelsEnzymeExt
