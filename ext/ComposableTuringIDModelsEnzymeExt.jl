# Enzyme AD-safety machinery: the rebuild of a partially missing series is marked
# inactive.
# The matching `deepcopy` rule for missing-bearing conditioning data lives in
# `EpiAwareADTools.jl`, which `CensoredDistributions.jl` loads, so it is not
# repeated here: defining it twice is a method overwrite that breaks
# precompilation of any environment that loads Enzyme.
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

# The returned quantities carry no derivative of the log density, so the call
# is inactive.
function EnzymeRules.inactive(
        ::typeof(ComposableTuringIDModels._returned_quantities), ::Any, ::Any
    )
    return nothing
end

end # module ComposableTuringIDModelsEnzymeExt
