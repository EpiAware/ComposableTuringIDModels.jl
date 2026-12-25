# Concrete broadcast rules: repeat-each and repeat-block.

@doc raw"""
Broadcast rule that repeats the latent process at each position within a period
(e.g. a fixed day-of-week effect).

# Examples
```jldoctest RepeatEach; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatEach
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(RepeatEach(), [1, 2], 10, 2)
nothing
# output
```
"""
struct RepeatEach <: AbstractBroadcastRule end

broadcast_n(::RepeatEach, n, period) = period

function broadcast_rule(::RepeatEach, latent, n, period)
    length(latent) == period || throw(
        DimensionMismatch("length(latent) must equal period")
    )
    broadcast_latent = repeat(latent; outer = ceil(Int, n / period))
    return broadcast_latent[1:n]
end

@doc raw"""
Broadcast rule that repeats the latent process in blocks of length `period`
(e.g. a piecewise-constant weekly process).

# Examples
```jldoctest RepeatBlock; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: RepeatBlock
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(RepeatBlock(), [1, 2, 3, 4, 5], 10, 2)
nothing
# output
```
"""
struct RepeatBlock <: AbstractBroadcastRule end

broadcast_n(::RepeatBlock, n, period) = ceil(Int, n / period)

function broadcast_rule(::RepeatBlock, latent, n, period)
    n <= period * length(latent) || throw(
        ArgumentError("n must be ≤ period * length(latent)")
    )
    broadcast_latent = [latent[j] for j in 1:length(latent) for _ in 1:period]
    return broadcast_latent[1:n]
end

@doc raw"""
Broadcast rule that places the latent process on a declared index window and
returns zero at every index outside it.

The inner process is generated over `length(window)` steps, so it costs nothing
outside the window and its own dynamics run only across it.

# Examples
```jldoctest InWindow; output = false
using ComposableTuringIDModels
using ComposableTuringIDModels: InWindow
using ComposableTuringIDModels: broadcast_rule
broadcast_rule(InWindow(2:3), [1.0, 2.0], 5, 1)
nothing
# output
```

## Fields

  - `window`: the index window the process is placed on.
"""
struct InWindow{R <: AbstractUnitRange{<:Integer}} <: AbstractBroadcastRule
    "The index window the process is placed on."
    window::R

    function InWindow(window::AbstractUnitRange{<:Integer})
        !isempty(window) || throw(
            ArgumentError("window must contain at least one index")
        )
        first(window) >= 1 || throw(
            ArgumentError("window must start at index 1 or later")
        )
        return new{typeof(window)}(window)
    end
end

function _check_window(window, n)
    last(window) <= n ||
        throw(ArgumentError("window $window must lie within 1:$n"))
    return nothing
end

# The window is what distinguishes one `InWindow` from another, so it belongs in
# the label.
_rule_label(rule::InWindow) =
    string(nameof(typeof(rule)), "(", rule.window, ")")

broadcast_n(rule::InWindow, n, period) = length(rule.window)

function broadcast_rule(rule::InWindow, latent, n, period)
    w = rule.window
    _check_window(w, n)
    length(latent) == length(w) || throw(
        DimensionMismatch("length(latent) must equal length(window)")
    )
    offset = first(w) - 1
    z = zero(eltype(latent))
    return [i in w ? latent[i - offset] : z for i in 1:n]
end
