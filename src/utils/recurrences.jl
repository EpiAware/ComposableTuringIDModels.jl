# Helpers for the ComposableRecurrences calls the latent and infection models
# share.

const _UNIT_LAG = [1.0]

# A scalar seed is one lag.
_history(x::Real) = [x]
_history(x::AbstractVector) = x
_strata_history(x::Real) = [x]
_strata_history(x::AbstractVector) = reshape(x, :, 1)

# The running total of `add` from `history`, a unit lag-1 `Recurrence`.
_cumulate(history, add) = Recurrence(_UNIT_LAG)(1.0; history = history, add = add)

# The series `init` extended by `Recurrence(kernel)` with `gain` and the
# innovations `add`, `init` first.
function _extend(kernel, gain, init, add)
    return Recurrence(kernel)(
        gain; history = _history(init), add = add, include_history = true
    )
end
