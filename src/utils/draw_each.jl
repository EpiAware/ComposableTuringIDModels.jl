# Draw each element of a tuple as a prefixed submodel, in order.
# Shared by the renewal modifier seam and the time-varying delay parameters.
#
# The recursion is structural, over the tuple rather than an index into it, so
# each level has a concrete tuple type.
# Each draw is prefixed by the `Val` tag and its position (`modifier_1`,
# `param2`, ...),
# so two draws of the same kind cannot collide on a variable name.
# The draws are passed down and returned from the last level, not splatted back
# up: Enzyme rejects the splat when the levels mix an item that draws parameters
# with one that draws none.
# Items for which `is_fixed` holds draw nothing and are resolved by the plain
# function `make_fixed(item, n)`, with no submodel level.
# The tag and the position are `Val`s, so each prefix is a constant of the
# type and the model infers a concrete type.
# A run-time `Symbol` prefix does not.

# The prefix `Val` for a tag and a position, built at compile time.
@generated function _draw_prefix(::Val{T}, ::Val{I}) where {T, I}
    return :(Val($(QuoteNode(Symbol(T, I)))))
end

@model function _draw_each(
        items::Tuple{}, n, tag, index, drawn, is_fixed, make_fixed
    )
    return drawn
end
@model function _draw_each(
        items::Tuple, n, tag, index, drawn, is_fixed, make_fixed
    )
    if all(is_fixed, items)
        return (drawn..., map(item -> make_fixed(item, n), items)...)
    end
    if is_fixed(first(items))
        draw = make_fixed(first(items), n)
    else
        draw ~ to_submodel(
            prefix(as_turing_model(first(items), n), _draw_prefix(tag, index)),
            false
        )
    end
    complete ~ to_submodel(
        _draw_each(
            Base.tail(items), n, tag, _next_position(index), (drawn..., draw),
            is_fixed,
            make_fixed
        ),
        false
    )
    return complete
end

_next_position(::Val{I}) where {I} = Val(I + 1)

# The usual entry: start at the first position with nothing drawn yet.
# `make_fixed` is only called when `is_fixed` holds, so its default is unused
# when nothing is fixed.
function _draw_each(
        items, n, tag, is_fixed = Returns(false), make_fixed = nothing
    )
    return _draw_each(items, n, tag, Val(1), (), is_fixed, make_fixed)
end
