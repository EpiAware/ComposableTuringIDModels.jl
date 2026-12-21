# Draw each element of a tuple as a prefixed submodel, in order.
# Shared by the renewal modifier seam and the time-varying delay parameters.
#
# Each draw is prefixed by the `Val` tag and its position (`modifier_1`,
# `param2`, ...), so two draws of the same kind cannot collide on a variable
# name.
# The tag and the position are `Val`s, so each prefix is a constant of the type
# and the model infers a concrete type.
# A run-time `Symbol` prefix does not.
# Items for which `is_fixed` holds draw nothing and are resolved by the plain
# function `make_fixed(item, n)`, with no submodel level.
#
# A tuple of up to `_MAX_UNROLLED` items is drawn by one model with a tilde per
# item.
# A model that recurses through nested submodels hits the compiler's recursion
# limit, so the whole objective infers `Any` once two items draw.
# Longer tuples fall back to that recursion, which works but is not type
# stable.

# The prefix `Val` for a tag and a position, built at compile time.
@generated function _draw_prefix(::Val{T}, ::Val{I}) where {T, I}
    return :(Val($(QuoteNode(Symbol(T, I)))))
end

const _MAX_UNROLLED = 6

# One tilde per item, written out for each tuple length.
for N in 1:_MAX_UNROLLED
    names = [Symbol(:draw_, i) for i in 1:N]
    steps = map(1:N) do i
        quote
            if is_fixed(items[$i])
                $(names[i]) = make_fixed(items[$i], n)
            else
                $(names[i]) ~ to_submodel(
                    prefix(
                        as_turing_model(items[$i], n),
                        _draw_prefix(tag, Val($i))
                    ),
                    false
                )
            end
        end
    end
    @eval @model function _draw_all(
            items::NTuple{$N, Any}, n, tag, is_fixed, make_fixed
        )
        $(steps...)
        return ($(names...),)
    end
end

# The recursive form for longer tuples.
# The draws are passed down and returned from the last level, not splatted back
# up: Enzyme rejects the splat when the levels mix an item that draws parameters
# with one that draws none.
@model function _draw_chain(
        items::Tuple{}, n, tag, index, drawn, is_fixed, make_fixed
    )
    return drawn
end
@model function _draw_chain(
        items::Tuple, n, tag, index, drawn, is_fixed, make_fixed
    )
    if is_fixed(first(items))
        draw = make_fixed(first(items), n)
    else
        draw ~ to_submodel(
            prefix(as_turing_model(first(items), n), _draw_prefix(tag, index)),
            false
        )
    end
    complete ~ to_submodel(
        _draw_chain(
            Base.tail(items), n, tag, _next_position(index),
            (drawn..., draw), is_fixed, make_fixed
        ),
        false
    )
    return complete
end

_next_position(::Val{I}) where {I} = Val(I + 1)

@model function _draw_all(items::Tuple, n, tag, is_fixed, make_fixed)
    drawn ~ to_submodel(
        _draw_chain(items, n, tag, Val(1), (), is_fixed, make_fixed), false
    )
    return drawn
end

@model function _draw_all(items::Tuple{}, n, tag, is_fixed, make_fixed)
    return ()
end

# The usual entry.
# `make_fixed` is only called when `is_fixed` holds, so its default is unused
# when nothing is fixed.
function _draw_each(
        items, n, tag, is_fixed = Returns(false), make_fixed = nothing
    )
    return _draw_all(items, n, tag, is_fixed, make_fixed)
end

# Draw each member of a tuple of already-namespaced models as a submodel, in
# order, member `i` with the shape `shapes[i]`, and return the tuple of draws.
# Used by `CombineLatentModels` and `ConcatLatentModels`.
# It is unrolled for the same reason as `_draw_all`.
for N in 1:_MAX_UNROLLED
    names = [Symbol(:latent_, i) for i in 1:N]
    steps = map(1:N) do i
        :($(names[i]) ~ as_turing_submodel(models[$i], shapes[$i]))
    end
    @eval @model function _draw_members(models::NTuple{$N, Any}, shapes)
        $(steps...)
        return ($(names...),)
    end
end

@model function _member_chain(models::Tuple{}, shapes, drawn)
    return drawn
end
@model function _member_chain(models::Tuple, shapes, drawn)
    latent ~ as_turing_submodel(first(models), first(shapes))
    complete ~ to_submodel(
        _member_chain(
            Base.tail(models), Base.tail(shapes), (drawn..., latent)
        ),
        false
    )
    return complete
end

@model function _draw_members(models::Tuple, shapes)
    drawn ~ to_submodel(_member_chain(models, shapes, ()), false)
    return drawn
end
