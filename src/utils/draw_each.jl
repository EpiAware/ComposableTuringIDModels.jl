# Drawing each model of a tuple as a submodel, in order, for every component
# that holds a collection of models.

const _MAX_UNROLLED = 16

# Define the model `name(models, result)`, which returns `result` of the tuple
# of draws.
#
# The draws are written out, one tilde per model, for each count up to
# `_MAX_UNROLLED`, and a longer tuple is drawn as that many blocks or fewer.
# A loop over a run-time count makes the objective infer `Any`.
# Each component defines its own, so one held inside another is not a recursion.
function _define_draws(name::Symbol)
    for N in 0:_MAX_UNROLLED
        draws = [Symbol(:draw_, i) for i in 1:N]
        steps = [:($(draws[i]) ~ to_submodel(models[$i], false)) for i in 1:N]
        @eval @model function $name(
                models::NTuple{$N, Any}, result = identity
            )
            $(steps...)
            return result(($(draws...),))
        end
    end
    return @eval function $name(models::Tuple, result = identity)
        return $name(map($name, _blocks(models)), result ∘ _join)
    end
end

# Split a tuple into at most `_MAX_UNROLLED` blocks, in order, and join the
# draws of the blocks again.
# Both are generated because `map` and slicing lose the types of a long tuple.
@generated function _blocks(models::NTuple{N, Any}) where {N}
    size = max(cld(N, _MAX_UNROLLED), _MAX_UNROLLED)
    blocks = map(Iterators.partition(1:N, size)) do block
        Expr(:tuple, (:(models[$i]) for i in block)...)
    end
    return Expr(:tuple, blocks...)
end
@generated function _join(blocks::Tuple)
    return Expr(:tuple, (:(blocks[$i]...) for i in 1:fieldcount(blocks))...)
end

# Prefix each model of a tuple by the matching name.
# The names are held in a type, because `DynamicPPL.prefix` only infers a
# concrete model type from a `Val` and not from a run-time `Symbol`.
@generated function _prefix_by_name(models::Tuple, ::Val{names}) where {names}
    prefixed = [
        :(prefix(models[$i], $(Val(names[i])))) for i in eachindex(names)
    ]
    return :(($(prefixed...),))
end

# Prefix each model of a tuple by a tag and its position: `param1`, `param2`.
function _prefix_by_position(models::Tuple, tag::Val)
    return _prefix_by_name(models, _positions(tag, Val(length(models))))
end
@generated function _positions(::Val{tag}, ::Val{N}) where {tag, N}
    return Val(ntuple(i -> Symbol(tag, i), N))
end
