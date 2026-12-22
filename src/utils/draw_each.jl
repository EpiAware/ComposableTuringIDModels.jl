# Drawing each model of a tuple as a submodel, in order, for every component
# that holds a collection of models.

const _MAX_UNROLLED = 16

# Define the model `name(models)`, which returns the tuple of draws.
#
# The draws are written out, one tilde per model, for each count up to
# `_MAX_UNROLLED`.
# A loop over a run-time count makes the objective infer `Any`, as does a model
# that recurses through nested submodels.
# Each component defines its own, so one held inside another is not a recursion.
# Longer tuples are drawn in blocks, which works but is not type stable.
function _define_draws(name::Symbol)
    for N in 0:_MAX_UNROLLED
        draws = [Symbol(:draw_, i) for i in 1:N]
        steps = [:($(draws[i]) ~ to_submodel(models[$i], false)) for i in 1:N]
        @eval @model function $name(models::NTuple{$N, Any})
            $(steps...)
            return ($(draws...),)
        end
    end
    return @eval @model function $name(models::Tuple)
        block ~ to_submodel($name(models[1:_MAX_UNROLLED]), false)
        others ~ to_submodel($name(models[(_MAX_UNROLLED + 1):end]), false)
        return (block..., others...)
    end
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
