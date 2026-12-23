# Walking an observation chain and rebuilding it.

@testsnippet Chains begin
    using ComposableTuringIDModels: observation_components, rewrap, swap,
        wrapped_models

    counts, negbin = PoissonError(), NegativeBinomialError()
    pmf = [0.5, 0.3, 0.2]
    pair = SplitObservations((cases = counts, deaths = negbin))
    # Every component that wraps another, with what it wraps.
    wrappers = [
        LatentDelay(counts, pmf) => (counts,),
        LatentDelay(counts, Gamma(2.0, 1.0); max_delay = 10) => (counts,),
        Ascertainment(counts, FixedIntercept(0.1)) => (counts,),
        Ascertainment(counts, Normal(0.0, 0.1)) => (counts,),
        Ascertainment(
            counts, FixedIntercept(0.1); latent_prefix = ""
        ) => (counts,),
        Aggregate(counts, [0, 0, 3]) => (counts,),
        RecordExpectedObs(counts) => (counts,),
        TransformObservationModel(counts) => (counts,),
        PrefixObservationModel(counts, "a") => (counts,),
        RightTruncate(counts, [0.5, 1.0]) => (counts,),
        ReportTriangle(counts, [0.6, 0.4]) => (counts,),
        pair => (counts, negbin),
        # A template is one model however many streams the data has.
        SplitObservations(counts, [1.0 1.0]) => (counts,),
    ]
    types(chain) = nameof.(typeof.(observation_components(chain)))
end

@testitem "every wrapper reports and rebuilds what it wraps" setup = [Common, Chains] begin
    # A wrapper whose constructor changes an argument would rebuild to
    # something else without an error, so the comparison is field by field.
    same(a, b) = a == b
    same(a::Function, b::Function) = a === b
    same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) &&
        all(k -> same(a[k], b[k]), keys(a))
    same(a::C.AbstractComposableModel, b::C.AbstractComposableModel) =
        typeof(a) === typeof(b) &&
        all(f -> same(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))

    @test wrapped_models(counts) == ()
    @test rewrap(counts, ()) isa PoissonError
    for (wrapper, wrapped) in wrappers
        @test wrapped_models(wrapper) == wrapped
        @test same(rewrap(wrapper, wrapped), wrapper)
        # New models replace the old ones and nothing else.
        new = map(_ -> NormalError(), wrapped)
        rebuilt = rewrap(wrapper, new)
        @test wrapped_models(rebuilt) == new
        @test same(rewrap(rebuilt, wrapped), wrapper)
        # The number of them has to match.
        @test_throws ArgumentError rewrap(wrapper, ())
        @test_throws "wraps $(length(wrapped)) observation model(s)" rewrap(
            wrapper, (wrapped..., counts)
        )
    end
    @test_throws "2 were supplied" rewrap(
        LatentDelay(counts, pmf), (counts, counts)
    )
    @test_throws ArgumentError rewrap(counts, (counts,))
end

@testitem "observation_components walks a chain and its branches" setup = [Common, Chains] begin
    chain = LatentDelay(Ascertainment(counts, FixedIntercept(0.1)), pmf)
    # From the outside in.
    parts = observation_components(chain)
    @test length(parts) == 3
    @test parts[1] === chain
    @test parts[2] === chain.model
    @test parts[3] === counts
    @test observation_components(IDModel(direct(), chain)) == parts

    # Each stream in turn.
    split = SplitObservations(
        (cases = LatentDelay(counts, pmf), deaths = LatentDelay(negbin, pmf))
    )
    @test types(split) == [
        :SplitObservations, :LatentDelay, :PoissonError, :LatentDelay,
        :NegativeBinomialError,
    ]
end

@testitem "swap replaces the components a function picks" setup = [Common, Chains] begin
    chain = LatentDelay(
        Ascertainment(
            SplitObservations(
                (cases = counts, deaths = LatentDelay(counts, [0.2, 0.8]))
            ),
            FixedIntercept(0.1)
        ), pmf
    )
    to_negbin(x) = x isa PoissonError ? negbin : x
    before = types(chain)
    after = replace(before, :PoissonError => :NegativeBinomialError)
    @test types(swap(to_negbin, chain)) == after
    @test types(chain) == before

    # A model's infections are passed through as they are.
    model = IDModel(direct(), chain)
    swapped = swap(to_negbin, model)
    @test swapped isa IDModel
    @test swapped.infection_model === model.infection_model
    @test types(swapped) == after
end

@testitem "one stream can be replaced through its split" setup = [Common, Chains] begin
    chain = LatentDelay(
        SplitObservations((cases = counts, deaths = counts)), pmf
    )
    split = rewrap(chain.model, (chain.model.streams.cases, negbin))
    @test types(rewrap(chain, (split,))) == [
        :LatentDelay, :SplitObservations, :PoissonError,
        :NegativeBinomialError,
    ]
end
