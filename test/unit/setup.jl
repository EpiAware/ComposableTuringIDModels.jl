# Setup shared by the unit tests, taken with `setup = [Common]`.

@testsnippet Common begin
    using ComposableTuringIDModels, Distributions, DynamicPPL, Random
    using DynamicPPL: DebugUtils
    using ComposableTuringIDModels: Aggregate, Hierarchy, IID, Intercept,
        MissingObservations, Renewal, Replicate, Stratify, forecast
    using ComposableTimeSeries: RandomWalk
    import ComposableTuringIDModels as C

    # Aggregation windows of a count reported on every seventh day.
    weekly = [0, 0, 0, 0, 0, 0, 7]

    # The parts most tests build on: a random walk, and infections that follow
    # it with and without a renewal.
    walk(; kwargs...) = LatentSeries(RandomWalk(); kwargs...)
    direct(; kwargs...) = DirectInfections(;
        Z = walk(), initialisation = Normal(), kwargs...
    )
    renewal(; kwargs...) = Renewal(;
        generation_time = [0.2, 0.3, 0.5], rt = walk(),
        initialisation = Normal(), kwargs...
    )

    simulate(args...) = as_turing_model(args...)()
    log_joint(model) = logjoint(model, VarInfo(model))
    variables(model) = string.(keys(rand(model)))
    # The first part of each name, which is the prefix of a drawn submodel.
    prefixes(model) = Set(first.(eachsplit.(variables(model), ".")))
end

@testsnippet LogDensities begin
    import LogDensityProblems as LDP
    using DynamicPPL: LinkAll, LogDensityFunction, getlogjoint_internal

    # The log density a sampler sees and a point to evaluate it at.
    function log_density(model)
        density = LogDensityFunction(model, getlogjoint_internal, LinkAll())
        return density, randn(Xoshiro(1), LDP.dimension(density)) ./ 2
    end
end
