# Parameters that are one draw for a distribution and change over time for a
# process.

@testitem "a parameter is one draw or one for each step" setup = [Common, LogDensities] begin
    using ComposableTimeSeries: MA
    using ForwardDiff: gradient

    Random.seed!(1)
    n = 12
    counts = fill(5, n)
    # A process that has to stay positive is exponentiated.
    positive = TransformLatentModel(walk(), x -> exp.(x))
    observed(obs) = as_turing_model(IDModel(direct(), obs), counts, n)
    # The model with its default parameter, the same with a process, and the
    # name of the parameter.
    for (constant, varying, name) in (
            (
                observed(NegativeBinomialError()),
                observed(NegativeBinomialError(; cluster_factor = walk())),
                "cluster_factor",
            ),
            (
                observed(NormalError()),
                observed(NormalError(; std = positive)),
                "σ",
            ),
            (
                as_turing_model(HierarchicalNormal(), n),
                as_turing_model(HierarchicalNormal(; std = positive), n), "std",
            ),
            (
                as_turing_model(LatentSeries(MA(1)), n),
                as_turing_model(LatentSeries(MA(1); θ = walk()), n), "θ",
            ),
        )
        drawn(model) = filter(startswith(name), variables(model))
        @test drawn(constant) == [name]
        @test any(startswith("$name.ϵ_t"), drawn(varying))
        out = varying()
        @test length(out isa NamedTuple ? out.expected_y_t : out) == n

        density, x = log_density(varying)
        g = gradient(v -> LDP.logdensity(density, v), x)
        @test all(isfinite, g)
        @test !any(iszero, g)
    end
end
