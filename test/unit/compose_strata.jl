# Infection strata seen through a `SplitObservations` in a composed model.

@testitem "strata reach the streams with the weights of the map" setup = [Common] begin
    using LinearAlgebra: I

    Random.seed!(801)
    counts = PoissonError()
    level(x) = Normal(log(x), 0.2)
    pooled = direct(;
        Z = Stratify(walk(), Hierarchy(; across = IID(Normal(0, 0.5)))),
        initialisation = level(50)
    )
    patches = CombineInfections(
        [direct(; initialisation = level(x)) for x in (50, 30)],
        ["north", "south"]
    )
    names(n) = Tuple(Symbol.("group", 1:n))
    named(names) = NamedTuple{names}(map(_ -> counts, names))
    blank(n, days) = Matrix{Union{Missing, Float64}}(missing, n, days)
    both = [1.0 0.0; 0.0 1.0; 1.0 1.0]
    parts = [0.7; 0.3; 1.0;;]
    for (infection, obs, y, weights, streams) in (
            # One stream for each stratum, as many as the data has.
            (pooled, SplitObservations(counts), blank(3, 12), I(3), names(3)),
            (pooled, SplitObservations(counts), blank(5, 8), I(5), names(5)),
            # Three strata in one stream, which the map alone says.
            (
                pooled,
                SplitObservations(NegativeBinomialError(), [1.0 1.0 1.0]),
                blank(1, 14), [1.0 1.0 1.0], names(1),
            ),
            # Two strata and their sum.
            (
                pooled, SplitObservations(named((:a, :b, :total)), both),
                blank(3, 10), both, (:a, :b, :total),
            ),
            # Parts of a single stratum.
            (
                direct(; Z = Stratify(walk(), FixedIntercept(0.0))),
                SplitObservations(named((:young, :old)), parts[1:2, :]),
                blank(2, 12), parts[1:2, :], (:young, :old),
            ),
        )
        out = simulate(IDModel(infection, obs), y)
        days = size(y, 2)
        @test size(out.I_t) == (size(weights, 2), days)
        @test keys(out.generated_y_t) == streams
        @test all(==(days), length.(values(out.generated_y_t)))
        @test stack(values(out.expected_y_t); dims = 1) ≈ weights * out.I_t
    end
    # Infections that are one series, or several joined, take a plain length.
    blanks(names) = NamedTuple{names}(map(_ -> missing, names))
    for (infection, weights) in ((direct(), parts), (patches, both))
        model = IDModel(infection, SplitObservations(counts, weights))
        out = simulate(model, blanks((:x, :y, :total)), 12)
        strata = out.I_t isa Vector ? out.I_t' : out.I_t
        @test stack(values(out.expected_y_t); dims = 1) ≈ weights * strata
    end
    # The map gives the number of streams when there is no data.
    model = IDModel(pooled, SplitObservations(counts, [1.0 1.0 1.0]))
    out = simulate(model, missing, (3, 12))
    @test out.expected_y_t.group1 ≈ vec(sum(out.I_t; dims = 1))
    # It gives the number of infection strata too, which is otherwise that of
    # the streams.
    @test C.infection_strata(model.observation_model, 1) == 3
    for obs in (counts, SplitObservations(counts))
        @test C.infection_strata(obs, 4) == 4
    end

    @test_throws DimensionMismatch SplitObservations(
        named((:a, :b)), [1.0 0.0 0.0]
    )
end

@testitem "the length of a model is read from any form of data" setup = [Common] begin
    model = IDModel(direct(), PoissonError())
    y = fill(5, 14)
    @test variables(as_turing_model(model, y)) ==
        variables(as_turing_model(model, y, 14))
    for data in (y, Vector{Missing}(missing, 14))
        @test length(simulate(model, data).Z_t) == 14
    end
    # Neither of these has a length.
    for data in (missing, 20)
        @test_throws ArgumentError as_turing_model(model, data)
    end
end
