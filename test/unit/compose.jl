@testitem "a composed model simulates, fits and samples" tags = [:sample] setup = [Common] begin
    using Turing
    Random.seed!(23)
    n = 20
    model = IDModel(direct(), NegativeBinomialError())
    prior = as_turing_model(model, missing, n)
    sim = prior()
    @test length(sim.generated_y_t) == length(sim.I_t) == length(sim.Z_t) == n
    @test all(>=(0), sim.I_t)

    # Simulated counts have `Missing` in their type, which the posterior drops.
    y = sim.generated_y_t
    @test eltype(y) >: Missing
    posterior = as_turing_model(model, y, n)
    @test !(eltype(posterior.args.y_t) >: Missing)
    @test isfinite(logjoint(posterior, rand(posterior)))
    @test size(sample(posterior, NUTS(), 50; progress = false), 1) == 50

    # A fixed or conditioned parameter is no longer drawn.
    @test "init_incidence" in variables(prior)
    fixed = fix(prior, (init_incidence = 0.0,))
    @test !("init_incidence" in variables(fixed))
    @test !("std" in variables(prior | (std = 0.1,)))
end

@testitem "a panel of groups samples under NUTS" tags = [:sample] setup = [Common] begin
    using Turing
    Random.seed!(388)
    model = IDModel(
        direct(;
            Z = Stratify(
                walk(),
                Hierarchy(;
                    mean = Normal(0.0, 0.5), across = IID(Normal(0.0, 0.5))
                )
            ),
            initialisation = Normal(log(50.0), 0.2)
        ),
        SplitObservations(PoissonError())
    )
    sim = simulate(model, Matrix{Union{Missing, Float64}}(missing, 5, 16))
    y = Float64.(stack(values(sim.generated_y_t); dims = 1))
    chain = sample(
        as_turing_model(model, y),
        NUTS(0.8; adtype = Turing.AutoForwardDiff()), 30; progress = false
    )
    @test size(chain, 1) == 30
end

@testitem "concrete_observations keeps missing out of the types of the data" setup = [Common] begin
    using ComposableTuringIDModels: concrete_observations

    ragged(values...) = Union{Missing, Int}[values...]
    # Data with no gaps is narrowed, and left alone when it already is.
    @test concrete_observations(ragged(1, 2, 3)) isa Vector{Int}
    y = [1, 2, 3]
    @test concrete_observations(y) === y
    # A gap splits a vector into its values and a mask, in every stream.
    streams = concrete_observations(
        (a = ragged(1, missing, 3), b = ragged(missing, 5, 6), N = [10, 10])
    )
    @test streams.a isa MissingObservations
    @test streams.b isa MissingObservations
    @test streams.N == [10, 10]
    @test !(eltype(streams.a.value) >: Missing)
    @test streams.a.present == [true, false, true]
    @test streams.a.value[[1, 3]] == [1, 3]

    # A series with nothing in it asks for a simulation of its length.
    blank = concrete_observations(ragged(missing, missing, missing))
    @test blank isa Vector{Missing}
    @test length(blank) == 3
    # These have no value type to keep the mask beside, or are read by row.
    for unchanged in (blank, missing, Union{Missing, Int}[1 2; missing 4])
        @test concrete_observations(unchanged) === unchanged
    end
    # An abstract type has no zero to put behind the mask, so the data is
    # copied to keep draws out of the caller's array.
    abstract = Union{Missing, Real}[1, missing, 3.0]
    copied = concrete_observations(abstract)
    @test isequal(copied, abstract)
    copied[2] = 99
    @test ismissing(abstract[2])

    triangle = ReportingTriangle(
        Union{Missing, Int}[1 2; 3 4], trues(2, 2), 1
    )
    narrowed = concrete_observations(triangle)
    @test narrowed.counts isa Matrix{Int}
    @test narrowed.observed === triangle.observed
    @test narrowed.Dmax == triangle.Dmax
end

@testitem "every latent × error-model pairing keeps its names apart" setup = [Common] begin
    using ComposableTimeSeries: AR, MA
    length_scale = truncated(Normal(0, 10); lower = 1)
    # Pins that only the Gaussian processes collide, and only on `σ`.
    latents = (
        walk(), LatentSeries(AR(1)), LatentSeries(MA(1)), IID(Normal()),
        Intercept(Normal()), HierarchicalNormal(),
        HilbertSpaceGP(; length_scale, m = 5), ExactGP(; length_scale),
    )
    # `BinomialError` needs a trials series, so it is out of the sweep.
    errors = (PoissonError(), NegativeBinomialError(), NormalError())
    n = 20
    function checks(latent, error_model)
        model = as_turing_model(
            IDModel(renewal(; rt = latent), error_model), fill(10.0, n), n
        )
        return DebugUtils.check_model(model; error_on_failure = false)
    end
    for latent in latents, error_model in errors
        collides = latent isa Union{HilbertSpaceGP, ExactGP} &&
            error_model isa NormalError
        @test checks(latent, error_model) == !collides
        # Prefixing must work for every pairing, not just the colliding one.
        prefixed = PrefixLatentModel(; model = latent, prefix = "latent")
        @test checks(prefixed, error_model)
    end
end
