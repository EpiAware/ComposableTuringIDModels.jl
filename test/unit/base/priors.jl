# The prior slots: a distribution is one draw, a vector of them one draw each
# and a latent model a path.

@testitem "a slot draws a distribution, a vector or a path" setup = [Common] begin
    Random.seed!(100)
    @model function use(prior, n; kwargs...)
        slot ~ as_turing_submodel(prior, n; kwargs...)
        return slot
    end
    @test !(Normal() isa C.AbstractPriorModel)
    @test !C.implements_prior_interface(Normal())
    for draw in (simulate, use)
        value(args...) = draw === use ? use(args...)() : simulate(args...)
        @test value(Normal(), 4) isa Real
        for prior in (walk(), IID(Normal()), fill(Normal(), 6))
            path = value(prior, 6)
            @test length(path) == 6
            # No value is a repeat of another.
            @test allunique(path)
        end
        @test value([Dirac(1.0), Dirac(5.0)], 2) == [1.0, 5.0]
    end
    @test_throws Exception simulate([Normal(), Normal()], 3)
    # The innovations of eight steps are seven.
    @test_throws Exception simulate(
        LatentSeries(RandomWalk(); ϵ_t = [Normal(), Normal()]), 8
    )

    # A prefix puts the variables of a prior under the name of its slot.
    names(prefix) = variables(use(walk(), 6; prefix))
    @test Set(names(false)) == Set(["init", "std", "ϵ_t"])
    @test Set(names(true)) == Set("slot." .* names(false))
end

@testitem "a slot stores the prior it is given" setup = [Common] begin
    using ComposableTimeSeries: AR, MA

    d = truncated(Normal(0, 0.125); lower = 0)
    @test NormalError(d).std === d
    @test NegativeBinomialError(d).cluster_factor === d
    @test Intercept(; intercept = d).intercept === d
    @test HierarchicalNormal(d).std === d
    @test HierarchicalNormal(0.5, d).mean == 0.5

    coefficient(prior; order = 1) = LatentSeries(
        AR(order); φ = prior
    ).priors.φ
    @test coefficient(d) === d
    @test coefficient(walk()) isa LatentSeries
    # One prior serves every lag, and one lag is a single value.
    @test coefficient(d; order = 2) == filldist(d, 2)
    @test coefficient([d]) === d
    @test LatentSeries(MA(1); θ = [d]).priors.θ === d
    @test LatentSeries(AR(2); init = Normal(1, 1)).init ==
        (filldist(Normal(1, 1), 2),)
end

@testitem "a slot that wants a path makes one of a distribution" setup = [Common] begin
    using ComposableTimeSeries: AR, MA

    noise(prior; series = RandomWalk()) = LatentSeries(series; ϵ_t = prior)
    for (slot, model) in (
            (:ϵ_t, noise(Normal())), (:ϵ_t, noise(Normal(); series = AR(1))),
            (:ϵ_t, noise(Normal(); series = MA(1))),
            (:Z, DirectInfections(; Z = Normal())),
            (:rt, ExpGrowthRate(; rt = Normal())),
            (:rt, renewal(; rt = Normal())),
            (:across, Hierarchy(; across = Normal())),
        )
        @test getfield(model, slot) isa Intercept
        out = simulate(model, 8)
        @test length(out isa NamedTuple ? out.I_t : out) == 8
    end
    # Anything that already gives a path is left alone.
    for path in (walk(), IID(Normal()), Intercept(Normal()))
        @test noise(path).ϵ_t === path
        @test C.path_prior(path) === path
    end
    for join in (ConcatLatentModels, CombineLatentModels)
        @test length(simulate(join([Normal(), walk()]), 10)) == 10
    end

    # A component author reaches these by the name of the package.
    for name in (:at, :path_prior)
        @test Base.ispublic(C, name)
        @test !Base.isexported(C, name)
    end
    @test C.at(0.5, 3) == 0.5
    @test C.at([0.1, 0.2, 0.3], 2) == 0.2
end

@testitem "models with a process as a prior sample under NUTS" tags = [:sample] setup = [Common] begin
    using Turing
    using ComposableTimeSeries: AR

    Random.seed!(180)
    # The walk of the coefficient has the same variable names as the series.
    nested = as_turing_model(LatentSeries(AR(1); φ = walk()), 8)
    growth = IDModel(renewal(; rt = IID(Normal())), PoissonError())
    y = simulate(growth, missing, 8).generated_y_t
    for model in (nested, as_turing_model(growth, y, 8))
        chain = sample(
            model, NUTS(0.8; adtype = Turing.AutoForwardDiff()), 30;
            progress = false
        )
        @test size(chain, 1) == 30
    end
end

@testitem "a vector of priors of different types is one concrete prior" setup = [Common] begin
    using ComposableTimeSeries: AR

    mixed = [Normal(0.5, 0.1), truncated(Normal(0.2, 0.1), 0, 1)]
    model = as_turing_model(LatentSeries(AR(2); φ = mixed, init = mixed), 6)
    draw = rand(model)
    # The names and the vectors in a chain are those of any other prior.
    @test Set(variables(model)) == Set(["φ", "init", "std", "ϵ_t"])
    @test draw[@varname(φ)] isa Vector{Float64}

    # The joint density is the sum of each prior's.
    noise = truncated(Normal(0, 0.1); lower = 0)
    fixed = LatentSeries(
        AR(2); φ = mixed, init = mixed, ϵ_t = HierarchicalNormal(std = noise)
    )
    values = Dict(
        @varname(φ) => [0.4, 0.3], @varname(init) => [0.6, 0.1],
        @varname(std) => 0.05, @varname(ϵ_t) => [0.1, -0.2, 0.3, 0.4]
    )
    @test logjoint(as_turing_model(fixed, 6), values) ≈
        sum(logpdf.(mixed, [0.4, 0.3])) + sum(logpdf.(mixed, [0.6, 0.1])) +
        logpdf(noise, 0.05) + sum(logpdf.(Normal(), [0.1, -0.2, 0.3, 0.4]))

    # An infection model takes one level for each stratum this way.
    path = Stratify(walk(), Hierarchy(; across = mixed))
    for infections in (
            direct(; Z = path, initialisation = mixed),
            ExpGrowthRate(; rt = path, initialisation = mixed),
            renewal(; rt = path, initialisation = mixed),
        )
        @test isconcretetype(typeof(infections))
        @test infections.initialisation isa MultivariateDistribution
        @test size(simulate(infections, (2, 5)).I_t) == (2, 5)
        @test_throws DimensionMismatch simulate(infections, (3, 5))
    end
end
