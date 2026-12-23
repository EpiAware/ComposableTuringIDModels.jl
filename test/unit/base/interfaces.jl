# The roles of the package and what a component has to do to take one.

@testitem "the roles are separate branches of one tree" setup = [Common] begin
    roles = (
        C.AbstractPriorModel, C.AbstractInfectionModel,
        C.AbstractObservationModel,
    )
    for role in roles
        @test role <: C.AbstractComposableModel
        @test !any(other -> role <: other, filter(!=(role), roles))
    end
    @test C.AbstractObservationErrorModel <: C.AbstractObservationModel
end

@testitem "latent models and latent manipulators are AbstractPriorModel" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: IID, RepeatEach
    using ComposableTimeSeries: RandomWalk, AR, ARIMA, MA
    using ComposableTuringIDModels: AbstractPriorModel, Intercept, Null
    # Concrete latent models.
    for m in (
            IID(Normal()), HierarchicalNormal(), LatentSeries(
                RandomWalk()
            ), LatentSeries(AR(1)), LatentSeries(MA(1)),
            Intercept(Normal()), FixedIntercept(0.1), Null(), HilbertSpaceGP(
                ; length_scale = Gamma(2, 5)
            ),
            ExactGP(; length_scale = Gamma(2, 5)),
        )
        @test m isa AbstractPriorModel
    end
    # A wrapped/combined latent is still a latent (the key compositional
    # contract).
    ar = LatentSeries(AR(1))
    @test TransformLatentModel(ar, x -> exp.(x)) isa AbstractPriorModel
    @test PrefixLatentModel(; model = ar, prefix = "P") isa AbstractPriorModel
    @test RecordExpectedLatent(ar) isa AbstractPriorModel
    @test CombineLatentModels(
        [Intercept(Normal()), LatentSeries(AR(1))]
    ) isa AbstractPriorModel
    @test ConcatLatentModels(
        [Intercept(Normal()), LatentSeries(AR(1))]
    ) isa AbstractPriorModel
    @test BroadcastLatentModel(
        LatentSeries(RandomWalk()), 7, RepeatEach()
    ) isa AbstractPriorModel
    @test LatentSeries(ARIMA(1, 1, 1)) isa AbstractPriorModel
end

@testitem "infection and observation models take their roles" setup = [Common] begin
    using OrdinaryDiffEq: OrdinaryDiffEq

    for model in (direct(), ExpGrowthRate(; rt = walk()), renewal())
        @test model isa C.AbstractInfectionModel
    end
    # The parameters of an ODE are a latent model of the process that uses them.
    sir = SIRParams(;
        tspan = (0.0, 30.0), infectiousness = LogNormal(log(0.3), 0.05),
        recovery_rate = LogNormal(log(0.1), 0.05),
        initial_prop_infected = Beta(1, 99)
    )
    @test sir isa C.AbstractPriorModel
    @test ODEProcess(; params = sir, sol2infs = sol -> sol[2, :]) isa
        C.AbstractInfectionModel

    counts = PoissonError()
    for model in (
            counts, NegativeBinomialError(), NormalError(), BinomialError(),
        )
        @test model isa C.AbstractObservationErrorModel
    end
    for model in (
            LatentDelay(counts, [0.5, 0.5]),
            Ascertainment(counts, FixedIntercept(0.1)),
            Aggregate(counts, [0, 7]), TransformObservationModel(counts),
            PrefixObservationModel(; model = counts, prefix = "P"),
            RecordExpectedObs(counts), SplitObservations(counts),
            SplitObservations((a = counts, b = counts)),
        )
        @test model isa C.AbstractObservationModel
        @test !(model isa C.AbstractObservationErrorModel)
    end
end

@testitem "a slot refuses a component of another role" setup = [Common] begin
    counts = PoissonError()
    @test_throws MethodError IDModel(counts, direct())
    @test_throws MethodError IDModel(walk(), counts)
    @test_throws MethodError IDProblem(counts, fill(5, 10))
    @test_throws Union{MethodError, TypeError} TransformLatentModel(counts, exp)
    @test_throws MethodError LatentDelay(walk(), [0.5, 0.5])
end

@testitem "reusable interface checkers confirm role conformance" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk, AR
    using ComposableTuringIDModels: implements_infection_interface,
        implements_observation_interface, implements_prior_interface
    using ComposableTuringIDModels: Matern52Kernel
    gen_int = [0.2, 0.3, 0.5]
    # Each checker is true for an in-role model implementing its
    # as_turing_model.
    @test implements_prior_interface(LatentSeries(RandomWalk()))
    @test implements_prior_interface(LatentSeries(AR(1)); n = 12)
    @test implements_prior_interface(
        HilbertSpaceGP(; length_scale = Gamma(2, 5)); n = 25
    )
    @test implements_prior_interface(
        HilbertSpaceGP(
            ; length_scale = Gamma(2, 5), kernel = Matern52Kernel()
        ); n = 25
    )
    @test implements_prior_interface(
        ExactGP(; length_scale = Gamma(2, 5)); n = 25
    )
    @test implements_infection_interface(
        DirectInfections(; Z = LatentSeries(RandomWalk()))
    )
    @test implements_infection_interface(
        Renewal(
            ; generation_time = gen_int, rt = LatentSeries(RandomWalk())
        ); n = 20
    )
    @test implements_observation_interface(PoissonError())
    @test implements_observation_interface(NegativeBinomialError())
    # A model is NOT in a role it does not belong to.
    @test !implements_observation_interface(LatentSeries(RandomWalk()))
    @test !implements_prior_interface(PoissonError())
    @test !implements_infection_interface(LatentSeries(RandomWalk()))
end

@testitem "a component from outside the package composes" setup = [Common] begin
    struct Constant <: C.AbstractPriorModel
        value::Float64
    end
    @model C.as_turing_model(m::Constant, n) = fill(m.value, n)

    custom = Constant(0.5)
    @test C.implements_prior_interface(custom)
    model = IDModel(direct(; Z = custom), PoissonError())
    @test simulate(model, missing, 10).Z_t == fill(0.5, 10)
end
