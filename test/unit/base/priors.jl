@testitem "AbstractPriorModel role: latent-as-prior, not bare distributions" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: RandomWalk, AR
    using ComposableTuringIDModels: AbstractPriorModel,
        implements_prior_interface
    # Latent models satisfy the prior contract, so they are prior models.
    @test LatentSeries(RandomWalk()) isa AbstractPriorModel
    @test LatentSeries(AR(1)) isa AbstractPriorModel
    # A bare Distribution is not a prior model (it composes through the seam).
    @test !(Normal() isa AbstractPriorModel)
    @test implements_prior_interface(LatentSeries(RandomWalk()))
    @test !implements_prior_interface(Normal())
end

@testitem "as_turing_submodel composes a component or a raw prior" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: IID
    using ComposableTimeSeries: RandomWalk
    Random.seed!(100)
    # The seam threads a component or a raw prior through a submodel.
    @model function use_prior(prior, n)
        θ ~ as_turing_submodel(prior, n)
        return θ
    end
    # A bare Distribution flows through the seam as a single scalar RV.
    @test use_prior(Normal(), 4)() isa Real
    # A process flows through as a length-n path; IID() gives n i.i.d. draws.
    @test length(use_prior(LatentSeries(RandomWalk()), 6)()) == 6
    @test length(use_prior(IID(Normal()), 6)()) == 6
    @test length(use_prior([Normal(), Normal()], 2)()) == 2
end

@testitem "as_turing_submodel prefix kwarg namespaces inner variables" begin
    using ComposableTuringIDModels, Turing
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    # prefix = true names the inner variables under the slot's LHS name, so a
    # RandomWalk's `init`/`ϵ_t` become `z.init...`/`z.ϵ_t...`.
    @model function prefixed(m, n)
        z ~ as_turing_submodel(m, n; prefix = true)
        return z
    end
    prefixed_keys = string.(
        keys(VarInfo(prefixed(LatentSeries(RandomWalk()), 6)))
    )
    @test all(startswith("z."), prefixed_keys)
    @test any(occursin("init", k) for k in prefixed_keys)
    # prefix = false (the default) keeps the inner variables flat, unprefixed.
    @model function flat(m, n)
        z ~ as_turing_submodel(m, n; prefix = false)
        return z
    end
    flat_keys = string.(keys(VarInfo(flat(LatentSeries(RandomWalk()), 6))))
    @test !any(startswith("z."), flat_keys)
    @test any(occursin("init", k) for k in flat_keys)
end

@testitem "as_turing_model over a Distribution draws a single scalar" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: IID
    Random.seed!(101)
    # The single seam draws a bare Distribution as ONE scalar RV (a constant, no
    # length-n allocation); `n` is ignored.
    @test as_turing_model(Normal(), 5)() isa Real
    @test as_turing_model(Normal(), 1)() isa Real
    # For n i.i.d. draws use the explicit IID() component instead.
    v = as_turing_model(IID(Normal()), 5)()
    @test length(v) == 5
    @test !all(==(first(v)), v)
end

@testitem "as_turing_model over a vector gives one draw per element" begin
    using ComposableTuringIDModels, Distributions, Random
    Random.seed!(102)
    # A homogeneous vector still gives two independent draws, not one shared
    # value repeated. This is the AR/MA per-lag coefficient semantics.
    vh = as_turing_model([Normal(), Normal()], 2)()
    @test length(vh) == 2
    @test vh[1] != vh[2]
    # Heterogeneous vector: product_distribution, element i from distribution i.
    vt = as_turing_model([Normal(0, 1), Normal(5, 0.1)], 2)()
    @test length(vt) == 2
    # The second is tight around 5, the first around 0.
    @test vt[2] > vt[1]
    # Length must match the vector length.
    @test_throws Exception as_turing_model([Normal(), Normal()], 3)()
end

@testitem "vector φ/θ prior ⇒ independent per-lag AR/MA coefficients" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: AR, MA
    Random.seed!(204)
    # Two identical per-lag priors draw two INDEPENDENT coefficients — a vector
    # prior is not a single shared coefficient repeated across lags.
    d = rand(
        as_turing_model(
            LatentSeries(
                AR(2); φ = [Normal(0.0, 1.0), Normal(0.0, 1.0)], init = Normal()
            ), 8
        )
    )
    φ = reduce(vcat, [d[k] for k in keys(d) if occursin("φ", string(k))])
    @test length(φ) == 2
    @test φ[1] != φ[2]
    Random.seed!(205)
    dm = rand(
        as_turing_model(
            LatentSeries(MA(2); θ = [Normal(0.0, 1.0), Normal(0.0, 1.0)]), 8
        )
    )
    θ = reduce(vcat, [dm[k] for k in keys(dm) if occursin("θ", string(k))])
    @test length(θ) == 2
    @test θ[1] != θ[2]
end

@testitem "bare latent-model-as-prior threads under a linked log-density" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: AR, RandomWalk
    using DynamicPPL: LogDensityFunction, VarInfo, link, getlogjoint
    import LogDensityProblems as LDP
    Random.seed!(180)
    # A bare process prior for a coefficient (a time-varying
    # coefficient path) used to sample via `rand` but ERROR as a linked
    # log-density, because the damping RandomWalk's inner `std`/`ϵ_t`/`init`
    # collided with the AR innovation's. The prior slot namespaces the whole
    # submodel (prefix-on `as_turing_submodel`), so they cannot collide.
    m = as_turing_model(LatentSeries(AR(1); φ = LatentSeries(RandomWalk())), 8)
    @test rand(m) !== nothing                        # sampled fine before too
    vi = link(VarInfo(m), m)
    ldf = LogDensityFunction(m, getlogjoint, vi)
    val = LDP.logdensity(ldf, zeros(LDP.dimension(ldf)))   # previously threw
    @test isfinite(val)
    # And it samples under NUTS end-to-end.
    chn = sample(
        m, NUTS(0.8; adtype = Turing.AutoForwardDiff()), 40;
        progress = false
    )
    @test size(chn, 1) == 40
end

@testitem "one prior for several lags is used for each of them" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR, MA
    prior = truncated(Normal(0, 0.05), 0, 1)
    two = LatentSeries(AR(2); φ = prior, init = Normal(1, 1))
    @test two.priors.φ == fill(prior, 2)
    @test two.init == (fill(Normal(1, 1), 2),)
    @test length(as_turing_model(two, 8)()) == 8
    # A single value is drawn as a scalar, however its prior was written.
    @test LatentSeries(AR(1); φ = [prior]).priors.φ === prior
    @test LatentSeries(MA(1); θ = [prior]).priors.θ === prior
end
@testitem "raw priors are stored unwrapped in component fields" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: AR, RandomWalk, MA
    using ComposableTuringIDModels: AbstractPriorModel, Intercept
    # Scalar prior slots hold the bare distribution (drawn with a native tilde).
    @test NormalError(truncated(Normal(0, 1), 0, Inf)).std isa Distribution
    @test NegativeBinomialError(
        truncated(Normal(0, 0.125); lower = 0)
    ).cluster_factor isa Distribution
    @test Intercept(; intercept = Normal()).intercept isa Distribution
    @test HierarchicalNormal(
        truncated(Normal(0, 1), 0, Inf)
    ).std isa Distribution
    # Vector prior slots hold the raw vector.
    @test LatentSeries(
        AR(2);
        φ = [Normal(), Normal()],
        init = [Normal(), Normal()]
    ).priors.φ isa AbstractVector
    # A process prior slot holds the latent model unchanged.
    @test LatentSeries(AR(1); φ = LatentSeries(RandomWalk())).priors.φ isa
        LatentSeries
    # Positional bare-`Distribution` constructor forms build valid latents.
    for m in (
            HierarchicalNormal(truncated(Normal(0, 1), 0, Inf)),
            HierarchicalNormal(0.5, truncated(Normal(0, 1), 0, Inf)),
            Intercept(; intercept = Normal()),
        )
        @test m isa AbstractPriorModel
    end
end

@testitem "bare Distribution in a PATH slot auto-wraps as a constant Intercept" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Renewal, IID, RepeatEach, Hierarchy
    using ComposableTimeSeries: RandomWalk, AR, MA
    using ComposableTuringIDModels: Intercept, broadcast_rule
    Random.seed!(210)
    # A length-`n` PATH slot (an innovation `ϵ_t`, or a latent `Z` / `rt`) given
    # a
    # bare `Distribution` is wrapped in an `Intercept` at construction, so the
    # stored field is a constant path — never a scalar that would silently
    # produce
    # a length-1 result.
    @test LatentSeries(RandomWalk(); ϵ_t = Normal()).ϵ_t isa Intercept
    @test LatentSeries(AR(1); ϵ_t = Normal()).ϵ_t isa Intercept
    @test LatentSeries(MA(1); ϵ_t = Normal()).ϵ_t isa Intercept
    @test DirectInfections(; Z = Normal()).Z isa Intercept
    @test ExpGrowthRate(; rt = Normal()).rt isa Intercept
    @test Renewal(; generation_time = [0.2, 0.3, 0.5], rt = Normal()).rt isa
        Intercept
    # And the resulting model yields a length-`n` path, not a scalar.
    @test length(
        as_turing_model(LatentSeries(RandomWalk(); ϵ_t = Normal()), 6)()
    ) == 6
    @test length(as_turing_model(LatentSeries(AR(1); ϵ_t = Normal()), 6)()) == 6
    @test length(as_turing_model(LatentSeries(MA(1); ϵ_t = Normal()), 6)()) == 6
    @test length(
        as_turing_model(DirectInfections(; Z = Normal()), 6)().I_t
    ) == 6
    @test length(
        as_turing_model(
            Renewal(; generation_time = [0.2, 0.3, 0.5], rt = Normal()), 8
        )().I_t
    ) ==
        8
    # A process, an explicit `IID`, or an explicit `Intercept` passes through
    # unchanged (no double-wrapping).
    @test LatentSeries(
        RandomWalk(); ϵ_t = LatentSeries(RandomWalk())
    ).ϵ_t isa LatentSeries
    @test LatentSeries(RandomWalk(); ϵ_t = IID(Normal())).ϵ_t isa IID
    @test LatentSeries(
        RandomWalk(); ϵ_t = Intercept(Normal())
    ).ϵ_t isa Intercept
    # A per-step PARAMETER slot is UNAFFECTED: a bare `Distribution` stays a
    # scalar
    # constant (drawn with a native tilde), not an `Intercept`.
    @test LatentSeries(AR(1); φ = Normal()).priors.φ isa Distribution
    @test !(LatentSeries(AR(1); φ = Normal()).priors.φ isa Intercept)
    @test NormalError(truncated(Normal(0, 1), 0, Inf)).std isa Distribution
    # Manipulators that thread an inner LATENT path wrap a bare `Distribution`
    # too.
    @test TransformLatentModel(Normal(), x -> x).model isa Intercept
    @test BroadcastLatentModel(
        Normal(); period = 7, broadcast_rule = RepeatEach()
    ).model isa Intercept
    @test RecordExpectedLatent(Normal()).model isa Intercept
    @test Hierarchy(; across = Normal()).across isa Intercept
    @test Hierarchy(
        ; across = IID(Normal())
    ).across isa IID   # process passes through
    # Combine/Concat members are namespaced (prefix-wrapped) around the wrapped
    # constant, and still generate a length-`n` series with a bare member.
    @test length(
        as_turing_model(
            ConcatLatentModels([Normal(), LatentSeries(AR(1))]), 10
        )()
    ) == 10
    @test length(
        as_turing_model(
            CombineLatentModels([Normal(), LatentSeries(AR(1))]), 10
        )()
    ) == 10
end

@testitem "component-author widening helpers are public, not exported" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: RandomWalk
    # `public` (documented API, not brought into scope by `using`): a custom
    # component's constructor/recursion reaches these under the module name.
    for name in (:at, :path_prior)
        @test Base.ispublic(ComposableTuringIDModels, name)
        @test !Base.isexported(ComposableTuringIDModels, name)
    end
    # Not brought into scope by a plain `using`.
    @test !isdefined(@__MODULE__, :at)
    @test !isdefined(@__MODULE__, :path_prior)
    # Behaviour, reached via the qualified public name.
    @test ComposableTuringIDModels.at(0.5, 3) == 0.5
    @test ComposableTuringIDModels.at([0.1, 0.2, 0.3], 2) == 0.2
    @test ComposableTuringIDModels.path_prior(Normal()) isa
        ComposableTuringIDModels.Intercept
    @test ComposableTuringIDModels.path_prior(
        LatentSeries(RandomWalk())
    ) isa LatentSeries
end

@testitem "priors compose as submodels (distribution and latent)" begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: RandomWalk
    Random.seed!(103)
    # A RandomWalk used directly as a (time-varying) prior returns a length-n
    # path.
    @test length(as_turing_model(LatentSeries(RandomWalk()), 8)()) == 8
    # A scalar parameter is a plain native-tilde draw (no submodel):
    # NormalError's
    # σ has no `.θ` namespace path.
    draw = rand(as_turing_model(NormalError(), missing, fill(10.0, 5)))
    @test any(k -> occursin("σ", string(k)), keys(draw))
end

@testitem "a vector of priors of different types is one concrete prior" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL
    using ComposableTuringIDModels: Hierarchy, Renewal, Stratify
    using ComposableTimeSeries: AR, RandomWalk

    mixed = [Normal(0.5, 0.1), truncated(Normal(0.2, 0.1), 0, 1)]
    ar = LatentSeries(AR(2); φ = mixed, init = mixed)
    model = as_turing_model(ar, 6)
    draw = rand(model)
    # The names and the vectors in a chain are those of any other prior.
    @test Set(string.(keys(draw))) == Set(["φ", "init", "std", "ϵ_t"])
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
    path = Stratify(LatentSeries(RandomWalk()), Hierarchy(; across = mixed))
    for infections in (
            DirectInfections(; Z = path, initialisation = mixed),
            ExpGrowthRate(; rt = path, initialisation = mixed),
            Renewal(;
                generation_time = [0.5, 0.5], rt = path, initialisation = mixed
            ),
        )
        @test isconcretetype(typeof(infections))
        @test infections.initialisation isa MultivariateDistribution
        @test size(as_turing_model(infections, (2, 5))().I_t) == (2, 5)
        @test_throws DimensionMismatch as_turing_model(infections, (3, 5))()
    end
end
