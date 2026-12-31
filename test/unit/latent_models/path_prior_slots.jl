# A distribution in a slot that wants a path is stored as an `Intercept`, one
# draw for the whole path, however the component is built.

@testitem "a path slot is widened by every constructor and only once" setup = [Common] begin
    using ComposableTuringIDModels: path_prior

    d = Normal(0, 0.05)
    @test path_prior(path_prior(d)) === path_prior(d)
    for (positional, keyword, slots, n) in (
            (Stratify(d, d, +), Stratify(d, d), (:shared, :across), (3, 20)),
            (
                DirectInfections(d, exp, Normal()), DirectInfections(; Z = d),
                (:Z,), 20,
            ),
            (
                ExpGrowthRate(d, C._oneexpy, Normal()), ExpGrowthRate(; rt = d),
                (:rt,), 20,
            ),
        )
        @test typeof(positional) == typeof(keyword)
        for model in (positional, keyword)
            @test all(slot -> getfield(model, slot) isa Intercept, slots)
            # A slot left as a distribution would give a path of one value.
            out = simulate(model, n)
            @test size(out isa NamedTuple ? out.I_t : out) == Tuple(n)
        end
    end

    # An empty prefix unwraps a model, which can uncover a bare distribution.
    wrapped = PrefixLatentModel(d, "own")
    asc = Ascertainment(PoissonError(), wrapped; latent_prefix = "")
    @test asc.latent_model isa Intercept
    combined = CombineLatentModels([wrapped, Normal()], ["", "b"])
    @test combined.models[1] isa Intercept
end

@testitem "a path slot refuses a model that gives no path" setup = [Common] begin
    @test_throws TypeError LatentSeries(RandomWalk(); ϵ_t = PoissonError())
    @test_throws TypeError Stratify(PoissonError(), Normal(), +)
    @test_throws TypeError DirectInfections(PoissonError(), exp, Normal())
    @test_throws TypeError ExpGrowthRate(PoissonError(), exp, Normal())
end
