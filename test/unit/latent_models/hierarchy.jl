# `Hierarchy`: one level per group around a shared mean.

@testitem "Hierarchy gives one level per group" setup = [Common] begin
    Random.seed!(381)
    pooled = Hierarchy(Normal(), IID(Normal(0.0, 1.0)))
    @test pooled isa C.AbstractPriorModel
    # A distribution is stored as it is given.
    @test pooled.mean isa Normal
    @test Hierarchy(; mean = Normal(0, 2)).mean == Normal(0, 2)
    @test Hierarchy().across isa IID

    @test C.implements_prior_interface(pooled; n = 4)
    @test !C.implements_observation_interface(pooled)
    @test !C.implements_infection_interface(pooled)
    # The number of groups is asked for and not stored.
    for groups in (2, 4, 7)
        levels = simulate(pooled, groups)
        @test levels isa Vector{Float64}
        @test length(levels) == groups
    end
    # It can stand where a path is wanted.
    infections = DirectInfections(; Z = pooled, initialisation = Normal())
    @test length(simulate(infections, 5).I_t) == 5
end

@testitem "the groups of a Hierarchy are related by its across model" setup = [Common] begin
    using Statistics
    Random.seed!(383)
    groups = 6
    draws(across) = stack(
        simulate(Hierarchy(Dirac(0.0), across), groups) for _ in 1:3000
    )
    neighbours(M) = [cor(M[g, :], M[g + 1, :]) for g in 1:(groups - 1)]

    independent = draws(IID(Normal(0.0, 1.0)))
    @test mean(abs, neighbours(independent)) < 0.1
    @test abs(mean(independent)) < 0.1
    @test std(vec(independent)) ≈ 1.0 atol = 0.1
    # A random walk makes neighbours alike.
    @test mean(neighbours(draws(walk()))) > 0.5
end

@testitem "Hierarchy pools the groups of a composed model" tags = [:sample] setup = [Common] begin
    using Turing, Statistics
    Random.seed!(388)
    model = IDModel(
        direct(; initialisation = Normal(log(50.0), 0.2)), PoissonError()
    )
    # A reporting level for each column of the data, over shared infections.
    @model function grouped(model, levels, Y)
        n_time, n_groups = size(Y)
        # The prefix keeps the draws of the levels apart from the infections'.
        level ~ to_submodel(
            as_turing_model(PrefixLatentModel(levels, "groups"), n_groups),
            false
        )
        infections ~ to_submodel(
            as_turing_model(model.infection_model, n_time), false
        )
        ys = Vector{Any}(undef, n_groups)
        for g in 1:n_groups
            obs = PrefixObservationModel(model.observation_model, "group$g")
            y_g ~ as_turing_submodel(
                obs, Y[:, g], exp(level[g]) .* infections.I_t
            )
            ys[g] = y_g.y_t
        end
        return (; level, ys)
    end

    levels = Hierarchy(;
        mean = Normal(0.0, 0.5), across = IID(Normal(0.0, 0.5))
    )
    n_time, n_groups = 20, 8
    blank = Matrix{Union{Missing, Float64}}(missing, n_time, n_groups)
    sim = grouped(model, levels, blank)()
    posterior = grouped(model, levels, Float64.(stack(sim.ys)))
    sampler = NUTS(0.8; max_depth = 6, adtype = Turing.AutoForwardDiff())
    chain = sample(posterior, sampler, 80; progress = false)
    draws = stack(g.level for g in vec(returned(posterior, chain)))
    @test size(draws) == (n_groups, 80)
    @test cor(sim.level, vec(mean(draws; dims = 2))) > 0.5
end
