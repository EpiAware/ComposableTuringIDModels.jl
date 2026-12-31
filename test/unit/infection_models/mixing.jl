# The coupling between strata: a matrix, an interval for each pair of strata and
# a gravity model.

@testsnippet Coupling begin
    using ComposableTuringIDModels: Gravity, gravity, pairwise_generation_time,
        renewal_recurrence
    using LinearAlgebra: I

    g = [0.2, 0.3, 0.5]
    K = [0.9 0.1; 0.2 0.8]
    pop, dist = [1.0e6, 2.0e5], [0.0 1.0; 1.0 0.0]
end

@testitem "the first step of a coupled renewal is the sum over strata and lags" setup = [Common, Coupling] begin
    # Two strata by three lags, oldest first.
    window = [10.0 20.0 30.0; 1.0 2.0 3.0]
    by_stratum = [0.2 0.3 0.5; 0.5 0.3 0.2]
    pairs = [0.5 0.1; 0.0 0.6;;; 0.3 0.05; 0.02 0.2;;; 0.2 0.05; 0.03 0.1]
    # The interval, the mixing, and the weight of stratum `h` on `s` at lag `l`.
    for (interval, mixing, weight) in (
            (g, I, (s, h, l) -> (s == h) * g[l]),
            (by_stratum, I, (s, h, l) -> (s == h) * by_stratum[s, l]),
            (g, K, (s, h, l) -> K[s, h] * g[l]),
            (by_stratum, K, (s, h, l) -> K[s, h] * by_stratum[h, l]),
            # An interval for each pair replaces the shared one.
            (zeros(3), pairs, (s, h, l) -> pairs[s, h, l]),
            (g, pairs, (s, h, l) -> pairs[s, h, l]),
        )
        step = renewal_recurrence(interval, mixing, ())(
            ones(2, 1); history = window
        )
        @test vec(step) ≈ [
            sum(weight(s, h, l) * window[h, end - l + 1] for h in 1:2, l in 1:3)
                for s in 1:2
        ]
    end
    # One series has no strata.
    single = renewal_recurrence(g, I, ())([1.0]; history = window[1, :])
    @test only(single) ≈ sum(g .* reverse(window[1, :]))
end

@testitem "mixing moves infections between strata" setup = [Common, Coupling] begin
    # The second stratum has almost no infections of its own.
    run(; kwargs...) = simulate(
        renewal(;
            rt = Stratify(FixedIntercept(log(1.2)), FixedIntercept(0.0)),
            initialisation = [Dirac(log(5.0)), Dirac(log(0.05))], kwargs...
        ), (2, 25)
    ).I_t
    alone = run()
    @test run(; mixing = I) ≈ alone
    unmixed = pairwise_generation_time([1.0 0.0; 0.0 1.0], g)
    @test run(; mixing = unmixed) ≈ alone
    mixed = run(; mixing = K)
    @test all(mixed[2, :] .> alone[2, :])
    # The shared interval repeated for every pair is the matrix alone.
    @test run(; mixing = pairwise_generation_time(K, g)) ≈ mixed
    @test_throws DimensionMismatch run(;
        mixing = pairwise_generation_time(K, [0.5, 0.5])
    )
end

@testitem "pairwise_generation_time scales the interval of each pair" setup = [Common, Coupling] begin
    shared = pairwise_generation_time(K, g)
    @test shared == [K[s, h] * g[l] for s in 1:2, h in 1:2, l in 1:3]
    own = permutedims([0.5 0.1 0.1 0.5; 0.3 0.2 0.2 0.3; 0.2 0.7 0.7 0.2])
    own = reshape(own, 2, 2, 3)
    @test pairwise_generation_time(K, own) ≈ K .* own
    @test_throws "non-negative" pairwise_generation_time(K, [-0.1, 0.5, 0.6])
    @test_throws "sum to 1" pairwise_generation_time(K, [0.2, 0.2, 0.2])
end

@testitem "gravity weighs strata by size and distance" setup = [Common, Coupling] begin
    far = [0.0 2.0; 2.0 0.0]
    p = pop ./ mean(pop)
    # With one other stratum each row is `within` against one term.
    for (α, β, γ, within) in ((1.0, 1.0, 2.0, 1.0), (0.5, 0.8, 1.5, 0.5))
        raw = [p[s]^α * p[3 - s]^β / 2.0^γ for s in 1:2]
        weights = gravity(pop, far; α, β, γ, within)
        @test [weights[1, 2], weights[2, 1]] ≈ raw ./ (within .+ raw)
        @test all(≈(1), sum(weights; dims = 2))
    end
    # Only ratios of population matter, as R_t takes up the scale.
    weights = gravity(pop, dist)
    @test gravity(37 .* pop, dist) ≈ weights
    @test 0.05 < weights[1, 1] < 0.95
    # `within` is the share a stratum keeps, and with none of it `α` cancels.
    own(within) = gravity(pop, dist; within)[1, 1]
    @test own(0.5) < own(1.0) < own(10.0)
    @test own(0.0) == 0
    @test gravity(pop, dist; within = 0.0) ≈
        gravity(pop, dist; within = 0.0, α = 3.0)
    @test_throws DimensionMismatch gravity([1.0e6, 2.0e5, 3.0e5], dist)
end

@testitem "a Gravity draws its exponents inside a renewal" setup = [Common, Coupling] begin
    at(x) = FixedIntercept(x)
    fixed = Gravity(pop, dist; α = at(0.5), β = at(0.8), γ = at(1.5))
    @test simulate(fixed, (2, 10)) ≈
        gravity(pop, dist; α = 0.5, β = 0.8, γ = 1.5)

    three = [0.0 50.0 80.0; 50.0 0.0 30.0; 80.0 30.0 0.0]
    drawn = as_turing_model(Gravity([pop; 5.0e5], three), (3, 10))
    @test drawn(Xoshiro(1)) != drawn(Xoshiro(2))
    @test all(≈(1), sum(drawn(Xoshiro(1)); dims = 2))

    model = as_turing_model(
        renewal(;
            rt = Stratify(walk(), Hierarchy()),
            initialisation = IID(Normal(log(20.0), 0.5)),
            mixing = Gravity(pop, dist; α = Normal(0, 0.5), β = at(0.5))
        ), (2, 20)
    )
    @test filter(startswith("mixing"), variables(model)) ==
        ["mixing.α", "mixing.γ"]
    out = model(Xoshiro(706))
    @test size(out.I_t) == (2, 20)
    @test all(x -> isfinite(x) && x >= 0, out.I_t)
end
