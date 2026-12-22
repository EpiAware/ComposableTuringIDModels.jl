# Tests for the coupling between strata: the first step of the renewal
# recurrence under each `mixing` form (each checked against a hand-written sum,
# not a re-implementation of the same broadcast), a fixed off-diagonal mixing
# matrix moving incidence between strata, the drawn `Gravity` operator (and the
# plain `gravity` function underneath it), and `pairwise_gen_int`.

@testsnippet FirstStep begin
    using ComposableTuringIDModels: renewal_recurrence
    # The first step's new infections at R = 1: the generation-interval
    # weighted pressure on each stratum, after the coupling.
    first_step(g, mixing, window::AbstractVector) =
        only(renewal_recurrence(g, mixing, ())([1.0]; history = window))
    function first_step(g, mixing, window::AbstractMatrix)
        R = ones(size(window, 1), 1)
        return vec(renewal_recurrence(g, mixing, ())(R; history = window))
    end
    # The window runs oldest to newest, so lag `l` is column `end - l + 1`.
    lag(window::AbstractVector, l) = window[end - l + 1]
    lag(window::AbstractMatrix, s, l) = window[s, end - l + 1]
end

@testitem "renewal pressure: single series, UniformScaling" setup = [FirstStep] begin
    using LinearAlgebra: I
    g = [0.2, 0.3, 0.5]
    window = [10.0, 20.0, 30.0]
    hand = sum(g[l] * lag(window, l) for l in eachindex(g))
    @test first_step(g, I, window) ≈ hand
end

@testitem "renewal pressure: strata window, shared generation interval" setup = [FirstStep] begin
    using LinearAlgebra: I
    g = [0.2, 0.3, 0.5]
    window = [10.0 20.0 30.0; 1.0 2.0 3.0]   # 2 strata x 3 lags
    hand = [sum(g[l] * lag(window, s, l) for l in eachindex(g)) for s in 1:2]
    @test first_step(g, I, window) ≈ hand
end

@testitem "renewal pressure: strata window, one interval per stratum" setup = [FirstStep] begin
    using LinearAlgebra: I
    g = [0.2 0.3 0.5; 0.5 0.3 0.2]            # 2 strata x 3 lags
    window = [10.0 20.0 30.0; 1.0 2.0 3.0]
    hand = [sum(g[s, l] * lag(window, s, l) for l in 1:3) for s in 1:2]
    @test first_step(g, I, window) ≈ hand
end

@testitem "renewal pressure: a mixing matrix redistributes histories" setup = [FirstStep] begin
    g = [0.2, 0.3, 0.5]
    window = [10.0 20.0 30.0; 1.0 2.0 3.0]
    K = [0.9 0.1; 0.2 0.8]
    conv = [sum(g[l] * lag(window, s, l) for l in eachindex(g)) for s in 1:2]
    hand = [sum(K[gg, h] * conv[h] for h in 1:2) for gg in 1:2]
    @test first_step(g, K, window) ≈ hand
end

@testitem "renewal pressure: a per-pair strata x strata x lags interval" setup = [FirstStep] begin
    n_strata, n_lags = 2, 3
    window = [10.0 20.0 30.0; 1.0 2.0 3.0]   # oldest -> newest columns
    K = zeros(n_strata, n_strata, n_lags)
    K[1, 1, :] = [0.5, 0.3, 0.2]
    K[1, 2, :] = [0.1, 0.05, 0.05]
    K[2, 1, :] = [0.0, 0.02, 0.03]
    K[2, 2, :] = [0.6, 0.2, 0.1]
    hand = [
        sum(K[gg, h, l] * lag(window, h, l) for h in 1:n_strata, l in 1:n_lags)
            for gg in 1:n_strata
    ]
    # The shared generation interval only sets the seeding window, so it needs
    # the same number of lags but its values are unused: the array carries the
    # per-pair intervals itself.
    @test first_step(zeros(n_lags), K, window) ≈ hand
end

@testitem "renewal pressure: a mixing matrix AND a per-stratum interval" setup = [FirstStep] begin
    # `K` is checked with a shared `g`, and a per-stratum `g` is checked with
    # `I`, so this checks the general path: a mixing matrix on top of
    # per-stratum convolved histories.
    g = [0.2 0.3 0.5; 0.5 0.3 0.2]            # 2 strata x 3 lags
    window = [10.0 20.0 30.0; 1.0 2.0 3.0]
    K = [0.9 0.1; 0.2 0.8]
    conv = [sum(g[s, l] * lag(window, s, l) for l in 1:3) for s in 1:2]
    hand = [sum(K[gg, h] * conv[h] for h in 1:2) for gg in 1:2]
    @test first_step(g, K, window) ≈ hand
end

@testitem "an off-diagonal mixing matrix moves incidence between strata" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Stratify, Renewal
    using LinearAlgebra: I
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 25
    K = [0.9 0.3; 0.1 0.7]   # off-diagonal: cross-stratum pressure
    rt = Stratify(FixedIntercept(log(1.2)), FixedIntercept(0.0))
    seeds = [Dirac(log(5.0)), Dirac(log(0.05))]   # stratum 2 barely seeded

    uncoupled = Renewal(;
        generation_time = gen_int, rt = rt,
        initialisation = seeds
    )
    coupled = Renewal(;
        generation_time = gen_int, rt = rt,
        initialisation = seeds, mixing = K
    )
    plain = Renewal(;
        generation_time = gen_int, rt = rt,
        initialisation = seeds, mixing = I
    )

    I_u = as_turing_model(uncoupled, (n_strata, n_time))().I_t
    I_c = as_turing_model(coupled, (n_strata, n_time))().I_t
    I_p = as_turing_model(plain, (n_strata, n_time))().I_t

    # `mixing = I` explicitly matches the uncoupled default exactly.
    @test I_p ≈ I_u
    # Only cross-stratum coupling can lift the near-zero-seeded stratum.
    @test all(I_c[2, :] .> I_u[2, :])
end

@testitem "gravity builds an asymmetric matrix from pop and distance" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: gravity
    pop = [1.0e6, 2.0e5]
    dist = [0.0 1.0; 1.0 0.0]
    K = gravity(pop, dist; α = 1.0, β = 1.0, γ = 2.0, within = 1.0)
    # Rows are normalised, so compare each entry against the unnormalised term
    # divided by its row sum. `p` is the population in units of its mean.
    p = pop ./ (sum(pop) / length(pop))
    raw12 = p[1] * p[2] / dist[1, 2]^2.0
    raw21 = p[2] * p[1] / dist[2, 1]^2.0
    @test K[1, 2] ≈ raw12 / (1.0 + raw12)
    @test K[2, 1] ≈ raw21 / (1.0 + raw21)
    @test K[1, 1] ≈ 1.0 / (1.0 + raw12)
    # A smaller `within` leaves the stratum less of its own force.
    @test gravity(pop, dist; within = 0.5)[1, 1] < K[1, 1]
end

@testitem "gravity rows sum to one and are scale free" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: gravity
    # Close enough that coupling is material against `within`.
    dist = [0.0 1.0; 1.0 0.0]
    K = gravity([1.0e6, 2.0e5], dist)
    @test all(≈(1.0), sum(K; dims = 2))
    @test 0.05 < K[1, 1] < 0.95
    # Rescaling every population leaves the operator unchanged: only the ratios
    # are identifiable, since an overall scale is absorbed by `R_t`.
    @test gravity([1.0e6, 2.0e5] .* 37.0, dist) ≈ K
    # Raw counts stay bounded whatever the distances.
    @test all(≤(1.0), gravity([1.0e6, 2.0e5], [0.0 50.0; 50.0 0.0]))
end

@testitem "gravity within controls the own-stratum share" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: gravity
    dist = [0.0 1.0; 1.0 0.0]
    @test gravity([1.0e6, 2.0e5], dist; within = 10.0)[1, 1] >
        gravity([1.0e6, 2.0e5], dist; within = 1.0)[1, 1]
    # At `within = 0` a stratum takes none of its own force and α cancels.
    K0 = gravity([1.0e6, 2.0e5], dist; within = 0.0)
    @test K0[1, 1] == 0.0
    @test K0 ≈ gravity([1.0e6, 2.0e5], dist; within = 0.0, α = 3.0)
end

@testitem "a drawn Gravity returns a row-normalised operator" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Gravity
    pop = [1.0e6, 2.0e5, 5.0e5]
    dist = [0.0 50.0 30.0; 50.0 0.0 20.0; 30.0 20.0 0.0]
    K = as_turing_model(Gravity(pop, dist), (3, 5))(MersenneTwister(1))
    @test all(≈(1.0), sum(K; dims = 2))
end

@testitem "gravity rejects a dist matrix that doesn't match pop" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: gravity
    @test_throws DimensionMismatch gravity(
        [1.0e6, 2.0e5, 3.0e5], [0.0 1.0; 1.0 0.0]
    )
end

@testitem "a drawn Gravity mixing samples its exponents" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Gravity
    using LinearAlgebra: diag
    pop = [1.0e6, 2.0e5, 5.0e5]
    dist = [0.0 50.0 80.0; 50.0 0.0 30.0; 80.0 30.0 0.0]
    g = Gravity(pop, dist)
    Random.seed!(704)
    K1 = as_turing_model(g, (3, 10))()
    Random.seed!(705)
    K2 = as_turing_model(g, (3, 10))()
    @test size(K1) == (3, 3)
    @test K1 != K2   # different seeds draw different exponents
    @test all(≈(1.0), sum(K1; dims = 2))   # rows are normalised
end

@testitem "fixing Gravity's exponents matches the plain gravity matrix" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: gravity, Gravity
    pop = [1.0e6, 2.0e5]
    dist = [0.0 40.0; 40.0 0.0]
    fixed_K = gravity(pop, dist; α = 0.5, β = 0.8, γ = 1.5)
    g = Gravity(
        pop, dist; α = FixedIntercept(0.5), β = FixedIntercept(0.8),
        γ = FixedIntercept(1.5)
    )
    drawn_K = as_turing_model(g, (2, 10))()
    @test drawn_K ≈ fixed_K
end

@testitem "a Renewal with a Gravity mixing resolves through the seam" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Gravity, Renewal, Stratify, Hierarchy, IID
    using ComposableTimeSeries: RandomWalk
    Random.seed!(706)
    pop = [1.0e6, 2.0e5]
    dist = [0.0 40.0; 40.0 0.0]
    gen_int = [0.2, 0.3, 0.5]
    grav = Gravity(
        pop, dist; α = FixedIntercept(0.5),
        β = FixedIntercept(0.5), γ = FixedIntercept(2.0)
    )
    model = Renewal(;
        generation_time = gen_int,
        rt = Stratify(LatentSeries(RandomWalk()), Hierarchy()),
        initialisation = IID(Normal(log(20.0), 0.5)), mixing = grav
    )
    out = as_turing_model(model, (2, 20))()
    @test size(out.I_t) == (2, 20)
    @test all(isfinite, out.I_t)
    @test all(>=(0), out.I_t)
end

@testitem "a Gravity mixing's inferred exponent is named under mixing" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Gravity, Renewal, Stratify
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: @varname
    Random.seed!(707)
    pop = [1.0e6, 2.0e5]
    dist = [0.0 40.0; 40.0 0.0]
    gen_int = [0.2, 0.3, 0.5]
    grav = Gravity(
        pop, dist; α = Normal(0, 0.5), β = FixedIntercept(0.5),
        γ = FixedIntercept(2.0)
    )
    model = Renewal(;
        generation_time = gen_int,
        rt = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
        initialisation = Normal(), mixing = grav
    )
    mdl = as_turing_model(model, (2, 20))
    names = string.(collect(keys(rand(mdl))))
    # The coupling resolves flat (no `coupling.` prefix), so the drawn
    # exponent's own prefix (`mixing.α`) reaches the top level unchanged.
    @test any(startswith(n, "mixing.") for n in names)
    @test !any(startswith(n, "coupling.") for n in names)

    # The exponent is drawn, not conditioned on, so it varies between draws.
    α_draws = [rand(mdl)[@varname(mixing.α)] for _ in 1:5]
    @test length(unique(α_draws)) == 5
end

@testitem "a pairwise mixing array must match the interval's lags" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal, Stratify
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: pairwise_gen_int
    model = Renewal(;
        generation_time = [0.2, 0.3, 0.5],
        rt = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
        initialisation = Normal(),
        mixing = pairwise_gen_int([0.9 0.1; 0.2 0.8], [0.5, 0.5])
    )
    @test_throws DimensionMismatch as_turing_model(model, (2, 10))()
end

@testitem "pairwise_gen_int builds a strata x strata x lags mixing array" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: pairwise_gen_int
    K = [0.9 0.1; 0.05 0.95]
    g = [0.2, 0.3, 0.5]
    P = pairwise_gen_int(K, g)
    @test size(P) == (2, 2, 3)
    @test P[1, 1, :] ≈ K[1, 1] .* g
    @test P[2, 1, :] ≈ K[2, 1] .* g

    # Per-pair intervals: a between-stratum transmission can carry a longer
    # effective interval than a within-stratum one.
    G = zeros(2, 2, 4)
    G[1, 1, :] = [0.5, 0.3, 0.2, 0.0]
    G[1, 2, :] = [0.1, 0.2, 0.3, 0.4]
    G[2, 1, :] = [0.1, 0.2, 0.3, 0.4]
    G[2, 2, :] = [0.5, 0.3, 0.2, 0.0]
    P2 = pairwise_gen_int(K, G)
    @test P2[1, 2, :] ≈ K[1, 2] .* G[1, 2, :]

    @test_throws "non-negative" pairwise_gen_int(K, [-0.1, 0.5, 0.6])
    @test_throws "sum to 1" pairwise_gen_int(K, [0.2, 0.2, 0.2])
end

@testitem "pairwise_gen_int plugs into a Renewal's mixing slot" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Stratify, Hierarchy, IID, Renewal
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: pairwise_gen_int
    using LinearAlgebra: I
    # `pairwise_gen_int` is only unit-tested as a bare function elsewhere; a
    # `strata x strata x lags` array built from it is never actually handed
    # to `Renewal(...; mixing = ...)`. With `K = I` the per-pair intervals
    # degenerate to the shared interval on the diagonal alone, so this must
    # reproduce the uncoupled (`mixing = I`) model exactly — the identity
    # that pins the array's lag convention, worth a regression test rather
    # than only something checked by hand.
    gen_int = [0.2, 0.3, 0.5]
    n_strata, n_time = 2, 20
    rt = Stratify(LatentSeries(RandomWalk()), Hierarchy())
    seeds = IID(Normal(log(20.0), 0.5))

    identity_pairwise = pairwise_gen_int([1.0 0.0; 0.0 1.0], gen_int)
    coupled_identity = Renewal(;
        generation_time = gen_int, rt = rt,
        initialisation = seeds, mixing = identity_pairwise
    )
    uncoupled = Renewal(;
        generation_time = gen_int, rt = rt,
        initialisation = seeds, mixing = I
    )

    Random.seed!(900)
    I_pairwise = as_turing_model(coupled_identity, (n_strata, n_time))().I_t
    Random.seed!(900)
    I_uncoupled = as_turing_model(uncoupled, (n_strata, n_time))().I_t
    @test I_pairwise ≈ I_uncoupled

    # A genuinely off-diagonal pairwise interval still runs and differs.
    K = [0.9 0.1; 0.2 0.8]
    coupled = Renewal(;
        generation_time = gen_int, rt = rt,
        initialisation = seeds, mixing = pairwise_gen_int(K, gen_int)
    )
    Random.seed!(900)
    I_coupled = as_turing_model(coupled, (n_strata, n_time))().I_t
    @test all(isfinite, I_coupled)
    @test I_coupled != I_uncoupled
end

@testitem "a pairwise mixing array replaces the shared generation interval" begin
    using ComposableTuringIDModels
    using ComposableTuringIDModels: pairwise_gen_int
    using ComposableTuringIDModels: renewal_recurrence
    # The per-pair intervals carry the convolution, so the shared interval
    # changes nothing in the recurrence itself; it only sets the growth rate
    # the seeding window decays at.
    K = pairwise_gen_int([0.9 0.1; 0.2 0.8], [0.2, 0.3, 0.5])
    window = [1.0 2.0 3.0; 2.0 1.0 0.5]
    R = fill(1.2, 2, 6)
    a = renewal_recurrence([0.2, 0.3, 0.5], K, ())(R; history = window)
    b = renewal_recurrence([0.6, 0.3, 0.1], K, ())(R; history = window)
    @test a == b
end
