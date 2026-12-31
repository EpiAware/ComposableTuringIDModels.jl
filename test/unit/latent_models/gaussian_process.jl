# The exact Gaussian process, its approximation, and the kernels they share.

@testitem "Gaussian processes draw a path and name their parameters" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: implements_prior_interface
    using ComposableTuringIDModels: Matern32Kernel, Matern52Kernel,
        SqExponentialKernel
    using DynamicPPL: VarInfo
    length_scale = truncated(Normal(0, 10); lower = 1)
    n = 25
    for kernel in (SqExponentialKernel(), Matern32Kernel(), Matern52Kernel())
        for (gp, weights) in (
                HilbertSpaceGP(; length_scale, m = 8, kernel) => "β",
                ExactGP(; length_scale, kernel) => "z",
            )
            @test gp.kernel === kernel
            @test implements_prior_interface(gp; n)
            model = as_turing_model(gp, n)
            path = model()
            @test length(path) == n
            @test all(isfinite, path)
            @test issetequal(string.(keys(VarInfo(model))), ["ℓ", "σ", weights])
        end
    end
    @test HilbertSpaceGP(; length_scale).kernel isa SqExponentialKernel
    @test ExactGP(; length_scale).kernel isa SqExponentialKernel
end

@testitem "Gaussian processes refuse priors and settings they cannot use" begin
    using ComposableTuringIDModels, Distributions, LinearAlgebra
    length_scale = truncated(Normal(0, 10); lower = 1)
    for GP in (HilbertSpaceGP, ExactGP)
        @test_throws "in time steps, such as" GP()
        @test_throws TypeError GP(; length_scale = MvNormal(zeros(2), I))
        @test_throws ArgumentError GP(; length_scale = Normal())
        @test_throws ArgumentError GP(; length_scale, marginal_std = Normal())
        # A prior that is open at zero is fine.
        @test GP(;
            length_scale = Gamma(2, 5), marginal_std = Exponential(1.0)
        ) isa GP
    end
    @test_throws ArgumentError HilbertSpaceGP(; length_scale, m = 0)
    @test_throws ArgumentError HilbertSpaceGP(; length_scale, c = 1.1)
    @test HilbertSpaceGP(; length_scale, c = 1.2) isa HilbertSpaceGP
    @test_throws ArgumentError ExactGP(; length_scale, jitter = 0.0)
end

@testitem "ExactGP has the covariance of its kernel" begin
    using ComposableTuringIDModels, Distributions, LinearAlgebra
    using ComposableTuringIDModels: Matern32Kernel, Matern52Kernel,
        SqExponentialKernel, kernel_matrix
    using DynamicPPL: fix
    length_scale = truncated(Normal(0, 10); lower = 1)
    # The path is linear in `z`, so unit vectors give its factor and with it the
    # covariance, with no Monte Carlo error.
    function covariance(model, n; ℓ, σ)
        A = stack(z -> fix(model, (; ℓ, σ, z))(), eachcol(Matrix(1.0I, n, n)))
        return A * A'
    end
    n, ℓ = 20, 3.5
    # At σ = 1 a mix-up of σ and σ² would not show.
    for (σ, kernel) in (
            (2.5, SqExponentialKernel()), (0.4, Matern32Kernel()),
            (1.7, Matern52Kernel()),
        )
        want = σ^2 .* kernel_matrix(kernel, 1:n, ℓ)
        model = as_turing_model(ExactGP(; length_scale, kernel), n)
        @test covariance(model, n; ℓ, σ) ≈ want rtol = 1.0e-5
    end
    # The addition to the diagonal stays a small share of σ² at any σ.
    model = as_turing_model(ExactGP(; length_scale), n)
    for σ in (1.0e-3, 1.0, 1.0e2)
        inflation = maximum(diag(covariance(model, n; ℓ, σ))) / σ^2 - 1
        @test 0 <= inflation < 1.0e-5
    end
end

@testitem "ExactGP factorises at extreme parameters" begin
    using ComposableTuringIDModels, Distributions
    using DynamicPPL: fix
    n = 40
    model = as_turing_model(
        ExactGP(; length_scale = truncated(Normal(0, 10); lower = 1)), n
    )
    for σ in (0.0, 1.0e-8, 1.0, 1.0e3, 1.0e5), ℓ in (0.5, 6.0, 60.0)
        @test all(isfinite, fix(model, (; ℓ, σ))())
    end
end

@testitem "HilbertSpaceGP approaches ExactGP with more waves" begin
    using ComposableTuringIDModels, Distributions, LinearAlgebra
    using ComposableTuringIDModels: Matern32Kernel, Matern52Kernel,
        SqExponentialKernel, kernel_matrix
    using DynamicPPL: fix
    length_scale = truncated(Normal(0, 10); lower = 1)
    n, ℓ, σ = 30, 4.4, 2.5
    function relative_error(m, c, kernel; ℓ = ℓ, steps = n)
        model = as_turing_model(
            HilbertSpaceGP(; length_scale, m, c, kernel, steps), n
        )
        A = stack(β -> fix(model, (; ℓ, σ, β))(), eachcol(Matrix(1.0I, m, m)))
        want = σ^2 .* kernel_matrix(kernel, 1:n, ℓ)
        return norm(A * A' - want) / norm(want)
    end
    for (kernel, tol) in (
            (SqExponentialKernel(), 1.0e-6), (Matern32Kernel(), 1.0e-2),
            (Matern52Kernel(), 1.0e-3),
        )
        errors = [
            relative_error(m, c, kernel)
                for (m, c) in ((10, 1.5), (20, 1.5), (40, 2.0), (120, 4.0))
        ]
        @test all(<(0), diff(errors))
        @test last(errors) < tol
        # Covering more steps than the series has leaves the covariance alone.
        @test relative_error(120, 4.0, kernel; steps = 2n) < 10tol
    end
    # A short length scale needs more waves and a long one a wider reach.
    kernel = SqExponentialKernel()
    @test relative_error(20, 1.5, kernel; ℓ = 0.9) > 0.1
    @test relative_error(80, 1.5, kernel; ℓ = 0.9) < 1.0e-3
    @test relative_error(200, 1.2, kernel; ℓ = 14.0) > 0.05
    @test relative_error(80, 4.0, kernel; ℓ = 14.0) < 1.0e-6
end

@testitem "a longer series continues the path of a Gaussian process" begin
    using ComposableTuringIDModels, Distributions, Random
    using DynamicPPL: fix
    length_scale = truncated(Normal(0, 10); lower = 1)
    n, longer = 20, 26
    values = (ℓ = 5.0, σ = 0.7)
    z = randn(Xoshiro(1), longer)
    exact = ExactGP(; length_scale)
    path(n) = fix(as_turing_model(exact, n), (; values..., z = z[1:n]))()
    @test path(longer)[1:n] ≈ path(n)

    approximate = HilbertSpaceGP(; length_scale, m = 12, steps = longer)
    β = randn(Xoshiro(2), 12)
    path2(n) = fix(as_turing_model(approximate, n), (; values..., β))()
    @test path2(longer)[1:n] ≈ path2(n)
    @test_throws "to at least 27" as_turing_model(approximate, 27)()
end

@testitem "spectral densities match the Fourier transform of their kernel" begin
    using ComposableTuringIDModels: Matern32Kernel, Matern52Kernel,
        SqExponentialKernel, kernel_value, spectral_density
    # S(ω) = ∫ k(τ) e^{-iωτ} dτ, twice the cosine integral from zero as the
    # kernels are even, by the trapezium rule.
    function fourier_transform(kernel, ω)
        τ = range(0.0, 25.0; length = 200_001)
        f = [kernel_value(kernel, t) * cos(ω * t) for t in τ]
        return 2 * step(τ) * (sum(f) - (f[1] + f[end]) / 2)
    end
    for kernel in (SqExponentialKernel(), Matern32Kernel(), Matern52Kernel()),
            ω in (0.0, 0.7, 3.1)
        @test spectral_density(kernel, ω) ≈ fourier_transform(kernel, ω) rtol =
            1.0e-6
    end
end

@testitem "a composed GP keeps its parameters unprefixed" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Renewal
    using DynamicPPL: VarInfo
    length_scale = truncated(Normal(0, 10); lower = 1)
    # `Renewal` threads its `rt` slot through the prefix-off submodel seam, so a
    # GP latent contributes flat `ℓ`, `σ` and weight names to the composed
    # model. The composed-fit test items below `fix` on those flat names, and
    # the case study reads them out of the chain.
    for (gp, weight) in (
            (HilbertSpaceGP(; length_scale, m = 5), :β),
            (ExactGP(; length_scale), :z),
        )
        model = IDModel(
            Renewal(;
                generation_time = Gamma(6.5, 0.62), rt = gp,
                initialisation = Normal(log(50), 0.1)
            ),
            NegativeBinomialError()
        )
        names = Symbol.(
            string.(
                keys(
                    VarInfo(
                        as_turing_model(
                            model, fill(missing, 8), 8
                        )
                    )
                )
            )
        )
        @test :ℓ ∈ names
        @test :σ ∈ names
        @test weight ∈ names
    end
end

@testitem "a GP beside an error model's own scale needs a prefix" begin
    using ComposableTuringIDModels, Distributions, Random, Turing
    using ComposableTuringIDModels: Renewal
    using DynamicPPL: DebugUtils, VarInfo, @varname
    length_scale = truncated(Normal(0, 10); lower = 1)
    Random.seed!(268)
    # Pins both halves: bare fails `check_model`, prefixed passes.
    for gp in (HilbertSpaceGP(; length_scale, m = 5), ExactGP(; length_scale))
        composed(rt) = as_turing_model(
            IDModel(
                Renewal(;
                    generation_time = [0.3, 0.4, 0.3], rt = rt,
                    initialisation = Normal()
                ),
                NormalError()
            ), fill(10.0, 20), 20
        )
        bare = composed(gp)
        mdl = composed(PrefixLatentModel(; model = gp, prefix = "gp"))
        @test !DebugUtils.check_model(bare; error_on_failure = false)
        @test DebugUtils.check_model(mdl; error_on_failure = false)
        # The collision is one name short: the two `σ`s share a variable.
        names = Symbol.(string.(keys(VarInfo(mdl))))
        @test length(keys(VarInfo(bare))) == length(names) - 1
        @test Symbol("gp.σ") ∈ names
        @test :σ ∈ names
        # Both scales must come back from a chain, and be separately
        # addressable: pinning one leaves the other sampled.
        chain = sample(mdl, Prior(), 10; progress = false)
        @test all(>(0), vec(chain[@varname(gp.σ)]))
        @test all(>(0), vec(chain[:σ]))
        pinned = Symbol.(
            string.(keys(VarInfo(fix(mdl, (gp = (σ = 0.2,),)))))
        )
        @test Symbol("gp.σ") ∉ pinned
        @test :σ ∈ pinned
    end
end

@testitem "HilbertSpaceGP composes into a renewal and recovers the latent" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Renewal
    using DynamicPPL: InitFromPrior
    using Statistics: cor, mean
    length_scale = truncated(Normal(0, 10); lower = 1)
    Random.seed!(13)
    # An epidemic large enough for the counts to identify the latent path: with
    # only a handful of cases a day the posterior collapses onto the prior and
    # nothing about recovery is testable.
    n, ndraws = 40, 60
    model = IDModel(
        Renewal(;
            generation_time = Gamma(6.5, 0.62),
            rt = HilbertSpaceGP(; length_scale, m = 12),
            initialisation = Normal(log(50), 0.1)
        ),
        NegativeBinomialError(
            cluster_factor = truncated(Normal(0, 0.125); lower = 0)
        )
    )
    prior = as_turing_model(model, fill(missing, n), n)
    sim = fix(prior, (ℓ = 6.0, σ = 0.5))()
    y_obs = sim.generated_y_t
    posterior = as_turing_model(model, y_obs, n)
    chain = sample(
        posterior, NUTS(0.8; max_depth = 6), ndraws;
        initial_params = InitFromPrior(), progress = false
    )
    gen = vec(returned(posterior, chain))
    @test length(gen) == ndraws
    @test all(g -> length(g.Z_t) == n && all(isfinite, g.Z_t), gen)
    # A degenerate fit (σ initialised far out in the prior tail, step size
    # collapsed, chain stuck) still returns finite paths of the right length,
    # just wrong ones, so also check the posterior mean tracks the simulated
    # latent and stays on a plausible scale. Recovery holds well away from these
    # thresholds; a sweep over seeds gives correlations of 0.86 to 0.99 and a
    # largest posterior-mean log Rt of about 1.2.
    Z_mean = vec(mean(reduce(hcat, (g.Z_t for g in gen)); dims = 2))
    @test cor(Z_mean, sim.Z_t) > 0.7
    @test maximum(abs, Z_mean) < 3
    # Every reported-count index must come back from `predict`: the credible
    # bands in the Gaussian-process case study read `y_t[i]` for every `i`, and
    # a missing index would otherwise show up as a silently shortened band.
    pred = predict(prior, chain)
    @test all(i -> length(vec(pred[@varname(y_t[i])])) == ndraws, 1:n)
end

@testitem "ExactGP composes into a renewal and recovers the latent" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Renewal
    using DynamicPPL: InitFromPrior
    using Statistics: cor, mean
    length_scale = truncated(Normal(0, 10); lower = 1)
    Random.seed!(15)
    # The exact GP counterpart of the HilbertSpaceGP composed fit above, kept
    # short because its covariance factorisation is O(n^3) per evaluation. The
    # Gaussian-process case study drives this same composition under Mooncake.
    n, ndraws = 30, 60
    model = IDModel(
        Renewal(;
            generation_time = Gamma(6.5, 0.62), rt = ExactGP(; length_scale),
            initialisation = Normal(log(50), 0.1)
        ),
        NegativeBinomialError(
            cluster_factor = truncated(Normal(0, 0.125); lower = 0)
        )
    )
    prior = as_turing_model(model, fill(missing, n), n)
    sim = fix(prior, (ℓ = 4.5, σ = 0.5))()
    y_obs = sim.generated_y_t
    posterior = as_turing_model(model, y_obs, n)
    chain = sample(
        posterior, NUTS(0.8; max_depth = 6), ndraws;
        initial_params = InitFromPrior(), progress = false
    )
    gen = vec(returned(posterior, chain))
    @test length(gen) == ndraws
    @test all(g -> length(g.Z_t) == n && all(isfinite, g.Z_t), gen)
    Z_mean = vec(mean(reduce(hcat, (g.Z_t for g in gen)); dims = 2))
    @test cor(Z_mean, sim.Z_t) > 0.7
    @test maximum(abs, Z_mean) < 3
end

@testitem "kernels match the KernelFunctions.jl values" begin
    using ComposableTuringIDModels: kernel_matrix, SqExponentialKernel,
        Matern32Kernel, Matern52Kernel
    # Reference values from `kernelmatrix(with_lengthscale(kernel, 0.7), x)`
    # in KernelFunctions.jl 0.11, first row and the (2, 3) entry.
    x = [0.0, 0.3, 1.0, 2.5]
    reference = (
        (
            SqExponentialKernel(),
            [
                1.0, 0.9122540768285452, 0.360447788597821,
                0.001699279365552657,
            ], 0.6065306597126334,
        ),
        (
            Matern32Kernel(),
            [
                1.0, 0.8293631920169656, 0.29260008572118434,
                0.014790420647549025,
            ], 0.4833577245965077,
        ),
        (
            Matern52Kernel(),
            [
                1.0, 0.8684992527826859, 0.31136331985456034,
                0.010289369336816706,
            ], 0.5239941088318203,
        ),
    )
    for (kernel, row, entry) in reference
        K = kernel_matrix(kernel, x, 0.7)
        @test K[1, :] ≈ row rtol = 1.0e-12
        @test K[2, 3] ≈ entry rtol = 1.0e-12
        @test K == K'
    end
end
