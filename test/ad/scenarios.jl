# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g.
# `julia test/ad/runtests.jl enzyme_reverse`). The harness wiring lives in the
# managed `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. Add/trim backends and categories to match the package.

@testitem "ForwardDiff gradients (marginal)" tags = [:ad, :forwarddiff] setup = [ADHelpers] begin
    test_working_backend("ForwardDiff")
end

@testitem "ReverseDiff compiled gradients (marginal)" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (compiled)")
end

# A sampler records one compiled tape and replays it at every other point, so a
# branch or a plain value that is frozen into the tape shows only away from the
# point it was recorded at.
@testitem "ReverseDiff compiled gradients replay at other points" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    using Random: MersenneTwister
    rng = MersenneTwister(1)
    for scenario in ADFixtures.scenarios()
        f, recorded = scenario.f, scenario.x
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, recorded))
        for size in (0.1, 0.3, 0.7), _ in 1:4
            x = recorded .+ size .* randn(rng, length(recorded))
            # A sampler rejects a point with no density whatever its gradient.
            isfinite(f(x)) || continue
            want = ForwardDiff.gradient(f, x)
            got = ReverseDiff.gradient!(similar(x), tape, x)
            ok = all(isfinite, want) && isapprox(got, want; rtol = 1.0e-6)
            ok || @info "Wrong on replay" scenario.name size got want
            @test ok
        end
    end
end

@testitem "ReverseDiff gradients (marginal)" tags = [:ad, :reversediff] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (tape)")
end

@testitem "Enzyme reverse gradients (strict)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend("Enzyme reverse"; category = :strict)
end

@testitem "Enzyme reverse gradients (runtime activity)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend(
        "Enzyme reverse (runtime activity)"; category = :dynamicppl
    )
end

@testitem "Enzyme forward gradients (strict)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend("Enzyme forward"; category = :strict)
end

@testitem "Enzyme forward gradients (runtime activity)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend(
        "Enzyme forward (runtime activity)"; category = :dynamicppl
    )
end

# The data are globals with no type, as in a script.
@testitem "gravity differentiates with data in globals" tags = [:ad, :enzyme, :enzyme_forward, :enzyme_reverse] setup = [ADHelpers] begin
    using ComposableTuringIDModels: gravity
    using Enzyme: Const, Forward, Reverse, gradient, set_runtime_activity

    pop, dist = [1000.0, 500.0, 200.0], [0.0 2.0 5.0; 2.0 0.0 3.0; 5.0 3.0 0.0]
    within = 3.0
    f(p) = sum(abs2, gravity(pop, dist; α = p[1], β = p[2], γ = p[3], within))
    at = [0.8, 1.2, 0.6]
    for mode in (Forward, Reverse)
        found = only(gradient(set_runtime_activity(mode), Const(f), at))
        @test collect(found) ≈ ForwardDiff.gradient(f, at)
    end
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    test_working_backend("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    test_working_backend("Mooncake forward")
end

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags = [:ad, :forwarddiff] \
#     setup = [ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end
