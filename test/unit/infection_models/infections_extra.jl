@testitem "infection models turn a latent path into infections" setup = [Common] begin
    growth(; kwargs...) = ExpGrowthRate(;
        rt = walk(), initialisation = Normal(), kwargs...
    )
    strata = Replicate(walk(); n_strata = 3)
    for (model, n) in (
            (direct(), 20), (growth(), 20), (renewal(), 20),
            (growth(; rt = strata), (3, 12)), (direct(; Z = strata), (3, 12)),
        )
        out = as_turing_model(model, n)(Xoshiro(41))
        @test size(out.I_t) == size(out.Z_t) == Tuple(n)
        @test all(x -> isfinite(x) && x > 0, out.I_t)
    end

    # From a fixed path and a first level of one they are exact.
    level = (; initialisation = Dirac(0.0))
    path = FixedIntercept(0.1)
    @test simulate(direct(; Z = path, level...), 5).I_t ≈ fill(exp(0.1), 5)
    grown = simulate(growth(; rt = path, level...), 5).I_t
    @test log.(grown) ≈ 0.1:0.1:0.5
end

@testitem "a generation time on whole days is refused with what to give" setup = [Common] begin
    for model in (Renewal, StochasticRenewal)
        @test_throws "whole days" model(;
            generation_time = Poisson(3), rt = walk(),
            initialisation = Normal()
        )
    end
    # What the error suggests works.
    g = pdf.(Poisson(3), 1:20)
    @test size(simulate(renewal(; generation_time = g ./ sum(g)), 9).I_t) == (9,)
end
