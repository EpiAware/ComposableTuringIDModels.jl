# `Stratify` and `Replicate`: paths over strata and time.

@testitem "Stratify joins a shared path and an effect of each stratum" setup = [Common] begin
    strat = Stratify(walk(), Hierarchy())
    @test strat isa C.AbstractPriorModel
    @test strat.combine === (+)
    # A distribution is one draw for the path.
    wrapped = Stratify(Normal(0, 1), Normal(0, 2))
    @test wrapped.shared isa Intercept
    @test wrapped.across isa Intercept

    two, three = FixedIntercept(2.0), FixedIntercept(3.0)
    @test simulate(Stratify(two, three), (3, 4)) == fill(5.0, 3, 4)
    @test simulate(Stratify(two, three; combine = *), (2, 5)) == fill(6.0, 2, 5)
end

@testitem "an effect across strata is constant or changes over time" setup = [Common] begin
    using ComposableTuringIDModels: across_shape

    # A model from outside the package says that it spans both axes.
    struct Varying{M} <: C.AbstractPriorModel
        model::M
    end
    C.across_shape(::Varying, n::Dims{2}) = n
    @model function C.as_turing_model(m::Varying, n::Dims{2})
        out ~ as_turing_submodel(m.model, n)
        return out
    end

    Random.seed!(601)
    n = (3, 15)
    replicate = Replicate(walk(); n_strata = 3)
    for (across, shape) in (
            (Hierarchy(), 3), (FixedIntercept(0.0), 3), (replicate, n),
            (Varying(replicate), n),
        )
        @test across_shape(across, n) == shape
        path = simulate(Stratify(walk(), across), n)
        @test size(path) == n
        gap = path[1, :] .- path[2, :]
        @test all(≈(gap[1]; atol = 1.0e-8), gap) == (shape == 3)
    end
end

@testitem "a path model refuses a strata shape and names Stratify" setup = [Common] begin
    @test_throws "Stratify" as_turing_model(walk(), (3, 10))
    @test_throws "Stratify" as_turing_model(IID(Normal()), (2, 5))
end

@testitem "Replicate draws a path for each stratum" setup = [Common] begin
    using Statistics

    Random.seed!(604)
    rep = Replicate(walk(); n_strata = 3)
    @test rep isa C.AbstractPriorModel
    @test rep.model isa LatentSeries
    @test Replicate(Normal(0, 1); n_strata = 2).model isa Intercept
    @test_throws ArgumentError Replicate(walk(); n_strata = 0)
    @test_throws DimensionMismatch as_turing_model(rep, (4, 12))

    # Strata are written out up to 16 and drawn in blocks beyond that.
    for strata in (3, 20)
        model = as_turing_model(
            Replicate(walk(); n_strata = strata), (strata, 6)
        )
        @test size(model()) == (strata, 6)
        @test prefixes(model) ==
            Set(string.("stratum", 1:strata))
    end

    # The strata share nothing.
    draws = stack(simulate(rep, (3, 8)) for _ in 1:400)
    @test mean(t -> abs(cor(draws[1, t, :], draws[2, t, :])), 1:8) < 0.15
end

@testitem "collections of up to 16 models infer a concrete type" setup = [Common] begin
    for model in (
            as_turing_model(Replicate(walk(); n_strata = 10), (10, 6)),
            as_turing_model(CombineLatentModels(fill(walk(), 8)), 6),
            as_turing_model(
                CombineInfections(fill(Renewal([0.2, 0.3, 0.5]), 8)), 6
            ),
        )
        args = Tuple{typeof(model), typeof(VarInfo(model))}
        @test isconcretetype(
            only(Base.return_types(DynamicPPL.evaluate!!, args))
        )
    end
end
