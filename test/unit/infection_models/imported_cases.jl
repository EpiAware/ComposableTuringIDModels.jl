# Renewal modifiers: `ImportedCases`, `SusceptibleDepletion` and any other,
# resolved to the modifiers of ComposableRecurrences before the renewal runs.

@testsnippet Modifiers begin
    using ComposableTuringIDModels: resolve_modifiers
    import ComposableRecurrences as CR

    g = [0.2, 0.3, 0.5]
    # Infections at a constant R_t from one infection.
    run(modifiers...; R = 1.0, n = 30) = simulate(
        Renewal(
            g, modifiers...;
            rt = FixedIntercept(log(R)), initialisation = Dirac(0.0)
        ), n
    ).I_t
end

@testitem "ImportedCases adds a constant or a path of cases" setup = [Common, Modifiers] begin
    @test ImportedCases(Normal()) isa C.AbstractRenewalModifier
    @test ImportedCases(Normal()).transformation === exp
    for wrong in (1.0, "constant")
        @test_throws MethodError ImportedCases(wrong)
    end

    # The rate is exponentiated, so it can have any prior. A constant is kept
    # as one number.
    constant = simulate(ImportedCases(Dirac(log(3.0))), 5)
    @test constant isa CR.Transform
    @test constant.θ ≈ 3.0
    path = simulate(ImportedCases(FixedIntercept(log(2.0))), 5)
    @test path.θ isa CR.TimeVarying
    @test path.θ.x ≈ fill(2.0, 5)
    # A vector of priors is one for each step, and has to be as long.
    daily = ImportedCases([Dirac(log(x)) for x in 1.0:4.0])
    @test CR.Recurrence([0.0]; modifiers = (simulate(daily, 4),))(; stop = 4) ≈
        1:4
    @test_throws Exception run(daily; n = 5)

    # At R_t = 1 each case adds one more a day for good, less those to come.
    @test run()[end] ≈ 1
    for rate in (-2.0, 0.5)
        imported = run(ImportedCases(FixedIntercept(rate)))
        @test all(imported .> run())
        @test issorted(imported)
    end
    # Nothing hides a rate that takes infections below zero.
    @test any(
        <(0),
        run(ImportedCases(FixedIntercept(-2.0); transformation = identity))
    )
end

@testitem "modifiers apply in the order they are given" setup = [Common, Modifiers] begin
    pool, imports = SusceptibleDepletion(50.0),
        ImportedCases(FixedIntercept(log(5.0)))
    # Cases imported after the depletion are not scaled by it.
    @test run(pool, imports)[end] > run(imports, pool)[end]
    # The pool bounds an epidemic that would grow.
    depleted = run(SusceptibleDepletion(1000.0); R = 1.5)
    @test all(>(0), depleted)
    @test sum(depleted) < 1000
    # Each is the ComposableRecurrences modifier it stands for.
    @test run(pool, imports; R = 1.5) ≈ run(
        CR.Depletion(50.0, CR.Hazard()), CR.Transform(+, 5.0); R = 1.5
    )
    floored = SusceptibleDepletion(1000.0; depletion = CR.Floor())
    @test run(floored; R = 1.5) ≈
        run(CR.Depletion(1000.0, CR.Floor()); R = 1.5)
    # That package has forms with no wrapper here.
    truncated_pool = run(CR.Depletion(50.0, CR.Truncate()); R = 1.5)
    @test sum(truncated_pool) <= 50 + 1.0e-8
end

@testitem "modifiers are resolved once and drawn by position" setup = [Common, Modifiers] begin
    @test simulate(SusceptibleDepletion([1.0, 2.0]), (2, 10)) isa CR.Depletion
    @test resolve_modifiers((), 10)() == ()

    imports = CR.Transform(+, 0.1)
    pool = SusceptibleDepletion(1.0e3)
    resolved = resolve_modifiers((pool, imports), 10)
    @test isempty(rand(resolved))
    @test resolved()[1] == simulate(pool, 10)
    @test only(resolved()[1].pieces).form isa CR.Hazard
    @test resolved()[2] === imports

    # Only the ones with priors draw.
    model = resolve_modifiers(
        (
            pool, ImportedCases(Normal(-1.0, 0.1)), imports,
            ImportedCases(walk()),
        ), 10
    )
    @test prefixes(model) == Set(["modifier_2", "modifier_4"])
    @test "modifier_2.import_rates" in variables(model)
    kinds = (CR.Depletion, CR.Transform, CR.Transform, CR.Transform)
    @test all(isa.(model(), kinds))
end

@testitem "a renewal takes modifiers from outside the package" setup = [Common, Modifiers] begin
    # One with a prior, which resolves to a modifier of ComposableRecurrences.
    struct Scaled{P} <: C.AbstractRenewalModifier
        log_scale::P
    end
    @model function C.as_turing_model(m::Scaled, n)
        log_scale ~ as_turing_submodel(m.log_scale, n; prefix = true)
        return CR.Transform((v, c) -> c * v, exp(C.at(log_scale, 1)))
    end
    # One that is a step of a recurrence and nothing else.
    struct Halve end
    CR.isstateless(::Halve) = true
    CR.step(::Halve, θ, v, s) = (v / 2, s)

    halved = run(CR.Transform(v -> v / 2); R = 1.5)
    @test all(halved .< run(; R = 1.5))
    @test run(Halve(); R = 1.5) ≈ halved
    @test run(Scaled(FixedIntercept(log(0.5))); R = 1.5) ≈ halved
    @test resolve_modifiers((Halve(),), 20)() === (Halve(),)
    @test Renewal(; generation_time = g, modifiers = Halve()).modifiers ===
        (Halve(),)
    drawn = resolve_modifiers((Halve(), Scaled(Normal(-0.1, 0.05))), 20)
    @test variables(drawn) == ["modifier_2.log_scale"]

    # What cannot be a modifier says why.
    @test_throws "ComposableRecurrences modifiers" Renewal(g, 1.0)
    @test_throws "no `as_turing_model` method" as_turing_model(1.0, 20)
    struct Unresolved <: C.AbstractRenewalModifier end
    @test_throws "must implement `as_turing_model(mod, n)`" run(Unresolved())
end
