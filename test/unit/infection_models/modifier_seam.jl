# The pre-scan seam that resolves renewal modifiers before the recurrence.

@testitem "modifiers that draw nothing resolve to their recurrence form" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: _resolve_modifiers
    import ComposableRecurrences as CR
    fixed = (SusceptibleDepletion(1.0e3), CR.Depletion(5.0e2, CR.Floor()))
    resolved = _resolve_modifiers(fixed, 10)()
    @test length(resolved) == 2
    @test resolved[1] isa CR.Depletion
    # The same value the modifier's own model gives.
    @test resolved[1] == as_turing_model(SusceptibleDepletion(1.0e3), 10)()
    @test resolved[2] === fixed[2]
    # Nothing is sampled.
    @test isempty(keys(rand(_resolve_modifiers(fixed, 10))))
end

@testitem "the empty modifier tuple resolves to an empty tuple" begin
    using ComposableTuringIDModels: _resolve_modifiers
    @test _resolve_modifiers((), 10)() == ()
end

@testitem "modifier names are positional and fixed at compile time" begin
    using ComposableTuringIDModels: _modifier_names
    using DynamicPPL: @varname
    @test _modifier_names(Val(0)) == ()
    expected =
        (@varname(modifier_1), @varname(modifier_2), @varname(modifier_3))
    @test _modifier_names(Val(3)) == expected
    # Folded where the count comes from a tuple's type, as in the seam.
    names_for(mods) = _modifier_names(Val(length(mods)))
    types = Base.return_types(names_for, (NTuple{3, Int},))
    @test only(types) == typeof(expected)
end

@testitem "a mixed modifier tuple keeps positional prefixes on draws" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: _resolve_modifiers
    import ComposableRecurrences as CR
    mods = (
        SusceptibleDepletion(1.0e3), ImportedCases(Normal(-1.0, 0.1)),
        CR.Transform(+, 0.1),
    )
    model = _resolve_modifiers(mods, 10)
    ks = string.(collect(keys(rand(model))))
    @test any(k -> startswith(k, "modifier_2.import_rates"), ks)
    @test !any(k -> startswith(k, "modifier_1."), ks)
    @test !any(k -> startswith(k, "modifier_3."), ks)
    resolved = model()
    @test length(resolved) == 3
    @test resolved[1] isa CR.Depletion
    @test resolved[2] isa CR.Transform
    @test resolved[3] === mods[3]
end

# A renewal whose modifiers are not inferred runs its recurrence through
# dynamic dispatch, which costs a reverse-mode gradient two orders of
# magnitude.
@testitem "a renewal is inferred whatever its modifiers draw" begin
    using ComposableTuringIDModels, Distributions, Turing
    using ComposableTuringIDModels: AbstractRenewalModifier,
        _resolve_modifiers, _at
    using DynamicPPL: DynamicPPL, VarInfo
    import ComposableRecurrences as CR

    # A modifier written outside the package takes the same path.
    struct ScaledSeam{P} <: AbstractRenewalModifier
        log_scale::P
    end
    Turing.@model function ComposableTuringIDModels.as_turing_model(
            mod::ScaledSeam, n
        )
        log_scale ~ as_turing_submodel(mod.log_scale, n; prefix = true)
        return CR.Transform((v, c) -> c * v, exp(_at(log_scale, 1)))
    end

    function inferred(model)
        vi = VarInfo(model)
        types = Base.return_types(
            DynamicPPL.evaluate!!, (typeof(model), typeof(vi))
        )
        return isconcretetype(only(types))
    end

    depletion = SusceptibleDepletion(1.0e3)
    imports = ImportedCases(Normal(-1.0, 0.1))
    path = ImportedCases(RandomWalk())
    scaled = ScaledSeam(Normal(-0.1, 0.05))
    shift = CR.Transform(+, 0.1)
    for mods in (
            (), (depletion,), (shift,), (imports,), (scaled,),
            (depletion, imports), (imports, imports), (imports, path),
            (depletion, scaled, imports),
            (depletion, imports, shift, path, scaled),
        )
        @test inferred(_resolve_modifiers(mods, 10))
        renewal = Renewal(
            [0.2, 0.3, 0.5], mods...; rt = RandomWalk(),
            initialisation = Normal()
        )
        @test inferred(as_turing_model(renewal, 10))
    end
end

@testitem "expected_Rt matches the explicit generation-interval sum" begin
    using ComposableTuringIDModels
    using LinearAlgebra: dot
    g = [0.1, 0.2, 0.3, 0.25, 0.15]
    infections = collect(range(10.0, 80.0; length = 30)) .+ sin.(1:30)
    n = length(g)
    ref = [
        infections[t] / dot(reverse(g), infections[(t - n):(t - 1)])
            for t in (n + 1):length(infections)
    ]
    @test expected_Rt(g, infections) ≈ ref
end
