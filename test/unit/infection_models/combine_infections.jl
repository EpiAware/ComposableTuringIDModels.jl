@testitem "CombineInfections stacks models as strata" setup = [Common] begin
    pair = [direct(), renewal()]
    @test CombineInfections(pair).names == ["inf1", "inf2"]
    model = CombineInfections(pair, ["north", "south"])
    @test model isa C.AbstractInfectionModel
    @test C.implements_infection_interface(model)
    @test_throws ArgumentError CombineInfections(typeof(direct())[])
    @test_throws DimensionMismatch CombineInfections([direct()], ["x", "y"])

    built = as_turing_model(model, 12)
    out = built(Xoshiro(901))
    @test size(out.I_t) == (2, 12)
    @test all(>=(0), out.I_t)
    @test keys(out.Z_t) == (:north, :south)
    @test length.(values(out.Z_t)) == (12, 12)
    # Data with a row for each of them gives a shape.
    @test size(as_turing_model(model, (2, 12))().I_t) == (2, 12)
    @test_throws "2 models" as_turing_model(model, (3, 12))()
    # Each keeps its own draws under its name.
    @test out.I_t[1, :] != out.I_t[2, :]
    @test prefixes(built) == Set(["north", "south"])
    tree = repr(MIME"text/plain"(), model)
    @test contains(tree, "CombineInfections\n")
    @test contains(tree, "DirectInfections")
end
