using ADFixtures, ADTypes, DifferentiationInterface, Enzyme
Enzyme.Compiler.VERBOSE_ERRORS[] = true
name = ARGS[1]
m = Dict(ADFixtures._models())[name]
f, θ0, _ = ADFixtures._logdensity(m)
be = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)
try
    g = DifferentiationInterface.gradient(f, be, θ0)
    println("RES ok")
catch e
    println("RES ERR ", first(sprint(showerror, e), 12000))
end
