# Time a gradient of each model a docs page fits, on every AD backend.
#
#   julia --project=docs benchmark/tutorial_gradients.jl <page.md>
#
# The page's own code builds the models. A NUTS fit is recorded and replaced by
# a few prior draws, so the rest of the page still runs. A plot is not drawn.
# Run each page in its own process: the first-call time includes compilation.

import ADFixtures
import DynamicPPL
import LogDensityProblems as LDP
import Enzyme, ForwardDiff, Mooncake, ReverseDiff
import Turing
using ADTypes: ADTypes
using LinearAlgebra: norm
using Printf: @printf
using Random: Xoshiro
using Statistics: median

const FITS = Any[]
const PAGE_BLOCK = r"^```@(example|setup)([^\n]*)\n(.*?)^```"ms

# Shadows `sample` in a page's module.
function record_sample(args...; kwargs...)
    model = first(a for a in args if a isa DynamicPPL.Model)
    if any(a -> a isa Turing.Inference.NUTS, args)
        spl = first(a for a in args if a isa Turing.Inference.NUTS)
        push!(FITS, (; model, page_backend = spl.adtype))
    end
    return Turing.sample(
        Xoshiro(1), model, Turing.Prior(), Turing.MCMCThreads(), 5, 2;
        progress = false
    )
end

function run_page(page)
    src = read(page, String)
    mods = Dict{String, Module}()
    data = joinpath(dirname(abspath(page)), "data")
    cd(mktempdir())
    isdir(data) && symlink(data, "data")
    for (i, m) in enumerate(eachmatch(PAGE_BLOCK, src))
        name = strip(first(split(m[2] * ";", ";")))
        mod = get!(mods, isempty(name) ? "block$i" : name) do
            x = Module(Symbol(:page_, i))
            Core.eval(x, :(const sample = $record_sample))
            x
        end
        try
            include_string(mod, m[3], "$(basename(page))#$i")
        catch e
            msg = first(sprint(showerror, e), 200)
            println("  block $i did not run: ", replace(msg, '\n' => ' '))
        end
    end
    return nothing
end

# Points to compare at: prior draws, in the unconstrained space NUTS works in.
function points(model, n)
    xs = Vector{Float64}[]
    for seed in 1:(20 * n)
        length(xs) == n && break
        vi = DynamicPPL.VarInfo(Xoshiro(seed), model)
        x = DynamicPPL.link(vi, model)[:]
        f = DynamicPPL.LogDensityFunction(
            model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll()
        )
        isfinite(LDP.logdensity(f, x)) && push!(xs, x)
    end
    return xs
end

function ldf(model, adtype)
    return DynamicPPL.LogDensityFunction(
        model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll(); adtype
    )
end

gradient(f, x) = last(LDP.logdensity_and_gradient(f, x))

# Median time of one gradient, cycling through the points, for about a second.
function gradient_time(f, xs)
    ts = Float64[]
    start = time()
    while length(ts) < 20 || (time() - start < 1 && length(ts) < 10_000)
        x = xs[mod1(length(ts) + 1, length(xs))]
        push!(ts, @elapsed gradient(f, x))
        time() - start > 60 && break
    end
    return median(ts)
end

function compare(page, k, fit)
    model = fit.model
    xs = points(model, 5)
    isempty(xs) && return println("  no prior draw has a finite density")
    ref = Vector{Float64}[]
    println("\n## ", basename(page), ", fit $k: ", length(first(xs)),
        " parameters; the page uses ", nameof(typeof(fit.page_backend)))
    println("\n| Backend | Gradient (μs) | Preparation (s) | " *
        "First gradient (s) | Largest relative error |")
    println("|---|---|---|---|---|")
    for (name, adtype) in ADFixtures.backends()
        try
            prep = @elapsed (f = ldf(model, adtype))
            first_call = @elapsed gradient(f, first(xs))
            # ForwardDiff runs first and is what the others are compared with.
            isempty(ref) && append!(ref, [gradient(f, x) for x in xs])
            err = maximum(
                norm(gradient(f, x) - r) / max(norm(r), 1)
                    for (x, r) in zip(xs, ref)
            )
            t = gradient_time(f, xs)
            @printf(
                "| %s | %.1f | %.1f | %.1f | %.1e |\n", name, 1.0e6 * t, prep,
                first_call, err
            )
        catch e
            msg = replace(first(sprint(showerror, e), 120), r"[\n|]" => " ")
            println("| ", name, " | fails: ", msg, " | | | |")
        end
        flush(stdout)
    end
    return nothing
end

page = abspath(only(ARGS))
run_page(page)
isempty(FITS) && println(basename(page), ": no NUTS fit found")
for (k, fit) in enumerate(FITS)
    # The page's code is newer than this script, so call into it as such.
    Base.invokelatest(compare, page, k, fit)
end
