@testitem "IDProblem pairs a model with its data and needs no length" begin
    using ComposableTuringIDModels, Distributions, Random, Accessors
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    Random.seed!(71)
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    problem = IDProblem(model, Vector{Missing}(missing, 20))
    @test problem.model === model
    sim = as_turing_model(problem)()
    @test length(sim.generated_y_t) == 20
    @test length(sim.Z_t) == 20

    # The problem's route and the model's route build the same model, so
    # holding one is a convenience rather than a fork in the API.
    y = sim.generated_y_t
    @test keys(VarInfo(as_turing_model(IDProblem(model, y)))) ==
        keys(VarInfo(as_turing_model(model, y, length(y))))

    # Refitting to a different series is a new problem, built with `Accessors`,
    # rather than a second argument to `as_turing_model`.
    refit = @set problem.data = fill(5, 12)
    @test refit.model === model
    @test isequal(refit.data, fill(5, 12))
    @test isequal(problem.data, Vector{Missing}(missing, 20))
    @test length(as_turing_model(refit)().generated_y_t) == 12
end

@testitem "IDProblem refuses streams that disagree at construction" begin
    using ComposableTuringIDModels, Distributions, Accessors
    using ComposableTimeSeries: RandomWalk
    infection = DirectInfections(
        ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
    )
    # Two streams over one infection stratum, so the observation count is read
    # off `cases` and `deaths` can genuinely contradict it.
    obs = SplitObservations(
        (cases = PoissonError(), deaths = PoissonError()),
        reshape([1.0, 1.0], 2, 1)
    )
    model = IDModel(infection, obs)
    ragged = (cases = fill(5, 30), deaths = fill(1, 40))
    @test_throws ArgumentError IDProblem(model, ragged)
    # The guard is an inner constructor, so respecifying into the same mistake
    # is refused too.
    ok = IDProblem(model, (cases = fill(5, 30), deaths = fill(1, 30)))
    @test_throws ArgumentError @set ok.data = ragged

    # It never refuses what `as_turing_model` accepts. A shorter stream is
    # right-aligned rather than wrong, and a single series cannot disagree with
    # a count read off itself.
    @test IDProblem(model, (cases = fill(5, 30), deaths = fill(1, 20))) isa
        IDProblem
    plain = IDModel(infection, PoissonError())
    @test IDProblem(plain, fill(5, 30)) isa IDProblem
    # Both simulation routes stay constructible.
    @test IDProblem(plain, Vector{Missing}(missing, 20)) isa IDProblem
    blank = (
        cases = Vector{Missing}(
            missing, 20
        ), deaths = Vector{Missing}(missing, 20),
    )
    @test IDProblem(model, blank) isa IDProblem
    # And a model reading named fields rather than streams is not mistaken for
    # two disagreeing streams.
    binomial = IDModel(infection, BinomialError())
    @test IDProblem(binomial, (y = fill(5, 30), N = fill(20, 30))) isa IDProblem
end

@testitem "a blank series is a problem awaiting its observations" begin
    using ComposableTuringIDModels, Distributions, Accessors, Random
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    Random.seed!(73)
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(log(20), 0.2)
        ),
        LatentDelay(PoissonError(), fill(1 / 5, 5))
    )
    # A blank series is how a shape is fixed before the observations arrive.
    # It carries a length, so it simulates.
    waiting = IDProblem(model, Vector{Missing}(missing, 20))
    @test length(as_turing_model(waiting)().generated_y_t) == 20
    @test data_requirements(waiting).n == 20
    # `n_supplied` counts positions in the series, as it does for a series with
    # gaps in it, so a blank series reports its length rather than `nothing`.
    # How much was observed is the display's question, not the report's.
    @test data_requirements(waiting)[1].n_supplied == 20
    @test data_fits(data_requirements(waiting))

    # A scalar `missing` has no length, so it is not a way to express this.
    @test_throws ArgumentError IDProblem(model, missing)

    # Attaching the data gives what the constructor gives, field for field.
    y = fill(5, 20)
    attached = @set waiting.data = y
    built = IDProblem(model, y)
    @test all(
        f -> isequal(getfield(attached, f), getfield(built, f)),
        fieldnames(IDProblem)
    )
    @test keys(VarInfo(as_turing_model(attached))) ==
        keys(VarInfo(as_turing_model(built)))
    # The blank problem is unchanged, since `@set` builds rather than mutates.
    @test isequal(waiting.data, Vector{Missing}(missing, 20))
end

@testitem "IDProblem refuses a bare length in place of its data" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: RandomWalk
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    problem = IDProblem(model, fill(5, 30))
    # The generic method would report as if no data had been supplied, which
    # discards the half of the pairing the type exists for.
    @test_throws ArgumentError data_requirements(problem, 30)
    @test_throws ArgumentError data_requirements(problem, (2, 30))
end

@testitem "IDProblem prints its component tree and a data summary" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Stratify, IID
    using ComposableTimeSeries: RandomWalk
    infection = DirectInfections(
        ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
    )
    model = IDModel(infection, PoissonError())
    render(x) = sprint(show, MIME"text/plain"(), x)

    plain = render(IDProblem(model, fill(5, 30)))
    @test startswith(plain, "IDProblem\n")
    # The model's components hang off the problem rather than under a node of
    # their own, and the data is the last sibling.
    @test occursin("├─ infection: DirectInfections", plain)
    @test occursin("├─ observation: PoissonError", plain)
    @test occursin("└─ data: 30 observations (Int64)", plain)

    # A wholly blank series says it is simulating rather than reporting zero
    # observations.
    blank = render(IDProblem(model, Vector{Missing}(missing, 30)))
    @test occursin(
        "└─ data: none, 30 time points (simulating from the prior)", blank
    )

    gappy = render(
        IDProblem(model, Vector{Union{Missing, Int}}([missing; fill(5, 29)]))
    )
    @test occursin("└─ data: 30 observations, 1 missing", gappy)

    # A `NamedTuple` names its entries without claiming they are streams: they
    # are for a `SplitObservations`, but a `BinomialError` reads `(y, N)` as one
    # stream's
    # fields.
    split = IDModel(
        infection, SplitObservations(
            (cases = PoissonError(), deaths = PoissonError())
        )
    )
    streams = render(
        IDProblem(split, (cases = fill(5, 30), deaths = fill(1, 30)))
    )
    @test occursin("└─ data: 30 observations in each of cases, deaths", streams)

    binom = render(
        IDProblem(
            IDModel(infection, BinomialError()), (
                y = fill(5, 30), N = fill(20, 30),
            )
        )
    )
    @test occursin("└─ data: 30 observations in each of y, N", binom)

    blank_streams = render(
        IDProblem(
            split, (
                cases = Vector{Missing}(missing, 30),
                deaths = Vector{Missing}(missing, 30),
            )
        )
    )
    @test occursin(
        "└─ data: none, 30 time points (simulating from the prior)",
        blank_streams,
    )

    stratified = IDModel(
        DirectInfections(;
            Z = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
            initialisation = IID(Normal())
        ),
        PoissonError()
    )
    strata = render(IDProblem(stratified, fill(5, 2, 30)))
    @test occursin("└─ data: 2 strata x 30 observations", strata)

    blank_strata = render(
        IDProblem(stratified, Matrix{Missing}(missing, 2, 30))
    )
    @test occursin(
        "└─ data: none, 30 time points (simulating from the prior)",
        blank_strata,
    )

    # Compact rendering stays one line, as it does for a component.
    @test sprint(show, IDProblem(model, fill(5, 30))) == "IDProblem"
end

@testitem "IDProblem reports its own data requirements" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: Stratify, IID
    using ComposableTimeSeries: RandomWalk
    infection = DirectInfections(
        ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
    )
    obs = LatentDelay(PoissonError(), fill(1 / 5, 5))       # lead-in 4

    problem = IDProblem(IDModel(infection, obs), fill(10, 30))
    @test data_requirements(problem).n == 30
    @test data_requirements(problem).series_length == 34
    # The report is the model's over the same data, printed the same way.
    report(x...) = sprint(show, MIME"text/plain"(), data_requirements(x...))
    @test report(problem) == report(problem.model, fill(10, 30), 30)

    # A stratified problem reports on the stratum axis, because the shape comes
    # from the same helper `as_turing_model` builds with.
    stratified = IDModel(
        DirectInfections(;
            Z = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
            initialisation = IID(Normal())
        ),
        obs
    )
    @test data_requirements(IDProblem(stratified, fill(10, 2, 30))).n == 30
end

@testitem "_obs_data_shape resolves stratified shapes from data or SplitObservations" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: _obs_data_shape
    # The two-argument `as_turing_model`, `IDProblem` and `forecast` share this
    # helper, so every branch it can take is exercised directly here rather
    # than only through the callers.
    plain = PoissonError()
    Y = fill(5.0, 2, 10)
    @test _obs_data_shape(plain, Y, 10) == (2, 10)   # AbstractMatrix y_t
    mapped = SplitObservations(
        PoissonError(), [1.0 1.0 1.0]
    )    # 1 stream, 3 inf strata
    @test _obs_data_shape(mapped, fill(5.0, 1, 10), 10) == (3, 10)

    named = SplitObservations((a = PoissonError(), b = PoissonError()))
    y_nt = (a = fill(5.0, 10), b = fill(3.0, 10))
    @test _obs_data_shape(named, y_nt, 10) == (2, 10)   # NamedTuple y_t

    # A `SplitObservations` that fixes its own stratum count resolves the same
    # shape with
    # or without data.
    @test _obs_data_shape(plain, missing, 10) == 10
    # A blank series carries a length but no stream axis, so it reaches the
    # same fallback a scalar `missing` does.
    @test _obs_data_shape(mapped, missing, 10) == (3, 10)
    @test _obs_data_shape(mapped, Vector{Missing}(missing, 10), 10) == (3, 10)
    @test _obs_data_shape(named, missing, 10) == (2, 10)
    @test _obs_data_shape(named, Vector{Missing}(missing, 10), 10) == (2, 10)

    # A strata template takes its stream names from the data, so with
    # `y_t = missing` there is nothing to read a stratum count from and the
    # shape falls back to a single series.
    strata_template = SplitObservations(PoissonError())
    @test _obs_data_shape(strata_template, missing, 10) == 10
    @test _obs_data_shape(strata_template, y_nt, 10) == (2, 10)
end

@testitem "a data axis stratifies only where the component says it is streams" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: define_y_t
    using ComposableTuringIDModels: _obs_data_shape
    # A reporting triangle's rows are reference days and its columns reporting
    # delays, so neither axis is a stream axis.
    # The dense matrix and the built carrier are two spellings of one dataset
    # and must give the same shape.
    tri = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
    N = [10 5 2; 12 6 3; 14 7 4]
    carrier = define_y_t(tri, N, fill(20.0, 3))
    @test _obs_data_shape(tri, N, 3) == 3
    @test _obs_data_shape(tri, carrier, 3) == 3
    @test _obs_data_shape(tri, missing, 3) == 3
    # A modifier in front of the triangle does not change what its data means.
    @test _obs_data_shape(LatentDelay(tri, [0.5, 0.5]), N, 3) == 3

    # `BinomialError` takes its trials beside its counts, so the two fields are
    # one stream rather than two, and a panel keeps its stream axis.
    binom = BinomialError()
    @test _obs_data_shape(binom, (y = fill(5, 10), N = fill(20, 10)), 10) == 10
    @test _obs_data_shape(
        binom, (y = fill(5, 2, 10), N = fill(20, 2, 10)), 10
    ) == (2, 10)

    # Every error family takes its observations in `y`, so wrapping a series in
    # a `NamedTuple` must not change the model it builds.
    plain = PoissonError()
    @test _obs_data_shape(plain, (y = fill(5, 10),), 10) ==
        _obs_data_shape(plain, fill(5, 10), 10)
    @test _obs_data_shape(plain, (y = fill(5, 2, 10),), 10) ==
        _obs_data_shape(plain, fill(5, 2, 10), 10)
end

@testitem "a nested SplitObservations's weight map fixes the stratum count" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: _obs_data_shape
    # The map states the model's stratum count, so a modifier wrapped round the
    # `SplitObservations` does not hide it and the count holds with no data to
    # read.
    nested = LatentDelay(
        SplitObservations(PoissonError(), [1.0 1.0 1.0]), [0.5, 0.3, 0.2]
    )
    @test _obs_data_shape(nested, fill(5.0, 1, 10), 10) == (3, 10)
    @test _obs_data_shape(nested, missing, 10) == (3, 10)
end

@testitem "the resolved shape is inferred rather than a union" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTuringIDModels: _obs_data_shape
    # The shape is built in a `@model` body, so a union return type would make
    # every downstream variable in the model unpredictable to the compiler.
    tri = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
    cases = [
        (PoissonError(), fill(5.0, 12)),
        (PoissonError(), fill(5.0, 2, 12)),
        (BinomialError(), (y = fill(5, 12), N = fill(20, 12))),
        (tri, [10 5 2; 12 6 3; 14 7 4]),
        (tri, missing),
        (
            LatentDelay(
                SplitObservations(PoissonError(), [1.0 1.0 1.0]), [0.5, 0.5]
            ),
            fill(5.0, 1, 12),
        ),
        (
            SplitObservations((a = PoissonError(), b = PoissonError())),
            (a = fill(5.0, 12), b = fill(5.0, 12)),
        ),
    ]
    for (obs, y_t) in cases
        types = Base.return_types(
            _obs_data_shape, Tuple{typeof(obs), typeof(y_t), Int}
        )
        @test length(types) == 1
        @test isconcretetype(only(types))
    end
end

@testitem "IDProblem builds a single-series model for a BinomialError" begin
    using ComposableTuringIDModels, Distributions, Random
    using LogExpFunctions: logistic
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    Random.seed!(246)
    # `(y, N)` is one stream's counts and its trials, so the infection process
    # is a single unstratified series.
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), transformation = logistic,
            initialisation = Normal()
        ),
        BinomialError()
    )
    problem = IDProblem(model, (y = fill(5, 10), N = fill(20, 10)))
    m = as_turing_model(problem)
    @test Set(string.(keys(VarInfo(m)))) ==
        Set(["init", "std", "ϵ_t", "init_incidence"])
    @test length(m().Z_t) == 10
end

@testitem "IDProblem builds one series for a reporting triangle either way" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: define_y_t
    using DynamicPPL: VarInfo
    Random.seed!(2460)
    # A dense count matrix and the carrier built from it are the same dataset,
    # so they must build the same model.
    obs = ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
    N = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(log(50), 0.2)
        ),
        obs
    )
    from_matrix = as_turing_model(IDProblem(model, N))
    from_carrier = as_turing_model(
        IDProblem(model, define_y_t(obs, N, fill(20.0, 4)))
    )
    @test keys(VarInfo(from_matrix)) == keys(VarInfo(from_carrier))
    @test Set(string.(keys(VarInfo(from_matrix)))) ==
        Set(["init", "std", "ϵ_t", "init_incidence"])
    @test length(from_matrix().Z_t) == 4
    @test length(from_carrier().Z_t) == 4
end

@testitem "IDProblem resolves a stratified infection process via SplitObservations" begin
    using ComposableTuringIDModels, Distributions, Random
    using ComposableTuringIDModels: Stratify, Hierarchy, IID
    using ComposableTimeSeries: RandomWalk
    Random.seed!(710)
    T = 12
    # A SplitObservations with a weight map fixes the infection-stratum count at
    # the
    # map's column count, regardless of the (1-stream) data.
    infection = DirectInfections(;
        Z = Stratify(
            LatentSeries(RandomWalk()),
            Hierarchy(; across = IID(Normal(0, 0.5)))
        ),
        initialisation = Normal(log(20), 0.2)
    )
    Y = Matrix{Union{Missing, Float64}}(missing, 1, T)
    mapped = IDModel(
        infection, SplitObservations(PoissonError(), [1.0 1.0 1.0])
    )
    problem_map = IDProblem(mapped, Y)
    @test size(as_turing_model(problem_map)().I_t) == (3, T)

    # A SplitObservations with named streams over a blank series builds one
    # stratum per
    # name, reading the length off the series.
    named = IDModel(
        infection, SplitObservations((a = PoissonError(), b = PoissonError()))
    )
    problem_named = IDProblem(named, Vector{Missing}(missing, T))
    @test size(as_turing_model(problem_named)().I_t) == (2, T)
end

@testitem "forecast rejects a non-positive horizon" begin
    using ComposableTuringIDModels, Distributions
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal()
        ),
        PoissonError()
    )
    @test_throws ArgumentError forecast(model, fill(5, 10), :chain, 0)
end

@testitem "forecast takes its random numbers as the first argument" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: ComposableTimeSeries, RandomWalk
    using ComposableTuringIDModels: forecast
    @test forecast === ComposableTimeSeries.forecast
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), initialisation = Normal(1.0, 0.5)
        ), PoissonError()
    )
    y = fill(5, 10)
    problem = IDProblem(model, y)
    chain = sample(
        Xoshiro(1), as_turing_model(model, y), Prior(), 5; progress = false
    )
    ahead(fc) = vec(fc[@varname(y_t[12])])
    first_draw = ahead(forecast(Xoshiro(2), model, y, chain, 3))
    @test ahead(forecast(Xoshiro(2), model, y, chain, 3)) == first_draw
    @test ahead(forecast(Xoshiro(2), problem, chain, 3)) == first_draw
    @test_throws "unsupported keyword argument" forecast(
        model, y, chain, 3; rng = Xoshiro(2)
    )
end

@testitem "forecast extends a RandomWalk model over the horizon" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(101)
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal(1.0, 0.5)
        ),
        PoissonError()
    )
    T, h = 15, 6
    y = as_turing_model(model, fill(missing, T), T)().generated_y_t
    chain = sample(as_turing_model(model, y, T), Prior(), 40; progress = false)
    fc = forecast(model, y, chain, h)
    # The horizon points are predicted and integer-valued counts.
    @test size(fc, 1) == 40
    fut = vec(fc[@varname(y_t[T + 1])])
    @test length(fut) == 40
    @test all(x -> x isa Integer && x ≥ 0, fut)
    @test vec(fc[@varname(y_t[T + h])]) |> length == 40
    # The extended latent path continues the fitted trajectory rather than
    # overwriting it: in-sample Zₜ is unchanged and the path reaches T + h.
    gens_fit = vec(returned(as_turing_model(model, y, T), chain))
    gens_fc = vec(
        returned(
            as_turing_model(
                model, vcat(y, fill(missing, h)),
                T + h
            ), fc
        )
    )
    @test length(gens_fc[1].Z_t) == T + h
    @test all(
        d -> isapprox(gens_fit[d].Z_t, gens_fc[d].Z_t[1:T]; atol = 1.0e-8),
        1:10
    )
end

@testitem "forecast refuses a correlated (non-iid) latent stream" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random, LinearAlgebra
    using ComposableTuringIDModels: AbstractPriorModel, forecast
    Random.seed!(104)
    # A deliberately correlated latent: its stored stream is a smooth MvNormal,
    # so it does NOT factorise across time. Independent-tail extension would be
    # statistically wrong, and forecast must refuse rather than mis-forecast.
    struct CorrLatent <: AbstractPriorModel end
    @model function ComposableTuringIDModels.as_turing_model(::CorrLatent, n)
        Σ = [exp(-abs(i - j) / 5) for i in 1:n, j in 1:n] + 1.0e-6 * I
        z ~ MvNormal(zeros(n), Σ)
        return z
    end
    model = IDModel(
        DirectInfections(; Z = CorrLatent(), initialisation = Normal()),
        PoissonError()
    )
    T, h = 15, 5
    y = as_turing_model(model, fill(missing, T), T)().generated_y_t
    chain = sample(as_turing_model(model, y, T), Prior(), 30; progress = false)
    @test_throws ArgumentError forecast(model, y, chain, h)
end

@testitem "forecast works through an IDProblem and an AR latent" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: AR
    using ComposableTuringIDModels: forecast
    Random.seed!(102)
    T, h = 18, 5
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(AR(1)), initialisation = Normal()
        ), PoissonError()
    )
    y = as_turing_model(
        IDProblem(model, Vector{Missing}(missing, T))
    )().generated_y_t
    # The fitted problem holds the series, so the forecast needs only the chain
    # and the horizon.
    problem = IDProblem(model, y)
    chain = sample(as_turing_model(problem), Prior(), 30; progress = false)
    fc = forecast(problem, chain, h)
    @test size(fc, 1) == 30
    @test length(vec(fc[@varname(y_t[T + h])])) == 30
end

@testitem "forecast extends a stratified model given a matrix y" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Stratify, IID
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(105)
    model = IDModel(
        DirectInfections(;
            Z = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
            initialisation = IID(Normal(log(20.0), 0.3))
        ),
        PoissonError()
    )
    n_strata, T, h = 2, 12, 4
    y = as_turing_model(
        model, fill(missing, n_strata, T), (n_strata, T)
    )().generated_y_t
    chain = sample(
        as_turing_model(model, y, (n_strata, T)), Prior(), 30;
        progress = false
    )
    fc = forecast(model, y, chain, h)
    @test size(fc, 1) == 30
    # Rebuilding at the extended shape and reading the generated quantities
    # back off the forecast draws confirms the matrix-shaped `y` was resolved
    # to the right stratified shape throughout (build, sample, and forecast).
    gens_fc = vec(
        returned(
            as_turing_model(
                model, hcat(y, fill(missing, n_strata, h)),
                (n_strata, T + h)
            ), fc
        )
    )
    @test all(d -> size(gens_fc[d].I_t) == (n_strata, T + h), 1:10)
end

@testitem "forecast extends a stratified model given a NamedTuple y" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Stratify, IID
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(106)
    model = IDModel(
        DirectInfections(;
            Z = Stratify(LatentSeries(RandomWalk()), FixedIntercept(0.0)),
            initialisation = IID(Normal(log(20.0), 0.3))
        ),
        SplitObservations((a = PoissonError(), b = PoissonError()))
    )
    T, h = 12, 4
    y = as_turing_model(
        model, (a = missing, b = missing), (2, T)
    )().generated_y_t
    chain = sample(
        as_turing_model(model, y, (2, T)), Prior(), 30; progress = false
    )
    fc = forecast(model, y, chain, h)
    @test size(fc, 1) == 30
    y_ext = map(v -> vcat(v, fill(missing, h)), y)
    gens_fc = vec(returned(as_turing_model(model, y_ext, (2, T + h)), fc))
    @test all(d -> size(gens_fc[d].I_t) == (2, T + h), 1:10)
end

@testitem "forecast extends a renewal with an inferred generation interval" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(103)
    # An INFERRED generation interval (its distribution parameters carry priors)
    # must not break forecasting: the interval's only RV is the fixed-length
    # parameter draw `θ`, not a per-time stream, so the non-centred horizon
    # extension leaves it untouched.
    gen = UncertainDelay(
        LogNormal,
        [Normal(1.9, 0.2), truncated(Normal(0.5, 0.2), 0, Inf)]; max_delay = 10
    )
    model = IDModel(
        Renewal(;
            generation_time = gen, rt = LatentSeries(RandomWalk()),
            initialisation = Normal()
        ),
        PoissonError()
    )
    T, h = 18, 5
    y = as_turing_model(model, fill(missing, T), T)().generated_y_t
    chain = sample(as_turing_model(model, y, T), Prior(), 30; progress = false)
    fc = forecast(model, y, chain, h)
    @test size(fc, 1) == 30
    @test length(vec(fc[@varname(y_t[T + h])])) == 30
    @test all(x -> x isa Integer && x ≥ 0, vec(fc[@varname(y_t[T + 1])]))
end

@testitem "forecast recomputes a generated quantity, never splices it" tags = [
    :sample,
] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(104)
    # A `:=` quantity such as a recorded `exp_I_t` is stored as a parameter but
    # is not a model input, so it has no prior tail to splice. `predict`
    # recomputes it, and the horizon model's length is what comes back.
    model = IDModel(
        RecordExpectedInfections(
            Renewal(;
                generation_time = [
                    0.2, 0.3, 0.5,
                ], rt = LatentSeries(RandomWalk()),
                initialisation = Normal()
            )
        ),
        PoissonError()
    )
    T, h = 18, 5
    y = as_turing_model(model, fill(missing, T), T)().generated_y_t
    chain = sample(as_turing_model(model, y, T), Prior(), 30; progress = false)
    @test all(d -> length(d) == T, vec(chain[:exp_I_t]))
    fc = forecast(model, y, chain, h)
    @test all(d -> length(d) == T + h, vec(fc[:exp_I_t]))
end

@testitem "forecast draws an explosive prior's latent tail without observing it" tags = [
    :sample,
] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: Renewal
    using ComposableTimeSeries: Differencing
    using ComposableTuringIDModels: forecast
    Random.seed!(2024)
    # A twice differenced series on `log R_t` is
    # prior-explosive: incidence can reach `Inf` on some prior draws.
    # `forecast` reads only the latent variables from its prior draws, so an
    # overflowing draw must not reach the observation family, where a
    # non-finite rate is a `DomainError`.
    diffrt = LatentSeries(
        Differencing(2); init = [Normal(0.0, 0.2), Normal()]
    )
    ren = Renewal(
        generation_time = Gamma(6.5, 0.62); rt = diffrt,
        initialisation = Normal(log(1.0), 0.1)
    )
    model = IDModel(ren, PoissonError())
    y = fill(5, 20)
    chain = sample(
        as_turing_model(model, y, length(y)), Prior(), 12; progress = false
    )
    @test size(forecast(model, y, chain, 6), 1) == 12
    # The family itself still names a non-finite rate.
    @test_throws DomainError rand(SafePoisson(Inf))
end

@testitem "forecast generates its horizon from the posterior" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(104)
    model = IDModel(
        DirectInfections(
            ; Z = LatentSeries(RandomWalk()), initialisation = Normal(1.0, 0.5)
        ),
        PoissonError()
    )
    T, h = 15, 5
    y = Vector{Union{Missing, Int}}(
        as_turing_model(model, fill(missing, T), T)().generated_y_t
    )
    y[[4, 9]] .= missing
    chain = sample(as_turing_model(model, y, T), Prior(), 30; progress = false)
    # Nothing about `y_t` is a parameter of the fit, gaps included, so the
    # horizon cannot be read out of the posterior.
    @test !any(k -> occursin("y_t", string(k)), collect(keys(chain)))

    fc = forecast(model, y, chain, h)
    # It is generated instead: the horizon comes back as counts, per draw.
    @test all(x -> x isa Integer && x >= 0, vec(fc[@varname(y_t[T + 1])]))
    @test length(vec(fc[@varname(y_t[T + h])])) == 30
    # Generating rather than reading gives the in-sample points too, so the
    # same chain carries the in-sample posterior predictive at the gaps.
    @test length(vec(fc[@varname(y_t[4])])) == 30
    @test all(x -> x isa Integer && x >= 0, vec(fc[@varname(y_t[9])]))
end

@testitem "the two-argument form reads a reporting triangle and a binomial's shape" begin
    using ComposableTuringIDModels, Distributions, Random
    using LogExpFunctions: logistic
    using ComposableTimeSeries: RandomWalk
    using DynamicPPL: VarInfo
    Random.seed!(374)
    # The three-argument form has the caller state the shape, so only the routes
    # that read it from the data say whether the data is read correctly.
    infection = DirectInfections(;
        Z = LatentSeries(RandomWalk()), initialisation = Normal(log(50), 0.2)
    )
    triangle = IDModel(
        infection, ReportTriangle(PoissonError(), [0.5, 0.3, 0.2])
    )
    N = [10 5 2; 12 6 3; 14 7 4; 16 8 5]
    @test length(as_turing_model(triangle, N)().Z_t) == 4
    @test length(as_turing_model(IDProblem(triangle, N))().Z_t) == 4

    prevalence = DirectInfections(;
        Z = LatentSeries(
            RandomWalk()
        ), transformation = logistic, initialisation = Normal()
    )
    binomial = IDModel(prevalence, BinomialError())
    y = (y = fill(5, 10), N = fill(20, 10))
    @test length(as_turing_model(binomial, y)().Z_t) == 10
    @test length(as_turing_model(IDProblem(binomial, y))().Z_t) == 10
    # A scalar number of trials is one value for every time point, so the
    # series length comes from the counts whichever field is listed first.
    @test length(
        as_turing_model(binomial, (N = 20, y = fill(5, 10)))().Z_t
    ) == 10
end

@testitem "forecast of a BinomialError takes the horizon's trials from `future`" begin
    using ComposableTuringIDModels, Distributions, Random, Turing
    using LogExpFunctions: logistic
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(273)
    T = 10
    y = (y = fill(20, T), N = fill(1000, T))
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), transformation = logistic,
            initialisation = Normal(-3.0, 0.2)
        ),
        BinomialError()
    )
    chain = sample(as_turing_model(model, y, T), Prior(), 10; progress = false)
    fc = forecast(model, y, chain, 3; future = (N = fill(1000, 3),))
    @test size(fc, 1) == 10
    # Future trials are data the model cannot invent, so leaving them out is an
    # error that names the field, rather than a shape failure further in.
    err = try
        forecast(model, y, chain, 3)
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("N", err.msg)
    @test_throws DimensionMismatch forecast(
        model, y, chain, 3; future = (N = fill(1000, 2),)
    )
    # A problem takes the same keyword.
    problem = IDProblem(model, y)
    @test size(
        forecast(problem, chain, 3; future = (N = fill(1000, 3),)), 1
    ) == 10
end

@testitem "forecast draws the prior tail without sampling the observations" begin
    using ComposableTuringIDModels, Distributions, Random, Turing
    using ComposableTimeSeries: RandomWalk
    using ComposableTuringIDModels: forecast
    Random.seed!(403)
    T = 12
    y = fill(100, T)
    obs = NegativeBinomialError()
    # Fitted under a moderate prior, then forecast under a prior whose draws
    # overflow to infinite expected cases.
    # Only the latent tail is drawn from the prior, so those draws never reach
    # the observation sampler that rejects an infinite mean.
    fitted = IDModel(
        DirectInfections(
            ; Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(log(50), 0.1)
        ),
        obs
    )
    chain = sample(as_turing_model(fitted, y, T), Prior(), 20; progress = false)
    wild = IDModel(
        DirectInfections(
            ; Z = LatentSeries(
                RandomWalk()
            ), initialisation = Normal(800.0, 1.0)
        ),
        obs
    )
    prior_draw = as_turing_model(wild, missing, T)
    @test_throws DomainError prior_draw()
    fc = forecast(fitted, y, chain, 4)
    @test size(fc, 1) == 20
    # The same extension holds when the model's own prior is the wild one.
    @test size(forecast(wild, y, chain, 4), 1) == 20
    # A draw that is itself infinite has nothing to forecast.
    wild_chain = sample(
        as_turing_model(wild, y, T), Prior(), 5; progress = false
    )
    @test_throws "infinite infections" forecast(wild, y, wild_chain, 4)
end

@testitem "forecast keeps the fitted path or refuses" tags = [:sample] begin
    using ComposableTuringIDModels, Distributions, Turing, Random
    using ComposableTuringIDModels: forecast, IID
    using ComposableTimeSeries: RandomWalk
    n, h = 20, 6
    y = fill(20, n)
    length_scale = truncated(Normal(0, 10); lower = 1)
    function fit(Z)
        model = IDModel(
            DirectInfections(; Z, initialisation = Normal(3.0, 0.1)),
            PoissonError()
        )
        chain = sample(
            Xoshiro(1), as_turing_model(model, y), Prior(), 3; progress = false
        )
        return model, chain
    end
    infections(model, chain, n) = map(
        q -> q.I_t,
        vec(returned(as_turing_model(model.infection_model, n), chain))
    )
    for latent in (
            LatentSeries(RandomWalk()), ExactGP(; length_scale),
            HilbertSpaceGP(; length_scale, steps = n + h),
        )
        model, chain = fit(latent)
        fc = forecast(Xoshiro(2), model, y, chain, h)
        for (fitted, ahead) in zip(
                infections(model, chain, n), infections(model, fc, n + h)
            )
            @test ahead[1:n] ≈ fitted
        end
    end
    for (latent, name) in (
            HilbertSpaceGP(; length_scale) => "HilbertSpaceGP",
            ConcatLatentModels([IID(Normal()), IID(Normal())]) =>
                "ConcatLatentModels",
        )
        model, chain = fit(latent)
        @test_throws "`Z` ($name)" forecast(model, y, chain, h)
    end
end

@testitem "forecast gives final counts when the data are truncated" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL, Random
    using Statistics: mean
    using Turing: Prior, sample
    using ComposableTuringIDModels: Stratify, forecast

    # The final count is a million a day, large enough that Poisson noise is
    # 0.1% of it.
    flat = DirectInfections(;
        Z = FixedIntercept(0.0), initialisation = Normal(log(1.0e6), 1.0e-6)
    )
    truncate = RightTruncate(PoissonError(), [0.2, 0.7, 1.0])
    n, h = 10, 4
    reported = 1.0e6 .* [ones(8); 0.7; 0.2]
    final = fill(1.0e6, h)
    counts = round.(Int, reported)
    rng = Xoshiro(1)
    draws(chain, name) = reduce(hcat, vec(chain[name]))
    fit(model, y) = sample(
        rng, as_turing_model(model, y), Prior(), 5; progress = false
    )

    model = IDModel(flat, truncate)
    fc = forecast(rng, model, counts, fit(model, counts), h)
    @test all(
        isapprox.(draws(fc, @varname(y_t)), [reported; final]; rtol = 0.01)
    )

    # Weekly totals, truncated by the week: the last two of three weeks of data
    # are part reported, and the two weeks of the horizon are final.
    weekly = IDModel(
        flat,
        ComposableTuringIDModels.Aggregate(truncate, [0, 0, 0, 0, 0, 0, 7])
    )
    weeks = fill(10^6, 21)
    fit_weeks = sample(
        rng, as_turing_model(weekly, weeks), Prior(), 5; progress = false
    )
    fc_weeks = forecast(rng, weekly, weeks, fit_weeks, 14)
    @test all(
        isapprox.(
            draws(fc_weeks, @varname(y_t)), 7.0e6 .* [1, 0.7, 0.2, 1, 1];
            rtol = 0.01
        )
    )

    # A truncated stream beside one that is not.
    two = DirectInfections(;
        Z = Stratify(FixedIntercept(0.0), FixedIntercept(0.0)),
        initialisation = flat.initialisation
    )
    streams = IDModel(
        two, SplitObservations((admissions = truncate, tests = PoissonError()))
    )
    y = (admissions = counts, tests = fill(10^6, n))
    both = forecast(rng, streams, y, fit(streams, y), h)
    @test all(
        isapprox.(
            draws(both, @varname(admissions.y_t)), [reported; final];
            rtol = 0.01
        )
    )
    @test all(isapprox.(draws(both, @varname(tests.y_t)), 1.0e6; rtol = 0.01))

    # A triangle, given as counts by reference day and delay.
    triangle = IDModel(flat, ReportTriangle(PoissonError(), [0.2, 0.5, 0.3]))
    cells = round.(Int, 1.0e6 .* repeat([0.2 0.5 0.3], n))
    whole = forecast(rng, triangle, cells, fit(triangle, cells), h)
    y_t = first(whole[@varname(y_t)])
    @test size(y_t) == (n + h, 3)
    @test all(isapprox.(vec(sum(y_t; dims = 2)), 1.0e6; rtol = 0.01))
end

@testitem "forecast continues effects from the first observation" begin
    using ComposableTuringIDModels, Distributions, DynamicPPL, Random
    using ComposableTimeSeries: RandomWalk
    using Statistics: mean
    using Turing: Prior, sample
    using ComposableTuringIDModels: forecast

    # The seven days of a week have means of 1 to 7 million, and the delay adds
    # three days before the first observation.
    counting = TransformLatentModel(
        FixedIntercept(0.0), x -> float.(1:length(x))
    )
    week = Ascertainment(
        PoissonError(), broadcast_dayofweek(counting; link = identity),
        (x, y) -> x .* y, "DayofWeek"
    )
    model = IDModel(
        DirectInfections(;
            Z = broadcast_weekly(
                LatentSeries(
                    RandomWalk(); init = Normal(log(1.0e6), 1.0e-6),
                    ϵ_t = FixedIntercept(0.0)
                )
            ),
            initialisation = Normal(0, 1.0e-6)
        ),
        LatentDelay(week, [0.0, 0.0, 0.0, 1.0])
    )
    Random.seed!(2)
    n, h = 10, 6
    y = fill(10^6, n)
    fit = sample(
        Xoshiro(1), as_turing_model(model, y, n), Prior(), 5; progress = false
    )
    fc = forecast(model, y, fit, h)
    draws = reduce(hcat, vec(fc[@varname(y_t)]))
    @test vec(mean(draws; dims = 2)) ≈ 1.0e6 .* mod1.(1:(n + h), 7) rtol = 0.01

    # The fitted infections are kept where the weeks step.
    stepping = IDModel(
        DirectInfections(;
            Z = broadcast_weekly(LatentSeries(RandomWalk())),
            initialisation = Normal(3, 0.1)
        ),
        model.observation_model
    )
    chain = sample(
        Xoshiro(1), as_turing_model(stepping, y, n), Prior(), 5;
        progress = false
    )
    @test size(forecast(stepping, y, chain, h), 1) == 5
end
