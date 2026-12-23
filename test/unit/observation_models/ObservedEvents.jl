@testsnippet Records begin
    using CensoredDistributions: double_interval_censored
    using ComposedDistributions, DistributionsInference, LoweredDistributions
    using ComposedDistributions: reconstruct

    positive(s) = truncated(Normal(0, s); lower = 0)
    report_delay = sequential(
        :onset_report => uncertain(
            LogNormal(1.0, 0.5); mu = Normal(1, 1), sigma = positive(1)
        )
    )
    score(events, table) =
        as_turing_model(events, (records = table,), missing)
end

@testitem "records of one delay score as a censored delay does" setup = [Common, Records] begin
    onset = [0, 2, 2, 5, 5, 9]
    delay = [3, 1, 1, 4, 0, 2]
    cut_off = [12, 12, 12, 11, 12, 12]
    table = (; onset, report = onset .+ delay, cut_off)
    model = score(
        ObservedEvents(truncated(report_delay; on = :report)), table
    )
    drawn = rand(Xoshiro(1), model)
    @test variables(model) ==
        ["events.onset_report.mu", "events.onset_report.sigma"]
    law = LogNormal(values(drawn)...)
    primary = Uniform(0, 1)
    @test loglikelihood(model, drawn) ≈ sum(eachindex(onset)) do i
        upper = cut_off[i] + 1 - onset[i]
        logpdf(
            double_interval_censored(law, primary; upper, interval = 1),
            delay[i]
        )
    end

    # A case followed from its onset may not be reported yet.
    waiting = (;
        onset = [table.onset; 8], report = [table.report; missing],
        cut_off = [cut_off; 12],
    )
    followed = score(ObservedEvents(report_delay), waiting)
    reported = double_interval_censored(
        law, primary; upper = nothing, interval = 1
    )
    @test loglikelihood(followed, drawn) ≈
        sum(d -> logpdf(reported, d), delay) +
        log(1 - cdf(reported, 4))
end

@testitem "records are scored once for each that differs" setup = [Common, Records] begin
    events = ObservedEvents(truncated(report_delay; on = :report))
    rows = (onset = [0, 0, 0, 4], report = [3, 3, 3, 5], cut_off = fill(9, 4))
    model = score(events, rows)
    drawn = rand(Xoshiro(1), model)
    at(table) = loglikelihood(score(events, table), drawn)
    counted = (onset = [0, 4], report = [3, 5], cut_off = [9, 9], n = [3, 1])
    @test at(counted) ≈ at(rows)
    # Only the days between events matter, and not the day counted from.
    moved = map(days -> days .+ 100, rows)
    @test at(moved) == at(rows)
end

@testitem "records of an event tree are scored whole" setup = [Common, Records] begin
    tree = sequential(
        :onset_admit => uncertain(LogNormal(1.0, 0.5); mu = Normal(1, 1)),
        :admit_out => resolve(
            :death => (LogNormal(2.0, 0.5), 0.3),
            :discharge => LogNormal(1.5, 0.4)
        )
    )
    table = (
        onset = [0, 1, 3, 6], admit = [2, 5, missing, missing],
        death = [9, missing, missing, missing],
        discharge = [missing, 11, 10, missing], cut_off = fill(12, 4),
    )
    model = score(ObservedEvents(tree), table)
    drawn = rand(Xoshiro(1), model)
    law = reconstruct(tree, collect(values(drawn)))
    @test loglikelihood(model, drawn) ≈ sum(1:4) do i
        since(day) = day === missing ? missing : float(day - table.onset[i])
        logpdf(
            law, (
                onset = 0.0, admit = since(table.admit[i]),
                death = since(table.death[i]),
                discharge = since(table.discharge[i]),
                interval = 1.0, obs_time = 13.0 - table.onset[i],
            )
        )
    end
end

@testitem "records that cannot be scored are refused" setup = [Common, Records] begin
    events = ObservedEvents(report_delay)
    table = (onset = [0, 1], report = [3, 2], cut_off = [5, 5])
    @test_throws "cut_off" score(events, table[(:onset, :report)])
    @test_throws "first event" score(events, (; table..., onset = [0, missing]))
    @test_throws "row 2" score(events, (; table..., report = [3, 9]))
    # A list of reported cases cannot hold one that is not reported.
    reported = ObservedEvents(truncated(report_delay; on = :report))
    drawn = rand(Xoshiro(1), score(reported, table))
    unreported = score(reported, (; table..., report = [3, missing]))
    @test_throws "must have observed :report" loglikelihood(unreported, drawn)
    @test_throws "ComposedDistributions" as_turing_model(
        ObservedEvents(LogNormal()),
        (records = table,), missing
    )
end

@testitem "counts and records share one drawn tree" setup = [Common, Records] begin
    # The delay stops at `max_delay`, so nothing is left out of its kernel.
    tree = sequential(
        :onset_report => uncertain(
            truncated(LogNormal(1.0, 0.5); upper = 14.0);
            mu = Normal(1, 1), sigma = positive(1)
        )
    )
    onsets = collect(range(5.0, 60.0; length = 40))
    report = rand(Xoshiro(3), Poisson(20), 26)
    table = (onset = [0, 2, 2, 5], report = [3, 3, 3, 9], cut_off = fill(12, 4))
    listed = truncated(tree; on = :report)
    events = ObservedEvents(
        listed, (report = NegativeBinomialError(),); max_delay = 14
    )
    @test observation_lead_in(events) == 14
    both = as_turing_model(events, (; report, records = table), onsets)
    drawn = rand(Xoshiro(1), both)
    @test variables(both) == [
        "events.onset_report.mu", "events.onset_report.sigma",
        "report.cluster_factor",
    ]
    mu, sigma, cluster_factor = values(drawn)
    delay = truncated(LogNormal(mu, sigma); upper = 14.0)
    counted = as_turing_model(
        LatentDelay(NegativeBinomialError(), delay; max_delay = 14),
        report, onsets
    )
    @test loglikelihood(both, drawn) ≈
        loglikelihood(counted, (; cluster_factor)) +
        loglikelihood(score(ObservedEvents(listed), table), drawn)

    # In a whole model the infections start `max_delay` days early, and the
    # position of the records makes no difference.
    model = IDModel(
        DirectInfections(;
            Z = LatentSeries(RandomWalk()), initialisation = Normal(3, 0.2)
        ), events
    )
    whole = as_turing_model(model, (; report, records = table), 26)
    @test length(whole().I_t) == 40
    drawn = rand(Xoshiro(1), whole)
    moved = as_turing_model(model, (; records = table, report))
    @test loglikelihood(moved, drawn) == loglikelihood(whole, drawn)
    @test data_fits(model, (; report, records = table), 26)
end

@testitem "counts of an event tree split by outcome" setup = [Common, Records] begin
    delay(mean) = truncated(LogNormal(log(mean), 0.5); upper = 10.0)
    tree = sequential(
        :onset_admit => delay(3),
        :admit_out => resolve(
            :death => (delay(5), 0.3), :discharge => delay(2)
        )
    )
    onsets = collect(range(5.0, 60.0; length = 40))
    simulated = as_turing_model(
        ObservedEvents(
            tree, map(_ -> PoissonError(), (onset = 1, admit = 1, death = 1));
            max_delay = 20
        ), missing, onsets
    )()
    (; onset, admit, death) = simulated.expected
    @test onset == onsets[21:end]
    pmf(d) = C.CR.delay_masses(d, 11)
    @test admit ≈ [
        sum(pmf(delay(3)) .* onsets[t .- (0:10)]) for t in 21:40
    ]
    first_step, second_step = pmf(delay(3)), pmf(delay(5))
    by_death = zeros(21)
    for i in 1:11, j in 1:11
        by_death[i + j - 1] += 0.3 * first_step[i] * second_step[j]
    end
    @test death ≈ [sum(by_death .* onsets[t .- (0:20)]) for t in 21:40]
end

@testitem "counts that cannot be read are refused" setup = [Common, Records] begin
    counts = (report = PoissonError(),)
    @test_throws UndefKeywordError ObservedEvents(report_delay, counts)
    @test_throws "negative" ObservedEvents(
        report_delay, counts; max_delay = -1
    )
    @test_throws "records" ObservedEvents(
        report_delay, (records = PoissonError(),); max_delay = 5
    )
    unknown = ObservedEvents(
        report_delay, (death = PoissonError(),); max_delay = 20
    )
    @test_throws "death" as_turing_model(unknown, missing, fill(10.0, 30))

    # A `max_delay` that leaves out much of the delay is refused, unless that is
    # asked for.
    short(; kwargs...) = as_turing_model(
        ObservedEvents(report_delay, counts; max_delay = 5, kwargs...),
        missing, fill(10.0, 20)
    )
    @test_throws "leaves out" short()
    @test length(short(; cutoff = nothing)().y_t.report) == 15
    # A drawn delay is not checked, because a sampler tries very long ones.
    counted = as_turing_model(
        ObservedEvents(report_delay, counts; max_delay = 20),
        (report = fill(1, 10),), fill(10.0, 30)
    )
    wide = fix(
        counted, @varname(events.onset_report.mu) => 4.0,
        @varname(events.onset_report.sigma) => 2.0
    )
    @test isfinite(log_joint(wide))
end

@testitem "counts are not left out when no tree is drawn" setup = [Common, Records] begin
    extension = Base.get_extension(
        C, :ComposableTuringIDModelsComposedDistributionsExt
    )
    @model function no_tree(score)
        @addlogprob! score
        return nothing
    end
    events = ObservedEvents(
        report_delay, (report = PoissonError(),);
        max_delay = 5, cutoff = nothing
    )
    counted(score) = as_turing_model(
        events, extension._EventData(no_tree(score), (report = fill(9, 15),)),
        fill(10.0, 20)
    )
    @test loglikelihood(counted(-Inf), (;)) == -Inf
    @test_throws "no tree was returned" loglikelihood(counted(-1.0), (;))
end
