@testsnippet Records begin
    using CensoredDistributions: double_interval_censored
    using ComposedDistributions, DistributionsInference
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
        ObservedEvents(report_delay; records = :truncated => :report), table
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
    followed = score(ObservedEvents(report_delay; records = :followed), waiting)
    reported(upper) = double_interval_censored(law, primary; upper, interval = 1)
    @test loglikelihood(followed, drawn) ≈
        sum(d -> logpdf(reported(nothing), d), delay) +
        log(1 - cdf(reported(nothing), 4))
end

@testitem "records are scored once for each that differs" setup = [Common, Records] begin
    events = ObservedEvents(report_delay; records = :truncated => :report)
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
    model = score(ObservedEvents(tree; records = :followed), table)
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
    for wrong in (:both, :truncated, :followed => :report)
        @test_throws [":followed", ":truncated"] ObservedEvents(
            report_delay; records = wrong
        )
    end
    @test_throws UndefKeywordError ObservedEvents(report_delay)
    events = ObservedEvents(report_delay; records = :followed)
    table = (onset = [0, 1], report = [3, 2], cut_off = [5, 5])
    @test_throws "cut_off" score(events, table[(:onset, :report)])
    @test_throws "first event" score(events, (; table..., onset = [0, missing]))
    @test_throws "row 2" score(events, (; table..., report = [3, 9]))
    @test_throws "ComposedDistributions" as_turing_model(
        ObservedEvents(LogNormal(); records = :followed),
        (records = table,), missing
    )
end
