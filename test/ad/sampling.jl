# PACKAGE-OWNED — not part of the scaffold template.
#
# Per-backend NUTS sampling smoke tests, the sampling half of the qualification
# the AD backend comparison page describes.
#
# The models, the sampler budget and the broken and skip bookkeeping all come
# from the `ADFixtures` registry the gradient items use.

@testsnippet SamplingSmoke begin
    using Test
    using ADFixtures

    const CHILD = joinpath(@__DIR__, "sampling_child.jl")

    # Seven per-backend jobs share one CI time limit, so a hung sampler is
    # failed rather than left to spend the budget. The cap is per scenario, not
    # per child, so a slow first-use compile cannot leave a healthy second
    # scenario with no time. It starts once the child reports its packages
    # loaded, and the first scenario on a backend still pays that backend's
    # rule compilation, which for Mooncake runs to several minutes.
    const SCENARIO_TIMEOUT = 1800
    const POLL_INTERVAL = 5

    const SKIPPED = "skipped by the registry"
    const _SMOKE_PREFIX = ADFixtures.SMOKE_MARKER * "\t"

    # Run the child over `names`, returning its output and how it exited. The
    # output goes to a file rather than a pipe so it survives a process that
    # dies mid-write.
    #
    # `julia_cmd` carries the parent's `--code-coverage` flag into the child.
    # The child's coverage is never collected, and under coverage Mooncake's
    # `MCMCSerial` scenario spends the whole cap in type inference of
    # `sample`, so coverage is switched back off; a later flag wins.
    function run_child(backend_name, names)
        cmd = `$(Base.julia_cmd()) --project=$(@__DIR__) --threads=2
            --startup-file=no --code-coverage=none
            $CHILD $backend_name $names`
        path, io = mktemp()
        proc = run(pipeline(cmd; stdout = io, stderr = io), wait = false)
        # A flushed line restarts the clock, so the cap applies to the
        # scenario currently running. The child's loaded marker is one such
        # line, so package loading is not charged to the first scenario.
        deadline = Ref(time() + SCENARIO_TIMEOUT)
        reported = Ref(0)
        timed_out = Ref(false)
        timer = Timer(POLL_INTERVAL; interval = POLL_INTERVAL) do _
            done = length(child_results(read(path, String)))
            if done > reported[]
                reported[] = done
                deadline[] = time() + SCENARIO_TIMEOUT
            end
            if time() > deadline[] && process_running(proc)
                timed_out[] = true
                kill(proc, Base.SIGKILL)
            end
        end
        try
            wait(proc)
        finally
            close(timer)
            close(io)
        end
        # The cap and an out-of-memory kill both arrive as SIGKILL, so name the
        # one we sent.
        how = if timed_out[]
            "timed out after " * string(SCENARIO_TIMEOUT) * "s"
        elseif proc.termsignal != 0
            "killed by signal " * string(proc.termsignal)
        else
            "exit code " * string(proc.exitcode)
        end
        out = read(path, String)
        rm(path; force = true)
        return out, how
    end

    # Pull the child's result lines out of its combined output. The loaded
    # marker comes back as a result too, keyed by a name no scenario has, and
    # is dropped where the statuses are read.
    function child_results(out)
        results = Dict{String, String}()
        for line in eachline(IOBuffer(out))
            startswith(line, _SMOKE_PREFIX) || continue
            # The last line can be cut short when the child is killed
            # mid-write, so it is dropped rather than destructured.
            parts = split(line, '\t'; limit = 3)
            length(parts) == 3 || continue
            results[parts[2]] = parts[3]
        end
        return results
    end

    # Sample every non-skipped scenario for `backend_name`, one status per name.
    # A child that dies takes the first scenario it had not reported with it, so
    # that one is recorded as crashed and the rest retried in a fresh child.
    function smoke_statuses(backend_name, all_names, skip)
        statuses = Dict{String, String}(
            n => SKIPPED for n in all_names if n in skip
        )
        pending = filter(n -> !(n in skip), all_names)
        while !isempty(pending)
            out, how = run_child(backend_name, pending)
            for (name, status) in child_results(out)
                name in pending && (statuses[name] = status)
            end
            remaining = filter(n -> !haskey(statuses, n), pending)
            isempty(remaining) && break
            statuses[first(remaining)] =
                "CRASH child process died (" * how * ")"
            pending = remaining[2:end]
        end
        return statuses
    end

    # The sampling scenarios whose own name, or whose model's gradient
    # scenario name, is in `listed`. A backend that cannot differentiate a
    # model cannot sample it either, so a gradient entry carries over, while a
    # sampling entry names one ensemble strategy alone.
    function listed_names(scenarios, listed)
        return Set(
            s.name for s in scenarios
                if s.name in listed || s.model_name in listed
        )
    end

    # Drive the sampling smoke scenarios for one backend. A listed-broken
    # scenario records `@test_broken` only when it fails, so over-listing is
    # safe. The harness's `check_broken` is not reused here because it computes
    # a gradient itself; there is no form of it that takes a result. The
    # assertion compares the status string so a failure prints the sampler
    # error or the signal that killed the child.
    function test_sampling_smoke(backend_name)
        scenarios = ADFixtures.sampling_scenarios()
        skip = listed_names(
            scenarios,
            get(
                ADFixtures.backend_skip_scenarios(), backend_name,
                Set{String}()
            )
        )
        broken = listed_names(
            scenarios,
            union(
                Set(ADFixtures.broken_scenario_names()),
                get(
                    ADFixtures.backend_broken_scenarios(), backend_name,
                    Set{String}()
                )
            )
        )
        all_names = [s.name for s in scenarios]
        statuses = smoke_statuses(backend_name, all_names, skip)
        for name in all_names
            status = statuses[name]
            @testset "$name" begin
                if name in skip
                    @test_skip status == "PASS"
                elseif name in broken && status != "PASS"
                    @test_broken status == "PASS"
                else
                    @test status == "PASS"
                end
            end
        end
        return nothing
    end
end

@testitem "ForwardDiff sampling smoke" tags = [:ad, :smoke, :forwarddiff] setup = [SamplingSmoke] begin
    test_sampling_smoke("ForwardDiff")
end

@testitem "ReverseDiff compiled sampling smoke" tags = [:ad, :smoke, :reversediff_compiled] setup = [SamplingSmoke] begin
    test_sampling_smoke("ReverseDiff (compiled)")
end

@testitem "ReverseDiff sampling smoke" tags = [:ad, :smoke, :reversediff] setup = [SamplingSmoke] begin
    test_sampling_smoke("ReverseDiff (tape)")
end

@testitem "Enzyme reverse sampling smoke" tags = [:ad, :smoke, :enzyme, :enzyme_reverse] setup = [SamplingSmoke] begin
    test_sampling_smoke("Enzyme reverse (runtime activity)")
end

@testitem "Enzyme forward sampling smoke" tags = [:ad, :smoke, :enzyme, :enzyme_forward] setup = [SamplingSmoke] begin
    test_sampling_smoke("Enzyme forward (runtime activity)")
end

@testitem "Mooncake reverse sampling smoke" tags = [:ad, :smoke, :mooncake, :mooncake_reverse] setup = [SamplingSmoke] begin
    test_sampling_smoke("Mooncake reverse")
end

@testitem "Mooncake forward sampling smoke" tags = [:ad, :smoke, :mooncake, :mooncake_forward] setup = [SamplingSmoke] begin
    test_sampling_smoke("Mooncake forward")
end
