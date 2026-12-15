# With no `D`, a distribution with finite support sets the horizon from that
# bound rather than from a quantile, which would give a shorter PMF than the
# caller's own truncation implies.
# The bound rounds up to a multiple of `Δd` because every consumer treats the
# PMF as covering `[0, D)` in whole `Δd`-wide bins.
# Rounding down would drop the support between the rounded point and the true
# bound, while rounding up only widens the last bin into a region with no mass.
function _discretised_pmf(
        dist::Distribution; Δd = 1.0, D = nothing, upper = 0.99
    )
    minimum(dist) >= 0.0 || throw(
        ArgumentError("Distribution must be non-negative.")
    )
    Δd > 0.0 || throw(ArgumentError("Δd must be positive."))
    if isnothing(D)
        D = isfinite(maximum(dist)) ? ceil(maximum(dist) / Δd) * Δd :
            round(Int64, invlogcdf(dist, log(upper)) / Δd) * Δd
    end
    D >= Δd || throw(ArgumentError("D can't be shorter than Δd."))
    masses = CR.delay_masses(dist, round(Int, D / Δd); width = Δd)
    return masses ./ sum(masses)
end
