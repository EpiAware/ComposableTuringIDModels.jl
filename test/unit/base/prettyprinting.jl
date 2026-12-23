# How a component prints: a tree of names and roles, without its type
# parameters, or one name inside other output.

@testitem "a component shows the tree of its parts" setup = [Common] begin
    counts = PoissonError()
    delayed(model) = LatentDelay(model, [0.5, 0.3, 0.2])
    scaled = Ascertainment(counts, FixedIntercept(0.1))
    for (model, tree) in (
            (
                IDModel(renewal(), NegativeBinomialError()),
                """
                IDModel
                ├─ infection: Renewal
                │  └─ rt: LatentSeries(RandomWalk)
                """,
            ),
            (
                IDModel(renewal(), NegativeBinomialError()),
                "\n└─ observation: NegativeBinomialError",
            ),
            # The models of a vector are numbered.
            (
                ConcatLatentModels([Intercept(Normal(2, 0.2)), walk()]),
                """
                ConcatLatentModels
                ├─ models[1]: PrefixLatentModel
                │  └─ model: Intercept
                """,
            ),
            (
                ConcatLatentModels([Intercept(Normal(2, 0.2)), walk()]),
                "└─ models[2]: PrefixLatentModel",
            ),
            (scaled, "Ascertainment\n├─ model: PoissonError"),
            (scaled, "└─ latent: PrefixLatentModel"),
            # The streams of a split are labelled with their names, at any
            # depth.
            (
                delayed(
                    SplitObservations(
                        (cases = counts, deaths = delayed(counts))
                    )
                ),
                """
                LatentDelay
                └─ model: SplitObservations
                   ├─ cases: PoissonError
                   └─ deaths: LatentDelay
                      └─ model: PoissonError
                """,
            ),
            (
                SplitObservations(counts),
                "SplitObservations\n└─ template: PoissonError",
            ),
        )
        out = repr(MIME"text/plain"(), model)
        @test contains(out * "\n", tree)
        @test !contains(out, "{")
    end
    @test repr(IDModel(direct(), counts)) == "IDModel"
    @test repr(walk()) == "LatentSeries"
end
