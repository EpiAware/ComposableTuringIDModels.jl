|                                                                    | v0.1.2             | v0.1.1              | v0.1.0              | 4ff3698aa1f6fc... |
|:-------------------------------------------------------------------|:------------------:|:-------------------:|:-------------------:|:-----------------:|
| AD gradients/AR latent logjoint/ForwardDiff                        | 26.8 ± 20 μs       | 26.4 ± 20 μs        | 26.8 ± 20 μs        | 27.4 ± 21 μs      |
| AD gradients/AR latent logjoint/Mooncake reverse                   | 5.2 ± 0.29 μs      | 5.08 ± 0.3 μs       | 5.42 ± 0.3 μs       | 5.36 ± 0.31 μs    |
| AD gradients/AR latent logjoint/ReverseDiff (tape)                 | 0.0562 ± 0.0097 ms | 0.0618 ± 0.012 ms   | 0.0608 ± 0.011 ms   | 0.0549 ± 0.01 ms  |
| AD gradients/DirectInfections+Poisson posterior/Enzyme reverse     | 2.33 ± 0.27 μs     | 0.0757 ± 0.00066 ms | 0.0762 ± 0.00068 ms | 1.99 ± 0.24 μs    |
| AD gradients/DirectInfections+Poisson posterior/ForwardDiff        | 0.0353 ± 0.023 ms  | 0.245 ± 0.026 ms    | 0.229 ± 0.009 ms    | 16 ± 0.89 μs      |
| AD gradients/DirectInfections+Poisson posterior/Mooncake reverse   | 7.39 ± 0.38 μs     | 0.083 ± 0.00092 ms  | 0.0848 ± 0.0012 ms  | 7.3 ± 0.39 μs     |
| AD gradients/DirectInfections+Poisson posterior/ReverseDiff (tape) | 0.126 ± 0.03 ms    | 0.181 ± 0.03 ms     | 0.183 ± 0.03 ms     | 0.124 ± 0.029 ms  |
| Model evaluation/AR latent/forward                                 | 0.511 ± 0.21 μs    | 0.501 ± 0.19 μs     | 0.501 ± 0.2 μs      | 0.501 ± 0.18 μs   |
| Model evaluation/AR latent/rand                                    | 0.681 ± 0.24 μs    | 0.691 ± 0.26 μs     | 0.701 ± 0.28 μs     | 0.711 ± 0.26 μs   |
| Model evaluation/DirectInfections+Poisson/forward                  | 1.04 ± 0.23 μs     | 0.0559 ± 0.0015 ms  | 0.0548 ± 0.0013 ms  | 1.02 ± 0.23 μs    |
| Model evaluation/DirectInfections+Poisson/rand                     | 0.731 ± 0.27 μs    | 0.0549 ± 0.0012 ms  | 0.0541 ± 0.0012 ms  | 0.711 ± 0.25 μs   |
| Model evaluation/RandomWalk latent/forward                         | 0.401 ± 0.16 μs    | 0.42 ± 0.18 μs      | 0.411 ± 0.19 μs     | 0.4 ± 0.17 μs     |
| Model evaluation/RandomWalk latent/rand                            | 0.481 ± 0.21 μs    | 0.481 ± 0.21 μs     | 0.501 ± 0.24 μs     | 0.521 ± 0.23 μs   |
| Model evaluation/Renewal+NegativeBinomial/forward                  | 4.19 ± 0.43 μs     | 0.0603 ± 0.0035 ms  | 0.0592 ± 0.0036 ms  | 4.27 ± 0.46 μs    |
| Model evaluation/Renewal+NegativeBinomial/rand                     | 2.2 ± 0.47 μs      | 0.0576 ± 0.0014 ms  | 0.0567 ± 0.0015 ms  | 2.18 ± 0.43 μs    |
| Sampling/NUTS (DirectInfections+Poisson, 50 draws)                 | 0.114 ± 0.0079 s   | 0.797 ± 0.012 s     | 0.796 ± 0.016 s     | 0.116 ± 0.0053 s  |
| time_to_load                                                       | 4.67 ± 0.045 s     | 4.71 ± 0.081 s      | 4.67 ± 0.023 s      | 3.77 ± 0.065 s    |

|                                                                    | v0.1.2                    | v0.1.1                    | v0.1.0                    | 4ff3698aa1f6fc...         |
|:-------------------------------------------------------------------|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|
| AD gradients/AR latent logjoint/ForwardDiff                        | 0.059 k allocs: 0.0512 MB | 0.056 k allocs: 0.0508 MB | 0.056 k allocs: 0.0508 MB | 0.059 k allocs: 0.0512 MB |
| AD gradients/AR latent logjoint/Mooncake reverse                   | 0.043 k allocs: 4.64 kB   | 0.036 k allocs: 4.42 kB   | 0.036 k allocs: 4.42 kB   | 0.043 k allocs: 4.64 kB   |
| AD gradients/AR latent logjoint/ReverseDiff (tape)                 | 0.73 k allocs: 30.4 kB    | 0.764 k allocs: 0.0315 MB | 0.764 k allocs: 0.0315 MB | 0.73 k allocs: 30.4 kB    |
| AD gradients/DirectInfections+Poisson posterior/Enzyme reverse     | 0.036 k allocs: 4.41 kB   | 0.244 k allocs: 12.4 kB   | 0.244 k allocs: 12.4 kB   | 0.037 k allocs: 4.44 kB   |
| AD gradients/DirectInfections+Poisson posterior/ForwardDiff        | 0.068 k allocs: 0.0591 MB | 0.68 k allocs: 0.0835 MB  | 0.68 k allocs: 0.0835 MB  | 0.068 k allocs: 0.0591 MB |
| AD gradients/DirectInfections+Poisson posterior/Mooncake reverse   | 0.038 k allocs: 4.83 kB   | 0.346 k allocs: 15.9 kB   | 0.346 k allocs: 15.9 kB   | 0.038 k allocs: 4.83 kB   |
| AD gradients/DirectInfections+Poisson posterior/ReverseDiff (tape) | 1.68 k allocs: 0.0637 MB  | 1.58 k allocs: 0.062 MB   | 1.58 k allocs: 0.062 MB   | 1.68 k allocs: 0.0637 MB  |
| Model evaluation/AR latent/forward                                 | 21  allocs: 2.44 kB       | 20  allocs: 2.41 kB       | 20  allocs: 2.41 kB       | 21  allocs: 2.44 kB       |
| Model evaluation/AR latent/rand                                    | 23  allocs: 2.86 kB       | 22  allocs: 2.83 kB       | 22  allocs: 2.83 kB       | 23  allocs: 2.86 kB       |
| Model evaluation/DirectInfections+Poisson/forward                  | 23  allocs: 2.52 kB       | 0.35 k allocs: 15.8 kB    | 0.35 k allocs: 15.8 kB    | 23  allocs: 2.52 kB       |
| Model evaluation/DirectInfections+Poisson/rand                     | 20  allocs: 2.67 kB       | 0.349 k allocs: 15.1 kB   | 0.349 k allocs: 15.1 kB   | 20  allocs: 2.67 kB       |
| Model evaluation/RandomWalk latent/forward                         | 17  allocs: 1.86 kB       | 16  allocs: 1.83 kB       | 16  allocs: 1.83 kB       | 17  allocs: 1.86 kB       |
| Model evaluation/RandomWalk latent/rand                            | 16  allocs: 2.08 kB       | 15  allocs: 2.05 kB       | 15  allocs: 2.05 kB       | 16  allocs: 2.08 kB       |
| Model evaluation/Renewal+NegativeBinomial/forward                  | 0.153 k allocs: 8.28 kB   | 0.57 k allocs: 23.7 kB    | 0.57 k allocs: 23.7 kB    | 0.153 k allocs: 8.28 kB   |
| Model evaluation/Renewal+NegativeBinomial/rand                     | 0.148 k allocs: 8.38 kB   | 0.567 k allocs: 23 kB     | 0.567 k allocs: 23 kB     | 0.148 k allocs: 8.38 kB   |
| Sampling/NUTS (DirectInfections+Poisson, 50 draws)                 | 0.369 M allocs: 0.252 GB  | 2.88 M allocs: 0.354 GB   | 2.88 M allocs: 0.354 GB   | 0.369 M allocs: 0.252 GB  |
| time_to_load                                                       | 0.2 k allocs: 11.8 kB     | 0.2 k allocs: 11.8 kB     | 0.2 k allocs: 11.8 kB     | 0.2 k allocs: 11.8 kB     |

