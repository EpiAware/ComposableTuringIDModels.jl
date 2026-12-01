|                                                                    | v0.1.2            | v0.1.1             | v0.1.0             | c72a96c7524b01... |
|:-------------------------------------------------------------------|:-----------------:|:------------------:|:------------------:|:-----------------:|
| AD gradients/AR latent logjoint/ForwardDiff                        | 18.2 ± 14 μs      | 13.1 ± 3 μs        | 13.7 ± 9.4 μs      | 13.4 ± 4.5 μs     |
| AD gradients/AR latent logjoint/Mooncake reverse                   | 7.05 ± 1.3 μs     | 6.33 ± 0.97 μs     | 6.35 ± 0.95 μs     | 6.92 ± 1.5 μs     |
| AD gradients/AR latent logjoint/ReverseDiff (tape)                 | 0.0416 ± 0.006 ms | 0.045 ± 0.0074 ms  | 0.0441 ± 0.0074 ms | 0.041 ± 0.0059 ms |
| AD gradients/DirectInfections+Poisson posterior/Enzyme reverse     | 3.21 ± 0.32 μs    | 0.0774 ± 0.0016 ms | 0.0782 ± 0.0016 ms | 3.33 ± 0.35 μs    |
| AD gradients/DirectInfections+Poisson posterior/ForwardDiff        | 21.2 ± 3.4 μs     | 0.246 ± 0.012 ms   | 0.246 ± 0.011 ms   | 21.7 ± 3.4 μs     |
| AD gradients/DirectInfections+Poisson posterior/Mooncake reverse   | 7.75 ± 1.1 μs     | 0.0854 ± 0.0026 ms | 0.0856 ± 0.0014 ms | 8.1 ± 1.5 μs      |
| AD gradients/DirectInfections+Poisson posterior/ReverseDiff (tape) | 0.105 ± 0.015 ms  | 0.162 ± 0.018 ms   | 0.162 ± 0.018 ms   | 0.104 ± 0.015 ms  |
| Model evaluation/AR latent/forward                                 | 1.19 ± 0.7 μs     | 1.19 ± 0.69 μs     | 1.18 ± 0.68 μs     | 1.19 ± 0.7 μs     |
| Model evaluation/AR latent/rand                                    | 1.39 ± 0.83 μs    | 0.765 ± 0.81 μs    | 0.744 ± 0.79 μs    | 1.37 ± 0.8 μs     |
| Model evaluation/DirectInfections+Poisson/forward                  | 1.7 ± 0.15 μs     | 0.0766 ± 0.0023 ms | 0.0769 ± 0.0016 ms | 1.74 ± 0.16 μs    |
| Model evaluation/DirectInfections+Poisson/rand                     | 1.42 ± 0.83 μs    | 0.0755 ± 0.0017 ms | 0.0759 ± 0.0014 ms | 1.4 ± 0.83 μs     |
| Model evaluation/RandomWalk latent/forward                         | 0.924 ± 0.52 μs   | 0.924 ± 0.53 μs    | 0.918 ± 0.54 μs    | 0.93 ± 0.51 μs    |
| Model evaluation/RandomWalk latent/rand                            | 1.08 ± 0.64 μs    | 1.08 ± 0.66 μs     | 1.07 ± 0.64 μs     | 1.08 ± 0.65 μs    |
| Model evaluation/Renewal+NegativeBinomial/forward                  | 6.48 ± 1.6 μs     | 0.0816 ± 0.0037 ms | 0.0807 ± 0.002 ms  | 6.45 ± 1.6 μs     |
| Model evaluation/Renewal+NegativeBinomial/rand                     | 4.17 ± 2.1 μs     | 0.0786 ± 0.0023 ms | 0.0783 ± 0.0015 ms | 4.15 ± 2.1 μs     |
| Sampling/NUTS (DirectInfections+Poisson, 50 draws)                 | 0.145 ± 0.01 s    | 1.08 ± 0.059 s     | 1.07 ± 0.016 s     | 0.14 ± 0.0065 s   |
| time_to_load                                                       | 5.17 ± 0.085 s    | 5.16 ± 0.026 s     | 5.12 ± 0.095 s     | 4.21 ± 0.012 s    |

|                                                                    | v0.1.2                    | v0.1.1                    | v0.1.0                    | c72a96c7524b01...         |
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
| time_to_load                                                       | 0.204 k allocs: 11.9 kB   | 0.2 k allocs: 11.8 kB     | 0.2 k allocs: 11.8 kB     | 0.2 k allocs: 11.8 kB     |

