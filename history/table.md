|                                                                    | v0.1.2             | v0.1.1              | v0.1.0              | be27610154183a... |
|:-------------------------------------------------------------------|:------------------:|:-------------------:|:-------------------:|:-----------------:|
| AD gradients/AR latent logjoint/ForwardDiff                        | 12.6 ± 1.4 μs      | 12.5 ± 2.9 μs       | 12.5 ± 15 μs        | 12.6 ± 1.2 μs     |
| AD gradients/AR latent logjoint/Mooncake reverse                   | 6.05 ± 0.84 μs     | 6.2 ± 0.52 μs       | 6 ± 0.86 μs         | 6.03 ± 0.85 μs    |
| AD gradients/AR latent logjoint/ReverseDiff (tape)                 | 0.0347 ± 0.0066 ms | 0.037 ± 0.0081 ms   | 0.0381 ± 0.0081 ms  | 0.0348 ± 0.007 ms |
| AD gradients/DirectInfections+Poisson posterior/Enzyme reverse     | 3.32 ± 0.32 μs     | 0.0565 ± 0.00067 ms | 0.0562 ± 0.00073 ms | 3.51 ± 0.31 μs    |
| AD gradients/DirectInfections+Poisson posterior/ForwardDiff        | 17 ± 1.4 μs        | 0.174 ± 0.0092 ms   | 0.176 ± 0.011 ms    | 17.1 ± 1.2 μs     |
| AD gradients/DirectInfections+Poisson posterior/Mooncake reverse   | 7.52 ± 0.6 μs      | 0.0623 ± 0.00095 ms | 0.0624 ± 0.0012 ms  | 7.44 ± 0.67 μs    |
| AD gradients/DirectInfections+Poisson posterior/ReverseDiff (tape) | 0.092 ± 0.018 ms   | 0.131 ± 0.021 ms    | 0.131 ± 0.019 ms    | 0.0922 ± 0.018 ms |
| Model evaluation/AR latent/forward                                 | 0.566 ± 0.87 μs    | 0.567 ± 0.87 μs     | 0.562 ± 0.85 μs     | 0.544 ± 0.87 μs   |
| Model evaluation/AR latent/rand                                    | 0.717 ± 0.99 μs    | 0.648 ± 0.98 μs     | 0.655 ± 0.97 μs     | 0.662 ± 1 μs      |
| Model evaluation/DirectInfections+Poisson/forward                  | 1.84 ± 0.14 μs     | 0.0551 ± 0.0012 ms  | 0.0546 ± 0.00081 ms | 1.85 ± 0.13 μs    |
| Model evaluation/DirectInfections+Poisson/rand                     | 0.713 ± 1 μs       | 0.0546 ± 0.0011 ms  | 0.0541 ± 0.00087 ms | 0.74 ± 1.1 μs     |
| Model evaluation/RandomWalk latent/forward                         | 1.01 ± 0.66 μs     | 1 ± 0.67 μs         | 0.987 ± 0.66 μs     | 0.995 ± 0.67 μs   |
| Model evaluation/RandomWalk latent/rand                            | 1.11 ± 0.8 μs      | 1.11 ± 0.78 μs      | 1.12 ± 0.79 μs      | 1.11 ± 0.79 μs    |
| Model evaluation/Renewal+NegativeBinomial/forward                  | 6.35 ± 1.6 μs      | 0.0594 ± 0.0022 ms  | 0.0592 ± 0.0014 ms  | 6.35 ± 2.1 μs     |
| Model evaluation/Renewal+NegativeBinomial/rand                     | 3.58 ± 2.4 μs      | 0.0572 ± 0.0015 ms  | 0.0572 ± 0.0013 ms  | 3.64 ± 2.4 μs     |
| Sampling/NUTS (DirectInfections+Poisson, 50 draws)                 | 0.104 ± 0.0012 s   | 0.804 ± 0.028 s     | 0.81 ± 0.038 s      | 0.105 ± 0.0051 s  |
| time_to_load                                                       | 3.79 ± 0.011 s     | 3.77 ± 0.013 s      | 3.76 ± 0.0021 s     | 3.04 ± 0.013 s    |

|                                                                    | v0.1.2                    | v0.1.1                    | v0.1.0                    | be27610154183a...         |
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

