### E0_baseline: kernel time by phase and category (ms per step)


**profile_410m**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 33.1 | 54.1 | 0 | 0 |
| attention | 0 | 14.3 | 38.5 | 0 | 0 |
| norm | 0 | 0.692 | 1.44 | 0 | 0 |
| softmax/loss | 0 | 0.976 | 1.71 | 0 | 0 |
| elementwise | 0 | 2.13 | 3.73 | 32.3 | 0.00131 |
| reduction | 0 | 0 | 1.1 | 0 | 0 |
| copy/cast | 0 | 1.7 | 3.61 | 0 | 0.00111 |
| memcpy | 0.00235 | 0.00146 | 0 | 0 | 0.00096 |
| memset | 0 | 0.0447 | 0.236 | 0 | 0 |
| other | 0 | 0.00278 | 0 | 0 | 0 |

