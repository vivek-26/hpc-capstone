### E3_grad_accumulation: kernel time by phase and category (ms per step)


**mb1**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 134 | 364 | 0 | 0 |
| attention | 0 | 19.2 | 64.2 | 0 | 0 |
| norm | 0 | 4.56 | 22.1 | 0 | 0 |
| softmax/loss | 0 | 5.96 | 10.3 | 0 | 0 |
| elementwise | 0 | 10.5 | 88.6 | 80.5 | 0.00934 |
| reduction | 0 | 0 | 4.24 | 0 | 0 |
| copy/cast | 0 | 55.9 | 109 | 0 | 0.00114 |
| memcpy | 0.0243 | 0.00858 | 0 | 0 | 0.00117 |
| memset | 0 | 0 | 0.61 | 0 | 0 |
| other | 0 | 0.017 | 0 | 0 | 0 |


**mb6**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 131 | 362 | 0 | 0 |
| attention | 0 | 12.8 | 55.5 | 0 | 0 |
| norm | 0 | 7.1 | 26.6 | 0 | 0 |
| softmax/loss | 0 | 5.93 | 10.3 | 0 | 0 |
| elementwise | 0 | 11.1 | 32.7 | 80.5 | 0.00144 |
| reduction | 0 | 0 | 8.42 | 0 | 0 |
| copy/cast | 0 | 35 | 76.7 | 0 | 0.00116 |
| memcpy | 0.0121 | 0 | 0 | 0 | 0.00135 |
| memset | 0 | 0 | 0.171 | 0 | 0 |
| other | 0 | 0.00561 | 0.428 | 0 | 0 |

