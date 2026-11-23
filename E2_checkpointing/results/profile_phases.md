### E2_checkpointing: kernel time by phase and category (ms per step)


**attn**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.9 | 51.5 | 0 | 0 |
| attention | 0 | 3.14 | 10.5 | 0 | 0 |
| norm | 0 | 0.747 | 2.67 | 0 | 0 |
| softmax/loss | 0 | 0.995 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.73 | 3.59 | 80.5 | 0.00135 |
| reduction | 0 | 0 | 0.719 | 0 | 0 |
| copy/cast | 0 | 9.28 | 14.1 | 0 | 0.00109 |
| memcpy | 0.0021 | 0.00144 | 0 | 0 | 0.00122 |
| memset | 0 | 0 | 0.104 | 0 | 0 |
| other | 0 | 0.00273 | 0 | 0 | 0 |


**full**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.9 | 59.5 | 0 | 0 |
| attention | 0 | 3.14 | 10.5 | 0 | 0 |
| norm | 0 | 0.748 | 3.76 | 0 | 0 |
| softmax/loss | 0 | 0.988 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.73 | 4.52 | 80.5 | 0.00131 |
| reduction | 0 | 0 | 0.713 | 0 | 0 |
| copy/cast | 0 | 9.29 | 17.9 | 0 | 0.00109 |
| memcpy | 0.00206 | 0.00145 | 0 | 0 | 0.00123 |
| memset | 0 | 0 | 0.0973 | 0 | 0 |
| other | 0 | 0.00277 | 0 | 0 | 0 |


**none**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.9 | 46.9 | 0 | 0 |
| attention | 0 | 3.14 | 7.41 | 0 | 0 |
| norm | 0 | 0.804 | 2.65 | 0 | 0 |
| softmax/loss | 0 | 0.992 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.75 | 3.15 | 80.5 | 0.00132 |
| reduction | 0 | 0 | 0.703 | 0 | 0 |
| copy/cast | 0 | 9.43 | 10.6 | 0 | 0.00113 |
| memcpy | 0.00203 | 0.00143 | 0 | 0 | 0.00117 |
| memset | 0 | 0 | 0.105 | 0 | 0 |
| other | 0 | 0.00283 | 0 | 0 | 0 |

