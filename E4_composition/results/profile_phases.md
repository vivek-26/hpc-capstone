### E4_composition: kernel time by phase and category (ms per step)


**amp_ckpt_8bit**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.9 | 60 | 0 | 0 |
| attention | 0 | 3.12 | 10.5 | 0 | 0 |
| norm | 0 | 0.75 | 3.74 | 0 | 0 |
| softmax/loss | 0 | 0.985 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.68 | 4.52 | 0 | 0.00133 |
| reduction | 0 | 0 | 0.702 | 0 | 0 |
| copy/cast | 0 | 9.29 | 17.8 | 0 | 0.00113 |
| optimizer | 0 | 0 | 0 | 22.9 | 0 |
| memcpy | 0.00192 | 0.00141 | 0 | 0 | 0.00128 |
| memset | 0 | 0 | 0.108 | 0 | 0 |
| other | 0 | 0.00277 | 0 | 0 | 0 |


**amp_ckpt_fused**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.8 | 60.1 | 0 | 0 |
| attention | 0 | 3.12 | 10.5 | 0 | 0 |
| norm | 0 | 0.749 | 3.78 | 0 | 0 |
| softmax/loss | 0 | 0.995 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.72 | 4.52 | 0.00322 | 0.00137 |
| reduction | 0 | 0 | 0.696 | 0 | 0 |
| copy/cast | 0 | 9.29 | 18 | 0 | 0.0011 |
| optimizer | 0 | 0 | 0 | 37.9 | 0 |
| memcpy | 0.00194 | 0.00144 | 0 | 0 | 0.00127 |
| memset | 0 | 0 | 0.11 | 0 | 0 |
| other | 0 | 0.00276 | 0 | 0 | 0 |


**amp_ckpt**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.9 | 60.3 | 0 | 0 |
| attention | 0 | 3.12 | 10.5 | 0 | 0 |
| norm | 0 | 0.748 | 3.78 | 0 | 0 |
| softmax/loss | 0 | 0.992 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.71 | 4.52 | 80.5 | 0.00134 |
| reduction | 0 | 0 | 0.696 | 0 | 0 |
| copy/cast | 0 | 9.3 | 18 | 0 | 0.00112 |
| memcpy | 0.00195 | 0.00139 | 0 | 0 | 0.00131 |
| memset | 0 | 0 | 0.109 | 0 | 0 |
| other | 0 | 0.00277 | 0 | 0 | 0 |


**pure_ckpt_fused**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 21.9 | 60 | 0 | 0 |
| attention | 0 | 3.09 | 10.4 | 0 | 0 |
| norm | 0 | 0.407 | 1.68 | 0 | 0 |
| softmax/loss | 0 | 0.989 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.02 | 3.09 | 0.0033 | 0.00136 |
| reduction | 0 | 0 | 0.664 | 0 | 0 |
| copy/cast | 0 | 2.19 | 5.34 | 0 | 0.00113 |
| optimizer | 0 | 0 | 0 | 36.5 | 0 |
| memcpy | 0.00193 | 0.0014 | 0 | 0 | 0.00117 |
| memset | 0 | 0 | 0.109 | 0 | 0 |
| other | 0 | 0.00277 | 0 | 0 | 0 |

