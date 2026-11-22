### E1_precision: kernel time by phase and category (ms per step)


**bf16_amp**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 9.13 | 18.1 | 0 | 0 |
| attention | 0 | 2.77 | 6.11 | 0 | 0 |
| norm | 0 | 0.681 | 1.24 | 0 | 0 |
| softmax/loss | 0 | 0.997 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.39 | 2.3 | 32.3 | 0.00135 |
| reduction | 0 | 0 | 0.714 | 0 | 0 |
| copy/cast | 0 | 5.09 | 6.14 | 0 | 0.00114 |
| memcpy | 0.00291 | 0.00143 | 0 | 0 | 0.00128 |
| memset | 0 | 0.0112 | 0.041 | 0 | 0 |
| other | 0 | 0.00283 | 0 | 0 | 0 |


**bf16_master**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 9.17 | 18 | 0 | 0 |
| attention | 0 | 2.74 | 6.05 | 0 | 0 |
| norm | 0 | 0.323 | 0.848 | 0 | 0 |
| softmax/loss | 0 | 0.99 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.01 | 1.84 | 32.3 | 0.00138 |
| reduction | 0 | 0 | 0.657 | 0 | 0 |
| copy/cast | 0 | 2.2 | 3.4 | 5.91 | 0.00114 |
| memcpy | 0.00228 | 0.00139 | 0 | 0 | 0.00128 |
| memset | 0 | 0.0119 | 0.0408 | 0 | 0 |
| other | 0 | 0.00289 | 0 | 0 | 0 |


**bf16_pure**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 9.32 | 18 | 0 | 0 |
| attention | 0 | 2.8 | 6.06 | 0 | 0 |
| norm | 0 | 0.328 | 0.855 | 0 | 0 |
| softmax/loss | 0 | 0.989 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.02 | 1.76 | 16.3 | 0.00138 |
| reduction | 0 | 0 | 0.654 | 0 | 0 |
| copy/cast | 0 | 2.22 | 3.4 | 0 | 0.00115 |
| memcpy | 0.0027 | 0.00144 | 0 | 0 | 0.00147 |
| memset | 0 | 0.0116 | 0.0415 | 0 | 0 |
| other | 0 | 0.00297 | 0 | 0 | 0 |


**fp16_amp**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 9.19 | 18.4 | 0 | 0 |
| attention | 0 | 2.78 | 6.13 | 0 | 0 |
| norm | 0 | 0.686 | 1.23 | 0 | 0 |
| softmax/loss | 0 | 0.996 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.39 | 2.31 | 35.9 | 0.00137 |
| reduction | 0 | 0 | 0.703 | 0 | 0 |
| copy/cast | 0 | 5.09 | 6.15 | 0.0037 | 0.00114 |
| memcpy | 0.00249 | 0.00144 | 0 | 0.00337 | 0.00121 |
| memset | 0 | 0.0112 | 0.0629 | 0 | 0 |
| other | 0 | 0.00286 | 0 | 0.00174 | 0 |


**fp32**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 34 | 56 | 0 | 0 |
| attention | 0 | 14.6 | 38.9 | 0 | 0 |
| norm | 0 | 0.694 | 1.44 | 0 | 0 |
| softmax/loss | 0 | 0.977 | 1.71 | 0 | 0 |
| elementwise | 0 | 2.13 | 3.74 | 32.3 | 0.00138 |
| reduction | 0 | 0 | 1.12 | 0 | 0 |
| copy/cast | 0 | 1.72 | 3.64 | 0 | 0.00116 |
| memcpy | 0.00268 | 0.00144 | 0 | 0 | 0.00141 |
| memset | 0 | 0.0546 | 0.313 | 0 | 0 |
| other | 0 | 0.00286 | 0 | 0 | 0 |


**fp32_tf32**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 19.9 | 36.7 | 0 | 0 |
| attention | 0 | 14.2 | 37.3 | 0 | 0 |
| norm | 0 | 0.679 | 1.15 | 0 | 0 |
| softmax/loss | 0 | 0.976 | 1.71 | 0 | 0 |
| elementwise | 0 | 1.39 | 3.71 | 32.3 | 0.00135 |
| reduction | 0 | 0 | 1.1 | 0 | 0 |
| copy/cast | 0 | 1.29 | 3.55 | 0 | 0.00115 |
| memcpy | 0.00262 | 0.00141 | 0 | 0 | 0.00119 |
| memset | 0 | 0.0199 | 0.0794 | 0 | 0 |
| other | 0 | 0.00285 | 0 | 0 | 0 |

