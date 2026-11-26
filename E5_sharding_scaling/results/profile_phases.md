### E5_sharding_scaling: kernel time by phase and category (ms per step)


**ddp_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 22 | 70.8 | 0 | 0 |
| attention | 0 | 3.16 | 11.2 | 0 | 0 |
| norm | 0 | 0.73 | 4.05 | 0 | 0 |
| softmax/loss | 0 | 0.965 | 1.67 | 0 | 0 |
| elementwise | 0 | 1.66 | 14 | 78.5 | 0.00262 |
| reduction | 0 | 0 | 0.958 | 0 | 0 |
| copy/cast | 0 | 9.08 | 21.4 | 0 | 0.000886 |
| memcpy | 0.00196 | 0.00141 | 0 | 0 | 0.00116 |
| memset | 0 | 0 | 0.326 | 0 | 0 |
| nccl | 0 | 0.00473 | 5.12e+03 | 0 | 0.273 |
| other | 0 | 0.00286 | 0 | 0 | 0 |


**fsdp_full_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 26.3 | 69.2 | 0 | 0 |
| attention | 0 | 3.17 | 10.6 | 0 | 0 |
| norm | 0 | 0.699 | 2.2 | 0 | 0 |
| softmax/loss | 0 | 0.965 | 2.03 | 0 | 0 |
| elementwise | 0 | 1.53 | 4.5 | 19.6 | 0.00272 |
| reduction | 0 | 0 | 0.889 | 0 | 0 |
| copy/cast | 0 | 24.2 | 30.4 | 0 | 0.000864 |
| memcpy | 0.0021 | 0.0789 | 0.343 | 0 | 0.00133 |
| memset | 0 | 0 | 0.272 | 0 | 0 |
| nccl | 0 | 1.29e+03 | 4.1e+03 | 0 | 0.0178 |
| other | 0 | 0.0094 | 14.7 | 0 | 0 |


**fsdp_grad_op_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 25.7 | 69.9 | 0 | 0 |
| attention | 0 | 3.17 | 10.6 | 0 | 0 |
| norm | 0 | 0.61 | 7.51 | 0 | 0 |
| softmax/loss | 0 | 0.968 | 1.67 | 0 | 0 |
| elementwise | 0 | 1.56 | 4.25 | 19.6 | 0.00282 |
| reduction | 0 | 0 | 1.28 | 0 | 0 |
| copy/cast | 0 | 23.6 | 16.6 | 0 | 0.000885 |
| memcpy | 0.00195 | 0.0437 | 0.243 | 0 | 0.00132 |
| memset | 0 | 0 | 0.48 | 0 | 0 |
| nccl | 0 | 1.29e+03 | 2.87e+03 | 0 | 0.251 |
| other | 0 | 0.0088 | 6.25 | 0 | 0 |


**fsdp_offload_p4**

| category | data | forward | backward | other |
|---|---|---|---|---|
| gemm | 0 | 26.3 | 71.4 | 0 |
| attention | 0 | 3.33 | 10.9 | 0 |
| norm | 0 | 0.646 | 2.31 | 0 |
| softmax/loss | 0 | 0.974 | 1.74 | 0 |
| elementwise | 0 | 1.88 | 4.36 | 0.00235 |
| reduction | 0 | 0 | 1.01 | 0 |
| copy/cast | 0 | 24.5 | 31.6 | 0.000886 |
| memcpy | 0.00197 | 61.6 | 261 | 0.00161 |
| memset | 0 | 0 | 0.378 | 0 |
| nccl | 0 | 1.3e+03 | 4.6e+03 | 992 |
| other | 0 | 0.00692 | 29.7 | 0 |


**gb8_ddp_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 44.1 | 131 | 0 | 0 |
| attention | 0 | 6.3 | 21.9 | 0 | 0 |
| norm | 0 | 1.47 | 7.83 | 0 | 0 |
| softmax/loss | 0 | 1.93 | 3.35 | 0 | 0 |
| elementwise | 0 | 3.33 | 31.7 | 78.5 | 0.004 |
| reduction | 0 | 0 | 1.58 | 0 | 0 |
| copy/cast | 0 | 18.2 | 39.3 | 0 | 0.000875 |
| memcpy | 0.00492 | 0.00278 | 0 | 0 | 0.00108 |
| memset | 0 | 0 | 0.477 | 0 | 0 |
| nccl | 0 | 0.00477 | 5.17e+03 | 0 | 0.346 |
| other | 0 | 0.00572 | 0 | 0 | 0 |


**gb8_fsdp_full_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 52.1 | 149 | 0 | 0 |
| attention | 0 | 6.35 | 21.3 | 0 | 0 |
| norm | 0 | 1.39 | 5.24 | 0 | 0 |
| softmax/loss | 0 | 1.93 | 4.09 | 0 | 0 |
| elementwise | 0 | 3.24 | 8.21 | 19.6 | 0.00429 |
| reduction | 0 | 0 | 1.78 | 0 | 0 |
| copy/cast | 0 | 51.1 | 66.7 | 0 | 0.000896 |
| memcpy | 0.0042 | 0.158 | 0.35 | 0 | 0.00131 |
| memset | 0 | 0 | 0.586 | 0 | 0 |
| nccl | 0 | 2.58e+03 | 5.44e+03 | 0 | 0.209 |
| other | 0 | 0.0224 | 15.3 | 0 | 0 |


**gb8_fsdp_full_reduce_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 52.4 | 138 | 0 | 0 |
| attention | 0 | 6.34 | 21.4 | 0 | 0 |
| norm | 0 | 1.37 | 4.49 | 0 | 0 |
| softmax/loss | 0 | 1.98 | 4.11 | 0 | 0 |
| elementwise | 0 | 3.15 | 24.7 | 19.6 | 0.00423 |
| reduction | 0 | 0 | 1.88 | 0 | 0 |
| copy/cast | 0 | 50.2 | 61.2 | 0 | 0.000885 |
| memcpy | 0.00425 | 0.132 | 0.733 | 0 | 0.00135 |
| memset | 0 | 0 | 0.566 | 0 | 0 |
| nccl | 0 | 2.58e+03 | 8.23e+03 | 0 | 0.378 |
| other | 0 | 0.0238 | 31.6 | 0 | 0 |


**zero1_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 22 | 71.3 | 0 | 0 |
| attention | 0 | 3.14 | 11.4 | 0 | 0 |
| norm | 0 | 0.726 | 4.08 | 0 | 0 |
| softmax/loss | 0 | 0.96 | 1.67 | 0 | 0 |
| elementwise | 0 | 1.66 | 14 | 19.7 | 0.00261 |
| reduction | 0 | 0 | 0.895 | 0 | 0 |
| copy/cast | 0 | 9.11 | 21.2 | 0 | 0.000885 |
| memcpy | 0.0018 | 0.00141 | 0 | 0 | 0.00103 |
| memset | 0 | 0 | 0.379 | 0 | 0 |
| nccl | 0 | 0.00419 | 5.11e+03 | 3.57e+03 | 1.04 |
| other | 0 | 0.00285 | 0 | 0 | 0 |

