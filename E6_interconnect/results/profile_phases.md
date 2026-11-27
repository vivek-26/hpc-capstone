### E6_interconnect: kernel time by phase and category (ms per step)


**ddp_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 16.5 | 49.3 | 0 | 0 |
| attention | 0 | 2.87 | 11.3 | 0 | 0 |
| norm | 0 | 0.877 | 4.78 | 0 | 0 |
| softmax/loss | 0 | 0.995 | 1.02 | 0 | 0 |
| elementwise | 0 | 1.68 | 10.9 | 46.2 | 0.00458 |
| reduction | 0 | 0 | 1.76 | 0 | 0 |
| copy/cast | 0 | 7.53 | 22.1 | 0 | 0.00143 |
| memcpy | 0.00329 | 0.0025 | 0 | 0 | 0.002 |
| memset | 0 | 0.0176 | 0.236 | 0 | 0 |
| nccl | 0 | 0.00788 | 42.5 | 0 | 0.0347 |
| other | 0 | 0.00519 | 0 | 0 | 0 |


**fsdp_full_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 24.8 | 46.4 | 0 | 0 |
| attention | 0 | 3.82 | 11.8 | 0 | 0 |
| norm | 0 | 0.964 | 3.71 | 0 | 0 |
| softmax/loss | 0 | 1.14 | 1.19 | 0 | 0 |
| elementwise | 0 | 1.19 | 2.65 | 11.6 | 0.00443 |
| reduction | 0 | 0 | 1.49 | 0 | 0 |
| copy/cast | 0 | 11.6 | 21.4 | 0 | 0.00137 |
| memcpy | 0.00412 | 0.0738 | 0.301 | 0 | 0.00198 |
| memset | 0 | 0.0278 | 0.166 | 0 | 0 |
| nccl | 0 | 51.8 | 40.3 | 0 | 0.345 |
| other | 0 | 0.00489 | 5.24 | 0 | 0 |


**fsdp_grad_op_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 17.2 | 45.8 | 0 | 0 |
| attention | 0 | 2.92 | 10.8 | 0 | 0 |
| norm | 0 | 0.718 | 3.51 | 0 | 0 |
| softmax/loss | 0 | 0.995 | 1.02 | 0 | 0 |
| elementwise | 0 | 1.18 | 2.58 | 11.6 | 0.00455 |
| reduction | 0 | 0 | 1.48 | 0 | 0 |
| copy/cast | 0 | 9.37 | 13.8 | 0 | 0.00142 |
| memcpy | 0.00331 | 0.0716 | 0.214 | 0 | 0.00197 |
| memset | 0 | 0.018 | 0.156 | 0 | 0 |
| nccl | 0 | 16.6 | 20.7 | 0 | 0.523 |
| other | 0 | 0.00564 | 5.26 | 0 | 0 |


**fsdp_offload_p4**

| category | data | forward | backward | other |
|---|---|---|---|---|
| gemm | 0 | 17.1 | 53.4 | 0 |
| attention | 0 | 2.89 | 13.1 | 0 |
| norm | 0 | 0.806 | 3.66 | 0 |
| softmax/loss | 0 | 1.01 | 1.05 | 0 |
| elementwise | 0 | 1.21 | 2.84 | 0.0039 |
| reduction | 0 | 0 | 1.77 | 0 |
| copy/cast | 0 | 10.4 | 21 | 0.00144 |
| memcpy | 0.00348 | 44.9 | 94.1 | 0.00334 |
| memset | 0 | 0.0469 | 0.28 | 0 |
| nccl | 0 | 12.5 | 79.9 | 52.9 |
| other | 0 | 0.00512 | 5.88 | 0 |


**gb8_ddp_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 33.1 | 94.5 | 0 | 0 |
| attention | 0 | 5.74 | 23.2 | 0 | 0 |
| norm | 0 | 1.76 | 8.1 | 0 | 0 |
| softmax/loss | 0 | 1.99 | 2.03 | 0 | 0 |
| elementwise | 0 | 3.37 | 22.2 | 46.2 | 0.00689 |
| reduction | 0 | 0 | 3.24 | 0 | 0 |
| copy/cast | 0 | 15.1 | 42.9 | 0 | 0.00142 |
| memcpy | 0.00751 | 0.00494 | 0 | 0 | 0.00197 |
| memset | 0 | 0.0492 | 0.376 | 0 | 0 |
| nccl | 0 | 0.0078 | 128 | 0 | 0.13 |
| other | 0 | 0.0104 | 0 | 0 | 0 |


**gb8_fsdp_full_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 41.4 | 94.9 | 0 | 0 |
| attention | 0 | 6.69 | 22.8 | 0 | 0 |
| norm | 0 | 1.54 | 7.09 | 0 | 0 |
| softmax/loss | 0 | 2.53 | 2.36 | 0 | 0 |
| elementwise | 0 | 2.35 | 5.39 | 11.6 | 0.00651 |
| reduction | 0 | 0 | 3.13 | 0 | 0 |
| copy/cast | 0 | 20.5 | 52.5 | 0 | 0.00135 |
| memcpy | 0.00763 | 0.162 | 0.362 | 0 | 0.00203 |
| memset | 0 | 0.0464 | 0.346 | 0 | 0 |
| nccl | 0 | 64.6 | 74.6 | 0 | 2.66 |
| other | 0 | 0.0427 | 4.74 | 0 | 0 |


**gb8_fsdp_full_reduce_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 43.8 | 95.5 | 0 | 0 |
| attention | 0 | 7 | 23.5 | 0 | 0 |
| norm | 0 | 1.81 | 7.53 | 0 | 0 |
| softmax/loss | 0 | 2.29 | 2.37 | 0 | 0 |
| elementwise | 0 | 2.44 | 9.63 | 11.6 | 0.00649 |
| reduction | 0 | 0 | 3.03 | 0 | 0 |
| copy/cast | 0 | 22.2 | 42.7 | 0 | 0.00132 |
| memcpy | 0.0085 | 0.161 | 0.58 | 0 | 0.00201 |
| memset | 0 | 0.0503 | 0.321 | 0 | 0 |
| nccl | 0 | 72 | 91.2 | 0 | 2.49 |
| other | 0 | 0.0194 | 10.5 | 0 | 0 |


**zero1_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 16.5 | 50.8 | 0 | 0 |
| attention | 0 | 2.87 | 12 | 0 | 0 |
| norm | 0 | 0.877 | 4.75 | 0 | 0 |
| softmax/loss | 0 | 0.989 | 1.02 | 0 | 0 |
| elementwise | 0 | 1.69 | 11.2 | 11.7 | 0.00443 |
| reduction | 0 | 0 | 1.8 | 0 | 0 |
| copy/cast | 0 | 7.55 | 23.3 | 0 | 0.00144 |
| memcpy | 0.00329 | 0.00254 | 0 | 0 | 0.00196 |
| memset | 0 | 0.0178 | 0.241 | 0 | 0 |
| nccl | 0 | 0.00698 | 62.6 | 22.4 | 0.0816 |
| other | 0 | 0.00481 | 0 | 0 | 0 |

