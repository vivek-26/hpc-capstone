### E7_max_model: kernel time by phase and category (ms per step)


**fsdp_full_pure_p4**

| category | data | forward | backward | optimizer | other |
|---|---|---|---|---|---|
| gemm | 0 | 120 | 315 | 0 | 0 |
| attention | 0 | 10 | 35.9 | 0 | 0 |
| norm | 0 | 4.51 | 12.5 | 0 | 0 |
| softmax/loss | 0 | 0.998 | 1.18 | 0 | 0 |
| elementwise | 0 | 4.38 | 10.5 | 43.1 | 0.00488 |
| reduction | 0 | 0 | 4.34 | 0 | 0 |
| copy/cast | 0 | 42.9 | 65 | 0 | 0.00146 |
| memcpy | 0.00339 | 0.15 | 0.913 | 0 | 0.00212 |
| memset | 0 | 0 | 0.392 | 0 | 0 |
| nccl | 0 | 73.7 | 176 | 0 | 0.264 |
| other | 0 | 0.0239 | 16.6 | 0 | 0 |


**fsdp_offload_p4**

| category | data | forward | backward | other |
|---|---|---|---|---|
| gemm | 0 | 110 | 289 | 0 |
| attention | 0 | 8.08 | 31.3 | 0 |
| norm | 0 | 3.83 | 15.7 | 0 |
| softmax/loss | 0 | 1 | 1.02 | 0 |
| elementwise | 0 | 4.22 | 10.2 | 0.00372 |
| reduction | 0 | 0 | 4.3 | 0 |
| copy/cast | 0 | 46.9 | 90.9 | 0.0015 |
| memcpy | 0.00339 | 549 | 2.61e+03 | 0.00366 |
| memset | 0 | 0 | 6.83 | 0 |
| nccl | 0 | 116 | 1.8e+03 | 672 |
| other | 0 | 0.00547 | 35.8 | 0 |

