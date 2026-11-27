### E6 (A100 NVLink): alpha-beta communication model vs measurements (Pythia-1B, BF16 AMP)

| source | run | p | accum k | GB on the bus / step / GPU | pred comm ms (α-β, no overlap) | NCCL kernel ms (trace) | exposed ms (trace) | step ms | ideal T(1)/p ms | overhead ms | overhead / pred comm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| profile | ddp_p4 | 4 | 1 | 6.07 | 38 | 42.6 | 4.14 | 189 | — | — | — |
| profile | fsdp_full_p4 | 4 | 1 | 5.76 | 36.7 | 92.5 | 31.9 | 186 | — | — | — |
| profile | fsdp_grad_op_p4 | 4 | 1 | 4.55 | 28.6 | 37.8 | 19.9 | 172 | — | — | — |
| profile | fsdp_offload_p4 | 4 | 1 | 5.76 | 36.7 | 145 | 78.1 | 600 | — | — | — |
| profile | gb8_ddp_p4 | 4 | 2 | 6.07 | 38 | 128 | 42.5 | 355 | — | — | — |
| profile | gb8_fsdp_full_p4 | 4 | 2 | 8.49 | 54.8 | 142 | 50.4 | 362 | — | — | — |
| profile | gb8_fsdp_full_reduce_p4 | 4 | 2 | 11.5 | 73.3 | 166 | 57.1 | 361 | — | — | — |
| profile | zero1_p4 | 4 | 1 | 9.11 | 61.3 | 85.1 | 27.2 | 184 | — | — | — |
| strong scaling | strong_ddp_p2 | 2 | 4 | 4.05 | 29.1 | — | — | 548 | 512 | 35.3 | 1.21 |
| strong scaling | strong_ddp_p4 | 4 | 2 | 6.07 | 38 | — | — | 308 | 256 | 51.8 | 1.36 |
| strong scaling | strong_fsdp_full_p2 | 2 | 4 | 9.29 | 78.3 | — | — | 562 | 521 | 41.7 | 0.532 |
| strong scaling | strong_fsdp_full_p4 | 4 | 2 | 8.49 | 54.8 | — | — | 292 | 260 | 31.8 | 0.581 |
| strong scaling | strong_fsdp_full_reduce_p2 | 2 | 4 | 15.4 | 122 | — | — | 587 | 566 | 20.8 | 0.171 |
| strong scaling | strong_fsdp_full_reduce_p4 | 4 | 2 | 11.5 | 73.3 | — | — | 297 | 283 | 14.2 | 0.194 |
| strong scaling | strong_fsdp_grad_op_p2 | 2 | 4 | 6.07 | 49.9 | — | — | 519 | 492 | 27.2 | 0.544 |
| strong scaling | strong_fsdp_grad_op_p4 | 4 | 2 | 6.07 | 38.7 | — | — | 273 | 246 | 26.8 | 0.692 |
