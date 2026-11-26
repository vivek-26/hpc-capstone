### E5: alpha-beta communication model vs measurements (Pythia-1B, BF16 AMP)

| source | run | p | accum k | GB on the bus / step / GPU | pred comm ms (α-β, no overlap) | NCCL kernel ms (trace) | exposed ms (trace) | step ms | ideal T(1)/p ms | overhead ms | overhead / pred comm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| profile | ddp_p4 | 4 | 1 | 6.07 | 4.13e+03 | 5.12e+03 | 5.01e+03 | 5.26e+03 | — | — | — |
| profile | fsdp_full_p4 | 4 | 1 | 5.76 | 4.48e+03 | 5.39e+03 | 5.21e+03 | 5.42e+03 | — | — | — |
| profile | fsdp_grad_op_p4 | 4 | 1 | 4.55 | 3.53e+03 | 4.16e+03 | 4.02e+03 | 4.21e+03 | — | — | — |
| profile | fsdp_offload_p4 | 4 | 1 | 5.76 | 4.48e+03 | 6.9e+03 | 6.71e+03 | 7.81e+03 | — | — | — |
| profile | gb8_ddp_p4 | 4 | 2 | 6.07 | 4.13e+03 | 5.17e+03 | 5.04e+03 | 5.45e+03 | — | — | — |
| profile | gb8_fsdp_full_p4 | 4 | 2 | 8.49 | 6.64e+03 | 8.02e+03 | 7.67e+03 | 8.07e+03 | — | — | — |
| profile | gb8_fsdp_full_reduce_p4 | 4 | 2 | 11.5 | 8.96e+03 | 10,813 | 10,446 | 10,846 | — | — | — |
| profile | zero1_p4 | 4 | 1 | 9.11 | 6.54e+03 | 8.68e+03 | 8.56e+03 | 8.75e+03 | — | — | — |
| strong scaling | strong_ddp_p2 | 2 | 4 | 4.05 | 1.09e+03 | — | — | 1.8e+03 | 649 | 1.15e+03 | 1.06 |
| strong scaling | strong_ddp_p4 | 4 | 2 | 6.07 | 4.13e+03 | — | — | 5.48e+03 | 324 | 5.15e+03 | 1.25 |
| strong scaling | strong_fsdp_full_p2 | 2 | 4 | 9.29 | 2.79e+03 | — | — | 3.78e+03 | 650 | 3.13e+03 | 1.12 |
| strong scaling | strong_fsdp_full_p4 | 4 | 2 | 8.49 | 6.64e+03 | — | — | 8.12e+03 | 325 | 7.79e+03 | 1.17 |
| strong scaling | strong_fsdp_full_reduce_p2 | 2 | 4 | 15.4 | 4.62e+03 | — | — | 5.66e+03 | 717 | 4.94e+03 | 1.07 |
| strong scaling | strong_fsdp_full_reduce_p4 | 4 | 2 | 11.5 | 8.96e+03 | — | — | 10,944 | 358 | 10,586 | 1.18 |
| strong scaling | strong_fsdp_grad_op_p2 | 2 | 4 | 6.07 | 1.82e+03 | — | — | 2.51e+03 | 614 | 1.9e+03 | 1.04 |
| strong scaling | strong_fsdp_grad_op_p4 | 4 | 2 | 6.07 | 4.73e+03 | — | — | 5.67e+03 | 307 | 5.36e+03 | 1.13 |
