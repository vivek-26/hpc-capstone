### Strong-scaling overhead vs the alpha-beta model fitted on each pod's comm_bench (overhead / pred ≈ 1: no overlap; ≈ 0: fully hidden)

| run | interconnect | accum k | GB on the bus / step / GPU | pred comm ms (no overlap) | step ms | ideal T(1)/p ms | overhead ms | overhead / pred |
|---|---|---|---|---|---|---|---|---|
| strong_ddp_p2 | NVLink | 4 | 4.05 | 29.1 | 548 | 512 | 35.3 | 1.21 |
| strong_ddp_p2 | PCIe | 4 | 4.05 | 1.09e+03 | 1.8e+03 | 649 | 1.15e+03 | 1.06 |
| strong_ddp_p4 | NVLink | 2 | 6.07 | 38 | 308 | 256 | 51.8 | 1.36 |
| strong_ddp_p4 | PCIe | 2 | 6.07 | 4.13e+03 | 5.48e+03 | 324 | 5.15e+03 | 1.25 |
| strong_fsdp_full_p2 | NVLink | 4 | 9.29 | 78.3 | 562 | 521 | 41.7 | 0.532 |
| strong_fsdp_full_p2 | PCIe | 4 | 9.29 | 2.79e+03 | 3.78e+03 | 650 | 3.13e+03 | 1.12 |
| strong_fsdp_full_p4 | NVLink | 2 | 8.49 | 54.8 | 292 | 260 | 31.8 | 0.581 |
| strong_fsdp_full_p4 | PCIe | 2 | 8.49 | 6.64e+03 | 8.12e+03 | 325 | 7.79e+03 | 1.17 |
| strong_fsdp_full_reduce_p2 | NVLink | 4 | 15.4 | 122 | 587 | 566 | 20.8 | 0.171 |
| strong_fsdp_full_reduce_p2 | PCIe | 4 | 15.4 | 4.62e+03 | 5.66e+03 | 717 | 4.94e+03 | 1.07 |
| strong_fsdp_full_reduce_p4 | NVLink | 2 | 11.5 | 73.3 | 297 | 283 | 14.2 | 0.194 |
| strong_fsdp_full_reduce_p4 | PCIe | 2 | 11.5 | 8.96e+03 | 10,944 | 358 | 10,586 | 1.18 |
| strong_fsdp_grad_op_p2 | NVLink | 4 | 6.07 | 49.9 | 519 | 492 | 27.2 | 0.544 |
| strong_fsdp_grad_op_p2 | PCIe | 4 | 6.07 | 1.82e+03 | 2.51e+03 | 614 | 1.9e+03 | 1.04 |
| strong_fsdp_grad_op_p4 | NVLink | 2 | 6.07 | 38.7 | 273 | 246 | 26.8 | 0.692 |
| strong_fsdp_grad_op_p4 | PCIe | 2 | 6.07 | 4.73e+03 | 5.67e+03 | 307 | 5.36e+03 | 1.13 |
