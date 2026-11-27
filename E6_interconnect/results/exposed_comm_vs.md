### Exposed communication, PCIe vs NVLink (torch.profiler, rank 0; target ≤ 5–10%)

| run | interconnect | step ms | compute ms | NCCL ms | exposed ms | exposed frac of step | overlapped frac of NCCL | idle ms |
|---|---|---|---|---|---|---|---|---|
| ddp_p4 | NVLink | 189 | 178 | 42.6 | 4.14 | 0.0219 | 0.903 | 7.18 |
| ddp_p4 | PCIe | 5.26e+03 | 240 | 5.12e+03 | 5.01e+03 | 0.952 | 0.0223 | 14.5 |
| fsdp_full_p4 | NVLink | 186 | 145 | 92.5 | 31.9 | 0.172 | 0.655 | 9.14 |
| fsdp_full_p4 | PCIe | 5.42e+03 | 206 | 5.39e+03 | 5.21e+03 | 0.961 | 0.0337 | 6.05 |
| fsdp_grad_op_p4 | NVLink | 172 | 127 | 37.8 | 19.9 | 0.116 | 0.472 | 24.5 |
| fsdp_grad_op_p4 | PCIe | 4.21e+03 | 191 | 4.16e+03 | 4.02e+03 | 0.954 | 0.035 | 3.54 |
| fsdp_offload_p4 | NVLink | 600 | 132 | 145 | 78.1 | 0.13 | 0.462 | 390 |
| fsdp_offload_p4 | PCIe | 7.81e+03 | 206 | 6.9e+03 | 6.71e+03 | 0.858 | 0.0274 | 901 |
| gb8_ddp_p4 | NVLink | 355 | 303 | 128 | 42.5 | 0.12 | 0.668 | 8.88 |
| gb8_ddp_p4 | PCIe | 5.45e+03 | 391 | 5.17e+03 | 5.04e+03 | 0.925 | 0.0243 | 16.1 |
| gb8_fsdp_full_p4 | NVLink | 362 | 273 | 142 | 50.4 | 0.139 | 0.644 | 37.8 |
| gb8_fsdp_full_p4 | PCIe | 8.07e+03 | 396 | 8.02e+03 | 7.67e+03 | 0.95 | 0.0444 | 4.07 |
| gb8_fsdp_full_reduce_p4 | NVLink | 361 | 275 | 166 | 57.1 | 0.158 | 0.655 | 29.1 |
| gb8_fsdp_full_reduce_p4 | PCIe | 10,846 | 397 | 10,813 | 10,446 | 0.963 | 0.0339 | 2.8 |
| zero1_p4 | NVLink | 184 | 147 | 85.1 | 27.2 | 0.148 | 0.681 | 9.49 |
| zero1_p4 | PCIe | 8.75e+03 | 182 | 8.68e+03 | 8.56e+03 | 0.978 | 0.0132 | 9.08 |
