### E6_interconnect: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ddp_p4 | 190 | 221 | 182 | 3.95 | 0.369 | 0.365 | 0.193 | gemm | 29.8 | 2.19 | 100 |
| fsdp_full_p4 | 186 | 242 | 177 | 4.81 | 0.479 | 0.475 | 0.255 | nccl | 29.4 | 17.2 | 100 |
| fsdp_grad_op_p4 | 172 | 167 | 148 | 14.1 | 0.358 | 0.355 | 0.206 | gemm | 37.9 | 11.6 | 100 |
| fsdp_offload_p4 | 600 | 421 | 249 | 58.5 | 0.384 | 0.381 | 0.0634 | nccl | 16.8 | 13 | 100 |
| gb8_ddp_p4 | 355 | 432 | 346 | 2.48 | 0.729 | 0.35 | 0.0986 | nccl | 29.5 | 12 | 100 |
| gb8_fsdp_full_p4 | 362 | 422 | 324 | 10.3 | 0.947 | 0.485 | 0.134 | nccl | 32.3 | 13.9 | 100 |
| gb8_fsdp_full_reduce_p4 | 361 | 453 | 333 | 7.91 | 0.868 | 0.385 | 0.106 | nccl | 30.8 | 15.8 | 100 |
| zero1_p4 | 184 | 232 | 174 | 5.22 | 0.472 | 0.469 | 0.255 | nccl | 29 | 14.8 | 100 |
