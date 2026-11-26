### E5_sharding_scaling: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ddp_p4 | 5.26e+03 | 5.36e+03 | 5.25e+03 | 0.292 | 0.968 | 0.966 | 0.0184 | nccl | 1.73 | 95.2 | 100 |
| fsdp_full_p4 | 5.42e+03 | 5.6e+03 | 5.41e+03 | 0.125 | 1.08 | 1.08 | 0.02 | nccl | 1.71 | 96.1 | 100 |
| fsdp_grad_op_p4 | 4.21e+03 | 4.36e+03 | 4.21e+03 | 0.0907 | 0.567 | 0.565 | 0.0134 | nccl | 2.19 | 95.4 | 100 |
| fsdp_offload_p4 | 7.81e+03 | 7.43e+03 | 6.96e+03 | 11 | 0.506 | 0.504 | 0.00645 | nccl | 1.32 | 85.8 | 100 |
| gb8_ddp_p4 | 5.45e+03 | 5.56e+03 | 5.44e+03 | 0.303 | 1.04 | 0.613 | 0.0113 | nccl | 3.15 | 92.5 | 100 |
| gb8_fsdp_full_p4 | 8.07e+03 | 8.43e+03 | 8.06e+03 | 0.0555 | 1.21 | 0.69 | 0.00855 | nccl | 2.38 | 95 | 100 |
| gb8_fsdp_full_reduce_p4 | 10,846 | 11,237 | 10,843 | 0.0274 | 1.07 | 0.556 | 0.00512 | nccl | 1.7 | 96.3 | 100 |
| zero1_p4 | 8.75e+03 | 8.86e+03 | 8.74e+03 | 0.108 | 0.688 | 0.686 | 0.00784 | nccl | 1.05 | 97.8 | 100 |
