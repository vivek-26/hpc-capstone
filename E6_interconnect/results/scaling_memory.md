### E6 (A100 NVLink): peak memory of the scaling runs (accumulation)

| run | p | accum k | status | peak GB | pred GB | 2nd micro-batch fwd start GB | pred | pred live grads GB |
|---|---|---|---|---|---|---|---|---|
| strong_ddp | 1 | 8 | ok | 23.4 | 23.4 | 20.3 | 20.2 | 8.09 |
| strong_ddp | 2 | 4 | ok | 23.4 | 23.4 | 20.3 | 20.2 | 8.09 |
| strong_ddp | 4 | 2 | ok | 23.4 | 23.4 | 20.3 | 20.2 | 8.09 |
| strong_fsdp_full | 1 | 8 | ok | 20.3 | 20.2 | 16.2 | 16.2 | 4.05 |
| strong_fsdp_full | 2 | 4 | ok | 12 | 12.1 | 10.1 | 10.1 | 4.05 |
| strong_fsdp_full | 4 | 2 | ok | 9.01 | 9.07 | 7.1 | 7.08 | 4.05 |
| strong_fsdp_full_reduce | 1 | 8 | ok | 20.3 | 20.2 | 16.2 | 16.2 | 4.05 |
| strong_fsdp_full_reduce | 2 | 4 | ok | 10.1 | 10.1 | 8.11 | 8.09 | 2.02 |
| strong_fsdp_full_reduce | 4 | 2 | ok | 5.98 | 6.04 | 4.07 | 4.05 | 1.01 |
| strong_fsdp_grad_op | 1 | 8 | ok | 20.3 | 20.2 | 16.2 | 16.2 | 4.05 |
| strong_fsdp_grad_op | 2 | 4 | ok | 13.6 | 13.7 | 10.1 | 10.1 | 4.05 |
| strong_fsdp_grad_op | 4 | 2 | ok | 10.5 | 10.7 | 7.1 | 7.08 | 4.05 |
| weak_ddp | 1 | 4 | ok | 23.4 | 23.4 | 20.3 | 20.2 | 8.09 |
| weak_ddp | 2 | 4 | ok | 23.4 | 23.4 | 20.3 | 20.2 | 8.09 |
| weak_ddp | 4 | 4 | ok | 23.4 | 23.4 | 20.3 | 20.2 | 8.09 |
| weak_fsdp_full | 1 | 4 | ok | 20.3 | 20.2 | 16.2 | 16.2 | 4.05 |
| weak_fsdp_full | 2 | 4 | ok | 12 | 12.1 | 10.1 | 10.1 | 4.05 |
| weak_fsdp_full | 4 | 4 | ok | 9.01 | 9.07 | 7.1 | 7.08 | 4.05 |
