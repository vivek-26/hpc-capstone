### Per-GPU peak memory, same configuration: RTX 4090 (E5) vs A100 capped at 24.6 GB (E6)

| run | 4090 status | 4090 peak GB | A100 status | A100 peak GB | A100 − 4090 | pred GB | 4090 device used GB | A100 device used GB |
|---|---|---|---|---|---|---|---|---|
| ddp_fused_model1b_p2 | ok | 19.4 | ok | 19.4 | 0 | 19.4 | 20.5 | 21 |
| ddp_fused_model1b_p4 | ok | 19.4 | ok | 19.4 | 0 | 19.4 | 20.5 | 21 |
| ddp_fused_model1p4b_p2 | oom | — | oom | — | — | 26.7 | — | — |
| ddp_fused_model1p4b_p4 | oom | — | oom | — | — | 26.7 | — | — |
| ddp_model1b_p2 | ok | 20.3 | ok | 20.3 | 0 | 20.2 | 20.9 | 21.5 |
| ddp_model1b_p4 | ok | 20.3 | ok | 20.3 | 0 | 20.2 | 20.9 | 21.5 |
| ddp_model1p4b_p2 | oom | — | oom | — | — | 28.3 | — | — |
| ddp_model1p4b_p4 | oom | — | oom | — | — | 28.3 | — | — |
| fsdp_full_model1b_p2 | ok | 10.1 | ok | 10.1 | 0 | 10.1 | 11.5 | 12 |
| fsdp_full_model1b_p4 | ok | 5.12 | ok | 5.13 | 0.0126 | 5.08 | 7.46 | 8 |
| fsdp_full_model1p4b_p2 | ok | 14.2 | ok | 14.2 | 0 | 14.1 | 15.5 | 16 |
| fsdp_full_model1p4b_p4 | ok | 7.09 | ok | 7.09 | 0 | 7.07 | 9.14 | 9.68 |
| fsdp_grad_op_model1b_p2 | ok | 10.1 | ok | 10.1 | 0 | 10.1 | 13.1 | 13.6 |
| fsdp_grad_op_model1b_p4 | ok | 6.47 | ok | 6.47 | 0 | 6.64 | 9.01 | 9.55 |
| fsdp_grad_op_model1p4b_p2 | ok | 14.2 | ok | 14.2 | 0 | 14.1 | 17.2 | 17.7 |
| fsdp_grad_op_model1p4b_p4 | ok | 8.56 | ok | 8.56 | 0 | 8.72 | 11.5 | 12 |
| fsdp_offload_model1b_p2 | ok | 1.93 | ok | 1.93 | 0 | 1.99 | 4.07 | 4.59 |
| fsdp_offload_model1b_p4 | ok | 1.93 | ok | 1.93 | 0 | 1.99 | 3.63 | 4.17 |
| fsdp_offload_model1p4b_p2 | ok | 2 | ok | 2 | 0 | 2.06 | 4.13 | 4.65 |
| fsdp_offload_model1p4b_p4 | ok | 2 | ok | 2 | 0 | 2.06 | 3.69 | 4.23 |
| strong_ddp_p1 | ok | 23.4 | ok | 23.4 | 0 | 23.4 | 24.8 | 24.9 |
| strong_ddp_p2 | ok | 23.4 | ok | 23.4 | 0 | 23.4 | 24.5 | 25 |
| strong_ddp_p4 | ok | 23.4 | ok | 23.4 | 0 | 23.4 | 24.5 | 25 |
| strong_fsdp_full_p1 | ok | 20.3 | ok | 20.3 | 0 | 20.2 | 23.4 | 23.5 |
| strong_fsdp_full_p2 | ok | 12 | ok | 12 | 0 | 12.1 | 15.7 | 16.2 |
| strong_fsdp_full_p4 | ok | 9.01 | ok | 9.01 | 0 | 9.07 | 11.6 | 12.1 |
| strong_fsdp_full_reduce_p1 | ok | 20.3 | ok | 20.3 | 0 | 20.2 | 22.1 | 22.1 |
| strong_fsdp_full_reduce_p2 | ok | 10.1 | ok | 10.1 | 0 | 10.1 | 11.9 | 12.5 |
| strong_fsdp_full_reduce_p4 | ok | 5.98 | ok | 5.98 | 0 | 6.04 | 7.67 | 8.21 |
| strong_fsdp_grad_op_p1 | ok | 20.3 | ok | 20.3 | 0 | 20.2 | 24.9 | 25 |
| strong_fsdp_grad_op_p2 | ok | 13.6 | ok | 13.6 | 0 | 13.7 | 17.1 | 17.6 |
| strong_fsdp_grad_op_p4 | ok | 10.5 | ok | 10.5 | 0 | 10.7 | 13.1 | 13.6 |
| weak_ddp_p1 | ok | 23.4 | ok | 23.4 | 0 | 23.4 | 24.8 | 24.9 |
| weak_ddp_p2 | ok | 23.4 | ok | 23.4 | 0 | 23.4 | 24.5 | 25 |
| weak_ddp_p4 | ok | 23.4 | ok | 23.4 | 0 | 23.4 | 24.5 | 25 |
| weak_fsdp_full_p1 | ok | 20.3 | ok | 20.3 | 0 | 20.2 | 23.4 | 23.5 |
| weak_fsdp_full_p2 | ok | 12 | ok | 12 | 0 | 12.1 | 15.7 | 16.6 |
| weak_fsdp_full_p4 | ok | 9.01 | ok | 9.01 | 0 | 9.07 | 11.6 | 12.1 |
| zero1_model1b_p2 | ok | 15.3 | ok | 15.3 | 0 | 15.3 | 16.4 | 16.9 |
| zero1_model1b_p4 | ok | 13.3 | ok | 13.3 | 0 | 13.3 | 14.4 | 14.9 |
| zero1_model1p4b_p2 | ok | 21.1 | ok | 21.1 | 0 | 21 | 22.2 | 22.7 |
| zero1_model1p4b_p4 | ok | 18.3 | ok | 18.3 | 0 | 18.2 | 19.4 | 19.9 |
