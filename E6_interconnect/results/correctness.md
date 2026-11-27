### Correctness: every sharding mode vs one GPU on the same global batch (the *_repeat rows are the noise floor)

| set | run | steps | max abs Δloss vs single GPU | max rel Δ grad-norm | final loss |
|---|---|---|---|---|---|
| FP32, no ckpt | corr_ddp_p4 | 10 | 9.54e-07 | 1.02e-07 | 8.05 |
| FP32, no ckpt | corr_fsdp_full_p4 | 10 | 9.54e-07 | 2.04e-07 | 8.05 |
| FP32, no ckpt | corr_fsdp_grad_op_p4 | 10 | 9.54e-07 | 1.13e-07 | 8.05 |
| FP32, no ckpt | corr_fsdp_offload_p4 | 10 | 9.54e-07 | 0.00117 | 8.05 |
| FP32, no ckpt | corr_single | 10 | 0 | 0 | 8.05 |
| FP32, no ckpt | corr_single_repeat | 10 | 9.54e-07 | 1.02e-07 | 8.05 |
| FP32, no ckpt | corr_zero1_p4 | 10 | 9.54e-07 | 1.13e-07 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_ddp_p4 | 10 | 0.000213 | 0.00139 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_full_p4 | 10 | 0.00216 | 0.00329 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_full_reduce_p4 | 10 | 0.00209 | 0.00111 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_grad_op_p4 | 10 | 0.00207 | 0.00113 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_offload_p4 | 10 | 0.00208 | 0.00381 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_single | 10 | 0 | 0 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_single_repeat | 10 | 0.000342 | 0.0023 | 8.05 |
| BF16 AMP, full ckpt | corr_bf16_zero1_p4 | 10 | 0.000117 | 0.000853 | 8.05 |
