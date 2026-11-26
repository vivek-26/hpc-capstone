### Correctness: every sharding mode vs one GPU on the same global batch (the *_repeat rows are the noise floor)

| set | run | steps | max abs Δloss vs single GPU | max rel Δ grad-norm | final loss |
|---|---|---|---|---|---|
| FP32, no ckpt | corr_ddp_p4 | 10 | 9.54e-07 | 4.1e-06 | 8.15 |
| FP32, no ckpt | corr_fsdp_full_p4 | 10 | 9.54e-07 | 3.2e-06 | 8.15 |
| FP32, no ckpt | corr_fsdp_grad_op_p4 | 10 | 9.54e-07 | 5.06e-06 | 8.15 |
| FP32, no ckpt | corr_fsdp_offload_p4 | 10 | 9.54e-07 | 0.00129 | 8.15 |
| FP32, no ckpt | corr_single | 10 | 0 | 0 | 8.15 |
| FP32, no ckpt | corr_single_repeat | 10 | 9.54e-07 | 4.74e-06 | 8.15 |
| FP32, no ckpt | corr_zero1_p4 | 10 | 9.54e-07 | 1.41e-06 | 8.15 |
| BF16 AMP, full ckpt | corr_bf16_ddp_p4 | 10 | 0.000228 | 0.00214 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_full_p4 | 10 | 0.00141 | 0.0129 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_full_reduce_p4 | 10 | 0.00128 | 0.016 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_grad_op_p4 | 10 | 0.00207 | 0.00591 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_fsdp_offload_p4 | 10 | 0.00146 | 0.0125 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_single | 10 | 0 | 0 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_single_repeat | 10 | 0.000413 | 0.00391 | 8.14 |
| BF16 AMP, full ckpt | corr_bf16_zero1_p4 | 10 | 0.00084 | 0.00756 | 8.14 |
