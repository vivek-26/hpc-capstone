### E1 correctness vs FP32 (1,000 steps)

| run | steps | max abs Δloss vs FP32 | max rel Δ grad-norm | final loss |
|---|---|---|---|---|
| drift_bf16_amp | 1000 | 0.0298 | 0.96 | 5.47 |
| drift_bf16_pure | 1000 | 0.104 | 0.519 | 5.5 |
| drift_fp16_amp | 1000 | 0.00941 | 0.375 | 5.45 |
| drift_fp32 | 1000 | 0 | 0 | 5.45 |
