### E1 correctness vs FP32 (200 steps)

| run | steps | max abs Δloss vs FP32 | max rel Δ grad-norm | final loss |
|---|---|---|---|---|
| corr_bf16_amp | 200 | 0.013 | 0.095 | 6.14 |
| corr_bf16_master | 200 | 0.00839 | 0.0685 | 6.14 |
| corr_bf16_pure | 200 | 0.104 | 0.519 | 6.13 |
| corr_fp16_amp | 200 | 0.00118 | 0.00862 | 6.14 |
| corr_fp32 | 200 | 0 | 0 | 6.14 |
