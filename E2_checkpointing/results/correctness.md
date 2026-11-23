### E2 correctness: checkpointing must not change the math

| run | steps | max abs Δloss vs none | max rel Δ grad-norm |
|---|---|---|---|
| corr_attn | 10 | 9.54e-07 | 3.53e-07 |
| corr_every2 | 10 | 9.54e-07 | 2.65e-07 |
| corr_full | 10 | 9.54e-07 | 5.29e-07 |
| corr_none | 10 | 0 | 0 |
| corr_none_repeat | 10 | 9.54e-07 | 6.18e-07 |
