### E3 correctness: accumulation equals one large batch (compare with the noise floor)

| run | what | steps | max abs Δloss vs 8×1 | max rel Δ grad-norm |
|---|---|---|---|---|
| corr_mb1_ga8 | accumulation | 10 | 1.91e-06 | 2.34e-06 |
| corr_mb2_ga4 | accumulation | 10 | 9.54e-07 | 2.34e-06 |
| corr_mb8_ga1 | reference | 10 | 0 | 0 |
| corr_mb8_ga1_repeat | noise floor (identical config, re-run) | 10 | 0 | 4.26e-07 |
