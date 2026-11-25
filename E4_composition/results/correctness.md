### E4 correctness: Pythia-160M, 500 steps, vs BF16 AMP + foreach AdamW

| run | what | steps | max |Δloss| vs reference | × noise floor | max rel Δ grad-norm | final loss |
|---|---|---|---|---|---|---|
| corr_amp | reference (BF16 AMP, foreach AdamW) | 500 | 0 | 0 | 0 | 5.8 |
| corr_amp_8bit | 8-bit AdamW | 500 | 0.0101 | 2.29 | 0.122 | 5.8 |
| corr_amp_fused | fused AdamW | 500 | 0.00413 | 0.94 | 0.0397 | 5.8 |
| corr_amp_repeat | noise floor (identical re-run) | 500 | 0.00439 | 1 | 0.0587 | 5.8 |
| corr_pure_8bit | pure BF16, 8-bit AdamW | 500 | 0.114 | 26 | 0.547 | 5.81 |
| corr_pure_fused | pure BF16, fused AdamW | 500 | 0.116 | 26.5 | 0.559 | 5.82 |
