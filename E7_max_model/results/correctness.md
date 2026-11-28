### E7 correctness: the paths new in E7 (the *_repeat rows are the noise floor)

| set | run | steps | max abs Δloss vs reference | max rel Δ grad-norm | final loss |
|---|---|---|---|---|---|
| pure BF16, Pythia-160M, vs one GPU | corr_pure_fsdp_full_p4 | 10 | 9.25e-05 | 0.0069 | 8.06 |
| pure BF16, Pythia-160M, vs one GPU | corr_pure_fsdp_offload_p4 | 10 | 0.000124 | 0.0069 | 8.06 |
| pure BF16, Pythia-160M, vs one GPU | corr_pure_single | 10 | 0 | 0 | 8.06 |
| pure BF16, Pythia-160M, vs one GPU | corr_pure_single_repeat | 10 | 0.000192 | 0 | 8.06 |
| CPU offload vs FSDP full, Pythia-2.8B | corr_amp_2p8b_fsdp_full_p4 | 10 | 0 | 0 | 9.64 |
| CPU offload vs FSDP full, Pythia-2.8B | corr_amp_2p8b_fsdp_full_repeat_p4 | 10 | 0.00128 | 0.00136 | 9.64 |
| CPU offload vs FSDP full, Pythia-2.8B | corr_amp_2p8b_fsdp_offload_p4 | 10 | 0.000847 | 0.00223 | 9.64 |
