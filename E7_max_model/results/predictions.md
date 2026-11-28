### E7 predictions (common/memory_model.py), per GPU, cap 24.6 GB

| configuration | p | model | model state GB | forward peak | backward peak | optimizer-step peak | peak GB/GPU | fits 24.6 GB | first moment over the cap | host RAM GB (offload, all ranks) |
|---|---|---|---|---|---|---|---|---|---|---|
| FSDP full (ZeRO-3) | 1 | pythia-1b | 16.2 | 13.9 | 17.2 | 20.2 | 20.2 | True |  | 0 |
| FSDP full (ZeRO-3) | 1 | pythia-1.4b | 22.6 | 18.8 | 23.7 | 28.3 | 28.3 | False | optimizer, step 0 | 0 |
| FSDP full + pure BF16 | 1 | pythia-1.4b | 11.3 | 10.2 | 12.3 | 14.1 | 14.1 | True |  | 0 |
| FSDP full + pure BF16 | 1 | pythia-2.8b | 22.2 | 18.6 | 23.5 | 27.8 | 27.8 | False | optimizer, step 0 | 0 |
| FSDP full + CPU offload | 1 | pythia-6.9b | 0 | 2.6 | 2.81 | 0 | 2.81 | True |  | 110 |
| FSDP full + CPU offload | 1 | pythia-12b | 0 | 3.04 | 3.25 | 0 | 3.25 | True |  | 190 |
| FSDP full (ZeRO-3) | 2 | pythia-1.4b | 11.3 | 10.3 | 12.3 | 14.1 | 14.1 | True |  | 0 |
| FSDP full (ZeRO-3) | 2 | pythia-2.8b | 22.2 | 18.7 | 23.5 | 27.8 | 27.8 | False | optimizer, step 0 | 0 |
| FSDP full + pure BF16 | 2 | pythia-2.8b | 11.1 | 10.2 | 12.4 | 13.9 | 13.9 | True |  | 0 |
| FSDP full + pure BF16 | 2 | pythia-6.9b | 27.4 | 23 | 29.5 | 34.3 | 34.3 | False | optimizer, step 0 | 0 |
| DDP | 4 | pythia-1b | 16.2 | 19.4 | 18 | 20.2 | 20.2 | True |  | 0 |
| DDP | 4 | pythia-1.4b | 22.6 | 26.7 | 24.5 | 28.3 | 28.3 | False | optimizer, step 0 | 0 |
| ZeRO-1 | 4 | pythia-1.4b | 14.1 | 18.2 | 16 | 15.6 | 18.2 | True |  | 0 |
| ZeRO-1 | 4 | pythia-2.8b | 27.8 | 34.6 | 29.8 | 30.5 | 34.6 | False | forward, step 0 | 0 |
| FSDP grad-op (ZeRO-2) | 4 | pythia-2.8b | 11.1 | 15.4 | 15.7 | 13.9 | 15.7 | True |  | 0 |
| FSDP grad-op (ZeRO-2) | 4 | pythia-6.9b | 27.4 | 36.1 | 36.3 | 34.3 | 36.3 | False | optimizer, step 0 | 0 |
| FSDP full (ZeRO-3) | 4 | pythia-2.8b | 11.1 | 10.4 | 12.4 | 13.9 | 13.9 | True |  | 0 |
| FSDP full (ZeRO-3) | 4 | pythia-6.9b | 27.4 | 23.2 | 29.5 | 34.3 | 34.3 | False | optimizer, step 0 | 0 |
| FSDP full + pure BF16 | 4 | pythia-6.9b | 13.7 | 12.7 | 15.8 | 17.1 | 17.1 | True |  | 0 |
| FSDP full + pure BF16 | 4 | pythia-12b | 23.7 | 20.6 | 26.3 | 29.6 | 29.6 | False | optimizer, step 0 | 0 |
| FSDP full + CPU offload | 4 | pythia-6.9b | 0 | 2.6 | 2.81 | 0 | 2.81 | True |  | 110 |
| FSDP full + CPU offload | 4 | pythia-12b | 0 | 3.04 | 3.25 | 0 | 3.25 | True |  | 190 |
