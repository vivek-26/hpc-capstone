### E7 predicted largest model per configuration

| configuration | p | largest model (predicted) | peak GB | first OOM | its peak GB | runs out in |
|---|---|---|---|---|---|---|
| FSDP full (ZeRO-3) | 1 | pythia-1b | 20.2 | pythia-1.4b | 28.3 | optimizer, step 0 |
| FSDP full + pure BF16 | 1 | pythia-1.4b | 14.1 | pythia-2.8b | 27.8 | optimizer, step 0 |
| FSDP full + CPU offload | 1 | pythia-12b | 3.25 | — | — |  |
| FSDP full (ZeRO-3) | 2 | pythia-1.4b | 14.1 | pythia-2.8b | 27.8 | optimizer, step 0 |
| FSDP full + pure BF16 | 2 | pythia-2.8b | 13.9 | pythia-6.9b | 34.3 | optimizer, step 0 |
| DDP | 4 | pythia-1b | 20.2 | pythia-1.4b | 28.3 | optimizer, step 0 |
| ZeRO-1 | 4 | pythia-1.4b | 18.2 | pythia-2.8b | 34.6 | forward, step 0 |
| FSDP grad-op (ZeRO-2) | 4 | pythia-2.8b | 15.7 | pythia-6.9b | 36.3 | optimizer, step 0 |
| FSDP full (ZeRO-3) | 4 | pythia-2.8b | 13.9 | pythia-6.9b | 34.3 | optimizer, step 0 |
| FSDP full + pure BF16 | 4 | pythia-6.9b | 17.1 | pythia-12b | 29.6 | optimizer, step 0 |
| FSDP full + CPU offload | 4 | pythia-12b | 3.25 | — | — |  |
