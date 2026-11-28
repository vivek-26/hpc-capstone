### E7 ladder: every run (each GPU capped at 24.6 GB)

| configuration | p | model | outcome | peak GB/GPU | pred GB | Δ GB | pred peak in | ran out in | pred: out in | as predicted | step s | tokens/s | MFU | host RAM GB (run) | pred host GB (offloaded state) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DDP | 4 | pythia-1b | ok | 20.3 | 20.2 | 0.0192 | optimizer | — |  | True | 0.186 | 43,927 | 0.22 | 2.85 | 0 |
| DDP | 4 | pythia-1.4b | oom | — | 28.3 | — | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | — | 0 |
| ZeRO-1 | 4 | pythia-1.4b | ok | 18.3 | 18.2 | 0.0647 | forward | — |  | True | 0.247 | 33,161 | 0.241 | 2.83 | 0 |
| ZeRO-1 | 4 | pythia-2.8b | oom | — | 34.6 | — | forward | forward, step 0 | forward, step 0 | True | — | — | — | — | 0 |
| FSDP grad-op (ZeRO-2) | 4 | pythia-2.8b | ok | 15.5 | 15.7 | -0.155 | backward | — |  | True | 0.355 | 23,064 | 0.331 | 2.98 | 0 |
| FSDP grad-op (ZeRO-2) | 4 | pythia-6.9b | oom | — | 36.3 | — | backward | optimizer, step 0 | optimizer, step 0 | True | — | — | — | — | 0 |
| FSDP full (ZeRO-3) | 1 | pythia-1b | ok | 20.3 | 20.2 | 0.0192 | optimizer | — |  | True | 0.178 | 11,490 | 0.23 | 0.733 | 0 |
| FSDP full (ZeRO-3) | 1 | pythia-1.4b | oom | 24.5 | 28.3 | -3.75 | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | 0.67 | 0 |
| FSDP full (ZeRO-3) | 2 | pythia-1.4b | ok | 14.2 | 14.1 | 0.0192 | optimizer | — |  | True | 0.235 | 17,453 | 0.254 | 1.49 | 0 |
| FSDP full (ZeRO-3) | 2 | pythia-2.8b | oom | — | 27.8 | — | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | — | 0 |
| FSDP full (ZeRO-3) | 4 | pythia-2.8b | ok | 13.9 | 13.9 | 0.0192 | optimizer | — |  | True | 0.379 | 21,632 | 0.31 | 2.93 | 0 |
| FSDP full (ZeRO-3) | 4 | pythia-6.9b | oom | — | 34.3 | — | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | — | 0 |
| FSDP full + pure BF16 | 1 | pythia-1.4b | ok | 14.2 | 14.1 | 0.0192 | optimizer | — |  | True | 0.194 | 10,544 | 0.307 | 0.709 | 0 |
| FSDP full + pure BF16 | 1 | pythia-2.8b | oom | 24.6 | 27.8 | -3.19 | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | 0.685 | 0 |
| FSDP full + pure BF16 | 2 | pythia-2.8b | ok | 13.9 | 13.9 | 0.0192 | optimizer | — |  | True | 0.343 | 11,939 | 0.342 | 1.51 | 0 |
| FSDP full + pure BF16 | 2 | pythia-6.9b | oom | — | 34.3 | — | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | — | 0 |
| FSDP full + pure BF16 | 4 | pythia-6.9b | ok | 17.2 | 17.1 | 0.0192 | optimizer | — |  | True | 0.7 | 11,700 | 0.404 | 3.02 | 0 |
| FSDP full + pure BF16 | 4 | pythia-12b | oom | — | 29.6 | — | optimizer | optimizer, step 0 | optimizer, step 0 | True | — | — | — | — | 0 |
| FSDP full + CPU offload | 1 | pythia-6.9b | ok | 3.74 | 2.81 | 0.928 | backward | — |  | True | 36.5 | 56.1 | 0.00776 | 117 | 110 |
| FSDP full + CPU offload | 1 | pythia-12b | ok | 5.11 | 3.25 | 1.86 | backward | — |  | True | 71.7 | 28.6 | 0.00678 | 228 | 190 |
| FSDP full + CPU offload | 4 | pythia-6.9b | ok | 4.08 | 2.81 | 1.27 | backward | — |  | True | 8.23 | 995 | 0.0344 | 119 | 110 |
| FSDP full + CPU offload | 4 | pythia-12b | ok | 5.74 | 3.25 | 2.49 | backward | — |  | True | 13 | 628 | 0.0373 | 229 | 190 |
