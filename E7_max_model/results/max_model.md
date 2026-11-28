### E7: largest trainable model, 24.6 GB per GPU, BF16 + full checkpointing, micro-batch 1, seq 2048

| configuration | p | largest model | peak GB/GPU | pred GB | first OOM | its pred GB | ran out in | pred: out in | allocated at OOM GB | both sides as predicted | tokens/s | MFU | what limits it |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DDP | 4 | pythia-1b | 20.3 | 20.2 | pythia-1.4b | 28.3 | optimizer, step 0 | optimizer, step 0 | 24.5 | True | 43,927 | 0.22 | GPU memory (optimizer, step 0) |
| ZeRO-1 | 4 | pythia-1.4b | 18.3 | 18.2 | pythia-2.8b | 34.6 | forward, step 0 | forward, step 0 | 24.4 | True | 33,161 | 0.241 | GPU memory (forward, step 0) |
| FSDP grad-op (ZeRO-2) | 4 | pythia-2.8b | 15.5 | 15.7 | pythia-6.9b | 36.3 | optimizer, step 0 | optimizer, step 0 | 24.6 | True | 23,064 | 0.331 | GPU memory (optimizer, step 0) |
| FSDP full (ZeRO-3) | 1 | pythia-1b | 20.3 | 20.2 | pythia-1.4b | 28.3 | optimizer, step 0 | optimizer, step 0 | 24.5 | True | 11,490 | 0.23 | GPU memory (optimizer, step 0) |
| FSDP full (ZeRO-3) | 2 | pythia-1.4b | 14.2 | 14.1 | pythia-2.8b | 27.8 | optimizer, step 0 | optimizer, step 0 | 24.5 | True | 17,453 | 0.254 | GPU memory (optimizer, step 0) |
| FSDP full (ZeRO-3) | 4 | pythia-2.8b | 13.9 | 13.9 | pythia-6.9b | 34.3 | optimizer, step 0 | optimizer, step 0 | 24.6 | True | 21,632 | 0.31 | GPU memory (optimizer, step 0) |
| FSDP full + pure BF16 | 1 | pythia-1.4b | 14.2 | 14.1 | pythia-2.8b | 27.8 | optimizer, step 0 | optimizer, step 0 | 24.6 | True | 10,544 | 0.307 | GPU memory (optimizer, step 0) |
| FSDP full + pure BF16 | 2 | pythia-2.8b | 13.9 | 13.9 | pythia-6.9b | 34.3 | optimizer, step 0 | optimizer, step 0 | 24.6 | True | 11,939 | 0.342 | GPU memory (optimizer, step 0) |
| FSDP full + pure BF16 | 4 | pythia-6.9b | 17.2 | 17.1 | pythia-12b | 29.6 | optimizer, step 0 | optimizer, step 0 | 24.5 | True | 11,700 | 0.404 | GPU memory (optimizer, step 0) |
| FSDP full + CPU offload | 1 | pythia-12b | 5.11 | 3.25 | — | — | — | — | — | True | 28.6 | 0.00678 | top of the Pythia family; host RAM 228 GB |
| FSDP full + CPU offload | 4 | pythia-12b | 5.74 | 3.25 | — | — | — | — | — | True | 628 | 0.0373 | top of the Pythia family; host RAM 229 GB |
