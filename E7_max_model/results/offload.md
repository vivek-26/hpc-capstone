### E7: what CPU offload costs at the largest models (vs pure BF16 FSDP on the GPU)

| model | configuration | p | GPU peak GB/GPU | pred GB | host RAM GB (container Δ) | host RSS GB (Σ ranks) | pred host GB (offloaded state) | step s | tokens/s | tokens/s/GPU | MFU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia-6.9b | FSDP full + pure BF16 | 4 | 17.2 | 17.1 | 3.02 | 7.04 | 0 | 0.7 | 11,700 | 2.93e+03 | 0.404 |
| pythia-6.9b | FSDP full + CPU offload | 1 | 3.74 | 2.81 | 117 | 118 | 110 | 36.5 | 56.1 | 56.1 | 0.00776 |
| pythia-6.9b | FSDP full + CPU offload | 4 | 4.08 | 2.81 | 119 | 123 | 110 | 8.23 | 995 | 249 | 0.0344 |
| pythia-12b | FSDP full + CPU offload | 1 | 5.11 | 3.25 | 228 | 228 | 190 | 71.7 | 28.6 | 28.6 | 0.00678 |
| pythia-12b | FSDP full + CPU offload | 4 | 5.74 | 3.25 | 229 | 234 | 190 | 13 | 628 | 157 | 0.0373 |
