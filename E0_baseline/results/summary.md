### E0: FP32 baseline, seq 2048, micro-batch 1

| model | params (B) | status | peak alloc GB | predicted GB | optimizer-step peak GB | predicted optimizer-step GB | weights GB | grads GB | optimizer GB | step s (median) | CV | tokens/s | MFU (datasheet) | MFU (calibrated) | $ / M tokens | SM clock MHz | max °C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia-160m | 0.162 | ok | 4.51 | 4.47 | 3.28 | 3.25 | 0.649 | 0.649 | 1.3 | 0.0783 | 0.00286 | 26,141 | 0.307 | 0.467 | 0.00946 | 2.7e+03 | 57 |
| pythia-410m | 0.405 | ok | 9.57 | 9.52 | 8.13 | 8.11 | 1.62 | 1.62 | 3.24 | 0.193 | 0.00565 | 10,623 | 0.351 | 0.535 | 0.0233 | 2.65e+03 | 61 |
| pythia-1b | 1.01 | ok | 20.3 | 20.2 | 20.3 | 20.2 | 4.05 | 4.05 | 8.09 | 0.391 | 0.00308 | 5.23e+03 | 0.396 | 0.604 | 0.0473 | 2.56e+03 | 67 |
| pythia-1.4b | 1.41 | oom | 24.7 | 28.3 | — | 28.3 | — | — | — | — | — | — | — | — | — | — | — |
