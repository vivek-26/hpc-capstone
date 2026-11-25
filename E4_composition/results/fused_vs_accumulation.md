### E4: accumulation to 24 vs none, same combination. With foreach AdamW the optimizer step hides the accumulated gradient; with fused or 8-bit AdamW it shows

| model | combination | status w/o | status w/ | peak GB w/o accum | peak GB w/ accum | Δ peak GB | pred Δ GB | pred w/o | pred w/ | tokens/s w/o | tokens/s w/ | Δ tokens/s % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia-1b | FP32 | ok | ok | 20.3 | 22 | 1.79 | 1.75 | 20.2 | 22 | 5.14e+03 | 6.16e+03 | 20 |
| pythia-1b | AMP | ok | ok | 20.3 | 21.8 | 1.58 | 1.49 | 20.2 | 21.7 | 10,530 | 15,983 | 51.8 |
| pythia-1b | AMP+ckpt | ok | ok | 20.3 | 20.3 | 0 | 0 | 20.2 | 20.2 | 9.29e+03 | 13,241 | 42.5 |
| pythia-1b | AMP+fused | ok | ok | 17.8 | 21.8 | 4.05 | 4.05 | 17.7 | 21.7 | 13,492 | 16,197 | 20 |
| pythia-1b | AMP+ckpt+fused | ok | ok | 16.2 | 19.4 | 3.14 | 3.19 | 16.2 | 19.4 | 11,519 | 13,274 | 15.2 |
| pythia-1b | pure+fused | ok | ok | 9.76 | 11.8 | 2.02 | 2.02 | 9.76 | 11.8 | 15,371 | 19,816 | 28.9 |
| pythia-1b | pure+ckpt+fused | ok | ok | 8.12 | 9.5 | 1.38 | 1.39 | 8.09 | 9.49 | 13,462 | 16,756 | 24.5 |
| pythia-1b | AMP+ckpt+8bit | ok | ok | 10.2 | 13.3 | 3.14 | 3.19 | 10.1 | 13.3 | 12,239 | 13,451 | 9.9 |
| pythia-1b | pure+8bit | ok | ok | 7.77 | 9.79 | 2.02 | 2.02 | 7.77 | 9.8 | 16,860 | 19,958 | 18.4 |
| pythia-1b | pure+ckpt+8bit | ok | ok | 6.13 | 7.51 | 1.38 | 1.39 | 6.1 | 7.49 | 14,554 | 16,894 | 16.1 |
| pythia-1.4b | AMP+ckpt+fused | ok | oom | 22.7 | 24.7 | — | 4.06 | 22.6 | 26.7 | 8.1e+03 | — | — |
| pythia-1.4b | pure+fused | ok | ok | 13.4 | 16.2 | 2.83 | 2.83 | 13.4 | 16.2 | 10,928 | 14,009 | 28.2 |
| pythia-1.4b | pure+ckpt+fused | ok | ok | 11.3 | 12.8 | 1.45 | 1.46 | 11.3 | 12.8 | 9.53e+03 | 11,812 | 24 |
| pythia-1.4b | AMP+ckpt+8bit | ok | ok | 14.2 | 18.3 | 4.08 | 4.06 | 14.2 | 18.3 | 8.59e+03 | 9.43e+03 | 9.84 |
| pythia-1.4b | pure+8bit | ok | ok | 10.6 | 13.4 | 2.83 | 2.83 | 10.6 | 13.4 | 11,939 | 14,161 | 18.6 |
| pythia-1.4b | pure+ckpt+8bit | ok | ok | 8.56 | 10 | 1.45 | 1.46 | 8.53 | 9.99 | 10,192 | 11,894 | 16.7 |
| pythia-2.8b | pure+ckpt+fused | ok | ok | 22.2 | 23.8 | 1.58 | 1.59 | 22.2 | 23.8 | 4.83e+03 | 5.93e+03 | 22.6 |
| pythia-2.8b | pure+8bit | ok | ok | 18.5 | 24.1 | 5.55 | 5.55 | 18.5 | 24.1 | 6.14e+03 | 7.13e+03 | 16.2 |
| pythia-2.8b | pure+ckpt+8bit | ok | ok | 16.8 | 18.4 | 1.58 | 1.59 | 16.7 | 18.3 | 5.25e+03 | 5.95e+03 | 13.4 |
