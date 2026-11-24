### E3: what accumulation costs at the same micro-batch (global batch 24 vs micro-batch)

| ckpt | micro-batch | accum (w/) | allocator (w/) | status w/o | status w/ | peak GB w/o accum | peak GB w/ accum | Δ peak GB | pred Δ GB | tokens/s w/o | tokens/s w/ | Δ tokens/s % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 1 | 24 | default | ok | ok | 20.3 | 20.3 | 0 | 0 | 9.21e+03 | 13,199 | 43.2 |
| full | 2 | 12 | default | ok | ok | 20.3 | 20.7 | 0.454 | 0.511 | 11,815 | 14,494 | 22.7 |
| full | 4 | 6 | expandable_segments | ok | ok | 20.3 | 23.4 | 3.13 | 3.25 | 13,528 | 15,004 | 10.9 |
| none | 1 | 24 | default | ok | ok | 20.3 | 21.8 | 1.58 | 1.49 | 10,442 | 15,859 | 51.9 |
| none | 2 | 12 | default | ok | oom | 21.6 | 24.5 | — | 4.05 | 13,665 | — | — |
