### E2: largest micro-batch

| variant | max micro-batch | peak GB | tokens/s | MFU |
|---|---|---|---|---|
| none | 2 | 21.6 | 13,826 | 0.524 |
| attn | 3 | 22.5 | 14,139 | 0.536 |
| every4 | 3 | 23.3 | — | — |
| every2 | 3 | 21.4 | 14,091 | 0.534 |
| full | 6 | 22 | 14,411 | 0.546 |
