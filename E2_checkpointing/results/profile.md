### E2_checkpointing: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| attn | 210 | 203 | 203 | 3.11 | 0.398 | 0.396 | 0.189 | elementwise | 36.1 | — | 100 |
| full | 236 | 217 | 217 | 8.03 | 0.393 | 0.391 | 0.166 | elementwise | 37.5 | — | 100 |
| none | 197 | 192 | 192 | 2.86 | 0.626 | 0.624 | 0.316 | elementwise | 35.9 | — | 100 |
