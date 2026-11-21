### E0_baseline: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| profile_410m | 194 | 190 | 190 | 2.08 | 0.36 | 0.358 | 0.185 | gemm | 46 | — | 100 |
