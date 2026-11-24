### E3_grad_accumulation: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mb1 | 1.12e+03 | 974 | 974 | 12.8 | 3.36 | 0.833 | 0.0746 | gemm | 51.2 | — | 100 |
| mb6 | 861 | 856 | 856 | 0.552 | 0.821 | 0.809 | 0.094 | gemm | 57.6 | — | 100 |
