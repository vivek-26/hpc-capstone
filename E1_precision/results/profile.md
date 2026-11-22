### E1_precision: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16_amp | 189 | 88.7 | 88.7 | 53 | 0.43 | 0.427 | 0.226 | elementwise | 30.7 | — | 100 |
| bf16_master | 172 | 87.2 | 87.2 | 49.2 | 0.431 | 0.429 | 0.25 | elementwise | 31.2 | — | 100 |
| bf16_pure | 140 | 65.5 | 65.5 | 53.3 | 0.506 | 0.503 | 0.359 | gemm | 41.7 | — | 100 |
| fp16_amp | 197 | 92.8 | 92.8 | 53 | 0.438 | 0.436 | 0.221 | elementwise | 29.7 | — | 100 |
| fp32 | 199 | 193 | 193 | 2.71 | 0.447 | 0.445 | 0.224 | gemm | 46.5 | — | 100 |
| fp32_tf32 | 175 | 156 | 156 | 10.6 | 0.435 | 0.432 | 0.248 | gemm | 36.2 | — | 100 |
