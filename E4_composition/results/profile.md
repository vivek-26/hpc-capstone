### E4_composition: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| amp_ckpt_8bit | 168 | 160 | 160 | 4.67 | 0.194 | 0.192 | 0.115 | gemm | 51.3 | — | 100 |
| amp_ckpt_fused | 178 | 175 | 175 | 1.48 | 0.17 | 0.168 | 0.0946 | gemm | 46.8 | — | 100 |
| amp_ckpt | 221 | 218 | 218 | 1.4 | 0.22 | 0.218 | 0.0989 | elementwise | 37.7 | — | 100 |
| pure_ckpt_fused | 151 | 149 | 149 | 1.4 | 0.152 | 0.15 | 0.0992 | gemm | 54.9 | — | 100 |
