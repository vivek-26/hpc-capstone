### E7_max_model: profiled steps (data-loading check: 'GPU idle in data' should be ~0)

| run | step ms | kernel ms | GPU busy ms | GPU idle % | data ms | GPU idle in data ms | idle in data % of step | top category | GEMM % of kernel time | exposed comm % | kernel time attributed to ops % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fsdp_full_pure_p4 | 701 | 939 | 691 | 1.46 | 0.609 | 0.605 | 0.0864 | gemm | 46.4 | 1.91 | 100 |
| fsdp_offload_p4 | 8.89e+03 | 6.41e+03 | 4.57e+03 | 48.6 | 0.366 | 0.362 | 0.00408 | memcpy | 6.23 | 28 | 100 |
