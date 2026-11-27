### E6 predictions (written before the session): Pythia-1B, BF16 AMP, full checkpointing. PCIe: E5's measured alpha-beta fits; NVLink: placeholder 200 GB/s bus bandwidth, 25 us

| interconnect | scaling | mode | p | accum k | GB on the bus / step / GPU | T(1) s | compute s | comm s (α-β, no overlap) | comm / compute | T(p) s, full overlap | T(p) s, no overlap | efficiency (no overlap) | efficiency (full overlap) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PCIe via host (4× RTX 4090, E5) | strong | ddp | 2 | 4 | 4.05 | 1.29 | 0.68 | 1.09 | 1.6 | 1.09 | 1.77 | 0.365 | 0.594 |
| PCIe via host (4× RTX 4090, E5) | strong | ddp | 4 | 2 | 6.07 | 1.29 | 0.374 | 4.13 | 11 | 4.13 | 4.5 | 0.0717 | 0.0782 |
| PCIe via host (4× RTX 4090, E5) | strong | fsdp_full | 2 | 4 | 9.29 | 1.29 | 0.64 | 2.79 | 4.36 | 2.79 | 3.43 | 0.188 | 0.232 |
| PCIe via host (4× RTX 4090, E5) | strong | fsdp_full | 4 | 2 | 8.49 | 1.29 | 0.313 | 6.64 | 21.2 | 6.64 | 6.95 | 0.0465 | 0.0487 |
| PCIe via host (4× RTX 4090, E5) | strong | fsdp_full_reduce | 2 | 4 | 15.4 | 1.29 | 0.64 | 4.62 | 7.22 | 4.62 | 5.26 | 0.123 | 0.14 |
| PCIe via host (4× RTX 4090, E5) | strong | fsdp_full_reduce | 4 | 2 | 11.5 | 1.29 | 0.313 | 8.96 | 28.6 | 8.96 | 9.28 | 0.0348 | 0.036 |
| PCIe via host (4× RTX 4090, E5) | strong | fsdp_grad_op | 2 | 4 | 6.07 | 1.29 | 0.64 | 1.82 | 2.85 | 1.82 | 2.46 | 0.262 | 0.354 |
| PCIe via host (4× RTX 4090, E5) | strong | fsdp_grad_op | 4 | 2 | 6.07 | 1.29 | 0.313 | 4.73 | 15.1 | 4.73 | 5.04 | 0.0641 | 0.0683 |
| PCIe via host (4× RTX 4090, E5) | weak | ddp | 2 | 4 | 4.05 | 0.68 | 0.68 | 1.09 | 1.6 | 1.09 | 1.77 | 0.385 | 0.625 |
| PCIe via host (4× RTX 4090, E5) | weak | ddp | 4 | 4 | 6.07 | 0.68 | 0.68 | 4.13 | 6.07 | 4.13 | 4.81 | 0.141 | 0.165 |
| PCIe via host (4× RTX 4090, E5) | weak | fsdp_full | 2 | 4 | 9.29 | 0.68 | 0.64 | 2.79 | 4.36 | 2.79 | 3.43 | 0.198 | 0.244 |
| PCIe via host (4× RTX 4090, E5) | weak | fsdp_full | 4 | 4 | 13.9 | 0.68 | 0.619 | 10.9 | 17.7 | 10.9 | 11.6 | 0.0588 | 0.0621 |
| NVLink (4× A100 SXM, E6) | strong | ddp | 2 | 4 | 4.05 | 0.762 | 0.398 | 0.0241 | 0.0606 | 0.398 | 0.422 | 0.903 | 0.957 |
| NVLink (4× A100 SXM, E6) | strong | ddp | 4 | 2 | 6.07 | 0.762 | 0.216 | 0.0342 | 0.158 | 0.216 | 0.25 | 0.761 | 0.882 |
| NVLink (4× A100 SXM, E6) | strong | fsdp_full | 2 | 4 | 9.29 | 0.762 | 0.378 | 0.0502 | 0.133 | 0.378 | 0.428 | 0.89 | 1.01 |
| NVLink (4× A100 SXM, E6) | strong | fsdp_full | 4 | 2 | 8.49 | 0.762 | 0.186 | 0.0445 | 0.239 | 0.186 | 0.231 | 0.826 | 1.02 |
| NVLink (4× A100 SXM, E6) | strong | fsdp_full_reduce | 2 | 4 | 15.4 | 0.762 | 0.378 | 0.0818 | 0.216 | 0.378 | 0.46 | 0.829 | 1.01 |
| NVLink (4× A100 SXM, E6) | strong | fsdp_full_reduce | 4 | 2 | 11.5 | 0.762 | 0.186 | 0.0601 | 0.323 | 0.186 | 0.246 | 0.774 | 1.02 |
| NVLink (4× A100 SXM, E6) | strong | fsdp_grad_op | 2 | 4 | 6.07 | 0.762 | 0.378 | 0.0325 | 0.0859 | 0.378 | 0.41 | 0.928 | 1.01 |
| NVLink (4× A100 SXM, E6) | strong | fsdp_grad_op | 4 | 2 | 6.07 | 0.762 | 0.186 | 0.0316 | 0.17 | 0.186 | 0.218 | 0.875 | 1.02 |
| NVLink (4× A100 SXM, E6) | weak | ddp | 2 | 4 | 4.05 | 0.398 | 0.398 | 0.0241 | 0.0606 | 0.398 | 0.422 | 0.943 | 1 |
| NVLink (4× A100 SXM, E6) | weak | ddp | 4 | 4 | 6.07 | 0.398 | 0.398 | 0.0342 | 0.086 | 0.398 | 0.432 | 0.921 | 1 |
| NVLink (4× A100 SXM, E6) | weak | fsdp_full | 2 | 4 | 9.29 | 0.398 | 0.378 | 0.0502 | 0.133 | 0.378 | 0.428 | 0.929 | 1.05 |
| NVLink (4× A100 SXM, E6) | weak | fsdp_full | 4 | 4 | 13.9 | 0.398 | 0.368 | 0.0734 | 0.2 | 0.368 | 0.441 | 0.902 | 1.08 |
