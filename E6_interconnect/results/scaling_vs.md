### Scaling: PCIe (E5) vs NVLink (E6), median of 3 repeats; compare efficiencies, not step times (the A100 also computes faster)

| scaling | mode | p | PCIe T(1) s | PCIe T(p) s | PCIe efficiency | NVLink T(1) s | NVLink T(p) s | NVLink efficiency | efficiency NVLink / PCIe |
|---|---|---|---|---|---|---|---|---|---|
| strong | ddp | 1 | 1.3 | 1.3 | 1 | 1.02 | 1.02 | 1 | 1 |
| strong | ddp | 2 | 1.3 | 1.8 | 0.36 | 1.02 | 0.548 | 0.936 | 2.6 |
| strong | ddp | 4 | 1.3 | 5.48 | 0.0592 | 1.02 | 0.308 | 0.832 | 14 |
| strong | fsdp_full | 1 | 1.3 | 1.3 | 1 | 1.04 | 1.04 | 1 | 1 |
| strong | fsdp_full | 2 | 1.3 | 3.78 | 0.172 | 1.04 | 0.562 | 0.926 | 5.39 |
| strong | fsdp_full | 4 | 1.3 | 8.12 | 0.0401 | 1.04 | 0.292 | 0.891 | 22.2 |
| strong | fsdp_full_reduce | 1 | 1.43 | 1.43 | 1 | 1.13 | 1.13 | 1 | 1 |
| strong | fsdp_full_reduce | 2 | 1.43 | 5.66 | 0.127 | 1.13 | 0.587 | 0.964 | 7.61 |
| strong | fsdp_full_reduce | 4 | 1.43 | 10.9 | 0.0327 | 1.13 | 0.297 | 0.952 | 29.1 |
| strong | fsdp_grad_op | 1 | 1.23 | 1.23 | 1 | 0.984 | 0.984 | 1 | 1 |
| strong | fsdp_grad_op | 2 | 1.23 | 2.51 | 0.244 | 0.984 | 0.519 | 0.948 | 3.88 |
| strong | fsdp_grad_op | 4 | 1.23 | 5.67 | 0.0541 | 0.984 | 0.273 | 0.902 | 16.7 |
| weak | ddp | 1 | 0.686 | 0.686 | 1 | 0.536 | 0.536 | 1 | 1 |
| weak | ddp | 2 | 0.686 | 1.81 | 0.38 | 0.536 | 0.548 | 0.977 | 2.57 |
| weak | ddp | 4 | 0.686 | 5.77 | 0.119 | 0.536 | 0.552 | 0.97 | 8.16 |
| weak | fsdp_full | 1 | 0.696 | 0.696 | 1 | 0.55 | 0.55 | 1 | 1 |
| weak | fsdp_full | 2 | 0.696 | 3.8 | 0.183 | 0.55 | 0.566 | 0.971 | 5.31 |
| weak | fsdp_full | 4 | 0.696 | 13.3 | 0.0522 | 0.55 | 0.543 | 1.01 | 19.4 |
