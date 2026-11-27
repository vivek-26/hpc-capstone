### Network roofline points (Pythia-1B; model FLOPs, recompute not counted)

| interconnect | run | p | accum k | model FLOPs per bus byte | achieved model TFLOP/s per GPU | one-GPU rate TFLOP/s |
|---|---|---|---|---|---|---|
| NVLink | ddp_fused_model1b_p2 | 2 | 1 | 3.17e+03 | 84.2 | 99.3 |
| NVLink | ddp_fused_model1b_p4 | 4 | 1 | 2.11e+03 | 81.5 | 99.3 |
| NVLink | ddp_model1b_p2 | 2 | 1 | 3.17e+03 | 71.3 | 99.3 |
| NVLink | ddp_model1b_p4 | 4 | 1 | 2.11e+03 | 69.2 | 99.3 |
| NVLink | fsdp_full_model1b_p2 | 2 | 1 | 3.34e+03 | 77.2 | 99.3 |
| NVLink | fsdp_full_model1b_p4 | 4 | 1 | 2.22e+03 | 84.9 | 99.3 |
| NVLink | fsdp_grad_op_model1b_p2 | 2 | 1 | 4.22e+03 | 83.2 | 99.3 |
| NVLink | fsdp_grad_op_model1b_p4 | 4 | 1 | 2.81e+03 | 87 | 99.3 |
| NVLink | strong_ddp_p2 | 2 | 4 | 12,667 | 93.6 | 99.3 |
| NVLink | strong_ddp_p4 | 4 | 2 | 4.22e+03 | 83.2 | 99.3 |
| NVLink | strong_fsdp_full_p2 | 2 | 4 | 5.52e+03 | 91.2 | 99.3 |
| NVLink | strong_fsdp_full_p4 | 4 | 2 | 3.02e+03 | 87.7 | 99.3 |
| NVLink | strong_fsdp_full_reduce_p2 | 2 | 4 | 3.34e+03 | 87.4 | 99.3 |
| NVLink | strong_fsdp_full_reduce_p4 | 4 | 2 | 2.22e+03 | 86.3 | 99.3 |
| NVLink | strong_fsdp_grad_op_p2 | 2 | 4 | 8.44e+03 | 98.7 | 99.3 |
| NVLink | strong_fsdp_grad_op_p4 | 4 | 2 | 4.22e+03 | 94 | 99.3 |
| NVLink | weak_ddp_p2 | 2 | 4 | 12,667 | 93.5 | 99.3 |
| NVLink | weak_ddp_p4 | 4 | 4 | 8.44e+03 | 92.8 | 99.3 |
| NVLink | weak_fsdp_full_p2 | 2 | 4 | 5.52e+03 | 90.6 | 99.3 |
| NVLink | weak_fsdp_full_p4 | 4 | 4 | 3.68e+03 | 94.4 | 99.3 |
| NVLink | zero1_model1b_p2 | 2 | 1 | 2.11e+03 | 73.2 | 99.3 |
| NVLink | zero1_model1b_p4 | 4 | 1 | 1.41e+03 | 73.8 | 99.3 |
| PCIe | ddp_fused_model1b_p2 | 2 | 1 | 3.17e+03 | 9.7 | 78.9 |
| PCIe | ddp_fused_model1b_p4 | 4 | 1 | 2.11e+03 | 2.43 | 78.9 |
| PCIe | ddp_model1b_p2 | 2 | 1 | 3.17e+03 | 9.4 | 78.9 |
| PCIe | ddp_model1b_p4 | 4 | 1 | 2.11e+03 | 2.41 | 78.9 |
| PCIe | fsdp_full_model1b_p2 | 2 | 1 | 3.34e+03 | 8.77 | 78.9 |
| PCIe | fsdp_full_model1b_p4 | 4 | 1 | 2.22e+03 | 2.33 | 78.9 |
| PCIe | fsdp_grad_op_model1b_p2 | 2 | 1 | 4.22e+03 | 11.3 | 78.9 |
| PCIe | fsdp_grad_op_model1b_p4 | 4 | 1 | 2.81e+03 | 3.09 | 78.9 |
| PCIe | strong_ddp_p2 | 2 | 4 | 12,667 | 28.5 | 78.9 |
| PCIe | strong_ddp_p4 | 4 | 2 | 4.22e+03 | 4.68 | 78.9 |
| PCIe | strong_fsdp_full_p2 | 2 | 4 | 5.52e+03 | 13.5 | 78.9 |
| PCIe | strong_fsdp_full_p4 | 4 | 2 | 3.02e+03 | 3.16 | 78.9 |
| PCIe | strong_fsdp_full_reduce_p2 | 2 | 4 | 3.34e+03 | 9.06 | 78.9 |
| PCIe | strong_fsdp_full_reduce_p4 | 4 | 2 | 2.22e+03 | 2.34 | 78.9 |
| PCIe | strong_fsdp_grad_op_p2 | 2 | 4 | 8.44e+03 | 20.4 | 78.9 |
| PCIe | strong_fsdp_grad_op_p4 | 4 | 2 | 4.22e+03 | 4.52 | 78.9 |
| PCIe | weak_ddp_p2 | 2 | 4 | 12,667 | 28.4 | 78.9 |
| PCIe | weak_ddp_p4 | 4 | 4 | 8.44e+03 | 8.89 | 78.9 |
| PCIe | weak_fsdp_full_p2 | 2 | 4 | 5.52e+03 | 13.5 | 78.9 |
| PCIe | weak_fsdp_full_p4 | 4 | 4 | 3.68e+03 | 3.85 | 78.9 |
| PCIe | zero1_model1b_p2 | 2 | 1 | 2.11e+03 | 5.27 | 78.9 |
| PCIe | zero1_model1b_p4 | 4 | 1 | 1.41e+03 | 1.46 | 78.9 |
