### E6 (A100 NVLink): exposed communication (torch.profiler traces)

| run | step ms | compute ms | comm ms | overlapped ms | exposed ms | exposed frac | overlap frac | idle ms |
|---|---|---|---|---|---|---|---|---|
| ddp_p4 | 189 | 178 | 42.6 | 38.4 | 4.14 | 0.0219 | 0.903 | 7.18 |
| fsdp_full_p4 | 186 | 145 | 92.5 | 60.5 | 31.9 | 0.172 | 0.655 | 9.14 |
| fsdp_grad_op_p4 | 172 | 127 | 37.8 | 17.9 | 19.9 | 0.116 | 0.472 | 24.5 |
| fsdp_offload_p4 | 600 | 132 | 145 | 67.2 | 78.1 | 0.13 | 0.462 | 390 |
| gb8_ddp_p4 | 355 | 303 | 128 | 85.4 | 42.5 | 0.12 | 0.668 | 8.88 |
| gb8_fsdp_full_p4 | 362 | 273 | 142 | 91.4 | 50.4 | 0.139 | 0.644 | 37.8 |
| gb8_fsdp_full_reduce_p4 | 361 | 275 | 166 | 108 | 57.1 | 0.158 | 0.655 | 29.1 |
| zero1_p4 | 184 | 147 | 85.1 | 57.9 | 27.2 | 0.148 | 0.681 | 9.49 |
