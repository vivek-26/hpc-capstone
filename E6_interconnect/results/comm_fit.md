### E6 (A100 NVLink): alpha-beta fit of each collective (comm_bench on this pod)

| p | collective | α (µs) | 1/β = algbw (GB/s) | bus bw (GB/s) |
|---|---|---|---|---|
| 2 | all_reduce | 21.2 | 157 | 157 |
| 2 | all_gather | 19.7 | 237 | 119 |
| 2 | reduce_scatter | 20.8 | 287 | 144 |
| 4 | all_reduce | 23.6 | 118 | 177 |
| 4 | all_gather | 19.5 | 208 | 156 |
| 4 | reduce_scatter | 21 | 222 | 167 |
