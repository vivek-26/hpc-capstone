### E5: alpha-beta fit of each collective (comm_bench on this pod)

| p | collective | α (µs) | 1/β = algbw (GB/s) | bus bw (GB/s) |
|---|---|---|---|---|
| 2 | all_reduce | 57.3 | 3.75 | 3.75 |
| 2 | all_gather | 42.6 | 6.69 | 3.34 |
| 2 | reduce_scatter | 43.7 | 6.65 | 3.33 |
| 4 | all_reduce | 46.9 | 0.981 | 1.47 |
| 4 | all_gather | 46.6 | 1.69 | 1.27 |
| 4 | reduce_scatter | 50.8 | 1.74 | 1.3 |
