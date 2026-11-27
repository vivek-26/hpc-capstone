### Alpha-beta fit per collective (comm_bench, BF16, 8 KB-1 GB): PCIe vs NVLink

| p | collective | PCIe α µs | PCIe bus bw GB/s | NVLink α µs | NVLink bus bw GB/s | NVLink / PCIe bandwidth |
|---|---|---|---|---|---|---|
| 2 | all_reduce | 57.3 | 3.75 | 21.2 | 157 | 41.8 |
| 2 | all_gather | 42.6 | 3.34 | 19.7 | 119 | 35.5 |
| 2 | reduce_scatter | 43.7 | 3.33 | 20.8 | 144 | 43.2 |
| 4 | all_reduce | 46.9 | 1.47 | 23.6 | 177 | 120 |
| 4 | all_gather | 46.6 | 1.27 | 19.5 | 156 | 123 |
| 4 | reduce_scatter | 50.8 | 1.3 | 21 | 167 | 128 |
