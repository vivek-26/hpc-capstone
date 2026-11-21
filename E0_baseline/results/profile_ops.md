### E0_baseline: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**profile_410m** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_efficient_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048 | fp32 | backward | 24 | 38.5 | 20.3 | 319 | 13.4 | 41.9 | 24.7 | compute |
| aten::_efficient_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | fp32 | forward | 24 | 14.3 | 7.55 | 256 | 14.4 | 56.3 | 26.6 | compute |
| aten::addmm | 1024, 2048x4096, 4096x1024 | fp32 | forward | 24 | 10.4 | 5.5 | 293 | 39.6 | 135 | 73 | compute |
| aten::addmm | 4096, 2048x1024, 1024x4096 | fp32 | forward | 24 | 8.79 | 4.64 | 292 | 46.9 | 160 | 86.6 | compute |
| aten::mm | 2048x1024, 1024x4096 | fp32 | backward | 24 | 8.01 | 4.22 | 293 | 51.5 | 176 | 95 | compute |
| aten::mm | 2048x4096, 4096x1024 | fp32 | backward | 24 | 7.52 | 3.97 | 293 | 54.8 | 187 | 101 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | fp32 | forward | 24 | 7.17 | 3.78 | 279 | 43.1 | 154 | 79.6 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 7.05 | 3.72 | — | — | — | — | — |
| aten::mm | 2048x3072, 3072x1024 | fp32 | backward | 24 | 6.88 | 3.63 | 279 | 44.9 | 161 | 83 | compute |
| aten::mm | 1024x2048, 2048x4096 | fp32 | backward | 24 | 6.86 | 3.62 | 293 | 60.1 | 206 | 111 | compute |
| aten::mm | 4096x2048, 2048x1024 | fp32 | backward | 24 | 6.77 | 3.57 | 293 | 60.9 | 208 | 112 | compute |
| aten::mm | 3072x2048, 2048x1024 | fp32 | backward | 24 | 6.28 | 3.31 | 279 | 49.2 | 176 | 90.8 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 5.35 | 2.82 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 5.34 | 2.82 | — | — | — | — | — |
| aten::mm | 2048x1024, 1024x50304 | fp32 | forward | 1 | 4.23 | 2.23 | 337 | 49.8 | 148 | 92 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 3.64 | 1.92 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 3.64 | 1.92 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 3.64 | 1.92 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 3.63 | 1.91 | — | — | — | — | — |
| aten::mm | 2048x50304, 50304x1024 | fp32 | backward | 1 | 3.6 | 1.9 | 337 | 58.7 | 174 | 108 | compute |

