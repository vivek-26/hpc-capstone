### E1_precision: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**bf16_amp** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 7.05 | 7.95 | — | — | — | — | — |
| aten::_flash_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048, 2 | bf16 | backward | 24 | 6.11 | 6.89 | 638 | 84.3 | 132 | 50.6 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 5.35 | 6.03 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 5.34 | 6.02 | — | — | — | — | — |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 3.64 | 4.11 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 3.64 | 4.1 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 3.64 | 4.1 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 3.63 | 4.1 | — | — | — | — | — |
| aten::_flash_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | bf16 | forward | 24 | 2.77 | 3.12 | 512 | 74.5 | 146 | 44.7 | compute |
| aten::addmm | 1024, 2048x4096, 4096x1024 | bf16 | forward | 24 | 2.65 | 2.99 | 585 | 155 | 266 | 93.3 | compute |
| aten::addmm | 4096, 2048x1024, 1024x4096 | bf16 | forward | 24 | 2.55 | 2.88 | 585 | 162 | 276 | 97 | compute |
| aten::mm | 2048x1024, 1024x4096 | bf16 | backward | 24 | 2.54 | 2.87 | 585 | 162 | 277 | 97.4 | compute |
| aten::mm | 2048x4096, 4096x1024 | bf16 | backward | 24 | 2.49 | 2.8 | 585 | 166 | 283 | 99.6 | compute |
| aten::mm | 1024x2048, 2048x4096 | bf16 | backward | 24 | 2.46 | 2.77 | 585 | 168 | 286 | 101 | compute |
| aten::mm | 4096x2048, 2048x1024 | bf16 | backward | 24 | 2.46 | 2.77 | 585 | 168 | 287 | 101 | compute |
| aten::mm | 3072x2048, 2048x1024 | bf16 | backward | 24 | 2.09 | 2.35 | 559 | 148 | 265 | 89 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | bf16 | forward | 24 | 1.95 | 2.19 | 558 | 159 | 284 | 95.4 | compute |
| aten::mm | 2048x3072, 3072x1024 | bf16 | backward | 24 | 1.9 | 2.14 | 559 | 163 | 291 | 97.7 | compute |
| aten::_log_softmax_backward_data | 2048x50304, 2048x50304 | fp32 | backward | 1 | 1.7 | 1.92 | 0.0833 | 0.0605 | 726 | 78.9 | memory |
| aten::mm | 2048x50304, 50304x1024 | bf16 | backward | 1 | 1.38 | 1.55 | 674 | 153 | 227 | 91.9 | compute |


**bf16_master** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 7.05 | 8.08 | — | — | — | — | — |
| aten::_flash_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048, 2 | bf16 | backward | 24 | 6.05 | 6.94 | 638 | 85.1 | 134 | 51.1 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 5.35 | 6.14 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 5.35 | 6.13 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 3.64 | 4.17 | — | — | — | — | — |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 3.64 | 4.17 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 3.63 | 4.16 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 3.63 | 4.16 | — | — | — | — | — |
| aten::_flash_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | bf16 | forward | 24 | 2.74 | 3.15 | 512 | 75.1 | 147 | 45.1 | compute |
| aten::addmm | 1024, 2048x4096, 4096x1024 | bf16 | forward | 24 | 2.65 | 3.04 | 585 | 156 | 266 | 93.4 | compute |
| aten::addmm | 4096, 2048x1024, 1024x4096 | bf16 | forward | 24 | 2.57 | 2.95 | 585 | 160 | 274 | 96.1 | compute |
| aten::mm | 2048x1024, 1024x4096 | bf16 | backward | 24 | 2.54 | 2.91 | 585 | 162 | 277 | 97.5 | compute |
| aten::mm | 2048x4096, 4096x1024 | bf16 | backward | 24 | 2.48 | 2.84 | 585 | 166 | 284 | 99.8 | compute |
| aten::mm | 1024x2048, 2048x4096 | bf16 | backward | 24 | 2.45 | 2.81 | 585 | 168 | 287 | 101 | compute |
| aten::mm | 4096x2048, 2048x1024 | bf16 | backward | 24 | 2.45 | 2.81 | 585 | 168 | 288 | 101 | compute |
| aten::mm | 3072x2048, 2048x1024 | bf16 | backward | 24 | 2.08 | 2.39 | 559 | 149 | 266 | 89.2 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | bf16 | forward | 24 | 1.96 | 2.25 | 558 | 158 | 282 | 94.6 | compute |
| aten::mm | 2048x3072, 3072x1024 | bf16 | backward | 24 | 1.9 | 2.18 | 559 | 163 | 292 | 97.8 | compute |
| aten::_log_softmax_backward_data | 2048x50304, 2048x50304 | fp32 | backward | 1 | 1.7 | 1.95 | 0.0833 | 0.0605 | 726 | 78.9 | memory |
| aten::mm | 2048x50304, 50304x1024 | bf16 | backward | 1 | 1.37 | 1.57 | 674 | 154 | 228 | 92.4 | compute |


**bf16_pure** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_flash_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048, 2 | bf16 | backward | 24 | 6.06 | 9.24 | 638 | 85.1 | 133 | 51.1 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 3.58 | 5.46 | — | — | — | — | — |
| aten::_flash_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | bf16 | forward | 24 | 2.8 | 4.26 | 512 | 73.8 | 144 | 44.3 | compute |
| aten::addmm | 1024, 2048x4096, 4096x1024 | bf16 | forward | 24 | 2.7 | 4.12 | 585 | 153 | 261 | 91.6 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 2.7 | 4.12 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 2.69 | 4.11 | — | — | — | — | — |
| aten::addmm | 4096, 2048x1024, 1024x4096 | bf16 | forward | 24 | 2.62 | 4 | 585 | 157 | 269 | 94.3 | compute |
| aten::mm | 2048x1024, 1024x4096 | bf16 | backward | 24 | 2.54 | 3.87 | 585 | 162 | 278 | 97.5 | compute |
| aten::mm | 2048x4096, 4096x1024 | bf16 | backward | 24 | 2.48 | 3.78 | 585 | 166 | 284 | 99.8 | compute |
| aten::mm | 1024x2048, 2048x4096 | bf16 | backward | 24 | 2.45 | 3.75 | 585 | 168 | 287 | 101 | compute |
| aten::mm | 4096x2048, 2048x1024 | bf16 | backward | 24 | 2.45 | 3.74 | 585 | 168 | 287 | 101 | compute |
| aten::mm | 3072x2048, 2048x1024 | bf16 | backward | 24 | 2.09 | 3.19 | 559 | 148 | 265 | 88.9 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | bf16 | forward | 24 | 2 | 3.05 | 558 | 155 | 277 | 92.9 | compute |
| aten::mm | 2048x3072, 3072x1024 | bf16 | backward | 24 | 1.9 | 2.9 | 559 | 163 | 292 | 97.8 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 1.85 | 2.82 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 1.85 | 2.82 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 1.84 | 2.8 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 1.84 | 2.8 | — | — | — | — | — |
| aten::_log_softmax_backward_data | 2048x50304, 2048x50304 | fp32 | backward | 1 | 1.7 | 2.6 | 0.0833 | 0.0605 | 726 | 79 | memory |
| aten::mm | 2048x50304, 50304x1024 | bf16 | backward | 1 | 1.37 | 2.09 | 674 | 154 | 229 | 92.5 | compute |


**fp16_amp** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 7.05 | 7.59 | — | — | — | — | — |
| aten::_flash_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048, 2 | fp16 | backward | 24 | 6.13 | 6.6 | 638 | 84.1 | 132 | 51.2 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 5.35 | 5.76 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 5.35 | 5.76 | — | — | — | — | — |
| aten::_amp_foreach_non_finite_check_and_unscale_ |  | unknown | optimizer | 1 | 3.65 | 3.93 | — | — | — | — | — |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 3.64 | 3.92 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 3.64 | 3.92 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 3.64 | 3.92 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 3.63 | 3.91 | — | — | — | — | — |
| aten::_flash_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | fp16 | forward | 24 | 2.78 | 3 | 512 | 74.1 | 145 | 45.1 | compute |
| aten::mm | 2048x4096, 4096x1024 | fp16 | backward | 24 | 2.67 | 2.88 | 585 | 154 | 263 | 93.9 | compute |
| aten::addmm | 1024, 2048x4096, 4096x1024 | fp16 | forward | 24 | 2.64 | 2.85 | 585 | 156 | 266 | 94.9 | compute |
| aten::mm | 1024x2048, 2048x4096 | fp16 | backward | 24 | 2.61 | 2.81 | 585 | 158 | 270 | 96.1 | compute |
| aten::mm | 4096x2048, 2048x1024 | fp16 | backward | 24 | 2.59 | 2.79 | 585 | 159 | 272 | 96.8 | compute |
| aten::addmm | 4096, 2048x1024, 1024x4096 | fp16 | forward | 24 | 2.57 | 2.77 | 585 | 160 | 274 | 97.7 | compute |
| aten::mm | 2048x1024, 1024x4096 | fp16 | backward | 24 | 2.56 | 2.76 | 585 | 161 | 275 | 98.1 | compute |
| aten::mm | 2048x3072, 3072x1024 | fp16 | backward | 24 | 2.02 | 2.18 | 559 | 153 | 274 | 93.2 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | fp16 | forward | 24 | 1.96 | 2.11 | 558 | 158 | 282 | 96 | compute |
| aten::mm | 3072x2048, 2048x1024 | fp16 | backward | 24 | 1.94 | 2.09 | 559 | 160 | 286 | 97.1 | compute |
| aten::_log_softmax_backward_data | 2048x50304, 2048x50304 | fp32 | backward | 1 | 1.7 | 1.83 | 0.0833 | 0.0605 | 726 | 78.9 | memory |


**fp32** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_efficient_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048 | fp32 | backward | 24 | 38.9 | 20.1 | 319 | 13.2 | 41.4 | 24.4 | compute |
| aten::_efficient_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | fp32 | forward | 24 | 14.6 | 7.56 | 256 | 14.1 | 55.1 | 26 | compute |
| aten::addmm | 1024, 2048x4096, 4096x1024 | fp32 | forward | 24 | 10.2 | 5.3 | 293 | 40.2 | 138 | 74.2 | compute |
| aten::addmm | 4096, 2048x1024, 1024x4096 | fp32 | forward | 24 | 9.34 | 4.83 | 292 | 44.1 | 151 | 81.4 | compute |
| aten::mm | 2048x1024, 1024x4096 | fp32 | backward | 24 | 8.31 | 4.3 | 293 | 49.6 | 170 | 91.6 | compute |
| aten::mm | 2048x4096, 4096x1024 | fp32 | backward | 24 | 7.79 | 4.03 | 293 | 52.9 | 181 | 97.6 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | fp32 | forward | 24 | 7.46 | 3.86 | 279 | 41.5 | 149 | 76.5 | compute |
| aten::mm | 1024x2048, 2048x4096 | fp32 | backward | 24 | 7.22 | 3.74 | 293 | 57.1 | 195 | 105 | compute |
| aten::mm | 2048x3072, 3072x1024 | fp32 | backward | 24 | 7.18 | 3.71 | 279 | 43.1 | 154 | 79.5 | compute |
| aten::mm | 4096x2048, 2048x1024 | fp32 | backward | 24 | 7.09 | 3.67 | 293 | 58.2 | 199 | 107 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 7.05 | 3.65 | — | — | — | — | — |
| aten::mm | 3072x2048, 2048x1024 | fp32 | backward | 24 | 6.35 | 3.28 | 279 | 48.7 | 174 | 89.9 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 5.35 | 2.77 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 5.35 | 2.77 | — | — | — | — | — |
| aten::mm | 2048x1024, 1024x50304 | fp32 | forward | 1 | 4.39 | 2.27 | 337 | 48 | 143 | 88.6 | compute |
| aten::mm | 2048x50304, 50304x1024 | fp32 | backward | 1 | 3.66 | 1.89 | 337 | 57.7 | 171 | 106 | compute |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 3.64 | 1.88 | — | — | — | — | — |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 3.64 | 1.88 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 3.64 | 1.88 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 3.63 | 1.88 | — | — | — | — | — |


**fp32_tf32** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_efficient_attention_backward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x2048x16x64, 1x16x2048 | fp32 | backward | 24 | 37.3 | 23.9 | 319 | 13.8 | 43.2 | 15.9 | compute |
| aten::_efficient_attention_forward | 1x2048x16x64, 1x2048x16x64, 1x2048x16x64 | fp32 | forward | 24 | 14.2 | 9.1 | 256 | 14.5 | 56.7 | 16.8 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 7.05 | 4.52 | — | — | — | — | — |
| aten::addmm | 1024, 2048x4096, 4096x1024 | fp32 | forward | 24 | 5.49 | 3.52 | 293 | 75.1 | 257 | 86.7 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 5.36 | 3.43 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 5.34 | 3.42 | — | — | — | — | — |
| aten::mm | 2048x1024, 1024x4096 | fp32 | backward | 24 | 5.27 | 3.37 | 293 | 78.3 | 268 | 90.4 | compute |
| aten::addmm | 4096, 2048x1024, 1024x4096 | fp32 | forward | 24 | 5.24 | 3.36 | 292 | 78.6 | 269 | 90.8 | compute |
| aten::addmm | 3072, 2048x1024, 1024x3072 | fp32 | forward | 24 | 5.14 | 3.3 | 279 | 60.1 | 215 | 69.4 | compute |
| aten::mm | 1024x2048, 2048x4096 | fp32 | backward | 24 | 5 | 3.2 | 293 | 82.5 | 282 | 95.3 | compute |
| aten::mm | 4096x2048, 2048x1024 | fp32 | backward | 24 | 4.99 | 3.2 | 293 | 82.7 | 283 | 95.5 | compute |
| aten::mm | 2048x4096, 4096x1024 | fp32 | backward | 24 | 4.96 | 3.18 | 293 | 83.1 | 284 | 96 | compute |
| aten::mm | 3072x2048, 2048x1024 | fp32 | backward | 24 | 4.94 | 3.16 | 279 | 62.6 | 224 | 72.4 | compute |
| aten::mm | 2048x3072, 3072x1024 | fp32 | backward | 24 | 3.75 | 2.4 | 279 | 82.5 | 295 | 95.3 | compute |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 3.64 | 2.33 | — | — | — | — | — |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 3.64 | 2.33 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 3.64 | 2.33 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 3.63 | 2.33 | — | — | — | — | — |
| aten::mm | 50304x2048, 2048x1024 | fp32 | backward | 1 | 2.62 | 1.68 | 337 | 80.4 | 239 | 92.9 | compute |
| aten::mm | 2048x1024, 1024x50304 | fp32 | forward | 1 | 2.61 | 1.67 | 337 | 80.9 | 240 | 93.5 | compute |

