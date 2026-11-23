### E2_checkpointing: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**attn** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.6 | 8.64 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 13.7 | 6.76 | 910 | 160 | 176 | 93.4 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 13.3 | 6.56 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 13.3 | 6.55 | — | — | — | — | — |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.6 | 4.72 | 878 | 172 | 196 | 100 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 9.08 | 4.47 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 9.08 | 4.47 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 9.07 | 4.46 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 9.06 | 4.46 | — | — | — | — | — |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.37 | 3.62 | 639 | 93.3 | 146 | 54.5 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.28 | 3.58 | 910 | 151 | 166 | 88.2 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 6.98 | 3.44 | 910 | 157 | 173 | 91.9 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.61 | 3.25 | 910 | 166 | 183 | 97.2 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 16 | 6.37 | 3.14 | 910 | 173 | 190 | 101 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 6.28 | 3.09 | 512 | 87.5 | 171 | 51.1 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.38 | 2.65 | 878 | 153 | 175 | 89.5 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 5 | 2.46 | 878 | 165 | 188 | 96.4 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.27 | 1.61 | 683 | 168 | 246 | 98.1 | compute |
| aten::mm | 2048x50304, 50304x2048 | bf16 | backward | 1 | 2.68 | 1.32 | 1e+03 | 157 | 157 | 91.9 | compute |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 33 | 2.67 | 1.31 | 0.0833 | 0.0519 | 623 | 67.7 | memory |


**full** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.6 | 8.09 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 13.6 | 6.29 | 910 | 161 | 177 | 94.2 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 13.3 | 6.14 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 13.3 | 6.14 | — | — | — | — | — |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 12.7 | 5.87 | 910 | 173 | 190 | 101 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.59 | 4.42 | 878 | 172 | 196 | 100 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 9.1 | 4.19 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 9.08 | 4.18 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 9.07 | 4.18 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 9.07 | 4.18 | — | — | — | — | — |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.37 | 3.4 | 639 | 93.3 | 146 | 54.5 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.28 | 3.35 | 910 | 151 | 166 | 88.2 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7 | 3.23 | 910 | 157 | 173 | 91.7 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.59 | 3.04 | 910 | 167 | 183 | 97.4 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | forward | 32 | 6.28 | 2.89 | 512 | 87.5 | 171 | 51.1 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.37 | 2.47 | 878 | 154 | 175 | 89.7 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 4.99 | 2.3 | 878 | 165 | 188 | 96.5 | compute |
| aten::copy_ | 2048x8192, 2048x8192 | bf16 | backward | 32 | 3.58 | 1.65 | 0.1 | 0.15 | 1.5e+03 | 163 | memory |
| aten::copy_ | 8192x2048, 8192x2048 | bf16 | backward | 32 | 3.41 | 1.57 | 0.1 | 0.157 | 1.57e+03 | 171 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | forward | 32 | 3.3 | 1.52 | 683 | 167 | 244 | 97.3 | compute |


**none** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.6 | 9.15 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 13.8 | 7.18 | 910 | 160 | 175 | 93.2 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 13.3 | 6.95 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 13.3 | 6.94 | — | — | — | — | — |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 9.09 | 4.74 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 9.07 | 4.73 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 9.06 | 4.72 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 9.06 | 4.72 | — | — | — | — | — |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.41 | 3.86 | 639 | 92.7 | 145 | 54.2 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.32 | 3.81 | 910 | 150 | 165 | 87.7 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.05 | 3.67 | 910 | 156 | 171 | 91.1 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.62 | 3.45 | 910 | 166 | 182 | 97 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 16 | 6.39 | 3.33 | 910 | 172 | 189 | 101 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.38 | 2.81 | 878 | 153 | 175 | 89.4 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 4.99 | 2.6 | 878 | 165 | 188 | 96.5 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | forward | 16 | 4.81 | 2.51 | 878 | 172 | 195 | 100 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.29 | 1.72 | 683 | 167 | 244 | 97.5 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | forward | 16 | 3.14 | 1.64 | 512 | 87.4 | 171 | 51 | compute |
| aten::mm | 2048x50304, 50304x2048 | bf16 | backward | 1 | 2.7 | 1.41 | 1e+03 | 157 | 156 | 91.4 | compute |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 33 | 2.65 | 1.38 | 0.0833 | 0.0523 | 628 | 68.2 | memory |

