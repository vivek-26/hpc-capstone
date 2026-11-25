### E4_composition: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**amp_ckpt_8bit** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 13.9 | 8.69 | 910 | 158 | 174 | 93.6 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 32 | 12.7 | 7.97 | 910 | 173 | 190 | 102 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.56 | 5.99 | 878 | 172 | 197 | 102 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.42 | 4.64 | 910 | 148 | 163 | 87.5 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.38 | 4.62 | 639 | 93.1 | 146 | 55 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.08 | 4.44 | 910 | 155 | 171 | 91.7 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.61 | 4.14 | 910 | 166 | 183 | 98.2 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 6.24 | 3.9 | 512 | 88.2 | 172 | 52.1 | compute |
| bitsandbytes::optimizer_update_8bit_blockwise | 8192x2048, 8192x2048, 8192x2048, 8192x2048, 256, 256, 65536, 65536 | fp32 | optimizer | 16 | 5.93 | 3.71 | 0.0713 | 0.0453 | 635 | 69.1 | memory |
| bitsandbytes::optimizer_update_8bit_blockwise | 2048x8192, 2048x8192, 2048x8192, 2048x8192, 256, 256, 65536, 65536 | fp32 | optimizer | 16 | 5.92 | 3.71 | 0.0713 | 0.0454 | 636 | 69.2 | memory |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.39 | 3.37 | 878 | 153 | 174 | 90.4 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 5.07 | 3.17 | 878 | 163 | 185 | 96.1 | compute |
| bitsandbytes::optimizer_update_8bit_blockwise | 50304x2048, 50304x2048, 50304x2048, 50304x2048, 256, 256, 402432, 402432 | fp32 | optimizer | 2 | 4.51 | 2.82 | 0.0713 | 0.0457 | 642 | 69.7 | memory |
| bitsandbytes::optimizer_update_8bit_blockwise | 6144x2048, 6144x2048, 6144x2048, 6144x2048, 256, 256, 49152, 49152 | fp32 | optimizer | 16 | 4.47 | 2.8 | 0.0713 | 0.045 | 632 | 68.7 | memory |
| aten::copy_ | 2048x8192, 2048x8192 | bf16 | backward | 32 | 3.58 | 2.24 | 0.1 | 0.15 | 1.5e+03 | 163 | memory |
| aten::copy_ | 8192x2048, 8192x2048 | bf16 | backward | 32 | 3.41 | 2.14 | 0.1 | 0.157 | 1.57e+03 | 171 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.28 | 2.05 | 683 | 168 | 246 | 99.1 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.27 | 2.05 | 683 | 168 | 246 | 99.2 | compute |
| aten::mm | 2048x50304, 50304x2048 | bf16 | backward | 1 | 2.72 | 1.71 | 1e+03 | 155 | 154 | 91.5 | compute |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 33 | 2.67 | 1.67 | 0.0833 | 0.0518 | 621 | 67.5 | memory |


**amp_ckpt_fused** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_fused_adamw_ |  | unknown | optimizer | 1 | 37.9 | 21.7 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 13.9 | 7.95 | 910 | 158 | 174 | 93.4 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 32 | 12.7 | 7.27 | 910 | 173 | 190 | 102 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.56 | 5.47 | 878 | 172 | 197 | 102 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.42 | 4.24 | 910 | 148 | 163 | 87.5 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.35 | 4.2 | 639 | 93.5 | 146 | 55.2 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.08 | 4.05 | 910 | 155 | 171 | 91.7 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.61 | 3.78 | 910 | 166 | 183 | 98.2 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 6.23 | 3.56 | 512 | 88.2 | 172 | 52.1 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.38 | 3.07 | 878 | 153 | 175 | 90.5 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 5.07 | 2.9 | 878 | 163 | 185 | 96.1 | compute |
| aten::copy_ | 2048x8192, 2048x8192 | bf16 | backward | 32 | 3.58 | 2.05 | 0.1 | 0.15 | 1.5e+03 | 163 | memory |
| aten::copy_ | 8192x2048, 8192x2048 | bf16 | backward | 32 | 3.42 | 1.96 | 0.1 | 0.157 | 1.57e+03 | 170 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | forward | 32 | 3.27 | 1.87 | 683 | 168 | 246 | 99.2 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.27 | 1.87 | 683 | 168 | 246 | 99.2 | compute |
| aten::mm | 2048x50304, 50304x2048 | bf16 | backward | 1 | 2.73 | 1.56 | 1e+03 | 155 | 154 | 91.3 | compute |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 33 | 2.68 | 1.53 | 0.0833 | 0.0516 | 620 | 67.3 | memory |
| aten::copy_ | 6144x2048, 6144x2048 | bf16 | backward | 32 | 2.55 | 1.45 | 0.1 | 0.158 | 1.58e+03 | 172 | memory |
| aten::mm | 2048x2048, 2048x50304 | bf16 | forward | 1 | 2.45 | 1.4 | 1e+03 | 172 | 172 | 102 | compute |
| aten::mm | 50304x2048, 2048x2048 | bf16 | backward | 1 | 2.45 | 1.4 | 1e+03 | 172 | 172 | 102 | compute |


**amp_ckpt** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.6 | 8.06 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 14 | 6.41 | 910 | 158 | 173 | 93.1 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 13.3 | 6.12 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 13.3 | 6.11 | — | — | — | — | — |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 32 | 12.8 | 5.86 | 910 | 172 | 189 | 102 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.58 | 4.4 | 878 | 172 | 196 | 102 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 9.08 | 4.17 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 9.07 | 4.17 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 9.06 | 4.16 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 9.06 | 4.16 | — | — | — | — | — |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.45 | 3.42 | 910 | 148 | 162 | 87.2 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.35 | 3.38 | 639 | 93.5 | 146 | 55.2 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.11 | 3.26 | 910 | 155 | 170 | 91.4 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.64 | 3.05 | 910 | 166 | 182 | 97.9 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | forward | 32 | 6.24 | 2.86 | 512 | 88.2 | 172 | 52.1 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.4 | 2.48 | 878 | 153 | 174 | 90.2 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 5.1 | 2.34 | 878 | 162 | 184 | 95.6 | compute |
| aten::copy_ | 2048x8192, 2048x8192 | bf16 | backward | 32 | 3.58 | 1.65 | 0.1 | 0.15 | 1.5e+03 | 163 | memory |
| aten::copy_ | 8192x2048, 8192x2048 | bf16 | backward | 32 | 3.42 | 1.57 | 0.1 | 0.157 | 1.57e+03 | 170 | memory |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.28 | 1.51 | 683 | 167 | 245 | 98.9 | compute |


**pure_ckpt_fused** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::_fused_adamw_ |  | unknown | optimizer | 1 | 36.5 | 24.5 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 13.9 | 9.31 | 910 | 158 | 174 | 93.5 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 12.8 | 8.56 | 910 | 172 | 189 | 102 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.6 | 6.44 | 878 | 172 | 196 | 101 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.41 | 4.97 | 910 | 148 | 163 | 87.6 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.3 | 4.89 | 639 | 94.1 | 147 | 55.6 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.05 | 4.72 | 910 | 156 | 171 | 92.2 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 6.63 | 4.45 | 910 | 166 | 182 | 97.9 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 6.2 | 4.16 | 512 | 88.7 | 173 | 52.4 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 5.39 | 3.62 | 878 | 153 | 174 | 90.3 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 5.03 | 3.37 | 878 | 164 | 187 | 96.8 | compute |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.33 | 2.23 | 683 | 165 | 242 | 97.5 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.27 | 2.19 | 683 | 168 | 246 | 99.3 | compute |
| aten::mm | 2048x50304, 50304x2048 | bf16 | backward | 1 | 2.72 | 1.82 | 1e+03 | 155 | 155 | 91.7 | compute |
| aten::mm | 2048x2048, 2048x50304 | bf16 | forward | 1 | 2.45 | 1.65 | 1e+03 | 172 | 171 | 102 | compute |
| aten::mm | 50304x2048, 2048x2048 | bf16 | backward | 1 | 2.45 | 1.64 | 1e+03 | 172 | 172 | 102 | compute |
| aten::cat | list[2] | TensorList | forward | 130 | 1.81 | 1.21 | 0.103 | 0.13 | 1.26e+03 | 137 | memory |
| aten::_log_softmax_backward_data | 2048x50304, 2048x50304 | fp32 | backward | 1 | 1.7 | 1.14 | 0.0833 | 0.0605 | 726 | 79 | memory |
| aten::gelu_backward | 1x2048x8192, 1x2048x8192 | bf16 | backward | 16 | 1.66 | 1.11 | 0.167 | 0.162 | 972 | 106 | memory |
| aten::gelu | 1x2048x8192 | bf16 | backward | 32 | 1.14 | 0.763 | 0.25 | 0.472 | 1.89e+03 | 205 | memory |

