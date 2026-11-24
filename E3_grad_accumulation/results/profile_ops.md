### E3_grad_accumulation: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**mb1** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 192 | 83.7 | 8.59 | 910 | 158 | 173 | 94.3 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 192 | 78 | 8.01 | 910 | 169 | 186 | 101 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 192 | 58.7 | 6.03 | 878 | 168 | 192 | 101 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 96 | 45 | 4.62 | 639 | 91.7 | 143 | 54.8 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 96 | 44.7 | 4.6 | 910 | 147 | 162 | 88.2 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 96 | 42.8 | 4.4 | 910 | 154 | 169 | 92.2 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 96 | 40.4 | 4.15 | 910 | 163 | 179 | 97.7 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | forward | 192 | 38.4 | 3.95 | 512 | 85.9 | 168 | 51.4 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 96 | 32.7 | 3.36 | 878 | 151 | 172 | 90.5 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 96 | 30.7 | 3.15 | 878 | 161 | 184 | 96.4 | compute |
| aten::copy_ | 2048x8192, 2048x8192 | bf16 | backward | 192 | 21.5 | 2.2 | 0.1 | 0.15 | 1.5e+03 | 163 | memory |
| aten::copy_ | 8192x2048, 8192x2048 | bf16 | backward | 192 | 20.5 | 2.11 | 0.1 | 0.157 | 1.57e+03 | 171 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | forward | 192 | 20.2 | 2.08 | 683 | 163 | 239 | 97.6 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 192 | 20.1 | 2.06 | 683 | 164 | 241 | 98.4 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.6 | 1.8 | — | — | — | — | — |
| aten::add_ | 2048x8192, 2048x8192 | fp32 | backward | 80 | 17.4 | 1.79 | 0.0833 | 0.0772 | 926 | 101 | memory |
| aten::add_ | 8192x2048, 8192x2048 | fp32 | backward | 80 | 17.4 | 1.78 | 0.0833 | 0.0773 | 928 | 101 | memory |
| aten::mm | 2048x50304, 50304x2048 | bf16 | backward | 6 | 16.5 | 1.7 | 1e+03 | 153 | 153 | 91.7 | compute |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 198 | 15.5 | 1.59 | 0.0833 | 0.0536 | 644 | 70 | memory |
| aten::copy_ | 6144x2048, 6144x2048 | bf16 | backward | 192 | 15.3 | 1.57 | 0.1 | 0.158 | 1.58e+03 | 172 | memory |


**mb6** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aten::addmm | 8192, 12288x2048, 2048x8192 | bf16 | backward | 32 | 77.8 | 9.09 | 1.45e+03 | 170 | 117 | 101 | compute |
| aten::addmm | 6144, 12288x2048, 2048x6144 | bf16 | backward | 32 | 58.5 | 6.84 | 1.37e+03 | 169 | 124 | 101 | compute |
| aten::mm | 12288x8192, 8192x2048 | bf16 | backward | 16 | 43.5 | 5.08 | 1.45e+03 | 152 | 105 | 90.7 | compute |
| aten::mm | 2048x12288, 12288x8192 | bf16 | backward | 16 | 43.3 | 5.05 | 1.45e+03 | 152 | 105 | 91.2 | compute |
| aten::mm | 8192x12288, 12288x2048 | bf16 | backward | 16 | 42.8 | 5 | 1.45e+03 | 154 | 107 | 92.2 | compute |
| aten::_flash_attention_backward | 6x2048x8x256, 6x2048x8x256, 6x2048x8x256, 6x2048x8x256, 6x2048x8x256, 6x8x2048, 2 | bf16 | backward | 16 | 42.7 | 4.99 | 639 | 96.5 | 151 | 57.7 | compute |
| aten::mm | 12288x2048, 2048x8192 | bf16 | backward | 16 | 38.8 | 4.53 | 1.45e+03 | 170 | 118 | 102 | compute |
| aten::addmm | 2048, 12288x8192, 8192x2048 | bf16 | forward | 16 | 38.6 | 4.51 | 1.45e+03 | 171 | 118 | 102 | compute |
| aten::mm | 12288x6144, 6144x2048 | bf16 | backward | 16 | 32.7 | 3.81 | 1.37e+03 | 152 | 111 | 90.6 | compute |
| aten::mm | 6144x12288, 12288x2048 | bf16 | backward | 16 | 32.3 | 3.77 | 1.37e+03 | 153 | 112 | 91.7 | compute |
| aten::_flash_attention_forward | 6x2048x8x256, 6x2048x8x256, 6x2048x8x256 | bf16 | backward | 32 | 25.6 | 2.99 | 512 | 129 | 251 | 77 | compute |
| aten::addmm | 2048, 12288x2048, 2048x2048 | bf16 | backward | 32 | 19.9 | 2.32 | 945 | 166 | 176 | 99.2 | compute |
| aten::native_layer_norm_backward | 6x2048x2048, 6x2048x2048, 6x2048x1, 6x2048x1, 2048, 2048 | fp32 | backward | 33 | 19.7 | 2.31 | 0.0833 | 0.0421 | 505 | 54.9 | memory |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.6 | 2.05 | — | — | — | — | — |
| aten::mm | 50304x12288, 12288x2048 | bf16 | backward | 1 | 14.8 | 1.73 | 1.7e+03 | 171 | 101 | 102 | compute |
| aten::mm | 12288x2048, 2048x50304 | bf16 | forward | 1 | 14.7 | 1.72 | 1.7e+03 | 172 | 101 | 103 | compute |
| aten::mm | 12288x50304, 50304x2048 | bf16 | backward | 1 | 14.7 | 1.71 | 1.7e+03 | 173 | 102 | 103 | compute |
| aten::cat | list[2] | TensorList | backward | 130 | 14 | 1.64 | 0.103 | 0.101 | 977 | 106 | memory |
| aten::native_layer_norm | 6x2048x2048, 2048, 2048 | fp32 | forward | 65 | 14 | 1.63 | 0.125 | 0.117 | 937 | 102 | memory |
| aten::gelu | 6x2048x8192 | bf16 | backward | 32 | 13.4 | 1.56 | 0.25 | 0.241 | 965 | 105 | memory |

