### E6_interconnect: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**ddp_p4** (ceilings: calibrated; 97% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | list[1] | TensorList | backward | 51 | 42.5 | 19.3 | 0.125 | 0.0238 | 190 | 10.8 | memory |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 9.74 | 4.41 | — | — | — | — | — |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.62 | 4.36 | 878 | 171 | 195 | 63.6 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 9.08 | 4.11 | 910 | 242 | 266 | 89.9 | compute |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 8.98 | 4.07 | 910 | 245 | 269 | 90.8 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 8.35 | 3.78 | 639 | 82.3 | 129 | 30.5 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 8.32 | 3.77 | 910 | 132 | 145 | 49 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 7.55 | 3.42 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 7.52 | 3.41 | — | — | — | — | — |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 5.85 | 2.65 | 512 | 94 | 184 | 34.9 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 5.43 | 2.46 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 5.34 | 2.42 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 5.33 | 2.42 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 5.31 | 2.41 | — | — | — | — | — |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 5.13 | 2.32 | 910 | 214 | 235 | 79.5 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 4.81 | 2.18 | 878 | 171 | 195 | 63.6 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 4.54 | 2.06 | 910 | 242 | 266 | 89.9 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.71 | 1.68 | 683 | 148 | 217 | 55 | compute |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.61 | 1.63 | 683 | 152 | 223 | 56.6 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 3.44 | 1.56 | 878 | 240 | 273 | 89 | compute |


**fsdp_full_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 12589568 | bf16 | forward | 32 | 57.6 | 23.8 | 0.25 | 0.00699 | 28 | 1.59 | memory |
| record_param_comms | 50358272 | fp32 | backward | 16 | 22.1 | 9.13 | 0.125 | 0.0365 | 292 | 16.6 | memory |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 32 | 12.1 | 5 | 910 | 182 | 200 | 67.4 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 11.5 | 4.77 | 878 | 143 | 163 | 53 | compute |
| record_param_comms | 51512320 | bf16 | backward | 2 | 9.15 | 3.78 | 0.25 | 0.0113 | 45 | 2.56 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 9.02 | 3.73 | 910 | 244 | 268 | 90.4 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 7.83 | 3.24 | 512 | 70.2 | 137 | 26 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.78 | 3.22 | 639 | 88.3 | 138 | 32.7 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 7.63 | 3.15 | 910 | 144 | 158 | 53.5 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 5.15 | 2.13 | 910 | 214 | 235 | 79.2 | compute |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | backward | 32 | 5.11 | 2.11 | 0.125 | 0.316 | 2.53e+03 | 144 | memory |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 4.8 | 1.99 | 878 | 172 | 196 | 63.7 | compute |
| aten::cat | list[2] | TensorList | backward | 130 | 4.72 | 1.95 | 0.103 | 0.0498 | 484 | 27.5 | memory |
| aten::_foreach_copy_ | list[12], list[12] | TensorList | backward | 64 | 4.58 | 1.89 | 0.0357 | 0.0586 | 1.64e+03 | 93.3 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | forward | 32 | 4.36 | 1.8 | 683 | 126 | 185 | 46.8 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 4.28 | 1.77 | 910 | 257 | 282 | 95.2 | compute |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 16 | 4.19 | 1.73 | 0.0833 | 0.192 | 2.31e+03 | 131 | memory |
| aten::copy_ | 1x2048x2048, 1x2048x2048 | fp32 | backward | 98 | 3.54 | 1.46 | 0.1 | 0.116 | 1.16e+03 | 66.1 | memory |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.42 | 1.41 | 683 | 161 | 236 | 59.7 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 3.41 | 1.41 | 878 | 241 | 275 | 89.6 | compute |


**fsdp_grad_op_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 50358272 | fp32 | backward | 16 | 17.5 | 10.5 | 0.125 | 0.0459 | 367 | 20.9 | memory |
| record_param_comms | 12589568 | bf16 | forward | 16 | 14.9 | 8.95 | 0.25 | 0.0135 | 54.1 | 3.08 | memory |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 9.6 | 5.77 | 910 | 229 | 252 | 85 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.44 | 5.67 | 878 | 175 | 199 | 64.8 | compute |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 8.96 | 5.38 | 910 | 245 | 269 | 91 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.78 | 4.67 | 639 | 88.4 | 138 | 32.8 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 5.96 | 3.58 | 512 | 92.2 | 180 | 34.2 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 5.45 | 3.28 | 910 | 202 | 221 | 74.8 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 5.25 | 3.16 | 910 | 209 | 230 | 77.6 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 4.81 | 2.89 | 878 | 172 | 196 | 63.7 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 4.3 | 2.58 | 910 | 255 | 281 | 94.8 | compute |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 16 | 4.21 | 2.53 | 0.0833 | 0.191 | 2.3e+03 | 131 | memory |
| aten::cat | list[2] | TensorList | backward | 130 | 3.82 | 2.3 | 0.103 | 0.0615 | 597 | 34 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.72 | 2.24 | 683 | 148 | 216 | 54.8 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 3.42 | 2.05 | 878 | 241 | 275 | 89.5 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.42 | 2.05 | 683 | 161 | 236 | 59.7 | compute |
| record_param_comms | 206049280 | fp32 | backward | 1 | 3.1 | 1.86 | 0.125 | 0.0664 | 531 | 30.2 | memory |
| aten::copy_ | 1x2048x2048, 1x2048x2048 | fp32 | backward | 98 | 2.78 | 1.67 | 0.1 | 0.148 | 1.48e+03 | 84.1 | memory |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 2.45 | 1.47 | — | — | — | — | — |
| aten::mul | 1x8x2048x64, 1x1x2048x64 | bf16 | backward | 192 | 2.29 | 1.38 | 0.235 | 0.0878 | 373 | 21.2 | memory |


**fsdp_offload_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms |  | unknown | other | 1 | 52.9 | 12.6 | — | — | — | — | — |
| aten::copy_ | 4194304, 4194304 | fp32 | backward | 64 | 51 | 12.1 | 0.0833 | 0.00526 | 63.2 | 3.59 | memory |
| record_param_comms | 50358272 | fp32 | backward | 16 | 45.4 | 10.8 | 0.125 | 0.0178 | 142 | 8.08 | memory |
| record_param_comms | 12589568 | bf16 | backward | 32 | 39.1 | 9.29 | 0.25 | 0.0103 | 41.2 | 2.34 | memory |
| aten::copy_ | 3145728, 3145728 | fp32 | backward | 32 | 19.1 | 4.53 | 0.0833 | 0.00528 | 63.3 | 3.6 | memory |
| aten::copy_ | 25755648, 25755648 | fp32 | forward | 4 | 17.5 | 4.16 | 0.0833 | 0.00588 | 70.6 | 4.01 | memory |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 11.3 | 2.69 | 910 | 195 | 214 | 72.2 | compute |
| aten::copy_ | 2048x2048, 2048x2048 | fp32 | backward | 16 | 11.2 | 2.67 | 0.0833 | 0.00597 | 71.6 | 4.07 | memory |
| aten::copy_ | 512x8192, 512x8192 | fp32 | backward | 16 | 11.1 | 2.64 | 0.0833 | 0.00604 | 72.5 | 4.12 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 10.5 | 2.5 | 910 | 209 | 229 | 77.5 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.7 | 2.31 | 878 | 170 | 194 | 63 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 9.38 | 2.23 | 639 | 73.3 | 115 | 27.2 | compute |
| aten::copy_ | 1536x2048, 1536x2048 | fp32 | backward | 16 | 8.77 | 2.08 | 0.0833 | 0.00574 | 68.9 | 3.92 | memory |
| aten::copy_ | 12576x2048, 12576x2048 | fp32 | backward | 2 | 8.26 | 1.96 | 0.0833 | 0.00623 | 74.8 | 4.25 | memory |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 6.89 | 1.64 | 910 | 159 | 175 | 59.2 | compute |
| aten::copy_ | 1048576, 1048576 | fp32 | backward | 32 | 6.82 | 1.62 | 0.0833 | 0.00492 | 59 | 3.36 | memory |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 6.57 | 1.56 | 512 | 83.7 | 163 | 31 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 5.4 | 1.28 | 878 | 153 | 174 | 56.7 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 5.3 | 1.26 | 910 | 207 | 228 | 76.9 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 5.09 | 1.21 | 910 | 216 | 237 | 80.1 | compute |


**gb8_ddp_p4** (ceilings: calibrated; 96% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | list[1] | TensorList | backward | 51 | 128 | 29.6 | 0.125 | 0.00792 | 63.4 | 3.6 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 64 | 19.5 | 4.51 | 910 | 226 | 248 | 83.9 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 64 | 19.2 | 4.46 | 910 | 229 | 251 | 84.8 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 32 | 16.9 | 3.91 | 639 | 81.4 | 127 | 30.2 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 64 | 15.8 | 3.65 | 878 | 209 | 239 | 77.7 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 32 | 12.4 | 2.86 | 910 | 178 | 195 | 66 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 64 | 12 | 2.78 | 512 | 91.6 | 179 | 34 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 32 | 10.3 | 2.38 | 910 | 214 | 235 | 79.4 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 32 | 9.8 | 2.27 | 878 | 168 | 192 | 62.4 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 9.72 | 2.25 | — | — | — | — | — |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 32 | 9.68 | 2.24 | 910 | 227 | 250 | 84.3 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 7.57 | 1.76 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 7.49 | 1.74 | — | — | — | — | — |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 32 | 7.43 | 1.72 | 878 | 222 | 253 | 82.3 | compute |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 64 | 7.24 | 1.68 | 683 | 152 | 222 | 56.3 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 64 | 7.02 | 1.63 | 683 | 157 | 230 | 58.1 | compute |
| aten::cat | list[2] | TensorList | backward | 260 | 6.13 | 1.42 | 0.103 | 0.0767 | 745 | 42.4 | memory |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 66 | 5.95 | 1.38 | 0.0833 | 0.0465 | 558 | 31.8 | memory |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 5.42 | 1.26 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 5.35 | 1.24 | — | — | — | — | — |


**gb8_fsdp_full_p4** (ceilings: calibrated; 97% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 12589568 | bf16 | forward | 64 | 82.8 | 19.6 | 0.25 | 0.00974 | 38.9 | 2.21 | memory |
| record_param_comms | 50358272 | fp32 | backward | 16 | 37.8 | 8.95 | 0.125 | 0.0213 | 170 | 9.69 | memory |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 64 | 22.7 | 5.38 | 910 | 194 | 213 | 71.8 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 64 | 19.3 | 4.57 | 878 | 171 | 195 | 63.3 | compute |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 64 | 19.2 | 4.55 | 910 | 229 | 252 | 85 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 32 | 15.7 | 3.72 | 639 | 87.5 | 137 | 32.5 | compute |
| record_param_comms | 51512320 | bf16 | backward | 4 | 14.6 | 3.45 | 0.25 | 0.0141 | 56.5 | 3.22 | memory |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 64 | 13.8 | 3.27 | 512 | 79.7 | 156 | 29.6 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 32 | 13 | 3.07 | 910 | 170 | 186 | 62.9 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 32 | 11.5 | 2.73 | 910 | 191 | 210 | 70.9 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 32 | 9.6 | 2.27 | 878 | 172 | 196 | 63.7 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 32 | 9.24 | 2.19 | 910 | 238 | 262 | 88.3 | compute |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | backward | 64 | 8.93 | 2.11 | 0.125 | 0.361 | 2.89e+03 | 164 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | forward | 64 | 8.36 | 1.98 | 683 | 132 | 193 | 48.8 | compute |
| aten::cat | list[2] | TensorList | backward | 260 | 8.06 | 1.91 | 0.103 | 0.0583 | 567 | 32.2 | memory |
| aten::_foreach_copy_ | list[12], list[12] | TensorList | backward | 128 | 7.75 | 1.83 | 0.0357 | 0.0693 | 1.94e+03 | 110 | memory |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 64 | 6.87 | 1.63 | 683 | 160 | 235 | 59.4 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 32 | 6.83 | 1.62 | 878 | 241 | 275 | 89.6 | compute |
| aten::copy_ | 1x2048x2048, 1x2048x2048 | fp32 | backward | 196 | 6.23 | 1.48 | 0.1 | 0.132 | 1.32e+03 | 75 | memory |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 66 | 4.75 | 1.13 | 0.0833 | 0.0582 | 699 | 39.8 | memory |


**gb8_fsdp_full_reduce_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 12589568 | bf16 | forward | 64 | 86.4 | 19.1 | 0.25 | 0.00933 | 37.3 | 2.12 | memory |
| record_param_comms | 50358272 | fp32 | backward | 32 | 54.9 | 12.1 | 0.125 | 0.0294 | 235 | 13.4 | memory |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 64 | 23.3 | 5.15 | 910 | 189 | 207 | 70 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 64 | 21.1 | 4.67 | 878 | 156 | 178 | 57.9 | compute |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 64 | 19.3 | 4.26 | 910 | 228 | 250 | 84.6 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 32 | 15.7 | 3.46 | 639 | 87.7 | 137 | 32.5 | compute |
| record_param_comms | 51512320 | bf16 | backward | 4 | 14.9 | 3.29 | 0.25 | 0.0138 | 55.4 | 3.15 | memory |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 64 | 14.8 | 3.27 | 512 | 74.2 | 145 | 27.5 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 32 | 13.5 | 2.98 | 910 | 163 | 179 | 60.6 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 32 | 11 | 2.42 | 910 | 200 | 220 | 74.4 | compute |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | backward | 64 | 9.94 | 2.2 | 0.125 | 0.324 | 2.59e+03 | 148 | memory |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 32 | 9.6 | 2.12 | 878 | 172 | 196 | 63.7 | compute |
| aten::_foreach_copy_ | list[12], list[12] | TensorList | backward | 128 | 9.36 | 2.07 | 0.0357 | 0.0574 | 1.61e+03 | 91.4 | memory |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 32 | 8.88 | 1.96 | 910 | 248 | 272 | 91.9 | compute |
| aten::cat | list[2] | TensorList | backward | 260 | 8.8 | 1.94 | 0.103 | 0.0534 | 519 | 29.5 | memory |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | forward | 64 | 8.54 | 1.89 | 683 | 129 | 189 | 47.8 | compute |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 32 | 8.37 | 1.85 | 0.0833 | 0.192 | 2.31e+03 | 131 | memory |
| record_param_comms | 206049280 | fp32 | backward | 2 | 6.99 | 1.54 | 0.125 | 0.0589 | 471 | 26.8 | memory |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 64 | 6.84 | 1.51 | 683 | 161 | 235 | 59.6 | compute |
| aten::copy_ | 1x2048x2048, 1x2048x2048 | fp32 | backward | 196 | 6.83 | 1.51 | 0.1 | 0.12 | 1.2e+03 | 68.4 | memory |


**zero1_p4** (ceilings: calibrated; 97% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | list[1] | TensorList | backward | 247 | 85 | 36.6 | 0.125 | 0.0238 | 190 | 10.8 | memory |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 9.74 | 4.19 | 910 | 226 | 248 | 83.7 | compute |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 9.67 | 4.16 | 910 | 227 | 250 | 84.4 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 9.24 | 3.98 | 878 | 178 | 203 | 66.2 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 8.76 | 3.77 | 639 | 78.5 | 123 | 29.1 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.97 | 3.43 | 910 | 138 | 152 | 51.2 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 32 | 6.11 | 2.63 | 512 | 90 | 176 | 33.4 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 5.14 | 2.21 | 910 | 214 | 235 | 79.4 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 5.03 | 2.16 | 910 | 219 | 240 | 81.1 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 16 | 4.91 | 2.11 | 878 | 168 | 191 | 62.3 | compute |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.71 | 1.6 | 683 | 148 | 217 | 55 | compute |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 32 | 3.69 | 1.59 | 683 | 149 | 218 | 55.3 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 3.64 | 1.57 | 878 | 226 | 258 | 84 | compute |
| aten::native_layer_norm_backward | 1x2048x2048, 1x2048x2048, 1x2048x1, 1x2048x1, 2048, 2048 | fp32 | backward | 33 | 3.45 | 1.48 | 0.0833 | 0.0402 | 482 | 27.4 | memory |
| aten::cat | list[2] | TensorList | backward | 130 | 3.22 | 1.38 | 0.103 | 0.073 | 709 | 40.3 | memory |
| aten::_foreach_addcdiv_ | list[14], list[14], list[14] | TensorList | optimizer | 1 | 2.47 | 1.06 | 0.0298 | 0.0417 | 1.4e+03 | 79.6 | memory |
| aten::native_layer_norm | 1x2048x2048, 2048, 2048 | fp32 | backward | 65 | 2.18 | 0.938 | 0.125 | 0.125 | 1e+03 | 56.9 | memory |
| aten::copy_ | 8192x2048, 8192x2048 | bf16 | backward | 32 | 1.93 | 0.829 | 0.1 | 0.279 | 2.79e+03 | 159 | memory |
| aten::_foreach_addcmul_ | list[14], list[14], list[14] | TensorList | optimizer | 1 | 1.92 | 0.825 | 0.0298 | 0.0537 | 1.8e+03 | 103 | memory |
| aten::copy_ | 2048x8192, 2048x8192 | bf16 | backward | 32 | 1.91 | 0.823 | 0.1 | 0.281 | 2.81e+03 | 160 | memory |

