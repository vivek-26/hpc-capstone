### E5_sharding_scaling: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**ddp_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | list[1] | TensorList | backward | 51 | 5.12e+03 | 95.5 | 0.125 | 0.000197 | 1.58 | 0.168 | memory |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.1 | 0.319 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 16.1 | 0.301 | 910 | 136 | 150 | 84.8 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 14 | 0.261 | 910 | 157 | 173 | 97.7 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 13 | 0.242 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 13 | 0.242 | — | — | — | — | — |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 10.5 | 0.196 | 878 | 157 | 179 | 97.5 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 8.86 | 0.165 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 8.84 | 0.165 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 8.84 | 0.165 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 8.83 | 0.165 | — | — | — | — | — |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 8.8 | 0.164 | 910 | 125 | 137 | 77.7 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.74 | 0.144 | 910 | 142 | 156 | 88.3 | compute |


**fsdp_full_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 50358272 | fp32 | backward | 16 | 2.25e+03 | 40.1 | 0.125 | 0.000358 | 2.87 | 0.304 | memory |
| record_param_comms | 12589568 | bf16 | forward | 32 | 2.04e+03 | 36.5 | 0.25 | 0.000197 | 0.789 | 0.0838 | memory |
| record_param_comms | 206049280 | fp32 | backward | 1 | 578 | 10.3 | 0.125 | 0.000357 | 2.85 | 0.303 | memory |
| record_param_comms | 51512320 | bf16 | backward | 2 | 520 | 9.29 | 0.25 | 0.000198 | 0.792 | 0.0841 | memory |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | backward | 32 | 24.7 | 0.442 | 0.125 | 0.0652 | 521 | 55.3 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 15.1 | 0.269 | 910 | 146 | 160 | 90.8 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 14.5 | 0.258 | 910 | 152 | 167 | 94.5 | compute |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 16 | 13.4 | 0.239 | 0.0833 | 0.0601 | 722 | 76.6 | memory |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 12.6 | 0.224 | 878 | 131 | 150 | 81.6 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 8.11 | 0.145 | 910 | 136 | 149 | 84.3 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.98 | 0.143 | 910 | 138 | 151 | 85.6 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 7.65 | 0.137 | 910 | 144 | 158 | 89.4 | compute |


**fsdp_grad_op_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 50358272 | fp32 | backward | 16 | 2.3e+03 | 52.8 | 0.125 | 0.00035 | 2.8 | 0.297 | memory |
| record_param_comms | 12589568 | bf16 | forward | 16 | 1.02e+03 | 23.4 | 0.25 | 0.000197 | 0.789 | 0.0837 | memory |
| record_param_comms | 206049280 | fp32 | backward | 1 | 574 | 13.2 | 0.125 | 0.000359 | 2.87 | 0.305 | memory |
| record_param_comms | 51512320 | bf16 | forward | 1 | 267 | 6.13 | 0.25 | 0.000193 | 0.772 | 0.0819 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 15.3 | 0.352 | 910 | 144 | 158 | 89.2 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 14.4 | 0.33 | 910 | 153 | 168 | 95.1 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 32 | 12.3 | 0.282 | 878 | 134 | 153 | 83.6 | compute |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | forward | 16 | 12.2 | 0.281 | 0.125 | 0.0658 | 527 | 55.9 | memory |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 16 | 8.15 | 0.187 | 910 | 135 | 148 | 83.9 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 16 | 8.04 | 0.184 | 910 | 137 | 150 | 85.1 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 16 | 7.75 | 0.178 | 910 | 142 | 156 | 88.2 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 16 | 7.47 | 0.172 | 639 | 91.9 | 144 | 57.2 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 16 | 6.41 | 0.147 | 878 | 129 | 147 | 80 | compute |
| aten::native_layer_norm | 1x2048x2048, 2048, 2048 | fp32 | backward | 65 | 6.41 | 0.147 | 0.125 | 0.0426 | 341 | 36.2 | memory |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | forward | 32 | 6.33 | 0.145 | 512 | 86.8 | 170 | 54 | compute |
| aten::copy_ | 1x2048x2048, 1x2048x2048 | fp32 | backward | 98 | 6.17 | 0.142 | 0.1 | 0.0666 | 666 | 70.7 | memory |


**fsdp_offload_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 12589568 | bf16 | backward | 32 | 2.55e+03 | 34.3 | 0.25 | 0.000158 | 0.632 | 0.0671 | memory |
| record_param_comms | 50358272 | fp32 | backward | 16 | 2.27e+03 | 30.6 | 0.125 | 0.000354 | 2.84 | 0.301 | memory |
| record_param_comms |  | unknown | other | 1 | 992 | 13.4 | — | — | — | — | — |
| record_param_comms | 206049280 | fp32 | backward | 1 | 568 | 7.65 | 0.125 | 0.000363 | 2.9 | 0.308 | memory |
| record_param_comms | 51512320 | bf16 | forward | 2 | 514 | 6.92 | 0.25 | 0.0002 | 0.802 | 0.0851 | memory |
| aten::copy_ | 4194304, 4194304 | fp32 | backward | 64 | 71.8 | 0.966 | 0.0833 | 0.00374 | 44.9 | 4.76 | memory |
| aten::copy_ | 1536x2048, 1536x2048 | fp32 | backward | 16 | 71.2 | 0.958 | 0.0833 | 0.000707 | 8.48 | 0.9 | memory |
| aten::copy_ | 512x8192, 512x8192 | fp32 | backward | 16 | 45.9 | 0.617 | 0.0833 | 0.00146 | 17.6 | 1.86 | memory |
| aten::copy_ | 2048x2048, 2048x2048 | fp32 | backward | 16 | 45.2 | 0.609 | 0.0833 | 0.00148 | 17.8 | 1.89 | memory |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 16 | 28.4 | 0.382 | 0.0833 | 0.0284 | 341 | 36.2 | memory |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | backward | 32 | 25.5 | 0.343 | 0.125 | 0.0632 | 506 | 53.7 | memory |
| aten::copy_ | 25755648, 25755648 | fp32 | backward | 4 | 24.2 | 0.325 | 0.0833 | 0.00426 | 51.1 | 5.43 | memory |
| aten::copy_ | 3145728, 3145728 | fp32 | backward | 32 | 21.8 | 0.294 | 0.0833 | 0.00461 | 55.3 | 5.87 | memory |
| aten::copy_ | 12576x2048, 12576x2048 | fp32 | backward | 2 | 15.8 | 0.212 | 0.0833 | 0.00327 | 39.2 | 4.16 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 15.5 | 0.208 | 910 | 142 | 156 | 88.3 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 32 | 14.7 | 0.197 | 910 | 150 | 165 | 93.2 | compute |
| aten::copy_ | 512x2048, 512x2048 | fp32 | backward | 16 | 12.6 | 0.17 | 0.0833 | 0.00133 | 15.9 | 1.69 | memory |


**gb8_ddp_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | list[1] | TensorList | backward | 51 | 5.17e+03 | 93 | 0.125 | 0.000196 | 1.57 | 0.166 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 64 | 30 | 0.539 | 910 | 147 | 161 | 91.2 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 64 | 26.6 | 0.478 | 910 | 166 | 182 | 103 | compute |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 64 | 20.2 | 0.363 | 878 | 163 | 186 | 102 | compute |
| aten::_foreach_addcdiv_ |  | unknown | optimizer | 1 | 17.1 | 0.307 | — | — | — | — | — |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 32 | 16 | 0.287 | 910 | 138 | 151 | 85.6 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 32 | 15.2 | 0.272 | 639 | 90.7 | 142 | 56.4 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 32 | 15 | 0.27 | 910 | 147 | 161 | 91.1 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 32 | 13.4 | 0.24 | 910 | 165 | 181 | 102 | compute |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | backward | 64 | 13 | 0.234 | 512 | 84.5 | 165 | 52.6 | compute |
| aten::_foreach_addcmul_ |  | unknown | optimizer | 1 | 13 | 0.234 | — | — | — | — | — |
| aten::_foreach_lerp_ |  | unknown | optimizer | 1 | 13 | 0.233 | — | — | — | — | — |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 32 | 11.5 | 0.208 | 878 | 143 | 163 | 88.8 | compute |
| aten::mm | 6144x2048, 2048x2048 | bf16 | backward | 32 | 11.3 | 0.203 | 878 | 146 | 166 | 90.7 | compute |
| aten::_foreach_div_ |  | unknown | optimizer | 1 | 8.87 | 0.159 | — | — | — | — | — |
| aten::_foreach_sqrt |  | unknown | optimizer | 1 | 8.85 | 0.159 | — | — | — | — | — |
| aten::_foreach_mul_ |  | unknown | optimizer | 1 | 8.84 | 0.159 | — | — | — | — | — |
| aten::_foreach_add_ |  | unknown | optimizer | 1 | 8.84 | 0.159 | — | — | — | — | — |
| aten::mm | 2048x2048, 2048x2048 | bf16 | backward | 64 | 8.37 | 0.15 | 683 | 131 | 192 | 81.7 | compute |
| aten::addmm | 2048, 2048x2048, 2048x2048 | bf16 | backward | 64 | 7.54 | 0.136 | 683 | 146 | 214 | 90.7 | compute |


**gb8_fsdp_full_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 12589568 | bf16 | backward | 64 | 4.11e+03 | 48.8 | 0.25 | 0.000196 | 0.783 | 0.0831 | memory |
| record_param_comms | 50358272 | fp32 | backward | 16 | 2.28e+03 | 27.1 | 0.125 | 0.000353 | 2.82 | 0.3 | memory |
| record_param_comms | 51512320 | bf16 | forward | 4 | 1.05e+03 | 12.4 | 0.25 | 0.000196 | 0.786 | 0.0834 | memory |
| record_param_comms | 206049280 | fp32 | backward | 1 | 579 | 6.86 | 0.125 | 0.000356 | 2.85 | 0.302 | memory |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | forward | 64 | 38.7 | 0.459 | 0.125 | 0.0832 | 666 | 70.7 | memory |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 64 | 35.8 | 0.424 | 878 | 92.2 | 105 | 57.3 | compute |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 64 | 29.9 | 0.354 | 910 | 147 | 162 | 91.5 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | forward | 64 | 29 | 0.344 | 910 | 152 | 167 | 94.4 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 32 | 16.3 | 0.193 | 910 | 135 | 148 | 84 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 32 | 15.7 | 0.186 | 910 | 140 | 154 | 87.1 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 32 | 15.4 | 0.183 | 910 | 143 | 157 | 88.7 | compute |
| aten::_flash_attention_backward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x2048x8x256, 1x8x2048, 2 | bf16 | backward | 32 | 14.9 | 0.177 | 639 | 92 | 144 | 57.2 | compute |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 16 | 13.6 | 0.162 | 0.0833 | 0.0591 | 710 | 75.3 | memory |
| aten::_foreach_copy_ | list[12], list[12] | TensorList | forward | 128 | 13.4 | 0.159 | 0.0357 | 0.0399 | 1.12e+03 | 119 | memory |
| aten::_flash_attention_forward | 1x2048x8x256, 1x2048x8x256, 1x2048x8x256 | bf16 | forward | 64 | 12.7 | 0.15 | 512 | 86.7 | 169 | 53.9 | compute |
| aten::mm | 2048x6144, 6144x2048 | bf16 | backward | 32 | 12.2 | 0.144 | 878 | 135 | 154 | 84.2 | compute |


**gb8_fsdp_full_reduce_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 50358272 | fp32 | backward | 32 | 4.53e+03 | 40.3 | 0.125 | 0.000356 | 2.85 | 0.302 | memory |
| record_param_comms | 12589568 | bf16 | forward | 64 | 4.1e+03 | 36.5 | 0.25 | 0.000196 | 0.785 | 0.0833 | memory |
| record_param_comms | 206049280 | fp32 | backward | 2 | 1.13e+03 | 10.1 | 0.125 | 0.000363 | 2.91 | 0.309 | memory |
| record_param_comms | 51512320 | bf16 | forward | 4 | 1.05e+03 | 9.32 | 0.25 | 0.000197 | 0.787 | 0.0835 | memory |
| aten::split_with_sizes_copy | 4x12589568, list[12] | bf16 | backward | 64 | 48.3 | 0.43 | 0.125 | 0.0667 | 534 | 56.6 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 64 | 30.1 | 0.268 | 910 | 146 | 160 | 90.8 | compute |
| aten::addmm | 8192, 2048x2048, 2048x8192 | bf16 | backward | 64 | 29 | 0.258 | 910 | 151 | 166 | 94.1 | compute |
| aten::_chunk_cat | list[12], 4x12589568 | TensorList | backward | 32 | 28.8 | 0.256 | 0.0833 | 0.0559 | 671 | 71.2 | memory |
| aten::addmm | 6144, 2048x2048, 2048x6144 | bf16 | backward | 64 | 24.7 | 0.219 | 878 | 134 | 152 | 83.2 | compute |
| aten::addmm | 2048, 2048x8192, 8192x2048 | bf16 | forward | 32 | 16.3 | 0.145 | 910 | 135 | 148 | 84 | compute |
| aten::mm | 2048x8192, 8192x2048 | bf16 | backward | 32 | 15.9 | 0.141 | 910 | 138 | 152 | 86 | compute |
| aten::mm | 8192x2048, 2048x2048 | bf16 | backward | 32 | 15.2 | 0.136 | 910 | 144 | 158 | 89.7 | compute |


**zero1_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | list[1] | TensorList | backward | 247 | 8.68e+03 | 97.9 | 0.125 | 0.000233 | 1.87 | 0.198 | memory |
| aten::mm | 2048x2048, 2048x8192 | bf16 | backward | 32 | 16.8 | 0.189 | 910 | 131 | 144 | 81.6 | compute |

