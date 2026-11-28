### E7_max_model: top operators (operator roofline; bytes are compulsory traffic, a lower bound)


**fsdp_full_pure_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 50344960 | bf16 | forward | 64 | 133 | 14.2 | 0.25 | 0.0242 | 96.6 | 5.48 | memory |
| record_param_comms | 201379840 | bf16 | backward | 32 | 105 | 11.2 | 0.25 | 0.0611 | 244 | 13.9 | memory |
| aten::addmm | 16384, 2048x4096, 4096x16384 | bf16 | backward | 64 | 80 | 8.52 | 1.26e+03 | 220 | 175 | 87.5 | compute |
| aten::addmm | 12288, 2048x4096, 4096x12288 | bf16 | backward | 64 | 76.4 | 8.14 | 1.23e+03 | 173 | 141 | 68.7 | compute |
| aten::addmm | 4096, 2048x16384, 16384x4096 | bf16 | forward | 32 | 38.5 | 4.1 | 1.26e+03 | 229 | 182 | 91 | compute |
| aten::split_with_sizes_copy | 4x50344960, list[12] | bf16 | backward | 64 | 34.8 | 3.71 | 0.125 | 0.37 | 2.96e+03 | 168 | memory |
| aten::mm | 2048x4096, 4096x16384 | bf16 | backward | 32 | 34.6 | 3.69 | 1.26e+03 | 254 | 202 | 101 | compute |
| aten::mm | 2048x16384, 16384x4096 | bf16 | backward | 32 | 33.7 | 3.59 | 1.26e+03 | 261 | 207 | 104 | compute |
| aten::mm | 16384x2048, 2048x4096 | bf16 | backward | 32 | 33.1 | 3.52 | 1.26e+03 | 266 | 211 | 106 | compute |
| aten::mm | 4096x2048, 2048x16384 | bf16 | backward | 32 | 32.9 | 3.5 | 1.26e+03 | 268 | 212 | 106 | compute |
| aten::addmm | 4096, 2048x4096, 4096x4096 | bf16 | backward | 64 | 27.1 | 2.88 | 1.02e+03 | 162 | 159 | 64.6 | compute |
| aten::mm | 2048x12288, 12288x4096 | bf16 | backward | 32 | 25.6 | 2.73 | 1.23e+03 | 258 | 210 | 103 | compute |
| aten::mm | 12288x2048, 2048x4096 | bf16 | backward | 32 | 24.9 | 2.65 | 1.23e+03 | 265 | 216 | 106 | compute |
| aten::_flash_attention_backward | 1x2048x32x128, 1x2048x32x128, 1x2048x32x128, 1x2048x32x128, 1x2048x32x128, 1x32x2048, 2 | bf16 | backward | 32 | 23.2 | 2.47 | 639 | 118 | 185 | 47.1 | compute |
| aten::_flash_attention_forward | 1x2048x32x128, 1x2048x32x128, 1x2048x32x128 | bf16 | backward | 64 | 22.7 | 2.42 | 512 | 96.9 | 189 | 38.6 | compute |
| aten::cat | list[2] | TensorList | backward | 258 | 19 | 2.02 | 0.103 | 0.0494 | 480 | 27.2 | memory |
| aten::_chunk_cat | list[12], 4x50344960 | TensorList | backward | 32 | 15.6 | 1.67 | 0.125 | 0.412 | 3.3e+03 | 187 | memory |
| aten::_foreach_copy_ | list[12], list[12] | TensorList | backward | 64 | 13 | 1.38 | 0.0357 | 0.0829 | 2.32e+03 | 132 | memory |
| aten::native_layer_norm | 1x2048x4096, 4096, 4096 | bf16 | backward | 129 | 11.4 | 1.21 | 0.25 | 0.095 | 380 | 21.6 | memory |
| aten::mm | 2048x4096, 4096x4096 | bf16 | backward | 32 | 10.3 | 1.09 | 1.02e+03 | 214 | 209 | 85.2 | compute |


**fsdp_offload_p4** (ceilings: calibrated; 98% of kernel time shown)

| op | input shapes | dtype | phase | calls/step | ms/step | % kernel time | FLOP/byte | TFLOP/s | GB/s | % of roof | bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| record_param_comms | 50344960 | bf16 | backward | 64 | 1.71e+03 | 26.6 | 0.25 | 0.00189 | 7.56 | 0.429 | memory |
| aten::copy_ | 16777216, 16777216 | fp32 | backward | 128 | 955 | 14.9 | 0.0833 | 0.00225 | 27 | 1.53 | memory |
| record_param_comms |  | unknown | other | 1 | 672 | 10.5 | — | — | — | — | — |
| aten::copy_ | 12582912, 12582912 | fp32 | backward | 64 | 608 | 9.48 | 0.0833 | 0.00133 | 15.9 | 0.902 | memory |
| aten::copy_ | 1024x16384, 1024x16384 | fp32 | backward | 32 | 368 | 5.74 | 0.0833 | 0.00146 | 17.5 | 0.993 | memory |
| aten::copy_ | 4096x4096, 4096x4096 | fp32 | backward | 32 | 368 | 5.74 | 0.0833 | 0.00146 | 17.5 | 0.994 | memory |
| aten::copy_ | 4194304, 4194304 | fp32 | backward | 64 | 339 | 5.28 | 0.0833 | 0.000793 | 9.51 | 0.539 | memory |
| aten::copy_ | 3072x4096, 3072x4096 | fp32 | backward | 32 | 279 | 4.35 | 0.0833 | 0.00144 | 17.3 | 0.982 | memory |
| record_param_comms | 201379840 | fp32 | backward | 32 | 151 | 2.35 | 0.125 | 0.0427 | 342 | 19.4 | memory |
| aten::copy_ | 1024x4096, 1024x4096 | fp32 | backward | 32 | 92.9 | 1.45 | 0.0833 | 0.00144 | 17.3 | 0.983 | memory |
| aten::addmm | 12288, 2048x4096, 4096x12288 | bf16 | backward | 64 | 69.5 | 1.09 | 1.23e+03 | 190 | 154 | 75.5 | compute |
| aten::addmm | 16384, 2048x4096, 4096x16384 | bf16 | forward | 64 | 66 | 1.03 | 1.26e+03 | 266 | 211 | 106 | compute |
| aten::copy_ | 51642368, 51642368 | fp32 | backward | 4 | 65.5 | 1.02 | 0.0833 | 0.00315 | 37.9 | 2.15 | memory |
| aten::copy_ | 12608x4096, 12608x4096 | fp32 | backward | 2 | 65.4 | 1.02 | 0.0833 | 0.00158 | 19 | 1.08 | memory |
| record_param_comms | 413147136 | fp32 | backward | 1 | 49.4 | 0.772 | 0.125 | 0.00836 | 66.9 | 3.79 | memory |
| aten::addmm | 4096, 2048x16384, 16384x4096 | bf16 | forward | 32 | 37.6 | 0.587 | 1.26e+03 | 234 | 186 | 93.1 | compute |
| aten::split_with_sizes_copy | 4x50344960, list[12] | bf16 | backward | 64 | 36.4 | 0.568 | 0.125 | 0.354 | 2.83e+03 | 161 | memory |
| aten::_chunk_cat | list[12], 4x50344960 | TensorList | backward | 32 | 33.7 | 0.526 | 0.0833 | 0.191 | 2.29e+03 | 130 | memory |
| aten::mm | 2048x16384, 16384x4096 | bf16 | backward | 32 | 33.5 | 0.523 | 1.26e+03 | 262 | 208 | 104 | compute |
| aten::mm | 2048x4096, 4096x16384 | bf16 | backward | 32 | 32.7 | 0.51 | 1.26e+03 | 269 | 213 | 107 | compute |

