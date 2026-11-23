### E2_checkpointing: Nsight Systems summaries (`nsys stats`, measured steps only)


**nsys_full: top kernels**

| % GPU time | total ms | instances | avg µs | kernel |
|---|---|---|---|---|
| 11.8 | 128 | 480 | 267 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_relu_f2f_stages_32x1_tn |
| 9 | 97.1 | 240 | 404 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nt_align8>( |
| 8.1 | 87.8 | 245 | 358 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 6.4 | 69.5 | 2335 | 29.8 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cu |
| 6.1 | 66.6 | 245 | 272 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 6.1 | 66.6 | 245 | 272 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 5.3 | 57.7 | 160 | 361 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nn |
| 4.6 | 49.5 | 85 | 583 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8>( |
| 4.2 | 45.4 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 4.2 | 45.4 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 4.2 | 45.3 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 4.2 | 45.3 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 3.2 | 34.7 | 80 | 433 | void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<( |
| 3 | 33.1 | 980 | 33.7 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso |
| 3 | 33.1 | 80 | 413 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_relu_f2f_tn |


**nsys_full: NVTX ranges (CPU-side duration)**

| range | instances | avg ms | total ms |
|---|---|---|---|
| :step | 5 | 117 | 583 |
| :backward | 5 | 77.8 | 389 |
| :forward | 5 | 31.2 | 156 |
| :optimizer | 5 | 6.64 | 33.2 |
| :data | 5 | 0.335 | 1.67 |
| CCCL:cub::DeviceScan::InclusiveScan | 5 | 0.0288 | 0.144 |


**nsys_none: top kernels**

| % GPU time | total ms | instances | avg µs | kernel |
|---|---|---|---|---|
| 10.2 | 97.5 | 240 | 406 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nt_align8>( |
| 9.2 | 87.8 | 245 | 358 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 7 | 66.6 | 245 | 272 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 7 | 66.6 | 245 | 272 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 6.7 | 64.1 | 240 | 267 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_relu_f2f_stages_32x1_tn |
| 6 | 57.8 | 160 | 361 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nn |
| 5.2 | 49.6 | 85 | 584 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8>( |
| 4.7 | 45.4 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 4.7 | 45.4 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 4.7 | 45.3 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 4.7 | 45.3 | 245 | 185 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 4.1 | 39.1 | 1375 | 28.5 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cu |
| 3.6 | 34.7 | 80 | 434 | void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<( |
| 3.5 | 33.5 | 980 | 34.2 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso |
| 3.5 | 33.1 | 80 | 413 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_relu_f2f_tn |


**nsys_none: NVTX ranges (CPU-side duration)**

| range | instances | avg ms | total ms |
|---|---|---|---|
| :step | 5 | 82.8 | 414 |
| :backward | 5 | 44.7 | 224 |
| :forward | 5 | 22.1 | 111 |
| :optimizer | 5 | 14.8 | 73.8 |
| :data | 5 | 0.43 | 2.15 |
| CCCL:cub::DeviceScan::InclusiveScan | 5 | 0.031 | 0.155 |

