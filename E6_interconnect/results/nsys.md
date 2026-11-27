### E6_interconnect: Nsight Systems summaries (`nsys stats`, measured steps only)


**nsys_ddp_p2: top kernels**

| % GPU time | total ms | instances | avg µs | kernel |
|---|---|---|---|---|
| 14.6 | 295 | 510 | 578 | ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 12.9 | 261 | 1120 | 233 | ampere_bf16_s16816gemm_bf16_128x256_ldg8_relu_f2f_stages_64x3_tn |
| 7 | 141 | 640 | 220 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nt |
| 6.6 | 133 | 330 | 404 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nn |
| 5.1 | 103 | 4670 | 22.1 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cu |
| 4.8 | 97.2 | 490 | 198 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 3.7 | 75.6 | 490 | 154 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 3.7 | 75 | 490 | 153 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 3.6 | 72.8 | 1960 | 37.1 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso |
| 3.6 | 72 | 160 | 450 | void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<( |
| 3.2 | 63.9 | 320 | 200 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn |
| 2.9 | 57.8 | 320 | 181 | void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)256, (int)128, (int)64,  |
| 2.7 | 54.3 | 490 | 111 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 2.6 | 53.3 | 490 | 109 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 2.6 | 53.2 | 490 | 109 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |


**nsys_ddp_p2: NVTX ranges (CPU-side duration)**

| range | instances | avg ms | total ms |
|---|---|---|---|
| :step | 10 | 106 | 1.06e+03 |
| :backward | 10 | 70.1 | 701 |
| :forward | 10 | 27.2 | 272 |
| :optimizer | 10 | 7.6 | 76 |
| NCCL:ncclAllReduce | 510 | 0.0353 | 18 |
| :data | 10 | 0.43 | 4.3 |
| NCCL:ncclBroadcast | 10 | 0.0591 | 0.591 |
| CCCL:cub::DeviceScan::InclusiveScan | 10 | 0.0313 | 0.313 |


**nsys_fsdp_full_p2: top kernels**

| % GPU time | total ms | instances | avg µs | kernel |
|---|---|---|---|---|
| 14.6 | 282 | 1120 | 252 | ampere_bf16_s16816gemm_bf16_128x256_ldg8_relu_f2f_stages_64x3_tn |
| 10.6 | 206 | 340 | 606 | ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 8.6 | 167 | 170 | 981 | ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 7.1 | 137 | 640 | 214 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nt |
| 5.9 | 114 | 330 | 347 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_nn |
| 3.7 | 71.7 | 160 | 448 | void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<( |
| 3.2 | 61.5 | 740 | 83.1 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 3.1 | 60.7 | 320 | 190 | ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_32x3_nn |
| 3.1 | 59.1 | 320 | 185 | void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)256, (int)128, (int)64,  |
| 2.9 | 56.1 | 340 | 165 | at::native::detail::split_with_sizes_copy_out_contiguous_no_cast_kernel(char **, char **,  |
| 2.9 | 55.8 | 2300 | 24.3 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso |
| 2.7 | 53.2 | 1440 | 37 | void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigne |
| 2.7 | 52.6 | 170 | 309 | void at::native::detail::chunk_cat_cuda_kernel<float, c10::BFloat16>(T2 **, T1 *, long *,  |
| 2.5 | 48.8 | 740 | 66 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 2.5 | 48.8 | 250 | 195 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |


**nsys_fsdp_full_p2: NVTX ranges (CPU-side duration)**

| range | instances | avg ms | total ms |
|---|---|---|---|
| :step | 10 | 144 | 1.44e+03 |
| :backward | 10 | 87.3 | 873 |
| :forward | 10 | 45.8 | 458 |
| :optimizer | 10 | 9.59 | 95.9 |
| NCCL:ncclAllGather | 340 | 0.0395 | 13.4 |
| NCCL:ncclReduceScatter | 170 | 0.0454 | 7.72 |
| :data | 10 | 0.356 | 3.56 |
| NCCL:ncclAllReduce | 10 | 0.0573 | 0.573 |
| CCCL:cub::DeviceScan::InclusiveScan | 10 | 0.0264 | 0.264 |

