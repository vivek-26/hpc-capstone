### E5_sharding_scaling: Nsight Systems summaries (`nsys stats`, measured steps only)


**nsys_ddp_p2: top kernels**

| % GPU time | total ms | instances | avg µs | kernel |
|---|---|---|---|---|
| 72.2 | 11,882 | 510 | 23,298 | ncclDevKernel_AllReduce_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 3.6 | 590 | 960 | 614 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_relu_f2f_stages_32x1_tn |
| 2.6 | 429 | 480 | 894 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nt_align8>( |
| 2 | 322 | 4670 | 69 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cu |
| 1.7 | 281 | 320 | 877 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nn |
| 1.3 | 219 | 1960 | 111 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso |
| 1.3 | 215 | 1980 | 109 | void at::native::vectorized_elementwise_kernel<(int)4, at::native::AUnaryFunctor<float, fl |
| 1.3 | 210 | 170 | 1.23e+03 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8>( |
| 1 | 171 | 490 | 349 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListSca |
| 1 | 165 | 160 | 1.03e+03 | void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<( |
| 0.9 | 149 | 1920 | 77.9 | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_noc |
| 0.8 | 130 | 490 | 265 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 0.8 | 130 | 490 | 265 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 0.6 | 104 | 160 | 653 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nt |
| 0.6 | 101 | 320 | 315 | void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)256, (int)64, (int)64, ( |


**nsys_ddp_p2: NVTX ranges (CPU-side duration)**

| range | instances | avg ms | total ms |
|---|---|---|---|
| :step | 10 | 280 | 2.8e+03 |
| :backward | 10 | 184 | 1.84e+03 |
| :optimizer | 10 | 60.9 | 609 |
| :forward | 10 | 34 | 340 |
| NCCL:ncclAllReduce | 510 | 0.0331 | 16.9 |
| :data | 10 | 0.504 | 5.04 |
| NCCL:ncclBroadcast | 10 | 0.0493 | 0.493 |
| CCCL:cub::DeviceScan::InclusiveScan | 10 | 0.0403 | 0.403 |


**nsys_fsdp_full_p2: top kernels**

| % GPU time | total ms | instances | avg µs | kernel |
|---|---|---|---|---|
| 31.6 | 7.14e+03 | 340 | 20,986 | ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 31.3 | 7.06e+03 | 170 | 41,529 | ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<(unsigned long)4096>) |
| 7.6 | 1.71e+03 | 960 | 1.79e+03 | ampere_bf16_s1688gemm_bf16_128x128_ldg8_relu_f2f_stages_32x1_tn |
| 3.9 | 886 | 480 | 1.85e+03 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nt_align8>( |
| 2.9 | 655 | 320 | 2.05e+03 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_f2f_nn |
| 1.9 | 437 | 340 | 1.28e+03 | at::native::detail::split_with_sizes_copy_out_contiguous_no_cast_kernel(char **, char **,  |
| 1.7 | 390 | 160 | 2.44e+03 | ampere_bf16_s1688gemm_bf16_64x128_sliced1x2_ldg8_relu_f2f_tn |
| 1.7 | 386 | 170 | 2.27e+03 | void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_nn_align8>( |
| 1.7 | 373 | 2300 | 162 | void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::Tenso |
| 1.2 | 280 | 740 | 379 | void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMet |
| 1.2 | 279 | 160 | 1.74e+03 | void pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Flash_bwd_kernel_traits<( |
| 1.2 | 266 | 1440 | 185 | void at::native::<unnamed>::CatArrayBatchedCopy<at::native::<unnamed>::OpaqueType<(unsigne |
| 1.1 | 247 | 170 | 1.46e+03 | void at::native::detail::chunk_cat_cuda_kernel<float, c10::BFloat16>(T2 **, T1 *, long *,  |
| 0.9 | 213 | 320 | 664 | void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)256, (int)64, (int)64, ( |
| 0.8 | 175 | 1920 | 91.3 | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_noc |


**nsys_fsdp_full_p2: NVTX ranges (CPU-side duration)**

| range | instances | avg ms | total ms |
|---|---|---|---|
| :step | 10 | 812 | 8.12e+03 |
| :backward | 10 | 665 | 6.65e+03 |
| :optimizer | 10 | 95.1 | 951 |
| :forward | 10 | 51.1 | 511 |
| NCCL:ncclAllGather | 340 | 0.0362 | 12.3 |
| NCCL:ncclReduceScatter | 170 | 0.0421 | 7.16 |
| :data | 10 | 0.433 | 4.33 |
| NCCL:ncclAllReduce | 10 | 0.133 | 1.33 |
| CCCL:cub::DeviceScan::InclusiveScan | 10 | 0.0372 | 0.372 |

