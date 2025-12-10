#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256
#define SPLIT_K 128

__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight,
                                      const float* bias, int B, int T, int C, int OC) {
    // Split-K: launch total_outputs * SPLIT_K threads.
    // Each logical output (b, t, o) is computed by SPLIT_K partitions over the K dimension,
    // and partial sums are accumulated atomically into out.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = B * T * OC;
    long long total_threads = (long long)output_size * (long long)SPLIT_K;
    if ((long long)tid >= total_threads) return;

    int split_id = tid / output_size;
    int out_linear = tid % output_size;

    int o = out_linear % OC;
    int tmp = out_linear / OC;
    int t = tmp % T;
    int b = tmp / T;

    const float* inp_token = inp + (b * T + t) * C;
    const float* weight_row = weight + o * C;

    // Balanced partition of K across SPLIT_K
    int base = C / SPLIT_K;
    int rem = C % SPLIT_K;
    int k_begin = split_id * base + (split_id < rem ? split_id : rem);
    int k_end = k_begin + base + (split_id < rem ? 1 : 0);

    float acc = 0.0f;
    for (int i = k_begin; i < k_end; ++i) {
        acc += inp_token[i] * weight_row[i];
    }

    // Add bias once (by partition 0 only)
    if (split_id == 0 && bias != NULL) {
        acc += bias[o];
    }

    atomicAdd(&out[(b * T + t) * OC + o], acc);
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int total = B * T * OC;
    // Initialize output to zero since we will accumulate partial sums atomically.
    cudaMemset(out, 0, total * sizeof(float));

    // Launch with SPLIT_K partitions per output element.
    long long total_threads = (long long)total * (long long)SPLIT_K;
    int grid_blocks = CEIL_DIV((int)total_threads, BLOCK_SIZE);
    matmul_forward_kernel<<<grid_blocks, BLOCK_SIZE>>>(
        out, inp, weight, bias, B, T, C, OC);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
}

#endif // __MATMUL_KERNEL_CUH__