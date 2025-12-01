#ifndef GELU_KERNEL_CUH_
#define GELU_KERNEL_CUH_

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include <math.h>

// Potential optimization: Selecting this value for max occupancy.
#define THREADS_PER_BLOCK 64
#define GELU_SCALING_FACTOR sqrtf(2.0f / M_PI)

__global__ void gelu_forward_kernel(float* __restrict__ out, const float* __restrict__ inp, int N) {
    // Potential optimization: This has really low OP/B, each thread could do more work.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float val = inp[idx];

        float cube = 0.044715 * val * val * val;

        out[idx] = 0.5f * val * (1.0f + tanhf(GELU_SCALING_FACTOR * (val +cube)));
    }
}

void gelu_forward(float* __restrict__ out, const float* __restrict__ inp, int N) {
    dim3 blockDim(THREADS_PER_BLOCK, 1, 1);
    dim3 gridDim(CEIL_DIV(N, THREADS_PER_BLOCK), 1, 1);

    // output and input are already on the device.
    gelu_forward_kernel<<<gridDim, blockDim>>>(out, inp, N);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    return;
}

#endif // GELU_KERNEL_CUH_