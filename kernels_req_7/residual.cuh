#ifndef RESIDUAL_KERNEL_CUH_
#define RESIDUAL_KERNEL_CUH_

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256

__global__ void residual_forward_kernel(float* __restrict__ out, float* __restrict__ inp1, float* __restrict__ inp2, int N) {
    // Implement this
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        out[idx] = inp1[idx] + inp2[idx];
    }
}

// Launch kernel here
void residual_forward(float* __restrict__ out, float* __restrict__ inp1, float* __restrict__ inp2, int N) {
    // Implement this
    dim3 blockDim(BLOCK_SIZE);
    dim3 gridDim(CEIL_DIV(N, BLOCK_SIZE));

    // output and input are already on the device.
    residual_forward_kernel<<<gridDim, blockDim>>>(out, inp1, inp2, N);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    return; 
}

#endif // RESIDUAL_KERNEL_CUH_