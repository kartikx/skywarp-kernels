#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

// Allow BLOCK_SIZE to be overridden at compile time
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight, 
                                      const float* bias, int B, int T, int C, int OC) {
    // Each thread computes one output element: (b, t, o)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int output_size = B * T * OC;
    if (idx >= output_size) return;

    int o = idx % OC;
    int tmp = idx / OC;
    int t = tmp % T;
    int b = tmp / T;

    const float* inp_token = inp + (b * T + t) * C;
    const float* weight_row = weight + o * C;

    float acc = (bias != NULL) ? bias[o] : 0.0f;

    for (int i = 0; i < C; ++i) {
        acc += inp_token[i] * weight_row[i];
    }

    out[(b * T + t) * OC + o] = acc;
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int total = B * T * OC;

    matmul_forward_kernel<<<CEIL_DIV(total,BLOCK_SIZE), BLOCK_SIZE>>>(out, inp, weight, bias, B, T, C, OC);
    cudaDeviceSynchronize();
}

#endif // __MATMUL_KERNEL_CUH__