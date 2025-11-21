#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256

// 8192 / 4 bytes =  2048 floats
// Reasonable given OC for GPT2 124M
#define MAX_BIAS_SIZE 8192 

// Constant memory for bias
// Weight is not a good candidate for constant memory
__constant__ float d_const_bias[MAX_BIAS_SIZE];

__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight, 
                                      int B, int T, int C, int OC, bool has_bias) {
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

    float acc = has_bias ? d_const_bias[o] : 0.0f;

    for (int i = 0; i < C; ++i) {
        acc += inp_token[i] * weight_row[i];
    }

    out[(b * T + t) * OC + o] = acc;
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {

    // Copy bias to constant memory if bias exists 
    bool has_bias = false; 

    if (bias != NULL){
        cudaCheck(cudaMemcpyToSymbol(d_const_bias, bias, OC * sizeof(float)));
        has_bias = true;
    }

    int total = B * T * OC;

    matmul_forward_kernel<<<CEIL_DIV(total,BLOCK_SIZE), BLOCK_SIZE>>>(out, inp, weight, B, T, C, OC, has_bias);
    cudaDeviceSynchronize();
}

#endif // __MATMUL_KERNEL_CUH__