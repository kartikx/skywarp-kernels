#ifndef __SOFTMAX_KERNEL_CUH__
#define __SOFTMAX_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

// very very slow implementation where each thread computes one row
// should be launched with 
//      gridDim.x = N;
//      blockDim.x = T;
// how to speed up in future:
// 1. use reduction to find maxval and sumval (but still 3 passes)
// 2. use online softmax to find maxval and sumval (2 passes, as in paper: "Online normalizer calculation for softmax" from NVIDIA)
// 3. fuse softmax with matmul to find softmax(Q @ K^T) @ V (flash attention, 1 pass)
__global__ void softmax_forward_kernel(float* __restrict__ out, float inv_temperature, const float* __restrict__ inp, int N, int T) {
    // Implement this
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * T) {
        int own_pos = idx % T;
        const float* x = inp + idx * T;
        float maxval = -FLT_MAX;
        for (int i = 0; i <= own_pos; i++) {
            maxval = fmaxf(maxval, x[i]);
        }
        float sumval = 0.0f;
        for (int i = 0; i <= own_pos; i++) {
            float ev = expf(inv_temperature * (x[i] - maxval));
            sumval += ev;
            out[idx * T + i] = ev;
        }
        float norm = 1.0f / sumval;
        for (int i = 0; i <= own_pos; i++) {
            out[idx * T + i] *= norm;
        }
    }
}

#endif // __SOFTMAX_KERNEL_CUH__