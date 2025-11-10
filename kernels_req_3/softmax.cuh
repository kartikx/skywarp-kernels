#ifndef __SOFTMAX_KERNEL_CUH__
#define __SOFTMAX_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

__global__ void softmax_forward_kernel(float* out, float inv_temperature, const float* inp, int N, int T) {
        
    // The row that is processed by this block
    int idx = blockIdx.x;

    // Position in sequence (for mask)
    int own_pos = idx % T;
    
    // Creating dynamic shared memory in case 
    // we change the block size for this kernel in attention.cuh
    extern __shared__ float shared_mem[];
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Each thread loads multiple elements for this row (strided) 
    // Same pattern as in layernorm

    float maxval = -FLT_MAX;
    for (int i = tid; i <= own_pos; i += stride) {
        maxval = fmaxf(maxval, inp[idx * T + i]);
    }
    
    shared_mem[tid] = maxval;
    __syncthreads();
    
    // For reduction, each thread works on 2 elements
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_mem[tid] = fmaxf(shared_mem[tid], shared_mem[tid + s]);
        }
        __syncthreads();
    }
    
    // maximum value is at the 0th index
    float max_val = shared_mem[0];
    __syncthreads(); 
    
    // Same pattern for ev
    float sum = 0.0f;
    for (int i = tid; i <= own_pos; i += stride) {
        float ev = expf(inv_temperature * (inp[idx * T + i] - max_val));
        sum += ev;
        out[idx * T + i] = ev;
    }
    
    shared_mem[tid] = sum;
    __syncthreads();
    
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_mem[tid] += shared_mem[tid + s];
        }
        __syncthreads();
    }
    
    float sum_val = shared_mem[0];
    __syncthreads(); 
    
    float norm = 1.0f / sum_val;
    for (int i = tid; i <= own_pos; i += stride) {
        out[idx * T + i] *= norm;
    }

}

#endif // __SOFTMAX_KERNEL_CUH__