#ifndef __LAYERNORM_KERNEL_CUH__
#define __LAYERNORM_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

// Set block size as multiple of warp size (32) 
// Experiment with different block sizes later
#define BLOCK_SIZE 256

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp, const float* weight,
                                         const float* bias, int B, int T, int C) {
      
    int b = blockIdx.x; 
    int t = blockIdx.y; 
    
    // Base index (c == 0) for input/ouput arrays
    int idx = (b * T * C) + (t * C); 

    // Shared memory to store current token vector
    __shared__ float input_sums[BLOCK_SIZE]; 

    int tid = threadIdx.x; 

    // The stride here determines how many elements each thread is loading into shared memory
    // # of elements loaded by each thread is not 2 (like in lectures), instead C / stride (if C is divisble)
    // This is different from the stride in the reduction tree (later)
    int stride = blockDim.x; 
    
    float sum = 0.0f; 
    for (int c = tid; c < C; c += stride){
        sum += inp[idx + c]; 
    }

    input_sums[tid] = (tid < C) ? sum : 0.0f; 
    __syncthreads(); 

    // Parallel reduction algorithm
    // Once BLOCKS_SIZE partial sums are loaded in shared memory, each thread adds 2 elements (similar to lectures)
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2){

        if (tid < s){
            input_sums[tid] += input_sums[tid + s]; 
        }

        __syncthreads(); 
    }

    // Calculate mean 
    float m = input_sums[0] / (float) C; 
    __syncthreads(); 

    // Follow same pattern for variance, reuse the shared memory
    sum = 0.0f; 
    for (int c = tid; c < C; c += stride){
        float diff = inp[idx + c] - m;
        sum += diff * diff; 
    }

    input_sums[tid] = (tid < C) ? sum : 0.0f; 
    __syncthreads(); 

    // Parallel reduction algorithm
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2){

        if (tid < s){
            input_sums[tid] += input_sums[tid + s]; 
        }

        __syncthreads(); 
    }

    // Calculate stdev 
    float inv_std = rsqrtf(input_sums[0] / (float)C + 1e-5f);
    __syncthreads(); 

    // Normalize
    for (int c = tid; c < C; c += stride) {
        float x = inp[idx + c];
        float n = (x - m) * inv_std;
        out[idx + c] = n * weight[c] + bias[c];
    }
}

// Launch kernel here
void layernorm_forward(float* out, float* mean, float* rstd, float* inp, float* weight, float* bias,
                       int B, int T, int C) {
    
    
    // Parallelization Strategy: 
    // One block deals with a single token vector
    // Threads go over channels: 
        // In case C > 256, each thread will have to deal with multiple channels
    // In other words, parallelizing over the two outer for loops of the CPU kernel 
    // Total blocks = B * T


    dim3 block(BLOCK_SIZE, 1, 1); 
    dim3 grid(B, T, 1); 

    layernorm_forward_kernel<<<grid, block>>>(out, mean, rstd, inp, weight, bias, B, T, C); 
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    
}

#endif // __LAYERNORM_KERNEL_CUH__