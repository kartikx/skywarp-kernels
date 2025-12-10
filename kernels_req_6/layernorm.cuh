#ifndef __LAYERNORM_KERNEL_CUH__
#define __LAYERNORM_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

// Set block size as multiple of warp size (32) 
// Experiment with different block sizes later
#define BLOCK_SIZE 256

// test_gpt2 is using GPT2 124M. 
// hidden size for GPT 124M is 768.
// we MAX_C which is a safe upper bound for hidden size for GPT2, despite the model size
// 2 * MAX_C * 4 bytes must fit in const mem
#define MAX_C 1024

// store weight and bias for each layer in constant memory
__constant__ float d_ln_weight[MAX_C];
__constant__ float d_ln_bias[MAX_C];

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp,
                                         int B, int T, int C) {
    
    int b = blockIdx.x;
    int t = blockIdx.y;
    
    // linear token index
    int token_index = b * T + t;
    
    // base index in inp/out for this token: (b * T + t) * C
    int base = token_index * C;
    
    // Need to increment by stride because C > # of threads in the block 
    // So each thread computes multiple channels, after every stride increment
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // Shared memory array of BLOCK_SIZE 
    // This array will accumulate the partial computations of sum for each thread
    // Array is prefered over a shared memory float variable, which would have to be atomic (slower)
    // to prevent race conditions between threads
    __shared__ float t_sums[BLOCK_SIZE];

    // Shared memory to hold the accumulated mean and var across threads
    __shared__ float acc_mean;
    __shared__ float acc_std;
    
    float sum = 0.0f; 
    for (int c = tid; c < C; c += stride) {
        sum += inp[base + c];
    }

    // Wait for all threads to write their partial sums to shared memory 
    t_sums[tid] = (tid < C) ? sum : 0.0f;
    __syncthreads();

    // Accumulate all the partial sum 
    // Thread 0 does this
    // This is very inefficient, I came across 'parallel reduction' 
    // which is a common pattern to optimize this sort of computation. 
    // Left for later optimizations. 
    float m;
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.x; i++) {
            total += t_sums[i];
        }

        // Here m is thread local
        m = total / (float)C;
        acc_mean = m;
    }
    __syncthreads();
    // Broadcast accumulated sum to all threads
    m = acc_mean;

    // Similar partial variance pattern follows with calculating variance 
    sum = 0.0f; 
    for (int c = tid; c < C; c += stride) {
        float diff = inp[base + c] - m;
        sum += diff * diff;
    }

    // Wait for all threads to write their partial var to shared memory 
    t_sums[tid] = (tid < C) ? sum : 0.0f;
    __syncthreads();

    // Thread 0 accumulates partial variance 
    // This is very inefficient, optimize using parallel reduction later. 
    float s;
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < blockDim.x; i++) {
            total += t_sums[i];
        }
        s = rsqrtf(total / (float)C + 1e-5f);
        acc_std = s;
    }
    __syncthreads();
    // Broadcast accumulated var to all threads
    s = acc_std;

    // Normalize
    for (int c = tid; c < C; c += stride) {
        float x = inp[base + c];
        float n = (x - m) * s;
        out[base + c] = n * d_ln_weight[c] + d_ln_bias[c];
    }

}

// Launch kernel here
void layernorm_forward(float* out, float* mean, float* rstd, float* inp, float* weight, float* bias,
                       int B, int T, int C) {
        
    // Copy weight and bias to constant memory 
    cudaCheck(cudaMemcpyToSymbol(d_ln_weight, weight, C * sizeof(float), 0, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpyToSymbol(d_ln_bias,   bias,   C * sizeof(float), 0, cudaMemcpyHostToDevice));
    
    // Parallelization Strategy: 
    // One block deals with a single token (might not be best for occupancy, profile later) 
    // Threads go over channels: 
        // In case C > 256, each thread will have to deal with multiple channels
    // In other words, parallelizing over the two outer for loops of the CPU kernel 
    // Total blocks = B * T
    

    dim3 block(BLOCK_SIZE, 1, 1); 
    dim3 grid(B, T, 1); 

    layernorm_forward_kernel<<<grid, block>>>(out, mean, rstd, inp, B, T, C); 
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    
}

#endif // __LAYERNORM_KERNEL_CUH__