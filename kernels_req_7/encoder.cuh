#ifndef ENCODER_FORWARD_KERNEL_CUH
#define ENCODER_FORWARD_KERNEL_CUH

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

// Set block size as multiple of warp size (32) 
// Experiment with different block sizes later
#define BLOCK_SIZE 256

__global__ void encoder_forward_kernel(float* __restrict__ out, const int* __restrict__ inp, const float* __restrict__ wte, const float* __restrict__ wpe,
                                       int B, int T, int C) {
    // Implement this

    int b = blockIdx.x; 
    int token_pos = blockIdx.y;
    
    // Index in the output array for embedding dim 0
    int out_idx = b * T * C + token_pos * C;

    // Token id for token_pos
    int token = inp[b * T + token_pos];

    int tid = threadIdx.x;
    int stride = blockDim.x;

    for (int c = tid; c < C; c += stride) {
        out[out_idx + c] = wte[token * C + c] + wpe[token_pos * C + c];
    }

}

// Launch kernel here
void encoder_forward(float* __restrict__ out, const int* __restrict__ inp, const float* __restrict__ wte, const float* __restrict__ wpe,
                                       int B, int T, int C) {
    // Implement this

    // Ouptut = [B, T, C] 

    // Parallelization Strategy: 
    // Parallelize over the outer 2 for loops in the CPU kernel 
    // Threads go over the embedding dimension 
    dim3 block(BLOCK_SIZE, 1, 1); 

    // B * T blocks
    // blockIdx.x = 0 .. B 
    // blockIdx.y = 0 .. T 
    dim3 grid(B, T); 
    encoder_forward_kernel<<<grid, block>>>(out, inp, wte, wpe, B, T, C); 

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

}


#endif // ENCODER_FORWARD_KERNEL_CUH