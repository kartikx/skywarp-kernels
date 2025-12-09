#ifndef __LAYERNORM_KERNEL_CUH__
#define __LAYERNORM_KERNEL_CUH__

#define WARP_SIZE     32        // for warp shuffling from lecture 14

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <cooperative_groups.h>
#include "../utils/cuda_utils.cuh"

using namespace cooperative_groups;

// Set block size as multiple of warp size (32) 
// Experiment with different block sizes later

#ifndef LAYERNORM_BLOCK_SIZE
#define LAYERNORM_BLOCK_SIZE 256
#endif

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp, const float* weight,
                                         const float* bias, int B, int T, int C) {
      
    int b = blockIdx.x; 
    int t = blockIdx.y; 
    
    // Base index (c == 0) for input/ouput arrays
    int idx = (b * T * C) + (t * C); 

    // Shared memory to store current token vector
    __shared__ float input_sums[LAYERNORM_BLOCK_SIZE]; 

    int tid = threadIdx.x; 

    // The stride here determines how many elements each thread is loading into shared memory
    // # of elements loaded by each thread is not 2 (like in lectures), instead C / stride (if C is divisble)
    // This is different from the stride in the reduction tree (later)
    int stride = blockDim.x;

    // Multiwarp Two Stage Shuffling Using Cooperative Groups variables: safer handling of masks & block sizes
    // reference: https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#cooperative-groups
    thread_block g = this_thread_block();
    thread_block_tile<WARP_SIZE> warp = tiled_partition<WARP_SIZE>(this_thread_block());
    
    // 1. Sum (used for mean) value using manual two stage reduction
    float sum = 0.0f; 
    for (int c = tid; c < C; c += stride){
        sum += inp[idx + c]; 
    }

    float partialSum = sum;
    
    // Stage 1 Multi Warp Shuffling: reduction tree inside each warp to use faster registers
    for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
      partialSum += warp.shfl_down(partialSum, shflStride);
    } 
    // combine shared memory
    if(warp.thread_rank() == 0){                     // if last thread in respective warp
      input_sums[tid/warp.size()] = partialSum;       // one partial max per warp in shared memory that will be reduced to one max
    }
    
    g.sync();

    // Stage 2: reduce shared memory[number of warps possible] into single final value
    float finalSum = 0.0f;
    if(tid<warp.size()){
      if(tid < ((blockDim.x + warp.size() -1)/warp.size())){      // only need the number of threads for number of warps
        finalSum = input_sums[tid];
      }
      else{
        finalSum = 0.0f;
      }
      for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
        finalSum += warp.shfl_down(finalSum, shflStride);
      }
      if(tid== 0){              // if last thread in respective warp then write to shared memory
        input_sums[0] = finalSum;       // last value
      }
    }
    g.sync(); 

    // Calculate mean 
    float m = input_sums[0] / (float) C; 
    g.sync();
    
    //==================================

    // Follow same pattern for variance

    // 2. Sum (for standard deviation) value using manual two stage reduction

    sum = 0.0f; 
    for (int c = tid; c < C; c += stride){
        float diff = inp[idx + c] - m;
        sum += diff * diff; 
    }

    // Stage 1 Multi Warp Shuffling: reduction tree inside each warp to use faster registers
    partialSum = sum;
    for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
      partialSum += warp.shfl_down(partialSum, shflStride);
    } 
    // combine shared memory
    if(warp.thread_rank() == 0){                     // if last thread in respective warp
      input_sums[tid/warp.size()] = partialSum;       // one partial max per warp in shared memory that will be reduced to one max
    }
    
    g.sync();

    // Stage 2: reduce shared memory[number of warps possible] into single final value
    finalSum = 0.0f;
    if(tid<warp.size()){
      if(tid< ((blockDim.x + warp.size() -1)/warp.size())){
        finalSum = input_sums[tid];
      }
      else{
        finalSum=0.0f;
      }
      for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
        finalSum += warp.shfl_down(finalSum, shflStride);
      }
      if(tid== 0){              // if last thread in respective warp then write to shared memory
        input_sums[0] = finalSum;       // last value
      }
    }
    g.sync(); 
    
    // Calculate stdev 
    float inv_std = rsqrtf(input_sums[0] / (float)C + 1e-5f);
    g.sync(); 
    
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


    dim3 block(LAYERNORM_BLOCK_SIZE, 1, 1); 
    dim3 grid(B, T, 1); 

    layernorm_forward_kernel<<<grid, block>>>(out, mean, rstd, inp, weight, bias, B, T, C); 
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    
}

#endif // __LAYERNORM_KERNEL_CUH__