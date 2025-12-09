#ifndef __SOFTMAX_KERNEL_CUH__
#define __SOFTMAX_KERNEL_CUH__

#define WARP_SIZE     32        // for warp shuffling from lecture 14
// need safer method for mask in case block size is too small, but likely won't have for gpt2

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <cooperative_groups.h>
#include "../utils/cuda_utils.cuh"

using namespace cooperative_groups;

__global__ void softmax_forward_kernel(float* out, float inv_temperature, const float* inp, int N, int T) {
        
    // The row that is processed by this block
    int idx = blockIdx.x;

    // Position in sequence (for mask)
    int own_pos = idx % T;
 
    // we change the block size for this kernel in attention.cuh
    extern __shared__ float shared_mem[];
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Each thread loads multiple elements for this row (strided) 
    // Same pattern as in layernorm

    // Multiwarp Two Stage Shuffling Using Cooperative Groups variables: safer handling of masks & block sizes
    // reference: https://docs.nvidia.com/cuda/archive/12.4.1/cuda-c-programming-guide/index.html#cooperative-groups
    thread_block g = this_thread_block();
    thread_block_tile<WARP_SIZE> warp = tiled_partition<WARP_SIZE>(this_thread_block());
    // 1. Max value using two stage reduction

    float partialMax = -FLT_MAX;
    for (int i = tid; i <= own_pos; i += stride) {
        partialMax = fmaxf(partialMax, inp[idx * T + i]);     // load/compute partial max of each row from global into registers
    }
    
    // Stage 1 Multi Warp Shuffling: reduction tree inside each warp to use faster registers
    for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
      partialMax = fmaxf(partialMax, warp.shfl_down(partialMax, shflStride));
    } 
    // combine shared memory: last thread in warp submits partial sum to shared memory
    if(warp.thread_rank() == 0){                     // if (tid%WARP_SIZE == 0): if last thread in respective warp
      shared_mem[tid/warp.size()] = partialMax;       // one partial max per warp in shared memory that will be reduced to one max
    }
    
    g.sync();                                // could use __syncthreads();

    // Stage 2: reduce shared memory[number of warps possible] into single final value
    float finalmaxval = -FLT_MAX;
    if((tid/warp.size()) == 0){                                   // warp 0 is last warp to reduce all partialvalues from other warps (is this all warp shuffling or just lecture)
      if(tid < ((blockDim.x + warp.size() -1)/warp.size())){      // only need the number of threads for number of warps
        finalmaxval = shared_mem[tid];
      }
      else{
        finalmaxval = -FLT_MAX;
      }
      for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
        finalmaxval = fmaxf(finalmaxval, warp.shfl_down(finalmaxval, shflStride));
      }
      if(tid== 0){              // if last thread in respective warp then write to shared memory
        shared_mem[0] = finalmaxval;       // last value
      }
    }
    g.sync(); 
    
    // maximum value is at the 0th index
    finalmaxval = shared_mem[0];
    
    //======================================

    // 2. Sum value

    // Same pattern for ev
    float sum = 0.0f;
    for (int i = tid; i <= own_pos; i += stride) {
        float ev = expf(inv_temperature * (inp[idx * T + i] - finalmaxval));
        sum += ev;
        out[idx * T + i] = ev;
    }
    
    // Stage 1 Multi Warp Shuffling: reduction tree inside each warp to use faster registers
    float partialSum = sum;
    for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
      partialSum += warp.shfl_down(partialSum, shflStride);
    } 
    // combine shared memory
    if(warp.thread_rank() == 0){                     // if last thread in respective warp
      shared_mem[tid/warp.size()] = partialSum;       // one partial max per warp in shared memory that will be reduced to one max
    }
    
    g.sync();

    // Stage 2: reduce shared memory[number of warps possible] into single final value
    float finalSum = 0.0f;
    if((tid/warp.size()) == 0){
      if(tid< ((blockDim.x + warp.size() -1)/warp.size())){
        finalSum = shared_mem[tid];
      }
      else{
        finalSum=0.0f;
      }
      for(unsigned int shflStride = warp.size()/2; shflStride > 0; shflStride /= 2){
        finalSum += warp.shfl_down(finalSum, shflStride);
      }
      if(tid== 0){              // if last thread in respective warp then write to shared memory
        shared_mem[0] = finalSum;       // last value
      }
    }
    g.sync(); 
    
    float sum_val = shared_mem[0];
    g.sync(); 
    
    float norm = 1.0f / sum_val;
    for (int i = tid; i <= own_pos; i += stride) {
        out[idx * T + i] *= norm;
    }

}

#endif // __SOFTMAX_KERNEL_CUH__