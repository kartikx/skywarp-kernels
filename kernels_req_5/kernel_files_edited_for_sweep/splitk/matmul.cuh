#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

// Split-K Implementation:
// [MxK]x[KxN]=[MxN] = [B*TxC]x[OCxC]=[B*TxOC]

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "../utils/cuda_utils.cuh"

using namespace cooperative_groups;

// Accumulation Method of Matmul Partial Sums:
// 0 - atomicAdd
// 1 - reduction

#ifndef MATMUL_SPLITK_METHOD
#define MATMUL_SPLITK_METHOD   0
#endif


// 256, 512
#ifndef REDUCTION_BIAS_BLOCK_SIZE
#define REDUCTION_BIAS_BLOCK_SIZE   256
#endif

// 16, 32

#ifndef TILE_WIDTH_N
#define TILE_WIDTH_N                16
#endif

#ifndef TILE_WIDTH_M
#define TILE_WIDTH_M                16
#endif

#ifndef TILE_WIDTH_K
#define TILE_WIDTH_K                16
#endif

// 1, 3, 5, 7

#ifndef NUM_SPLITS
#define NUM_SPLITS                  1                   // tuning variable for how many times you split K-dimnesions (also number of divisions)
#endif

#define NUM_CHUNKS                  (NUM_SPLITS + 1)    // how many ways the K-dimension gets split into
#define WARP_SIZE                   32

// ---------------------------------------------------------------------------------------
// Atomic Split K:
#if MATMUL_SPLITK_METHOD == 0

__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight, 
                                      const float* bias, int B, int T, int C, int OC) {
    __shared__ float inp_s[TILE_WIDTH_M][TILE_WIDTH_K];
    __shared__ float weight_s[TILE_WIDTH_K][TILE_WIDTH_N];
    int outputTile_Row = blockIdx.y * TILE_WIDTH_M + threadIdx.y;
    int outputTile_Col = blockIdx.x * TILE_WIDTH_N + threadIdx.x;
    
    int chunkIdx = blockIdx.z;                                          // current chunk of split K-dimension                                              // which chunk of K dimension
    int chunkSize = (C + NUM_CHUNKS - 1)/NUM_CHUNKS;                        // ceil(C/NUM_CHUNKS);

    int chunkStart = chunkIdx * chunkSize;
    int chunkEnd = chunkStart + chunkSize;
    if(chunkEnd > C) chunkEnd = C;

    int numTilesinChunk = (((chunkEnd - chunkStart) + TILE_WIDTH_K - 1)/ TILE_WIDTH_K);         // number of K-dimension tiles the current chunk contains


    float acc = 0.0f;
    for (unsigned int k_tile = 0; k_tile < numTilesinChunk; ++k_tile) {
        int k_tile_idx = chunkStart + k_tile * TILE_WIDTH_K;


        if ((outputTile_Row < B*T) && (k_tile_idx + threadIdx.x < chunkEnd)) {
            inp_s[threadIdx.y][threadIdx.x] = inp[outputTile_Row * C + k_tile_idx + threadIdx.x];
        }
        else{
            inp_s[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // Store weight[OC,C] as weight^T[C,OC] (transposed), so we can multiply by inp[B*T,C]
        // Need memory coalescing because you can't have threadIdx.x*const or col*const: 
        if ((k_tile_idx + threadIdx.y < C) && (outputTile_Col < OC)) {
            weight_s[threadIdx.y][threadIdx.x] = weight[outputTile_Col * C + k_tile_idx + threadIdx.y];
        }
        else{
            weight_s[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (unsigned int i = 0; i < TILE_WIDTH_K; ++i) {
            if(k_tile_idx + i < chunkEnd){
                acc += inp_s[threadIdx.y][i] * weight_s[i][threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (outputTile_Row < B*T && outputTile_Col < OC) {
        atomicAdd(&out[outputTile_Row * OC + outputTile_Col], acc);
    }
}

__global__ void add_bias_kernel(float* out, const float* bias,
                    int B, int T, int C, int OC){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = B * T * OC;
    if (idx >= output_size) return;

    // 1D indexing variables:
    int o = idx % OC;
    if(bias != NULL){
        out[idx] += bias[o];
    }

}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int total = B * T * OC;
    
    dim3 blockDim(TILE_WIDTH_N, TILE_WIDTH_M, 1);
    dim3 gridDim(((OC + TILE_WIDTH_N - 1)/ TILE_WIDTH_N), ((B*T + TILE_WIDTH_M - 1)/ TILE_WIDTH_M), NUM_CHUNKS);
    cudaMemset(out, 0, total *sizeof(float));

    matmul_forward_kernel<<<gridDim, blockDim>>>(out, inp, weight, bias, B, T, C, OC);
    cudaDeviceSynchronize();
    dim3 bias_blockDim(REDUCTION_BIAS_BLOCK_SIZE);
    dim3 bias_gridDim((total + REDUCTION_BIAS_BLOCK_SIZE - 1)/ REDUCTION_BIAS_BLOCK_SIZE);
    // add bias once per output element
    if(bias != NULL){
        add_bias_kernel<<<bias_gridDim, bias_blockDim>>>(out, bias, B, T, C, OC);
        cudaDeviceSynchronize();
    }
}


// -----------------------------------------------------------------------------------------
// Reduction Split K:

#elif MATMUL_SPLITK_METHOD == 1

__global__ void matmul_forward_kernel(float* out_partialSums, const float* inp, const float* weight, 
                                      const float* bias, int B, int T, int C, int OC) {
    // Each thread computes one output element: (b, t, o)
    // int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    int output_size = B * T * OC;

    // Each thread block loads a half a chunk of a row from input A & half a column from input B (if # of splits is 1)
    // int chunkIdx = idx/output_size;
    // Note that here the 2 thread blocks are assigned to calculate the same block of output values!
    __shared__ float inp_s[TILE_WIDTH_M][TILE_WIDTH_K];
    __shared__ float weight_s[TILE_WIDTH_K][TILE_WIDTH_N];
    int outputTile_Row = blockIdx.y * TILE_WIDTH_M + threadIdx.y;
    int outputTile_Col = blockIdx.x * TILE_WIDTH_N + threadIdx.x;
    
    int chunkIdx = blockIdx.z;                                          // current chunk of split K-dimension                                              // which chunk of K dimension
    int chunkSize = (C + NUM_CHUNKS - 1)/NUM_CHUNKS;                        // ceil(C/NUM_CHUNKS);

    int chunkStart = chunkIdx * chunkSize;
    int chunkEnd = chunkStart + chunkSize;
    if(chunkEnd > C) chunkEnd = C;                         // if uneven split & the last chunk is less than the full size

    int numTilesinChunk = (((chunkEnd - chunkStart) + TILE_WIDTH_K - 1)/ TILE_WIDTH_K);         // number of K-dimension tiles the current chunk contains


    float acc = 0.0f;
    // Load inputs into shared memory & get local sum or accumulator (acc) for that tile
    // loop over one chunk of K-dimension in tiles
    for (unsigned int k_tile = 0; k_tile < numTilesinChunk; ++k_tile) {
        int k_tile_idx = chunkStart + k_tile * TILE_WIDTH_K;            // which chunk we are on + (like tile idx) which tile we are on


        if ((outputTile_Row < B*T) && (k_tile_idx + threadIdx.x < chunkEnd)) {
            inp_s[threadIdx.y][threadIdx.x] = inp[outputTile_Row * C + k_tile_idx + threadIdx.x];     // inp[B*T][C] A[row][1*TILE_WIDTH + tx] = A[row * K + tile*thread.x]
        }
        else{
            inp_s[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // Store weight[OC,C] as weight^T[C,OC] (transposed), so we can multiply by inp[B*T,C]
        // Need memory coalescing because you can't have threadIdx.x*const or col*const: 
        if ((k_tile_idx + threadIdx.y < C) && (outputTile_Col < OC)) {
            // A[MxK] * B[KxN] = C[MxK]
            // For Classic Matmul:
            // A_s[y][x] = A_s[row][col] = A[row][tile*TILE_WIDTH + tx] = A[row * K + tile*TILE_WIDTH*thread.x]
            // B[tile*TILE_WIDTH + ty][col] = B[(tile*TILE_WIDTH + threadIdx.y)*N + col] = B[(tile*TILE_WIDTH + threadIdx.y)*N + col]

            // For This Transposed:
            // A is same (inp[B*T x C])
            // B^T = B[NxK] (weight[OC x C]) B[row * C + col] --> transpose: B[NxK] = B[col * C + row]
            // here you do B[tile*thread.y * N + col], but since it's transposed B[col * N +  tile*thread.y] = weight[outputTile_Col * C + k_tile_idx + threadIdx.y];

            // weight[OC,C] = weight[row * C + col] --> transpose: weight[C, OC] = weight[col*C + row] = weight[col * C + tile * TILE_WIDTH + threadIdx.y]
            // --> not memory coalesced because weight[outputTile_Col * C + tile * TILE_WIDTH + threadIdx.y] =  weight[(blockIdx.x * TILE_WIDTH_N + threadIdx.x) * C + tile * TILE_WIDTH + threadIdx.y];
            //  ... + threadIdx.x) * C 
            // weight[(k_tile_idx + threadIdx.y) * OC + outputTile_Col]; if not transposed
            weight_s[threadIdx.y][threadIdx.x] = weight[outputTile_Col * C + k_tile_idx + threadIdx.y];     // not memory coalesced now because we have threadIdx.x*const
        }
        else{
            weight_s[threadIdx.y][threadIdx.x] = 0.0f;
        }
        __syncthreads();

        for (unsigned int i = 0; i < TILE_WIDTH_K; ++i) {
            if(k_tile_idx + i < chunkEnd){
                acc += inp_s[threadIdx.y][i] * weight_s[i][threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (outputTile_Row < B*T && outputTile_Col < OC) {
        // atomicAdd(&out[outputTile_Row * OC + outputTile_Col], acc);          // costly directly adding from each block to global memory


        int outIdx = outputTile_Row * OC + outputTile_Col;                      // flattened B*TxOC output index
        // out[chunkIdx][outIdx] --> flattened = chunkIdx * B*T*OC + outIdx
        out_partialSums[chunkIdx * output_size + outIdx] = acc;                 // partial sum for chunk per output elements
    }

}

// Paralell Reduction Over Chunks in K-dimension
// Finds final sum and adds bias to each output element
// only good if large number of K splits
__global__ void matmul_reduction_addbias_kernel(float* partialSums, float* out, const float* bias,
                    int B, int T, int C, int OC){
    // partialSums(chunkIdx, B*T*OC)
    // out(B*T, OC)
    // one block be responsible for each output element
    int outIdx = blockIdx.x;
    int stride = blockDim.x;
    int tid = threadIdx.x;
    int o = outIdx % OC;

    __shared__ float chunkSums[REDUCTION_BIAS_BLOCK_SIZE/WARP_SIZE];
    thread_block g = this_thread_block();
    thread_block_tile<WARP_SIZE> warp = tiled_partition<WARP_SIZE>(this_thread_block());

    int output_size = B * T * OC;
    if (outIdx >= output_size) return;
    // 1. Load partial sum of each chunk into registers
    float chunkSum = 0.0f;
    for(int chunk = tid; chunk < NUM_CHUNKS; chunk+= stride){
        chunkSum += partialSums[chunk * output_size + outIdx];
    }
    // 2. (Stage 1) Reduce those down within a warp
    for(int s = WARP_SIZE / 2; s > 0; s/=2){    
        chunkSum += warp.shfl_down(chunkSum, s);
    }
    
    // 2. Combine Shared Memory
    if((tid%WARP_SIZE) == 0){                   // if last thread in warp
        chunkSums[tid/WARP_SIZE] = chunkSum;
    }
    g.sync();

    // 3. (Stage 2) Reduce Shared Memory Down to Single Final Value 
    float finalSum = 0.0f;
    if((tid<WARP_SIZE)){                                            // if last warp (idx = 0) (threadIdx's < how many in one warp)
        if(tid < ((blockDim.x + WARP_SIZE - 1)/WARP_SIZE)){
            finalSum = chunkSums[tid];
        }
        else{
            finalSum = 0.0f;
        }
        for(int s = WARP_SIZE / 2; s > 0; s/=2){    
            finalSum += warp.shfl_down(finalSum, s);
        }

        if(tid == 0){                                   // if last thread in last warp (threadIdx = 0 & warp idx = 0)
            out[outIdx] = finalSum;
            // add bias once per output element
            if(bias != NULL){
                out[outIdx] += bias[o];
            }
        }
    }
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int total = B * T * OC;
    float* out_partialSums;         // output: of matmul_forward_kernel input: of matmul_reduction_addbias_kernel
    cudaCheck(cudaMalloc(&out_partialSums, NUM_CHUNKS * total * sizeof(float)));
    
    dim3 blockDim(TILE_WIDTH_N, TILE_WIDTH_M, 1);
    // inp(B,T,C) * weight(OC,C) = inp(B,T,C) * weight^T(C,OC) = inp(B*T,C) * weight^T(C,OC) = out(B*T,OC)
    // Flattened B & T into one dimension because batch is so small

    // (If K split in 2) Two thread blocks per output tile out[MxN] b/c  we have a 3D grid --> NUM_CHUNKS * N (blockIdx.y) x M (blockIdx.x)
    // Normally there is one thread block per output tile
    // From Lecture 16: Note that here the 2 thread blocks are assigned to calculate the same block of output values!
    dim3 gridDim(((OC + TILE_WIDTH_N - 1)/ TILE_WIDTH_N), ((B*T + TILE_WIDTH_M - 1)/ TILE_WIDTH_M), NUM_CHUNKS);

    matmul_forward_kernel<<<gridDim, blockDim>>>(out_partialSums, inp, weight, bias, B, T, C, OC);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    dim3 reduction_bias_blockDim(REDUCTION_BIAS_BLOCK_SIZE);
    dim3 reduction_bias_gridDim(total, 1, 1);
    
    matmul_reduction_addbias_kernel<<<reduction_bias_gridDim, reduction_bias_blockDim>>>(out_partialSums, out, bias, B, T, C, OC);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    cudaFree(out_partialSums);
}
#else
#endif // MATMUL_SPLITK_METHOD

#endif // __MATMUL_KERNEL_CUH__