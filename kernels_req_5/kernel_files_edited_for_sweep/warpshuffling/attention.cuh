#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "softmax.cuh"

#define PERMUTE_BLOCK_SIZE 256
#define UNPERMUTE_BLOCK_SIZE 256
#define ATTN_TILE_SIZE 32  // Tile size for attention kernels (32x32 = 1024 threads max)

#ifndef SOFTMAX_BLOCK_SIZE
#define SOFTMAX_BLOCK_SIZE 256
#endif

// input: [B, T, 3*C]
// input is q, k, v such that each is of size dimension C. Access B -> T -> BH -> D
// d = HS = C/NH
// We want to split it up by head such that the access is B -> NH -> T -> D.
// B: Batch, T: Tokens, NH: Number of heads, d: Dimensionality of the heads. 
__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int d) {
    // We launch our grid to cover the output (permuted) This would be B -> NH -> T -> D
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;

    int d_ = output_idx % d;
    int n = (output_idx / d) % T;
    int nh_idx = (output_idx / (d * T)) % NH;
    int b = (output_idx / (d * T * NH));

    // Input follows the indexing scheme B -> T -> NH -> D
    int input_idx = b * (T * 3 * NH * d) + n * (3 * NH * d) + nh_idx * d + d_;

    // TODO - it should not happen, but if bugs arise we can also check input_idx to be in the range of input_size.
    // int input_size = B * T * 3 * NH * d;

    int output_size = B * T * NH * d;
    if (output_idx < output_size) {
        q[output_idx] = inp[input_idx];
        k[output_idx] = inp[input_idx + (NH * d)];
        v[output_idx] = inp[input_idx + (2 * NH * d)];
    } 
}

__global__ void unpermute_kernel(float* inp, float *out, int B, int T, int NH, int d) {
    // Linear index will be from 0 .. B * N * NH * d, which we treat as the output_index (unpermuted) (B -> N -> NH -> d)
    // Output index = b * (B * N * NH * d) + n * (NH * d) + (nh_idx * d) + d_
    // Input index is permuted (B -> NH -> N -> D)

    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;

    int d_ = output_idx % d;
    int nh_idx = (output_idx / d) % NH;
    int n = (output_idx / (d * NH)) % T;
    int b = output_idx / (d * NH * T);

    int input_idx = b * (NH * T * d) + nh_idx * (T * d) + n * (d) + d_;

    size_t input_size = B * T * NH * d;
    size_t output_size = input_size;
    if (output_idx < output_size && input_idx < input_size) {
        out[output_idx] = inp[input_idx];
    }
}

// q and k are (B, NH, T, HS)
// preatt is (B, NH, T, T)
// Tiled version: launched with grid(B * NH, CEIL_DIV(T, TILE), CEIL_DIV(T, TILE)) and block(TILE, TILE)
// consider when B = NH = 1, Q is (T, HS), K is (T, HS), preatt is [T, T]
// out[i, j] = (sum over k = 0 to k = HS-1) Q[i, k] * K^T[k, j]
//           = (sum over k = 0 to k = HS-1) Q[i, k] * K[j, k]
__global__ void pre_attn_kernel(float* preatt, float* q, float* k, int B, int NH, int T, int HS) {
    int batch_idx = blockIdx.x;
    // Compute global x, y from block and thread indices
    int x = blockIdx.y * blockDim.x + threadIdx.x;
    int y = blockIdx.z * blockDim.y + threadIdx.y;
    
    // Boundary check
    if (x >= T || y >= T) {
        return;
    }
    
    float* q_start = q + batch_idx * T * HS + x * HS;
    float* k_start = k + batch_idx * T * HS + y * HS;
    float sum = 0.0f;
    for (int k = 0; k < HS; k++) {
        sum += q_start[k] * k_start[k];
    }
    preatt[batch_idx * T * T + x * T + y] = sum;
}

// Attention matmul: P @ V, where P holds the attention probabilities
// (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
//          att  @ v -> vaccum
// Tiled version: launched with grid(B * NH, CEIL_DIV(T, TILE), CEIL_DIV(HS, TILE)) and block(TILE, TILE)
// consider when B = NH = 1, att is (T, T), v is (T, HS)
// out[i, j] = (sum over k = 0 to k = T-1) att[i, k] * v[k, j]
__global__ void attn_matmul_kernel(float* vaccum, float* att, float* v, int B, int NH, int T, int HS) {
    int batch_idx = blockIdx.x;
    // Compute global x (row in T), y (col in HS) from block and thread indices
    int x = blockIdx.y * blockDim.x + threadIdx.x;
    int y = blockIdx.z * blockDim.y + threadIdx.y;
    
    // Boundary check
    if (x >= T || y >= HS) {
        return;
    }
    
    float* att_row_start = att + batch_idx * T * T + x * T;
    float* v_batch_start = v + batch_idx * T * HS;
    float sum = 0.0f;
    for (int k = 0; k < T; k++) {
        sum += att_row_start[k] * v_batch_start[k * HS + y];
    }
    vaccum[batch_idx * T * HS + x * HS + y] = sum;
}

// Launch all kernels related to attention here
void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH) {
    // Note: `inp` is re-used as a scratch buffer.
    // Its contents will be overwritten by this function.

    // inp is (B, T, 3C) QKV
    // preatt, att are (B, NH, T, T)
    // output is (B, T, C)
    int HS = C / NH; // head size

    // permute and separate inp from (B, T, 3, NH, HS) to 3X (B, NH, T, HS)
    float *q, *k, *v;
    q = qkvr + 0 * B * T * C;
    k = qkvr + 1 * B * T * C;
    v = qkvr + 2 * B * T * C;

    size_t permute_output_size = B * NH * T * HS;
    dim3 permuteBlockDim(PERMUTE_BLOCK_SIZE);
    dim3 permuteGridDim(CEIL_DIV(permute_output_size, PERMUTE_BLOCK_SIZE));

    permute_kernel<<<permuteGridDim, permuteBlockDim>>>(q, k, v, inp, B, T, NH, HS);

    // Attention matmul: Q @ K^T
    // Compute pre-attention scores (B, NH, T, T)
    float* preatt = inp;
    dim3 preatt_block(ATTN_TILE_SIZE, ATTN_TILE_SIZE);
    dim3 preatt_grid(B * NH, CEIL_DIV(T, ATTN_TILE_SIZE), CEIL_DIV(T, ATTN_TILE_SIZE));
    pre_attn_kernel<<<preatt_grid, preatt_block>>>(preatt, q, k, B, NH, T, HS);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    
    // perform row-wise softmax
    float scale = 1.0 / sqrtf(HS);
    // int softmax_block_size = 256; 

    // @Weili: need to change the launch configuration for this kernel
    // With the current configuration, each thread computes a separate row 
    // For reduction, we want each thread in the block to work on the same row 
    // and accumulate the computation for each thread
    // softmax_forward_kernel<<<B * NH, T>>>(att, scale, preatt, B * NH, T); 

    softmax_forward_kernel<<<B * NH * T, SOFTMAX_BLOCK_SIZE, SOFTMAX_BLOCK_SIZE * sizeof(float)>>>(att, scale, preatt, B * NH, T); 
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    float* vaccum = inp;
    // Attention matmul: P @ V, where P holds the attention probabilities
    // (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
    dim3 attn_matmul_block(ATTN_TILE_SIZE, ATTN_TILE_SIZE);
    dim3 attn_matmul_grid(B * NH, CEIL_DIV(T, ATTN_TILE_SIZE), CEIL_DIV(HS, ATTN_TILE_SIZE));
    attn_matmul_kernel<<<attn_matmul_grid, attn_matmul_block>>>(vaccum, att, v, B, NH, T, HS);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // Invoke Unpermute kernel at the end.
    dim3 unpermuteBlockDim(UNPERMUTE_BLOCK_SIZE);
    dim3 unpermuteGridDim(CEIL_DIV(permute_output_size, UNPERMUTE_BLOCK_SIZE));
    unpermute_kernel<<<unpermuteGridDim, unpermuteBlockDim>>>(vaccum, out, B, T, NH, HS);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
}

#endif // __ATTENTION_CUH__