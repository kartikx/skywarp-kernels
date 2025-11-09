#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "../kernels/softmax.cuh"
#include <mma.h>

using namespace nvcuda;

#define PERMUTE_BLOCK_SIZE 256
#define UNPERMUTE_BLOCK_SIZE 256
#define ATTN_TILE_SIZE 32  // Tile size for attention kernels (32x32 = 1024 threads max)

// Tensor core configuration for attention
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 8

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

// Tensor core version of Q@K^T: [B*NH, T, HS] @ [B*NH, HS, T] -> [B*NH, T, T]
// Each block computes a 16×16 tile of the output using WMMA
// Grid: (CEIL_DIV(T,16), CEIL_DIV(T,16), B*NH), Block: 128 threads (4 warps)
__global__ void pre_attn_wmma_kernel(float* preatt, const float* q, const float* k,
                                      int B, int NH, int T, int HS) {
    // Each block handles one 16×16 output tile
    int batch_idx = blockIdx.z;  // Which (B,NH) batch
    int tile_row = blockIdx.y;   // Which 16-row tile of Q (output rows)
    int tile_col = blockIdx.x;   // Which 16-row tile of K (output cols)

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    // Only use first warp for WMMA (16×16 tile)
    // Other warps can be used for loading shared memory or other tiles
    if (warp_id != 0) return;

    // WMMA fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Initialize accumulator to zero
    wmma::fill_fragment(c_frag, 0.0f);

    // Compute starting addresses for this tile
    const float* q_tile_start = q + batch_idx * T * HS + tile_row * WMMA_M * HS;
    const float* k_tile_start = k + batch_idx * T * HS + tile_col * WMMA_N * HS;
    float* preatt_tile_start = preatt + batch_idx * T * T + tile_row * WMMA_M * T + tile_col * WMMA_N;

    // Loop over HS dimension in chunks of WMMA_K (8)
    // For HS=64, this is 8 iterations
    for (int k_idx = 0; k_idx < HS; k_idx += WMMA_K) {
        // Load Q tile: [16, 8] from [16, HS] with row_major
        wmma::load_matrix_sync(a_frag, q_tile_start + k_idx, HS);

        // Load K tile: [16, 8] from [16, HS] with col_major (transpose)
        // We need K^T, so we load K in column-major order
        wmma::load_matrix_sync(b_frag, k_tile_start + k_idx, HS);

        // Multiply and accumulate
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Store result: [16, 16] tile to preatt
    wmma::store_matrix_sync(preatt_tile_start, c_frag, T, wmma::mem_row_major);
}

// Fallback kernel for non-16-aligned T (handles remainder rows)
__global__ void pre_attn_fallback_kernel(float* preatt, const float* q, const float* k,
                                          int B, int NH, int T, int HS, int T_aligned) {
    int batch_idx = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y + T_aligned;  // Start from aligned boundary
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= T || col >= T) return;

    const float* q_row = q + batch_idx * T * HS + row * HS;
    const float* k_row = k + batch_idx * T * HS + col * HS;

    float sum = 0.0f;
    for (int i = 0; i < HS; i++) {
        sum += q_row[i] * k_row[i];
    }

    preatt[batch_idx * T * T + row * T + col] = sum;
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

// Tensor core version of P@V: [B*NH, T, T] @ [B*NH, T, HS] -> [B*NH, T, HS]
// Each block computes a 16×16 tile of the output using WMMA
// Grid: (CEIL_DIV(HS,16), CEIL_DIV(T,16), B*NH), Block: 128 threads (4 warps)
__global__ void attn_matmul_wmma_kernel(float* vaccum, const float* att, const float* v,
                                         int B, int NH, int T, int HS) {
    // Each block handles one 16×16 output tile
    int batch_idx = blockIdx.z;  // Which (B,NH) batch
    int tile_row = blockIdx.y;   // Which 16-row tile of att (output rows in T dimension)
    int tile_col = blockIdx.x;   // Which 16-col tile of v (output cols in HS dimension)

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    // Only use first warp for WMMA (16×16 tile)
    if (warp_id != 0) return;

    // WMMA fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                   wmma::precision::tf32, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Initialize accumulator to zero
    wmma::fill_fragment(c_frag, 0.0f);

    // Compute starting addresses for this tile
    const float* att_tile_start = att + batch_idx * T * T + tile_row * WMMA_M * T;
    const float* v_tile_start = v + batch_idx * T * HS + tile_col * WMMA_N;
    float* vaccum_tile_start = vaccum + batch_idx * T * HS + tile_row * WMMA_M * HS + tile_col * WMMA_N;

    // Loop over T dimension in chunks of WMMA_K (8)
    // T can be variable, so we process it in 8-element chunks
    int T_aligned = (T / WMMA_K) * WMMA_K;

    for (int k_idx = 0; k_idx < T_aligned; k_idx += WMMA_K) {
        // Load att tile: [16, 8] from [16, T] with row_major
        wmma::load_matrix_sync(a_frag, att_tile_start + k_idx, T);

        // Load v tile: [8, 16] from [T, HS] with row_major
        // Each row of v has HS elements, and we want 8 rows starting at k_idx
        wmma::load_matrix_sync(b_frag, v_tile_start + k_idx * HS, HS);

        // Multiply and accumulate
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Handle remainder if T is not a multiple of 8
    if (T_aligned < T) {
        // For simplicity, we'll let the fallback kernel handle non-aligned portions
        // A more optimized version would handle this within the WMMA kernel
    }

    // Store result: [16, 16] tile to vaccum
    wmma::store_matrix_sync(vaccum_tile_start, c_frag, HS, wmma::mem_row_major);
}

// Fallback kernel for P@V when T or HS are not 16-aligned
__global__ void attn_matmul_fallback_kernel(float* vaccum, const float* att, const float* v,
                                             int B, int NH, int T, int HS,
                                             int T_aligned, int HS_aligned) {
    int batch_idx = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Handle rows in aligned region but columns in remainder
    if (row < T && col >= HS_aligned && col < HS) {
        const float* att_row = att + batch_idx * T * T + row * T;
        const float* v_col = v + batch_idx * T * HS + col;

        float sum = 0.0f;
        for (int k = 0; k < T; k++) {
            sum += att_row[k] * v_col[k * HS];
        }
        vaccum[batch_idx * T * HS + row * HS + col] = sum;
    }

    // Handle rows in remainder region (all columns)
    if (row >= T_aligned && row < T && col < HS) {
        const float* att_row = att + batch_idx * T * T + row * T;
        const float* v_col = v + batch_idx * T * HS + col;

        float sum = 0.0f;
        for (int k = 0; k < T; k++) {
            sum += att_row[k] * v_col[k * HS];
        }
        vaccum[batch_idx * T * HS + row * HS + col] = sum;
    }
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

    // Attention matmul: Q @ K^T with tensor cores
    // Compute pre-attention scores (B, NH, T, T)
    float* preatt = inp;

    int T_aligned = (T / WMMA_M) * WMMA_M;  // Align to 16

    if (T_aligned > 0) {
        // Use tensor core kernel for aligned portion
        dim3 wmma_grid(CEIL_DIV(T_aligned, WMMA_M), CEIL_DIV(T_aligned, WMMA_M), B * NH);
        dim3 wmma_block(128);  // 4 warps (only first warp used currently)
        pre_attn_wmma_kernel<<<wmma_grid, wmma_block>>>(preatt, q, k, B, NH, T_aligned, HS);
    }

    if (T > T_aligned) {
        // Use fallback kernel for remainder rows/cols
        int T_remainder = T - T_aligned;
        dim3 fallback_grid(CEIL_DIV(T, 32), CEIL_DIV(T_remainder, 32), B * NH);
        dim3 fallback_block(32, 32);
        pre_attn_fallback_kernel<<<fallback_grid, fallback_block>>>(preatt, q, k, B, NH, T, HS, T_aligned);
    }

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // perform row-wise softmax
    float scale = 1.0 / sqrtf(HS);
    softmax_forward_kernel<<<B * NH, T>>>(att, scale, preatt, B * NH, T);

    float* vaccum = inp;
    // Attention matmul: P @ V with tensor cores
    // (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)

    int HS_aligned = (HS / WMMA_N) * WMMA_N;  // For HS=64, this is 64

    if (T_aligned > 0 && HS_aligned > 0) {
        // Use tensor core kernel for aligned portion
        dim3 wmma_grid(CEIL_DIV(HS_aligned, WMMA_N), CEIL_DIV(T_aligned, WMMA_M), B * NH);
        dim3 wmma_block(128);  // 4 warps
        attn_matmul_wmma_kernel<<<wmma_grid, wmma_block>>>(vaccum, att, v, B, NH, T, HS);
    }

    if (T > T_aligned || HS > HS_aligned) {
        // Use fallback kernel for remainder
        dim3 fallback_grid(CEIL_DIV(HS, 32), CEIL_DIV(T, 32), B * NH);
        dim3 fallback_block(32, 32);
        attn_matmul_fallback_kernel<<<fallback_grid, fallback_block>>>(
            vaccum, att, v, B, NH, T, HS, T_aligned, HS_aligned);
    }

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