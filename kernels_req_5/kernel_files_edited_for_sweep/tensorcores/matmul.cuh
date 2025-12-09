#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#include <mma.h>
using namespace nvcuda;

// fragment dim config TF32 precision as required in M2_README.md
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 8

// tunable hyper parameters/config
#ifndef BLOCK_DIM_X
#define BLOCK_DIM_X 128 // must be a multiple of 32
#endif
#ifndef BLOCK_DIM_Y
#define BLOCK_DIM_Y 4 
#endif
#ifndef BLOCK_SIZE_1D
#define BLOCK_SIZE_1D 256
#endif

// Fallback kernel for non-aligned M values
// This is a simple 1D kernel where each thread computes one output row
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight,
                                      int M, int K, int N) {
    int idx_m = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_m >= M) {
        return;
    }

    // Each thread computes one full row of the output
    for (int idx_n = 0; idx_n < N; idx_n++) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            // inp @ weight^T: inp[idx_m, k] * weight^T[k, idx_n]
            // weight^T[k, idx_n] = weight[idx_n, k]
            sum += inp[idx_m * K + k] * weight[idx_n * K + k];
        }
        out[idx_m * N + idx_n] = sum;
    }
}

__global__ void matmul_wmma_kernel(float* out, const float* inp, const float* weight, 
                                      const float* bias, int M, int K, int N) {
    int warp_idx_m = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int warp_idx_n = blockIdx.y * blockDim.y + threadIdx.y;

    int m_idx = warp_idx_m * WMMA_M;
    int n_idx = warp_idx_n * WMMA_N;

    if (m_idx >= M || n_idx >= N) {
        return;
    }

    // below we program at a warp level

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, 
                   wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, 
                   wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k+= WMMA_K) {
        wmma::load_matrix_sync(a_frag, inp + m_idx * K + k, K);
        wmma::load_matrix_sync(b_frag, weight + n_idx * K + k, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    wmma::store_matrix_sync(out + m_idx * N + n_idx, c_frag, N, wmma::mem_row_major);
}

__global__ void add_bias_kernel(float* out, const float* bias, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    
    int col = idx % N;
    out[idx] += bias[col];
}

// weight shape [OC, C]
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    // inp @ weight^T + bias -> out
    // (B×T) × C @ C × OC -> (B×T) × OC
    // (B×T) might not always be a multiple of 16
    // here we assume C and OC are multiples of 16
    int M = B * T;
    int N = OC;
    int K = C;
    int M_aligned = (M/WMMA_M) * WMMA_M;
    int M_remained = M - M_aligned;

    if (M_aligned > 0) {
        // Each block has BLOCK_DIM_X threads in X, which is BLOCK_DIM_X/32 warps
        // Each warp processes WMMA_M rows, so each block processes (BLOCK_DIM_X/32)*WMMA_M rows
        // In the N dimension, each block has BLOCK_DIM_Y threads, each thread is one warp
        // Each warp processes WMMA_N columns, so each block processes BLOCK_DIM_Y*WMMA_N columns
        int warps_per_block_m = BLOCK_DIM_X / 32;
        int rows_per_block = warps_per_block_m * WMMA_M;
        int cols_per_block = BLOCK_DIM_Y * WMMA_N;

        dim3 gridDim(CEIL_DIV(M_aligned, rows_per_block), CEIL_DIV(N, cols_per_block), 1);
        dim3 blockDim(BLOCK_DIM_X, BLOCK_DIM_Y, 1);
        matmul_wmma_kernel<<<gridDim, blockDim>>>(out, inp, weight, bias, M_aligned, C, OC);
    }

    if (M_remained > 0) {
        // Simple fallback for non-aligned rows
        int blocks = CEIL_DIV(M_remained, BLOCK_SIZE_1D);
        matmul_forward_kernel<<<blocks, BLOCK_SIZE_1D>>>(out+M_aligned*N, inp+M_aligned*K, weight, M_remained, K, N);
    }

    if (bias != NULL) {
        int total_elements = M * N;
        int blocks = CEIL_DIV(total_elements, BLOCK_SIZE_1D);
        add_bias_kernel<<<blocks, BLOCK_SIZE_1D>>>(out, bias, M, N);
    }

    cudaDeviceSynchronize();
}

#endif // __MATMUL_KERNEL_CUH__
