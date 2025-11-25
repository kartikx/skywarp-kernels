#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
// import assert
#include <cassert>
#include <cmath>

// define cdiv with guard
#ifndef CDIV
#define CDIV(x, y) (((x) + (y) - 1) / (y))
#endif

#include <mma.h>
using namespace nvcuda;
#define WMMA_M 16  // Output tile rows
#define WMMA_N 16  // Output tile cols
#define WMMA_K 8   // Inner dimension (K for TF32)

#define FA_BLOCK_SIZE_1D 128

template<int Br, int Bc, int d>
// each block outputs (Br, d) for one head of one batch
__global__ void flash_attn_v1_kernel(float* __restrict__ out, // with logical shape (batchsize, seq_len, num_heads, head_dim)
                                    // aka (batchsize, seq_len, C) where C = num_heads * head_dim
                                 const float* __restrict__ inp, // physical shape (batchsize, seq_len, 3 * channels)
                                 // with logical shape (batchsize, seq_len, 3, num_heads, head_dim)
                                 // where channels = num_heads * head_dim
                                 // within the (3 * channel) dim, ordered as [All_Q, All_K, All_V]
                                 // within each of Q, K, V, ordered as [head1, head2, ..., headN]
                                 int batchsize, 
                                 int seq_len, 
                                 int head_dim, 
                                 int num_heads,
                                 int hidden_dim,
                                 float scale,
                                 // strides for inp
                                 int inp_stride_b, int inp_stride_t, int inp_stride_h,
                                 // strides for out
                                 int out_stride_b, int out_stride_t, int out_stride_h
                                 ) {
    // each block handles (Br, Bc) tokens for one head of one batch
    int idx_batch = blockIdx.x;
    int idx_head = blockIdx.y;
    int q_chunk_idx = blockIdx.z;

    int token_start_q = q_chunk_idx * Br;
    if (token_start_q >= seq_len) return; 
    
    // SM level offsets
    long long input_base_offset = static_cast<long long>(idx_batch) * inp_stride_b + 
                                 static_cast<long long>(idx_head) * head_dim;
    const float* inp_ptr_base = inp + input_base_offset;

    long long output_base_offset = static_cast<long long>(idx_batch) * out_stride_b +
                                  static_cast<long long>(idx_head) * head_dim;
    float* out_ptr_base = out + output_base_offset;

    int q_offset = 0;
    int k_offset = num_heads * head_dim;
    int v_offset = 2 * num_heads * head_dim;

    extern __shared__ float smem[];
    float* s_Q = smem; // [Br, d]
    float* s_K = s_Q + Br * d; // [Bc, d]
    float* s_V = s_K + Bc * d; // [Bc, d]
    float* s_S = s_V + Bc * d; // [Br, Bc]
    float* s_O = s_S + Br * Bc; // [Br, d], output accumulator, initialized to zeros
    // runtime stats
    float* s_m =  s_O + Br * d; // [Br], current max logits, initialized to -inf
    float* s_m_new = s_m + Br; // [Br]
    float* s_m_tilde = s_m_new + Br; // [Br]
    float* s_l = s_m_tilde + Br; // [Br], current sum exp, initialized to 0
    float* s_l_tilde = s_l + Br; // [Br]
    float* s_l_new = s_l_tilde + Br; // [Br]

    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    int warp_id = tid / 32;         
    int lane_id = tid % 32;         
    // initialize runtime stats
    // initialize output accumulator as all zeros
    #pragma unroll
    for (int i = tid; i < Br * d; i += num_threads) {
        s_O[i] = 0.0f;
    }
    #pragma unroll
    for (int i = tid; i < Br; i += num_threads) {
        s_m[i] = -INFINITY;
        s_l[i] = 0.0f;
    }
    // load Q for this block
    // TODO: this could be optimized with cp.async (supported by Ampere GPUs)
    int actual_Br = min(Br, seq_len - token_start_q);
    #pragma unroll
    for (int i = tid; i < Br * d; i += num_threads) {
        int row = i / d;
        int col = i % d;
        long long inp_offset_q = static_cast<long long>(token_start_q + row) * inp_stride_t + q_offset + col;
        if (row < actual_Br) {
            s_Q[row * d + col] = inp_ptr_base[inp_offset_q];
        } else {
            s_Q[row * d + col] = 0.0f; // zero pad Q
        }
    }
    __syncthreads();

    int Tc = CDIV(seq_len, Bc);
    for (int t_chunk_idx = 0; t_chunk_idx < Tc; t_chunk_idx++) {
        // load K, V for this chunk
        int actual_Bc = min(Bc, seq_len - t_chunk_idx * Bc);
        #pragma unroll
        for (int i = tid; i < Bc * d; i += num_threads) {
            int row = i / d;
            int col = i % d;
            long long inp_offset_k = static_cast<long long>(t_chunk_idx * Bc + row) * inp_stride_t + k_offset + col;
            if (row < actual_Bc) {
                s_K[row * d + col] = inp_ptr_base[inp_offset_k];
            } else {
                s_K[row * d + col] = 0.0f; // zero pad K
            }
        }
        #pragma unroll
        for (int i = tid; i < Bc * d; i += num_threads) {
            int row = i / d;
            int col = i % d;
            long long inp_offset_v = static_cast<long long>(t_chunk_idx * Bc + row) * inp_stride_t + v_offset + col;
            if (row < actual_Bc) {
                s_V[row * d + col] = inp_ptr_base[inp_offset_v];
            } else {
                s_V[row * d + col] = 0.0f; // zero pad V
            }
        }
        __syncthreads(); // all K, V loaded
        // line 9 in algorithm 1
        // on chip, compute S_ij = Q_i . K_j^T * scale using WMMA
        // in our implementation, also apply causal mask here

        // heads up: the implementation of this part is some hard wired to BLOCK_SIZE_1D = 128
        // we have 4 warps in a block, each computes 16 rows in the output, so there's no need to iterate through the M dimension
        int q_row_tile = warp_id;
        // iterate through n dimension
        for (int tile_n = 0; tile_n < Bc / WMMA_N; tile_n++) {
            // declare abc fragments
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                    wmma::precision::tf32, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                    wmma::precision::tf32, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
            // init accumulator
            wmma::fill_fragment(c_frag, 0.0f);
            // loop over d dimension (WMMA_K at a time)
            for (int k_idx = 0; k_idx < d; k_idx += WMMA_K) {
                // Load Q[q_row_tile*16 : q_row_tile*16+16, k_idx : k_idx+8]
                // row_major, leading dimens