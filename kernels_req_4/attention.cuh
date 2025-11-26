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
                                 int seq_len_actual,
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
    
    int actual_Br = min(Br, seq_len - token_start_q);
    int valid_Br = (seq_len_actual > token_start_q) ? min(Br, seq_len_actual - token_start_q) : 0;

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
        int valid_Bc = (seq_len_actual > t_chunk_idx * Bc) ? min(Bc, seq_len_actual - t_chunk_idx * Bc) : 0;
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
                // row_major, leading dimension = d
                wmma::load_matrix_sync(a_frag, 
                                &s_Q[q_row_tile * WMMA_M * d + k_idx], 
                                d); // Q is [T, d_head], stride for leading dim is d (HS, aka 64)
                // Load K^T[k_idx : k_idx+8, tile_n*16 : tile_n*16+16]
                // which is K[tile_n*16 : tile_n*16+16, k_idx : k_idx+8]
                // col_major to get K^T, leading dimension = d
                wmma::load_matrix_sync(b_frag,
                                &s_K[tile_n * WMMA_N * d + k_idx],
                                d);
                // C = A * B^T + C
                wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            } // k_idx
            // scale the fragment (done in parallel, c_frag.num_elements is per thread, not per warp)
            #pragma unroll
            for (int t = 0; t < c_frag.num_elements; t++) {
                c_frag.x[t] *= scale;
            }
            wmma::store_matrix_sync(&s_S[q_row_tile * WMMA_M * Bc + tile_n * WMMA_N],
                            c_frag,
                            Bc,  // leading dimension
                            wmma::mem_row_major
            );
            // apply causal mask if needed
            #pragma unroll
            for (int idx = lane_id; idx < WMMA_M * WMMA_N; idx += 32) {
                int i = idx / WMMA_N;
                int j = idx % WMMA_N;
                int q_idx = q_row_tile * WMMA_M + i;
                int k_idx_local = tile_n * WMMA_N + j;
                
                int global_q_idx = token_start_q + q_idx;
                int global_k_idx = t_chunk_idx * Bc + k_idx_local;
                
                // Causal mask
                if (global_k_idx > global_q_idx || global_k_idx >= seq_len_actual || global_q_idx >= seq_len_actual || k_idx_local >= valid_Bc) {
                    s_S[q_idx * Bc + k_idx_local] = -INFINITY;
                }
            }
        } // tile_n
        __syncthreads(); // all S_ij ready

        // line 10 in algorithm 1
        // on chip, compute local row max (m_tilde)
        // on chip, compute P_ij = exp(S_ij - m_tilde_i) (minus max per row for numerical stability)
        // on chip, compute l_tilde_i = row sum of P_ij
        // iterate over rows
        for (int row = warp_id; row < valid_Br; row += 4) {
            // use parallel reduction to find max in the row
            float row_max = -INFINITY;
            for (int col = lane_id; col < actual_Bc; col += 32) {
                row_max = fmaxf(row_max, s_S[row * Bc + col]);
            }
            // warp level reduction for row_max
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                row_max = fmaxf(row_max, __shfl_down_sync(0xFFFFFFFF, row_max, offset));
            }
            row_max = __shfl_sync(0xFFFFFFFF, row_max, 0);
            if (lane_id == 0) {
                s_m_tilde[row] = row_max;
            }
            // compute P_ij = exp(S_ij - m_tilde_i)
            float row_sum_exp = 0.0f;
            for (int col = lane_id; col < actual_Bc; col += 32) {
                float exp_ij = expf(s_S[row * Bc + col] - s_m_tilde[row]);
                s_S[row * Bc + col] = exp_ij; // overwrite S with P_ij
                row_sum_exp += exp_ij;
            }
            // warp level reduction for row_sum_exp (l_tilde_i = row sum of P_ij)
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                row_sum_exp += __shfl_down_sync(0xFFFFFFFF, row_sum_exp, offset);
            }
            row_sum_exp = __shfl_sync(0xFFFFFFFF, row_sum_exp, 0);
            if (lane_id == 0) {
                s_l_tilde[row] = row_sum_exp;
            }
        }
        __syncthreads(); // m_tilde, l_tilde ready

        // zero out padded query rows to avoid propagating mask-only values
        for (int row = warp_id; row < actual_Br; row += 4) {
            int global_q_idx = token_start_q + row;
            if (global_q_idx >= seq_len_actual) {
                for (int col = lane_id; col < actual_Bc; col += 32) {
                    s_S[row * Bc + col] = 0.0f;
                }
            }
        }
        __syncthreads();

        // line 11 in algorithm 1
        // on chip, compute m_new_i = max(m_i, m_tilde_i)
        // on chip, compute l_new_i = exp(m_i - m_new_i) l_i + exp(m_tilde_i - m_new_i) l_tilde_i
        for (int row = tid; row < valid_Br; row += num_threads) {  // num_threads = 128
            float m_old = s_m[row];
            float l_old = s_l[row];
            float m_tilde = s_m_tilde[row];
            float l_tilde = s_l_tilde[row];

            float m_new = fmaxf(m_old, m_tilde);
            float l_new = expf(m_old - m_new) * l_old +
                        expf(m_tilde - m_new) * l_tilde;

            s_m_new[row] = m_new;
            s_l_new[row] = l_new;
        }
        __syncthreads(); // m_new, l_new ready

        // line 12 in algorithm 1
        // on chip, compute updated O_i = diag(l_new_i^{-1})[diag(l_i) exp(m_i - m_new_i) O_i + exp(m_tilde_i - m_new_i) P_ij V_j]
        // loop over output columns
        for (int tile_n = 0; tile_n < d / WMMA_N; tile_n++) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                        wmma::precision::tf32, wmma::row_major> p_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                        wmma::precision::tf32, wmma::row_major> v_frag;
            wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> pv_frag;
            wmma::fill_fragment(pv_frag, 0.0f);
            #pragma unroll
            for (int k_idx = 0; k_idx < Bc; k_idx += WMMA_K) {
                // Load P[q_row_tile*16 : q_row_tile*16+16, k_idx : k_idx+8]
                // row_major, ldm = Bc
                wmma::load_matrix_sync(p_frag,
                                    &s_S[q_row_tile * WMMA_M * Bc + k_idx],
                                    Bc);
                // Load V[k_idx : k_idx+8, tile_n*16 : tile_n*16+16]
                // row_major, ldm = d
                wmma::load_matrix_sync(v_frag,
                                    &s_V[k_idx * d + tile_n * WMMA_N],
                                    d);
                wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
            // reuse s_K as temporary storage for P@V result
            float* s_PV_temp = s_K;
                wmma::store_matrix_sync(&s_PV_temp[q_row_tile * WMMA_M * d + tile_n * WMMA_N],
                                pv_frag,
                                d,
                                wmma::mem_row_major);
        } // tile_n
        __syncthreads(); // P@V ready in s_K
        float* s_PV_temp = s_K;
        for (int row = warp_id; row < valid_Br; row += 4) {
            float m_old = s_m[row];
            float l_old = s_l[row];
            float m_tilde = s_m_tilde[row];
            float m_new = s_m_new[row];
            float l_new = s_l_new[row];
            // compute scaling factors
            float scale_old = (l_old == 0.0f) ? 0.0f : expf(m_old - m_new) * l_old / l_new;
            float scale_new = expf(m_tilde - m_new) / l_new;
            for (int col = lane_id; col < d; col += 32) {
                float o_old = s_O[row * d + col];
                float pv = s_PV_temp[row * d + col];
                s_O[row * d + col] = scale_old * o_old + scale_new * pv;
            }
        }
        __syncthreads(); // necessary here since s_m, s_l will overwrite in next step
        // write back updated runtime stats: m_i = m_new_i, l_i = l_new_i
        for (int row = tid; row < valid_Br; row += num_threads) {
            s_m[row] = s_m_new[row];
            s_l[row] = s_l_new[row];
        }
        __syncthreads();
    } // t_chunk_idx (loop over K, V chunks)
    // Write O back to global memory
    for (int i = tid; i < Br * d; i += num_threads) {
        int row = i / d;
        int col = i % d;
        if (row < valid_Br) {
            long long out_offset = static_cast<long long>(token_start_q + row) * out_stride_t + col;
            out_ptr_base[out_offset] = s_O[row * d + col];
        }
    }
}

// Launch all kernels related to attention here
void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH) {

    // inp is (B, T, 3C) QKV
    // output is (B, T, C)
    int HS = C / NH; // head size
    // assume C % NH == 0
    assert(C % NH == 0);
    float scale = 1.0f / sqrtf(static_cast<float>(HS));

    // theoretically each thread handles one head dimension
    // but here we launch 2*HS threads to better utilize the GPU
    // for now, assume Br=64, Bc=64, d=64
    // SRAM = 64*64 (Q) + 64*64 (K) + 64*64 (V) + 64*64 (O_accum)
    // didn't check if smem size exceed on A40
    constexpr int Br = 64;
    constexpr int Bc = 64;
    constexpr int d = 64;
    assert(HS == 64 && "the Flash attention that we implement assumes head size of 64");

    // pad host-side to keep WMMA tiles full when T is not a multiple of 64
    int T_padded = CDIV(T, Br) * Br;
    bool needs_padding = (T_padded != T);

    float* inp_padded = inp;
    float* out_padded = out;

    if (needs_padding) {
        size_t inp_padded_elems = static_cast<size_t>(B) * T_padded * 3 * C;
        size_t out_padded_elems = static_cast<size_t>(B) * T_padded * C;
        cudaCheck(cudaMalloc(&inp_padded, inp_padded_elems * sizeof(float)));
        cudaCheck(cudaMalloc(&out_padded, out_padded_elems * sizeof(float)));
        cudaCheck(cudaMemset(inp_padded, 0, inp_padded_elems * sizeof(float)));
        cudaCheck(cudaMemset(out_padded, 0, out_padded_elems * sizeof(float)));

        size_t src_batch_elems = static_cast<size_t>(T) * 3 * C;
        size_t dst_batch_elems = static_cast<size_t>(T_padded) * 3 * C;
        for (int b = 0; b < B; ++b) {
            cudaCheck(cudaMemcpy(inp_padded + b * dst_batch_elems,
                                 inp + b * src_batch_elems,
                                 src_batch_elems * sizeof(float),
                                 cudaMemcpyDeviceToDevice));
        }
    }

    // no permute, instead we do strided access in the kernel
    // compute strides
    int inp_stride_b = 3 * C * T_padded;
    int inp_stride_t = 3 * C;
    int inp_stride_h = HS;

    int out_stride_b = C * T_padded;
    int out_stride_t = C;
    int out_stride_h = HS;

    
    // calculate smem size
    int Q_size = Br * d;
    int K_size = Bc * d;
    int V_size = Bc * d;
    int O_size = Br * d;
    int S_size = Br * Bc; // for storing attention scores
    // runtime statistics to keep track of 
    // m, l, m_tilde, l_tilde, m_new, l_new
    int stats_size = 6 * Br; // 6 per query token
    size_t smem_size = (Q_size + K_size + V_size + O_size + S_size + stats_size) * sizeof(float);
    // opt in to larger dynamic shared memory 
    // default default per-block limit (48 KB), need to increase 
    cudaCheck(cudaFuncSetAttribute(
        flash_attn_v1_kernel<Br, Bc, d>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_size)));
    // launch flash attention kernel
    dim3 grid(B, NH, CDIV(T_padded, Br));
    dim3 block(FA_BLOCK_SIZE_1D); 
    flash_attn_v1_kernel<Br, Bc, d><<<grid, block, smem_size>>>(out_padded, inp_padded, B, T_padded, T, HS, NH, 3 * C, scale,
                                          inp_stride_b, inp_stride_t, inp_stride_h,
                                          out_stride_b, out_stride_t, out_stride_h);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    if (needs_padding) {
        size_t out_src_stride = static_cast<size_t>(T_padded) * C;
        size_t out_dst_stride = static_cast<size_t>(T) * C;
        for (int b = 0; b < B; ++b) {
            cudaCheck(cudaMemcpy(out + b * out_dst_stride,
                                 out_padded + b * out_src_stride,
                                 out_dst_stride * sizeof(float),
                                 cudaMemcpyDeviceToDevice));
        }
        cudaCheck(cudaFree(inp_padded));
        cudaCheck(cudaFree(out_padded));
    }
}

#endif // __ATTENTION_CUH__
