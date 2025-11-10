#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "../kernels/softmax.cuh"

#define PERMUTE_BLOCK_SIZE 256
#define UNPERMUTE_BLOCK_SIZE 256
#define ATTN_TILE_SIZE 32  // Tile size for attention kernels (32x32 = 1024 threads max)

// TODO kartikx -  currently using the same as matmul.cuh. We can tune these further using registers and shared memory specs
#ifndef TSZ_STRIPS
#define TSZ_STRIPS 16
#endif
#ifndef TSZ_ROWS
#define TSZ_ROWS 128
#endif
#ifndef TSZ_COLS
#define TSZ_COLS 8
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
// TODO - kartikx there's duplication with matmul. Perhaps we could use a single kernel for both.
__global__ void pre_attn_kernel(float* preatt, float* q, float* k, int B, int NH, int T, int HS) {
    // K is tranposed, so is k_shared.
    __shared__ float k_shared[TSZ_COLS][TSZ_STRIPS];
    float q_regs[TSZ_STRIPS];
    float preatt_regs[TSZ_COLS] = {0.0f};

    int batch_idx = blockIdx.y;

    // 1D indexing.
    int tid = threadIdx.x;

    int ktile_row = tid / TSZ_STRIPS;
    // Consecutive threads load consecutive values from the same row of weight.
    // Hence, we get coalesced memory access.
    int ktile_col = tid % TSZ_STRIPS;

    // Each batch is launched in a separate block.
    const float* q_ptr = q + batch_idx * T * HS;
    const float* k_ptr = k + batch_idx * T * HS;
    float* preatt_ptr = preatt + batch_idx * T * T;

    int blocks_per_row = CEIL_DIV(T, TSZ_COLS);

    // Output row and col of the first entry that will be stored by this thread.
    // This depends on how you launch your kernel.
    int output_row = (blockIdx.x / blocks_per_row) * TSZ_ROWS + threadIdx.x;
    int output_col = blockIdx.x % blocks_per_row * TSZ_COLS;

    // k is the offset from which you start reading into input.
    for (int k=0; k<HS; k+=TSZ_STRIPS) {
        // Loadq_regs 
        if (output_row < T) {
            for (int i=0; i<TSZ_STRIPS; i++) {
                int k_i = k + i;
                q_regs[i] = (k_i < HS) ? q_ptr[output_row * HS + k_i] : 0.0f;
            }
        } else {
            for (int i=0; i<TSZ_STRIPS; i++) {
                q_regs[i] = 0.0f;
            }
        }

        // Load k_shared.
        int k_row = output_col + ktile_row;
        int k_col = k + ktile_col;
        if (k_row < T && k_col < HS) {
            k_shared[ktile_row][ktile_col] = k_ptr[k_row * HS + k_col];
        } else {
            k_shared[ktile_row][ktile_col] = 0.0f;
        }

        __syncthreads();

        for (int i=0; i<TSZ_COLS; i++) {
            for (int j=0; j<TSZ_STRIPS; j++) {
                // Take care of tranposed k_shared.
                preatt_regs[i] += q_regs[j] * k_shared[i][j];
            }
        }

        __syncthreads();
    }

    if (output_row < T && output_col < T) {
        for (int i=0; i<TSZ_COLS; i++) {
            int store_col = output_col + i;
            if (store_col < T) {
                preatt_ptr[output_row * T + store_col] = preatt_regs[i];
            }
        }
    }
}

// Attention matmul: P @ V, where P holds the attention probabilities
// (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
//          att  @ v -> vaccum
// Joint Register + Shared Memory version.
// TODO - kartikx there's duplication with matmul. Perhaps we could use a single kernel for both.
__global__ void attn_matmul_kernel(float* vaccum, float* att, float* v, int B, int NH, int T, int HS) {
    __shared__ float v_shared[TSZ_STRIPS][TSZ_COLS];
    float inp_regs[TSZ_STRIPS];
    float out_regs[TSZ_COLS] = {0.0f};

    int batch_idx = blockIdx.y;

    // 1D indexing.
    int tid = threadIdx.x;

    int btile_row = tid / TSZ_COLS;
    int btile_col = tid % TSZ_COLS;

    const float* inp_ptr = att + batch_idx * T * T;
    const float* v_ptr = v + batch_idx * T * HS;
    float* out_ptr = vaccum + batch_idx * T * HS;

    // Output row and col of the first entry that will be stored by this thread.
    int blocks_per_row = CEIL_DIV(HS, TSZ_COLS);

    int output_row = (blockIdx.x / blocks_per_row) * TSZ_ROWS + threadIdx.x;
    int output_col = blockIdx.x % blocks_per_row * TSZ_COLS;

    // k is always at the offset from which you start reading into A_regs
    for (int k=0; k<T; k+=TSZ_STRIPS) {
        // Load a_regs
        if (output_row < T) {
            for (int i=0; i<TSZ_STRIPS; i++) {
                int k_i = k + i;
                inp_regs[i] = (k_i < T) ? inp_ptr[output_row * T + k_i] : 0.0f;
            }
        } else {
            for (int i=0; i<TSZ_STRIPS; i++) {
                inp_regs[i] = 0.0f;
            }
        }

        // Load 
        if (k+btile_row < T && output_col + btile_col < HS) {
            v_shared[btile_row][btile_col] = v_ptr[(k+btile_row) * HS + (output_col + btile_col)];
        } else {
            v_shared[btile_row][btile_col] = 0.0f;
        }

        __syncthreads();

        for (int i=0; i<TSZ_COLS; i++) {
            for (int j=0; j<TSZ_STRIPS; j++) {
                out_regs[i] += inp_regs[j] * v_shared[j][i];
            }
        }

        __syncthreads();
    }

    if (output_row < T && output_col < HS) {
        for (int i=0; i<TSZ_COLS; i++) {
            int store_col = output_col + i;
            if (store_col < HS) {
                out_ptr[output_row * HS + store_col] = out_regs[i];
            }
        }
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

    // Attention matmul: Q @ K^T
    // Compute pre-attention scores (B, NH, T, T)
    float* preatt = inp;
    dim3 preatt_block(TSZ_ROWS, 1, 1);

    int blocks_per_row = CEIL_DIV(T, TSZ_COLS);
    int blocks_per_col = CEIL_DIV(T, TSZ_ROWS);
    dim3 preatt_grid(blocks_per_row * blocks_per_col, B*NH, 1);

    pre_attn_kernel<<<preatt_grid, preatt_block>>>(preatt, q, k, B, NH, T, HS);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
    
    // perform row-wise softmax
    float scale = 1.0 / sqrtf(HS);
    softmax_forward_kernel<<<B * NH, T>>>(att, scale, preatt, B * NH, T);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    float* vaccum = inp;

    // Attention matmul: P @ V, where P holds the attention probabilities
    // (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
    dim3 attn_matmul_block(TSZ_ROWS, 1, 1);
    blocks_per_row = CEIL_DIV(HS, TSZ_COLS);
    blocks_per_col = CEIL_DIV(T, TSZ_ROWS);

    dim3 attn_matmul_grid(blocks_per_row * blocks_per_col, B*NH, 1);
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