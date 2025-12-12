#ifndef KERNELS_REQ_8_LOCAL_ATTENTION_CUH
#define KERNELS_REQ_8_LOCAL_ATTENTION_CUH

#include <assert.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

// This needs to be set to 129 to pass `test_local_verify`
#define WINDOW_SIZE 129

#define PERMUTE_BLOCK_SIZE 256
#define UNPERMUTE_BLOCK_SIZE 256

#ifndef ATTN_TILE_SIZE
#define ATTN_TILE_SIZE 32
#endif

__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int d) {
    // We launch our grid to cover the output (permuted) This would be B -> NH -> T -> D
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;

    int d_ = output_idx % d;
    int n = (output_idx / d) % T;
    int nh_idx = (output_idx / (d * T)) % NH;
    int b = (output_idx / (d * T * NH));

    // Input follows the indexing scheme B -> T -> NH -> D
    int input_idx = b * (T * 3 * NH * d) + n * (3 * NH * d) + nh_idx * d + d_;

    int output_size = B * T * NH * d;
    if (output_idx < output_size) {
        q[output_idx] = inp[input_idx];
        k[output_idx] = inp[input_idx + (NH * d)];
        v[output_idx] = inp[input_idx + (2 * NH * d)];
    } 
}

__global__ void unpermute_kernel(float* inp, float *out, int B, int T, int NH, int d) {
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

__global__ void local_softmax_forward_kernel(float* out, float inv_temperature, const float* inp, int N, int T) {
    // This time, before we call this function we have -FLT_MAX-ed all invalid positions.
    // So we iterate over all values. (W)

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int W = WINDOW_SIZE;

    if (idx < N * T) {
        const float* x = inp + idx * W;

        float maxval = -FLT_MAX;

        for (int i = 0; i < W; i++) {
            maxval = fmaxf(maxval, x[i]);
        }

        float sumval = 0.0f;
        for (int i = 0; i < W; i++) {
            float ev = expf(inv_temperature * (x[i] - maxval));
            sumval += ev;
			out[idx * W + i] = ev;
        }

        float norm = 1.0f / sumval;
        for (int i = 0; i < W; i++) {
			out[idx * W + i] *= norm;
        }
    }
}

// Launched with BS = <ATTN_TILE_SIZE, ATTN_TILE_SIZE>
// Grid = <B*NH, T/ATTN_TILE_SIZE, W/ATTN_TILE_SIZE>
__global__ void local_pre_attn_kernel(float* preatt, const float* q, const float* k,
    int B, int NH, int T, int HS){

    // 0 .. B*NH-1
    int bh_idx = blockIdx.x; 

	int row = blockIdx.y * blockDim.x + threadIdx.x; // 0..T-1
	int col = blockIdx.z * blockDim.y + threadIdx.y; // 0..WINDOW_SIZE-1

    int out_idx = bh_idx * T * WINDOW_SIZE + row * WINDOW_SIZE + col;

    if (row >= T || col >= WINDOW_SIZE) {
        return;
    }
    
    
    // This will store like:
    // Q3K3 Q3K2 Q3K1 Q3K0
    // So in stored pre attn we have from [row - WINDOW_SIZE+1, row]
    int k_offset = col + (row - WINDOW_SIZE + 1);
    
    if (k_offset < 0) {
        preatt[out_idx] = -FLT_MAX;
        return;
    }

    const float* q_base = q  + bh_idx * T * HS + row * HS;
    const float* k_base = k  + bh_idx * T * HS + k_offset * HS;
    
    float sum = 0.0f;
    for (int c = 0; c < HS; c++) {
        sum += q_base[c] * k_base[c]; 
    }
    
    preatt[out_idx] = sum;
}

__global__ void local_attn_matmul_kernel(float* vaccum, float* att, float* v, int B, int NH, int T, int HS) {
    int batch_idx = blockIdx.x;

    // Compute global x (row in T), y (col in HS) from block and thread indices
    int x = blockIdx.y * blockDim.x + threadIdx.x;
    int y = blockIdx.z * blockDim.y + threadIdx.y;
    
    // Boundary check
    if (x >= T || y >= HS) {
        return;
    }
    
    float* att_row_start = att + batch_idx * T * WINDOW_SIZE + x * WINDOW_SIZE;

    float* v_batch_start = v + batch_idx * T * HS;

    float sum = 0.0f;

    int k_start = x - WINDOW_SIZE + 1;

    // Softmax should have set -FLT_MAX to whatever doesn't fit.
    // Just need to update k_offset.
    for (int k = 0; k < WINDOW_SIZE; k++) {
        // skip if k + k_start < 0 (although softmax should handle it, but it can give weird access issues.)
        if (k + k_start < 0) {
            continue;
        }

        sum += att_row_start[k] * v_batch_start[(k + k_start) * HS + y];
    }

    vaccum[batch_idx * T * HS + x * HS + y] = sum;
}

// Local attention forward does not pass in att, and hence can fail (due to null-ptr)
void local_attention_forward(float* out, float* qkvr, float* inp,
    int B, int T, int NH, int HS, float* att = nullptr){

    float *q, *k, *v;
    q = qkvr + 0 * B * T * NH * HS;
    k = qkvr + 1 * B * T * NH * HS;
    v = qkvr + 2 * B * T * NH * HS;
    
    // permute and separate inp from (B, T, 3, NH, HS) to 3X (B, NH, T, HS)
    // use the permute kernel implementation instead of the cpu implementation 
    size_t permute_output_size = B * NH * T * HS;
    dim3 permuteBlockDim(PERMUTE_BLOCK_SIZE);
    dim3 permuteGridDim(CEIL_DIV(permute_output_size, PERMUTE_BLOCK_SIZE));
    permute_kernel<<<permuteGridDim, permuteBlockDim>>>(q, k, v, inp, B, T, NH, HS);
    cudaCheck(cudaDeviceSynchronize());

    // vaccum will be stored into inp (reuse scratch), same as attention_forward
    float* preatt = inp;

    dim3 block(ATTN_TILE_SIZE, ATTN_TILE_SIZE);
    dim3 preatt_grid(B * NH, CEIL_DIV(T, ATTN_TILE_SIZE), CEIL_DIV(WINDOW_SIZE, ATTN_TILE_SIZE));
    local_pre_attn_kernel<<<preatt_grid, block>>>(preatt, q, k, B, NH, T, HS);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    float scale = 1.0 / sqrtf(HS);
    local_softmax_forward_kernel<<<B * NH, T>>>(att, scale, preatt, B * NH, T);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    float* vaccum = inp;

    // Attention matmul: P @ V, where P holds the attention probabilities
    // (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
    dim3 att_grid(B * NH, CEIL_DIV(T, ATTN_TILE_SIZE), CEIL_DIV(HS, ATTN_TILE_SIZE));
	local_attn_matmul_kernel<<<att_grid, block>>>(vaccum, att, v, B, NH, T, HS);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // Unpermute vaccum back to (B, T, C) -> out
    dim3 unpermuteBlockDim(UNPERMUTE_BLOCK_SIZE);
    dim3 unpermuteGridDim(CEIL_DIV(permute_output_size, UNPERMUTE_BLOCK_SIZE));
    unpermute_kernel<<<unpermuteGridDim, unpermuteBlockDim>>>(vaccum, out, B, T, NH, HS);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
}

void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH) {
    int HS = C / NH;
    local_attention_forward(out, qkvr, inp, B, T, NH, HS, att);
}

#endif // KERNELS_REQ_8_LOCAL_ATTENTION_CUH