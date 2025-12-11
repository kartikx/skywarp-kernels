#ifndef KERNELS_REQ_8_LOCAL_ATTENTION_CUH
#define KERNELS_REQ_8_LOCAL_ATTENTION_CUH

#include <assert.h>
#include <math.h>
#include <float.h>

#define WINDOW_SIZE 128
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

__global__ void local_attention_kernel(float* vaccum, const float* q, const float* k, const float* v,
    int B, int NH, int T, int HS){

    // 0 .. B*NH-1
    int bh_idx = blockIdx.x; 

    // token index, same as CPU implementation 
    int q_t = blockIdx.y * blockDim.x + threadIdx.x;  
    
    // output head dimension
    int hs_out = blockIdx.z * blockDim.y + threadIdx.y;  

    if (q_t >= T || hs_out >= HS) return; 
    
    // starting pointers for q,k,v,out
    const float* q_base = q  + bh_idx * T * HS;
    const float* k_base = k  + bh_idx * T * HS;
    const float* v_base = v  + bh_idx * T * HS;
    float* out_base = vaccum + bh_idx * T * HS;
    
    // Weights for current window 
    // Fine for register, WINDOW_SIZE is small 
    // Not using shmem since base impl does not use shmem
    float weights[WINDOW_SIZE];
    
    // Causal window start 
    int k_start = max(0, q_t - WINDOW_SIZE); 

    // Compute raw attention scores within window 
    for(int k_t = k_start; k_t <= q_t; k_t++){
        float sum = 0.0f; 

        // @Jumana: good place for loop unrolling 
        for(int hs = 0; hs < HS; hs++){
            sum += k_base[HS * k_t + hs] * q_base[HS * q_t + hs]; 
        }

        weights[q_t - k_t] = sum;
    }

    // Softmax 
    float maxval = -FLT_MAX; 
    for(int k_t = k_start; k_t <= q_t; k_t++){
        maxval = fmaxf(maxval, weights[q_t - k_t]);
    } 

    float scale = 1.0f / sqrtf((float)HS);
    float sumval = 0.0f;
    for(int k_t = k_start; k_t <= q_t; k_t++){
        float ev = expf(scale * (weights[q_t - k_t] - maxval));
        sumval += ev;
        weights[q_t - k_t] = ev;
    }

    // Normalize
    for(int k_t = k_start; k_t <= q_t; k_t++){
        weights[q_t - k_t] /= sumval;
    } 

    // weighted sum of values
    // for(int hs = 0; hs < HS; hs++){
    //     float sum = 0;
    //     for(int k_t = k_start; k_t <= q_t; k_t++){
    //         sum += weights[q_t - k_t] * v_base[k_t * HS + hs];
    //     }
    //     out_base[q_t * HS + hs] = sum;
    // }

    float result = 0.0f;
    for (int k_t = k_start; k_t <= q_t; k_t++) {
        result += weights[q_t - k_t] * v_base[k_t * HS + hs_out];
    }

    out_base[q_t * HS + hs_out] = result;
}

void local_attention_forward(float* out, float* qkvr, float* inp,
    int B, int T, int NH, int HS){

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
    float* vaccum = inp;

    // dim3 block(THREADS_PER_BLOCK);
    // dim3 grid(B * NH, CEIL_DIV(T, THREADS_PER_BLOCK));
    // Using the same launch and tiling configuration that Weili used for the baseline attention
    // so that the comparison with baseline is fair. 
    dim3 block(ATTN_TILE_SIZE, ATTN_TILE_SIZE);
    dim3 grid(B * NH, CEIL_DIV(T, ATTN_TILE_SIZE), CEIL_DIV(HS, ATTN_TILE_SIZE));
    local_attention_kernel<<<grid, block>>>(vaccum, q, k, v, B, NH, T, HS);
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
    // TODO - what is att used for?
    local_attention_forward(out, qkvr, inp, B, T, NH, C);
}

#endif // KERNELS_REQ_8_LOCAL_ATTENTION_CUH