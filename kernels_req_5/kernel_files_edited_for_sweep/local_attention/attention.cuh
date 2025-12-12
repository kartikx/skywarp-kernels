#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <assert.h>
#include <math.h>
#include <float.h>
// #include "../kernels/attention.cuh"
#include "../kernels/softmax.cuh"

// IMPORTANT:   If you are  sweeping different configs, macro names for kernels that are being swept/changed cannot be the same as ones in other kernels that are also currently being run
//              because they are redefined in the Makefile at runtime from the kernels_req_5/<insert optimized kernel type>_configsweep.sh using -D tags. These redefinitions apply to all
//              macros with the same name as those being reset in configsweep.sh with -DMACRO_NAME. The redefinition is in the configsweep.sh rather than the Makefile, as to keep changes
//              within the kernels_req_# files.

// IMPORTANT:   Not including original kernels/attention.cuh because this file needs to be named attention for autograder: https://campuswire.com/c/G1ACF64AC/feed/659

#ifndef TEST_GPT2_VERSION_ON                // uses same local_attention_forward kernel but named attention_forward to be able to test_gpt2
#define TEST_GPT2_VERSION_ON 1              // defaulted to off for autograder; set to 1 to run gpt2.cuh with local/windowed version of attention_forward
#endif

#define ATTN_TILE_SIZE 32                   // from attention.cuh

#ifndef WINDOW_SIZE
#define WINDOW_SIZE 128
#endif

#ifndef PERMUTE_BLOCK_SIZE
#define PERMUTE_BLOCK_SIZE 256
#endif

#ifndef UNPERMUTE_BLOCK_SIZE
#define UNPERMUTE_BLOCK_SIZE 256
#endif

// #define THREADS_PER_BLOCK 256

// ------------------------------------------ Copied from kernels/attention.cuh -----------------------------------------------------------------
// See IMPORTANT 2 above.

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
// ------------------------------------------ Copied from kernels/attention.cuh -----------------------------------------------------------------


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

#if TEST_GPT2_VERSION_ON == 0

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


#elif TEST_GPT2_VERSION_ON == 1

// Local/Windowed Attention but passable for GPT2
void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH){
    int HS = C/NH;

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
#else
#endif // TEST_GPT2_VERSION_ON

#endif // __ATTENTION_CUH__