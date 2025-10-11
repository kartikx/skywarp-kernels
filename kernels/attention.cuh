#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "softmax.cuh"

__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int N, int NH, int d) {
    // Implement this

}


__global__ void unpermute_kernel(float* inp, float *out, int B, int N, int NH, int d) {
    // Implement this

}

// q and k are (B, NH, T, HS)
// preatt is (B, NH, T, T)
// launched with grid(B * NH, 1, 1) and block(T, T, 1)
// consider when B = NH = 1, Q is (T, HS), K is (T, HS), preatt is [T, T]
// out[i, j] = (sum over k = 0 to k = HS-1) Q[i, k] * K^T[k, j]
//           = (sum over k = 0 to k = HS-1) Q[i, k] * K[j, k]
__global__ void pre_attn_kernel(float* preatt, float* q, float* k, int B, int NH, int T, int HS) {
    int batch_idx = blockIdx.x;
    int x = threadIdx.x;
    int y = threadIdx.y;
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
// launched with grid(B * NH, 1, 1) and block(T, HS, 1)
// consider when B = NH = 1, att is (T, T), v is (T, HS)
// out[i, j] = (sum over k = 0 to k = HS-1) att[i, k] * v[k, j]
__global__ void attn_matmul_kernel(float* vaccum, float* att, float* v, int B, int NH, int T, int HS) {
    int batch_idx = blockIdx.x;
    int x = threadIdx.x;
    int y = threadIdx.y;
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

    // TODO: Add kernel launch configuration when permute_kernel is implemented
    // permute_kernel<<<...>>>(q, k, v, inp, B, T, NH, HS);

    // Attention matmul: Q @ K^T
    // Compute pre-attention scores (B, NH, T, T)
    float* preatt = inp;
    // for (int b = 0; b < B; b++) {
    //     for (int nh = 0; nh < NH; nh++) {
    //         for (int t1 = 0; t1 < T; t1++) {
    //             for (int t2 = 0; t2 < T; t2++) {
    //                 float sum = 0.0f;
    //                 for (int hs = 0; hs < HS; hs++) {
    //                    sum += k[b * NH * T * HS + nh * T * HS + t2 * HS + hs] * 
    //                            q[b * NH * T * HS + nh * T * HS + t1 * HS + hs];
    //                 }
    //                 preatt[b * NH * T * T + nh * T * T + t1 * T + t2] = sum;
    //             }
    //         }
    //     }
    // }
    pre_attn_kernel<<<B * NH, dim3(T, T, 1)>>>(preatt, q, k, B, NH, T, HS);
    
    // perform row-wise softmax
    float scale = 1.0 / sqrtf(HS);
    // softmax_forward_cpu(att, scale, preatt, B * NH, T);
    softmax_forward_kernel<<<B * NH, T>>>(att, scale, preatt, B * NH, T);

    float* vaccum = inp;
    // Attention matmul: P @ V, where P holds the attention probabilities
    // (B, NH, T, T) @ (B, NH, T, HS) -> (B, NH, T, HS)
    // for (int b = 0; b < B; ++b) {
    //     for (int nh = 0; nh < NH; ++nh) {
    //         for (int t = 0; t < T; ++t) {
    //             for (int hs = 0; hs < HS; ++hs) {
    //                 float sum = 0.0f;
    //                 for (int t2 = 0; t2 < T; ++t2) {
    //                     sum += att[b * NH * T * T + nh * T * T + t * T + t2] *
    //                         v[b * NH * T * HS + nh * T * HS + t2 * HS + hs];
    //                 }
    //                 vaccum[b * NH * T * HS + nh * T * HS + t * HS + hs] = sum;
    //             }
    //         }
    //     }
    // }

    attn_matmul_kernel<<<B * NH, dim3(T, HS, 1)>>>(vaccum, att, v, B, NH, T, HS);

    // TODO: Add kernel launch configuration when unpermute_kernel is implemented
    // // unpermute_kernel_cpu(vaccum, out, B, T, NH, HS);
    // unpermute_kernel<<<...>>>(vaccum, out, B, T, NH, HS);
}

#endif // __ATTENTION_CUH__