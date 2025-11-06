#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../utils/cuda_utils.cuh"
#include "../kernels/softmax.cuh"

#define PERMUTE_BLOCK_SIZE 256
#define UNPERMUTE_BLOCK_SIZE 256
#define ATTN_TILE_SIZE 32  // Tile size for attention kernels (32x32 = 1024 threads max)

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

    // [MODIFIED] Replacing the preattention kernel with the cuBLAS batched GEMM 

    const float alpha = 1.0f; 
    const float beta = 0.0f; 
    float* preatt = inp;

    // Documentation: https://docs.nvidia.com/cuda/cublas/#cublas-t-gemmstridedbatched

    // cublasSgemmStridedBatched perform that same matrix multiply for B * NH in a single call 
    // cublasSgemmStridedBatched computes: C = alpha * op(A) @ op(B) + beta * C
    // where op() is transpose or no transpose
    // leading dimension is the stride to move down one ROW in COLUMN MAJOR 
    // q, k are stored as row major, so leading dimension = HS
    // stride is the number of elements between the start of one matrix and the start of next in the batch 

    // Dimensions: 
    //  Q = [T, HS] 
    //  K = [T, HS]
    //  Q @ K^T = [T, T] 
    //  preatt = [B, NH, T, T]

    cublasCheck(cublasSgemmStridedBatched(
        cublas_handle,
        CUBLAS_OP_T,           // transpose K (K^T)
        CUBLAS_OP_N,           // don't transpose Q
        T,                     // rows of op(A) and rows of output C (op(A) will be T x HS)
        T,                     // cols of op(B) and cols of output C (op(B) will be HS x T)
        HS,                    // k = inner dim (cols of op(A) and rows of op(B))
        &alpha,
        k,                     // K matrix
        HS,                    // leading dimension of K
        T * HS,                // stride between batches
        q,                     // Q matrix
        HS,                    // leading dimension of Q
        T * HS,                // stride between batches
        &beta,
        preatt,                // output
        T,                     // leading dimension of output
        T * T,                 // stride between batches
        B * NH                 // number of batches
    ));


    // perform row-wise softmax
    float scale = 1.0 / sqrtf(HS);
    softmax_forward_kernel<<<B * NH, T>>>(att, scale, preatt, B * NH, T);

    float* vaccum = inp;
    // Attention matmul: att @ v
    // att: (B, NH, T, T) - attention probabilities
    // v: (B, NH, T, HS) - value vectors
    // vaccum: (B, NH, T, HS) - output
    
    // For each batch: (T, T) @ (T, HS) -> (T, HS)
    cublasCheck(cublasSgemmStridedBatched(
        cublas_handle,
        CUBLAS_OP_N,    // v is not transposed
        CUBLAS_OP_N,    // att is not transposed
        HS,             // rows of v^T in col-major
        T,              // cols of att^T in col-major
        T,              // inner dimension
        &alpha,
        v,              // v (T, HS) row-major = v^T (HS, T) col-major
        HS,             // leading dim of v in col-major = HS
        T * HS,
        att,            // att (T, T) row-major = att^T (T, T) col-major
        T,              // leading dim of att in col-major = T
        T * T,
        &beta,
        vaccum,         // vaccum (T, HS) row-major = vaccum^T (HS, T) col-major
        HS,             // leading dim of vaccum in col-major = HS
        T * HS,
        B * NH
    ));

    // Invoke Unpermute kernel at the end.
    dim3 unpermuteBlockDim(UNPERMUTE_BLOCK_SIZE);
    dim3 unpermuteGridDim(CEIL_DIV(permute_output_size, UNPERMUTE_BLOCK_SIZE));
    unpermute_kernel<<<unpermuteGridDim, unpermuteBlockDim>>>(vaccum, out, B, T, NH, HS);

    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());
}

#endif // __ATTENTION_CUH__