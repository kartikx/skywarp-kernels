#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256 

__global__ void add_bias_kernel(float* out, const float* bias, int B, int T, int OC) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * OC;
    
    if (idx >= total) return;
    
    int o = idx % OC;
    out[idx] += bias[o];
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {

    
    // We want to compute: out = inp @ weight^T + bias 

    // Documentation: https://docs.nvidia.com/cuda/archive/12.3.2/cublas/index.html#cublas-t-gemm

    // cublasSgemm computes: C = alpha * op(A) @ op(B) + beta * C
    // We want: out = inp @ weight^T
    // So: A = weight^T (transposed), B = inp, C = out

    const float alpha = 1.0f;
    const float beta = 0.0f; 
    
    int M = OC;      // rows of weight^T (becomes cols after transpose)
    int N = B * T;   // cols of inp (and rows of output)
    int K = C;       // cols of weight^T (rows before transpose) = rows of inp
    
    cublasSgemm(cublas_handle,
        CUBLAS_OP_T,    // transpose weight to get weight^T
        CUBLAS_OP_N,    // don't transpose inp
        M,              // rows of weight^T = OC
        N,              // cols of inp = B*T
        K,              // inner dimension = C
        &alpha,
        weight,         // weight matrix (OC, C) in row-major
        C,              // leading dimension of weight = C (num cols in row-major)
        inp,            // inp matrix (B*T, C) in row-major
        C,              // leading dimension of inp = C (num cols in row-major)
        &beta,
        out,            // output (B*T, OC) in row-major
        OC              // leading dimension of output = OC (num cols in row-major)
    ); 

    // Add bias to the output by using a kernel 
    // I tried adding bias by setting beta = 1.0f 
    // This requires copying every single column of bias into the output matrix using cudaMemcpy 
    // This was very slow. 

    if (bias != NULL) {
        int total = B * T * OC;
        add_bias_kernel<<<CEIL_DIV(total, BLOCK_SIZE), BLOCK_SIZE>>>(out, bias, B, T, OC);
    }

    cudaCheck(cudaGetLastError()); 

}

#endif // __MATMUL_KERNEL_CUH__