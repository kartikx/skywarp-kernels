#ifndef RESIDUAL_KERNEL_CUH_
#define RESIDUAL_KERNEL_CUH_

#include <cuda_runtime.h>
#include <cublas_v2.h>

// Launch kernel here
void residual_forward(float* out, float* inp1, float* inp2, int N) {

    const float alpha=1.0f; 

    if (out != inp1){
        cudaCheck(cudaMemcpy(out, inp1, N * sizeof(float), cudaMemcpyDeviceToDevice)); 
    }

    // Compute: out = alpha * inp2 + out -> out = inp2 + inp1
    cublasCheck(cublasSaxpy(cublas_handle, N, &alpha, inp2, 1, out, 1));

    return; 
}

#endif // RESIDUAL_KERNEL_CUH_