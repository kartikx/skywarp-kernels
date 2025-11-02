#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256

#define TILE_SIZE 16

#define TILE_T 2
#define TILE_U 2
#define TILE_S 2

#define DEBUG false

// A @ B = C
__global__ void matmul_forward_simple_kernel(float* C, const float* A, const float* B, int A_rows, int A_cols, int B_rows, int B_cols, int C_rows, int C_cols) {
    // TODO Implement matmul_forward via register + shmem tiling.

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
  
    if (row < C_rows && col < C_cols ) {
      float sum = 0.0;
      for (int i=0; i<A_cols; i++) {
        sum += A[row*A_cols+i] * B[i*B_cols + col];
      }
      C[row*C_cols + col] = sum;
    }
}

// TODO Use joint register tiling.
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight, const float* bias, int B, int T, int C, int OC) {
    __shared__ float inp_shared[TILE_SIZE][TILE_SIZE];
    __shared__ float weight_shared[TILE_SIZE][TILE_SIZE];
    // We could potentially also store bias in constant memory if size allows.
    __shared__ float bias_shared[TILE_SIZE];

    int tx = threadIdx.x, ty = threadIdx.y;

    // This is on the output.

    // col will range from [0, OC - 1]
    int col = blockIdx.x * blockDim.x + tx;
    // row will range from [0, B*T - 1]
    int row = blockIdx.y * blockDim.y + ty;

    // TODO - remove.
    if (DEBUG) {
        if (col == 0 && row == 0) {
            printf("Block Dim: [%d %d %d] Grid Dim: [%d %d %d] \n", blockDim.x, blockDim.y, blockDim.z, 
                gridDim.x, gridDim.y, gridDim.z);
        }
    }

    /*
    Simple mat.mul for sanity check.
    float outval = 0.0f;
    if (row < B * T && col < OC) {
        for (int k=0; k<C; k++) {
            const float *inp_ptr = inp + C * row;
            const float *weight_ptr = weight + col * C;

            outval += inp_ptr[k] * weight_ptr[k];
        }

        out[row * OC + col] = outval;
    }

    return;
    */

    // inp = (B*T, C) weight = (OC, C)

    // TODO - Is it good to have weight in (OC, C) or should we transpose it? -> memory access patterns.

    float outval = 0.0f;

    for (int phase = 0; phase < CEIL_DIV(C, TILE_SIZE); phase++) {
        // load input_shared
        if (row < B * T && (phase * TILE_SIZE + tx) < C) {
            inp_shared[ty][tx] = inp[row * C + phase*TILE_SIZE + tx];
        } else {
            inp_shared[ty][tx] = 0.0f;
        }

        if (col < OC && (phase * TILE_SIZE + ty) < C) {
            // This loads the weights into shared memory such it the indexing is re-transposed.
            // So, if weights are:
            // [1 2]
            // [5 6]
            // it loads into shared memory as:
            // [1 5]
            // [2 6]
            weight_shared[ty][tx] = weight[col * C + phase*TILE_SIZE + ty];
        } else {
            weight_shared[ty][tx] = 0.0f;
        }

        // TODO - should inp and weight be tiled the same way?

        __syncthreads();

        if (DEBUG) {
            if (blockIdx.x == 0 && blockIdx.y == 0 && tx == 0 && ty == 0) {
                printf("Phase: %d\n", phase);
                
                printf("=======INP_SHARED======\n");
                for (int i=0; i<TILE_SIZE; i++) {
                    for (int j=0; j<TILE_SIZE; j++) {
                        printf("%f ", inp_shared[i][j]);
                    }
                    printf("\n");
                }

                printf("=======WEIGHT_SHARED======\n");
                for (int i=0; i<TILE_SIZE; i++) {
                    for (int j=0; j<TILE_SIZE; j++) {
                        printf("%f ", weight_shared[i][j]);
                    }
                    printf("\n");
                }
            }
        }

        for (int i=0; i<TILE_SIZE; i++) {
            outval += inp_shared[ty][i] * weight_shared[i][tx];
        }

        __syncthreads();
    }

    // Load bias into shared memory. Since all threads in the same col re-use
    // bias, only use one loader.
    // This creates thread divergence, but very few warps will face it.
    if (ty == 0) {
        if (col < OC) {
            // Very important check, illegal memory access otherwise.
            bias_shared[tx] = (bias != NULL) ? bias[col] : 0.0f;
        } else {
            bias_shared[tx] = 0.0f;
        }
    }

    __syncthreads();

    if (row < B * T && col < OC) {
        outval += bias_shared[tx];
        out[row * OC + col] = outval;
    }
}

// TODO - this might have illegal memory accesses?
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    // TODO Optimize TILE_SIZE based on A40 specs.
    dim3 blockDim(TILE_SIZE, TILE_SIZE, 1);
    dim3 gridDim(CEIL_DIV(OC, TILE_SIZE), CEIL_DIV(B * T, TILE_SIZE), 1);

    matmul_forward_kernel<<<gridDim, blockDim>>>(out, inp, weight, bias, B, T, C, OC);
    cudaDeviceSynchronize();
}

void matmul_forward_simple(float *out, float *A_d, float *B_d, int A, int B, int C) {
    dim3 blockDim(16, 16, 1);
    dim3 gridDim(CEIL_DIV(C,16), CEIL_DIV(A,16), 1);

    matmul_forward_simple_kernel<<<gridDim, blockDim>>>(out, A_d, B_d, A, B, B, C, A, C);
}

#endif // __MATMUL_KERNEL_CUH__