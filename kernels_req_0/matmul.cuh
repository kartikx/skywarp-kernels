#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256

#define TILE_SIZE 16

#define TSZ_STRIPS 2
#define TSZ_COLS 2
#define TSZ_ROWS 4

#define DEBUG false

// TODO define macro for tid bid check and debug

// A @ B = C
// TODO - launch blockDim = <TSZ_ROWS, 1, 1> gridDim = (divide total elements / TSZ_ROWS * TSZ_COLS)
__global__ void matmul_forward_simple_kernel(float* C, const float* A, const float* B, int batch, int A_rows, int A_cols, int B_rows, int B_cols, int C_rows, int C_cols) {
    // TODO Implement matmul_forward via register + shmem tiling.
    __shared__ float b_shared[TSZ_STRIPS][TSZ_COLS];
    float a_regs[TSZ_STRIPS];
    float out_regs[TSZ_COLS] = {0.0f};

    int batch_idx = blockIdx.y;

    // 1D indexing.
    int tid = threadIdx.x;

    int btile_row = tid / TSZ_COLS;
    int btile_col = tid % TSZ_COLS;

    const float* A_ptr = A + batch_idx * A_rows * A_cols;
    const float* B_ptr = B;
    float* C_ptr = C + batch_idx * C_rows * C_cols;

    // Output row and col of the first entry that will be stored by this thread.
    int blocks_per_row = CEIL_DIV(C_cols, TSZ_COLS);
    // TODO - this depends on how you launch your kernel.
    int output_row = (blockIdx.x / blocks_per_row) * TSZ_ROWS + threadIdx.x;
    int output_col = blockIdx.x % blocks_per_row * TSZ_COLS;

    // TODO print out what each thread is going to calculate.

    // int phases = CEIL_DIV(A_COLS, TSZ_STRIPS);

    // k is always at the offset from which you start reading into A_regs
    for (int k=0; k<A_cols; k+=TSZ_STRIPS) {
        // Load a_regs
        // TODO - add null checks here.
        if (output_row < A_rows) {
            for (int i=0; i<TSZ_STRIPS; i++) {
                int k_i = k + i;
                a_regs[i] = (k_i < A_cols) ? A_ptr[output_row * A_cols + k_i] : 0.0f;
            }
        } else {
            for (int i=0; i<TSZ_STRIPS; i++) {
                a_regs[i] = 0.0f;
            }
        }

        // Load b_shared
        // TODO - we can create variables for the indices.
        if (k+btile_row < B_rows && output_col + btile_col < B_cols) {
            b_shared[btile_row][btile_col] = B_ptr[(k+btile_row) * B_cols + (output_col + btile_col)];
        } else {
            b_shared[btile_row][btile_col] = 0.0f;
        }

        __syncthreads();

        for (int i=0; i<TSZ_COLS; i++) {
            for (int j=0; j<TSZ_STRIPS; j++) {
                out_regs[i] += a_regs[j] * b_shared[j][i];
            }
        }

        __syncthreads();

        if (DEBUG && threadIdx.x == 0 && blockIdx.x == 4) {
            printf("Phase = %d\n", k / TSZ_STRIPS);
            printf("output_row = %d, output_col = %d\n", output_row, output_col);
            printf("=======A_REGISTERS========\n");

            for (int i=0; i<TSZ_STRIPS; i++) {
            printf("%f ", a_regs[i]);
            }
            printf("\n\n\n");

            printf("=========B_SHARED=======\n");
                for (int i=0; i<TSZ_STRIPS; i++) {
                for (int j=0; j<TSZ_COLS; j++) {
                    printf("%f ", b_shared[i][j]);
                }
                printf("\n");
                }
                printf("\n");

            printf("=========OUT_REGS=======\n");
            for (int i = 0; i < TSZ_COLS; i++) {
                printf("%f ", out_regs[i]);
            }
            printf("\n\n");
            }
        }

    if (output_row < C_rows && output_col < C_cols) {
        for (int i=0; i<TSZ_COLS; i++) {
            int store_col = output_col + i;
            if (store_col < C_cols) {
                C_ptr[output_row * C_cols + store_col] = out_regs[i];
            }
        }
    }

    /*
    Simple matmul
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
  
    if (row < C_rows && col < C_cols ) {
      float sum = 0.0;
      for (int i=0; i<A_cols; i++) {
        sum += A[row*A_cols+i] * B[i*B_cols + col];
      }
      C[row*C_cols + col] = sum;
    }
    */
}

// Transpose a row-major [rows, cols] matrix into [cols, rows]
__global__ void transpose_kernel(const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; // column in src
    int r = blockIdx.y * blockDim.y + threadIdx.y; // row in src
    if (r < rows && c < cols) {
        // dst is [cols, rows]
        dst[c * rows + r] = src[r * cols + c];
    }
}

// A @ B = C
// TODO - launch blockDim = <TSZ_ROWS, 1, 1> gridDim = (divide total elements / TSZ_ROWS * TSZ_COLS)
// TODO - kartikx We can either transpose or not.

__global__ void matmul_forward_joint_register_tiling_kernel(float* out, const float* inp, const float* weight, const float* bias, int B, int T, int C, int OC) {

    // This works with:
    // inp = (B, T, C) weight = (C, OC) bias = (OC)
    // As a result, the caller should transpose the weight matrix from (C, OC) to (OC, C) before calling this kernel.
    // Alternatively, we can just modify the kernel to work with (C, OC) instead of (OC, C).
    __shared__ float weight_shared[TSZ_STRIPS][TSZ_COLS];
    float inp_regs[TSZ_STRIPS];
    float out_regs[TSZ_COLS] = {0.0f};

    int batch_idx = blockIdx.y;

    // 1D indexing.
    int tid = threadIdx.x;

    int btile_row = tid / TSZ_COLS;
    int btile_col = tid % TSZ_COLS;

    const float* inp_ptr = inp + batch_idx * T * C;
    const float* weight_ptr = weight;
    float* out_ptr = out + batch_idx * T * OC;

    // Output row and col of the first entry that will be stored by this thread.
    int blocks_per_row = CEIL_DIV(OC, TSZ_COLS);
    // TODO - this depends on how you launch your kernel.
    int output_row = (blockIdx.x / blocks_per_row) * TSZ_ROWS + threadIdx.x;
    int output_col = blockIdx.x % blocks_per_row * TSZ_COLS;

    // TODO print out what each thread is going to calculate.

    // int phases = CEIL_DIV(A_COLS, TSZ_STRIPS);

    // k is always at the offset from which you start reading into A_regs
    for (int k=0; k<C; k+=TSZ_STRIPS) {
        // Load a_regs
        if (output_row < T) {
            for (int i=0; i<TSZ_STRIPS; i++) {
                int k_i = k + i;
                inp_regs[i] = (k_i < C) ? inp_ptr[output_row * C + k_i] : 0.0f;
            }
        } else {
            for (int i=0; i<TSZ_STRIPS; i++) {
                inp_regs[i] = 0.0f;
            }
        }

        // Load 
        // TODO - we can create variables for the indices.
        if (k+btile_row < C && output_col + btile_col < OC) {
            weight_shared[btile_row][btile_col] = weight_ptr[(k+btile_row) * OC + (output_col + btile_col)];
        } else {
            weight_shared[btile_row][btile_col] = 0.0f;
        }

        __syncthreads();

        for (int i=0; i<TSZ_COLS; i++) {
            for (int j=0; j<TSZ_STRIPS; j++) {
                out_regs[i] += inp_regs[j] * weight_shared[j][i];
            }
        }

        __syncthreads();

        if (DEBUG && threadIdx.x == 0 && blockIdx.x == 4) {
            printf("Phase = %d\n", k / TSZ_STRIPS);
            printf("output_row = %d, output_col = %d\n", output_row, output_col);
            printf("=======A_REGISTERS========\n");

            for (int i=0; i<TSZ_STRIPS; i++) {
            printf("%f ", inp_regs[i]);
            }
            printf("\n\n\n");

            printf("=========B_SHARED=======\n");
                for (int i=0; i<TSZ_STRIPS; i++) {
                for (int j=0; j<TSZ_COLS; j++) {
                    printf("%f ", weight_shared[i][j]);
                }
                printf("\n");
                }
                printf("\n");

            printf("=========OUT_REGS=======\n");
            for (int i = 0; i < TSZ_COLS; i++) {
                printf("%f ", out_regs[i]);
            }
            printf("\n\n");
            }
        }

    if (output_row < T && output_col < OC) {
        for (int i=0; i<TSZ_COLS; i++) {
            int store_col = output_col + i;
            if (store_col < OC) {
                float val = out_regs[i] + ((bias != NULL) ? bias[store_col] : 0.0f);
                out_ptr[output_row * OC + store_col] = val;
            }
        }
    }

    /*
    Simple matmul
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
  
    if (row < C_rows && col < C_cols ) {
      float sum = 0.0;
      for (int i=0; i<A_cols; i++) {
        sum += A[row*A_cols+i] * B[i*B_cols + col];
      }
      C[row*C_cols + col] = sum;
    }
    */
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

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    // Transpose weights from [OC, C] to [C, OC] before matmul
    float* weight_T = nullptr;
    cudaMalloc(&weight_T, (size_t)C * OC * sizeof(float));

    // TODO - should we do it like this? or can we operate directly on the un-transposed weights?
    dim3 tBlock(16, 16, 1);
    dim3 tGrid(CEIL_DIV(C, tBlock.x), CEIL_DIV(OC, tBlock.y), 1);
    transpose_kernel<<<tGrid, tBlock>>>(weight, weight_T, OC, C);
    cudaDeviceSynchronize();

    dim3 blockDim(TSZ_ROWS, 1, 1);
    int blocks_per_row = CEIL_DIV(OC, TSZ_COLS);
    int blocks_per_col = CEIL_DIV(T, TSZ_ROWS);
    dim3 gridDim(blocks_per_row * blocks_per_col, B, 1);

    matmul_forward_joint_register_tiling_kernel<<<gridDim, blockDim>>>(out, inp, weight_T, bias, B, T, C, OC);
    cudaDeviceSynchronize();

    cudaFree(weight_T);
}

// batched version.
void matmul_forward_simple(float *out, float *A_d, float *B_d, int batch, int A, int B, int C) {
    // Each block has only TSZ_ROWS threads, each does TSZ_ROWS * TSZ_COLS work.
    dim3 blockDim(TSZ_ROWS, 1, 1);

    // 1D grid, laid out as blocks_per_col x blocks_per_row
    int blocks_per_row = CEIL_DIV(C, TSZ_COLS);
    int blocks_per_col = CEIL_DIV(A, TSZ_ROWS);
    
    // [batch, a, b] * [b, c] -> [batch, a, c]
    dim3 gridDim(blocks_per_row * blocks_per_col, batch, 1);

    matmul_forward_simple_kernel<<<gridDim, blockDim>>>(out, A_d, B_d, batch, A, B, B, C, A, C);
}

#endif // __MATMUL_KERNEL_CUH__