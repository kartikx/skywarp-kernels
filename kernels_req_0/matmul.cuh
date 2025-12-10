#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

// Tile parameters (override via -DTSZ_STRIPS=... -DTSZ_COLS=... -DTSZ_ROWS=...)
#ifndef TSZ_STRIPS
#define TSZ_STRIPS 16
#endif
#ifndef TSZ_COLS
#define TSZ_COLS 8
#endif
#ifndef TSZ_ROWS
#define TSZ_ROWS (TSZ_COLS * TSZ_STRIPS)
#endif


#ifndef DEBUG
#define DEBUG false
#endif

__device__ inline void debug_print_tile_state(int phase_idx,
                                              int output_row,
                                              int output_col,
                                              const float* inp_regs,
                                              const float* weight_shared_flat,
                                              const float* out_regs) {
    printf("Phase = %d\n", phase_idx);
    printf("output_row = %d, output_col = %d\n", output_row, output_col);
    printf("=======A_REGISTERS========\n");
    for (int i = 0; i < TSZ_STRIPS; i++) {
        printf("%f ", inp_regs[i]);
    }
    printf("\n\n\n");

    printf("=========B_SHARED=======\n");
    for (int i = 0; i < TSZ_COLS; i++) {
        for (int j = 0; j < TSZ_STRIPS; j++) {
            // weight_shared is [TSZ_COLS][TSZ_STRIPS]
            printf("%f ", weight_shared_flat[i * TSZ_STRIPS + j]);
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

// Transpose a row-major [rows, cols] matrix into [cols, rows]
__global__ void transpose_kernel(const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; // column in src
    int r = blockIdx.y * blockDim.y + threadIdx.y; // row in src
    if (r < rows && c < cols) {
        // dst is [cols, rows]
        dst[c * rows + r] = src[r * cols + c];
    }
}

/**
  * inp = (B, T, C) weight = (OC, C) bias = (OC)
  * out = (B, T, OC)
  */
__global__ void matmul_forward_joint_register_tiling_kernel(float* out, const float* inp, const float* weight, const float* bias, int B, int T, int C, int OC) {
    // Weight is tranposed, so is weight_shared.
    __shared__ float weight_shared[TSZ_COLS][TSZ_STRIPS];
    float inp_regs[TSZ_STRIPS];
    float out_regs[TSZ_COLS] = {0.0f};

    int batch_idx = blockIdx.y;

    // 1D indexing.
    int tid = threadIdx.x;

    int btile_row = tid / TSZ_STRIPS;
    // Consecutive threads load consecutive values from the same row of weight.
    // Hence, we get coalesced memory access.
    int btile_col = tid % TSZ_STRIPS;

    // Each batch is launched in a separate block.
    const float* inp_ptr = inp + batch_idx * T * C;
    const float* weight_ptr = weight;
    float* out_ptr = out + batch_idx * T * OC;

    int blocks_per_row = CEIL_DIV(OC, TSZ_COLS);

    // Output row and col of the first entry that will be stored by this thread.
    // This depends on how you launch your kernel.
    int output_row = (blockIdx.x / blocks_per_row) * TSZ_ROWS + threadIdx.x;
    int output_col = blockIdx.x % blocks_per_row * TSZ_COLS;

    // k is the offset from which you start reading into input.
    for (int k=0; k<C; k+=TSZ_STRIPS) {
        // Load inp_regs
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

        // Load weight_shared.
        int weight_row = output_col + btile_row;
        int weight_col = k + btile_col;
        if (weight_row < OC && weight_col < C) {
            weight_shared[btile_row][btile_col] = weight_ptr[weight_row * C + weight_col];
        } else {
            weight_shared[btile_row][btile_col] = 0.0f;
        }

        __syncthreads();

        for (int i=0; i<TSZ_COLS; i++) {
            for (int j=0; j<TSZ_STRIPS; j++) {
                // Take care of tranposed weight_shared.
                out_regs[i] += inp_regs[j] * weight_shared[i][j];
            }
        }

        __syncthreads();

        if (DEBUG && threadIdx.x == 0 && blockIdx.x == 0) {
            debug_print_tile_state(k / TSZ_STRIPS, output_row, output_col,
                                   inp_regs, &weight_shared[0][0], out_regs);
        }
    }

    if (output_row < T && output_col < OC) {
        for (int i=0; i<TSZ_COLS; i++) {
            int store_col = output_col + i;
            if (store_col < OC) {
                // Really important! if bias is NULL, we don't want to add garbage values.
                float val = out_regs[i] + ((bias != NULL) ? bias[store_col] : 0.0f);
                out_ptr[output_row * OC + store_col] = val;
            }
        }
    }
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    dim3 blockDim(TSZ_ROWS, 1, 1);

    int blocks_per_row = CEIL_DIV(OC, TSZ_COLS);
    int blocks_per_col = CEIL_DIV(T, TSZ_ROWS);

    dim3 gridDim(blocks_per_row * blocks_per_col, B, 1);

    matmul_forward_joint_register_tiling_kernel<<<gridDim, blockDim>>>(out, inp, weight, bias, B, T, C, OC);

    cudaDeviceSynchronize();
}

#endif // __MATMUL_KERNEL_CUH__