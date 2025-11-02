#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define BLOCK_SIZE 256

#define TILE_SIZE 2

// TODO - Use joint register tiling here.
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight, const float* bias, int B, int T, int C, int OC) {
    __shared__ float inp_shared[TILE_SIZE][TILE_SIZE];
    __shared__ float weight_shared[TILE_SIZE][TILE_SIZE];
    // shared float bias_shared[TILE_SIZE];

    int tx = threadIdx.x, ty = threadIdx.y;

    // This is on the output.

    // col will range from [0, OC - 1]
    int col = blockIdx.x * blockDim.x + tx;
    // row will range from [0, B*T - 1]
    int row = blockIdx.y * blockDim.y + ty;

    // something wacky going on here, how am I getting multiple (0, 0) pairs?

    if (col == 0 && row == 0) {
        printf("Block Dim: [%d %d %d] Grid Dim: [%d %d %d] \n", blockDim.x, blockDim.y, blockDim.z, 
            gridDim.x, gridDim.y, gridDim.z);
    }

    /*
    // Let's do simple mat-mul first. (B*T, C) * (OC, C)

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

    // is it good to have weight in (OC, C) or should we transpose it? -> memory access patterns.

    // load input and weight into shared memory. what about bias?
    float outval = 0.0f;

    // ? bug 1
    for (int phase = 0; phase < CEIL_DIV(C, TILE_SIZE); phase++) {
        // load input_shared
        if (row < B * T && (phase * TILE_SIZE + tx) < C) {
            // Do we not need to worry about batch here? (inp = inp + B*T*C or something?)
            inp_shared[ty][tx] = inp[row * C + phase*TILE_SIZE + tx];
        } else {
            inp_shared[ty][tx] = 0.0f;
        }

        // load weight_shared, conditions are slightly different because your weight matrix is OC * C
        // ? bug 3
        // should this be col or ty?
        if (col < OC && (phase * TILE_SIZE + ty) < C) {
            // ? bug 2
            // I am loading the weight into shared memory such that it is transposed.
            // check the final calculation line below.
            // weight_shared[ty][tx] = weight[col * C + phase*TILE_SIZE + ty];
            weight_shared[ty][tx] = weight[col * C + phase*TILE_SIZE + tx];
        } else {
            weight_shared[ty][tx] = 0.0f;
        }

        // maybe thread id 0 could load bias?
        // TODO - first test out with 0 bias.

        // TODO - should inp and weight be tiled the same way?

        // if (col < OC) {
        //     bias_shared[tx] = bias[col];
        // }

        __syncthreads();

        // TODO - confirm that this loads shmem correctly.
        if (blockIdx.x == 0 && blockIdx.y == 0 && tx == 0 && ty == 0) {
            printf("Phase: %d\n", phase);
            
        /*
            printf("=======INP_SHARED======\n");
            for (int i=0; i<TILE_SIZE; i++) {
                for (int j=0; j<TILE_SIZE; j++) {
                    printf("%f ", inp_shared[i][j]);
                }
                printf("\n");
            }
        */

            printf("=======WEIGHT_SHARED======\n");
            for (int i=0; i<TILE_SIZE; i++) {
                for (int j=0; j<TILE_SIZE; j++) {
                    printf("%f ", weight_shared[i][j]);
                }
                printf("\n");
            }
        }

        for (int i=0; i<TILE_SIZE; i++) {
            // if (blockIdx.x == 0 && blockIdx.y == 0 && tx == 0 && ty == 0) {
            //     printf("[%d] %f %f \n", i, inp_shared[ty][i], weight_shared[tx][i]);
            // }
            // outval += inp_shared[ty][i] * weight_shared[i][tx];
            outval += inp_shared[ty][i] * weight_shared[tx][i];
        }

        __syncthreads();
    }

    if (row < B * T && col < OC) {
        // TODO - load from shared?
        // outval += bias[col];
        out[row * OC + col] = outval;
    }
}


void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    // int total = B * T * OC;

    printf("Launching matmul optimized kernel\n");

    dim3 blockDim(TILE_SIZE, TILE_SIZE, 1);
    dim3 gridDim(CEIL_DIV(OC, TILE_SIZE), CEIL_DIV(B * T, TILE_SIZE), 1);

    // TODO We can also improve the launch configuration.
    matmul_forward_kernel<<<gridDim, blockDim>>>(out, inp, weight, bias, B, T, C, OC);
    cudaDeviceSynchronize();
}

#endif // __MATMUL_KERNEL_CUH__