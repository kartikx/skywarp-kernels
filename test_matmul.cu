#include "cpu_kernels/matmul.cuh"
#include "kernels_req_0/matmul.cuh"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>

#ifndef DEBUG
#define DEBUG 0
#endif

void init_random_floats(float* data, long long size) {
    for (long long i = 0; i < size; i++) {
        // TODO - test with floats.
        // data[i] = (float)rand() / (float)RAND_MAX;
        data[i] = i+1;
    }
}

static int count_deviations(const float* a, const float* b, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > 0.01f) {
            // printf("[%d] Expected %f Got %f\n", i, a[i], b[i]);
            count++;
        }
    }
    return count;
}

void simple_matmul_cpu(float* out, const float* a, const float* b, int A, int B, int C) {
    for (int i = 0; i < A; ++i) {
        for (int j = 0; j < C; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < B; ++k) {
                acc += a[i * B + k] * b[k * C + j];
            }
            out[i * C + j] = acc;
        }
    }
}

// [batch, A, B] x [B, C] -> [batch, A, C]
void simple_matmul_batched_cpu(float* out, const float* a, const float* b, int batch, int A, int B, int C) {
    size_t a_batch_stride = (size_t)A * B;
    size_t out_batch_stride = (size_t)A * C;
    for (int n = 0; n < batch; ++n) {
        const float* a_n = a + n * a_batch_stride;
        float* out_n = out + n * out_batch_stride;
        for (int i = 0; i < A; ++i) {
            for (int j = 0; j < C; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < B; ++k) {
                    acc += a_n[i * B + k] * b[k * C + j];
                }
                out_n[i * C + j] = acc;
            }
        }
    }
}

void test_matmul(int B, int T, int C, int OC) {
    printf("=== Testing matmul_forward ===\n");
    printf("Config: B=%d, T=%d, C=%d, OC=%d\n", B, T, C, OC);

    float* inp = (float*)malloc(B * T * C * sizeof(float));
    float* weight = (float*)malloc(OC * C * sizeof(float));
    float* bias = (float*)malloc(OC * sizeof(float));
    float* out_cpu = (float*)malloc(B * T * OC * sizeof(float));

    init_random_floats(inp, B * T * C);
    init_random_floats(weight, OC * C);
    init_random_floats(bias, OC);
    memset(out_cpu, 0, B * T * OC * sizeof(float));

    float *inp_gpu, *weight_gpu, *bias_gpu, *out_gpu_d, *out_gpu;
    
    #if DEBUG
    printf("\n========INPUT=========\n");
    for (int i=0; i<B*T; i++) {
        for (int j=0; j<C; j++) {
            printf("%f ", inp[i * C + j]);
        }
        printf("\n");
    }

    printf("\n========WEIGHT=========\n");
    for (int i=0; i<OC; i++) {
        for (int j=0; j<C; j++) {
            printf("%f ", weight[i*C + j]);
        }
        printf("\n");
    }
    
    printf("\n========BIAS=========\n");
    for (int i=0; i<OC; i++) {
        printf("%f ", bias[i]);
    }
    printf("\n");
    #endif
 
    
    out_gpu = (float*)malloc(B * T * OC * sizeof(float));
    cudaMalloc(&inp_gpu, B * T * C * sizeof(float));
    cudaMalloc(&weight_gpu, OC * C * sizeof(float));
    cudaMalloc(&bias_gpu, OC * sizeof(float));
    cudaMalloc(&out_gpu_d, B * T * OC * sizeof(float));

    cudaMemcpy(inp_gpu, inp, B * T * C * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(weight_gpu, weight, OC * C * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(bias_gpu, bias, OC * sizeof(float), cudaMemcpyHostToDevice);

    matmul_forward_cpu(out_cpu, inp, weight, bias, B, T, C, OC);

    matmul_forward(out_gpu_d, inp_gpu, weight_gpu, bias_gpu, B, T, C, OC);

    cudaDeviceSynchronize();
    cudaMemcpy(out_gpu, out_gpu_d, B * T * OC * sizeof(float), cudaMemcpyDeviceToHost);

    int err = count_deviations(out_cpu, out_gpu, B * T * OC);
    if (err == 0) {
        printf("matmul_forward: PASSED\n");
    } else {
        printf("matmul_forward: FAILED - %d deviations\n", err);
    }

    free(inp);
    free(weight);
    free(bias);
    free(out_cpu);
    cudaFree(inp_gpu);
    cudaFree(weight_gpu);
    cudaFree(bias_gpu);
    cudaFree(out_gpu_d);
    free(out_gpu);
}

void test_matmul_nobias(int B, int T, int C, int OC) {
    printf("=== Testing matmul_forward (no bias) ===\n");
    printf("Config: B=%d, T=%d, C=%d, OC=%d\n", B, T, C, OC);

    float* inp = (float*)malloc(B * T * C * sizeof(float));
    float* weight = (float*)malloc(OC * C * sizeof(float));
    float* out_cpu = (float*)malloc(B * T * OC * sizeof(float));

    init_random_floats(inp, B * T * C);
    init_random_floats(weight, OC * C);
    memset(out_cpu, 0, B * T * OC * sizeof(float));

    float *inp_gpu, *weight_gpu, *out_gpu_d, *out_gpu;
    out_gpu = (float*)malloc(B * T * OC * sizeof(float));
    cudaMalloc(&inp_gpu, B * T * C * sizeof(float));
    cudaMalloc(&weight_gpu, OC * C * sizeof(float));
    cudaMalloc(&out_gpu_d, B * T * OC * sizeof(float));

    cudaMemcpy(inp_gpu, inp, B * T * C * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(weight_gpu, weight, OC * C * sizeof(float), cudaMemcpyHostToDevice);

    matmul_forward_cpu(out_cpu, inp, weight, NULL, B, T, C, OC);
    matmul_forward(out_gpu_d, inp_gpu, weight_gpu, NULL, B, T, C, OC);

    cudaDeviceSynchronize();
    cudaMemcpy(out_gpu, out_gpu_d, B * T * OC * sizeof(float), cudaMemcpyDeviceToHost);

    int err = count_deviations(out_cpu, out_gpu, B * T * OC);
    if (err == 0) {
        printf("matmul_forward (no bias): PASSED\n");
    } else {
        printf("matmul_forward (no bias): FAILED - %d deviations\n", err);
    }

    free(inp);
    free(weight);
    free(out_cpu);
    cudaFree(inp_gpu);
    cudaFree(weight_gpu);
    cudaFree(out_gpu_d);
    free(out_gpu);
}

/*
void test_simplematmul(int A, int B, int C) {
    printf("=== Testing matmul_forward_simple ===\n");
    printf("Config: A=%d, B=%d, C=%d\n", A, B, C);

    size_t size_a = (size_t)A * B;
    size_t size_b = (size_t)B * C;
    size_t size_out = (size_t)A * C;

    float* h_a = (float*)malloc(size_a * sizeof(float));
    float* h_b = (float*)malloc(size_b * sizeof(float));
    float* h_out_cpu = (float*)malloc(size_out * sizeof(float));
    float* h_out_gpu = (float*)malloc(size_out * sizeof(float));

    init_random_floats(h_a, (long long)size_a);
    init_random_floats(h_b, (long long)size_b);
    memset(h_out_cpu, 0, size_out * sizeof(float));
    memset(h_out_gpu, 0, size_out * sizeof(float));

    // printf("Matrix A (h_a):\n");
    // for (int i = 0; i < A; ++i) {
    //     for (int j = 0; j < B; ++j) {
    //         printf("%f ", h_a[i * B + j]);
    //     }
    //     printf("\n");
    // }

    // printf("Matrix B (h_b):\n");
    // for (int i = 0; i < B; ++i) {
    //     for (int j = 0; j < C; ++j) {
    //         printf("%f ", h_b[i * C + j]);
    //     }
    //     printf("\n");
    // }

    float *d_a, *d_b, *d_out;
    cudaMalloc(&d_a, size_a * sizeof(float));
    cudaMalloc(&d_b, size_b * sizeof(float));
    cudaMalloc(&d_out, size_out * sizeof(float));

    cudaMemcpy(d_a, h_a, size_a * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_b * sizeof(float), cudaMemcpyHostToDevice);

    simple_matmul_cpu(h_out_cpu, h_a, h_b, A, B, C);

    // GPU implementation under test
    matmul_forward_simple(d_out, d_a, d_b, 1, A, B, C);

    cudaDeviceSynchronize();
    cudaMemcpy(h_out_gpu, d_out, size_out * sizeof(float), cudaMemcpyDeviceToHost);

    int err = count_deviations(h_out_cpu, h_out_gpu, (int)size_out);
    if (err == 0) {
        printf("matmul_forward_simple: PASSED\n");
    } else {
        printf("matmul_forward_simple: FAILED - %d deviations\n", err);
    }

    free(h_a);
    free(h_b);
    free(h_out_cpu);
    free(h_out_gpu);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
}

void test_simplematmul_batched(int batch, int A, int B, int C) {
    printf("=== Testing matmul_forward_simple (batched) ===\n");
    printf("Config: batch=%d, A=%d, B=%d, C=%d\n", batch, A, B, C);

    size_t size_a = (size_t)batch * A * B;
    size_t size_b = (size_t)B * C;
    size_t size_out = (size_t)batch * A * C;

    float* h_a = (float*)malloc(size_a * sizeof(float));
    float* h_b = (float*)malloc(size_b * sizeof(float));
    float* h_out_cpu = (float*)malloc(size_out * sizeof(float));
    float* h_out_gpu = (float*)malloc(size_out * sizeof(float));

    init_random_floats(h_a, (long long)size_a);
    init_random_floats(h_b, (long long)size_b);
    memset(h_out_cpu, 0, size_out * sizeof(float));
    memset(h_out_gpu, 0, size_out * sizeof(float));

    float *d_a, *d_b, *d_out;
    cudaMalloc(&d_a, size_a * sizeof(float));
    cudaMalloc(&d_b, size_b * sizeof(float));
    cudaMalloc(&d_out, size_out * sizeof(float));

    // Copy all inputs
    cudaMemcpy(d_a, h_a, size_a * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_b * sizeof(float), cudaMemcpyHostToDevice);

    // CPU reference
    simple_matmul_batched_cpu(h_out_cpu, h_a, h_b, batch, A, B, C);

    // Intentionally call the non-batched kernel once; expected to be WRONG for batch>1
    matmul_forward_simple(d_out, d_a, d_b, batch, A, B, C);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out_gpu, d_out, size_out * sizeof(float), cudaMemcpyDeviceToHost);

    int err = count_deviations(h_out_cpu, h_out_gpu, (int)size_out);
    if (err == 0) {
        printf("matmul_forward_simple (batched): PASSED\n");
    } else {
        printf("matmul_forward_simple (batched): FAILED - %d deviations\n", err);
    }

    free(h_a);
    free(h_b);
    free(h_out_cpu);
    free(h_out_gpu);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
}
*/

int main() {
    
    // Simple A(B) x (B,C) matmul sanity checks
    // test_simplematmul(4, 5, 6);
    // test_simplematmul(1, 1, 1);
    // test_simplematmul(8, 8, 8);
    // test_simplematmul(16, 32, 64);
    // test_simplematmul(20, 30, 50);

    // // Edge coverage for non-divisible tiling (TSZ_ROWS=4, TSZ_STRIPS=2, TSZ_COLS=2)
    // // - All three remainders (A%4!=0, B%2!=0, C%2!=0)
    // test_simplematmul(3, 5, 7);
    // // - K remainder only (B%2!=0)
    // test_simplematmul(4, 3, 2);
    // // - Row and col remainders (A%4!=0, C%2!=0)
    // test_simplematmul(5, 8, 3);
    // // - All small with remainders
    // test_simplematmul(5, 3, 3);
    // // - Very narrow output (C=1) to stress right-edge store guards
    // test_simplematmul(7, 9, 1);
    // // - Larger mixed, all not cleanly divisible
    // test_simplematmul(33, 65, 17);

    // Batched coverage
    // test_simplematmul_batched(1, 4, 5, 6);
    // test_simplematmul_batched(3, 4, 5, 6);
    // test_simplematmul_batched(2, 8, 8, 8);
    // test_simplematmul_batched(5, 16, 32, 64);
    // // Non-divisible across all dims
    // test_simplematmul_batched(4, 7, 9, 11);
    // // Narrow C
    // test_simplematmul_batched(6, 13, 17, 1);

    // matmul_forward coverage (register-tiling kernel)
    // test_matmul(2, 3, 5, 7);     // all non-divisible
    // test_matmul(3, 5, 7, 11);    // larger all non-divisible
    // test_matmul(1, 5, 3, 3);     // single batch, small T/C/OC
    // test_matmul(4, 7, 9, 1);     // narrow OC
    // test_matmul(5, 1, 17, 8);    // narrow T

    // test_matmul(4, 8, 16, 16);
    test_matmul(1, 8, 8, 8);
    // test_matmul(8, 16, 128, 128);

    // No-bias variants
    // test_matmul_nobias(3, 5, 7, 11);
    // test_matmul_nobias(2, 9, 13, 5);
}