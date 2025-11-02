#include "cpu_kernels/matmul.cuh"
#include "kernels_req_0/matmul.cuh"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>

void init_random_floats(float* data, long long size) {
    for (long long i = 0; i < size; i++) {
        data[i] = (float)rand() / (float)RAND_MAX;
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
    
    /*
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
    */
 
    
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

int main() {
    test_matmul(4, 8, 16, 16);
    test_matmul(1, 1, 4, 4);
    test_matmul(8, 16, 128, 128);
}