// test_encoder.cu
// Test file for encoder_forward_kernel
// Compares GPU implementation against CPU reference implementation

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <string.h>

// Include CPU kernel for reference
#include "cpu_kernels/encoder.cuh"

// Include GPU kernel to test
#include "kernels/encoder.cuh"

// Include CUDA utilities
#include "utils/cuda_utils.cuh"

// Helper to fill random ints [0, V-1]
void init_random_tokens(int* data, long long size, int V) {
    for (long long i = 0; i < size; ++i) {
        data[i] = rand() % V;
    }
}

// Helper to fill random floats in [-1,1]
void init_random_floats(float* data, long long size) {
    for (long long i = 0; i < size; ++i) {
        data[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }
}

// Elementwise comparison
bool compare_outputs(const float* cpu_out, const float* gpu_out,
                     long long size, float rel_threshold, float abs_threshold) {
    int num_errors = 0;
    const int max_errors_to_print = 10;
    double avg_abs = 0.0;
    float max_abs = 0.0f;

    for (long long i = 0; i < size; ++i) {
        float a = cpu_out[i];
        float b = gpu_out[i];
        float abs_err = fabsf(a - b);
        avg_abs += abs_err;
        if (abs_err > max_abs) max_abs = abs_err;
        float denom = fabsf(a) + 1e-8f;
        float rel_err = abs_err / denom;
        if (!(abs_err <= abs_threshold || rel_err <= rel_threshold)) {
            if (num_errors < max_errors_to_print) {
                printf("  Error idx %lld: CPU=%g GPU=%g abs_err=%g rel_err=%g\n",
                       i, a, b, abs_err, rel_err);
            }
            num_errors++;
        }
    }
    avg_abs /= (double)size;
    printf("  Compared %lld elements — errors: %d, max_abs=%g, avg_abs=%g\n",
           size, num_errors, max_abs, avg_abs);
    return (num_errors == 0);
}

void test_encoder(int B, int T, int C, int V) {
    printf("=== Testing encoder_forward ===\n");
    printf("Config: B=%d, T=%d, C=%d, V=%d\n", B, T, C, V);

    long long inp_size = (long long)B * T;
    long long out_size = (long long)B * T * C;
    long long wte_size = (long long)V * C;
    long long wpe_size = (long long)T * C;

    // Allocate host memory
    int* inp_cpu = (int*)malloc(inp_size * sizeof(int));
    float* wte = (float*)malloc(wte_size * sizeof(float));
    float* wpe = (float*)malloc(wpe_size * sizeof(float));
    float* out_cpu = (float*)malloc(out_size * sizeof(float));
    float* out_gpu_host = (float*)malloc(out_size * sizeof(float));

    // Initialize
    init_random_tokens(inp_cpu, inp_size, V);
    init_random_floats(wte, wte_size);
    init_random_floats(wpe, wpe_size);
    memset(out_cpu, 0, out_size * sizeof(float));
    memset(out_gpu_host, 0, out_size * sizeof(float));

    // Run CPU reference
    encoder_forward_cpu(out_cpu, inp_cpu, wte, wpe, B, T, C);

    // Device allocations
    int* d_inp = nullptr;
    float *d_wte = nullptr, *d_wpe = nullptr, *d_out = nullptr;
    cudaCheck(cudaMalloc(&d_inp, inp_size * sizeof(int)));
    cudaCheck(cudaMalloc(&d_wte, wte_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_wpe, wpe_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, out_size * sizeof(float)));

    // Copy inputs to device
    cudaCheck(cudaMemcpy(d_inp, inp_cpu, inp_size * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_wte, wte, wte_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_wpe, wpe, wpe_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(d_out, 0, out_size * sizeof(float)));

    // Launch GPU wrapper
    encoder_forward(d_out, d_inp, d_wte, d_wpe, B, T, C);

    // Copy back
    cudaCheck(cudaMemcpy(out_gpu_host, d_out, out_size * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare
    float rel_threshold = 1e-5f;
    float abs_threshold = 1e-5f;
    bool ok = compare_outputs(out_cpu, out_gpu_host, out_size, rel_threshold, abs_threshold);
    printf("Compare result: %s\n", ok ? "PASS" : "FAIL");

    // cleanup
    cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_wte));
    cudaCheck(cudaFree(d_wpe));
    cudaCheck(cudaFree(d_out));
    free(inp_cpu);
    free(wte);
    free(wpe);
    free(out_cpu);
    free(out_gpu_host);

    if (!ok) {
        fprintf(stderr, "ENCODER TEST FAILED\n");
        exit(EXIT_FAILURE);
    } else {
        printf("ENCODER TEST PASSED\n");
    }
}

int main(int argc, char** argv) {
    int deviceIdx = 0;
    cudaCheck(cudaSetDevice(deviceIdx));
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceIdx);
    printf("Running on device: %s (cc %d.%d)\n", deviceProp.name, deviceProp.major, deviceProp.minor);

    srand(42);

    printf("\n---- Small test ----\n");
    test_encoder(2, 16, 64, 1000);

    printf("\n---- Medium test ----\n");
    test_encoder(4, 512, 512, 50000);

    printf("\nAll encoder tests finished.\n");
    return 0;
}
