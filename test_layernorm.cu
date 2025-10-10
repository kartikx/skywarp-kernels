// test_layernorm.cu
// Test file for layernorm_forward_kernel
// Compares GPU implementation against CPU reference implementation

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <string.h>

#include "kernels/layernorm.cuh"
#include "utils/cuda_utils.cuh"

// Helper to fill random floats in [-1,1]
void init_random_floats(float* data, long long size) {
    for (long long i = 0; i < size; ++i) {
        data[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    }
}

// CPU reference layernorm
void layernorm_forward_cpu(float* out, float* mean, float* rstd, const float* inp,
                           const float* weight, const float* bias,
                           int B, int T, int C) {
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            int base = (b * T + t) * C;
            float m = 0.0f;
            for (int c = 0; c < C; ++c) {
                m += inp[base + c];
            }
            m /= C;
            mean[b * T + t] = m;

            float var = 0.0f;
            for (int c = 0; c < C; ++c) {
                float diff = inp[base + c] - m;
                var += diff * diff;
            }
            float inv_std = 1.0f / sqrtf(var / C + 1e-5f);
            rstd[b * T + t] = inv_std;

            for (int c = 0; c < C; ++c) {
                out[base + c] = (inp[base + c] - m) * inv_std * weight[c] + bias[c];
            }
        }
    }
}

// Compare outputs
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

void test_layernorm(int B, int T, int C) {
    printf("=== Testing layernorm_forward ===\n");
    printf("Config: B=%d, T=%d, C=%d\n", B, T, C);

    long long size_tokens = (long long)B * T;
    long long size_out = size_tokens * C;

    float* inp = (float*)malloc(size_out * sizeof(float));
    float* weight = (float*)malloc(C * sizeof(float));
    float* bias = (float*)malloc(C * sizeof(float));
    float* out_cpu = (float*)malloc(size_out * sizeof(float));
    float* out_gpu_host = (float*)malloc(size_out * sizeof(float));
    float* mean_cpu = (float*)malloc(size_tokens * sizeof(float));
    float* mean_gpu = (float*)malloc(size_tokens * sizeof(float));
    float* rstd_cpu = (float*)malloc(size_tokens * sizeof(float));
    float* rstd_gpu = (float*)malloc(size_tokens * sizeof(float));

    init_random_floats(inp, size_out);
    init_random_floats(weight, C);
    init_random_floats(bias, C);
    memset(out_cpu, 0, size_out * sizeof(float));
    memset(out_gpu_host, 0, size_out * sizeof(float));

    // Run CPU reference
    layernorm_forward_cpu(out_cpu, mean_cpu, rstd_cpu, inp, weight, bias, B, T, C);

    // Device allocations
    float *d_inp, *d_weight, *d_bias, *d_out, *d_mean, *d_rstd;
    cudaCheck(cudaMalloc(&d_inp, size_out * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight, C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_bias, C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, size_out * sizeof(float)));
    cudaCheck(cudaMalloc(&d_mean, size_tokens * sizeof(float)));
    cudaCheck(cudaMalloc(&d_rstd, size_tokens * sizeof(float)));

    // Copy to device
    cudaCheck(cudaMemcpy(d_inp, inp, size_out * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight, weight, C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_bias, bias, C * sizeof(float), cudaMemcpyHostToDevice));

    // Launch GPU kernel
    layernorm_forward(d_out, d_mean, d_rstd, d_inp, d_weight, d_bias, B, T, C);

    // Copy back
    cudaCheck(cudaMemcpy(out_gpu_host, d_out, size_out * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(mean_gpu, d_mean, size_tokens * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(rstd_gpu, d_rstd, size_tokens * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare
    float rel_threshold = 1e-5f;
    float abs_threshold = 1e-5f;
    bool ok_out = compare_outputs(out_cpu, out_gpu_host, size_out, rel_threshold, abs_threshold);
    bool ok_mean = compare_outputs(mean_cpu, mean_gpu, size_tokens, rel_threshold, abs_threshold);
    bool ok_rstd = compare_outputs(rstd_cpu, rstd_gpu, size_tokens, rel_threshold, abs_threshold);

    if (ok_out && ok_mean && ok_rstd) {
        printf("LAYERNORM TEST PASSED\n");
    } else {
        fprintf(stderr, "LAYERNORM TEST FAILED\n");
        exit(EXIT_FAILURE);
    }

    // Cleanup
    cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_weight));
    cudaCheck(cudaFree(d_bias));
    cudaCheck(cudaFree(d_out));
    cudaCheck(cudaFree(d_mean));
    cudaCheck(cudaFree(d_rstd));
    free(inp);
    free(weight);
    free(bias);
    free(out_cpu);
    free(out_gpu_host);
    free(mean_cpu);
    free(mean_gpu);
    free(rstd_cpu);
    free(rstd_gpu);
}

int main() {
    int deviceIdx = 0;
    cudaCheck(cudaSetDevice(deviceIdx));
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceIdx);
    printf("Running on device: %s (cc %d.%d)\n", deviceProp.name, deviceProp.major, deviceProp.minor);

    srand(42);

    printf("\n---- Small test ----\n");
    test_layernorm(2, 16, 64);

    printf("\n---- Medium test ----\n");
    test_layernorm(4, 512, 512);

    printf("\nAll layernorm tests finished.\n");
    return 0;
}
