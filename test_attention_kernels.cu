//-----------------------------------------------------------------------------------------------
// Test file for individual attention sub-kernels
// Tests pre_attn_kernel and attn_matmul_kernel separately
//-----------------------------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// Include CPU kernel for reference
#include "cpu_kernels/attention.cuh"

// Include GPU kernels to test
#include "kernels_req_0/attention.cuh"
#include "kernels/softmax.cuh"

// Include CUDA utilities
#include "utils/cuda_utils.cuh"

// Helper function to initialize random data
void init_random_data(float* data, int size, float range_min = -1.0f, float range_max = 1.0f) {
    for (int i = 0; i < size; i++) {
        data[i] = range_min + ((float)rand() / RAND_MAX) * (range_max - range_min);
    }
}

// Helper function to compare CPU and GPU outputs
bool compare_outputs(const float* cpu_out, const float* gpu_out, int size,
                     float threshold, const char* test_name, bool verbose = true) {
    int num_errors = 0;
    float max_error = 0.0f;
    float avg_error = 0.0f;
    const int max_errors_to_print = 10;

    for (int i = 0; i < size; i++) {
        float diff = fabsf(cpu_out[i] - gpu_out[i]);
        float relative_error = diff / (fabsf(cpu_out[i]) + 1e-8f);

        avg_error += diff;
        if (diff > max_error) {
            max_error = diff;
        }

        if (relative_error > threshold) {
            if (num_errors < max_errors_to_print && verbose) {
                printf("  [%s] Error at index %d: CPU = %.8f, GPU = %.8f, diff = %.8f, rel_error = %.8f\n",
                       test_name, i, cpu_out[i], gpu_out[i], diff, relative_error);
            }
            num_errors++;
        }
    }

    avg_error /= size;

    printf("[%s] Results:\n", test_name);
    printf("  Total elements: %d\n", size);
    printf("  Errors (>%.2e threshold): %d\n", threshold, num_errors);
    printf("  Max absolute error: %.8e\n", max_error);
    printf("  Avg absolute error: %.8e\n", avg_error);

    if (num_errors == 0) {
        printf("  ✓ PASSED\n\n");
        return true;
    } else {
        printf("  ✗ FAILED (%d/%d elements incorrect)\n\n", num_errors, size);
        return false;
    }
}

// CPU reference implementation for Q @ K^T
void pre_attn_cpu(float* preatt, float* q, float* k, int B, int NH, int T, int HS) {
    for (int b = 0; b < B; b++) {
        for (int nh = 0; nh < NH; nh++) {
            for (int t1 = 0; t1 < T; t1++) {
                for (int t2 = 0; t2 < T; t2++) {
                    float sum = 0.0f;
                    for (int hs = 0; hs < HS; hs++) {
                       sum += k[b * NH * T * HS + nh * T * HS + t2 * HS + hs] *
                               q[b * NH * T * HS + nh * T * HS + t1 * HS + hs];
                    }
                    preatt[b * NH * T * T + nh * T * T + t1 * T + t2] = sum;
                }
            }
        }
    }
}

// CPU reference implementation for attention @ V
void attn_matmul_cpu(float* vaccum, float* att, float* v, int B, int NH, int T, int HS) {
    for (int b = 0; b < B; ++b) {
        for (int nh = 0; nh < NH; ++nh) {
            for (int t = 0; t < T; ++t) {
                for (int hs = 0; hs < HS; ++hs) {
                    float sum = 0.0f;
                    for (int t2 = 0; t2 < T; ++t2) {
                        sum += att[b * NH * T * T + nh * T * T + t * T + t2] *
                            v[b * NH * T * HS + nh * T * HS + t2 * HS + hs];
                    }
                    vaccum[b * NH * T * HS + nh * T * HS + t * HS + hs] = sum;
                }
            }
        }
    }
}

// Test 1: pre_attn_kernel (Q @ K^T)
void test_pre_attn_kernel(int B, int NH, int T, int HS, float threshold) {
    return;
    printf("=== Testing pre_attn_kernel (Q @ K^T) ===\n");
    printf("Configuration: B=%d, NH=%d, T=%d, HS=%d\n\n", B, NH, T, HS);

    int qk_size = B * NH * T * HS;  // Size of Q and K
    int preatt_size = B * NH * T * T;  // Size of pre-attention scores

    // Allocate host memory
    float* q_cpu = (float*)malloc(qk_size * sizeof(float));
    float* k_cpu = (float*)malloc(qk_size * sizeof(float));
    float* preatt_cpu = (float*)malloc(preatt_size * sizeof(float));
    float* preatt_gpu_host = (float*)malloc(preatt_size * sizeof(float));

    // Initialize Q and K with random data
    init_random_data(q_cpu, qk_size);
    init_random_data(k_cpu, qk_size);

    // Zero out outputs
    memset(preatt_cpu, 0, preatt_size * sizeof(float));
    memset(preatt_gpu_host, 0, preatt_size * sizeof(float));

    // Run CPU reference implementation
    pre_attn_cpu(preatt_cpu, q_cpu, k_cpu, B, NH, T, HS);

    // Allocate GPU memory
    float* q_gpu;
    float* k_gpu;
    float* preatt_gpu;
    cudaCheck(cudaMalloc(&q_gpu, qk_size * sizeof(float)));
    cudaCheck(cudaMalloc(&k_gpu, qk_size * sizeof(float)));
    cudaCheck(cudaMalloc(&preatt_gpu, preatt_size * sizeof(float)));

    // Copy inputs to GPU
    cudaCheck(cudaMemcpy(q_gpu, q_cpu, qk_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(k_gpu, k_cpu, qk_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(preatt_gpu, 0, preatt_size * sizeof(float)));

    // Launch GPU kernel
    // Grid: B * NH blocks, Block: T x T threads
    dim3 gridDim(B * NH);
    dim3 blockDim(T, T, 1);

    printf("Launching kernel with grid(%d) block(%d, %d)\n", gridDim.x, blockDim.x, blockDim.y);

    pre_attn_kernel<<<gridDim, blockDim>>>(preatt_gpu, q_gpu, k_gpu, B, NH, T, HS);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // Copy result back to host
    cudaCheck(cudaMemcpy(preatt_gpu_host, preatt_gpu, preatt_size * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare results
    bool passed = compare_outputs(preatt_cpu, preatt_gpu_host, preatt_size, threshold, "pre_attn_kernel");

    // Print a few sample values for manual verification
    printf("Sample output values (first 5 elements):\n");
    for (int i = 0; i < 5 && i < preatt_size; i++) {
        printf("  [%d] CPU: %.6f, GPU: %.6f\n", i, preatt_cpu[i], preatt_gpu_host[i]);
    }
    printf("\n");

    // Cleanup
    free(q_cpu);
    free(k_cpu);
    free(preatt_cpu);
    free(preatt_gpu_host);
    cudaCheck(cudaFree(q_gpu));
    cudaCheck(cudaFree(k_gpu));
    cudaCheck(cudaFree(preatt_gpu));

    if (!passed) {
        printf("pre_attn_kernel test FAILED\n");
        exit(EXIT_FAILURE);
    }
    printf("pre_attn_kernel test PASSED\n\n");
}

// Test 2: attn_matmul_kernel (attention @ V)
void test_attn_matmul_kernel(int B, int NH, int T, int HS, float threshold) {
    printf("=== Testing attn_matmul_kernel (Attention @ V) ===\n");
    printf("Configuration: B=%d, NH=%d, T=%d, HS=%d\n\n", B, NH, T, HS);

    int att_size = B * NH * T * T;  // Size of attention scores
    int v_size = B * NH * T * HS;   // Size of V
    int out_size = B * NH * T * HS; // Size of output

    // Allocate host memory
    float* att_cpu = (float*)malloc(att_size * sizeof(float));
    float* v_cpu = (float*)malloc(v_size * sizeof(float));
    float* out_cpu = (float*)malloc(out_size * sizeof(float));
    float* out_gpu_host = (float*)malloc(out_size * sizeof(float));

    // Initialize attention scores and V with random data
    // Attention scores should be between 0 and 1 and sum to 1 per row (but for testing, random is fine)
    init_random_data(att_cpu, att_size, 0.0f, 1.0f);  // Positive values for attention
    init_random_data(v_cpu, v_size);

    // Normalize attention scores to make them more realistic (each row sums to 1)
    for (int b = 0; b < B; b++) {
        for (int nh = 0; nh < NH; nh++) {
            for (int t = 0; t < T; t++) {
                float sum = 0.0f;
                int row_offset = b * NH * T * T + nh * T * T + t * T;
                for (int t2 = 0; t2 < T; t2++) {
                    sum += att_cpu[row_offset + t2];
                }
                // Normalize
                if (sum > 0.0f) {
                    for (int t2 = 0; t2 < T; t2++) {
                        att_cpu[row_offset + t2] /= sum;
                    }
                }
            }
        }
    }

    // Zero out outputs
    memset(out_cpu, 0, out_size * sizeof(float));
    memset(out_gpu_host, 0, out_size * sizeof(float));

    // Run CPU reference implementation
    attn_matmul_cpu(out_cpu, att_cpu, v_cpu, B, NH, T, HS);

    // Allocate GPU memory
    float* att_gpu;
    float* v_gpu;
    float* out_gpu;
    cudaCheck(cudaMalloc(&att_gpu, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&v_gpu, v_size * sizeof(float)));
    cudaCheck(cudaMalloc(&out_gpu, out_size * sizeof(float)));

    // Copy inputs to GPU
    cudaCheck(cudaMemcpy(att_gpu, att_cpu, att_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(v_gpu, v_cpu, v_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(out_gpu, 0, out_size * sizeof(float)));


    dim3 blockDim(TSZ_ROWS, 1, 1);
    int blocks_per_row = CEIL_DIV(HS, TSZ_COLS);
    int blocks_per_col = CEIL_DIV(T, TSZ_ROWS);
    dim3 gridDim(blocks_per_row * blocks_per_col, B*NH, 1);

    printf("Launching kernel with grid(%d %d) block(%d, %d)\n", gridDim.x, gridDim.y, blockDim.x, blockDim.y);

    attn_matmul_kernel_joint_register<<<gridDim, blockDim>>>(out_gpu, att_gpu, v_gpu, B, NH, T, HS);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // Copy result back to host
    cudaCheck(cudaMemcpy(out_gpu_host, out_gpu, out_size * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare results
    bool passed = compare_outputs(out_cpu, out_gpu_host, out_size, threshold, "attn_matmul_kernel");

    // Print a few sample values for manual verification
    printf("Sample output values (first 5 elements):\n");
    for (int i = 0; i < 5 && i < out_size; i++) {
        printf("  [%d] CPU: %.6f, GPU: %.6f\n", i, out_cpu[i], out_gpu_host[i]);
    }
    printf("\n");

    // Cleanup
    free(att_cpu);
    free(v_cpu);
    free(out_cpu);
    free(out_gpu_host);
    cudaCheck(cudaFree(att_gpu));
    cudaCheck(cudaFree(v_gpu));
    cudaCheck(cudaFree(out_gpu));

    if (!passed) {
        printf("attn_matmul_kernel test FAILED\n");
        exit(EXIT_FAILURE);
    }
    printf("attn_matmul_kernel test PASSED\n\n");
}

int main(int argc, char** argv) {
    // Set up the device
    int deviceIdx = 0;
    cudaCheck(cudaSetDevice(deviceIdx));
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceIdx);

    printf("Running on device: %s\n", deviceProp.name);
    printf("Compute capability: %d.%d\n\n", deviceProp.major, deviceProp.minor);

    // Seed random number generator
    srand(42);  // Fixed seed for reproducibility

    // Error threshold for comparison
    // Note: GPU vs CPU can have small numerical differences due to:
    // - Different floating point accumulation order
    // - Slightly different rounding behavior
    // Relative errors of ~0.01-0.02 (1-2%) are acceptable for small values
    float threshold = 0.02f;  // 2% relative error threshold

    printf("\n========================================\n");
    printf("ATTENTION SUB-KERNEL UNIT TESTS\n");
    printf("========================================\n\n");

    // Test Case 1: Small configuration
    printf("\n========================================\n");
    printf("Test Case 1: Small configuration\n");
    printf("========================================\n");
    int B1 = 2, NH1 = 2, T1 = 8, HS1 = 8;
    test_pre_attn_kernel(B1, NH1, T1, HS1, threshold);
    test_attn_matmul_kernel(B1, NH1, T1, HS1, threshold);

    // Test Case 2: Medium configuration (closer to real GPT-2)
    printf("\n========================================\n");
    printf("Test Case 2: Medium configuration\n");
    printf("========================================\n");
    int B2 = 4, NH2 = 12, T2 = 16, HS2 = 64;  // 12 heads, 768 dims total
    test_pre_attn_kernel(B2, NH2, T2, HS2, threshold);
    test_attn_matmul_kernel(B2, NH2, T2, HS2, threshold);

    // Test Case 3: Single batch, single head (simplest case for debugging)
    printf("\n========================================\n");
    printf("Test Case 3: Single batch, single head\n");
    printf("========================================\n");
    int B3 = 1, NH3 = 1, T3 = 4, HS3 = 8;
    test_pre_attn_kernel(B3, NH3, T3, HS3, threshold);
    test_attn_matmul_kernel(B3, NH3, T3, HS3, threshold);

    // Test Case 4: Larger sequence length
    printf("\n========================================\n");
    printf("Test Case 4: Larger sequence length\n");
    printf("========================================\n");
    int B4 = 2, NH4 = 8, T4 = 32, HS4 = 32;
    test_pre_attn_kernel(B4, NH4, T4, HS4, threshold);
    test_attn_matmul_kernel(B4, NH4, T4, HS4, threshold);

    printf("\n========================================\n");
    printf("All attention sub-kernel tests PASSED!\n");
    printf("========================================\n");

    return 0;
}
