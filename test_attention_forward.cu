//-----------------------------------------------------------------------------------------------
// Comprehensive test for full attention_forward GPU implementation vs CPU reference
// Tests the complete attention pipeline: permute -> Q@K^T -> softmax -> P@V -> unpermute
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
#include "kernels/attention.cuh"
#include "kernels/softmax.cuh"

// Include CUDA utilities
#include "utils/cuda_utils.cuh"

// Helper function to initialize random data
void init_random_data(float* data, int size, float range_min = -1.0f, float range_max = 1.0f) {
    for (int i = 0; i < size; i++) {
        data[i] = range_min + ((float)rand() / RAND_MAX) * (range_max - range_min);
    }
}

// Helper function to compare CPU and GPU outputs with detailed statistics
bool compare_outputs(const float* cpu_out, const float* gpu_out, int size,
                     float threshold, const char* test_name, bool verbose = true) {
    int num_errors = 0;
    float max_error = 0.0f;
    float avg_error = 0.0f;
    float max_relative_error = 0.0f;
    const int max_errors_to_print = 10;

    for (int i = 0; i < size; i++) {
        float diff = fabsf(cpu_out[i] - gpu_out[i]);
        float relative_error = diff / (fabsf(cpu_out[i]) + 1e-8f);

        avg_error += diff;
        if (diff > max_error) {
            max_error = diff;
        }
        if (relative_error > max_relative_error) {
            max_relative_error = relative_error;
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
    printf("  Max relative error: %.8e\n", max_relative_error);
    printf("  Avg absolute error: %.8e\n", avg_error);

    if (num_errors == 0) {
        printf("  ✓ PASSED\n\n");
        return true;
    } else {
        printf("  ✗ FAILED (%d/%d elements incorrect)\n\n", num_errors, size);
        return false;
    }
}

// Test full attention_forward: GPU vs CPU
void test_attention_forward(int B, int T, int C, int NH, float threshold) {
    printf("=== Testing Full attention_forward (GPU vs CPU) ===\n");
    printf("Configuration: B=%d, T=%d, C=%d, NH=%d, HS=%d\n\n", B, T, C, NH, C/NH);

    int HS = C / NH;
    int inp_size = B * T * 3 * C;  // Input is (B, T, 3C) for QKV
    int qkvr_size = 3 * B * T * C; // Separate Q, K, V buffers
    int att_size = B * NH * T * T; // Attention scores
    int out_size = B * T * C;      // Output size

    // Allocate host memory
    float* inp_cpu = (float*)malloc(inp_size * sizeof(float));
    float* inp_gpu_host = (float*)malloc(inp_size * sizeof(float)); // Separate copy for GPU
    float* qkvr_cpu = (float*)malloc(qkvr_size * sizeof(float));
    float* qkvr_gpu_host = (float*)malloc(qkvr_size * sizeof(float));
    float* att_cpu = (float*)malloc(att_size * sizeof(float));
    float* att_gpu_host = (float*)malloc(att_size * sizeof(float));
    float* out_cpu = (float*)malloc(out_size * sizeof(float));
    float* out_gpu_host = (float*)malloc(out_size * sizeof(float));

    // Initialize input with random data
    init_random_data(inp_cpu, inp_size);

    // Copy input for GPU (since inp is used as scratch buffer)
    memcpy(inp_gpu_host, inp_cpu, inp_size * sizeof(float));

    // Zero out outputs
    memset(qkvr_cpu, 0, qkvr_size * sizeof(float));
    memset(qkvr_gpu_host, 0, qkvr_size * sizeof(float));
    memset(att_cpu, 0, att_size * sizeof(float));
    memset(att_gpu_host, 0, att_size * sizeof(float));
    memset(out_cpu, 0, out_size * sizeof(float));
    memset(out_gpu_host, 0, out_size * sizeof(float));

    // Run CPU reference implementation
    printf("Running CPU reference...\n");
    attention_forward_cpu(out_cpu, qkvr_cpu, att_cpu, inp_cpu, B, T, C, NH);

    // Allocate GPU memory
    float* inp_gpu_d;
    float* qkvr_gpu_d;
    float* att_gpu_d;
    float* out_gpu_d;
    cudaCheck(cudaMalloc(&inp_gpu_d, inp_size * sizeof(float)));
    cudaCheck(cudaMalloc(&qkvr_gpu_d, qkvr_size * sizeof(float)));
    cudaCheck(cudaMalloc(&att_gpu_d, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&out_gpu_d, out_size * sizeof(float)));

    // Copy inputs to GPU
    cudaCheck(cudaMemcpy(inp_gpu_d, inp_gpu_host, inp_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(qkvr_gpu_d, 0, qkvr_size * sizeof(float)));
    cudaCheck(cudaMemset(att_gpu_d, 0, att_size * sizeof(float)));
    cudaCheck(cudaMemset(out_gpu_d, 0, out_size * sizeof(float)));

    // Launch GPU implementation
    printf("Running GPU implementation...\n");
    attention_forward(out_gpu_d, qkvr_gpu_d, att_gpu_d, inp_gpu_d, B, T, C, NH);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // Copy results back to host
    cudaCheck(cudaMemcpy(out_gpu_host, out_gpu_d, out_size * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(qkvr_gpu_host, qkvr_gpu_d, qkvr_size * sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(att_gpu_host, att_gpu_d, att_size * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare final output
    printf("\nComparing final outputs...\n");
    bool output_passed = compare_outputs(out_cpu, out_gpu_host, out_size, threshold, "attention_forward_output");

    // Print a few sample values for manual verification
    printf("Sample output values (first 10 elements):\n");
    for (int i = 0; i < 10 && i < out_size; i++) {
        printf("  [%d] CPU: %.8f, GPU: %.8f, diff: %.8e\n",
               i, out_cpu[i], out_gpu_host[i], fabsf(out_cpu[i] - out_gpu_host[i]));
    }
    printf("\n");

    // Optionally compare intermediate results (QKV and attention scores)
    printf("Comparing intermediate attention scores (for debugging)...\n");
    bool att_passed = compare_outputs(att_cpu, att_gpu_host, att_size, threshold, "attention_scores", false);

    // Cleanup
    free(inp_cpu);
    free(inp_gpu_host);
    free(qkvr_cpu);
    free(qkvr_gpu_host);
    free(att_cpu);
    free(att_gpu_host);
    free(out_cpu);
    free(out_gpu_host);
    cudaCheck(cudaFree(inp_gpu_d));
    cudaCheck(cudaFree(qkvr_gpu_d));
    cudaCheck(cudaFree(att_gpu_d));
    cudaCheck(cudaFree(out_gpu_d));

    if (!output_passed) {
        printf("attention_forward test FAILED\n");
        exit(EXIT_FAILURE);
    }
    printf("attention_forward test PASSED\n\n");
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
    // GPU vs CPU can have numerical differences due to:
    // - Different floating point accumulation order
    // - Parallel reduction patterns
    // - Softmax numerical stability differences
    // Relative errors of ~1-2% are acceptable for GPU vs CPU comparison
    float threshold = 0.02f;  // 2% relative error threshold

    printf("\n========================================\n");
    printf("FULL ATTENTION FORWARD TESTS (GPU vs CPU)\n");
    printf("========================================\n\n");

    // Test Case 1: Small configuration (easy to debug)
    printf("\n========================================\n");
    printf("Test Case 1: Small configuration\n");
    printf("========================================\n");
    int B1 = 2, T1 = 8, C1 = 64, NH1 = 4;
    test_attention_forward(B1, T1, C1, NH1, threshold);

    // Test Case 2: Single batch, single head (simplest case)
    printf("\n========================================\n");
    printf("Test Case 2: Single batch, single head\n");
    printf("========================================\n");
    int B2 = 1, T2 = 4, C2 = 8, NH2 = 1;
    test_attention_forward(B2, T2, C2, NH2, threshold);

    // Test Case 3: Medium configuration (realistic GPT-2 small)
    printf("\n========================================\n");
    printf("Test Case 3: Medium configuration\n");
    printf("========================================\n");
    int B3 = 4, T3 = 16, C3 = 768, NH3 = 12;
    test_attention_forward(B3, T3, C3, NH3, threshold);

    // Test Case 4: Larger sequence length
    printf("\n========================================\n");
    printf("Test Case 4: Larger sequence length\n");
    printf("========================================\n");
    int B4 = 2, T4 = 32, C4 = 256, NH4 = 8;
    test_attention_forward(B4, T4, C4, NH4, threshold);

    // Test Case 5: Large batch
    printf("\n========================================\n");
    printf("Test Case 5: Large batch\n");
    printf("========================================\n");
    int B5 = 8, T5 = 16, C5 = 128, NH5 = 8;
    test_attention_forward(B5, T5, C5, NH5, threshold);

    printf("\n========================================\n");
    printf("All attention_forward tests PASSED!\n");
    printf("========================================\n");

    return 0;
}
