//-----------------------------------------------------------------------------------------------
// Test file for softmax_forward_kernel
// Compares GPU implementation against CPU reference implementation
//-----------------------------------------------------------------------------------------------

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// Include CPU kernel for reference
#include "cpu_kernels/attention.cuh"

// Include GPU kernel to test
#include "kernels/softmax.cuh"

// Include CUDA utilities
#include "utils/cuda_utils.cuh"

// Helper function to initialize random data
void init_random_data(float* data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f; // Random values between -1 and 1
    }
}

// Helper function to compare CPU and GPU outputs
bool compare_outputs(const float* cpu_out, const float* gpu_out, int size, float threshold, const char* test_name) {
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
            if (num_errors < max_errors_to_print) {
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
        printf("  ✗ FAILED\n\n");
        return false;
    }
}

// Test function for softmax
void test_softmax(int N, int T, float inv_temperature, float threshold) {
    printf("=== Testing softmax_forward_kernel ===\n");
    printf("Configuration: N=%d, T=%d, inv_temperature=%.4f\n\n", N, T, inv_temperature);

    int input_size = N * T * T;
    int output_size = N * T * T;

    // Allocate host memory
    float* inp_cpu = (float*)malloc(input_size * sizeof(float));
    float* out_cpu = (float*)malloc(output_size * sizeof(float));
    float* out_gpu_host = (float*)malloc(output_size * sizeof(float));

    // Initialize input with random data
    init_random_data(inp_cpu, input_size);

    // Zero out outputs
    memset(out_cpu, 0, output_size * sizeof(float));
    memset(out_gpu_host, 0, output_size * sizeof(float));

    // Run CPU reference implementation
    softmax_forward_cpu(out_cpu, inv_temperature, inp_cpu, N, T);

    // Allocate GPU memory
    float* inp_gpu;
    float* out_gpu;
    cudaCheck(cudaMalloc(&inp_gpu, input_size * sizeof(float)));
    cudaCheck(cudaMalloc(&out_gpu, output_size * sizeof(float)));

    // Copy input to GPU
    cudaCheck(cudaMemcpy(inp_gpu, inp_cpu, input_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemset(out_gpu, 0, output_size * sizeof(float)));

    // Launch GPU kernel
    // Based on the comment in softmax.cuh: gridDim.x = N, blockDim.x = T
    // But we have N*T rows, each of size T
    // So we need N*T blocks
    dim3 gridDim(N * T);
    dim3 blockDim(T);

    softmax_forward_kernel<<<gridDim, blockDim>>>(out_gpu, inv_temperature, inp_gpu, N, T);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaDeviceSynchronize());

    // Copy result back to host
    cudaCheck(cudaMemcpy(out_gpu_host, out_gpu, output_size * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare results
    bool passed = compare_outputs(out_cpu, out_gpu_host, output_size, threshold, "softmax_forward");

    // Verify softmax properties on a few samples
    printf("=== Verifying Softmax Properties ===\n");
    int num_samples_to_check = (N * T < 5) ? N * T : 5;
    bool properties_valid = true;

    for (int sample = 0; sample < num_samples_to_check; sample++) {
        float sum = 0.0f;
        int row_idx = sample;
        int own_pos = row_idx % T;

        // Sum should be 1.0 for valid positions
        for (int i = 0; i <= own_pos; i++) {
            float val = out_gpu_host[row_idx * T + i];
            sum += val;

            // Check if value is non-negative
            if (val < 0.0f) {
                printf("  Row %d: Negative value at position %d: %.8f\n", row_idx, i, val);
                properties_valid = false;
            }
        }

        // Check if sum is approximately 1.0
        float sum_error = fabsf(sum - 1.0f);
        if (sum_error > 1e-5f) {
            printf("  Row %d (own_pos=%d): Sum = %.8f (should be 1.0, error = %.8e)\n",
                   row_idx, own_pos, sum, sum_error);
            properties_valid = false;
        } else {
            printf("  Row %d (own_pos=%d): Sum = %.8f ✓\n", row_idx, own_pos, sum);
        }
    }

    if (properties_valid) {
        printf("  ✓ Softmax properties verified\n\n");
    } else {
        printf("  ✗ Softmax properties check failed\n\n");
    }

    // Cleanup
    free(inp_cpu);
    free(out_cpu);
    free(out_gpu_host);
    cudaCheck(cudaFree(inp_gpu));
    cudaCheck(cudaFree(out_gpu));

    if (!passed || !properties_valid) {
        printf("OVERALL: FAILED\n");
        exit(EXIT_FAILURE);
    }
    printf("OVERALL: PASSED\n");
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
    // Note: CPU uses double precision intermediate calculations, GPU uses single precision
    // So some difference is expected
    float threshold = 1e-5f;  // Relative error threshold

    // Test Case 1: Small test
    printf("\n========================================\n");
    printf("Test Case 1: Small configuration\n");
    printf("========================================\n");
    test_softmax(4, 8, 1.0f, threshold);

    // Test Case 2: Medium test (typical attention scenario)
    printf("\n========================================\n");
    printf("Test Case 2: Medium configuration\n");
    printf("========================================\n");
    test_softmax(12, 16, 0.125f, threshold);

    // Test Case 3: Larger test
    printf("\n========================================\n");
    printf("Test Case 3: Larger configuration\n");
    printf("========================================\n");
    test_softmax(48, 64, 0.0883883f, threshold);  // 1/sqrt(128) for 128-dim embeddings

    // Test Case 4: Different temperature
    printf("\n========================================\n");
    printf("Test Case 4: Different inv_temperature\n");
    printf("========================================\n");
    test_softmax(8, 32, 0.5f, threshold);

    printf("\n========================================\n");
    printf("All tests PASSED!\n");
    printf("========================================\n");

    return 0;
}
