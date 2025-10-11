#include "cpu_kernels/attention.cuh"
#include "kernels/attention.cuh"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>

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


bool testPermute(int B, int T, int C, int NH) {    
    int HS = C / NH;

    // TODO - assert that NH, C, HS are correct.

    printf("Test Case [B: %d T: %d C: %d NH: %d HS: %d]\n", B, T, C, NH, HS);

    float *q_cpu = (float*) malloc(sizeof(float) * B * NH * T * HS);
    float *k_cpu = (float*) malloc(sizeof(float) * B * NH * T * HS);
    float *v_cpu = (float*) malloc(sizeof(float) * B * NH * T * HS);

    float *inp_cpu = (float*) malloc(sizeof(float) * B * T * 3 * C);
    float *inp_gpu = (float*) malloc(sizeof(float) * B * T * 3 * C);

    size_t input_size = B * T * 3 * C;
    size_t output_size = B * T * C;
    size_t inp_bytes = sizeof(float) * input_size; // B * T * 3*C
    size_t out_bytes = sizeof(float) * output_size; // B*T*C

    // Populate inp with random.
    for (size_t i=0; i<input_size; i++) {
        inp_cpu[i] = (float) rand() / RAND_MAX;
        inp_gpu[i] = inp_cpu[i];
    }

    permute_kernel_cpu(q_cpu, k_cpu, v_cpu, inp_cpu, B, T, NH, HS);

    float *q_gpu = (float*) malloc(out_bytes);
    float *k_gpu = (float*) malloc(out_bytes);
    float *v_gpu = (float*) malloc(out_bytes);


    // Device buffers
    float *d_inp = NULL;
    float *d_q = NULL;
    float *d_k = NULL;
    float *d_v = NULL;

    cudaMalloc(&d_inp, inp_bytes);
    cudaMalloc(&d_q, out_bytes);
    cudaMalloc(&d_k, out_bytes);
    cudaMalloc(&d_v, out_bytes);

    cudaMemcpy(d_inp, inp_gpu, inp_bytes, cudaMemcpyHostToDevice);

    // Total threads calculated according to the permuted output (q / k / v)
    int total = B * NH * T * HS;
    int bs = 256;
    int grid = (total + bs - 1) / bs;

    permute_kernel<<<grid, bs>>>(d_q, d_k, d_v, d_inp, B, T, NH, HS);
    cudaDeviceSynchronize();

    cudaMemcpy(q_gpu, d_q, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(k_gpu, d_k, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(v_gpu, d_v, out_bytes, cudaMemcpyDeviceToHost);

    // Compare
    int elems = B * NH * T * HS;
    int q_err = count_deviations(q_cpu, q_gpu, elems);
    int k_err = count_deviations(k_cpu, k_gpu, elems);
    int v_err = count_deviations(v_cpu, v_gpu, elems);

    if (q_err == 0) {
        // printf("Permute Q: PASSED\n");
    } else {
        printf("Permute Q: FAILED - %d deviations\n", q_err);
    }
    if (k_err == 0) {
        // printf("Permute K: PASSED\n");
    } else {
        printf("Permute K: FAILED - %d deviations\n", k_err);
    }
    if (v_err == 0) {
        // printf("Permute V: PASSED\n");
    } else {
        printf("Permute V: FAILED - %d deviations\n", v_err);
    }

    bool pass = (q_err == 0) && (k_err == 0) && (v_err == 0);

    cudaFree(d_inp);
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);

    free(q_gpu);
    free(k_gpu);
    free(v_gpu);

    free(q_cpu);
    free(k_cpu);
    free(v_cpu);

    free(inp_cpu);
    free(inp_gpu);

    return pass;
}

bool testUnpermute(int B, int T, int C, int NH) {    
    int HS = C / NH;

    // TODO - assert that NH, C, HS are correct.

    printf("Test Case [B: %d T: %d C: %d NH: %d HS: %d]\n", B, T, C, NH, HS);

    float *outp_cpu = (float*) malloc(sizeof(float) * B * T * C);
    float *inp_cpu = (float*) malloc(sizeof(float) * B * T * C);
    float *inp_gpu = (float*) malloc(sizeof(float) * B * T * C);
    float *outp_gpu = (float*) malloc(sizeof(float) * B * T * C);

    size_t input_size = B * T * C;
    size_t output_size = B * T * C;
    size_t inp_bytes = sizeof(float) * input_size; // B * T * C
    size_t out_bytes = sizeof(float) * output_size; // B*T*C

    // Populate inp with random.
    for (size_t i=0; i<input_size; i++) {
        inp_cpu[i] = (float) rand() / RAND_MAX;
        inp_gpu[i] = inp_cpu[i];
    }

    unpermute_kernel_cpu(inp_cpu, outp_cpu, B, T, NH, HS);

    // Device buffers
    float *d_inp = NULL;
    float *d_outp = NULL;

    cudaMalloc(&d_inp, inp_bytes);
    cudaMalloc(&d_outp, out_bytes);

    cudaMemcpy(d_inp, inp_gpu, inp_bytes, cudaMemcpyHostToDevice);

    // Total threads calculated according to the unpermuted output
    int total = B * NH * T * HS;
    int bs = 256;
    int grid = (total + bs - 1) / bs;

    unpermute_kernel<<<grid, bs>>>(d_inp, d_outp, B, T, NH, HS);
    cudaDeviceSynchronize();

    cudaMemcpy(outp_gpu, d_outp, out_bytes, cudaMemcpyDeviceToHost);

    // Compare
    int elems = B * NH * T * HS;
    int out_err = count_deviations(outp_cpu, outp_gpu, elems);
    if (out_err == 0) {
        // printf("Unpermute: PASSED\n");
    } else {
        printf("Unpermute: FAILED - %d deviations\n", out_err);
    }

    bool pass = (out_err == 0);

    cudaFree(d_inp);
    cudaFree(d_outp);

    free(inp_cpu);
    free(outp_cpu);
    free(inp_gpu);
    free(outp_gpu);

    return pass;
}

bool testPermuteKernels() {
    printf("=======Testing Permute Kernel=======\n\n");

    // B, T, C, NH
    // These cover small, single-head, many-heads, and larger shapes. Ensure C % NH == 0.
    int testCases[][4] = {
        {1, 1, 1, 1},      // minimal
        {1, 4, 4, 1},      // single head
        {2, 2, 16, 4},     // small multi-head
        {1, 2, 8, 2},      // small
        {4, 128, 128, 8},  // larger batch, NH divides C
        {2, 16, 64, 16},   // many heads
        {3, 5, 30, 5}      // non-power-of-two dims
    };

    int passed = 0;
    int total = sizeof(testCases) / sizeof(testCases[0]);
    for (int i = 0; i < total; ++i) {
        bool ok = testPermute(testCases[i][0], testCases[i][1], testCases[i][2], testCases[i][3]);
        if (ok) passed++;
    }
    printf("Permute summary: %d/%d passed\n", passed, total);
    return (passed == total);
}

bool testUnpermuteKernels() {
    printf("=======Testing Unpermute Kernel=======\n\n");

    // B, T, C, NH
    int testCasesU[][4] = {
        {1, 1, 1, 1},
        {1, 4, 4, 1},
        {2, 2, 16, 4},
        {1, 2, 8, 2},
        {4, 128, 128, 8},
        {2, 16, 64, 16},
        {3, 5, 30, 5}
    };

    int passed = 0;
    int total = sizeof(testCasesU) / sizeof(testCasesU[0]);
    for (int i = 0; i < total; ++i) {
        bool ok = testUnpermute(testCasesU[i][0], testCasesU[i][1], testCasesU[i][2], testCasesU[i][3]);
        if (ok) passed++;
    }
    printf("Unpermute summary: %d/%d passed\n", passed, total);
    return (passed == total);
}


int main() {
    bool p_ok = testPermuteKernels();
    bool u_ok = testUnpermuteKernels();

    if (p_ok && u_ok) {
        printf("ALL TESTS PASSED\n");
        return 0;
    } else {
        printf("SOME TESTS FAILED\n");
        return 1;
    }
}