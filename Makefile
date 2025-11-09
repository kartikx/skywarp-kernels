# Compiler and flags
NVCC = nvcc
# Allow DEBUG to be set from the environment or CLI (make DEBUG=1)
DEBUG ?= 0
CFLAGS = -O3 -arch=sm_86 -std=c++11 -rdc=true -g -lineinfo -DDEBUG=$(DEBUG)

# Include and library paths for cuBLAS
CUBLAS_INCLUDES = -I/usr/local/cuda/include
CUBLAS_LIBS = -L/usr/local/cuda/lib64 -lcublas -lcublasLt

# Build mode selection (e.g., make MODE=req_3 ...)
MODE ?= base

ifeq ($(MODE),req_0)
CFLAGS += -DUSE_KERNELS_REQ_0
endif

ifeq ($(MODE),req_1)
CFLAGS += -DUSE_KERNELS_REQ_1
endif

ifeq ($(MODE),req_2)
CFLAGS += -DUSE_KERNELS_REQ_2
endif

ifeq ($(MODE),req_3)
CFLAGS += -DUSE_KERNELS_REQ_3
endif

# Kernel files
KERNELS = $(wildcard kernels/*.cuh)
CPU_KERNELS = $(wildcard cpu_kernels/*.cuh)
KERNELS_REQ_0 = $(wildcard kernels_req_0/*.cuh)

# Default target
all: output_verification_rand test_gpt2 test_gpt2_kernels next_token_generation test_softmax test_attention_kernels test_attention_forward

# Individual targets
.output_verification_rand: output_verification_rand
output_verification_rand: output_verification_rand.cu $(KERNELS) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c output_verification_rand.cu -o output_verification_rand.o
	$(NVCC) $(CFLAGS) -o output_verification_rand output_verification_rand.o $(CUBLAS_LIBS)

.test_gpt2: test_gpt2
test_gpt2: test_gpt2.cu $(KERNELS) $(KERNELS_REQ_0)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_gpt2.cu -o test_gpt2.o
	$(NVCC) $(CFLAGS) -o test_gpt2 test_gpt2.o $(CUBLAS_LIBS)

.test_gpt2_kernels: test_gpt2_kernels
test_gpt2_kernels: test_gpt2_kernels.cu $(KERNELS) $(KERNELS_REQ_0)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_gpt2_kernels.cu -o test_gpt2_kernels.o
	$(NVCC) $(CFLAGS) -o test_gpt2_kernels test_gpt2_kernels.o $(CUBLAS_LIBS)

.next_token_generation: next_token_generation
next_token_generation: next_token_generation.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c next_token_generation.cu -o next_token_generation.o
	$(NVCC) $(CFLAGS) -o next_token_generation next_token_generation.o $(CUBLAS_LIBS)

.test_softmax: test_softmax
test_softmax: test_softmax.cu $(KERNELS) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_softmax.cu -o test_softmax.o
	$(NVCC) $(CFLAGS) -o test_softmax test_softmax.o $(CUBLAS_LIBS)

.test_attention_kernels: test_attention_kernels
test_attention_kernels: test_attention_kernels.cu $(KERNELS) $(KERNELS_REQ_0) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_attention_kernels.cu -o test_attention_kernels.o
	$(NVCC) $(CFLAGS) -o test_attention_kernels test_attention_kernels.o $(CUBLAS_LIBS)

.test_attention_forward: test_attention_forward
test_attention_forward: test_attention_forward.cu $(KERNELS) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_attention_forward.cu -o test_attention_forward.o
	$(NVCC) $(CFLAGS) -o test_attention_forward test_attention_forward.o $(CUBLAS_LIBS)

.test_permute_unpermute: test_permute_unpermute
test_permute_unpermute: test_permute_unpermute.cu $(KERNELS) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_permute_unpermute.cu -o test_permute_unpermute.o
	$(NVCC) $(CFLAGS) -o test_permute_unpermute test_permute_unpermute.o $(CUBLAS_LIBS)

.test_matmul: test_matmul
test_matmul: test_matmul.cu $(KERNELS) $(CPU_KERNELS) $(KERNELS_REQ_0)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -c test_matmul.cu -o test_matmul.o
	$(NVCC) $(CFLAGS) -o test_matmul test_matmul.o $(CUBLAS_LIBS)

# for milestone 3
.local_attn_verify: local_attn_verify
local_attn_verify: local_attn_verify.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) -g -c local_attn_verify.cu -o local_attn_verify.o
	$(NVCC) $(CFLAGS) -g -o local_attn_verify local_attn_verify.o $(CUBLAS_LIBS)

# Clean target
clean:
	rm -f *.o output_verification_rand test_gpt2 model_output next_token_generation local_attn_verify test_softmax test_attention_kernels test_attention_forward test_permute_unpermute

.PHONY: all output_verification_rand model_output test_gpt2 test_gpt2_kernels next_token_generation local_attn_verify test_softmax test_attention_kernels test_attention_forward test_permute_unpermute clean
