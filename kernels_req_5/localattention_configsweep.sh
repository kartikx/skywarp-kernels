#!/bin/bash
###########################################################
# Configuration Sweep Driver for Local/Windowed Attention #
###########################################################

# 1. Loops through each set of possible macro definition
# 2. Builds & saves binary for test_gpt2 or next_token_generation for each config combination (if you edit this script for testgpt2 you must comment out the verification check part in test_gpt2 b/c local attention trades accuracy for speed)
# 3. Batches job using configsweep.slurm for each config combination
# 4. Outputs main Nsys and Ncu profiling reports and each with parseable csv versions for each config combination

# IMPORTANT:   If you are  sweeping different configs, macro names for kernels that are being swept/changed cannot be the same as ones in other kernels that are also currently being run
#              because they are redefined in the Makefile at runtime from the kernels_req_5/<insert optimized kernel type>_configsweep.sh using -D tags. These redefinitions apply to all
#              macros with the same name as those being reset in configsweep.sh with -DMACRO_NAME. The redefinition is in the configsweep.sh rather than the Makefile, as to keep changes
#              within the kernels_req_# files.

# How to run:
# if there are profiling jobs for same kernel, make sure previous are saved or outside this folder
# make sure to include relevant edited files in gpt2.cuh instead of M1 "kernels/..." : #include "kernel_files_edited_for_sweep/localattention/attention.cuh"
# cd fa25_ece408 (home directory)
# bash ./kernels_req_5/localattention_configsweep.sh

# Note: could use local_attn_verify.cu or test_gpt2 as a profiling test as well, but this script uses next_token_generation as there are multiple forward passes with larger T sizes

set -euo pipefail   # exit if there any errors in arithmetic, building, or batch

# Different Macro Configs
WINDOW_SIZES=(64 128 256)
PERMUTE_BLOCK_SIZES=(256 512)
UNPERMUTE_BLOCK_SIZES=(256 512)
TOTAL_CONFIG_TESTS=$((${#WINDOW_SIZES[@]}*${#PERMUTE_BLOCK_SIZES[@]}*${#UNPERMUTE_BLOCK_SIZES[@]}))
TEST_GPT2_VERSION_ON=1

OUTPUT_DIR="kernels_req_5/local_attention"
LOG_DIR="kernels_req_5/local_attention/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

curr_config_combo=0

# loop through each set of possible macro definition & build binaries for each
for WINDOW_SIZE in "${WINDOW_SIZES[@]}"; do
    for PERMUTE_BLOCK_SIZE in "${PERMUTE_BLOCK_SIZES[@]}"; do
        for UNPERMUTE_BLOCK_SIZE in "${UNPERMUTE_BLOCK_SIZES[@]}"; do

        # make filename & respective binary directory for each config combination
        ((++curr_config_combo))
        CONFIG_NAME="${curr_config_combo}_WS${WINDOW_SIZE}PBS${PERMUTE_BLOCK_SIZE}UPBS${UNPERMUTE_BLOCK_SIZE}"
        
        BUILD_DIR="${OUTPUT_DIR}/${CONFIG_NAME}"
        mkdir -p "$BUILD_DIR"

        echo "Building & Batching Config Combo #${curr_config_combo} out of ${TOTAL_CONFIG_TESTS}"

        # clear binaries
        make clean
        # make binaries with CFLAGS from Makefile & new macros for Split K matmul
        # no Makefile changes needed because we edit the macros at runtime w/ -D
        make next_token_generation CFLAGS="-O3 -arch=sm_86 -std=c++11 -rdc=true -g -lineinfo -DDEBUG=0 \
        -DTEST_GPT2_VERSION_ON=${TEST_GPT2_VERSION_ON} \
        -DWINDOW_SIZE=${WINDOW_SIZE} \
        -DPERMUTE_BLOCK_SIZE=${PERMUTE_BLOCK_SIZE} \
        -DUNPERMUTE_BLOCK_SIZE=${UNPERMUTE_BLOCK_SIZE}"

        # batch slurm
        if [[ -f next_token_generation ]]; then               # if make succeeded
            # copy the binary for this config combo to the respective build directory so the slurm file sees it
            cp next_token_generation "$BUILD_DIR/"

            sbatch --job-name="${CONFIG_NAME}" \
                --output="${BUILD_DIR}/${CONFIG_NAME}.out" \
                --error="${BUILD_DIR}/${CONFIG_NAME}.err" \
                --export=ALL,CONFIG_NAME="${CONFIG_NAME}",BUILD_DIR="${BUILD_DIR}" \
                kernels_req_5/nexttokengeneration_configsweep.slurm
        else
            echo "ERROR: build failed for ${CONFIG_NAME}"
        fi

        done
    done
done