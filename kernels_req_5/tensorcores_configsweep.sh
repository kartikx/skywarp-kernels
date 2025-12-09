#!/bin/bash
####################################################################
# Configuration Sweep Driver for Tensor Cores (Attention & Matmul) #
####################################################################

# Kernels Swept:
# Matmul
# Attention

# 1. Loops through each set of possible macro definition
# 2. Builds & saves binary for test_gpt2 for each config combination
# 3. Batches job using configsweep.slurm for each config combination
# 4. Outputs main Nsys and Ncu profiling reports and each with parseable csv versions for each config combination

# IMPORTANT:   If you are  sweeping different configs, macro names for kernels that are being swept/changed cannot be the same as ones in other kernels that are also currently being run
#              because they are redefined in the Makefile at runtime from the kernels_req_5/<insert optimized kernel type>_configsweep.sh using -D tags. These redefinitions apply to all
#              macros with the same name as those being reset in configsweep.sh with -DMACRO_NAME. The redefinition is in the configsweep.sh rather than the Makefile, as to keep changes
#              within the kernels_req_# files.

# How to run:
# if there are profiling jobs for same kernel, make sure previous are saved or outside this folder
# make sure to include relevant edited files in gpt2.cuh instead of M1 "kernels/..." : #include "kernel_files_edited_for_sweep/tensorcores/attention.cuh" #include "kernel_files_edited_for_sweep/tensorcores/matmul.cuh"
# cd fa25_ece408 (home directory)
# bash ./kernels_req_5/tensorcores_configsweep.sh

set -euo pipefail   # exit if there any errors in arithmetic, building, or batch

# Different Macro Configs
# attention kernel:
# ATTN_TILE_SIZES=(32)
# PERMUTE_BLOCK_SIZES=(256)
# UNPERMUTE_BLOCK_SIZES=(256)
#matmul kernel:
BLOCK_DIM_COMBOS=(
    "32 4"
    "64 2"
    "64 4"
    "128 2"
    "128 4"
)
BLOCK_SIZES_1D=(256 512)
TOTAL_CONFIG_TESTS=$((${#BLOCK_DIM_COMBOS[@]}*${#BLOCK_SIZES_1D[@]}))
TEST_GPT2_VERSION_ON=1

OUTPUT_DIR="kernels_req_5/tensorcores"
LOG_DIR="kernels_req_5/tensorcores/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

curr_config_combo=0

# loop through each set of possible macro definition & build binaries for each
for BLOCK_DIM_COMBO in "${BLOCK_DIM_COMBOS[@]}"; do
    read -r BLOCK_DIM_X BLOCK_DIM_Y <<< "$BLOCK_DIM_COMBO"
    # for ATTN_TILE_SIZE in "${ATTN_TILE_SIZES[@]}"; do
        for BLOCK_SIZE_1D in "${BLOCK_SIZES_1D[@]}"; do

        # make filename & respective binary directory for each config combination
        ((++curr_config_combo))
        CONFIG_NAME="${curr_config_combo}_BX${BLOCK_DIM_X}_BY${BLOCK_DIM_Y}_B1D${BLOCK_SIZE_1D}"
        
        BUILD_DIR="${OUTPUT_DIR}/${CONFIG_NAME}"
        mkdir -p "$BUILD_DIR"

        echo "Building & Batching Config Combo #${curr_config_combo}"

        # clear binaries
        make clean
        # make binaries with CFLAGS from Makefile & new macros
        # no Makefile changes needed because we edit the macros at runtime w/ -D
        make test_gpt2 CFLAGS="-O3 -arch=sm_86 -std=c++11 -rdc=true -g -lineinfo -DDEBUG=0 \
        -DBLOCK_DIM_X=${BLOCK_DIM_X} \
        -DBLOCK_DIM_Y=${BLOCK_DIM_Y} \
        -DBLOCK_SIZE_1D=${BLOCK_SIZE_1D}"

        # batch slurm
        if [[ -f test_gpt2 ]]; then               # if make succeeded
            # copy the binary for this config combo to the respective build directory so the slurm file sees it
            cp test_gpt2 "$BUILD_DIR/"

            sbatch --job-name="${CONFIG_NAME}" \
                --output="${BUILD_DIR}/${CONFIG_NAME}.out" \
                --error="${BUILD_DIR}/${CONFIG_NAME}.err" \
                --export=ALL,CONFIG_NAME="${CONFIG_NAME}",BUILD_DIR="${BUILD_DIR}" \
                kernels_req_5/testgpt2_configsweep.slurm
        else
            echo "ERROR: build failed for ${CONFIG_NAME}"
        fi

        done
    # done
done