#!/bin/bash
#################################################
# Configuration Sweep Driver for Split K Matmul #
#################################################

# 1. Loops through each set of possible macro definition
# 2. Builds & saves binary for test_gpt2 or next_token_generation for each config combination
# 3. Batches job using configsweep.slurm for each config combination
# 4. Outputs main Nsys and Ncu profiling reports and each with parseable csv versions for each config combination

# IMPORTANT:   If you are  sweeping different configs, macro names for kernels that are being swept/changed cannot be the same as ones in other kernels that are also currently being run
#              because they are redefined in the Makefile at runtime from the kernels_req_5/<insert optimized kernel type>_configsweep.sh using -D tags. These redefinitions apply to all
#              macros with the same name as those being reset in configsweep.sh with -DMACRO_NAME. The redefinition is in the configsweep.sh rather than the Makefile, as to keep changes
#              within the kernels_req_# files.

# How to run:
# if there are profiling jobs for same kernel, make sure previous are saved or outside this folder
# make sure to include relevant edited files in gpt2.cuh instead of M1 "kernels/..." : #include "kernel_files_edited_for_sweep/splitk/matmul.cuh"
# cd fa25_ece408 (home directory)
# bash ./kernels_req_5/splitk_configsweep.sh

# Notes:
# - can't run loop within slurm script --> lacks parallelism
# - call whole slurm script batch within loop --> unsafe because of recomplied binaries
# - send config names through echo or export

set -euo pipefail   # stop if there any errors

# Different Macro Configs
SPLITK_METHODS=(0 1)          # whether it uses atomicAdd or reduction
BLOCK_SIZES=(256 512)         # secondary kernel block sizes: reduction + bias or bias kernel
TILE_WIDTHS=(16 32)           # tile sizes are same for M, N, & K, but they are separately implemented in code (could test different sizes with added for loops but profiling would take significantly longer)
NUM_SPLITS=(1 3 5)
TOTAL_CONFIG_TESTS=$((${#SPLITK_METHODS[@]}*${#BLOCK_SIZES[@]}*${#TILE_WIDTHS[@]}*${#NUM_SPLITS[@]}))

OUTPUT_DIR="kernels_req_5/splitk_matmul"
LOG_DIR="kernels_req_5/splitk_matmul/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

curr_config_combo=0

# loop through each set of possible macro definition & build binaries for each
for SPLITK_METHOD in "${SPLITK_METHODS[@]}"; do
    for BLOCK_SIZE in "${BLOCK_SIZES[@]}"; do
        for TILE_WIDTH in "${TILE_WIDTHS[@]}"; do
            for NUM_SPLIT in "${NUM_SPLITS[@]}"; do

            # make filename & respective binary directory for each config combination
            ((++curr_config_combo))
            CONFIG_NAME="${curr_config_combo}_METHOD${SPLITK_METHOD}_BLOCKSIZE${BLOCK_SIZE}_TILEWIDTH${TILE_WIDTH}_NUMSPLITS${NUM_SPLIT}"
            
            BUILD_DIR="${OUTPUT_DIR}/${CONFIG_NAME}"
            mkdir -p "$BUILD_DIR"

            echo "Running Config Combo #${curr_config_combo} out of ${TOTAL_CONFIG_TESTS}"

            # clear binaries
            make clean
            # make binaries with CFLAGS from Makefile & new macros for Split K matmul
            # no Makefile changes needed because we edit the macros at runtime w/ -D
            make test_gpt2 CFLAGS="-O3 -arch=sm_86 -std=c++11 -rdc=true -g -lineinfo -DDEBUG=0 \
            -DMATMUL_SPLITK_METHOD=${SPLITK_METHOD} \
            -DREDUCTION_BIAS_BLOCK_SIZE=${BLOCK_SIZE} \
            -DTILE_WIDTH_N=${TILE_WIDTH} \
            -DTILE_WIDTH_M=${TILE_WIDTH} \
            -DTILE_WIDTH_K=${TILE_WIDTH} \
            -DNUM_SPLITS=${NUM_SPLIT}"

            # batch slurm
            if [[ -f test_gpt2 ]]; then               # if make succeeded
                # copy the binary for this config combo to the respective build directory so the slurm file sees it
                cp test_gpt2 "$BUILD_DIR/"

                sbatch --job-name="${CONFIG_NAME}" \
                    --output="${OUTPUT_DIR}/${CONFIG_NAME}.out" \
                    --error="${OUTPUT_DIR}/${CONFIG_NAME}.err" \
                    --export=ALL,CONFIG_NAME="${CONFIG_NAME}",BUILD_DIR="${BUILD_DIR}" \
                    kernels_req_5/testgpt2_configsweep.slurm
            else
                echo "ERROR: build failed for ${CONFIG_NAME}"
            fi

            done
        done
    done
done