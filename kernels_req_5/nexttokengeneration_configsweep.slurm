#!/bin/bash
#SBATCH --job-name="verify"
#SBATCH --output="verify_output.out"
#SBATCH --error="verify_errors.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects,perf,nvperf"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 02:00:00

module reset
module load cuda/12.8

INPUT="Once upon a time"         # phrase must be same for profiling x 3 in this file

# go into build directory respective to each configuration combination
cd "${BUILD_DIR}"

echo -e "job $SLURM_JOBID for ${CONFIG_NAME} is starting on `hostname`\n\n"

# run overall inference test
# srun ./test_gpt2

srun ./next_token_generation "${INPUT}"        # phrase must be same for profiling x 3 in this file

# =========================== Profiling ===========================
# To use profiling tools, uncomment the below commands, and make sure
# your constraint parameter is set to "projects,perf,nvperf"
# Please make sure to set it back to "projects" for standard testing.

# --Generate nsys profile information, output will be in test_gpt2_nsys_prof.out--
srun nsys profile -o "nsys_${CONFIG_NAME}" --stats=true ./next_token_generation "${INPUT}" > "nsys_${CONFIG_NAME}.out"     # using -o and name to name the nsys-rep file after the config terms, so the export csv can read it (probably could do without since every report is unique within their own build folder)

# output nsys report to parseable
nsys stats --report=cuda_gpu_kern_sum,cuda_api_sum --format=csv --output="nsys_csv_${CONFIG_NAME}" "nsys_${CONFIG_NAME}.nsys-rep"

# --Generate analysis_file.ncu-rep with a detailed profiling result---
ncu --set full -f -o "ncu_${CONFIG_NAME}" ./next_token_generation "${INPUT}" > "next_token_generation_${CONFIG_NAME}.out"

# output ncu analysis to a parseable csv
ncu --import "ncu_${CONFIG_NAME}.ncu-rep" --csv --page raw > "ncu_csv_${CONFIG_NAME}.csv"