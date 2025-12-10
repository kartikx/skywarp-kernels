#!/bin/bash

# Driver script to:
# 1) Build multiple joint-tiling matmul variants (kernels_req_0/matmul.cuh) into separate binaries
# 2) Submit all of them at once via sbatch, each writing logs named with their IDs
#
# Usage (on login node, not with sbatch):
#   ./verify_joint.slurm
# Optional: customize lists via env vars:
#   S_LIST="8 16 32" C_LIST="4 8 16"
#
# Notes:
# - TSZ_ROWS is derived as TSZ_STRIPS * TSZ_COLS for each combo.
# - Builds target the test_matmul binary, which exercises kernels_req_0/matmul.cuh.

set -euo pipefail

# ---------------- Configuration ----------------
# Tile candidates (can be overridden via environment)
S_LIST=${S_LIST:-"16 32"}
C_LIST=${C_LIST:-"8 16"}

# Slurm resources (align with verify2.slurm)
PARTITION=${PARTITION:-gpuA40x4}
MEM=${MEM:-12G}
NODES=${NODES:-1}
NTASKS_PER_NODE=${NTASKS_PER_NODE:-1}
CPUS_PER_TASK=${CPUS_PER_TASK:-1}
CONSTRAINT=${CONSTRAINT:-"projects,perf,nvperf"}
GPUS_PER_NODE=${GPUS_PER_NODE:-1}
GPU_BIND=${GPU_BIND:-closest}
ACCOUNT=${ACCOUNT:-bche-delta-gpu}
TIME=${TIME:-"00:10:00"}
CUDA_MODULE=${CUDA_MODULE:-"cuda/12.4"}

# Output directories
BIN_DIR="joint_binaries"
LOG_DIR="joint_logs"
mkdir -p "$BIN_DIR" "$LOG_DIR"

# ---------------- Build all variants ----------------
declare -a BUILT_IDS=()
for S in $S_LIST; do
  for COL in $C_LIST; do
    ROW=$((S * COL))
    # Guard: blockDim.x == TSZ_ROWS must be <= 1024 and multiple of 32 for best occupancy
    if (( ROW > 1024 )); then
      echo "Skipping S=$S COL=$COL (ROWS=$ROW > 1024)"
      continue
    fi
    if (( ROW % 32 != 0 )); then
      echo "Skipping S=$S COL=$COL (ROWS=$ROW not multiple of 32)"
      continue
    fi
    ID="S${S}_C${COL}_R${ROW}"
    BIN_PATH="${BIN_DIR}/test_gpt2_${ID}"
    echo "Building ${ID} -> ${BIN_PATH}"
    make clean
    # Build test_gpt2 with tile overrides
    make test_gpt2 TSZ_STRIPS="$S" TSZ_COLS="$COL" TSZ_ROWS="$ROW" -j
    # Save a uniquely named copy
    cp -f test_gpt2 "$BIN_PATH"
    BUILT_IDS+=("$ID")
  done
done

if (( ${#BUILT_IDS[@]} == 0 )); then
  echo "No valid configurations built. Adjust S_LIST/C_LIST."
  exit 1
fi

# ---------------- Submit all jobs ----------------
echo "Submitting ${#BUILT_IDS[@]} jobs..."
for ID in "${BUILT_IDS[@]}"; do
  BIN_PATH="${BIN_DIR}/test_gpt2_${ID}"
  OUT_PATH="${LOG_DIR}/${ID}_%j.out"
  ERR_PATH="${LOG_DIR}/${ID}_%j.err"
  # Submit a job with per-ID naming; run the prebuilt binary
  sbatch --job-name="${ID}" \
         --output="${OUT_PATH}" \
         --error="${ERR_PATH}" \
         --partition="${PARTITION}" \
         --mem="${MEM}" \
         --nodes="${NODES}" \
         --ntasks-per-node="${NTASKS_PER_NODE}" \
         --cpus-per-task="${CPUS_PER_TASK}" \
         --constraint="${CONSTRAINT}" \
         --gpus-per-node="${GPUS_PER_NODE}" \
         --gpu-bind="${GPU_BIND}" \
         --account="${ACCOUNT}" \
         -t "${TIME}" <<EOF
#!/bin/bash
module reset
module load ${CUDA_MODULE}
echo "Starting job \${SLURM_JOB_ID} for ${ID} on \$(hostname)"
# Run Nsight Systems with unique output per ID/job
srun nsys profile --stats=true ${BIN_PATH} > ${LOG_DIR}/${ID}_\${SLURM_JOB_ID}_nsys.out
# Run Nsight Compute with unique output per ID/job; .ncu-rep will be named by -o
ncu --set full -f -o ${LOG_DIR}/analysis_${ID}_\${SLURM_JOB_ID} ${BIN_PATH} > ${LOG_DIR}/${ID}_\${SLURM_JOB_ID}_ncu.out
EOF
done

echo "All jobs submitted. Logs will appear in ${LOG_DIR}/<ID>_<JOBID>.out(.err)."


