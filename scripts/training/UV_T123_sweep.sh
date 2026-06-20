#!/bin/bash
# ============================================================================
# UV zero-shot text-richness sweep: T1/T2/T3 x seeds {0,42,66} = 9 runs.
#   ORIGINAL condition: 1 GPU per run, batch 8 (no DDP).
#   One variant per GPU lane, 3 seeds run sequentially in each lane:
#       GPU 0 lane: T1 (baseline)         seeds 0 -> 42 -> 66
#       GPU 1 lane: T2 (all-appended)     seeds 0 -> 42 -> 66
#       GPU 3 lane: T3 (differentiated+gate) seeds 0 -> 42 -> 66
#   (GPU 2 is left for the existing baseline sweep / other use.)
#   wandb: project=LAIN, group="LAIN_3branch_4", run name = output-dir.
#   Launch detached:  nohup bash scripts/training/UV_T123_sweep.sh &
# ============================================================================
set -u
cd /home/ht/masterdegree/LAIN_3branch_4

SEEDS=(0 42 66)
# lane: "<gpu> <variant>"
LANES=("0 T1" "1 T2" "3 T3")

DATE_TAG=$(date +%Y%m%d)
LOG_DIR=logs/UV_T123_sweep_${DATE_TAG}
mkdir -p "${LOG_DIR}"
export WANDB_RUN_GROUP="LAIN_3branch_4"

run_lane () {
  local gpu=$1 variant=$2
  for s in "${SEEDS[@]}"; do
    local log=${LOG_DIR}/${variant}_seed${s}_gpu${gpu}.log
    echo "[$(date +%F\ %H:%M:%S)] START ${variant} seed=${s} gpu=${gpu}"
    bash scripts/training/run_one.sh "${variant}" "${s}" "${gpu}" > "${log}" 2>&1
    echo "[$(date +%F\ %H:%M:%S)] DONE  ${variant} seed=${s} gpu=${gpu} (exit $?)"
  done
  echo "[$(date +%F\ %H:%M:%S)] LANE ${variant} gpu=${gpu} FINISHED"
}

PIDS=()
for lane in "${LANES[@]}"; do
  set -- $lane
  run_lane "$1" "$2" &
  PIDS+=($!)
done
wait "${PIDS[@]}"
echo "[$(date +%F\ %H:%M:%S)] ALL 9 T123 RUNS FINISHED"
