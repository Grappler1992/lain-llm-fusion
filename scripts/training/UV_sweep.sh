#!/bin/bash
# =====================================================================
# UV (unseen_verb) zero-shot HOI 학습 - seed sweep
#   - seeds : 0, 42, 66 을 순차 학습 (1장 GPU 라 동시 실행 불가)
#   - GPU   : 2번 1장
#   - conda : lain 환경 자동 활성화
#   - 실행 시 nohup 으로 백그라운드 detach (터미널 닫아도 계속 실행)
#
# 사용법:
#   bash scripts/training/UV_sweep.sh          # 백그라운드로 시작
#   tail -f logs/UV_sweep_<시각>.log           # 진행 상황 확인
# =====================================================================

# --- repo 루트로 이동 (스크립트 위치 기준, 어디서 실행해도 동작) ---
cd "$(dirname "$(readlink -f "$0")")/../.." || exit 1

SEEDS=(0 42 66)
GPU=2
LOGDIR=logs
mkdir -p "$LOGDIR"

# =====================================================================
# 1) 런처 단계: 자기 자신을 nohup 으로 재실행한 뒤 즉시 종료
# =====================================================================
if [ "$1" != "--run" ]; then
    STAMP=$(date +%Y%m%d_%H%M%S)
    MASTER_LOG="$LOGDIR/UV_sweep_${STAMP}.log"
    nohup bash "$0" --run > "$MASTER_LOG" 2>&1 &
    echo "[UV sweep] 백그라운드 시작.  PID=$!"
    echo "[UV sweep] seeds = ${SEEDS[*]}   GPU = $GPU"
    echo "[UV sweep] 로그 : $MASTER_LOG"
    echo "[UV sweep] 모니터링 : tail -f $MASTER_LOG"
    echo "[UV sweep] 중단    : kill $!"
    exit 0
fi

# =====================================================================
# 2) 워커 단계 (detach 된 백그라운드에서 실행됨)
# =====================================================================
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lain

echo "[UV sweep] 시작 : $(date)"
echo "[UV sweep] env  : $(which python)"
echo "[UV sweep] seeds: ${SEEDS[*]}   GPU: $GPU"

for seed in "${SEEDS[@]}"; do
    let port=$RANDOM%5000+5000
    let id=$RANDOM%5000+5000
    OUTDIR=checkpoints/UV_seed${seed}

    echo "=============================================================="
    echo "[UV sweep] seed=$seed  ->  $OUTDIR   시작 $(date)"
    echo "=============================================================="

    CUDA_VISIBLE_DEVICES=$GPU \
    WANDB__SERVICE_WAIT=300 \
    torchrun --rdzv_id $id --rdzv_backend=c10d --nproc_per_node=1 --rdzv_endpoint=127.0.0.1:$port \
             main.py \
             --pretrained checkpoints/pretrained_detr/detr-r50-hicodet.pth \
             --clip_dir_vit checkpoints/pretrained_clip/ViT-B-16.pt \
             --output-dir $OUTDIR \
             --dataset hicodet --zs --zs_type unseen_verb --num_classes 117 --num-workers 4 \
             --epochs 20 --use_hotoken --use_prompt --use_exp --N_CTX 36 \
             --use_insadapter --adapt_dim 32 --use_prior --adapter_alpha 1. \
             --seed $seed \
             --print-interval 100

    echo "[UV sweep] seed=$seed  완료 $(date)"
done

echo "[UV sweep] 전체 완료 : $(date)"
