#!/bin/bash
# ============================================================================
# branch5 single UV run (1 GPU, batch 8). Text<->image fusion on T3.
#   Usage:  run_branch5.sh <SEED> <GPU> [FUSE=xgate] [GEOM=1] [VARIANT=T3]
#     FUSE  : none (=branch4 baseline) | mean | xgate (image-conditioned gate)
#     GEOM  : 1 to add geometry-aspect matching, 0 to skip
#   Env: EPOCHS (20), WANDB_RUN_GROUP (LAIN_3branch_5), WANDB_MODE
#   wandb: project=LAIN, group=$WANDB_RUN_GROUP, run name = output-dir.
# ============================================================================
set -u
cd /home/ht/masterdegree/LAIN_3branch_5
source /home/ht/miniconda3/etc/profile.d/conda.sh
conda activate lain

SEED=${1:?seed}
GPU=${2:?gpu id}
FUSE=${3:-xgate}
GEOM=${4:-1}
VARIANT=${5:-T3}
EPOCHS=${EPOCHS:-20}

export WANDB__SERVICE_WAIT=300
export WANDB_PROJECT=LAIN
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-LAIN_3branch_5}

GEOM_FLAG=""; TAG="${VARIANT}_${FUSE}"
[ "${GEOM}" = "1" ] && { GEOM_FLAG="--geom"; TAG="${TAG}_geom"; }

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000
OUT=checkpoints/UV_${TAG}_seed${SEED}

CUDA_VISIBLE_DEVICES=${GPU} \
torchrun --rdzv_id ${id} --rdzv_backend=c10d --nproc_per_node=1 --rdzv_endpoint=127.0.0.1:${port} \
         main.py --pretrained checkpoints/pretrained_detr/detr-r50-hicodet.pth \
                 --clip_dir_vit checkpoints/pretrained_clip/ViT-B-16.pt \
                 --output-dir ${OUT} \
                 --dataset hicodet --zs --zs_type unseen_verb --num_classes 117 --num-workers 4 \
                 --epochs ${EPOCHS} --use_hotoken --use_prompt --use_exp --N_CTX 36 \
                 --use_insadapter --adapt_dim 32 --use_prior --adapter_alpha 1. \
                 --text_variant ${VARIANT} --text_assets_dir ./data/text_assets --branch_combine mean \
                 --fuse ${FUSE} ${GEOM_FLAG} \
                 --seed ${SEED} --print-interval 100
