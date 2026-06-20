#!/bin/bash
# ============================================================================
# Single UV zero-shot run (1 GPU, batch 8 = original/paper condition).
#   Usage:  run_one.sh <VARIANT:T1|T2|T3> <SEED> <GPU> [OUTDIR_SUFFIX]
#   Env overrides: EPOCHS (default 20), WANDB_RUN_GROUP (default LAIN_3branch_4),
#                  BRANCH_COMBINE (default gate, T3 only), WANDB_MODE.
#   wandb: project=LAIN, group=$WANDB_RUN_GROUP, run name = output-dir.
# ============================================================================
set -u
cd /home/ht/masterdegree/LAIN_3branch_4
source /home/ht/miniconda3/etc/profile.d/conda.sh
conda activate lain

VARIANT=${1:?variant T1|T2|T3}
SEED=${2:?seed}
GPU=${3:?gpu id}
SUF=${4:-}
EPOCHS=${EPOCHS:-20}
BRANCH_COMBINE=${BRANCH_COMBINE:-mean}   # mean (param-free, LAIN-clean) | gate (learnable, ablation)
TEXT_ENCODE=${TEXT_ENCODE:-step}   # step (re-encode, LAIN faithful) | once (frozen + gate only)

export WANDB__SERVICE_WAIT=300
export WANDB_PROJECT=LAIN
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-LAIN_3branch_4}

let port=$RANDOM%5000+5000
let id=$RANDOM%5000+5000
OUT=checkpoints/UV_${VARIANT}_seed${SEED}${SUF}

CUDA_VISIBLE_DEVICES=${GPU} \
torchrun --rdzv_id ${id} --rdzv_backend=c10d --nproc_per_node=1 --rdzv_endpoint=127.0.0.1:${port} \
         main.py --pretrained checkpoints/pretrained_detr/detr-r50-hicodet.pth \
                 --clip_dir_vit checkpoints/pretrained_clip/ViT-B-16.pt \
                 --output-dir ${OUT} \
                 --dataset hicodet --zs --zs_type unseen_verb --num_classes 117 --num-workers 4 \
                 --epochs ${EPOCHS} --use_hotoken --use_prompt --use_exp --N_CTX 36 \
                 --use_insadapter --adapt_dim 32 --use_prior --adapter_alpha 1. \
                 --text_variant ${VARIANT} --text_assets_dir ./data/text_assets \
                 --branch_combine ${BRANCH_COMBINE} --text_encode ${TEXT_ENCODE} \
                 --seed ${SEED} --print-interval 100
