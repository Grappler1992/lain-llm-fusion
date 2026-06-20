# LAIN + LLM-Description / Text–Image Fusion (branch4 & branch5)

Research extension of **LAIN** (Locality-Aware Zero-Shot Human–Object Interaction
Detection, CVPR 2025) for the UV (unseen-verb) zero-shot setting on HICO-DET.

> Built on the official LAIN code: https://github.com/OreoChocolate/LAIN
> The original training mechanism is kept intact; our changes are guarded additions.
> Original LAIN README preserved as [README_LAIN_original.md](README_LAIN_original.md).

---

## What this adds

Two stages of study, both on the verb-level (117) UV zero-shot setting:

### branch4 — LLM-description text variants (text only)
Keeps LAIN's mechanism **identical** and changes only the classname text:
- **T1** — original LAIN sentence (baseline, byte-identical trajectory).
- **T2** — pose/contact/spatial descriptions appended into **one** sentence.
- **T3** — the 3 descriptions **differentiated** (encoded separately, mean-pooled).

Param-free (no gate) so any gain is attributable purely to the text. Comparison:
`T1→T2` (does the description help) and `T2→T3` (does differentiation help).
See [DESIGN_T123.md](DESIGN_T123.md) and [T123_DECISIONS.md](T123_DECISIONS.md).

### branch5 — Text↔Image fusion (architecture)
Carries the 3 differentiated aspects to the **matching step** and fuses them with
the per-pair visual / geometric signal:
- `--region` — **aspect-specific visual sources** (the core idea): each aspect
  matches a different, semantically-aligned source — pose ← human+object RoI
  (object-aware pose head), contact ← intersection RoI with a **hard gate**
  (zero when boxes don't overlap), spatial ← box-geometry vector.
- `--fuse xgate` — **image-conditioned gate**: the HO-pair visual feature decides
  the weight of each aspect (cross-branch communication).
- `--geom` — encode human/object/union **box geometry** and match it to the
  contact & spatial aspects.
- `--fuse mean` — param-free 3-aspect logit ensemble (≈ branch4 baseline).

All changes happen **only at the matching step** — DETR, the CLIP image encoder,
HO tokens, and the loss are untouched (`--fuse none` == branch4).
See [DESIGN_BRANCH5.md](DESIGN_BRANCH5.md).

---

## Repo layout (key files)

```
models/LAIN.py            # text variant + branch5 fusion (all guarded additions)
utils/text_assets.py      # T1/T2/T3 classname builder
data/text_assets/         # LLM (Opus) pose/contact/spatial descriptions (117 verbs)
utils/args.py             # --text_variant / --branch_combine / --fuse / --geom
scripts/training/         # run_branch5.sh, run_one.sh, sweep scripts
scripts/verify_variants.py, scripts/check_fuse.py, scripts/check_build_branch5.py
DESIGN_T123.md, T123_DECISIONS.md, DESIGN_BRANCH5.md
```

Not in the repo (download separately, see below): pretrained weights,
HICO-DET images.

---

## Setup

Environment (from the original LAIN):
```bash
conda create -n lain python=3.8.18
conda activate lain
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install matplotlib tqdm scipy regex ftfy wandb gdown
cd pocket && pip install -e . && cd ..
```

Data & weights (not committed — `.gitignore`d):
- HICO-DET images → `hicodet/hico_20160224_det/` (see original LAIN `scripts/download.sh`).
- Pretrained DETR / CLIP → `checkpoints/pretrained_detr/`, `checkpoints/pretrained_clip/`
  (LAIN Model Zoo link in the original repo).

---

## Usage

```bash
conda activate lain

# branch4 text variants (1 GPU per run): run_one.sh <T1|T2|T3> <seed> <gpu>
bash scripts/training/run_one.sh T3 66 0

# branch5 fusion: run_branch5.sh <seed> <gpu> [FUSE] [GEOM] [REGION]
bash scripts/training/run_branch5.sh 66 0 none  0 0   # = branch4 baseline
bash scripts/training/run_branch5.sh 66 0 mean  0 1   # aspect-specific regions (core)
bash scripts/training/run_branch5.sh 66 0 xgate 1 1   # regions + gate + geometry
```

Quick checks (no GPU needed):
```bash
PYTHONPATH=. python scripts/check_fuse.py            # fusion math unit test
PYTHONPATH=. python scripts/check_build_branch5.py   # build + trainable modules
```

Logged to Weights & Biases (`WANDB_MODE=disabled` to turn off).

---

## Notes on attribution & comparison

- This repo is a derivative of **OreoChocolate/LAIN** (CVPR 2025); see `LICENSE`.
- branch4 is a **text-only** study (clean attribution to the LLM descriptions).
- branch5 is an **architecture** study; its baseline is branch4 (T3-mean), not the
  original LAIN, because it adds trainable fusion parameters.
- All results should be reported as seed mean±std (the UV unseen metric is high
  variance, ±1–2 mAP run-to-run).
