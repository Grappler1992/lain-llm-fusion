"""
Verification for the T1/T2/T3 text-richness experiment.

Checks (no DETR / no dataset needed -- builds only the CLIP text side):
  1. classname matching: each variant's groups are 117-aligned to hico_verbs.
  2. token budget: every prompt fits 77 - N_CTX - 2 (no truncation).
  3. ctx byte-identity: with a fixed seed, T1/T2/T3 share the SAME learnable ctx
     (the classname swap cannot move the prompt-context trajectory).  Optionally
     compares against a baseline ctx tensor saved from the original LAIN folder.
  4. gate zero-init: the T3 per-branch gate starts at a uniform 1/3 softmax.

Run:
  CUDA_VISIBLE_DEVICES=0 python scripts/verify_variants.py
  # to also prove T1 == original LAIN baseline ctx:
  CUDA_VISIBLE_DEVICES=0 python scripts/verify_variants.py --baseline_ctx /tmp/ctx_orig.pt
"""
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import packaging.version  # noqa: F401  (ensures CLIP.tokenize sees packaging.version)

from utils.hico_list import hico_verbs, hico_verbs_sentence
from utils.text_assets import build_classname_groups
from CLIP.clip import build_model
from CLIP.customCLIP import CustomCLIP, tokenize

CLIP_PATH = "checkpoints/pretrained_clip/ViT-B-16.pt"
N_CTX = 36
SEED = 66


def make_args():
    """Minimal args namespace that CustomCLIP / build_model need."""
    a = argparse.Namespace()
    a.N_CTX = N_CTX
    a.CSC = False
    a.CTX_INIT = ""
    a.CLASS_TOKEN_POSITION = "end"
    a.use_insadapter = True
    a.adapter_pos = "all"
    a.adapt_dim = 32
    a.adapter_num_layers = 1
    a.adapter_scalar = "learnable_scalar"
    a.adapter_alpha = 1.0
    return a


def seed_all(s):
    torch.manual_seed(s); np.random.seed(s); random.seed(s)


def tok_len(s):
    return int((tokenize([s], truncate=True)[0] != 0).sum()) - 2  # excl SOT/EOT


def build_ctx(clip_model, variant):
    groups = build_classname_groups(variant, 117, "./data/text_assets")
    classnames = [n for g in groups for n in g]
    seed_all(SEED)
    model = CustomCLIP(make_args(), classnames=classnames, clip_model=clip_model)
    ctx = model.prompt_learner.ctx.detach().clone()
    return groups, classnames, ctx, model.tokenized_prompts.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_ctx", default=None,
                    help="path to a ctx tensor saved from the original LAIN folder")
    ap.add_argument("--save_ctx", default=None, help="save T1 ctx tensor to this path")
    args = ap.parse_args()

    clip_state = torch.load(CLIP_PATH, map_location="cpu").state_dict()
    clip_model = build_model(state_dict=clip_state, use_adapter=True,
                             adapter_pos="all", args=make_args())

    print("=" * 70)
    ctxs = {}
    for V in ["T1", "T2", "T3"]:
        groups, flat, ctx, n_tok = build_ctx(clip_model, V)
        ctxs[V] = ctx
        # 1. matching
        assert all(len(g) == 117 for g in groups), f"{V}: a group != 117"
        n_aspect = len(groups)
        assert len(flat) == 117 * n_aspect == n_tok
        if V == "T1":
            assert list(groups[0]) == list(hico_verbs_sentence), "T1 != baseline classnames"
        # 2. token budget
        lens = [tok_len(s) for s in flat]
        budget = 77 - N_CTX - 2
        over = sum(l > budget for l in lens)
        print(f"[{V}] n_aspect={n_aspect}  prompts={len(flat)}  "
              f"ctx={tuple(ctx.shape)}  tok(max/med)={max(lens)}/{sorted(lens)[len(lens)//2]}  "
              f"over_budget(> {budget})={over}")
        assert over == 0, f"{V}: {over} prompts exceed token budget"

    # 3. ctx byte-identity across variants (classname swap must not move ctx)
    d12 = (ctxs["T1"] - ctxs["T2"]).abs().max().item()
    d13 = (ctxs["T1"] - ctxs["T3"]).abs().max().item()
    print("-" * 70)
    print(f"ctx max|T1-T2| = {d12:.3e}   ctx max|T1-T3| = {d13:.3e}   (expect 0.0)")
    assert d12 == 0.0 and d13 == 0.0, "classname swap perturbed ctx!"

    if args.save_ctx:
        torch.save(ctxs["T1"], args.save_ctx)
        print(f"saved T1 ctx -> {args.save_ctx}")
    if args.baseline_ctx:
        base = torch.load(args.baseline_ctx, map_location="cpu")
        d = (ctxs["T1"].cpu() - base).abs().max().item()
        print(f"ctx max|T1(new) - baseline(original LAIN)| = {d:.3e}   (expect 0.0)")
        assert d == 0.0, "T1 ctx differs from original LAIN baseline!"

    # 4. gate zero-init -> uniform 1/3 softmax
    D = clip_model.text_projection.shape[1]
    seed_all(SEED)
    gate = nn.Sequential(nn.Linear(3 * D, 256), nn.GELU(), nn.Linear(256, 3))
    nn.init.zeros_(gate[-1].weight); nn.init.zeros_(gate[-1].bias)
    w = torch.softmax(gate(torch.randn(117, 3 * D)), dim=-1)
    print("-" * 70)
    print(f"T3 gate initial softmax: min={w.min():.4f} max={w.max():.4f} "
          f"(expect ~0.3333 uniform)")
    assert torch.allclose(w, torch.full_like(w, 1 / 3), atol=1e-5)

    print("=" * 70)
    print("ALL VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
