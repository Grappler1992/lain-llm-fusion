"""
Design check: (A) the T3 per-branch gate is actually a trainable parameter group,
and (B) where the per-iteration compute bottleneck is (component micro-benchmark).

Run:  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/check_design.py
"""
import os, sys, time
import torch
import torch.distributed as dist
import packaging.version  # noqa: F401

os.environ.setdefault('MASTER_ADDR', 'localhost')
os.environ.setdefault('MASTER_PORT', '29591')
dist.init_process_group(backend='nccl', rank=0, world_size=1)

# ---- build args exactly like run_one.sh (T3) ----
sys.argv = [
    "check", "--pretrained", "checkpoints/pretrained_detr/detr-r50-hicodet.pth",
    "--clip_dir_vit", "checkpoints/pretrained_clip/ViT-B-16.pt",
    "--output-dir", "checkpoints/_check", "--dataset", "hicodet", "--zs",
    "--zs_type", "unseen_verb", "--num_classes", "117", "--num-workers", "2",
    "--epochs", "20", "--use_hotoken", "--use_prompt", "--use_exp", "--N_CTX", "36",
    "--use_insadapter", "--adapt_dim", "32", "--use_prior", "--adapter_alpha", "1.",
    "--text_variant", "T3", "--text_assets_dir", "./data/text_assets",
    "--branch_combine", "gate", "--seed", "66",
]
from utils.args import get_args
from datasets import DataFactory
from models.LAIN import build_detector

args = get_args()
args.world_size = 1
args.clip_model_name = args.clip_dir_vit.split('/')[-1].split('.')[0]
if args.clip_model_name == 'ViT-B-16':
    args.clip_model_name = 'ViT-B/16'

trainset = DataFactory(name=args.dataset, partition=args.partitions[0], data_root=args.data_root,
                       clip_model_name=args.clip_model_name, zero_shot=args.zs, zs_type=args.zs_type,
                       num_classes=args.num_classes, args=args)
args.human_idx = 0
o2v = trainset.dataset.object_n_verb_to_interaction
o2t = trainset.dataset.object_class_to_target_class
lain = build_detector(args, o2t, object_n_verb_to_interaction=o2v, clip_model_path=args.clip_dir_vit)
lain = lain.cuda()

# ---- (A) replicate main.py trainable filter and check the gate ----
for p in lain.detector.parameters():
    p.requires_grad = False
for n, p in lain.clip_head.named_parameters():
    if n.startswith('visual.positional_embedding') or n.startswith('visual.ln_post') or n.startswith('visual.proj'):
        p.requires_grad = True
    elif 'adaptermlp' in n or "prompt_learner" in n:
        p.requires_grad = True
    elif 'visual_prompt' in n:
        p.requires_grad = True
    else:
        p.requires_grad = False
group2 = [n for n, p in lain.named_parameters() if p.requires_grad and 'clip_head' not in n]
gate_params = [n for n, p in lain.named_parameters() if 'aspect_gate' in n and p.requires_grad]
n_gate = sum(p.numel() for n, p in lain.named_parameters() if 'aspect_gate' in n and p.requires_grad)
print("=" * 64)
print("(A) GATE TRAINABILITY")
print(f"  has aspect_gate module : {hasattr(lain, 'aspect_gate')}")
print(f"  trainable gate tensors : {gate_params}")
print(f"  gate trainable params  : {n_gate:,}")
print(f"  gate in optimizer group-2 (lr_head): {all(g in group2 for g in gate_params)}")
assert hasattr(lain, 'aspect_gate') and n_gate > 0 and all(g in group2 for g in gate_params)

# ---- (B) component micro-benchmark (text encode 117 vs 351, image encoder) ----
print("=" * 64)
print("(B) BOTTLENECK MICRO-BENCHMARK (50 iters, ViT-B/16 @336)")
ch = lain.clip_head
def bench(fn, k=50, warmup=5):
    for _ in range(warmup): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.time() - t0) / k * 1000  # ms

# text encode: 117 (T1/T2) vs 351 (T3)
prompts = ch.prompt_learner()                      # [351, ...]
tok = ch.tokenized_prompts
def text351(): ch.text_encoder(prompts, tok)
t351 = bench(text351)
# emulate 117 by slicing first third
def text117(): ch.text_encoder(prompts[:117], tok[:117])
t117 = bench(text117)
# image encoder cost (CLIP ViT) on one 336x image with a few HO tokens
img = torch.randn(1, 3, 336, 336).cuda()
ho = torch.randn(6, 512).cuda()
def imgenc():
    with torch.no_grad():
        ch.image_encoder(img, None, ho)
try:
    timg = bench(imgenc, k=20)
    img_ok = True
except Exception as e:
    timg = float('nan'); img_ok = False; print("   (image_encoder microbench skipped:", str(e)[:80], ")")
print(f"  text_encoder(117 prompts, T1/T2) : {t117:6.1f} ms / forward")
print(f"  text_encoder(351 prompts, T3)    : {t351:6.1f} ms / forward   (~3x of 117)")
if img_ok:
    print(f"  image_encoder(1 img @336 + HO)   : {timg:6.1f} ms / forward")
    print(f"  -> per training iter has batch=8 images but text encoded ONCE:")
    print(f"     text adds ~{t351-t117:.1f}ms (T3 vs T1); image ~{timg:.1f}ms x8 = ~{timg*8:.0f}ms dominates")
print("=" * 64)
print("DESIGN CHECK PASSED")
