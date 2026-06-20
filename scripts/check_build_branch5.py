"""CPU build check: branch5 T3 + fuse=xgate + geom builds and the new modules
(img_gate, geom_enc, geom_scale) are created and trainable (optimizer group-2).
No GPU needed. Run: PYTHONPATH=. python scripts/check_build_branch5.py
"""
import os, sys
import torch
import torch.distributed as dist
import packaging.version  # noqa

os.environ.setdefault('MASTER_ADDR', 'localhost')
os.environ.setdefault('MASTER_PORT', '29593')
dist.init_process_group(backend='gloo', rank=0, world_size=1)

sys.argv = [
    "chk", "--pretrained", "checkpoints/pretrained_detr/detr-r50-hicodet.pth",
    "--clip_dir_vit", "checkpoints/pretrained_clip/ViT-B-16.pt",
    "--output-dir", "checkpoints/_chk5", "--dataset", "hicodet", "--zs",
    "--zs_type", "unseen_verb", "--num_classes", "117", "--num-workers", "2",
    "--epochs", "20", "--use_hotoken", "--use_prompt", "--use_exp", "--N_CTX", "36",
    "--use_insadapter", "--adapt_dim", "32", "--use_prior", "--adapter_alpha", "1.",
    "--text_variant", "T3", "--text_assets_dir", "./data/text_assets",
    "--fuse", "xgate", "--geom", "--region", "--seed", "66",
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

# replicate main.py trainable filter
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

print("=" * 60)
print(f"fuse mode            : {lain.fuse}")
print(f"region (module 3)    : {getattr(lain, 'region', False)}")
print(f"img_gate present     : {hasattr(lain, 'img_gate')}")
print(f"geom_enc present     : {hasattr(lain, 'geom_enc')}")
print(f"geom_scale present   : {hasattr(lain, 'geom_scale')}")
for tag in ['img_gate', 'geom_enc', 'geom_scale', 'pose_head']:
    names = [n for n, p in lain.named_parameters() if tag in n and p.requires_grad]
    n_par = sum(p.numel() for n, p in lain.named_parameters() if tag in n and p.requires_grad)
    in_g2 = all(n in group2 for n in names)
    print(f"  {tag:11s} trainable params={n_par:>8,}  in optimizer group-2={in_g2}  ({len(names)} tensors)")
    assert n_par > 0 and in_g2
assert lain.fuse == 'xgate' and hasattr(lain, 'img_gate') and hasattr(lain, 'geom_enc')
print("=" * 60)
print("BRANCH5 BUILD CHECK PASSED (modules created + trainable)")
