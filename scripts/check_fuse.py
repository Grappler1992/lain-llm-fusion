"""CPU unit-test for branch5 fusion math (_fuse_logits / _geom_feature).

Verifies shapes + finiteness of every fuse config without a GPU or the full
model. Run: PYTHONPATH=. python scripts/check_fuse.py
"""
import torch
import torch.nn as nn
from types import SimpleNamespace
from models.LAIN import LAIN

D, C, A = 512, 117, 3
P = 4                       # pairs
nb = 6                      # boxes in image


def make(fuse, geom):
    d = SimpleNamespace()
    d.clip_head = SimpleNamespace(n_aspect=A)
    d.fuse = fuse
    d.logit_scale_text = nn.Parameter(torch.zeros(()))         # exp()=1
    if fuse == 'xgate':
        d.img_gate = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, A))
        nn.init.zeros_(d.img_gate[-1].weight); nn.init.zeros_(d.img_gate[-1].bias)
    if geom:
        d.geom_enc = nn.Sequential(nn.Linear(11, 128), nn.GELU(), nn.Linear(128, D))
        d.geom_scale = nn.Parameter(torch.zeros(1))
        d._geom_feature = LAIN._geom_feature.__get__(d)   # bind real method
    return d


gf = torch.randn(1, P, D); gf = gf / gf.norm(dim=-1, keepdim=True)
tf = torch.randn(A * C, D); tf = tf / tf.norm(dim=-1, keepdim=True)
boxes = torch.rand(nb, 4)                                       # cxcywh in [0,1]
x_keep = torch.tensor([0, 0, 1, 1])                            # P humans
y_keep = torch.tensor([2, 3, 4, 5])                            # P objects

for fuse in ['mean', 'xgate']:
    for geom in [False, True]:
        d = make(fuse, geom)
        out = LAIN._fuse_logits(d, gf, tf, boxes, x_keep, y_keep)
        ok = (tuple(out.shape) == (P, C)) and torch.isfinite(out).all().item()
        # xgate zero-init -> equals mean ensemble at init
        if fuse == 'xgate' and not geom:
            mean_out = LAIN._fuse_logits(make('mean', False), gf, tf, boxes, x_keep, y_keep)
            same = torch.allclose(out, mean_out, atol=1e-5)
            print(f"fuse={fuse} geom={geom}: shape={tuple(out.shape)} finite=ok "
                  f"xgate@init==mean: {same}")
            assert same
        else:
            print(f"fuse={fuse} geom={geom}: shape={tuple(out.shape)} finite={ok}")
        assert ok

# A==1 fallback (T1/T2): standard matmul path
d1 = SimpleNamespace(clip_head=SimpleNamespace(n_aspect=1), fuse='xgate',
                     logit_scale_text=nn.Parameter(torch.zeros(())))
out1 = LAIN._fuse_logits(d1, gf, tf[:C], boxes, x_keep, y_keep)
assert tuple(out1.shape) == (P, C)
print(f"A=1 fallback: shape={tuple(out1.shape)} OK")

# gradient flows into img_gate + geom_scale
d = make('xgate', True)
out = LAIN._fuse_logits(d, gf, tf, boxes, x_keep, y_keep)
out.sum().backward()
g_img = d.img_gate[0].weight.grad is not None
g_geo = d.geom_scale.grad is not None and d.geom_enc[0].weight.grad is not None
print(f"grad img_gate={g_img}  grad geom={g_geo}")
assert g_img and g_geo
print("ALL FUSE UNIT CHECKS PASSED")
