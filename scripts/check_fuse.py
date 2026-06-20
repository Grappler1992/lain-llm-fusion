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
# valid xyxy boxes in ~640x480 px (DETR PostProcess format: x2>x1, y2>y1)
x1 = torch.rand(nb) * 400; y1 = torch.rand(nb) * 300
boxes = torch.stack([x1, y1, x1 + torch.rand(nb) * 200 + 10, y1 + torch.rand(nb) * 150 + 10], -1)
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

# degenerate boxes (zero-area, point, identical h==o, full-image) -> stays finite
deg = torch.tensor([[0., 0., 0., 0.], [10, 10, 10, 10], [5, 5, 8, 8],
                    [100, 100, 200, 200], [100, 100, 200, 200], [0, 0, 640, 480]])
d = make('xgate', True)
outd = LAIN._fuse_logits(d, gf, tf, deg, x_keep, y_keep)
fin = torch.isfinite(outd).all().item()
print(f"degenerate boxes (zero-area/identical/full): finite={fin}")
assert fin

# geometry features are scale-invariant: 2x-scaled boxes give identical geom output
import copy
d2 = make('mean', True)
torch.manual_seed(0); [p.data.normal_() for p in d2.geom_enc.parameters()]
b1 = boxes.clone(); b2 = boxes.clone() * 2.0          # same layout, double resolution
f1 = d2._geom_feature(b1, x_keep, y_keep)
f2 = d2._geom_feature(b2, x_keep, y_keep)
inv = torch.allclose(f1, f2, atol=1e-4)
print(f"geometry scale-invariant (boxes x2 -> same feature): {inv}")
assert inv

# region mode (module 3, expert design): pose=human+object RoI, contact=intersection
# RoI hard-gated, spatial=box geometry.
gh = gw = 14
lf = torch.randn(1, D, gh, gw)
img_hw = (480, 640)

def make_region(fuse='mean'):
    d = SimpleNamespace(clip_head=SimpleNamespace(n_aspect=A), fuse=fuse, region=True,
                        logit_scale_text=nn.Parameter(torch.zeros(())))
    d.pose_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, D))
    d.geom_enc = nn.Sequential(nn.Linear(11, 128), nn.GELU(), nn.Linear(128, D))
    d._region_rois = LAIN._region_rois.__get__(d)
    d._geom_feature = LAIN._geom_feature.__get__(d)
    if fuse == 'xgate':
        d.img_gate = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, A))
    return d

dr = make_region('mean')
outr = LAIN._fuse_logits(dr, gf, tf, boxes, x_keep, y_keep, local_feat=lf, img_hw=img_hw)
print(f"region mode: shape={tuple(outr.shape)} finite={torch.isfinite(outr).all().item()}")
assert tuple(outr.shape) == (P, C) and torch.isfinite(outr).all()
# region actually uses regions (differs from shared-global mean)
dn = SimpleNamespace(clip_head=SimpleNamespace(n_aspect=A), fuse='mean', region=False,
                     logit_scale_text=nn.Parameter(torch.zeros(())))
outn = LAIN._fuse_logits(dn, gf, tf, boxes, x_keep, y_keep)
assert not torch.allclose(outr, outn, atol=1e-4)
print("region != shared-global path: True")
# contact HARD GATE: non-overlapping pair -> intersection RoI is exactly 0
nonov = torch.tensor([[10., 10, 50, 50], [300, 300, 350, 350]])
hroi, oroi, croi = dr._region_rois(lf, nonov, torch.tensor([0]), torch.tensor([1]), img_hw)
print(f"contact hard-gate (no overlap -> 0 feature): {torch.allclose(croi, torch.zeros_like(croi))}")
assert torch.allclose(croi, torch.zeros_like(croi))
outd2 = LAIN._fuse_logits(dr, gf[:, :1], tf, nonov, torch.tensor([0]), torch.tensor([1]),
                          local_feat=lf, img_hw=img_hw)
assert torch.isfinite(outd2).all()
# region + xgate
dx = make_region('xgate')
outx = LAIN._fuse_logits(dx, gf, tf, boxes, x_keep, y_keep, local_feat=lf, img_hw=img_hw)
assert tuple(outx.shape) == (P, C) and torch.isfinite(outx).all()
print(f"region + xgate: shape={tuple(outx.shape)} finite=True")
# gradients flow to pose_head + geom_enc (region's learnable parts)
dg = make_region('mean')
LAIN._fuse_logits(dg, gf, tf, boxes, x_keep, y_keep, local_feat=lf, img_hw=img_hw).sum().backward()
gp = dg.pose_head[0].weight.grad is not None
gge = dg.geom_enc[0].weight.grad is not None
print(f"region grads: pose_head={gp} geom_enc={gge}")
assert gp and gge

print("ALL FUSE UNIT CHECKS PASSED")
