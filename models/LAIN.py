"""
Unary-pairwise transformer for human-object interaction detection

Fred Zhang <frederic.zhang@anu.edu.au>

The Australian National University
Australian Centre for Robotic Vision
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch import Tensor
from typing import Optional, List
from torchvision.ops.boxes import batched_nms, box_iou
from torchvision.ops import roi_align

import numpy as np
import wandb

from utils.hico_list import hico_verbs_sentence
from utils.vcoco_list import vcoco_verbs_sentence
from utils.hico_utils import reserve_indices
from utils.postprocessor import PostProcess
from utils.ops import binary_focal_loss_with_logits
from utils import hico_text_label

from CLIP.clip import build_model
from CLIP.customCLIP import CustomCLIP, tokenize

sys.path.insert(0, 'detr')
from detr.models.backbone import build_backbone
from detr.models.transformer import build_transformer
from detr.models.detr import DETR
from detr.util import box_ops
from detr.util.misc import nested_tensor_from_tensor_list
sys.path.pop(0)

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class LAIN(nn.Module):
    def __init__(self,
        args,
        detector: nn.Module,
        postprocessor: nn.Module,
        model: nn.Module,
        object_embedding: torch.tensor,
        human_idx: int, num_classes: int,
        alpha: float = 0.5, gamma: float = 2.0,
        box_score_thresh: float = 0.2, fg_iou_thresh: float = 0.5,
        min_instances: int = 3, max_instances: int = 15,
        object_class_to_target_class: List[list] = None,
        object_n_verb_to_interaction: List[list] = None,

    ) -> None:
        super().__init__()
        self.detector = detector
        self.postprocessor = postprocessor
        self.clip_head = model

        self.register_buffer("object_embedding",object_embedding)

        self.visual_output_dim = model.image_encoder.output_dim
        self.object_n_verb_to_interaction = np.asarray(
                                object_n_verb_to_interaction, dtype=float
                            )

        self.args = args

        self.human_idx = human_idx
        self.num_classes = num_classes

        self.alpha = alpha
        self.gamma = gamma

        self.box_score_thresh = box_score_thresh
        self.fg_iou_thresh = fg_iou_thresh

        self.min_instances = min_instances
        self.max_instances = max_instances
        self.object_class_to_target_class = object_class_to_target_class

        self.num_classes = num_classes

        self.dataset = args.dataset
        self.hyper_lambda = args.hyper_lambda

        self.use_insadapter = args.use_insadapter
        self.tp = None
        self.reserve_indices = reserve_indices


        self.priors_initial_dim = self.visual_output_dim + 5
        self.logit_scale_text = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.priors_downproj = MLP(self.priors_initial_dim, 128, args.adapt_dim, 3) # old 512+5


        self.query_proj = MLP(512, 128, 768, 2)

    def _reset_parameters(self):  ## xxx
        for p in self.context_aware.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.layer_norm.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def compute_prior_scores(self,
        x: Tensor, y: Tensor, scores: Tensor, object_class: Tensor
    ) -> Tensor:  ### √

        prior_h = torch.zeros(len(x), self.num_classes, device=scores.device)
        prior_o = torch.zeros_like(prior_h)

        # Raise the power of object detection scores during inference
        p = 1.0 if self.training else self.hyper_lambda
        s_h = scores[x].pow(p)
        s_o = scores[y].pow(p)

        # Map object class index to target class index
        # Object class index to target class index is a one-to-many mapping
        target_cls_idx = [self.object_class_to_target_class[obj.item()]
            for obj in object_class[y]]
        # Duplicate box pair indices for each target class
        pair_idx = [i for i, tar in enumerate(target_cls_idx) for _ in tar]
        # Flatten mapped target indices
        flat_target_idx = [t for tar in target_cls_idx for t in tar]

        prior_h[pair_idx, flat_target_idx] = s_h[pair_idx]
        prior_o[pair_idx, flat_target_idx] = s_o[pair_idx]

        return torch.stack([prior_h, prior_o])

    def _combine_aspects(self, text_features):
        """Combine n_aspect per-class prompt embeddings -> [num_classes, D].

        T1/T2 use n_aspect=1 -> this is a pure no-op (returns the input tensor
        object), so the baseline trajectory stays byte-identical.

        T3 stacks the flattened [n_aspect * C, D] rows back to [n_aspect, C, D]
        and combines per class either with a learnable softmax gate
        (proportional per-branch weighting; zero-init -> starts at uniform 1/3)
        or a plain mean (ablation).  Re-normalised after combining (CLIP
        ensembling convention).
        """
        g = getattr(self.clip_head, 'n_aspect', 1)
        if g <= 1:
            return text_features
        t = text_features.view(g, -1, text_features.shape[-1])      # [g, C, D]
        gate = getattr(self, 'aspect_gate', None)
        if gate is not None:
            C, D = t.shape[1], t.shape[2]
            feat = t.permute(1, 0, 2).reshape(C, g * D)             # [C, g*D]
            w = torch.softmax(gate(feat), dim=-1)                   # [C, g]
            combined = (w.t().unsqueeze(-1) * t).sum(0)             # [C, D]
        else:
            combined = t.mean(0)                                    # [C, D]
        return combined / combined.norm(dim=-1, keepdim=True)

    def _geom_feature(self, boxes, x_keep, y_keep):
        """Per-pair geometry embedding (module 2).

        boxes are xyxy in ABSOLUTE pixels (DETR PostProcess output). All 11
        features below are SCALE-INVARIANT (human-size-normalised offsets, log
        size/aspect ratios, IoU, overlap fractions) so they do not depend on the
        image resolution. Clamps keep everything finite for degenerate boxes.
        """
        eps = 1e-6
        h = boxes[x_keep]; o = boxes[y_keep]                       # [P,4] xyxy px

        def cwh(b):
            w = (b[:, 2] - b[:, 0]).clamp(min=eps)
            ht = (b[:, 3] - b[:, 1]).clamp(min=eps)
            cx = (b[:, 0] + b[:, 2]) / 2; cy = (b[:, 1] + b[:, 3]) / 2
            return cx, cy, w, ht
        hcx, hcy, hw, hh = cwh(h); ocx, ocy, ow, oh = cwh(o)

        dx = ((ocx - hcx) / hw).clamp(-8, 8)                       # offset in human-size units
        dy = ((ocy - hcy) / hh).clamp(-8, 8)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
        lwr = torch.log(ow / hw).clamp(-4, 4)                      # log size ratios
        lhr = torch.log(oh / hh).clamp(-4, 4)
        har = torch.log(hw / hh).clamp(-4, 4)                      # aspect ratios
        oar = torch.log(ow / oh).clamp(-4, 4)
        ix1 = torch.max(h[:, 0], o[:, 0]); iy1 = torch.max(h[:, 1], o[:, 1])
        ix2 = torch.min(h[:, 2], o[:, 2]); iy2 = torch.min(h[:, 3], o[:, 3])
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        ah = hw * hh; ao = ow * oh
        iou = inter / (ah + ao - inter + eps)
        feat = torch.stack([dx, dy, dist, lwr, lhr, har, oar, iou,
                            inter / (ah + eps), inter / (ao + eps),
                            torch.log(ao / ah).clamp(-4, 4)], -1)  # [P,11] scale-invariant
        return self.geom_enc(feat)                                 # [P, D]

    def _region_rois(self, local_feat, boxes, x_keep, y_keep, img_hw):
        """RoI-align human / object / intersection regions from the patch map.

        local_feat: [1, D, gh, gw] -- the SAME final CLIP-joint-space output that
        LAIN matches against text, but the patch tokens (clip.py:328) instead of
        the HO token. boxes: xyxy in clip-image pixels [0, 224].

        Pooling uses torchvision `roi_align` with LAIN's OWN convention
        (spatial_scale = grid/img, aligned=True; see adapters.py:104), so each
        region feature is extracted exactly the way LAIN extracts box features --
        the only thing new is WHICH region each aspect reads. This keeps the
        mechanism LAIN-faithful and isolates the contribution of the idea.

        Returns (human_roi, object_roi, inter_roi), each [P, D]:
          - human/object: roi_align over the box (bilinear, sub-cell precise; no
            centre-cell fallback needed).
          - intersection: HARD-GATED -- the ZERO vector when the boxes do not
            overlap (a strong "no contact" signal).
        Param-free pooling.
        """
        gh = local_feat.shape[2]; gw = local_feat.shape[3]
        H, W = int(img_hw[0]), int(img_hw[1])
        scale = gw / max(W, 1)                                     # = gh/H (square 224 -> 14/224)
        feat = local_feat.contiguous()                            # [1, D, gh, gw]
        h = boxes[x_keep].float(); o = boxes[y_keep].float()      # [P,4] xyxy px

        def roi(b):                                               # b: [P,4] xyxy px -> [P, D]
            return roi_align(feat, [b.to(feat.dtype)], output_size=(1, 1),
                             spatial_scale=scale, aligned=True).flatten(1)
        human_roi = roi(h); object_roi = roi(o)
        # intersection box + HARD GATE (zero feature when h, o do not overlap)
        inter = torch.stack([torch.max(h[:, 0], o[:, 0]), torch.max(h[:, 1], o[:, 1]),
                             torch.min(h[:, 2], o[:, 2]), torch.min(h[:, 3], o[:, 3])], -1)
        valid = ((inter[:, 2] > inter[:, 0]) & (inter[:, 3] > inter[:, 1])).to(feat.dtype)  # [P]
        inter_safe = inter.clone()                               # keep roi_align well-posed
        inter_safe[:, 2] = torch.maximum(inter_safe[:, 2], inter_safe[:, 0] + 1e-3)
        inter_safe[:, 3] = torch.maximum(inter_safe[:, 3], inter_safe[:, 1] + 1e-3)
        inter_roi = roi(inter_safe) * valid.unsqueeze(-1)        # 0 when no overlap (hard gate)
        return human_roi, object_roi, inter_roi

    def _fuse_logits(self, global_feat, text_features, boxes, x_keep, y_keep,
                     local_feat=None, img_hw=None):
        """branch5 per-aspect logit ensemble + optional region / image-gate / geometry.

        global_feat: [1, P, D] (normalised, CLS dropped). text_features: raw
        [n_aspect*C, D] (normalised per row). Returns logits [P, C] (already
        scaled by logit_scale_text).
        """
        A = getattr(self.clip_head, 'n_aspect', 1)
        g = global_feat.squeeze(0)                                 # [P, D]
        if A == 1:
            return (g @ text_features.T) * self.logit_scale_text.exp()
        C = text_features.shape[0] // A
        aspect = text_features.view(A, C, text_features.shape[-1])  # [A, C, D]
        used_region = False
        if getattr(self, 'region', False) and local_feat is not None and A >= 3:
            # module 3 (differentiated visual sources, one per aspect):
            #   pose    <- human RoI + object RoI (pose head: object-aware context)
            #   contact <- intersection RoI, HARD-GATED to 0 when no overlap
            #   spatial <- box geometry vector (coords/relations) -> geom_enc
            used_region = True
            hroi, oroi, croi = self._region_rois(local_feat, boxes, x_keep, y_keep, img_hw)
            v_pose = self.pose_head(torch.cat([hroi, oroi], dim=-1))   # [P, D]
            v_contact = croi                                          # [P, D] (0 if no overlap)
            v_spatial = self._geom_feature(boxes, x_keep, y_keep)     # [P, D]
            src = torch.stack([v_pose, v_contact, v_spatial], 0)      # [3, P, D]
            src = (src / (src.norm(dim=-1, keepdim=True) + 1e-6)).to(aspect.dtype)
            logits_asp = torch.einsum('apd,acd->apc', src, aspect[:3])  # [3, P, C] a<->a
        else:
            logits_asp = torch.einsum('pd,acd->apc', g, aspect)    # [A, P, C] shared global
        mode = self.fuse if getattr(self, 'fuse', 'none') in ('mean', 'xgate') else 'mean'
        if mode == 'xgate':                                        # image-conditioned
            w = torch.softmax(self.img_gate(g), dim=-1)            # [P, A']
            logits = (w[:, :logits_asp.shape[0]].t().unsqueeze(-1) * logits_asp).sum(0)
        else:                                                      # 'mean' ensemble
            logits = logits_asp.mean(0)                            # [P, C]
        # additive geometry term (module 2) -- only when NOT region (region already
        # uses geometry as the spatial source, so don't double-count).
        if getattr(self, 'geom_scale', None) is not None and not used_region:
            geo = self._geom_feature(boxes, x_keep, y_keep)        # [P, D]
            geo = geo / geo.norm(dim=-1, keepdim=True)
            idx = [i for i in (1, 2) if i < A]                     # contact, spatial
            logits_geo = torch.einsum('pd,acd->apc', geo, aspect[idx]).mean(0)
            logits = logits + self.geom_scale * logits_geo         # [P, C]
        return logits * self.logit_scale_text.exp()

    def compute_sim_scores(self, region_props: List[dict], image, priors=None):
        device = image.tensors.device
        boxes_h_collated = []; boxes_o_collated = []
        prior_collated = []; object_class_collated = []
        # pairwise_tokens_collated = []
        all_logits = []

        # branch5: when fusing per HO pair, keep the raw [n_aspect*C, D] features
        # (no pre-loop combine) so _fuse_logits can ensemble/gate them per pair.
        branch5_fuse = ((getattr(self, 'fuse', 'none') != 'none' or getattr(self, 'region', False))
                        and getattr(self.clip_head, 'n_aspect', 1) > 1)

        # get text embeds
        text_features = None
        if self.args.use_prompt:
            if getattr(self.clip_head, 'text_encode', 'step') == 'once':
                ft = self.clip_head.frozen_text_features
                text_features = ft if branch5_fuse else self._combine_aspects(ft)
            elif not self.training:
                if self.tp is None: # when evaluation, compute text embeds once.
                    prompts = self.clip_head.prompt_learner()
                    text_features = self.clip_head.text_encoder(prompts, self.clip_head.tokenized_prompts)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    if not branch5_fuse:
                        text_features = self._combine_aspects(text_features)  # no-op unless n_aspect>1 (T3)
                    self.tp = text_features
                else:
                    text_features = self.tp
            else:
                prompts = self.clip_head.prompt_learner()
                text_features = self.clip_head.text_encoder(prompts, self.clip_head.tokenized_prompts)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                if not branch5_fuse:
                    text_features = self._combine_aspects(text_features)  # no-op unless n_aspect>1 (T3)



        # get updated HO tokens.
        for b_idx, props in enumerate(region_props):
            # local_features = features[b_idx]
            boxes = props['boxes']
            scores = props['scores']
            labels = props['labels']
            feats = props['feat']

            is_human = labels == self.human_idx
            n_h = torch.sum(is_human); n = len(boxes)
            # Permute human instances to the top
            if not torch.all(labels[:n_h]==self.human_idx):
                h_idx = torch.nonzero(is_human).squeeze(1)
                o_idx = torch.nonzero(is_human == 0).squeeze(1)
                perm = torch.cat([h_idx, o_idx])
                boxes = boxes[perm]; scores = scores[perm]
                labels = labels[perm]
            # Skip image when there are no valid human-object pairs
            if n_h == 0 or n <= 1:
                boxes_h_collated.append(torch.zeros(0, device=device, dtype=torch.int64))
                boxes_o_collated.append(torch.zeros(0, device=device, dtype=torch.int64))
                object_class_collated.append(torch.zeros(0, device=device, dtype=torch.int64))
                prior_collated.append(torch.zeros(2, 0, self.num_classes, device=device))
                continue

            # Get the pairwise indices
            x, y = torch.meshgrid(
                torch.arange(n, device=device),
                torch.arange(n, device=device)
            )
            # Valid human-object pairs
            x_keep, y_keep = torch.nonzero(torch.logical_and(x != y, x < n_h)).unbind(1)
            if len(x_keep) == 0:
                # Should never happen, just to be safe
                raise ValueError("There are no valid human-object pairs")

            if self.args.use_hotoken:
                # mask for each HO tokens + CLS
                num_tokens = len(x_keep) + 1

                # Create covered_mask of size (num_tokens + 196) x (num_tokens + 196)
                mask = torch.zeros((num_tokens + 196, num_tokens + 196), dtype=torch.bool, device=device)
                mask[:num_tokens, :num_tokens] = ~torch.eye(num_tokens, dtype=torch.bool, device=device)
                mask[-197:, :-197] = True

                ho_tokens = self.query_proj(torch.cat([feats[x_keep],feats[y_keep]],dim=-1))


                la_masks = (boxes,x_keep,y_keep)
                clip_img = image.decompose()[0][b_idx:b_idx + 1]
                global_feat, local_feat = self.clip_head.image_encoder(clip_img,
                                                                       priors[b_idx] if self.args.use_prior else None,
                                                                       ho_tokens,
                                                                       mask,la_masks)


            global_feat = global_feat / global_feat.norm(dim=-1, keepdim=True)
            global_feat = global_feat[:, :-1]


            if branch5_fuse:
                logits = self._fuse_logits(global_feat, text_features, boxes, x_keep, y_keep,
                                           local_feat=local_feat, img_hw=clip_img.shape[-2:])
            else:
                logits = (global_feat @ text_features.T).squeeze(0) * self.logit_scale_text.exp()

            boxes_h_collated.append(x_keep)
            boxes_o_collated.append(y_keep)
            object_class_collated.append(labels[y_keep])
            prior_collated.append(self.compute_prior_scores(
                x_keep, y_keep, scores, labels)
            )
            all_logits.append(logits)

        return all_logits, prior_collated, boxes_h_collated, boxes_o_collated, object_class_collated

    def recover_boxes(self, boxes, size):
        boxes = box_ops.box_cxcywh_to_xyxy(boxes)
        h, w = size
        scale_fct = torch.stack([w, h, w, h])
        boxes = boxes * scale_fct
        return boxes

    def associate_with_ground_truth(self, boxes_h, boxes_o, targets): ## for training
        n = boxes_h.shape[0]
        labels = torch.zeros(n, self.num_classes, device=boxes_h.device)

        gt_bx_h = self.recover_boxes(targets['boxes_h'], targets['size'])
        gt_bx_o = self.recover_boxes(targets['boxes_o'], targets['size'])

        x, y = torch.nonzero(torch.min(
            box_iou(boxes_h, gt_bx_h),
            box_iou(boxes_o, gt_bx_o)
        ) >= self.fg_iou_thresh).unbind(1)
        # print("pair gt,",len(x),len(y))
        # IndexError: tensors used as indices must be long, byte or bool tensors

        if self.num_classes == 117 or self.num_classes == 24 or self.num_classes == 407:
            labels[x, targets['labels'][y]] = 1  ## target['labels']: verb/action
        else:
            labels[x, targets['hoi'][y]] = 1
        # print("#(labels==1) = ", torch.sum(labels))
        return labels

    def compute_interaction_loss(self, boxes, bh, bo, logits, prior, targets): ### loss
        ## bx, bo: indices of boxes
        labels = torch.cat([
            self.associate_with_ground_truth(bx[h], bx[o], target)
            for bx, h, o, target in zip(boxes, bh, bo, targets)
        ])


        prior = torch.cat(prior, dim=1).prod(0)
        x, y = torch.nonzero(prior).unbind(1)
        logits = torch.cat(logits)
        logits = logits[x, y]; prior = prior[x, y]; labels = labels[x, y]


        n_p = len(torch.nonzero(labels))
        if dist.is_initialized():
            world_size = dist.get_world_size()
            n_p = torch.as_tensor([n_p], device='cuda')
            dist.barrier()
            dist.all_reduce(n_p)
            n_p = (n_p / world_size).item()


        loss = binary_focal_loss_with_logits(
        torch.log(
            prior / (1 + torch.exp(-logits) - prior) + 1e-8
        ), labels, reduction='sum',
        alpha=self.alpha, gamma=self.gamma
        )

        return loss / n_p

    def prepare_region_proposals(self, results): ## √ detr extracts the human-object pairs
        region_props = []
        for res in results:
            sc, lb, bx, feat = res.values()

            keep = batched_nms(bx, sc, lb, 0.5)
            sc = sc[keep].view(-1)
            lb = lb[keep].view(-1)
            bx = bx[keep].view(-1, 4)
            feat = feat[keep].view(-1,256)

            keep = torch.nonzero(sc >= self.box_score_thresh).squeeze(1)

            is_human = lb == self.human_idx
            hum = torch.nonzero(is_human).squeeze(1)
            obj = torch.nonzero(is_human == 0).squeeze(1)
            n_human = is_human[keep].sum(); n_object = len(keep) - n_human
            # Keep the number of human and object instances in a specified interval
            if n_human < self.min_instances:
                keep_h = sc[hum].argsort(descending=True)[:self.min_instances]
                keep_h = hum[keep_h]
            elif n_human > self.max_instances:
                keep_h = sc[hum].argsort(descending=True)[:self.max_instances]
                keep_h = hum[keep_h]
            else:
                keep_h = torch.nonzero(is_human[keep]).squeeze(1)
                keep_h = keep[keep_h]

            if n_object < self.min_instances:
                keep_o = sc[obj].argsort(descending=True)[:self.min_instances]
                keep_o = obj[keep_o]
            elif n_object > self.max_instances:
                keep_o = sc[obj].argsort(descending=True)[:self.max_instances]
                keep_o = obj[keep_o]
            else:
                keep_o = torch.nonzero(is_human[keep] == 0).squeeze(1)
                keep_o = keep[keep_o]

            keep = torch.cat([keep_h, keep_o])

            region_props.append(dict(
                boxes=bx[keep],
                scores=sc[keep],
                labels=lb[keep],
                feat=feat[keep]
            ))

        return region_props

    def get_prior(self, region_props, image_size): ##  for adapter module training

        max_feat = self.priors_initial_dim
        max_length = max(rep['boxes'].shape[0] for rep in region_props)
        priors = torch.zeros((len(region_props),14,14), dtype=torch.float32, device=region_props[0]['boxes'].device)


        priors_dim = torch.zeros((len(region_props),14,14,max_feat), dtype=torch.float32, device=region_props[0]['boxes'].device)
        img_h, img_w = image_size.unbind(-1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)

        for b_idx, props in enumerate(region_props):
            boxes = props['boxes'] * (14 / scale_fct[b_idx][None,:])
            scores = props['scores']
            labels = props['labels']
            priors[b_idx] = len(boxes)


            boxes[:, 2:] += 0.5
            new_boxes = torch.round(boxes).long()

            for inb, nb in enumerate(new_boxes):
                x1_scaled, y1_scaled, x2_scaled, y2_scaled = nb
                #idx_mask = torch.zeros((14, 14), dtype=torch.bool).to(mask.device)
                priors[b_idx,y1_scaled:y2_scaled, x1_scaled:x2_scaled] = inb

            is_human = labels == self.human_idx
            n_h = torch.sum(is_human); n = len(boxes)
            if n_h == 0 or n <= 1:
                print(n_h,n)
                # sys.exit()

            boxes = torch.cat([boxes,torch.tensor([[-1,-1,-1,-1.]]).to(boxes)],dim=0)
            labels = torch.cat([labels,torch.tensor([80]).to(boxes)],dim=0).long()
            scores = torch.cat([scores,torch.tensor([-1.]).to(boxes)],dim=0)

            object_embs = self.object_embedding[labels]

            sb = torch.cat((scores.unsqueeze(-1),boxes),dim=-1)
            sb_feat = sb[priors[b_idx].long()]
            obj_feat = object_embs[priors[b_idx].long()]

            prior_feat = torch.cat([sb_feat,obj_feat],dim=-1)
            priors_dim[b_idx] = prior_feat

        priors = self.priors_downproj(priors_dim)

        return priors


    def forward(self,
        images: List[Tensor],
        targets: Optional[List[dict]] = None
    ) -> List[dict]:

        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")

        batch_size = len(images)
        images_orig = [im[0].float() for im in images]
        images_clip = [im[1] for im in images]
        device = images_clip[0].device
        image_sizes = torch.as_tensor([
            im.size()[-2:] for im in images_clip
        ], device=device)
        image_sizes_orig = torch.as_tensor([
            im.size()[-2:] for im in images_orig
            ], device=device)


        if isinstance(images_orig, (list, torch.Tensor)):
            images_orig = nested_tensor_from_tensor_list(images_orig)
        features, pos = self.detector.backbone(images_orig)
        src, mask = features[-1].decompose()
        # assert mask is not None2
        hs, detr_memory = self.detector.transformer(self.detector.input_proj(src), mask, self.detector.query_embed.weight, pos[-1])
        outputs_class = self.detector.class_embed(hs) # 6x8x100x81 or 6x8x100x92
        outputs_coord = self.detector.bbox_embed(hs).sigmoid() # 6x8x100x4
        if self.dataset == 'vcoco' and outputs_class.shape[-1] == 92:
            outputs_class = outputs_class[:, :, :, self.reserve_indices]
            assert outputs_class.shape[-1] == 81, 'reserved shape NOT match 81'

        results = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1], 'feats': hs[-1]}
        results = self.postprocessor(results, image_sizes)
        region_props = self.prepare_region_proposals(results)

        priors = self.get_prior(region_props,image_sizes)

        # with amp.autocast(enabled=True):
        images_clip = nested_tensor_from_tensor_list(images_clip)

        logits, prior, bh, bo, objects = self.compute_sim_scores(region_props,images_clip,priors)
        boxes = [r['boxes'] for r in region_props]

        if self.training:
            interaction_loss = self.compute_interaction_loss(boxes, bh, bo, logits, prior, targets)

            loss_dict = dict(
                interaction_loss=interaction_loss
            )

            if self.args.local_rank == 0:
                wandb.log(loss_dict)

            return loss_dict

        if len(logits) == 0:
            print(targets)
            return None

        detections = self.postprocessing(boxes, bh, bo, logits, prior, objects, image_sizes)
        return detections

    def postprocessing(self, boxes, bh, bo, logits, prior, objects, image_sizes): ### √
        n = [len(b) for b in bh]
        logits = torch.cat(logits)
        logits = logits.split(n)

        detections = []
        for bx, h, o, lg, pr, obj, size,  in zip(
                boxes, bh, bo, logits, prior, objects, image_sizes,
        ):
            pr = pr.prod(0)
            x, y = torch.nonzero(pr).unbind(1)
            scores = torch.sigmoid(lg[x, y])

            detections.append(dict(
                boxes=bx, pairing=torch.stack([h[x], o[x]]),
                scores=scores * pr[x, y], labels=y,
                objects=obj[x], size=size
            ))

        return detections

@torch.no_grad()
def get_obj_text_emb(args, clip_model, obj_class_names):
    obj_text_inputs = torch.cat([tokenize(obj_text) for obj_text in obj_class_names])
    with torch.no_grad():
        obj_text_embedding = clip_model.encode_text(obj_text_inputs)
        object_embedding = obj_text_embedding
        # obj_text_embedding = obj_text_embedding[hoi_obj_list,:]
    return object_embedding


def build_detector(args, class_corr, object_n_verb_to_interaction, clip_model_path):
    # build DETR
    num_classes = 80
    if args.dataset == 'vcoco' and 'e632da11' in args.pretrained:
        num_classes = 91

    backbone = build_backbone(args)
    transformer = build_transformer(args)

    detr = DETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
    )

    postprocessors = {'bbox': PostProcess()}

    # detr, _, postprocessors = build_model(args)
    if os.path.exists(args.pretrained):
        if dist.get_rank() == 0:
            print(f"Load weights for the object detector from {args.pretrained}")
        if 'e632da11' in args.pretrained:
            detr.load_state_dict(torch.load(args.pretrained, map_location='cpu')['model']) 
        else:
            detr.load_state_dict(torch.load(args.pretrained, map_location='cpu')['model_state_dict'])
    
    clip_state_dict = torch.load(clip_model_path, map_location="cpu").state_dict()
    clip_model = build_model(state_dict=clip_state_dict, use_adapter=args.use_insadapter, adapter_pos=args.adapter_pos, args=args)

    if args.num_classes == 117:
        classnames = hico_verbs_sentence
    elif args.num_classes == 24:
        classnames = vcoco_verbs_sentence
    elif args.num_classes == 600:
        classnames = list(hico_text_label.hico_text_label.values())
    else:
        raise NotImplementedError

    # --- Text-richness variant (classname strings only) --------------------
    # T1 keeps the original code path verbatim (byte-identical to LAIN).
    # T2/T3 only swap the classname strings fed into the *same* CustomCLIP /
    # PromptLearner. T3 flattens 3 per-aspect lists (pose/contact/spatial) into
    # one list so the text encoder runs as a SINGLE batched pass; compute_sim_
    # scores combines the n_aspect groups back to num_classes (gate or mean).
    text_variant = getattr(args, 'text_variant', 'T1')
    n_aspect = 1
    if text_variant != 'T1' and args.num_classes == 117:
        from utils.text_assets import build_classname_groups
        groups = build_classname_groups(text_variant, args.num_classes, args.text_assets_dir)
        n_aspect = len(groups)                              # 1 for T2, 3 for T3
        classnames = [name for grp in groups for name in grp]  # pose+contact+spatial

    model = CustomCLIP(args, classnames=classnames, clip_model=clip_model)
    model.n_aspect = n_aspect

    # text_encode == 'once': drop the learnable CoOp ctx and encode the prompts a
    # SINGLE time with the frozen CLIP text encoder; cache the [N_prompts, D]
    # features so training never re-encodes text (T3 then runs at ~T1 speed).
    # compute_sim_scores reads this buffer and only the gate is learned.
    model.text_encode = getattr(args, 'text_encode', 'step')
    if model.text_encode == 'once':
        with torch.no_grad():
            toks = torch.cat([tokenize(c, truncate=True) for c in classnames])
            feats = clip_model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        model.register_buffer('frozen_text_features', feats.float().detach())

    obj_class_names = [obj[1] for obj in hico_text_label.hico_obj_text_label]

    object_embedding = get_obj_text_emb(args, clip_model=clip_model, obj_class_names=obj_class_names)
    object_embedding = object_embedding.clone().detach()

    detector = LAIN(args,
        detr, postprocessors['bbox'], model, object_embedding,
        human_idx=args.human_idx, num_classes=args.num_classes,
        alpha=args.alpha, gamma=args.gamma,
        box_score_thresh=args.box_score_thresh,
        fg_iou_thresh=args.fg_iou_thresh,
        min_instances=args.min_instances,
        max_instances=args.max_instances,
        object_class_to_target_class=class_corr,
        object_n_verb_to_interaction=object_n_verb_to_interaction,
    )

    # T3 learnable per-branch gate: input = the 3 aspect text embeddings of a
    # class (concat), output = softmax weights over the 3 branches.  Operates on
    # the *text embeddings* (not a per-class scalar), so it also produces
    # meaningful proportions for unseen verbs.  Zero-init last layer -> initial
    # softmax is uniform 1/3 (== mean), then proportions are learned.  Attached
    # to the LAIN module (not clip_head) so main.py keeps it trainable (lr_head).
    if n_aspect > 1 and getattr(args, 'branch_combine', 'gate') == 'gate':
        text_dim = clip_model.text_projection.shape[1]
        hidden = 256
        gate = nn.Sequential(
            nn.Linear(n_aspect * text_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_aspect),
        )
        nn.init.zeros_(gate[-1].weight)
        nn.init.zeros_(gate[-1].bias)
        detector.aspect_gate = gate.to(object_embedding.device)

    # ---- branch5 fusion modules (per-pair text<->image) ----
    detector.fuse = getattr(args, 'fuse', 'none')
    detector.region = getattr(args, 'region', False)
    dev = object_embedding.device
    text_dim = clip_model.text_projection.shape[1]
    use_region = detector.region and n_aspect > 1
    if detector.fuse == 'xgate' and n_aspect > 1:
        # module 1: IMAGE-conditioned gate. input = pair visual feature [D],
        # output = softmax weights over the n_aspect aspects. zero-init -> starts
        # at uniform 1/n_aspect (== mean ensemble), then learns image-dependent mix.
        ig = nn.Sequential(nn.Linear(text_dim, 256), nn.GELU(), nn.Linear(256, n_aspect))
        nn.init.zeros_(ig[-1].weight); nn.init.zeros_(ig[-1].bias)
        detector.img_gate = ig.to(dev)
    # geom_enc (11-d box geometry -> text dim): used by module 2 (additive --geom)
    # AND as the SPATIAL source in region mode.
    if (getattr(args, 'geom', False) or use_region) and n_aspect > 1:
        detector.geom_enc = nn.Sequential(
            nn.Linear(11, 128), nn.GELU(), nn.Linear(128, text_dim)).to(dev)
    if getattr(args, 'geom', False) and n_aspect > 1:
        # learnable scale on the additive geometry-aspect term (0 -> no-op init).
        detector.geom_scale = nn.Parameter(torch.zeros(1, device=dev))
    if use_region:
        # module 3 pose head: fuse human + object RoI -> object-aware pose feature.
        detector.pose_head = nn.Sequential(
            nn.Linear(2 * text_dim, text_dim), nn.GELU(),
            nn.Linear(text_dim, text_dim)).to(dev)

    return detector

