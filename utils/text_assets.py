"""
Classname builders for the verb-level (117) text-richness experiment.

Variants (new naming, per design 2026-06):
  T1  BASELINE          : original LAIN verb sentence, verbatim (byte-identical).
  T2  ALL-APPENDED      : T1 + ". Pose: .. Contact: .. Spatial: .." (one string, 1 branch).
  T3  DIFFERENTIATED    : 3 separate per-aspect prompts (pose / contact / spatial),
                          each = T1 + one aspect.  Encoded as 3*117 prompts in ONE
                          batched text-encoder pass, then combined per class by a
                          *learnable* gate (proportional per-branch weighting) in
                          models/LAIN.py.  T2 vs T3 isolates "merge vs differentiate".

build_classname_groups(variant, num_classes, assets_dir) -> List[List[str]]
  T1/T2 -> 1 group of `num_classes`  (n_aspect = 1)
  T3    -> 3 groups of `num_classes` (n_aspect = 3), order = [pose, contact, spatial]

The builder is a pure function (no RNG, no model/data access) so it cannot perturb
the training trajectory: for T1 every guard is a no-op and ctx stays bit-identical
to the original baseline.
"""
import json
from pathlib import Path
from typing import List

from utils.hico_list import hico_verbs, hico_verbs_sentence

ASPECTS = ("pose", "contact", "spatial")


def _load_attributes(assets_dir: str) -> dict:
    path = Path(assets_dir) / "verb_attributes.json"
    with open(path) as f:
        return json.load(f)


def _anchors() -> List[str]:
    """Original LAIN verb classname sentences (the T1 anchor)."""
    return list(hico_verbs_sentence)


def _verb_t1() -> List[str]:
    return _anchors()


def _verb_t2(attrs: dict) -> List[str]:
    out = []
    for verb, anchor in zip(hico_verbs, _anchors()):
        a = attrs.get(verb, {})
        p, c, s = a.get("pose", ""), a.get("contact", ""), a.get("spatial", "")
        if p or c or s:
            out.append(f"{anchor}. Pose: {p}. Contact: {c}. Spatial: {s}.")
        else:
            out.append(anchor)  # fallback = baseline
    return out


def _verb_t3(attrs: dict) -> List[List[str]]:
    groups = {k: [] for k in ASPECTS}
    for verb, anchor in zip(hico_verbs, _anchors()):
        a = attrs.get(verb, {})
        for asp in ASPECTS:
            val = a.get(asp, "")
            groups[asp].append(f"{anchor}. {asp.capitalize()}: {val}" if val else anchor)
    return [groups["pose"], groups["contact"], groups["spatial"]]


def build_classname_groups(variant: str, num_classes: int, assets_dir: str) -> List[List[str]]:
    """Return list of classname groups. len(groups) == n_aspect.

    Each group has exactly `num_classes` entries, index-aligned to hico_verbs /
    hico_verbs_sentence (so the verb<->object<->600 eval mapping is preserved).
    """
    if num_classes != 117:
        raise ValueError(
            f"text_assets only supports verb-level num_classes=117, got {num_classes}"
        )
    if variant == "T1":
        return [_verb_t1()]
    attrs = _load_attributes(assets_dir)
    if variant == "T2":
        return [_verb_t2(attrs)]
    if variant == "T3":
        return _verb_t3(attrs)
    raise ValueError(f"unknown text_variant {variant!r} (expected T1/T2/T3)")
