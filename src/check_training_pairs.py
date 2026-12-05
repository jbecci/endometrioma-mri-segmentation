#!/usr/bin/env python3
"""
Count usable image-mask training pairs per subject.

    python src/check_training_pairs.py --root UT-EndoMRI
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import nibabel as nib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utendomri import inventory, REAL_STRUCTURES


def grid_of(path):
    img = nib.load(path)
    return tuple(int(x) for x in img.shape[:3]), np.asarray(img.affine, float)


def world_box(shape, affine):
    s = np.array(shape) - 1
    idx = np.array([[0, 0, 0], [s[0], 0, 0], [0, s[1], 0], [0, 0, s[2]],
                    [s[0], s[1], 0], [s[0], 0, s[2]], [0, s[1], s[2]], s])
    c = (affine @ np.c_[idx, np.ones(8)].T).T[:, :3]
    return c.min(0), c.max(0)


def overlap_frac(a, b):
    (alo, ahi), (blo, bhi) = a, b
    inter = np.maximum(0.0, np.minimum(ahi, bhi) - np.maximum(alo, blo)).prod()
    smaller = min(np.maximum(ahi - alo, 0).prod(), np.maximum(bhi - blo, 0).prod())
    return float(inter / smaller) if smaller > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/tables/training_pairs.csv")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    recs = inventory(root)

    images = defaultdict(list)
    for r in recs:
        if not r["is_label"] and r["sequence"]:
            images[r["subject_key"]].append(r)

    cache = {}
    def grid(rel):
        if rel not in cache:
            cache[rel] = grid_of(os.path.join(root, rel))
        return cache[rel]

    rows = []
    for r in recs:
        if r["structure"] not in REAL_STRUCTURES:
            continue
        mshape, maff = grid(r["rel"])
        mbox = world_box(mshape, maff)

        exact, resamplable = [], []
        for im in images[r["subject_key"]]:
            ishape, iaff = grid(im["rel"])
            if ishape == mshape and np.allclose(iaff, maff, atol=1e-3):
                exact.append(im["sequence"])
            elif overlap_frac(mbox, world_box(ishape, iaff)) > 0.5:
                resamplable.append(im["sequence"])

        rows.append({
            "rel": r["rel"], "dataset": r["dataset"],
            "subject_key": r["subject_key"], "structure": r["structure"],
            "rater": r["rater"] or "single",
            "n_images_for_subject": len(images[r["subject_key"]]),
            "exact_match_sequences": "+".join(sorted(set(exact))),
            "resamplable_sequences": "+".join(sorted(set(resamplable))),
            "usable": bool(exact or resamplable),
            "usable_without_preprocessing": bool(exact),
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    bar = "=" * 76
    print(f"\n{bar}\n  MASK FILES: can each one be paired with an image?\n{bar}")
    print(f"  total structure masks            : {len(df)}")
    print(f"  share a grid with an image       : {int(df.usable_without_preprocessing.sum())}")
    print(f"  resamplable onto an image        : {int((df.usable & ~df.usable_without_preprocessing).sum())}")
    print(f"  No usable image at all           : {int((~df.usable).sum())}")

    print(f"\n{bar}\n  UNPAIRED MASKS by dataset and structure\n{bar}")
    bad = df[~df.usable]
    if len(bad):
        print(bad.groupby(["dataset", "structure"]).size().to_string())
    else:
        print("  none")

    print(f"\n{bar}\n  TRAINABLE SUBJECTS  (subject has >=1 usable image+mask pair)\n{bar}")
    u = df[df.usable]
    print(f"  {'structure':<16}{'D1':>8}{'D2':>8}{'total':>8}   {'no-preproc':>11}")
    print("  " + "-" * 56)
    for st in ["uterus", "ovary", "endometrioma", "cyst"]:
        d = u[u.structure == st]
        d1 = d[d.dataset == "D1_MHS"].subject_key.nunique()
        d2 = d[d.dataset == "D2_TCPW"].subject_key.nunique()
        ex = d[d.usable_without_preprocessing].subject_key.nunique()
        print(f"  {st:<16}{d1:>8}{d2:>8}{d1 + d2:>8}   {ex:>11}")

    print(f"\n{bar}\n  WHICH SEQUENCE IS EACH STRUCTURE DRAWN ON?\n{bar}")
    ex = df[df.usable_without_preprocessing]
    print(pd.crosstab(ex.structure, ex.exact_match_sequences).to_string())
    print(f"\nWrote {args.out}\n")


if __name__ == "__main__":
    main()
