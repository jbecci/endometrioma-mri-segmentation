#!/usr/bin/env python3
"""
Check that endometrioma masks resampled onto T1FS still sit on the bright lesion.

    python src/check_sequence_alignment.py --root UT-EndoMRI
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resample import load_mask, resample_to

SHELL_MM = 5.0


def contrast(image, mask):
    """Median T1FS inside the mask / median in a SHELL_MM shell around it."""
    radius = [max(1, int(round(SHELL_MM / s))) for s in mask.GetSpacing()]
    grown = sitk.BinaryDilate(mask, radius, sitk.sitkBall)
    img = sitk.GetArrayFromImage(image).astype(float)
    inside = sitk.GetArrayFromImage(mask).astype(bool)
    shell = sitk.GetArrayFromImage(grown).astype(bool) & ~inside
    if not inside.any() or not shell.any():
        return np.nan
    out = np.median(img[shell])
    return float(np.median(img[inside]) / out) if out > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pairs", default="results/tables/training_pairs.csv")
    ap.add_argument("--out", default="results/tables/sequence_alignment.csv")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    pairs = pd.read_csv(args.pairs).fillna("")
    em = pairs[(pairs.structure == "endometrioma") & pairs.usable]

    rows = []
    for r in em.itertuples():
        subj = os.path.join(root, r.subject_key)
        t1fs = [f for f in os.listdir(subj) if f.endswith("_T1FS.nii.gz")]
        row = {"rel": r.rel, "dataset": r.dataset, "subject_key": r.subject_key,
               "rater": r.rater, "drawn_on": r.exact_match_sequences or "no exact grid",
               "has_t1fs": bool(t1fs)}
        if t1fs:
            image = sitk.ReadImage(os.path.join(subj, t1fs[0]), sitk.sitkFloat32)
            mask = load_mask(os.path.join(root, r.rel)) > 0
            native = "T1FS" in r.exact_match_sequences.split("+")
            moved = mask if native else resample_to(mask, image)
            kept = sitk.GetArrayFromImage(moved).sum() * np.prod(moved.GetSpacing())
            drawn = sitk.GetArrayFromImage(mask).sum() * np.prod(mask.GetSpacing())
            row.update(native_t1fs=native,
                       volume_kept=float(kept / drawn) if drawn else np.nan,
                       t1fs_contrast=contrast(image, sitk.Cast(moved, sitk.sitkUInt8)))
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    bar = "=" * 76
    print(f"\n{bar}\n  ENDOMETRIOMA MASKS ON T1FS  (contrast = inside / {SHELL_MM:g} mm shell)\n{bar}")
    print(f"  masks: {len(df)}   subjects: {df.subject_key.nunique()}   "
          f"subjects without a T1FS image: {df[~df.has_t1fs].subject_key.nunique()}")
    t = df[df.has_t1fs]
    g = t.groupby(["dataset", "drawn_on"]).agg(
        masks=("rel", "count"),
        contrast_median=("t1fs_contrast", "median"),
        contrast_gt_1=("t1fs_contrast", lambda c: f"{(c > 1).sum()}/{c.notna().sum()}"),
        volume_kept_min=("volume_kept", "min"))
    print(g.to_string())
    print(f"\nWrote {args.out}\n")


if __name__ == "__main__":
    main()
