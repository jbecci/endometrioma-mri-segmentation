#!/usr/bin/env python3
"""
Build the T1FS endometrioma dataset in nnU-Net format with merged reference masks.

    python src/prepare_data.py --root UT-EndoMRI
"""

import argparse
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resample import load_mask, resample_to

DATASET = "Dataset501_Endometrioma"


def t1fs_path(root, subject_key):
    subj = os.path.join(root, subject_key)
    return os.path.join(subj, next(f for f in sorted(os.listdir(subj)) if f.endswith("_T1FS.nii.gz")))


def ml(arr, spacing):
    return float(arr.sum() * np.prod(spacing) / 1000.0)


def reference_mask(root, masks, image):
    """Votes from every rater's binarised mask on the image grid -> >= half the raters."""
    votes = np.zeros(sitk.GetArrayFromImage(image).shape, np.uint8)
    for rel in masks:
        m = resample_to(load_mask(os.path.join(root, rel)) > 0, image)
        votes += sitk.GetArrayFromImage(m).astype(np.uint8)
    return (votes >= math.ceil(len(masks) / 2)).astype(np.uint8), votes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="results/tables/split.csv")
    ap.add_argument("--out", default=f"derived/{DATASET}")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    split = pd.read_csv(args.split, keep_default_na=False)
    split = split[split.role != "excluded"].sort_values(["role", "subject_key"], ascending=[False, True])
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    rows = []
    for i, r in enumerate(split.itertuples()):
        case = f"ENDO_{i:03d}"
        tag = "Tr" if r.role == "train" else "Ts"
        src = t1fs_path(root, r.subject_key)
        image = sitk.ReadImage(src)
        masks = [m for m in r.masks.split(";") if m]

        if masks:
            ref, votes = reference_mask(root, masks, image)
            any_ml, all_ml = ml(votes >= 1, image.GetSpacing()), ml(votes == len(masks), image.GetSpacing())
        else:
            ref = np.zeros(sitk.GetArrayFromImage(image).shape, np.uint8)
            any_ml = all_ml = 0.0

        label = sitk.GetImageFromArray(ref)
        label.CopyInformation(image)
        shutil.copyfile(src, os.path.join(args.out, f"images{tag}", f"{case}_0000.nii.gz"))
        sitk.WriteImage(label, os.path.join(args.out, f"labels{tag}", f"{case}.nii.gz"), True)

        rows.append({"case": case, "subject_key": r.subject_key, "dataset": r.dataset,
                     "role": r.role, "positive": bool(r.positive), "n_raters": len(masks),
                     "reference_ml": ml(ref, image.GetSpacing()),
                     "any_rater_ml": any_ml, "all_raters_ml": all_ml,
                     "lesion_slices": int((ref.sum((1, 2)) > 0).sum()),
                     "n_slices": int(ref.shape[0]),
                     "spacing_mm": "x".join(f"{s:.2f}" for s in image.GetSpacing()),
                     "image": os.path.relpath(src, root)})
        print(f"  {case}  {r.role:<5} {r.subject_key:<16} raters={len(masks)}  "
              f"ref={rows[-1]['reference_ml']:8.1f} ml", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.cases, index=False)

    n_tr = int((df.role == "train").sum())
    with open(os.path.join(args.out, "dataset.json"), "w") as f:
        json.dump({"channel_names": {"0": "T1FS"},
                   "labels": {"background": 0, "endometrioma": 1},
                   "numTraining": n_tr, "file_ending": ".nii.gz"}, f, indent=2)

    bar = "=" * 76
    print(f"\n{bar}\n  {DATASET}  ->  {args.out}\n{bar}")
    print(pd.crosstab(df.role, df.positive.map({True: "positive", False: "negative"}), margins=True).to_string())
    pos = df[df.positive]
    bad = pos[pos.reference_ml <= 0]
    print(f"\n  positives with an empty reference mask: {len(bad)}"
          + ("" if bad.empty else f"  <-- {', '.join(bad.subject_key)}"))
    multi = pos[pos.n_raters >= 2]
    print(f"  multi-rater reference / any-rater volume, median: "
          f"{(multi.reference_ml / multi.any_rater_ml).median():.2f}  (n={len(multi)})")
    print(f"  lesion slices per positive, median [min, max]: {pos.lesion_slices.median():.0f} "
          f"[{pos.lesion_slices.min()}, {pos.lesion_slices.max()}]")
    print(f"\nWrote {args.cases}\n")


if __name__ == "__main__":
    main()
