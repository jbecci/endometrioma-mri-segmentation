#!/usr/bin/env python3
"""
Score predictions against the reference masks (Dice, HD95, volumes, false positives).

    python src/evaluate.py --pred runs/<run>/pred --name <run>
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import bootstrap_ci, dice, surface_distances
from resample import on_same_grid, world_coords

LABELS = "derived/Dataset501_Endometrioma/labelsTs"
OUTLIER = "D1_MHS/D1-007"


def load(path):
    img = sitk.ReadImage(path)
    return img, sitk.GetArrayFromImage(img) > 0


def score_case(case, pred_dir, label_dir):
    ref_img, ref = load(os.path.join(label_dir, f"{case}.nii.gz"))
    pred_path = os.path.join(pred_dir, f"{case}.nii.gz")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"no prediction for {case}: {pred_path}")
    pred_img, pred = load(pred_path)
    if not on_same_grid(ref_img, pred_img):
        raise ValueError(f"{case}: prediction is not on the label's grid")

    voxel_ml = float(np.prod(ref_img.GetSpacing())) / 1000.0
    row = {"pred_ml": float(pred.sum() * voxel_ml), "ref_ml": float(ref.sum() * voxel_ml)}
    if ref.any():
        hd95, msd, _ = surface_distances(pred, ref, ref_img, world_coords)
        d = float(dice(pred, ref))
        row.update(dice=d, hd95_mm=hd95, msd_mm=msd, missed=not pred.any(), no_overlap=d == 0.0)
    else:
        row.update(fp_ml=row["pred_ml"], any_fp=bool(pred.any()))
    return row


def summarise(df):
    pos, neg = df[df.positive], df[~df.positive]
    out = {"n_positive": int(len(pos)), "n_negative": int(len(neg))}
    for tag, p in (("all", pos), ("excl_D1-007", pos[pos.subject_key != OUTLIER])):
        lo, hi = bootstrap_ci(p.dice)
        out[f"dice_mean_{tag}"] = float(p.dice.mean())
        out[f"dice_ci95_{tag}"] = [float(lo), float(hi)]
        out[f"dice_median_{tag}"] = float(p.dice.median())
    out["hd95_median_mm_detected"] = float(pos.hd95_mm.median()) if pos.hd95_mm.notna().any() else None
    out["empty_predictions"] = int(pos.missed.sum())
    out["lesions_no_overlap"] = int((pos.dice == 0).sum())
    out["lesions_found_dice50"] = int((pos.dice >= 0.5).sum())
    out["negatives_with_fp"] = int(neg.any_fp.sum()) if len(neg) else None
    out["fp_ml_median"] = float(neg.fp_ml.median()) if len(neg) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="directory of ENDO_xxx.nii.gz predictions")
    ap.add_argument("--name", required=True, help="run name, used for the output files")
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--cases", default="results/tables/cases.csv")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--only", help="CSV with a `case` column: score these cases instead of the test set "
                                   "(validation lesions; pass --labels for their labelsTr)")
    ap.add_argument("--positives-only", action="store_true",
                    help="score lesion cases only, for box-prompted runs that cannot run on negatives")
    args = ap.parse_args()

    cases = pd.read_csv(args.cases)
    if args.only:
        test = cases[cases.case.isin(pd.read_csv(args.only).case)]
    else:
        test = cases[(cases.role == "test") & (cases.positive | (not args.positives_only))]
    rows = []
    for r in test.itertuples():
        rows.append({"case": r.case, "subject_key": r.subject_key, "dataset": r.dataset,
                     "positive": bool(r.positive), "n_raters": r.n_raters,
                     **score_case(r.case, args.pred, args.labels)})
    df = pd.DataFrame(rows)
    summary = {"name": args.name, "pred": args.pred, **summarise(df)}

    os.makedirs(args.out, exist_ok=True)
    for meta in sorted(os.listdir(args.pred)):
        if meta.startswith("run_"):
            shutil.copyfile(os.path.join(args.pred, meta), os.path.join(args.out, f"{args.name}_{meta}"))
    df.to_csv(os.path.join(args.out, f"{args.name}_cases.csv"), index=False)
    with open(os.path.join(args.out, f"{args.name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    bar = "=" * 76
    print(f"\n{bar}\n  {args.name}  —  {summary['n_positive']} positive, "
          f"{summary['n_negative']} negative test cases\n{bar}")
    pos = df[df.positive].sort_values("dice")
    print(pos[["case", "subject_key", "ref_ml", "pred_ml", "dice", "hd95_mm"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for tag in ("all", "excl_D1-007"):
        lo, hi = summary[f"dice_ci95_{tag}"]
        print(f"\n  Dice ({tag:<11})  mean {summary[f'dice_mean_{tag}']:.3f} [{lo:.3f}, {hi:.3f}]"
              f"   median {summary[f'dice_median_{tag}']:.3f}")
    hd = summary["hd95_median_mm_detected"]
    print(f"  HD95 median, detected lesions: {'n/a' if hd is None else f'{hd:.1f} mm'}")
    n = summary["n_positive"]
    print(f"  lesions found (Dice >= 0.5): {summary['lesions_found_dice50']}/{n}"
          f"   no overlap (Dice 0): {summary['lesions_no_overlap']}/{n}"
          f"   empty prediction: {summary['empty_predictions']}/{n}")
    if summary["n_negative"]:
        print(f"  negatives with any predicted lesion: {summary['negatives_with_fp']}/{summary['n_negative']}"
              f"   (median FP volume {summary['fp_ml_median']:.2f} ml)")
    else:
        print("  negatives: not scored (--positives-only)")
    print(f"\nWrote {args.out}/{args.name}_cases.csv and _summary.json\n")


if __name__ == "__main__":
    main()
