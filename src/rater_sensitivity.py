#!/usr/bin/env python3
"""
Score saved predictions against each rater and the rater intersection.

    python src/rater_sensitivity.py --root UT-EndoMRI
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import dice
from prepare_data import reference_mask, t1fs_path
from resample import load_mask, resample_to

LABELS = "derived/Dataset501_Endometrioma/labelsTs"
FT = "ft_dec_all_m4_ep10"
RUNS = [
    "medsam2_zeroshot_box", "medsam2_zeroshot_box3d", f"medsam2_{FT}_ref_box", f"medsam2_{FT}_ref_box3d",
    "sam2_vanilla_ref_box", "sam2_vanilla_ref_box3d",
    "nnunet_3d_250", "medsam2_auto_nnunet_box3d", f"medsam2_{FT}_auto_box3d", "nnunet_3d_1000",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the UT-EndoMRI folder")
    ap.add_argument("--split", default="results/tables/split.csv")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    ap.add_argument("--eval", default="results/eval")
    ap.add_argument("--out", default="results/tables/rater_sensitivity.csv")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    split = pd.read_csv(args.split, keep_default_na=False).set_index("subject_key")
    cases = pd.read_csv(args.cases)
    multi = cases[(cases.role == "test") & cases.positive & (cases.n_raters >= 2)]
    preds = {run: json.load(open(os.path.join(args.eval, f"{run}_summary.json")))["pred"] for run in RUNS}

    rows = []
    for r in multi.itertuples():
        image = sitk.ReadImage(t1fs_path(root, r.subject_key))
        masks = [m for m in split.loc[r.subject_key, "masks"].split(";") if m]
        ref, votes = reference_mask(root, masks, image)
        saved = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(LABELS, f"{r.case}.nii.gz")))
        if not np.array_equal(ref > 0, saved > 0):
            raise ValueError(f"{r.case}: rebuilt reference differs from labelsTs")
        targets = {"reference": ref > 0, "intersection": votes == len(masks)}
        for i, rel in enumerate(masks, 1):
            targets[f"rater{i}"] = sitk.GetArrayFromImage(resample_to(load_mask(os.path.join(root, rel)) > 0,
                                                                      image)) > 0
        for run, pred_dir in preds.items():
            pred = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(pred_dir, f"{r.case}.nii.gz"))) > 0
            for target, mask in targets.items():
                rows.append({"run": run, "case": r.case, "subject_key": r.subject_key, "n_raters": len(masks),
                             "target": target, "target_voxels": int(mask.sum()), "dice": float(dice(pred, mask))})
        print(f"  {r.case} {r.subject_key:<16} raters={len(masks)}  reference matches labelsTs", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    df["kind"] = df.target.where(~df.target.str.startswith("rater"), "single rater")
    per_case = df.groupby(["run", "case", "kind"]).dice.mean().unstack("kind")
    print(per_case.groupby("run").mean().round(3).to_string())
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
