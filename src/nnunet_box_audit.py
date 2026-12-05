#!/usr/bin/env python3
"""
nnU-Net clipped to the reference box, and proposal coverage of nnU-Net's boxes.

    python src/nnunet_box_audit.py --pred runs/nnunet_3d_250/pred --name nnunet_3d_250
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from medsam2_infer import LABELS, grow_box, lesion_prompts
from metrics import dice
from resample import on_same_grid

GROW = 1.25


def box_region(prompts, shape, zrange):
    """Voxels inside any prompt's box; through every slice unless zrange."""
    region = np.zeros(shape, bool)
    for z, (x0, y0, x1, y1), z_lo, z_hi in prompts:
        zs = slice(z_lo, z_hi + 1) if zrange else slice(None)
        region[zs, y0:y1 + 1, x0:x1 + 1] = True
    return region


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="nnU-Net's ENDO_xxx.nii.gz test predictions")
    ap.add_argument("--name", required=True, help="nnU-Net run name, e.g. nnunet_3d_250")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--table", default="runs", help="where the coverage CSV goes (copied to results/tables)")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    args = ap.parse_args()

    cases = pd.read_csv(args.cases)
    rows = []
    for r in cases[(cases.role == "test") & cases.positive].itertuples():
        ref_img = sitk.ReadImage(os.path.join(LABELS, f"{r.case}.nii.gz"))
        pred_img = sitk.ReadImage(os.path.join(args.pred, f"{r.case}.nii.gz"))
        if not on_same_grid(ref_img, pred_img):
            raise ValueError(f"{r.case}: prediction is not on the label's grid")
        ref, pred = sitk.GetArrayFromImage(ref_img) > 0, sitk.GetArrayFromImage(pred_img) > 0
        voxel_ml = float(np.prod(ref_img.GetSpacing())) / 1000.0
        h, w = ref.shape[1:]

        ref_prompts, _ = lesion_prompts(ref, voxel_ml)
        for tag, zrange in (("inbox2d", False), ("inbox3d", True)):
            out_dir = os.path.join(args.runs, f"{args.name}_{tag}", "pred")
            os.makedirs(out_dir, exist_ok=True)
            out = sitk.GetImageFromArray((pred & box_region(ref_prompts, ref.shape, zrange)).astype(np.uint8))
            out.CopyInformation(ref_img)
            sitk.WriteImage(out, os.path.join(out_dir, f"{r.case}.nii.gz"), True)

        proposals, _ = lesion_prompts(pred, voxel_ml)
        grown = [(z, grow_box(box, GROW, h, w), lo, hi) for z, box, lo, hi in proposals]
        n_ref = ref.sum()
        rows.append({"case": r.case, "subject_key": r.subject_key, "ref_ml": float(n_ref * voxel_ml),
                     "nnunet_dice": float(dice(pred, ref)), "n_proposals": len(proposals),
                     "coverage": float((ref & box_region(proposals, ref.shape, True)).sum() / n_ref),
                     "coverage_grown25": float((ref & box_region(grown, ref.shape, True)).sum() / n_ref)})
        print(f"  {r.case} {r.subject_key:<16} proposals={len(proposals)} "
              f"coverage={rows[-1]['coverage']:.2f} grown={rows[-1]['coverage_grown25']:.2f}", flush=True)

    out = os.path.join(args.table, f"proposal_coverage_{args.name}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
