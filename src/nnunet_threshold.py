#!/usr/bin/env python3
"""
nnU-Net masks at lower probability thresholds (0.3, 0.1, 0.05).

    python src/nnunet_threshold.py --prob runs/nnunet_3d_250/prob --out runs
"""

import argparse
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

THRESHOLDS = (0.3, 0.1, 0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob", required=True, help="directory of nnU-Net ENDO_xxx.npz probabilities")
    ap.add_argument("--out", required=True, help="parent directory for one <name>_tNN/pred per threshold")
    ap.add_argument("--name", default="nnunet_3d_250")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    args = ap.parse_args()

    cases = pd.read_csv(args.cases)
    for r in cases[cases.role == "test"].itertuples():
        ref = sitk.ReadImage(os.path.join(args.prob, f"{r.case}.nii.gz"))
        p = np.load(os.path.join(args.prob, f"{r.case}.npz"))["probabilities"][1]
        assert p.shape == sitk.GetArrayFromImage(ref).shape, r.case
        for t in THRESHOLDS:
            pred = os.path.join(args.out, f"{args.name}_t{round(t * 100):02d}", "pred")
            os.makedirs(pred, exist_ok=True)
            out = sitk.GetImageFromArray((p > t).astype(np.uint8))
            out.CopyInformation(ref)
            sitk.WriteImage(out, os.path.join(pred, f"{r.case}.nii.gz"), True)
        print(f"  {r.case} {r.subject_key}", flush=True)


if __name__ == "__main__":
    main()
