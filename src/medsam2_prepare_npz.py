#!/usr/bin/env python3
"""
Write training lesions as MedSAM2 NPZ volumes for fine-tuning.

    python src/medsam2_prepare_npz.py --out <dir>
    python src/medsam2_prepare_npz.py --out <dir> --n 5 --seed 0
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from medsam2_infer import MIN_LESION_ML, to_uint8

DATA = "derived/Dataset501_Endometrioma"
MIN_SLICES = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="results/tables/cases.csv")
    ap.add_argument("--subsets", default="results/tables/subsets.csv")
    ap.add_argument("--n", type=int, help="sweep size; omit for all training lesions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-only", action="store_true", help="leave out the validation lesions")
    ap.add_argument("--val-split", default="results/tables/val_split.csv")
    args = ap.parse_args()

    cases = pd.read_csv(args.cases)
    if args.n:
        s = pd.read_csv(args.subsets)
        chosen = s[(s.n == args.n) & (s.seed == args.seed) & s.positive].case
    else:
        chosen = cases[(cases.role == "train") & cases.positive].case
    if args.fit_only:
        v = pd.read_csv(args.val_split)
        chosen = chosen[chosen.isin(v[v.part == "fit"].case)]
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    for case in sorted(chosen):
        image = sitk.ReadImage(f"{DATA}/imagesTr/{case}_0000.nii.gz")
        vol = sitk.GetArrayFromImage(image).astype(np.float32)
        ref = sitk.GetArrayFromImage(sitk.ReadImage(f"{DATA}/labelsTr/{case}.nii.gz")) > 0

        voxel_ml = float(np.prod(image.GetSpacing())) / 1000.0
        comps, n = ndimage.label(ref)
        gts = np.zeros(ref.shape, np.uint8)
        k = 0
        for c in range(1, n + 1):
            if (comps == c).sum() * voxel_ml >= MIN_LESION_ML:
                k += 1
                gts[comps == c] = k

        zs = np.nonzero(gts.any((1, 2)))[0]
        lo, hi = int(zs.min()), int(zs.max()) + 1
        while hi - lo < MIN_SLICES:
            lo, hi = max(0, lo - 1), min(len(vol), hi + 1)
        np.savez_compressed(os.path.join(out, f"{case}.npz"),
                            imgs=to_uint8(vol)[lo:hi], gts=gts[lo:hi])
        print(f"  {case}  slices {lo}-{hi - 1} of {len(vol)}  lesion pieces={k}", flush=True)

    print(f"\nWrote {len(chosen)} NPZ files to {out}")


if __name__ == "__main__":
    main()
