#!/usr/bin/env python3
"""
Build the T1FS + T2 dataset and its T1FS-only control on the same cases.

    python src/prepare_t2.py --root UT-EndoMRI
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk

SRC = "derived/Dataset501_Endometrioma"
T2 = "derived/Dataset541_Endometrioma_T1FS_T2"
CONTROL = "derived/Dataset542_Endometrioma_T1FS_T2cases"


def onto(image, reference, interpolator):
    r = sitk.ResampleImageFilter()
    r.SetReferenceImage(reference)
    r.SetInterpolator(interpolator)
    r.SetDefaultPixelValue(0)
    r.SetTransform(sitk.Transform())
    return r.Execute(image)


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="UT-EndoMRI release")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    ap.add_argument("--inventory", default="results/tables/inventory.csv")
    ap.add_argument("--table", default="results/tables/t2_cases.csv")
    args = ap.parse_args()

    cases = pd.read_csv(args.cases)
    inv = pd.read_csv(args.inventory)
    t2_files = inv[~inv.is_label & (inv.sequence == "T2")].groupby("subject_key").rel.min()

    for out in (T2, CONTROL):
        for d in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
            os.makedirs(os.path.join(out, d), exist_ok=True)

    rows = []
    for r in cases[cases.subject_key.isin(t2_files.index)].itertuples():
        tag = "Tr" if r.role == "train" else "Ts"
        t1_path = os.path.join(SRC, f"images{tag}", f"{r.case}_0000.nii.gz")
        label_path = os.path.join(SRC, f"labels{tag}", f"{r.case}.nii.gz")
        t1 = sitk.ReadImage(t1_path)
        t2 = sitk.Cast(sitk.ReadImage(os.path.join(args.root, t2_files[r.subject_key])), sitk.sitkFloat32)
        t2_on_t1 = onto(t2, t1, sitk.sitkLinear)
        fov_img = sitk.Image(t2.GetSize(), sitk.sitkUInt8)
        fov_img.CopyInformation(t2)
        fov = sitk.GetArrayFromImage(onto(fov_img + 1, t1, sitk.sitkNearestNeighbor)) > 0
        lesion = sitk.GetArrayFromImage(sitk.ReadImage(label_path)) > 0

        for out in (T2, CONTROL):
            link(t1_path, os.path.join(out, f"images{tag}", f"{r.case}_0000.nii.gz"))
            link(label_path, os.path.join(out, f"labels{tag}", f"{r.case}.nii.gz"))
        sitk.WriteImage(t2_on_t1, os.path.join(T2, f"images{tag}", f"{r.case}_0001.nii.gz"), True)

        rows.append({"case": r.case, "subject_key": r.subject_key, "role": r.role, "positive": r.positive,
                     "t2": t2_files[r.subject_key], "t2_fov_share": float(fov.mean()),
                     "lesion_in_t2_fov": float(fov[lesion].mean()) if lesion.any() else None})
        print(f"  {r.case} {r.subject_key:<16} T2 covers {fov.mean():.0%} of T1FS"
              + (f", {fov[lesion].mean():.0%} of the lesion" if lesion.any() else ""), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.table, index=False)
    meta = json.load(open(os.path.join(SRC, "dataset.json")))
    n_train = int((df.role == "train").sum())
    for out, channels in ((T2, {"0": "T1FS", "1": "T2"}), (CONTROL, {"0": "T1FS"})):
        json.dump({**meta, "channel_names": channels, "numTraining": n_train},
                  open(os.path.join(out, "dataset.json"), "w"), indent=2)
    for role in ("train", "test"):
        s = df[df.role == role]
        print(f"{role}: {len(s)} cases, {int(s.positive.sum())} with a lesion")
    print(f"Wrote {T2}, {CONTROL}, {args.table}")


if __name__ == "__main__":
    main()
