#!/usr/bin/env python3
"""
Make the patient-level train/test split, stratified by dataset and lesion volume.

    python src/make_split.py --root UT-EndoMRI
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resample import load_mask
from utendomri import inventory

SEED = 0
TEST_FRACTION = 0.28
TEST_NEGATIVES = {"D1_MHS": 3, "D2_TCPW": 3}

EXCLUDED_MASKS = {
    "D2_TCPW/D2-008/D2-008_em.nii.gz": "over a dark midline structure on T1FS, likely misplaced",
    "D1_MHS/D1-036/D1-036_em_r3.nii.gz": "on intermediate, not bright, tissue on T1FS",
}


def lesion_ml(path):
    m = load_mask(path)
    return float((sitk.GetArrayFromImage(m) > 0).sum() * np.prod(m.GetSpacing()) / 1000.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/tables/split.csv")
    args = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    recs = inventory(root)

    subjects = {}
    for r in recs:
        s = subjects.setdefault(r["subject_key"], {"dataset": r["dataset"], "t1fs": False, "em": []})
        if not r["is_label"] and r["sequence"] == "T1FS":
            s["t1fs"] = True
        if r["structure"] == "endometrioma" and r["rel"] not in EXCLUDED_MASKS:
            s["em"].append(r["rel"])

    rows = []
    for key, s in sorted(subjects.items()):
        n_excluded = sum(1 for m in EXCLUDED_MASKS if m.startswith(key + "/"))
        row = {"subject_key": key, "dataset": s["dataset"], "positive": bool(s["em"]),
               "n_raters": len(s["em"]), "lesion_ml": np.nan, "masks": ";".join(sorted(s["em"])),
               "role": None, "note": ""}
        if not s["t1fs"]:
            row.update(role="excluded", note="no T1FS image")
        elif not s["em"] and n_excluded:
            row.update(role="excluded", note="only endometrioma mask failed alignment")
        else:
            if s["em"]:
                row["lesion_ml"] = float(np.mean([lesion_ml(os.path.join(root, m)) for m in s["em"]]))
            if n_excluded:
                row["note"] = f"{n_excluded} mask(s) excluded after alignment check"
        rows.append(row)
    df = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    live = df.role.isna()
    for ds, g in df[live & df.positive].groupby("dataset"):
        g = g.sort_values(["lesion_ml", "subject_key"])
        n_test = max(1, int(round(len(g) * TEST_FRACTION)))
        for bin_ in np.array_split(g.index.to_numpy(), n_test):
            df.loc[rng.choice(bin_), "role"] = "test"
    for ds, n in TEST_NEGATIVES.items():
        pool = df[live & ~df.positive & (df.dataset == ds)].sort_values("subject_key").index.to_numpy()
        df.loc[rng.choice(pool, size=n, replace=False), "role"] = "test"
    df.loc[df.role.isna(), "role"] = "train"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    bar = "=" * 76
    print(f"\n{bar}\n  ENDOMETRIOMA SPLIT  (seed {SEED})\n{bar}")
    kept = df[df.role != "excluded"]
    print(pd.crosstab([kept.role, kept.positive.map({True: "positive", False: "negative"})],
                      kept.dataset, margins=True).to_string())
    print(f"\n  excluded subjects: {(df.role == 'excluded').sum()}")
    for r in df[df.role == "excluded"].itertuples():
        print(f"    {r.subject_key:<18} {r.note}")

    pos = kept[kept.positive]
    print(f"\n  lesion volume (ml, mean over raters)   median [min, max]")
    for role, g in pos.groupby("role"):
        print(f"    {role:<6} {g.lesion_ml.median():6.1f}  [{g.lesion_ml.min():.1f}, {g.lesion_ml.max():.1f}]"
              f"   multi-rater: {(g.n_raters >= 2).sum()}/{len(g)}")
    print(f"\n  test positives: {', '.join(pos[pos.role == 'test'].subject_key.str.split('/').str[1])}")
    print(f"\nWrote {args.out}\n")


if __name__ == "__main__":
    main()
