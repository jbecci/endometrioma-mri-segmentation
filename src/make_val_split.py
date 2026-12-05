#!/usr/bin/env python3
"""
Hold out 6 training lesions for choosing MedSAM2 fine-tuning settings.

    python src/make_val_split.py
"""

import numpy as np
import pandas as pd

SEED = 0
N_VAL = {"D1_MHS": 5, "D2_TCPW": 1}


def main():
    cases = pd.read_csv("results/tables/cases.csv")
    pos = cases[(cases.role == "train") & cases.positive]
    rng = np.random.default_rng(SEED)
    val = set()
    for d, g in pos.groupby("dataset"):
        val |= set(g.case.to_numpy()[rng.permutation(len(g))][:N_VAL[d]])
    out = pos[["case", "subject_key", "reference_ml"]].assign(
        part=lambda x: np.where(x.case.isin(val), "val", "fit"))
    out.to_csv("results/tables/val_split.csv", index=False)
    print(out[out.part == "val"].to_string(index=False))
    print(f"\n{(out.part == 'fit').sum()} fit, {(out.part == 'val').sum()} val -> results/tables/val_split.csv")


if __name__ == "__main__":
    main()
