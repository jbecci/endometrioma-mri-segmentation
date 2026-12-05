#!/usr/bin/env python3
"""
Draw nested training subsets (5, 10, 20 lesions, 3 seeds) for the limited-label experiments.

    python src/make_subsets.py
    python src/make_subsets.py --matched-negatives
"""

import argparse

import numpy as np
import pandas as pd

SIZES = (5, 10, 20, 31)
SEEDS = (0, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="results/tables/cases.csv")
    ap.add_argument("--matched-negatives", action="store_true",
                    help="n no-lesion scans per subset instead of all 54")
    ap.add_argument("--out")
    args = ap.parse_args()
    out = args.out or ("results/tables/subsets_negmatched.csv" if args.matched_negatives
                       else "results/tables/subsets.csv")

    cases = pd.read_csv(args.cases)
    train = cases[cases.role == "train"]
    pos, neg = train[train.positive], train[~train.positive]
    share = pos.dataset.value_counts() / len(pos)

    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = {d: g.case.to_numpy()[rng.permutation(len(g))] for d, g in pos.groupby("dataset")}
        neg_order = neg.case.to_numpy()[np.random.default_rng(100 + seed).permutation(len(neg))]
        for n in SIZES:
            n_d2 = int(round(n * share["D2_TCPW"]))
            take = list(order["D1_MHS"][:n - n_d2]) + list(order["D2_TCPW"][:n_d2])
            negs = list(neg_order[:n]) if args.matched_negatives else list(neg.case)
            for case in take + negs:
                rows.append({"seed": seed, "n": n, "case": case})

    df = pd.DataFrame(rows).merge(cases[["case", "subject_key", "positive"]], on="case")
    df.to_csv(out, index=False)

    for seed in SEEDS:
        for n in SIZES:
            s = df[(df.seed == seed) & (df.n == n) & df.positive]
            print(f"  seed {seed}  n={n:>2}  " + " ".join(s.subject_key.str.split("/").str[1]) if n <= 10
                  else f"  seed {seed}  n={n:>2}  ({len(s)} lesions, {int((~df[(df.seed == seed) & (df.n == n)].positive).sum())} no-lesion)")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
