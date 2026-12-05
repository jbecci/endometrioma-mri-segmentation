#!/usr/bin/env python3
"""
Build the paper's tables from the per-case results.

    python src/report_tables.py
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import bootstrap_ci

EVAL = "results/eval"
FT = "ft_dec_all_m4_ep10"

MAIN = [
    ("box given", "MedSAM2 zero-shot, 2D box", "medsam2_zeroshot_box"),
    ("box given", "MedSAM2 zero-shot, 3D box", "medsam2_zeroshot_box3d"),
    ("box given", "MedSAM2 fine-tuned, 2D box", f"medsam2_{FT}_ref_box"),
    ("box given", "MedSAM2 fine-tuned, 3D box", f"medsam2_{FT}_ref_box3d"),
    ("automatic", "nnU-Net", "nnunet_3d_250"),
    ("automatic", "nnU-Net boxes -> MedSAM2 zero-shot", "medsam2_auto_nnunet_box3d"),
    ("automatic", "nnU-Net boxes -> MedSAM2 fine-tuned", f"medsam2_{FT}_auto_box3d"),
    ("matched input", "nnU-Net kept inside the 2D box", "nnunet_3d_250_inbox2d"),
    ("matched input", "nnU-Net kept inside the 3D box", "nnunet_3d_250_inbox3d"),
    ("matched input", "Vanilla SAM2 zero-shot, 2D box", "sam2_vanilla_ref_box"),
    ("matched input", "Vanilla SAM2 zero-shot, 3D box", "sam2_vanilla_ref_box3d"),
    ("matched input", "nnU-Net boxes +25% -> MedSAM2 zero-shot", "medsam2_zeroshot_auto_3d_250_grow25_box3d"),
    ("matched input", "nnU-Net boxes +25% -> MedSAM2 fine-tuned", f"medsam2_{FT}_auto_3d_250_grow25_box3d"),
    ("matched input", "MedSAM2 zero-shot, whole-image box", "medsam2_zeroshot_wholeimage"),
    ("matched input", "MedSAM2 fine-tuned, whole-image box", f"medsam2_{FT}_wholeimage"),
    ("1000 epochs", "nnU-Net, 1000 epochs", "nnunet_3d_1000"),
    ("1000 epochs", "nnU-Net (1000) boxes -> MedSAM2 zero-shot", "medsam2_zeroshot_auto_3d_1000_box3d"),
    ("1000 epochs", "nnU-Net (1000) boxes -> MedSAM2 fine-tuned", f"medsam2_{FT}_auto_3d_1000_box3d"),
    ("1000 epochs", "nnU-Net (1000) kept inside the 2D box", "nnunet_3d_1000_inbox2d"),
    ("1000 epochs", "nnU-Net (1000) kept inside the 3D box", "nnunet_3d_1000_inbox3d"),
    ("1000 epochs", "nnU-Net (1000) boxes +25% -> MedSAM2 zero-shot", "medsam2_zeroshot_auto_3d_1000_grow25_box3d"),
    ("1000 epochs", "nnU-Net (1000) boxes +25% -> MedSAM2 fine-tuned",
     f"medsam2_{FT}_auto_3d_1000_grow25_box3d"),
    ("threshold", "nnU-Net, p > 0.3", "nnunet_3d_250_t30"),
    ("threshold", "nnU-Net, p > 0.1", "nnunet_3d_250_t10"),
    ("threshold", "nnU-Net, p > 0.05", "nnunet_3d_250_t05"),
    ("threshold", "p > 0.3 -> MedSAM2 zero-shot", "medsam2_zeroshot_auto_t30_box3d"),
    ("threshold", "p > 0.1 -> MedSAM2 zero-shot", "medsam2_zeroshot_auto_t10_box3d"),
    ("threshold", "p > 0.05 -> MedSAM2 zero-shot", "medsam2_zeroshot_auto_t05_box3d"),
    ("threshold", "p > 0.05 -> MedSAM2 fine-tuned", f"medsam2_{FT}_auto_t05_box3d"),
    ("T2 cases", "nnU-Net, T1FS (all 31 lesions)", "nnunet_3d_250_on_t2cases"),
    ("T2 cases", "nnU-Net, T1FS control", "nnunet_3d_250_t2cases"),
    ("T2 cases", "nnU-Net, T1FS + T2", "nnunet_3d_250_t1t2"),
    ("training pool", "MedSAM2 zero-shot, 2D box", "medsam2_zeroshot_allpos_ref_box_trainpool"),
    ("training pool", "MedSAM2 zero-shot, 3D box", "medsam2_zeroshot_allpos_ref_box3d_trainpool"),
    ("training pool", "Vanilla SAM2 zero-shot, 2D box", "sam2_vanilla_allpos_ref_box_trainpool"),
    ("training pool", "Vanilla SAM2 zero-shot, 3D box", "sam2_vanilla_allpos_ref_box3d_trainpool"),
    ("matched input", "Vanilla SAM2 at 512 px, 2D box", "sam2_vanilla512_ref_box"),
    ("matched input", "Vanilla SAM2 at 512 px, 3D box", "sam2_vanilla512_ref_box3d"),
    ("automatic", "nnU-Net, 5-fold ensemble", "nnunet_3d_250_ens5"),
    ("box given", "nnInteractive zero-shot, 2D box", "nninteractive_ref_box"),
    ("training pool", "nnInteractive zero-shot, 2D box", "nninteractive_allpos_ref_box_trainpool"),
]


def cases(run):
    return pd.read_csv(os.path.join(EVAL, f"{run}_cases.csv"))


def lesion_dice(run):
    d = cases(run)
    return d[d.positive].set_index("subject_key").dice


def all_lesions(run):
    """Per-lesion Dice on all 43 lesion cases: the run's test and training-pool scorings."""
    return pd.concat([lesion_dice(f"{run}_test"), lesion_dice(f"{run}_trainpool")])


def row(group, label, run):
    d = cases(run)
    pos, neg = d[d.positive], d[~d.positive]
    lo, hi = bootstrap_ci(pos.dice)
    found = pos.dice >= 0.5
    return {"group": group, "model": label, "run": run, "lesions": len(pos),
            "dice_mean": pos.dice.mean(), "ci_lo": lo, "ci_hi": hi, "dice_median": pos.dice.median(),
            "found": int(found.sum()), "no_overlap": int((pos.dice == 0).sum()),
            "empty": int(pos.missed.sum()),
            "hd95_median_found_mm": pos.hd95_mm[found].median(),
            "negatives": len(neg),
            "negatives_with_fp": int(neg.any_fp.astype(str).eq("True").sum()) if len(neg) else None,
            "fp_ml_total": neg.fp_ml.sum() if len(neg) else None,
            "pred_ml_no_overlap": pos.pred_ml[pos.dice == 0].sum()}


def sweep():
    rows = []
    specs = [("MedSAM2 fine-tuned, 2D box", "medsam2_ft_dec_n{n}_s{s}_m4_ep10_ref_box", (5, 10, 20)),
             ("MedSAM2 fine-tuned, 3D box", "medsam2_ft_dec_n{n}_s{s}_m4_ep10_ref_box3d", (5, 10, 20)),
             ("nnU-Net, all 54 no-lesion scans", "nnunet_3d_250_n{n}_s{s}", (5,)),
             ("nnU-Net, n no-lesion scans", "nnunet_3d_250_n{n}_s{s}_negmatched", (5,))]
    for label, pattern, sizes in specs:
        for n in sizes:
            per_seed = [row("sweep", label, pattern.format(n=n, s=s)) for s in (0, 1, 2)]
            means = [r["dice_mean"] for r in per_seed]
            rows.append({"model": label, "lesions_trained": n, "seeds": 3, "dice_mean": np.mean(means),
                         "dice_min_seed": min(means), "dice_max_seed": max(means),
                         "found_mean": np.mean([r["found"] for r in per_seed]),
                         "no_overlap_mean": np.mean([r["no_overlap"] for r in per_seed])})
    return pd.DataFrame(rows)


def paired(label, a, b):
    """a, b: per-lesion Dice Series indexed by lesion. Positive diff = a better."""
    a, b = a.align(b, join="inner")
    diff = a - b
    lo, hi = bootstrap_ci(diff)
    return {"comparison": label, "lesions": len(diff), "mean_a": a.mean(), "mean_b": b.mean(),
            "diff": diff.mean(), "ci_lo": lo, "ci_hi": hi, "a_better": int((diff > 0).sum()),
            "b_better": int((diff < 0).sum()), "ci_excludes_0": bool(lo > 0 or hi < 0)}


def paired_table():
    rows = [
        paired("given 3D box -> MedSAM2 zero-shot vs nnU-Net",
               lesion_dice("medsam2_zeroshot_box3d"), lesion_dice("nnunet_3d_250")),
        paired("fine-tuned vs zero-shot, 3D box", lesion_dice(f"medsam2_{FT}_ref_box3d"),
               lesion_dice("medsam2_zeroshot_box3d")),
        paired("fine-tuned vs zero-shot, 2D box", lesion_dice(f"medsam2_{FT}_ref_box"),
               lesion_dice("medsam2_zeroshot_box")),
        paired("nnU-Net boxes -> MedSAM2 zero-shot vs nnU-Net",
               lesion_dice("medsam2_auto_nnunet_box3d"), lesion_dice("nnunet_3d_250")),
        paired("same 2D box: MedSAM2 zero-shot vs nnU-Net kept inside it",
               lesion_dice("medsam2_zeroshot_box"), lesion_dice("nnunet_3d_250_inbox2d")),
        paired("same 3D box: MedSAM2 zero-shot vs nnU-Net kept inside it",
               lesion_dice("medsam2_zeroshot_box3d"), lesion_dice("nnunet_3d_250_inbox3d")),
        paired("2D box: MedSAM2 zero-shot vs vanilla SAM2",
               lesion_dice("medsam2_zeroshot_box"), lesion_dice("sam2_vanilla_ref_box")),
        paired("3D box: MedSAM2 zero-shot vs vanilla SAM2",
               lesion_dice("medsam2_zeroshot_box3d"), lesion_dice("sam2_vanilla_ref_box3d")),
        paired("nnU-Net boxes +25% vs as-is -> MedSAM2 zero-shot",
               lesion_dice("medsam2_zeroshot_auto_3d_250_grow25_box3d"), lesion_dice("medsam2_auto_nnunet_box3d")),
        paired("nnU-Net boxes +25% vs as-is -> MedSAM2 fine-tuned",
               lesion_dice(f"medsam2_{FT}_auto_3d_250_grow25_box3d"), lesion_dice(f"medsam2_{FT}_auto_box3d")),
        paired("nnU-Net 1000 vs 250 epochs", lesion_dice("nnunet_3d_1000"), lesion_dice("nnunet_3d_250")),
        paired("same 2D box: MedSAM2 zero-shot vs nnU-Net (1000) kept inside it",
               lesion_dice("medsam2_zeroshot_box"), lesion_dice("nnunet_3d_1000_inbox2d")),
        paired("same 3D box: MedSAM2 zero-shot vs nnU-Net (1000) kept inside it",
               lesion_dice("medsam2_zeroshot_box3d"), lesion_dice("nnunet_3d_1000_inbox3d")),
        paired("nnU-Net (1000) boxes -> MedSAM2 zero-shot vs nnU-Net (1000)",
               lesion_dice("medsam2_zeroshot_auto_3d_1000_box3d"), lesion_dice("nnunet_3d_1000")),
        paired("p > 0.05 -> MedSAM2 zero-shot vs nnU-Net",
               lesion_dice("medsam2_zeroshot_auto_t05_box3d"), lesion_dice("nnunet_3d_250")),
        paired("T1FS + T2 vs T1FS control (same cases)",
               lesion_dice("nnunet_3d_250_t1t2"), lesion_dice("nnunet_3d_250_t2cases")),
    ]
    for box in ("box", "box3d"):
        mode = "2D" if box == "box" else "3D"
        a, b = all_lesions(f"medsam2_zeroshot_allpos_ref_{box}"), all_lesions(f"sam2_vanilla_allpos_ref_{box}")
        rows.append(paired(f"{mode} box, all 43 lesions: MedSAM2 zero-shot vs vanilla SAM2", a, b))
        d2 = a.index.str.startswith("D2")
        rows.append(paired(f"{mode} box, the 8 D2 lesions: MedSAM2 zero-shot vs vanilla SAM2", a[d2], b[d2]))
        rows.append(paired(f"{mode} box: MedSAM2 zero-shot vs vanilla SAM2 at 512 px",
                           lesion_dice(f"medsam2_zeroshot_{box}"), lesion_dice(f"sam2_vanilla512_ref_{box}")))
    margin = pd.read_csv("results/tables/box_robustness_margin.csv")
    per = margin.groupby(["model", "perturbation", "subject_key"]).dice.mean()
    for pert in ("clean", "grow25", "grow50"):
        rows.append(paired(f"validation, 3D box {pert}: 4 px vs 0 px margin (epoch 10)",
                           per["val_m4_ep10"][pert], per["val_m0_ep10"][pert]))
        for m in ("val_m0_ep10", "val_m4_ep10"):
            rows.append(paired(f"validation, 3D box {pert}: {m} vs zero-shot", per[m][pert], per["zeroshot"][pert]))
    robustness = {
        "3D": (pd.concat([pd.read_csv("results/tables/box_robustness.csv"),
                          pd.read_csv("results/tables/box_robustness_sweep.csv")]),
               ("clean", "shift10", "shift20", "grow25", "grow50", "shrink10", "z_in2", "z_out2")),
        "2D": (pd.read_csv("results/tables/box_robustness_2d.csv"),
               ("clean", "shift10", "shift20", "grow25", "grow50", "shrink10", "key25", "key75")),
    }
    for mode, (rob, perts) in robustness.items():
        per = rob.groupby(["model", "perturbation", "subject_key"]).dice.mean()
        for pert in perts:
            zs = per["zeroshot"][pert]
            n5 = pd.concat([per[f"ft_dec_n5_s{s}_m4_ep10"][pert] for s in (0, 1, 2)], axis=1).mean(axis=1)
            rows.append(paired(f"{mode} box {pert}: fine-tuned (31) vs zero-shot", per[FT][pert], zs))
            rows.append(paired(f"{mode} box {pert}: fine-tuned (5, mean of 3 seeds) vs zero-shot", n5, zs))
    rows.append(paired("nnU-Net 5-fold ensemble vs single model (250 epochs)",
                       lesion_dice("nnunet_3d_250_ens5"), lesion_dice("nnunet_3d_250")))
    nni, nni43 = lesion_dice("nninteractive_ref_box"), all_lesions("nninteractive_allpos_ref_box")
    for label, test_run, all_run in (("MedSAM2 zero-shot, 2D box", "medsam2_zeroshot_box",
                                      "medsam2_zeroshot_allpos_ref_box"),
                                     ("vanilla SAM2, 2D box", "sam2_vanilla_ref_box", "sam2_vanilla_allpos_ref_box"),
                                     ("MedSAM2 zero-shot, 3D box", "medsam2_zeroshot_box3d",
                                      "medsam2_zeroshot_allpos_ref_box3d"),
                                     ("vanilla SAM2, 3D box", "sam2_vanilla_ref_box3d", "sam2_vanilla_allpos_ref_box3d")):
        rows.append(paired(f"nnInteractive (2D box) vs {label}", nni, lesion_dice(test_run)))
        rows.append(paired(f"all 43 lesions: nnInteractive (2D box) vs {label}", nni43, all_lesions(all_run)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/tables")
    args = ap.parse_args()
    tables = {"report_main": pd.DataFrame([row(*m) for m in MAIN]),
              "report_sweep": sweep(),
              "report_paired": paired_table()}
    pd.set_option("display.width", 220)
    for name, t in tables.items():
        path = os.path.join(args.outdir, f"{name}.csv")
        t.to_csv(path, index=False, float_format="%.4f")
        print(f"\n{name}  ->  {path}")
        print(t.drop(columns=["run"], errors="ignore").to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
