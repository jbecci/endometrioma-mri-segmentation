#!/usr/bin/env python3
"""
Paper figures: Figure 1 (overlays) and Figure 2 (box robustness).

    python src/figures.py --outdir results/figures
"""

import argparse
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.lines import Line2D

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8983"
SURFACE = "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": INK3, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 10, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e5e4df", "grid.linewidth": 0.7,
})

NNUNET, ZEROSHOT, FINETUNED = "#2a78d6", "#eb6834", "#1baf7a"
EVAL = "results/eval"
DATA = "derived/Dataset501_Endometrioma"
FT = "ft_dec_all_m4_ep10"


def cases(run):
    d = pd.read_csv(os.path.join(EVAL, f"{run}_cases.csv"))
    return d[d.positive].assign(lesion=lambda x: x.subject_key.str.split("/").str[1]).set_index("lesion")


def save(fig, out):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out}.png")


def fig_robustness(out):
    d = pd.concat([pd.read_csv("results/tables/box_robustness.csv"),
                   pd.read_csv("results/tables/box_robustness_sweep.csv")])
    per = d.groupby(["model", "perturbation", "case"]).dice.mean().groupby(["model", "perturbation"]).mean()
    labels = {"clean": "Accurate box", "shift10": "Shifted 10%", "shift20": "Shifted 20%",
              "grow25": "25% too large", "grow50": "50% too large", "shrink10": "10% too small",
              "z_in2": "Slice range 2 short", "z_out2": "Slice range 2 long"}
    order = list(labels)
    n5 = pd.DataFrame({s: per[f"ft_dec_n5_s{s}_m4_ep10"] for s in (0, 1, 2)}).loc[order]
    fig, ax = plt.subplots(figsize=(2.7, 2.7))
    y = np.arange(len(order))[::-1]
    ax.hlines(y, n5.min(axis=1), n5.max(axis=1), color=FINETUNED, linewidth=3, alpha=0.35, zorder=2)
    for vals, label, c, m, filled, dy in (
            (per["zeroshot"].loc[order], "MedSAM2 zero-shot", ZEROSHOT, "o", True, 0),
            (n5.mean(axis=1), "Fine-tuned on 5 lesions (mean of 3 seeds, bar = range)", FINETUNED, "o", True, 0),
            (per[FT].loc[order], "Fine-tuned on 31 lesions", FINETUNED, "D", False, 0)):
        ax.scatter(vals, y + dy, s=30, marker=m, color=c if filled else SURFACE, edgecolors=c, linewidths=1.4,
                   zorder=4, label=label)
    for yy, k in zip(y, order):
        gap = n5.mean(axis=1)[k] - per["zeroshot"][k]
        if gap > 0.1:
            ax.annotate(f"+{gap:.2f}", (max(n5.max(axis=1)[k], per[FT][k]) + 0.02, yy), va="center",
                        fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[k] for k in order], fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean Dice, 12 test lesions (3D box)", fontsize=8)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.2, -0.17), frameon=False, fontsize=7)
    save(fig, out)


def overlay_panel(ax, img, ref, pred, color, title, dice):
    ax.imshow(img, cmap="gray", interpolation="nearest")
    if pred is not None:
        ax.imshow(np.ma.masked_where(~pred, pred), cmap=plt.matplotlib.colors.ListedColormap([color]),
                  alpha=0.45, interpolation="nearest")
        if pred.any():
            ax.contour(pred, levels=[0.5], colors=[color], linewidths=1.4)
    ax.contour(ref, levels=[0.5], colors=["white"], linewidths=1.1, linestyles="dashed")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8.5, color=INK)
    if dice is not None:
        ax.text(0.03, 0.04, f"Dice {dice:.2f}", transform=ax.transAxes, fontsize=8, color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.55, lw=0))


def fig_overlays(out):
    lesions = ["D1-024", "D1-041", "D1-045", "D1-007"]
    notes = {"D1-024": "all succeed", "D1-041": "nnU-Net finds only part",
             "D1-045": "nnU-Net misses it", "D1-007": "1.36 L lesion, nnU-Net misses it"}
    columns = [(None, "T1FS + reference", None),
               ("nnunet_3d_250", "nnU-Net alone", NNUNET),
               ("medsam2_zeroshot_auto_t05_box3d", "nnU-Net boxes → MedSAM2", ZEROSHOT),
               ("medsam2_zeroshot_box3d", "Given box → MedSAM2", ZEROSHOT)]
    ids = pd.read_csv("results/tables/cases.csv").assign(lesion=lambda x: x.subject_key.str.split("/").str[1])
    fig, axes = plt.subplots(len(lesions), len(columns), figsize=(7.2, 7.6))
    for row, lesion in enumerate(lesions):
        case = ids.set_index("lesion").case[lesion]
        vol = sitk.GetArrayFromImage(sitk.ReadImage(f"{DATA}/imagesTs/{case}_0000.nii.gz")).astype(float)
        ref = sitk.GetArrayFromImage(sitk.ReadImage(f"{DATA}/labelsTs/{case}.nii.gz")) > 0
        z = int(np.argmax(ref.sum((1, 2))))
        ys, xs = np.nonzero(ref[z])
        half = max(np.ptp(ys), np.ptp(xs)) * 0.9 + 25
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        sl = (slice(int(max(0, cy - half)), int(min(vol.shape[1], cy + half))),
              slice(int(max(0, cx - half)), int(min(vol.shape[2], cx + half))))
        lo, hi = np.percentile(vol[z], [0.5, 99.5])
        img = np.clip((vol[z] - lo) / (hi - lo), 0, 1)[sl]
        for col, (run, title, color) in enumerate(columns):
            ax = axes[row, col]
            pred = dice = None
            if run:
                pred = (sitk.GetArrayFromImage(sitk.ReadImage(f"runs/{run}/pred/{case}.nii.gz")) > 0)[z][sl]
                dice = cases(run).dice[lesion]
            overlay_panel(ax, img, ref[z][sl], pred, color, title if row == 0 else None, dice)
        axes[row, 0].set_ylabel(f"{lesion}\n{notes[lesion]}", fontsize=8.5, color=INK, labelpad=6)
    handles = [Line2D([], [], color="white", markeredgecolor=INK3, linestyle="--", label="merged reference"),
               Line2D([], [], color=NNUNET, linewidth=6, alpha=0.6, label="nnU-Net"),
               Line2D([], [], color=ZEROSHOT, linewidth=6, alpha=0.6, label="MedSAM2 zero-shot")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
                     bbox_to_anchor=(0.5, -0.01))
    leg.get_lines()[0].set_color(INK3)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--skip-overlays", action="store_true", help="for a machine without the images")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    print("Figures:")
    fig_robustness(os.path.join(args.outdir, "fig2_box_robustness"))
    if not args.skip_overlays:
        fig_overlays(os.path.join(args.outdir, "fig1_overlays"))


if __name__ == "__main__":
    main()
