#!/usr/bin/env python3
"""
MedSAM2 with shifted, resized and slice-range-perturbed reference boxes.

    python src/medsam2_robustness.py --medsam2 <MedSAM2 repo> --out runs/box_robustness.csv --model zeroshot
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from medsam2_infer import CHECKPOINT, CONFIG, IMAGES, LABELS, lesion_prompts, segment, to_frames, to_uint8
from metrics import dice

DIAGONALS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def perturbations(two_d=False):
    yield "clean", None, {}
    for s in (0.1, 0.2):
        for dx, dy in DIAGONALS:
            yield f"shift{round(s * 100)}", f"{dx:+d}{dy:+d}", {"shift": (dx * s, dy * s)}
    for name, f in (("grow25", 1.25), ("grow50", 1.5), ("shrink10", 0.9)):
        yield name, None, {"scale": f}
    if two_d:
        yield "key25", None, {"key": 0.25}
        yield "key75", None, {"key": 0.75}
    else:
        yield "z_in2", None, {"dz": -2}
        yield "z_out2", None, {"dz": 2}


def perturb(prompt, shape, shift=(0.0, 0.0), scale=1.0, dz=0):
    z, box, z_lo, z_hi = prompt
    d, h, w = shape
    x0, y0, x1, y1 = box.astype(float)
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2 + shift[0] * bw, (y0 + y1) / 2 + shift[1] * bh
    bw, bh = bw * scale, bh * scale
    box = np.array([max(0, cx - bw / 2), max(0, cy - bh / 2), min(w - 1, cx + bw / 2), min(h - 1, cy + bh / 2)])
    z_lo, z_hi = min(z, max(0, z_lo - dz)), max(z, min(d - 1, z_hi + dz))
    return z, np.round(box).astype(int), z_lo, z_hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medsam2", required=True, help="path to the MedSAM2 repo clone")
    ap.add_argument("--out", required=True, help="CSV of Dice per model, perturbation and lesion case")
    ap.add_argument("--model", action="append", required=True,
                    help="`zeroshot`, or name=checkpoint for a fine-tuned model; repeatable")
    ap.add_argument("--2d", dest="two_d", action="store_true",
                    help="2D box on one slice, propagated to the volume edges (no slice range)")
    ap.add_argument("--only", help="CSV with a `case` column: run these lesion cases instead of the test set "
                                   "(e.g. the validation lesions, for the matched-margin ablation)")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    args = ap.parse_args()
    n_pert = len(list(perturbations(args.two_d)))

    torch.manual_seed(0)
    medsam2 = os.path.abspath(os.path.expanduser(args.medsam2))
    sys.path.insert(0, medsam2)
    from sam2.build_sam import build_sam2_video_predictor_npz

    cases = pd.read_csv(args.cases)
    if args.only:
        test = cases[cases.case.isin(pd.read_csv(args.only).case) & cases.positive]
    else:
        test = cases[(cases.role == "test") & cases.positive]
    rows = []
    for spec in args.model:
        name, _, ckpt = spec.partition("=")
        ckpt = os.path.abspath(os.path.expanduser(ckpt)) if ckpt else os.path.join(medsam2, CHECKPOINT)
        predictor = build_sam2_video_predictor_npz(CONFIG, ckpt)
        for r in test.itertuples():
            images, labels = (IMAGES, LABELS) if r.role == "test" else \
                (IMAGES.replace("imagesTs", "imagesTr"), LABELS.replace("labelsTs", "labelsTr"))
            image = sitk.ReadImage(os.path.join(images, f"{r.case}_0000.nii.gz"))
            ref = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(labels, f"{r.case}.nii.gz"))) > 0
            vol = sitk.GetArrayFromImage(image).astype(np.float32)
            frames = to_frames(to_uint8(vol))
            voxel_ml = float(np.prod(image.GetSpacing())) / 1000.0
            prompts, _ = lesion_prompts(ref, voxel_ml)
            for pert, direction, kw in perturbations(args.two_d):
                if "key" in kw:
                    moved, _ = lesion_prompts(ref, voxel_ml, key_quantile=kw["key"])
                else:
                    moved = [perturb(p, vol.shape, **kw) for p in prompts]
                seg = segment(predictor, frames, vol.shape[1], vol.shape[2], moved, zrange=not args.two_d)
                rows.append({"model": name, "perturbation": pert, "direction": direction, "case": r.case,
                             "subject_key": r.subject_key, "dice": float(dice(seg > 0, ref))})
            print(f"  {name} {r.case} {r.subject_key:<16} clean {rows[-n_pert]['dice']:.3f}", flush=True)
            del frames
            torch.cuda.empty_cache()
        del predictor
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
