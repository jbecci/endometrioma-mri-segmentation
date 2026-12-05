#!/usr/bin/env python3
"""
Box-prompted MedSAM2 / SAM2.1 inference on the T1FS volumes.

    python src/medsam2_infer.py --medsam2 <MedSAM2 repo> --out runs/medsam2_zeroshot_box3d/pred --zrange
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resample import on_same_grid

IMAGES = "derived/Dataset501_Endometrioma/imagesTs"
LABELS = "derived/Dataset501_Endometrioma/labelsTs"
CHECKPOINT = "checkpoints/MedSAM2_latest.pt"
CONFIG = "configs/sam2.1_hiera_t512.yaml"
IMAGE_SIZE = 512
BOX_MARGIN_PX = 5
MIN_LESION_ML = 0.1
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


def to_uint8(vol):
    lo, hi = np.percentile(vol, [0.5, 99.5])
    return np.uint8(np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1) * 255)


def to_frames(vol_u8, size=IMAGE_SIZE):
    """(D,H,W) uint8 -> normalised (D,3,size,size) float32 tensor on the GPU."""
    frames = np.stack([np.asarray(Image.fromarray(s).convert("RGB").resize((size, size)))
                       for s in vol_u8]).transpose(0, 3, 1, 2)
    t = torch.from_numpy(frames).float().cuda() / 255.0
    mean = torch.tensor(IMG_MEAN, device="cuda")[:, None, None]
    std = torch.tensor(IMG_STD, device="cuda")[:, None, None]
    return (t - mean) / std


def lesion_prompts(ref, voxel_ml, key_quantile=None):
    """One (key slice, box, first slice, last slice) per 3D connected component of the reference."""
    comps, n = ndimage.label(ref)
    prompts, skipped = [], 0
    for k in range(1, n + 1):
        comp = comps == k
        if comp.sum() * voxel_ml < MIN_LESION_ML:
            skipped += 1
            continue
        zs = np.nonzero(comp.any((1, 2)))[0]
        z = int(np.argmax(comp.sum((1, 2)))) if key_quantile is None else \
            int(zs[int(round(key_quantile * (len(zs) - 1)))])
        ys, xs = np.nonzero(comp[z])
        h, w = comp.shape[1:]
        box = np.array([max(0, xs.min() - BOX_MARGIN_PX), max(0, ys.min() - BOX_MARGIN_PX),
                        min(w - 1, xs.max() + BOX_MARGIN_PX), min(h - 1, ys.max() + BOX_MARGIN_PX)])
        prompts.append((z, box, int(zs.min()), int(zs.max())))
    return prompts, skipped


def grow_box(box, scale, h, w):
    """Scale a box in-plane about its centre, clipped to the slice (as perturb() in medsam2_robustness.py)."""
    x0, y0, x1, y1 = box.astype(float)
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * scale, (y1 - y0) * scale
    return np.round([max(0, cx - bw / 2), max(0, cy - bh / 2),
                     min(w - 1, cx + bw / 2), min(h - 1, cy + bh / 2)]).astype(int)


def segment(predictor, frames, height, width, prompts, zrange):
    seg = np.zeros((frames.shape[0], height, width), np.uint8)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(frames, height, width)
        for z, box, z_lo, z_hi in prompts:
            for reverse in (False, True):
                track = (z - z_lo if reverse else z_hi - z) if zrange else None
                predictor.add_new_points_or_box(inference_state=state, frame_idx=z, obj_id=1, box=box)
                for f, _, logits in predictor.propagate_in_video(state, max_frame_num_to_track=track,
                                                                 reverse=reverse):
                    seg[f][(logits[0] > 0.0).cpu().numpy()[0]] = 1
                predictor.reset_state(state)
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medsam2", required=True, help="path to the MedSAM2 repo clone")
    ap.add_argument("--out", required=True, help="directory for the predictions and run metadata")
    ap.add_argument("--zrange", action="store_true",
                    help="3D box: stop propagation at the lesion's first and last slice")
    ap.add_argument("--checkpoint", help="model weights to use instead of MedSAM2_latest.pt "
                                         "(a fine-tuned checkpoint from src/run_medsam2_ft.sh)")
    ap.add_argument("--boxes-from", help="directory of ENDO_xxx.nii.gz masks to draw boxes from "
                                         "(default: the reference labels)")
    ap.add_argument("--grow", type=float, default=1.0,
                    help="scale every box in-plane about its centre (1.25 = 25%% larger)")
    ap.add_argument("--whole-image", action="store_true",
                    help="no location information: a whole-slice box on the middle slice, every test case")
    ap.add_argument("--config", default=CONFIG, help="model config, relative to the sam2 package")
    ap.add_argument("--image-size", type=int, default=IMAGE_SIZE, help="model input size, as in --config")
    ap.add_argument("--only", help="CSV with a `case` column: run these cases instead of the test set "
                                   "(e.g. validation lesions held out of the train pool)")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    args = ap.parse_args()

    torch.manual_seed(0)
    medsam2 = os.path.abspath(os.path.expanduser(args.medsam2))
    sys.path.insert(0, medsam2)
    from sam2.build_sam import build_sam2_video_predictor_npz
    checkpoint = os.path.abspath(os.path.expanduser(args.checkpoint)) if args.checkpoint \
        else os.path.join(medsam2, CHECKPOINT)
    predictor = build_sam2_video_predictor_npz(args.config, checkpoint)

    cases = pd.read_csv(args.cases)
    if args.only:
        test = cases[cases.case.isin(pd.read_csv(args.only).case)]
    else:
        test = cases[(cases.role == "test") & (cases.positive | bool(args.boxes_from or args.whole_image))]
    os.makedirs(args.out, exist_ok=True)
    log = []
    for r in test.itertuples():
        t0 = time.time()
        images, labels = (IMAGES, LABELS) if r.role == "test" else \
            (IMAGES.replace("imagesTs", "imagesTr"), LABELS.replace("labelsTs", "labelsTr"))
        box_dir = args.boxes_from or labels
        image = sitk.ReadImage(os.path.join(images, f"{r.case}_0000.nii.gz"))
        vol = sitk.GetArrayFromImage(image).astype(np.float32)
        d, h, w = vol.shape
        if args.whole_image:
            prompts, skipped = [(d // 2, np.array([0, 0, w - 1, h - 1]), 0, d - 1)], 0
        else:
            source_img = sitk.ReadImage(os.path.join(box_dir, f"{r.case}.nii.gz"))
            if not on_same_grid(source_img, image):
                raise ValueError(f"{r.case}: box source in {box_dir} is not on the MRI grid")
            source = sitk.GetArrayFromImage(source_img) > 0
            prompts, skipped = lesion_prompts(source, float(np.prod(image.GetSpacing())) / 1000.0)
            if args.grow != 1.0:
                prompts = [(z, grow_box(box, args.grow, h, w), lo, hi) for z, box, lo, hi in prompts]

        if prompts:
            seg = segment(predictor, to_frames(to_uint8(vol), args.image_size), h, w, prompts, args.zrange)
        else:
            seg = np.zeros(vol.shape, np.uint8)
        out = sitk.GetImageFromArray(seg)
        out.CopyInformation(image)
        sitk.WriteImage(out, os.path.join(args.out, f"{r.case}.nii.gz"), True)

        log.append({"case": r.case, "subject_key": r.subject_key, "n_prompts": len(prompts),
                    "skipped_tiny_components": skipped, "seconds": round(time.time() - t0, 1)})
        print(f"  {r.case} {r.subject_key:<16} prompts={len(prompts)} skipped={skipped} "
              f"{log[-1]['seconds']:.1f}s", flush=True)
        torch.cuda.empty_cache()

    pd.DataFrame(log).to_csv(os.path.join(args.out, "run_prompts.csv"), index=False)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump({"checkpoint": args.checkpoint or CHECKPOINT, "config": args.config, "image_size": args.image_size,
                   "box_margin_px": BOX_MARGIN_PX, "min_lesion_ml": MIN_LESION_ML,
                   "prompt": "3D box (key-slice box + lesion slice range)" if args.zrange
                             else "2D box on key slice, propagated to the volume edges",
                   "boxes_from": "none (whole middle slice)" if args.whole_image
                                 else args.boxes_from or "reference",
                   "box_grow": args.grow,
                   "intensity": "0.5-99.5 percentile -> 0-255", "torch": torch.__version__}, f, indent=2)


if __name__ == "__main__":
    main()
