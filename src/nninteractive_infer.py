#!/usr/bin/env python3
"""
Box-prompted nnInteractive inference on the T1FS volumes.

    python src/nninteractive_infer.py --out runs/nninteractive_ref_box/pred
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from medsam2_infer import BOX_MARGIN_PX, IMAGES, LABELS, MIN_LESION_ML, lesion_prompts
from resample import on_same_grid

MODEL_ID = "nnInteractive_v1.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory for the predictions and run metadata")
    ap.add_argument("--only", help="CSV with a `case` column: run these cases instead of the test positives "
                                   "(training cases are read from imagesTr/labelsTr, as in medsam2_infer.py)")
    ap.add_argument("--cases", default="results/tables/cases.csv")
    args = ap.parse_args()

    from nnInteractive import model_management as mm
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    model_dir = mm.ensure_model_available(MODEL_ID)
    session = nnInteractiveInferenceSession(device=torch.device("cuda:0"), use_torch_compile=False,
                                            verbose=False, torch_n_threads=os.cpu_count(),
                                            do_autozoom=True, enable_undo=False)
    session.initialize_from_trained_model_folder(str(model_dir))

    cases = pd.read_csv(args.cases)
    if args.only:
        test = cases[cases.case.isin(pd.read_csv(args.only).case) & cases.positive]
    else:
        test = cases[(cases.role == "test") & cases.positive]
    os.makedirs(args.out, exist_ok=True)
    log = []
    for r in test.itertuples():
        t0 = time.time()
        images, labels = (IMAGES, LABELS) if r.role == "test" else \
            (IMAGES.replace("imagesTs", "imagesTr"), LABELS.replace("labelsTs", "labelsTr"))
        image = sitk.ReadImage(os.path.join(images, f"{r.case}_0000.nii.gz"))
        ref_img = sitk.ReadImage(os.path.join(labels, f"{r.case}.nii.gz"))
        if not on_same_grid(ref_img, image):
            raise ValueError(f"{r.case}: reference is not on the MRI grid")
        vol = sitk.GetArrayFromImage(image).astype(np.float32)
        ref = sitk.GetArrayFromImage(ref_img) > 0
        prompts, skipped = lesion_prompts(ref, float(np.prod(image.GetSpacing())) / 1000.0)

        session.set_image(vol[None])
        seg = np.zeros(vol.shape, np.uint8)
        boxes = []
        for z, (x0, y0, x1, y1), _, _ in prompts:
            target = torch.zeros(vol.shape, dtype=torch.uint8)
            session.set_target_buffer(target)
            session.reset_interactions()
            bbox = [[int(z), int(z) + 1], [int(y0), int(y1) + 1], [int(x0), int(x1) + 1]]
            session.add_bbox_interaction(bbox, include_interaction=True)
            seg |= (target.numpy() > 0).astype(np.uint8)
            boxes.append(bbox)

        out = sitk.GetImageFromArray(seg)
        out.CopyInformation(image)
        sitk.WriteImage(out, os.path.join(args.out, f"{r.case}.nii.gz"), True)
        log.append({"case": r.case, "subject_key": r.subject_key, "n_prompts": len(prompts),
                    "skipped_tiny_components": skipped, "boxes_zyx_halfopen": json.dumps(boxes),
                    "seconds": round(time.time() - t0, 1)})
        print(f"  {r.case} {r.subject_key:<16} prompts={len(prompts)} skipped={skipped} "
              f"{log[-1]['seconds']:.1f}s", flush=True)
        torch.cuda.empty_cache()

    pd.DataFrame(log).to_csv(os.path.join(args.out, "run_prompts.csv"), index=False)
    import nnInteractive
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump({"model": MODEL_ID, "license": session.license,
                   "nninteractive": getattr(nnInteractive, "__version__", "2.7.1"),
                   "box_margin_px": BOX_MARGIN_PX, "min_lesion_ml": MIN_LESION_ML,
                   "prompt": "2D box on key slice (bbox2d), no slice range", "boxes_from": "reference",
                   "intensity": "raw (nnInteractive normalises internally)", "torch": torch.__version__},
                  f, indent=2)


if __name__ == "__main__":
    main()
