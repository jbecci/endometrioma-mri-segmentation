#!/usr/bin/env bash
# Matched-input experiments: nnU-Net in the box, grown boxes, whole-image box,
# vanilla SAM2.1, all 43 lesions and the margin check.
#
#   bash scripts/run_matched.sh nnunet_3d_250
#   bash scripts/run_matched.sh all
#   bash scripts/run_matched.sh allpos
#   bash scripts/run_matched.sh margin

set -euo pipefail

HERE=$(cd "$(dirname "$0")/../src" && pwd)
MEDSAM2=${MEDSAM2:-$HOME/ext/MedSAM2}
PY=${MEDSAM2_PY:-$HOME/envs/medsam2/bin/python}
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}
FT_CKPT=${FT_CKPT:-$HOME/medsam2_ft/ft_dec_all_m4_ep10/train/checkpoints/checkpoint.pt}
SAM2_CKPT=${SAM2_CKPT:-$HOME/ext/sam2_vanilla/sam2.1_hiera_tiny.pt}

medsam2() {
  local name=$1; shift
  local eval_flags=(); while [ "$1" != -- ]; do eval_flags+=("$1"); shift; done; shift
  "$PY" "$HERE/medsam2_infer.py" --medsam2 "$MEDSAM2" --out "runs/$name/pred" "$@"
  "$ENDO_PY" "$HERE/evaluate.py" --pred "runs/$name/pred" --name "$name" "${eval_flags[@]}"
}

case "${1:-}" in
  all)
    for model in zeroshot ft_dec_all_m4_ep10; do
      ckpt=(); [ $model = zeroshot ] || ckpt=(--checkpoint "$FT_CKPT")
      medsam2 "medsam2_${model}_wholeimage" -- --whole-image "${ckpt[@]}"
    done
    for box in box box3d; do
      z=(); [ $box = box ] || z=(--zrange)
      medsam2 "sam2_vanilla_ref_$box" --positives-only -- "${z[@]}" --checkpoint "$SAM2_CKPT" \
        --config configs/sam2.1_hiera_t1024_vanilla.yaml --image-size 1024
    done
    ;;
  margin)
    VAL=${VAL:-$HOME/medsam2_ft/val}
    awk -F, 'NR == 1 || $NF == "val"' results/tables/val_split.csv > runs/val_cases.csv
    "$PY" "$HERE/medsam2_robustness.py" --medsam2 "$MEDSAM2" --only runs/val_cases.csv \
      --out runs/box_robustness_margin.csv --model zeroshot \
      --model "val_m0_ep10=$VAL/val_m0/checkpoints/checkpoint_10.pt" \
      --model "val_m4_ep10=$VAL/val_m4/checkpoints/checkpoint_10.pt"
    cp runs/box_robustness_margin.csv results/tables/
    ;;
  allpos)
    "$ENDO_PY" - <<'EOF'
import pandas as pd
c = pd.read_csv("results/tables/cases.csv")
c[c.positive][["case"]].to_csv("runs/positives_all.csv", index=False)
c[c.positive & (c.role == "train")][["case"]].to_csv("runs/positives_train.csv", index=False)
EOF
    for box in box box3d; do
      z=(); [ $box = box ] || z=(--zrange)
      for model in medsam2_zeroshot sam2_vanilla; do
        sam=(); [ $model = medsam2_zeroshot ] || sam=(--checkpoint "$SAM2_CKPT" \
          --config configs/sam2.1_hiera_t1024_vanilla.yaml --image-size 1024)
        name=${model}_allpos_ref_$box
        "$PY" "$HERE/medsam2_infer.py" --medsam2 "$MEDSAM2" --out "runs/$name/pred" \
          --only runs/positives_all.csv "${z[@]}" "${sam[@]}"
        "$ENDO_PY" "$HERE/evaluate.py" --pred "runs/$name/pred" --name "${name}_test" --positives-only
        "$ENDO_PY" "$HERE/evaluate.py" --pred "runs/$name/pred" --name "${name}_trainpool" \
          --labels derived/Dataset501_Endometrioma/labelsTr --only runs/positives_train.csv
      done
      medsam2 "sam2_vanilla512_ref_$box" --positives-only -- "${z[@]}" --checkpoint "$SAM2_CKPT"
    done
    ;;
  nnunet_*)
    name=$1
    "$ENDO_PY" "$HERE/nnunet_box_audit.py" --pred "runs/$name/pred" --name "$name"
    for tag in inbox2d inbox3d; do
      "$ENDO_PY" "$HERE/evaluate.py" --pred "runs/${name}_$tag/pred" --name "${name}_$tag" --positives-only
    done
    for model in zeroshot ft_dec_all_m4_ep10; do
      ckpt=(); [ $model = zeroshot ] || ckpt=(--checkpoint "$FT_CKPT")
      for grow in 1.0 1.25; do
        [ $name = nnunet_3d_250 ] && [ $grow = 1.0 ] && continue
        tag=""; [ $grow = 1.0 ] || tag=_grow25
        medsam2 "medsam2_${model}_auto_${name#nnunet_}${tag}_box3d" -- --zrange --grow $grow \
          --boxes-from "runs/$name/pred" "${ckpt[@]}"
      done
    done
    ;;
  *)
    echo "usage: $0 nnunet_<run>|all" >&2
    exit 1
    ;;
esac
