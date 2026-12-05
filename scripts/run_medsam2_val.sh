#!/usr/bin/env bash
# Choose MedSAM2 fine-tuning settings on the 6 validation lesions.
#
#   bash scripts/run_medsam2_val.sh

set -euo pipefail

HERE=$(cd "$(dirname "$0")/../src" && pwd)
MEDSAM2=${MEDSAM2:-$HOME/ext/MedSAM2}
PY=${MEDSAM2_PY:-$HOME/envs/medsam2/bin/python}
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}
VAL_SPLIT=${VAL_SPLIT:-results/tables/val_split.csv}
WORK=$HOME/medsam2_ft/val
VAL_OUT=${VAL_OUT:-$WORK/eval}
LABELS_TR=derived/Dataset501_Endometrioma/labelsTr

mkdir -p "$WORK" "$VAL_OUT"
awk -F, 'NR == 1 || $NF == "val"' "$VAL_SPLIT" > "$WORK/val_cases.csv"

"$PY" "$HERE/medsam2_prepare_npz.py" --out "$WORK/npz" --fit-only --val-split "$VAL_SPLIT"

score() {
  "$PY" "$HERE/medsam2_infer.py" --medsam2 "$MEDSAM2" --zrange --only "$WORK/val_cases.csv" \
    --out "$WORK/pred/$1" ${2:-}
  "$ENDO_PY" "$HERE/evaluate.py" --pred "$WORK/pred/$1" --name "$1" --only "$WORK/val_cases.csv" \
    --labels "$LABELS_TR" --out "$VAL_OUT"
}

score zeroshot

for MARGIN in 0 4; do
  TAG=val_m$MARGIN
  sed -e "s|^  folder: ???|  folder: $WORK/npz|" \
      -e "s|^    box_margin_px: 0$|    box_margin_px: $MARGIN|" \
      -e "s|^    save_freq: 0$|    save_freq: 10|" \
      "$HERE/../configs/medsam2_ft_decoder.yaml" > "$MEDSAM2/sam2/configs/medsam2_$TAG.yaml"
  rm -rf "$WORK/$TAG"
  (cd "$MEDSAM2" && PYTHONPATH="$HERE" "$PY" training/train.py -c "configs/medsam2_$TAG.yaml" \
     --output-path "$WORK/$TAG" --use-cluster 0 --num-gpus 1 --num-nodes 1)
  for EP in 10 20 30 40; do
    score "${TAG}_ep$EP" "--checkpoint $WORK/$TAG/checkpoints/checkpoint_$EP.pt"
  done
done

"$ENDO_PY" - "$VAL_OUT" <<'EOF'
import glob, json, os, sys
import pandas as pd
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*_summary.json"))):
    d = json.load(open(f))
    rows.append({"setting": d["name"], "dice_mean": d["dice_mean_all"], "dice_median": d["dice_median_all"],
                 "hd95_median_mm": d["hd95_median_mm_detected"]})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(sys.argv[1], "val_summary.csv"), index=False)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
EOF
