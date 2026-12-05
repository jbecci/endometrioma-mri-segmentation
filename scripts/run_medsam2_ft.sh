#!/usr/bin/env bash
# Fine-tune MedSAM2's mask decoder and score it.
#
#   MARGIN=4 EPOCHS=10 bash scripts/run_medsam2_ft.sh all
#   MARGIN=4 EPOCHS=10 bash scripts/run_medsam2_ft.sh 5 0

set -euo pipefail

N=${1:?usage: $0 all | <n> <seed>}
SEED=${2:-0}
HERE=$(cd "$(dirname "$0")/../src" && pwd)
MEDSAM2=${MEDSAM2:-$HOME/ext/MedSAM2}
PY=${MEDSAM2_PY:-$HOME/envs/medsam2/bin/python}
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}
EVAL_OUT=${EVAL_OUT:-results/eval}
NNUNET_PRED=runs/nnunet_3d_250/pred
MARGIN=${MARGIN:-0}
EPOCHS=${EPOCHS:-40}
SETTING=$([ "$MARGIN$EPOCHS" = "040" ] && echo "" || echo "_m${MARGIN}_ep${EPOCHS}")

if [ "$N" = all ]; then
  TAG=ft_dec_all$SETTING
  SUBSET=()
  MULT=10
else
  TAG=ft_dec_n${N}_s${SEED}$SETTING
  SUBSET=(--n "$N" --seed "$SEED" --subsets "${SUBSETS:-results/tables/subsets.csv}")
  MULT=$(( (310 + N / 2) / N ))
fi
WORK=$HOME/medsam2_ft/$TAG

"$PY" "$HERE/medsam2_prepare_npz.py" --out "$WORK/npz" "${SUBSET[@]}"

sed -e "s|^  folder: ???|  folder: $WORK/npz|" \
    -e "s|^    box_margin_px: 0$|    box_margin_px: $MARGIN|" \
    -e "s|^  num_epochs: 40$|  num_epochs: $EPOCHS|" \
    -e "s|^  multiplier: 10$|  multiplier: $MULT|" \
    "$HERE/../configs/medsam2_ft_decoder.yaml" > "$MEDSAM2/sam2/configs/medsam2_$TAG.yaml"
rm -rf "$WORK/train"
(cd "$MEDSAM2" && PYTHONPATH="$HERE" "$PY" training/train.py -c "configs/medsam2_$TAG.yaml" \
   --output-path "$WORK/train" --use-cluster 0 --num-gpus 1 --num-nodes 1)
CKPT=$WORK/train/checkpoints/checkpoint.pt

run() {
  local name=medsam2_${TAG}_$1
  "$PY" "$HERE/medsam2_infer.py" --medsam2 "$MEDSAM2" --checkpoint "$CKPT" --out "runs/$name/pred" $2
  "$ENDO_PY" "$HERE/evaluate.py" --pred "runs/$name/pred" --name "$name" --out "$EVAL_OUT" $3
}
run ref_box    ""                                       "--positives-only"
run ref_box3d  "--zrange"                               "--positives-only"
if [ "$N" = all ]; then
  run auto_box3d "--zrange --boxes-from $NNUNET_PRED" ""
fi
