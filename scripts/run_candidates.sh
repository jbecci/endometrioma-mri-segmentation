#!/usr/bin/env bash
# nnU-Net at lower thresholds, alone and as boxes for MedSAM2.
#
#   bash scripts/run_candidates.sh

set -euo pipefail

HERE=$(cd "$(dirname "$0")/../src" && pwd)
MEDSAM2=${MEDSAM2:-$HOME/ext/MedSAM2}
PY=${MEDSAM2_PY:-$HOME/envs/medsam2/bin/python}
NNUNET_PY=${NNUNET_PY:-$HOME/envs/nnunet/bin/python}
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}
FT_CKPT=${FT_CKPT:-$HOME/medsam2_ft/ft_dec_all_m4_ep10/train/checkpoints/checkpoint.pt}
PROB=runs/nnunet_3d_250/prob
[ -f "$PROB/ENDO_085.npz" ] || {
  echo "no probabilities in $PROB: run nnUNetv2_predict with --save_probabilities -o $PROB first" >&2; exit 1; }

"$NNUNET_PY" "$HERE/nnunet_threshold.py" --prob "$PROB" --out runs

for t in 30 10 05; do
  cand=runs/nnunet_3d_250_t$t/pred
  "$ENDO_PY" "$HERE/evaluate.py" --pred "$cand" --name "nnunet_3d_250_t$t"
  for model in zeroshot ft_dec_all_m4_ep10; do
    name=medsam2_${model}_auto_t${t}_box3d
    ckpt=(); [ $model = zeroshot ] || ckpt=(--checkpoint "$FT_CKPT")
    "$PY" "$HERE/medsam2_infer.py" --medsam2 "$MEDSAM2" "${ckpt[@]}" --zrange --boxes-from "$cand" \
      --out "runs/$name/pred"
    "$ENDO_PY" "$HERE/evaluate.py" --pred "runs/$name/pred" --name "$name"
  done
done
