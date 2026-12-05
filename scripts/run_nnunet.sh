#!/usr/bin/env bash
# nnU-Net baseline: plan, train, predict and score.
#
#   bash scripts/run_nnunet.sh plan
#   bash scripts/run_nnunet.sh train
#   bash scripts/run_nnunet.sh predict
#
# 1000-epoch run: TRAINER=nnUNetTrainer NAME=nnunet_3d_1000 bash scripts/run_nnunet.sh train

set -euo pipefail

DATASET=501
CONFIG=3d_fullres
TRAINER=${TRAINER:-nnUNetTrainer_250epochs}
NAME=${NAME:-nnunet_3d_250}
PRED=runs/$NAME/pred
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}

case "${1:-}" in
  plan)
    nnUNetv2_plan_and_preprocess -d $DATASET --verify_dataset_integrity -np 8
    ;;
  train)
    nnUNetv2_train $DATASET $CONFIG all -tr $TRAINER
    ;;
  predict)
    nnUNetv2_predict -i derived/Dataset501_Endometrioma/imagesTs -o "$PRED" \
      -d $DATASET -c $CONFIG -f all -tr $TRAINER --save_probabilities
    cp "$PRED/plans.json" "$PRED/run_plans.json"
    cp "$PRED/predict_from_raw_data_args.json" "$PRED/run_predict_args.json"
    cp "$nnUNet_results/Dataset501_Endometrioma/${TRAINER}__nnUNetPlans__$CONFIG/fold_all/progress.png" \
      "$PRED/run_progress.png"
    "$ENDO_PY" src/evaluate.py --pred "$PRED" --name $NAME
    ;;
  *)
    echo "usage: $0 plan|train|predict" >&2
    exit 1
    ;;
esac
