#!/usr/bin/env bash
# nnU-Net with T1FS + T2 (541) and its T1FS-only control (542).
#
#   bash scripts/run_nnunet_t2.sh 541
#   bash scripts/run_nnunet_t2.sh 542

set -euo pipefail

ID=${1:?usage: $0 541|542}
case $ID in
  541) NAME=Dataset541_Endometrioma_T1FS_T2; RUN=nnunet_3d_250_t1t2 ;;
  542) NAME=Dataset542_Endometrioma_T1FS_T2cases; RUN=nnunet_3d_250_t2cases ;;
  *) echo "dataset must be 541 or 542" >&2; exit 1 ;;
esac
SRC=derived/$NAME
CONFIG=3d_fullres
TRAINER=nnUNetTrainer_250epochs
PRED=runs/$RUN/pred
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}
TEST_CASES=runs/t2_test_cases.csv

ln -sfn "$(pwd)/$SRC" "$nnUNet_raw/$NAME"
awk -F, 'NR == 1 || $3 == "test"' results/tables/t2_cases.csv > $TEST_CASES

nnUNetv2_extract_fingerprint -d "$ID" -np 8
nnUNetv2_move_plans_between_datasets -s 501 -t "$ID" -sp nnUNetPlans -tp nnUNetPlans
cp "$SRC/dataset.json" "$nnUNet_preprocessed/$NAME/dataset.json"
python - "$nnUNet_preprocessed/$NAME" "$SRC/dataset.json" <<'EOF'
import json, sys
plans_path, n_channels = f"{sys.argv[1]}/nnUNetPlans.json", len(json.load(open(sys.argv[2]))["channel_names"])
plans = json.load(open(plans_path))
fingerprint = json.load(open(f"{sys.argv[1]}/dataset_fingerprint.json"))
plans["foreground_intensity_properties_per_channel"] = fingerprint["foreground_intensity_properties_per_channel"]
for c in plans["configurations"].values():
    if "normalization_schemes" in c:
        c["normalization_schemes"] = c["normalization_schemes"][:1] * n_channels
        c["use_mask_for_norm"] = c["use_mask_for_norm"][:1] * n_channels
json.dump(plans, open(plans_path, "w"), indent=2)
print(f"plans: {n_channels} input channel(s)")
EOF
nnUNetv2_preprocess -d "$ID" -plans_name nnUNetPlans -c $CONFIG -np 8
nnUNetv2_train "$ID" $CONFIG all -tr $TRAINER

nnUNetv2_predict -i $SRC/imagesTs -o "$PRED" -d "$ID" -c $CONFIG -f all -tr $TRAINER
cp "$PRED/plans.json" "$PRED/run_plans.json"
cp "$PRED/predict_from_raw_data_args.json" "$PRED/run_predict_args.json"
cp "$nnUNet_results/$NAME/${TRAINER}__nnUNetPlans__$CONFIG/fold_all/progress.png" "$PRED/run_progress.png"
"$ENDO_PY" src/evaluate.py --pred "$PRED" --name "$RUN" --only $TEST_CASES --out "$HOME/nnunet/eval"
"$ENDO_PY" src/evaluate.py --pred runs/nnunet_3d_250/pred --name nnunet_3d_250_on_t2cases --only $TEST_CASES \
  --out "$HOME/nnunet/eval"
