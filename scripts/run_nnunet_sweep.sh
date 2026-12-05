#!/usr/bin/env bash
# nnU-Net trained on a training subset.
#
#   bash scripts/run_nnunet_sweep.sh 5 0
#   NEG=matched bash scripts/run_nnunet_sweep.sh 5 0

set -euo pipefail

N=$1
SEED=$2
case $N in 5) ID=1$SEED ;; 10) ID=2$SEED ;; 20) ID=3$SEED ;; *) echo "n must be 5, 10 or 20" >&2; exit 1 ;; esac
if [ "${NEG:-all}" = matched ]; then
  ID=6$ID; SUFFIX=_negmatched; DEFAULT_SUBSETS=results/tables/subsets_negmatched.csv
else
  ID=5$ID; SUFFIX=; DEFAULT_SUBSETS=results/tables/subsets.csv
fi
NAME=Dataset${ID}_Endometrioma_n${N}_s${SEED}$SUFFIX
SRC=derived/Dataset501_Endometrioma
CONFIG=3d_fullres
TRAINER=nnUNetTrainer_250epochs
RUN=nnunet_3d_250_n${N}_s${SEED}$SUFFIX
PRED=runs/$RUN/pred
ENDO_PY=${ENDO_PY:-$HOME/envs/endo/bin/python}
SUBSETS=${SUBSETS:-$DEFAULT_SUBSETS}

RAW="$nnUNet_raw/$NAME"
rm -rf "$RAW"
mkdir -p "$RAW/imagesTr" "$RAW/labelsTr"
"$ENDO_PY" - "$N" "$SEED" "$SRC" "$RAW" "$SUBSETS" <<'EOF'
import json, os, sys
import pandas as pd
n, seed, src, raw = int(sys.argv[1]), int(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4]
s = pd.read_csv(sys.argv[5])
cases = s[(s.n == n) & (s.seed == seed)].case
for c in cases:
    os.symlink(f"{src}/imagesTr/{c}_0000.nii.gz", f"{raw}/imagesTr/{c}_0000.nii.gz")
    os.symlink(f"{src}/labelsTr/{c}.nii.gz", f"{raw}/labelsTr/{c}.nii.gz")
meta = json.load(open(f"{src}/dataset.json"))
meta["numTraining"] = len(cases)
json.dump(meta, open(f"{raw}/dataset.json", "w"), indent=2)
print(f"{raw}: {len(cases)} cases, {int(s[(s.n == n) & (s.seed == seed)].positive.sum())} with a lesion")
EOF

nnUNetv2_extract_fingerprint -d "$ID" -np 8
nnUNetv2_move_plans_between_datasets -s 501 -t "$ID" -sp nnUNetPlans -tp nnUNetPlans
cp "$RAW/dataset.json" "$nnUNet_preprocessed/$NAME/dataset.json"
nnUNetv2_preprocess -d "$ID" -plans_name nnUNetPlans -c $CONFIG -np 8
nnUNetv2_train "$ID" $CONFIG all -tr $TRAINER

nnUNetv2_predict -i $SRC/imagesTs -o "$PRED" -d "$ID" -c $CONFIG -f all -tr $TRAINER
cp "$PRED/plans.json" "$PRED/run_plans.json"
cp "$PRED/predict_from_raw_data_args.json" "$PRED/run_predict_args.json"
cp "$nnUNet_results/$NAME/${TRAINER}__nnUNetPlans__$CONFIG/fold_all/progress.png" "$PRED/run_progress.png"
"$ENDO_PY" src/evaluate.py --pred "$PRED" --name "$RUN" --out "$HOME/nnunet/eval"
