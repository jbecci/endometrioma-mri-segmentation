# Segmenting Endometriomas on MRI With Limited Annotated Data

Code and results for a comparison of nnU-Net with three promptable foundation models (MedSAM2, vanilla SAM2.1 and nnInteractive) for endometrioma segmentation on T1 fat-suppressed MRI from UT-EndoMRI.

Given a box around the lesion, the promptable models outline it well (zero-shot MedSAM2, 3D box: Dice 0.855). Fully automatic segmentation reaches about 0.60, and most of the gap comes from lesions nnU-Net never finds.

## Results

12 test lesions and 6 lesion-free test scans. A lesion is found if Dice is at least 0.5.

| Model | Box | Mean Dice [95% CI] | Found |
|---|---|---|---|
| MedSAM2 zero-shot | 2D | 0.725 [0.58, 0.86] | 10/12 |
| MedSAM2 zero-shot | 3D | 0.855 [0.77, 0.92] | 12/12 |
| MedSAM2 fine-tuned | 3D | 0.848 [0.77, 0.91] | 12/12 |
| Vanilla SAM2.1 | 3D | 0.847 [0.78, 0.90] | 12/12 |
| nnInteractive | 2D | 0.837 [0.76, 0.90] | 12/12 |
| nnU-Net, 250 epochs | - | 0.581 [0.36, 0.79] | 7/12 |
| nnU-Net, 5-fold ensemble | - | 0.574 [0.35, 0.79] | 7/12 |
| nnU-Net boxes -> MedSAM2 | 3D | 0.599 [0.37, 0.81] | 7/12 |

All tables are in `results/tables/report_*.csv`, per-case scores in `results/eval/`, and the figures in `results/figures/`.

## Repository

```
configs/    MedSAM2 fine-tuning and vanilla SAM2.1 configs
scripts/    training and inference runs
src/        data preparation, inference, evaluation, tables and figures
results/
  eval/     per-case scores and run settings for every model
  tables/   splits, paper tables, box robustness, proposal coverage
  figures/  paper figures
```

## Requirements

- Python 3.12
- `pip install -r requirements.txt` for data preparation, evaluation, tables and figures
- [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet), [MedSAM2](https://github.com/bowang-lab/MedSAM2) and [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) in their own environments

## Data

UT-EndoMRI is available from [Zenodo](https://doi.org/10.5281/zenodo.13749613). Extract it to `UT-EndoMRI/`. Only the T1FS images are used; 103 of 124 patients have a usable T1FS scan, and 43 of those have an endometrioma.

## Usage

Run from the repository root.

```bash
# 1. split and dataset
python src/make_split.py --root UT-EndoMRI
python src/prepare_data.py --root UT-EndoMRI
python src/make_val_split.py
python src/make_subsets.py
python src/make_subsets.py --matched-negatives
python src/prepare_t2.py --root UT-EndoMRI

# 2. nnU-Net
bash scripts/run_nnunet.sh plan
bash scripts/run_nnunet.sh train
bash scripts/run_nnunet.sh predict

# 3. MedSAM2 zero-shot and fine-tuned
python src/medsam2_infer.py --medsam2 <MedSAM2 repo> --out runs/medsam2_zeroshot_box3d/pred --zrange
bash scripts/run_medsam2_val.sh
MARGIN=4 EPOCHS=10 bash scripts/run_medsam2_ft.sh all

# 4. nnInteractive
python src/nninteractive_infer.py --out runs/nninteractive_ref_box/pred

# 5. scoring, tables and figures
python src/evaluate.py --pred runs/<run>/pred --name <run>
python src/report_tables.py
python src/figures.py --outdir results/figures
```

The five-fold ensemble uses nnU-Net's standard cross-validation (`nnUNetv2_train 501 3d_fullres <fold> -tr nnUNetTrainer_250epochs` for folds 0-4, then `nnUNetv2_predict` with `-f 0 1 2 3 4`). The other experiments are in `scripts/run_matched.sh`, `scripts/run_candidates.sh`, `scripts/run_nnunet_sweep.sh`, `scripts/run_nnunet_t2.sh` and `src/medsam2_robustness.py`.

## Data citation

Liang, X., Alpuing Radilla, L. A., Khalaj, K., Dawoodally, H., Mokashi, C., Guan, X., Roberts, K. E., Sheth, S. A., Tammisetti, V. S., and Giancardo, L. A Multi-Modal Pelvic MRI Dataset for Deep Learning-Based Pelvic Organ Segmentation in Endometriosis. *Scientific Data* 12, 1292 (2025). https://doi.org/10.1038/s41597-025-05623-3
