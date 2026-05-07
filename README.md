# Cross-Prompt Stability Artifact

This repository contains an anonymized implementation of the cross-prompt stability protocol for promptable 3D medical image segmentation.

The artifact is organized around the experiments reported in the manuscript:

- PRISM-trained reference baselines:
  - `task_only`
  - `naive_mse`
  - `full_stability`
- MedSAM zero-shot cross-architecture sanity check:
  - PIMS and PIBS are computed from MedSAM masks.
  - PIES is reported as `NaN` in CSV files and should be displayed as `N/A` in tables because MedSAM does not expose a decoder bottleneck feature directly comparable to the PRISM feature used for PIES.

This package does **not** include datasets, third-party model repositories, or checkpoints. All paths are supplied by command-line flags or by environment variables in `configs/`.

## PRISM requirement

This artifact does not include PRISM. To train or evaluate PRISM checkpoints, first clone or install a local PRISM-compatible codebase and prepare the medical image datasets in the PRISM-compatible format. Then pass the following paths to the scripts:

- `--prism_dir /path/to/PRISM` for the PRISM model repository root.
- `--prism_nn_dir /path/to/prism_nn` if the dataloader package is stored separately from `--prism_dir`.
- `--pretrained_checkpoint /path/to/sam_med3d_turbo.pth` when training PRISM baselines.

The scripts import `src.dataset.dataloader.Dataset_promise` from the PRISM-compatible codebase. Training and PRISM evaluation will fail until `--prism_dir` and, when needed, `--prism_nn_dir` point to directories where the PRISM model code and dataloader imports are available. Keep these paths local to your machine; do not replace the placeholders with user-specific absolute paths in an anonymized artifact release.

## 1. Repository layout

```text
cross-prompt-stability/
├── README.md
├── requirements.txt
├── __init__.py
├── metrics.py
├── utils.py
├── train.py
├── evaluate.py
├── coupling_analysis.py
└── configs/
    ├── pancreas_full_stability.sh
    ├── pancreas_naive_mse.sh
    ├── pancreas_task_only.sh
    └── colon_full_stability.sh
```

### File purpose

| File | Purpose |
|---|---|
| `metrics.py` | PIMS, PIBS, PIES, Dice, NSD, and training-time differentiable stability losses. |
| `utils.py` | Seed control, prompt families, PRISM dataloader/model setup, prompt generation, prompt decoding, task loss, Dice helper, and stability-weight scheduling. |
| `train.py` | Unified PRISM training entry point with `--mode full_stability`, `--mode naive_mse`, and `--mode task_only`. |
| `evaluate.py` | Unified evaluation entry point with `--model_type prism` and `--model_type medsam`. |
| `coupling_analysis.py` | Pearson coupling analysis for PIMS, PIBS, and PIES from evaluation CSVs. |
| `configs/*.sh` | Example commands with anonymous placeholder paths. |

## 2. What the artifact reproduces

The code supports the following experiment groups.

### 2.1 PRISM pancreas reference baselines

Run these with `train.py`:

1. **Task-only baseline**
   - Objective: Dice + BCE.
   - Command mode: `--mode task_only`.

2. **Naive MSE consistency baseline**
   - Objective: Dice + BCE plus soft-mask MSE consistency between two prompt-conditioned predictions.
   - Command mode: `--mode naive_mse`.

3. **Full structured stability**
   - Objective: Dice + BCE plus differentiable PIMS, PIBS, and PIES surrogates.
   - Command mode: `--mode full_stability`.

### 2.2 Colon supporting experiment

The provided `configs/colon_full_stability.sh` runs the full-stability PRISM configuration on a colon dataset prepared in the same PRISM-compatible format.

### 2.3 MedSAM zero-shot sanity check

Run this with `evaluate.py --model_type medsam`.

Only PIMS and PIBS are meaningful for MedSAM in this artifact. PIES is intentionally reported as missing/`N/A`.

## 3. Prompt families

Prompt families are defined in `utils.py`.

| Family | Prompt types |
|---|---|
| `oracle` | `point`, `box`, `scribble` |
| `noisy` | `point_jitter15`, `box_dil15`, `scribble_sparse60` |
| `all` or `mixed` | union of oracle and noisy prompts |

The noisy prompts use the manuscript settings:

- point jitter: 15 voxels
- box dilation: 15 voxels
- sparse scribble density: 60%

## 4. Metrics

All instability metrics are lower-is-better.

### 4.1 PIMS: Prompt-Induced Mask Shift

PIMS measures region disagreement between two prompt-conditioned masks:

```text
PIMS = 1 - IoU(mask_i, mask_j)
```

`metrics.py` provides:

- `soft_pims(...)` for differentiable training
- `pims_np(...)` for evaluation

### 4.2 PIBS: Prompt-Induced Boundary Shift

PIBS measures disagreement between boundary maps derived from two masks.

`metrics.py` provides:

- `soft_pibs(...)` for differentiable training
- `pibs_np(...)` for evaluation

### 4.3 PIES: Prompt-Induced Explanation Shift

PIES measures cosine distance between decoder bottleneck features:

```text
PIES = 1 - cosine(feature_i, feature_j)
```

`metrics.py` provides:

- `soft_pies(...)` for differentiable training
- `pies_np(...)` for evaluation

PIES is only reported for PRISM in this artifact. For MedSAM, `pies_np(None, None)` produces `NaN`, which should be displayed as `N/A` in paper tables.

### 4.4 Segmentation quality metrics

`metrics.py` also includes:

- `dice_np(...)`
- `nsd_np(...)`

NSD uses `surface-distance` when available. If the dependency is unavailable or surface computation fails, NSD is written as `NaN`.

## 5. Environment setup

Create a fresh Python environment and install the artifact dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

You also need local copies of the external codebases used by the experiments:

1. PRISM repository root, passed as `--prism_dir`.
2. PRISM-compatible dataloader package, passed as `--prism_nn_dir` if separate from `--prism_dir`.
3. MedSAM / Segment Anything dependencies for `--model_type medsam` evaluation.

The artifact does not vendor those repositories.

## 6. Dataset assumptions

The training and evaluation scripts expect datasets to be prepared in the same format used by the PRISM dataloader:

- `data_dir` points to the dataset root.
- the dataset root contains a `split.pkl` file.
- `src.dataset.dataloader.Dataset_promise` can load the requested split.
- each batch returns either:
  - `(image, label, image_path)`, or
  - `(image, label, image_path, subject_save)`.

Expected tensor shape after loading is compatible with PRISM volumetric inference, usually `(B, 1, D, H, W)` after normalization by the helper functions.

The artifact does not redistribute MSD, FLARE22, MedSAM weights, PRISM weights, or SAM-Med3D/PRISM checkpoints. Obtain datasets and weights from their official sources and convert them to the local PRISM-compatible format before running the scripts.

## 7. Quick start

Set your local paths once:

```bash
export PRISM_DIR=/path/to/PRISM
export PRISM_NN_DIR=/path/to/prism_nn
export PANCREAS_DATA_DIR=/path/to/MSD_Task07_Pancreas_PRISM_format
export COLON_DATA_DIR=/path/to/MSD_Task10_Colon_PRISM_format
export PRETRAINED_CKPT=/path/to/sam_med3d_turbo.pth
export MEDSAM_CKPT=/path/to/medsam_vit_b.pth
```

Run one of the provided scripts:

```bash
bash configs/pancreas_task_only.sh
bash configs/pancreas_naive_mse.sh
bash configs/pancreas_full_stability.sh
bash configs/colon_full_stability.sh
```

The scripts are examples. You may override any variable at runtime:

```bash
DEVICE=cuda:1 EPOCHS=10 MAX_CASES=8 bash configs/pancreas_full_stability.sh
```

## 8. Training commands

### 8.1 Task-only baseline

```bash
python train.py \
  --mode task_only \
  --data pancreas \
  --data_dir /path/to/MSD_Task07_Pancreas_PRISM_format \
  --save_dir ./checkpoints \
  --save_name pancreas_task_only \
  --prism_dir /path/to/PRISM \
  --prism_nn_dir /path/to/prism_nn \
  --pretrained_checkpoint /path/to/sam_med3d_turbo.pth \
  --prompt_set oracle \
  --device cuda:0
```

### 8.2 Naive MSE baseline

```bash
python train.py \
  --mode naive_mse \
  --data pancreas \
  --data_dir /path/to/MSD_Task07_Pancreas_PRISM_format \
  --save_dir ./checkpoints \
  --save_name pancreas_naive_mse \
  --prism_dir /path/to/PRISM \
  --prism_nn_dir /path/to/prism_nn \
  --pretrained_checkpoint /path/to/sam_med3d_turbo.pth \
  --lambda_mse 0.5 \
  --prompt_set oracle \
  --device cuda:0
```

### 8.3 Full structured stability

```bash
python train.py \
  --mode full_stability \
  --data pancreas \
  --data_dir /path/to/MSD_Task07_Pancreas_PRISM_format \
  --save_dir ./checkpoints \
  --save_name pancreas_full_stability \
  --prism_dir /path/to/PRISM \
  --prism_nn_dir /path/to/prism_nn \
  --pretrained_checkpoint /path/to/sam_med3d_turbo.pth \
  --lambda_global 0.001 \
  --lambda_s 0.5 \
  --lambda_b 0.3 \
  --lambda_e 0.1 \
  --prompt_set oracle \
  --device cuda:0
```

### 8.4 Paper-default training hyperparameters

Unless overridden, `train.py` uses:

| Hyperparameter | Default |
|---|---:|
| epochs | 75 |
| learning rate | `1e-5` |
| weight decay | `1e-5` |
| image size | 128 |
| seed | 42 |
| warmup epochs | 15 |
| ramp epochs | 10 |
| gradient clipping | 1.0 |
| `lambda_global` | 0.001 |
| `lambda_s` | 0.5 |
| `lambda_b` | 0.3 |
| `lambda_e` | 0.1 |
| `lambda_mse` | 0.5 |
| validation split | `test` by default, configurable with `--val_split` |

## 9. Evaluation commands

Evaluation writes two main CSV files per run:

- `<data>_<model_variant>_case_metrics.csv`
- `<data>_<model_variant>_summary.csv`

### 9.1 Evaluate a PRISM checkpoint

```bash
python evaluate.py \
  --model_type prism \
  --checkpoint ./checkpoints/pancreas_full_stability/best.pth.tar \
  --model_variant pancreas_full_stability \
  --data pancreas \
  --data_dir /path/to/MSD_Task07_Pancreas_PRISM_format \
  --prism_dir /path/to/PRISM \
  --prism_nn_dir /path/to/prism_nn \
  --out_dir ./results/pancreas_full_stability_oracle \
  --prompt_set oracle \
  --device cuda:0
```

Repeat with `--prompt_set noisy` and `--prompt_set all` to obtain the three pancreas prompt-family rows.

### 9.2 Evaluate MedSAM zero-shot

```bash
python evaluate.py \
  --model_type medsam \
  --checkpoint /path/to/medsam_vit_b.pth \
  --model_variant medsam_zero_shot \
  --data pancreas \
  --data_dir /path/to/MSD_Task07_Pancreas_PRISM_format \
  --prism_dir /path/to/PRISM \
  --prism_nn_dir /path/to/prism_nn \
  --out_dir ./results/medsam_zero_shot_oracle \
  --prompt_set oracle \
  --device cuda:0
```

For MedSAM, `mean_pies` and `pies_ij` are `NaN` by design.

### 9.3 Optional qualitative overlays

Some versions of `evaluate.py` support qualitative saving:

```bash
python evaluate.py ... --save_qualitative
```

Qualitative output is useful for inspecting prompt-dependent mask drift but is not required for the CSV tables.

## 10. Output CSV schema

### 10.1 Case-pair metrics CSV

Each row is one case and one prompt pair.

Typical columns:

| Column | Meaning |
|---|---|
| `case_id` | Case identifier derived from the loaded image path. |
| `dataset` | Dataset label passed by `--data`. |
| `model` or `model_type` | Evaluated model family. |
| `model_variant` | User-provided run label. |
| `prompt_i`, `prompt_j` | Prompt pair. |
| `dice_i`, `dice_j` | Dice for each prompt-conditioned prediction. |
| `nsd_i`, `nsd_j` | NSD for each prompt-conditioned prediction. |
| `pims_ij` | Prompt-induced mask shift for the pair. |
| `pibs_ij` | Prompt-induced boundary shift for the pair. |
| `pies_ij` | Prompt-induced explanation shift for the pair, or `NaN` for MedSAM. |

### 10.2 Summary CSV

Each row is one case aggregated over prompt pairs.

Typical columns:

| Column | Meaning |
|---|---|
| `case_id` | Case identifier. |
| `mean_dice` | Mean Dice over valid prompts. |
| `mean_nsd` | Mean NSD over valid prompts. |
| `mean_pims` | Mean PIMS over valid prompt pairs. |
| `mean_pibs` | Mean PIBS over valid prompt pairs. |
| `mean_pies` | Mean PIES over valid prompt pairs, or `NaN` for MedSAM. |
| `n_prompt_types` | Number of valid prompt types evaluated for the case. |
| `prompt_set` | Active prompt family. |

## 11. Coupling analysis

After collecting evaluation CSVs, run:

```bash
python coupling_analysis.py \
  --csv_files \
    ./results/pancreas_task_only_oracle/*_case_metrics.csv \
    ./results/pancreas_naive_mse_oracle/*_case_metrics.csv \
    ./results/pancreas_full_stability_oracle/*_case_metrics.csv \
  --out_dir ./results/coupling_oracle \
  --dataset pancreas
```

The script expects case-pair metrics CSVs, not summary CSVs.

It produces:

| Output | Meaning |
|---|---|
| `coupling_pearson_r.csv` | Overall Pearson correlations and optional Dice/NSD correlations. |
| `coupling_by_model.csv` | Correlations grouped by model variant. |
| `coupling_by_promptpair.csv` | Correlations grouped by prompt pair. |
| `coupling_by_promptfamily.csv` | Correlations grouped by inferred prompt family. |
| `coupling_scatter.png` | Scatter plots for metric coupling. |
| `coupling_heatmap.png` | Correlation heatmap. |
| `coupling_summary.txt` | Text summary for inspection. |

## 12. Recommended reproduction order

A minimal reproduction flow is:

1. Prepare the PRISM-compatible dataset folders and `split.pkl` files.
2. Install Python dependencies and make sure PRISM imports correctly.
3. Train PRISM pancreas baselines:
   - task-only
   - naive MSE
   - full stability
4. Evaluate each trained checkpoint under:
   - `oracle`
   - `noisy`
   - `all`
5. Evaluate MedSAM zero-shot under the same prompt families, if reproducing the cross-architecture rows.
6. Aggregate the summary CSVs for the main result table.
7. Run `coupling_analysis.py` on the case-pair metrics CSVs.
8. Optionally run colon full-stability and evaluate it under oracle prompts.

For fast smoke tests, use:

```bash
--epochs 1 --max_cases 2 --max_val_cases 2 --max_cases 2
```

For evaluation smoke tests, use:

```bash
--max_cases 2
```

## 13. Troubleshooting

### `ModuleNotFoundError: src.dataset.dataloader`

Check that `--prism_nn_dir` or `--prism_dir` points to the directory that contains the PRISM-compatible `src/dataset/dataloader.py`.

### `ModuleNotFoundError: src.config.config_args` or `src.models.build_sam3D`

Check that `--prism_dir` points to the PRISM model repository root.

### MedSAM import errors

Install the Segment Anything / MedSAM dependencies in the same environment. The artifact does not vendor MedSAM code or weights.

### NSD is `NaN`

Install `surface-distance`, or inspect whether the prediction or ground truth is empty. NSD is intentionally guarded so evaluation can continue when surface computation fails.

### PIES is `NaN` for MedSAM

This is expected. MedSAM is reported with PIES as `N/A` in this artifact.

### Training from random initialization gives poor Dice

Pass a valid pretrained PRISM/SAM-Med3D checkpoint through `--pretrained_checkpoint`. Random initialization is only useful for debugging the training loop.

### Validation split name differs

Use `--val_split` to match your `split.pkl` keys. The default is `test` in this artifact because several PRISM-style experiments validate against the held-out split during reproducibility runs.

## 14. Anonymization and release notes

This artifact is intended for anonymous review.

- No author names are included.
- No institution names are included.
- No usernames or machine-specific absolute paths are included.
- Config files use placeholder paths and environment variables.
- Raw datasets and third-party checkpoints are not redistributed.
- Third-party assets should be obtained from their official sources under their original terms.

Before submission, you can check for accidental local identifiers with:

```bash
grep -RInE "(LOCAL_USER|LOCAL_MACHINE|ABSOLUTE_PRIVATE_PATH|author-name|institution-name)" . \
  --exclude-dir=.git \
  --exclude='*.zip'
```

The repository should return no project-specific personal paths or author identifiers.

## 15. License placeholder

Add the final license selected for the artifact here before public release. The artifact code should not imply redistribution rights over PRISM, MedSAM, SAM-Med3D, MSD, FLARE22, or any third-party checkpoint.
