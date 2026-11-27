# Single-Scale KL Gaze Regularization of LoRA-Adapted Swin Transformer Attention Does Not Improve Lesion Detection on Dental Panoramic Radiographs: A Controlled Negative-Result Study

Code, configuration, fold splits, and result artifacts for:

> S M Zain & Eram Mahamud. *Gaze-Regularized Low-Rank Adaptation of Swin Transformers for Dental Panoramic Lesion Detection: A Rigorously Controlled Negative Result.*

This repository reproduces the two-phase pipeline in the paper: OralXrays-9 domain pre-training, Tufts gaze-regularized LoRA fine-tuning, a matched λ = 0 ablation, a ResNet-50 baseline, DENTEX out-of-distribution evaluation, and a faithfulness / error-taxonomy audit.

## What is in this repository

| Path | Contents |
|---|---|
| `config.json` | Frozen hyperparameters used for the reported run (`224×224`, LoRA r=8, `gaze_lambda=0.05`) |
| `*.py` | Standalone modules (dataset, model, Stage-2 CV/refit, baseline, faithfulness, statistics, figures) |
| `Notebooks/` | Orchestration notebooks `novelty_checks` → `NB00` … `NB08` (+ `NB04b`) |
| `splits/` | Train / val / test / CV-pool / DENTEX / OralXrays split files |
| `results/` | Detection metrics, per-image predictions, negative-result report, post-run checklist |
| `statistics/` | Bootstrap / McNemar / power artifacts |
| `faithfulness/` | AOPC, NSS/CC, error-taxonomy tables |
| `figures/` | Publication-quality figure PDFs |
| `hyperparameter_sweep/` | Optuna best-parameter snapshot and trial table |


## Revision 1 (R1) Experiments & Audits

All Major Revision experiments (47 paired training runs and 6 audit suites) are organized under `review_1/` while keeping the original submission code intact.

| Revision Analysis | Reviewer Item | Script | Output Table (`review_1/results/tables/`) |
| :--- | :--- | :--- | :--- |
| 3-seed paired 5-fold CV (`seeds = 42, 123, 2026`; 30 folds) | R1.3 | `review_1/code/r1_train_runner.py` | `r1_block_a_3seed_summary.json` |
| 100× λ dose-response sweep (`λ ∈ {0, 0.05, 0.2, 1.0, 5.0}`) & uniform Table 4 | R1.2, R2.4c, R2.6 | `review_1/code/r1_train_runner.py`, `r1_eval_audit.py` | `r1_table4_uniform.csv` |
| Attention manipulation check (NSS / CC / KL trajectories) | R2.4b | `review_1/code/r1_eval_audit.py` | `r1_manipulation_nss_cc.json` |
| Matched 17-epoch refit faithfulness (AOPC-AUC) | R1.4 | `review_1/code/r1_train_runner.py`, `r1_eval_audit.py` | `r1_matched_refit_faithfulness.json` |
| Logit-branch decomposition (`z_glob` vs. MIL branch) | R2.2 | `review_1/code/r1_eval_audit.py` | `r1_logit_decomposition.csv` |
| Parameter, latency, and VRAM complexity profile | R2.9 | `review_1/code/r1_eval_audit.py` | `r1_complexity_profile.json` |
| Synchronized 300 DPI revision figures | R1.1–R2.9 | `review_1/code/r1_figures.py` | Generated into `review_1/results/figures/` |

### Reproducing Revision 1
```bash
python review_1/code/r1_train_runner.py --drive-root /path/to/DENTAL --block all
python review_1/code/r1_eval_audit.py --drive-root /path/to/DENTAL
python review_1/code/r1_figures.py --result-dir /path/to/DENTAL/review_1/result
