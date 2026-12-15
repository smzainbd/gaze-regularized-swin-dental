# Single-Scale KL Gaze Regularization of LoRA-Adapted Swin Transformer Attention for Dental Panoramic Lesion Detection

[![Journal](https://img.shields.io/badge/JIIM-Accepted%20(Springer)-1f6feb)](https://link.springer.com/journal/10278)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25232480-blue)](https://doi.org/10.5281/zenodo.25232480)

Official code, fold splits, and faithfulness-auditing suite for the accepted *Journal of Imaging Informatics in Medicine* (JIIM) paper:

> **Single-scale KL gaze regularization of LoRA-adapted Swin Transformer attention does not improve lesion detection on dental panoramic radiographs: a controlled negative-result study**  
> **S M Zain**\* (ORCID: [0009-0009-3634-2719](https://orcid.org/0009-0009-3634-2719)), **Eram Mahamud** (ORCID: [0009-0006-9177-6868](https://orcid.org/0009-0006-9177-6868))  
> School of Computing, Faculty of Science and Engineering, Macquarie University, Sydney, NSW 2109, Australia  
> \*Corresponding author: `sm.zain@students.mq.edu.au`

[**Free Accepted Manuscript (PDF)**](https://smzainbd.github.io/gaze-regularized-swin-dental/accepted_manuscript.pdf) | [**Project Page & Video**](https://smzainbd.github.io/gaze-regularized-swin-dental/) | [**Zenodo Archive**](https://doi.org/10.5281/zenodo.25232480)
<!-- Uncomment once Springer Online First DOI is live:
[**Journal Article (DOI)**](https://doi.org/10.1007/...) |
-->

---

## Overview

Radiologist eye-tracking has been proposed as a training-time signal to improve medical lesion detection and steer transformer attention toward clinically relevant anatomy. We test this hypothesis on dental panoramic radiographs using an **ablation-controlled, faithfulness-audited protocol** across **47 paired training runs** and **6 audit suites**:

- **Phase 1 (Domain pre-training):** ImageNet-pretrained Swin-Tiny (`microsoft/swin-tiny-patch4-window7-224`) with rank-8 LoRA (`α = 16`) + U-Net spatial decoder trained on **OralXrays-9** (12,688 panoramics).
- **Phase 2 (Controlled fine-tuning):** Fine-tuned on **Tufts Dental Database (TDD)** (900-image 5-fold CV pool + 100-image held-out test set, single-radiologist 48×48 gaze maps) with final-stage 7×7 KL gaze regularization (`λ_max = 0.05`, plus a 100× sweep across `λ_max ∈ {0, 0.05, 0.2, 1.0, 5.0}`) against an identically seeded **`λ = 0` ablation** and an external **ResNet-50** baseline.
- **Independent OOD probe:** Zero-shot evaluation on **DENTEX** (1,005 diagnosis-labeled panoramics).

<!-- Drop Figure1.png and Figure10.png into assets/ to render directly on GitHub -->
<p align="center">
  <img src="assets/Figure1.png" alt="Two-Stage Gaze-Regularized LoRA Swin-T Architecture" width="90%">
</p>

---

## Key Verified Results

| Evaluation Axis | Gaze Arm (`λ_max = 0.05`) | Matched Ablation (`λ = 0`) | Paired Contrast (`Gaze − Ablation`) |
| :--- | :---: | :---: | :---: |
| **Phase-2 vs. Phase-1 (Pooled CV, n = 900, seed 42)** | `0.675 ± 0.036` | `0.676 ± 0.039` | Phase-2 − Phase-1: `+0.055 [0.025, 0.086]` |
| **3-Seed Grand Mean CV AUROC (30 folds: seeds 42, 123, 2026)** | `0.675 ± 0.001` | `0.677 ± 0.004` | `−0.002 ± 0.005` |
| **15-Checkpoint Seed-Averaged Held-Out Test AUROC (n = 100)** | `0.618 [0.496, 0.734]` | `0.622 [0.499, 0.739]` | `−0.004 [−0.021, +0.013]` |
| **External ResNet-50 Baseline (seed 42)** | CV `0.662 ± 0.020` | Test `0.611 [0.478, 0.736]` | — |
| **100× Weight Sweep (`λ_max`: 0 → 5.0, seed 42)** | Train KL `1.587 → 1.503` · Val KL `1.541 → 1.469` | Test NSS `0.016 → 0.078` | CV AUROC flat (`0.676 → 0.673`) |
| **Matched 17-Epoch Refit Faithfulness (AOPC-AUC, `β = 0.5`)** | `0.248 [0.218, 0.278]` | `0.252 [0.220, 0.283]` | `−0.0034 [−0.0117, +0.0045]` |
| **Logit-Branch Decomposition (`z = z_glob + 0.5·max s`)** | `z_glob` `0.530` / MIL `0.655` / `z` `0.623` | `z_glob` `0.532` / MIL `0.666` / `z` `0.656` | Single refit `z`: `−0.033 [−0.061, −0.007]` |
| **DENTEX OOD Transfer (n = 1,005; 93.1% positive)** | `0.482 [0.413, 0.552]` (gaze refit) | `0.518 [0.447, 0.589]` (Phase-1) | `[−0.129, +0.049]` |

**Takeaway:** Under single-scale 7×7 KL regularization at 224×224 across `λ_max ∈ [0, 5.0]`, the gaze term actively reduces KL divergence and nudges attention slightly toward gaze, yet does **not** improve lesion detection, OOD transfer, or AOPC faithfulness over matched non-gaze fine-tuning. Three mechanisms explain the null: (1) `224 × 224` spatial compression of millimeter-scale periapical lesions, (2) architectural decoupling where the spatial MIL decoder branch (`0.655–0.666`) dominates over the near-chance global branch (`0.530–0.532`), and (3) a permissive single-scale KL-only objective on a single-reader corpus.

<p align="center">
  <img src="assets/Figure10.png" alt="100x Lambda Dose-Response Curves" width="95%">
</p>

---

## Repository Structure & Reusable Audit Suite

```text
.
├── config.json                  # Centralized experiment configuration (stage2_cls_seg_blend = 0.5)
├── splits/                      # Exact stratified 900/100 TDD splits & 5-fold CV CSVs (seed 42)
├── core_modules.py              # Swin-T + LoRA + U-Net decoder architecture & blended head
├── dental_dataset.py            # TDD, OralXrays-9, and DENTEX datasets & paired augmentations
├── stage2_cv.py / stage2_refit.py / resnet_external_baseline.py
├── paper_figures.py             # Paper figure generator (figures/)
├── review_1/
│   ├── code/
│   │   ├── r1_common.py         # Paired-stream seeding, dataset loaders, stage-2 config helper
│   │   ├── r1_train_runner.py   # Training runner: Block A (3-seed CV), Block B (λ sweep), Block C (refits)
│   │   ├── r1_eval_audit.py     # Reusable audit engine: bootstrap, NSS/CC, AOPC, logit decomp, complexity
│   │   └── r1_figures.py        # CPU-only publication figure generator (KL curves, dose-response, Fig. 1)
│   └── results/tables/          # Machine-readable R1/R2 summary JSON/CSV artifacts
├── results/                     # Stage 1, Stage 2, and ResNet-50 prediction & summary artifacts
├── assets/                      # README figures (Figure1, Figure4, Figure6, Figure9, Figure10)
├── docs/                        # GitHub Pages project site (index.html, accepted_manuscript.pdf)
├── LICENSE                      # MIT License
└── CITATION.cff                 # Machine-readable citation metadata
```

---

## Reproducing Experiments & Audits

### 1. Environment Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Training Blocks (`review_1/code/r1_train_runner.py`)
```bash
# Quick smoke test
python review_1/code/r1_train_runner.py --block smoke --drive-root /path/to/DENTAL --local-data-root /tmp/tdd_local

# Block A: 3-seed paired 5-fold CV (seeds 42, 123, 2026; 30 folds)
python review_1/code/r1_train_runner.py --block A --drive-root /path/to/DENTAL --local-data-root /tmp/tdd_local

# Block B: 100x regularization sweep (λ_max ∈ {0.2, 1.0, 5.0}; 15 folds)
python review_1/code/r1_train_runner.py --block B --drive-root /path/to/DENTAL --local-data-root /tmp/tdd_local

# Block C: Matched 17-epoch full-pool refits (gaze vs. ablation)
python review_1/code/r1_train_runner.py --block C --drive-root /path/to/DENTAL --local-data-root /tmp/tdd_local
```

### 3. Run Standalone Audit Suites (`review_1/code/r1_eval_audit.py`)
Each audit can be invoked independently (`all`, `3seed`, `table4`, `nss_cc`, `faithfulness`, `logit`, `complexity`):
```bash
python review_1/code/r1_eval_audit.py --task all --drive-root /path/to/DENTAL --local-data-root /tmp/tdd_local
```

### 4. Regenerate Figures (CPU-Only)
```bash
python review_1/code/r1_figures.py --fig all --result-dir /path/to/review_1/result
python paper_figures.py
```

---

## Datasets

Raw radiographs are **not** redistributed in this repository. Download the three public corpora directly from their original sources:
1. **Tufts Dental Database (TDD):** Panetta et al., *IEEE JBHI* 2022 (`doi:10.1109/JBHI.2021.3117575`).
2. **OralXrays-9:** Chen et al., *CVPR* 2025 (`doi:10.1109/CVPR52734.2025.01451`).
3. **DENTEX:** Hamamci et al., *arXiv:2305.19112* (2023).

---

## Citation

If you use this code, fold splits, or faithfulness-auditing protocol, please cite the paper (and/or the Zenodo software archive [`10.5281/zenodo.25232480`](https://doi.org/10.5281/zenodo.25232480)):

```bibtex
@article{zain2026gaze_dental,
  title   = {Single-scale KL gaze regularization of LoRA-adapted Swin Transformer attention does not improve lesion detection on dental panoramic radiographs: a controlled negative-result study},
  author  = {Zain, S M and Mahamud, Eram},
  journal = {Journal of Imaging Informatics in Medicine},
  year    = {2026},
  note    = {Accepted for publication; Manuscript ID JDIM-D-26-03923R2}
}
```
*(Update `doi` and `volume/pages` once Online First is live.)*
