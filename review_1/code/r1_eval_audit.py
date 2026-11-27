"""
Block D Inference, Statistical Audit & Complexity Profiling Engine
(review_1/code/r1_eval_audit.py).

Read-only against original DENTAL/ files; writes all outputs strictly under
review_1/result/tables/.

Covers:
  - R1.3: 3-seed paired CV + ensemble summary (no pseudoreplication across 15 folds).
  - R2.6: Uniform Table 4 (5-fold mean +/- SD CV val AUROC; 5-fold ensemble held-out
          test AUROC [95% bootstrap CI]) across lambda in {0, 0.05, 0.2, 1.0, 5.0}
          plus Stage-1 zero-shot baseline (read-only from DENTAL/results/).
  - R2.4b: Manipulation check NSS & CC on BOTH unaugmented tdd_train_eval and tdd_test
           for (a) 5-fold CV models across all lambdas and (b) matched Block C refits.
  - R1.4: Matched full-pool refit-vs-refit threshold-free faithfulness (AOPC, NSS, CC)
          with paired bootstrap 95% CIs (plus parity check vs. original refit ckpt).
  - R2.2: Architectural logit-branch decomposition (z_glob vs. 0.5 * max s(h,w)).
  - R2.9: Parameter counts, FLOPs/MACs (best-effort profiler), GPU/CPU latency,
          peak VRAM, and per-fold training wall-clock time for Swin-T+LoRA
          (Gaze & Ablation) and ResNet-50 baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn

from r1_common import (
    ReviewPaths,
    atomic_write_json,
    attach_drive_code_to_syspath,
    build_seeded_refit_loaders,
    build_seeded_tdd_loaders,
    build_stage2_model_and_optimizer,
    load_stage2_config,
    safe_torch_load,
    setup_review_paths,
    stage_tdd_to_local,
)
from r1_train_runner import format_lambda_tag, make_run_id


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_model_from_ckpt(
    ckpt_path: str,
    cfg: Dict[str, Any],
    paths: ReviewPaths,
    device: torch.device,
) -> Any:
    model, _ = build_stage2_model_and_optimizer(cfg, paths, device, load_stage1=False)
    ck = safe_torch_load(ckpt_path, map_location=device)
    state = ck.get("model", ck) if isinstance(ck, dict) else ck
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"Checkpoint {ckpt_path} missing keys: {res.missing_keys[:8]}")
    model.eval()
    return model


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([float(v) for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


def _load_arm_fold_artifacts(
    paths: ReviewPaths,
    arm_tag: str,
    seed: int,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
) -> Dict[str, Any]:
    """Load summaries and test predictions for all 5 folds of a (seed, arm_tag) run."""
    val_aurocs: List[float] = []
    train_kls_best: List[float] = []
    val_kls_best: List[float] = []
    test_probs_folds: List[np.ndarray] = []
    test_targets_ref: Optional[np.ndarray] = None
    test_ids_ref: Optional[np.ndarray] = None
    summaries: List[Dict[str, Any]] = []

    for fold in folds:
        run_id = make_run_id("cv", arm_tag, seed, fold)
        s_path = os.path.join(paths.summary_dir, f"{run_id}_summary.json")
        p_path = os.path.join(paths.table_dir, f"{run_id}_preds.npz")
        if not os.path.isfile(s_path) or not os.path.isfile(p_path):
            raise FileNotFoundError(
                f"Missing completed fold artifact for {run_id}: {s_path} / {p_path}"
            )
        s = _load_json(s_path)
        if s.get("status") != "completed":
            raise RuntimeError(f"Run {run_id} is not completed (status={s.get('status')})")
        summaries.append(s)

        val_m = s.get("val_metrics", {})
        val_aurocs.append(float(val_m.get("AUROC", float("nan"))))
        val_kls_best.append(float(val_m.get("gaze_kl", float("nan"))))

        h_path = os.path.join(paths.history_dir, f"{run_id}_history.json")
        if not os.path.isfile(h_path):
            h_path = s.get("history_path")
        if h_path and os.path.isfile(h_path):
            with open(h_path, "r", encoding="utf-8") as hf:
                hist = json.load(hf)
            if hist:
                best_ep = int(s.get("best_epoch", len(hist) - 1))
                matched = [r for r in hist if int(r.get("epoch", -1)) == best_ep]
                rec = matched[-1] if matched else hist[-1]
                train_kls_best.append(float(rec.get("train_kl", float("nan"))))

        npz = np.load(p_path, allow_pickle=True)
        t_targets = np.asarray(npz["test_targets"], dtype=np.int64)
        t_probs = np.asarray(npz["test_probs"], dtype=np.float64)
        t_ids = np.asarray(npz["test_image_ids"])
        if test_targets_ref is None:
            test_targets_ref = t_targets
            test_ids_ref = t_ids
        else:
            if not np.array_equal(test_targets_ref, t_targets):
                raise RuntimeError(f"Test target mismatch in {run_id}")
            if not np.array_equal(test_ids_ref, t_ids):
                raise RuntimeError(f"Test image_id order mismatch in {run_id}")
        test_probs_folds.append(t_probs)

    ens_probs = np.mean(np.stack(test_probs_folds, axis=0), axis=0)
    return {
        "arm_tag": arm_tag,
        "seed": int(seed),
        "val_aurocs": val_aurocs,
        "val_auroc_stats": _mean_std(val_aurocs),
        "val_kl_best_stats": _mean_std(val_kls_best),
        "train_kl_best_stats": _mean_std(train_kls_best),
        "test_targets": test_targets_ref,
        "test_image_ids": test_ids_ref,
        "test_probs_folds": test_probs_folds,
        "test_probs_ensemble": ens_probs,
        "summaries": summaries,
    }


# ---------------------------------------------------------------------------
# 1. Block A 3-Seed Paired Summary (R1.3)
# ---------------------------------------------------------------------------

def audit_block_a_3seed(
    paths: ReviewPaths,
    seeds: Sequence[int] = (42, 123, 2026),
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """
    Aggregate Block A 3-seed paired CV results without pseudoreplication across 15 folds.
    Reports per-seed 5-fold CV val AUROC, per-seed 5-fold ensemble held-out AUROC &
    paired delta CI, grand mean +/- SD across S=3 seeds, and 15-checkpoint ensemble CI.
    """
    attach_drive_code_to_syspath(paths)
    from negative_result_stats import (  # type: ignore
        _safe_auroc,
        bootstrap_ci,
        bootstrap_paired_diff_ci,
    )

    per_seed_rows: List[Dict[str, Any]] = []
    all_gaze_probs_15: List[np.ndarray] = []
    all_ablation_probs_15: List[np.ndarray] = []
    test_y_ref: Optional[np.ndarray] = None

    for seed in seeds:
        gaze = _load_arm_fold_artifacts(paths, "gaze", int(seed), folds)
        abl = _load_arm_fold_artifacts(paths, "ablation", int(seed), folds)
        test_y = gaze["test_targets"]
        if not np.array_equal(gaze["test_image_ids"], abl["test_image_ids"]):
            raise RuntimeError(f"Gaze vs Ablation test image_id mismatch for seed={seed}")
        if test_y_ref is None:
            test_y_ref = test_y

        g_ens_ci = bootstrap_ci(test_y, gaze["test_probs_ensemble"], n_boot=n_boot, seed=42)
        a_ens_ci = bootstrap_ci(test_y, abl["test_probs_ensemble"], n_boot=n_boot, seed=42)
        diff_ci = bootstrap_paired_diff_ci(
            test_y, abl["test_probs_ensemble"], gaze["test_probs_ensemble"], n_boot=n_boot, seed=42
        )

        all_gaze_probs_15.extend(gaze["test_probs_folds"])
        all_ablation_probs_15.extend(abl["test_probs_folds"])

        per_seed_rows.append({
            "seed": int(seed),
            "gaze_cv_val_auroc_mean": gaze["val_auroc_stats"]["mean"],
            "gaze_cv_val_auroc_std": gaze["val_auroc_stats"]["std"],
            "ablation_cv_val_auroc_mean": abl["val_auroc_stats"]["mean"],
            "ablation_cv_val_auroc_std": abl["val_auroc_stats"]["std"],
            "cv_val_delta_gaze_minus_ablation": (
                gaze["val_auroc_stats"]["mean"] - abl["val_auroc_stats"]["mean"]
            ),
            "gaze_test_ens_auroc": _safe_auroc(test_y, gaze["test_probs_ensemble"]),
            "gaze_test_ens_ci_low": g_ens_ci["lower"],
            "gaze_test_ens_ci_high": g_ens_ci["upper"],
            "ablation_test_ens_auroc": _safe_auroc(test_y, abl["test_probs_ensemble"]),
            "ablation_test_ens_ci_low": a_ens_ci["lower"],
            "ablation_test_ens_ci_high": a_ens_ci["upper"],
            "test_ens_delta_mean": diff_ci["mean_diff"],
            "test_ens_delta_ci_low": diff_ci["lower"],
            "test_ens_delta_ci_high": diff_ci["upper"],
        })

    grand = {
        "n_seeds": len(per_seed_rows),
        "gaze_cv_val_auroc_across_seeds": _mean_std([r["gaze_cv_val_auroc_mean"] for r in per_seed_rows]),
        "ablation_cv_val_auroc_across_seeds": _mean_std([r["ablation_cv_val_auroc_mean"] for r in per_seed_rows]),
        "gaze_test_ens_auroc_across_seeds": _mean_std([r["gaze_test_ens_auroc"] for r in per_seed_rows]),
        "ablation_test_ens_auroc_across_seeds": _mean_std([r["ablation_test_ens_auroc"] for r in per_seed_rows]),
        "test_ens_delta_across_seeds": _mean_std([r["test_ens_delta_mean"] for r in per_seed_rows]),
    }

    gaze_15_probs = np.mean(np.stack(all_gaze_probs_15, axis=0), axis=0)
    abl_15_probs = np.mean(np.stack(all_ablation_probs_15, axis=0), axis=0)
    ens15_gaze_ci = bootstrap_ci(test_y_ref, gaze_15_probs, n_boot=n_boot, seed=42)
    ens15_abl_ci = bootstrap_ci(test_y_ref, abl_15_probs, n_boot=n_boot, seed=42)
    ens15_diff_ci = bootstrap_paired_diff_ci(
        test_y_ref, abl_15_probs, gaze_15_probs, n_boot=n_boot, seed=42
    )

    payload = {
        "per_seed": per_seed_rows,
        "grand_across_seeds": grand,
        "ensemble_15ckpt_test": {
            "gaze_auroc": _safe_auroc(test_y_ref, gaze_15_probs),
            "gaze_ci": ens15_gaze_ci,
            "ablation_auroc": _safe_auroc(test_y_ref, abl_15_probs),
            "ablation_ci": ens15_abl_ci,
            "paired_diff_gaze_minus_ablation": ens15_diff_ci,
        },
    }
    atomic_write_json(os.path.join(paths.table_dir, "r1_block_a_3seed_summary.json"), payload)
    pd.DataFrame(per_seed_rows).to_csv(
        os.path.join(paths.table_dir, "r1_block_a_3seed_table.csv"), index=False
    )
    return payload


# ---------------------------------------------------------------------------
# 2. Uniform Table 4 Across All Lambdas (R2.6 & R2.4c)
# ---------------------------------------------------------------------------

def audit_uniform_table4(
    paths: ReviewPaths,
    lambdas: Sequence[float] = (0.0, 0.05, 0.2, 1.0, 5.0),
    seed: int = 42,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """
    Build uniform Table 4: 5-fold mean +/- SD for CV val AUROC and 5-fold
    probability-ensemble AUROC [95% bootstrap CI] for held-out test AUROC.
    Also appends the read-only Stage-1 zero-shot row if available in DENTAL/results/.
    """
    attach_drive_code_to_syspath(paths)
    from negative_result_stats import (  # type: ignore
        _safe_auroc,
        bootstrap_ci,
        bootstrap_paired_diff_ci,
    )

    abl_art = _load_arm_fold_artifacts(paths, format_lambda_tag(0.0), seed, folds)
    test_y = abl_art["test_targets"]
    abl_probs = abl_art["test_probs_ensemble"]

    rows: List[Dict[str, Any]] = []

    # Optional Stage-1 zero-shot baseline row from read-only DENTAL/results/
    s1_report_path = os.path.join(paths.drive_root, "results", "stage2_part1_negative_report.json")
    s1_preds_path = os.path.join(paths.drive_root, "results", "stage2_part1_test_predictions.csv")
    if os.path.isfile(s1_report_path) and os.path.isfile(s1_preds_path):
        s1_rep = _load_json(s1_report_path)
        s1_val_rows = s1_rep.get("cv_stage1_fold_metrics", [])
        s1_val_stats = _mean_std([r.get("val_AUROC") for r in s1_val_rows])
        s1_df = pd.read_csv(s1_preds_path)
        if "prob_stage1" in s1_df.columns and "has_lesion_gt" in s1_df.columns and len(s1_df) == len(test_y) and np.array_equal(s1_df["has_lesion_gt"].values.astype(np.int64), test_y):
            s1_probs = s1_df["prob_stage1"].values.astype(np.float64)
            s1_ci = bootstrap_ci(test_y, s1_probs, n_boot=n_boot, seed=42)
            s1_diff = bootstrap_paired_diff_ci(test_y, abl_probs, s1_probs, n_boot=n_boot, seed=42)
            rows.append({
                "gaze_lambda_max": float("nan"),
                "arm_tag": "stage1_zero_shot",
                "seed": int(seed),
                "cv_val_auroc_mean": s1_val_stats["mean"],
                "cv_val_auroc_std": s1_val_stats["std"],
                "test_ens_auroc": _safe_auroc(test_y, s1_probs),
                "test_ens_ci_low": s1_ci["lower"],
                "test_ens_ci_high": s1_ci["upper"],
                "delta_vs_ablation_mean": s1_diff["mean_diff"],
                "delta_vs_ablation_ci_low": s1_diff["lower"],
                "delta_vs_ablation_ci_high": s1_diff["upper"],
                "train_kl_at_best_mean": float("nan"),
                "train_kl_at_best_std": float("nan"),
                "val_kl_at_best_mean": float("nan"),
                "val_kl_at_best_std": float("nan"),
            })

    for lam in lambdas:
        tag = format_lambda_tag(lam)
        art = abl_art if abs(float(lam)) < 1e-12 else _load_arm_fold_artifacts(paths, tag, seed, folds)
        ens_probs = art["test_probs_ensemble"]
        test_ci = bootstrap_ci(test_y, ens_probs, n_boot=n_boot, seed=42)
        diff_vs_abl = bootstrap_paired_diff_ci(test_y, abl_probs, ens_probs, n_boot=n_boot, seed=42)

        rows.append({
            "gaze_lambda_max": float(lam),
            "arm_tag": tag,
            "seed": int(seed),
            "cv_val_auroc_mean": art["val_auroc_stats"]["mean"],
            "cv_val_auroc_std": art["val_auroc_stats"]["std"],
            "test_ens_auroc": _safe_auroc(test_y, ens_probs),
            "test_ens_ci_low": test_ci["lower"],
            "test_ens_ci_high": test_ci["upper"],
            "delta_vs_ablation_mean": diff_vs_abl["mean_diff"],
            "delta_vs_ablation_ci_low": diff_vs_abl["lower"],
            "delta_vs_ablation_ci_high": diff_vs_abl["upper"],
            "train_kl_at_best_mean": art["train_kl_best_stats"]["mean"],
            "train_kl_at_best_std": art["train_kl_best_stats"]["std"],
            "val_kl_at_best_mean": art["val_kl_best_stats"]["mean"],
            "val_kl_at_best_std": art["val_kl_best_stats"]["std"],
        })

    payload = {
        "convention": "5-fold mean +/- SD (CV val) | 5-fold prob-ensemble [95% boot CI] (test)",
        "rows": rows,
    }
    atomic_write_json(os.path.join(paths.table_dir, "r1_table4_uniform.json"), payload)
    pd.DataFrame(rows).to_csv(os.path.join(paths.table_dir, "r1_table4_uniform.csv"), index=False)
    return payload


# ---------------------------------------------------------------------------
# 3. Train & Test NSS / CC Manipulation Check (R2.4b)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_loader_nss_cc(
    model: Any,
    loader: Any,
    device: torch.device,
    paths: ReviewPaths,
) -> Dict[str, np.ndarray]:
    """Compute per-image NSS and CC on an unaugmented DataLoader."""
    attach_drive_code_to_syspath(paths)
    from faithfulness_metrics import cc_score, nss_score, upsample_map  # type: ignore

    model.eval()
    nss_list: List[float] = []
    cc_list: List[float] = []
    id_list: List[str] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        _, _, last_attn, _ = model(images)
        attn_np = last_attn.detach().cpu().numpy()
        gaze_np = batch["gaze_map"].cpu().numpy()
        has_gaze = batch["has_gaze_map"].cpu().numpy().astype(bool)
        raw_ids = batch.get("image_id", batch.get("id", [""] * len(attn_np)))

        for i in range(len(attn_np)):
            if not has_gaze[i]:
                continue
            g = gaze_np[i][0] if gaze_np[i].ndim == 3 else gaze_np[i]
            a = attn_np[i]
            if a.shape != g.shape:
                a = upsample_map(a, g.shape[-2:])
            nss_list.append(float(nss_score(a, g)))
            cc_list.append(float(cc_score(a, g)))
            id_list.append(str(raw_ids[i]))

    return {
        "nss": np.asarray(nss_list, dtype=np.float64),
        "cc": np.asarray(cc_list, dtype=np.float64),
        "image_ids": np.asarray(id_list),
    }


def audit_manipulation_nss_cc(
    paths: ReviewPaths,
    device: torch.device,
    lambdas: Sequence[float] = (0.0, 0.05, 0.2, 1.0, 5.0),
    seed: int = 42,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    n_boot: int = 2000,
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """
    R2.4b dual manipulation check: compute NSS & CC on BOTH unaugmented tdd_train_eval
    and tdd_test for (a) 5-fold CV models across lambdas and (b) matched Block C refits.
    """
    staged = data_root or stage_tdd_to_local(paths)
    attach_drive_code_to_syspath(paths)
    from faithfulness_metrics import bootstrap_mean_ci, bootstrap_paired_diff_ci  # type: ignore

    cfg = load_stage2_config(paths)
    cv_rows: List[Dict[str, Any]] = []

    for lam in lambdas:
        tag = format_lambda_tag(lam)
        fold_train_nss: List[float] = []
        fold_train_cc: List[float] = []
        fold_test_nss: List[float] = []
        fold_test_cc: List[float] = []

        for fold in folds:
            run_id = make_run_id("cv", tag, seed, fold)
            ckpt = os.path.join(paths.ckpt_dir, f"{run_id}_best.pth")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"Missing CV checkpoint for {run_id}: {ckpt}")
            loaders = build_seeded_tdd_loaders(cfg, paths, staged, fold=int(fold), seed=seed)
            model = _load_model_from_ckpt(ckpt, cfg, paths, device)
            tr_res = _compute_loader_nss_cc(model, loaders["tdd_train_eval"], device, paths)
            te_res = _compute_loader_nss_cc(model, loaders["tdd_test"], device, paths)
            fold_train_nss.append(float(np.nanmean(tr_res["nss"])))
            fold_train_cc.append(float(np.nanmean(tr_res["cc"])))
            fold_test_nss.append(float(np.nanmean(te_res["nss"])))
            fold_test_cc.append(float(np.nanmean(te_res["cc"])))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        tr_nss_s = _mean_std(fold_train_nss)
        tr_cc_s = _mean_std(fold_train_cc)
        te_nss_s = _mean_std(fold_test_nss)
        te_cc_s = _mean_std(fold_test_cc)
        cv_rows.append({
            "source": "cv_5fold",
            "gaze_lambda_max": float(lam),
            "arm_tag": tag,
            "train_nss_mean": tr_nss_s["mean"],
            "train_nss_std": tr_nss_s["std"],
            "train_cc_mean": tr_cc_s["mean"],
            "train_cc_std": tr_cc_s["std"],
            "test_nss_mean": te_nss_s["mean"],
            "test_nss_std": te_nss_s["std"],
            "test_cc_mean": te_cc_s["mean"],
            "test_cc_std": te_cc_s["std"],
        })

    # (b) Matched Block C refits on all 900 train images + 100 test images
    refit_loaders = build_seeded_refit_loaders(cfg, paths, staged, seed=seed)
    refit_results: Dict[str, Any] = {}
    refit_raw: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    for tag in ("gaze", "ablation"):
        run_id = make_run_id("refit", tag, seed)
        ckpt = os.path.join(paths.ckpt_dir, f"{run_id}_best.pth")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Missing Block C refit checkpoint: {ckpt}")
        model = _load_model_from_ckpt(ckpt, cfg, paths, device)
        tr_res = _compute_loader_nss_cc(model, refit_loaders["tdd_train_eval"], device, paths)
        te_res = _compute_loader_nss_cc(model, refit_loaders["tdd_test"], device, paths)
        refit_raw[tag] = {"train": tr_res, "test": te_res}
        refit_results[tag] = {
            "train_nss_ci": bootstrap_mean_ci(tr_res["nss"], n_boot=n_boot, seed=42),
            "train_cc_ci": bootstrap_mean_ci(tr_res["cc"], n_boot=n_boot, seed=42),
            "test_nss_ci": bootstrap_mean_ci(te_res["nss"], n_boot=n_boot, seed=42),
            "test_cc_ci": bootstrap_mean_ci(te_res["cc"], n_boot=n_boot, seed=42),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for split_name in ("train", "test"):
        if not np.array_equal(
            refit_raw["ablation"][split_name]["image_ids"],
            refit_raw["gaze"][split_name]["image_ids"],
        ):
            raise RuntimeError(f"Refit NSS/CC image_id alignment mismatch on split={split_name}")

    refit_paired = {
        "train_nss_gaze_minus_ablation": bootstrap_paired_diff_ci(
            refit_raw["ablation"]["train"]["nss"],
            refit_raw["gaze"]["train"]["nss"],
            n_boot=n_boot,
            seed=42,
        ),
        "train_cc_gaze_minus_ablation": bootstrap_paired_diff_ci(
            refit_raw["ablation"]["train"]["cc"],
            refit_raw["gaze"]["train"]["cc"],
            n_boot=n_boot,
            seed=42,
        ),
        "test_nss_gaze_minus_ablation": bootstrap_paired_diff_ci(
            refit_raw["ablation"]["test"]["nss"],
            refit_raw["gaze"]["test"]["nss"],
            n_boot=n_boot,
            seed=42,
        ),
        "test_cc_gaze_minus_ablation": bootstrap_paired_diff_ci(
            refit_raw["ablation"]["test"]["cc"],
            refit_raw["gaze"]["test"]["cc"],
            n_boot=n_boot,
            seed=42,
        ),
    }

    payload = {
        "cv_5fold_by_lambda": cv_rows,
        "matched_refit_900train_100test": refit_results,
        "matched_refit_paired_diff": refit_paired,
    }
    atomic_write_json(os.path.join(paths.table_dir, "r1_manipulation_nss_cc.json"), payload)
    pd.DataFrame(cv_rows).to_csv(
        os.path.join(paths.table_dir, "r1_manipulation_nss_cc.csv"), index=False
    )
    return payload


# ---------------------------------------------------------------------------
# 4. Matched Refit-vs-Refit Threshold-Free Faithfulness (R1.4)
# ---------------------------------------------------------------------------

def _eval_faithfulness_on_loader(
    model: Any,
    loader: Any,
    device: torch.device,
    paths: ReviewPaths,
    k_levels: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.50),
) -> pd.DataFrame:
    attach_drive_code_to_syspath(paths)
    from faithfulness_metrics import per_image_aopc_and_alignment  # type: ignore

    rows: List[Dict[str, Any]] = []
    for batch in loader:
        res = per_image_aopc_and_alignment(model, batch, device, k_levels=k_levels)
        B = len(res["aopc_auc"])
        ids = res["ids"] if res["ids"] is not None else [f"img_{i}" for i in range(B)]
        for i in range(B):
            row: Dict[str, Any] = {
                "image_id": str(ids[i]),
                "prob": float(res["probs"][i]),
                "aopc_auc": float(res["aopc_auc"][i]),
                "nss": float(res["nss"][i]),
                "cc": float(res["cc"][i]),
                "has_gaze": bool(res["has_gaze"][i]),
            }
            for k in k_levels:
                key = f"k_{int(k * 100)}pct"
                row[key] = float(res["drops"][key][i])
            rows.append(row)
    return pd.DataFrame(rows)


def audit_matched_refit_faithfulness(
    paths: ReviewPaths,
    device: torch.device,
    seed: int = 42,
    k_levels: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.50),
    n_boot: int = 2000,
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """
    R1.4: Paired threshold-free faithfulness comparison between matched 17-epoch
    full-pool refits (r1_refit_gaze_s42_best.pth vs r1_refit_ablation_s42_best.pth),
    plus optional parity check against original DENTAL/checkpoints/stage2_refit_best.pth.
    """
    staged = data_root or stage_tdd_to_local(paths)
    attach_drive_code_to_syspath(paths)
    from faithfulness_metrics import bootstrap_mean_ci, bootstrap_paired_diff_ci  # type: ignore

    cfg = load_stage2_config(paths)
    loaders = build_seeded_refit_loaders(cfg, paths, staged, seed=seed)
    test_loader = loaders["tdd_test"]

    gaze_ckpt = os.path.join(paths.ckpt_dir, f"{make_run_id('refit', 'gaze', seed)}_best.pth")
    abl_ckpt = os.path.join(paths.ckpt_dir, f"{make_run_id('refit', 'ablation', seed)}_best.pth")

    gaze_model = _load_model_from_ckpt(gaze_ckpt, cfg, paths, device)
    df_gaze = _eval_faithfulness_on_loader(gaze_model, test_loader, device, paths, k_levels)
    del gaze_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    abl_model = _load_model_from_ckpt(abl_ckpt, cfg, paths, device)
    df_abl = _eval_faithfulness_on_loader(abl_model, test_loader, device, paths, k_levels)
    del abl_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    merged = df_gaze.merge(df_abl, on="image_id", suffixes=("_gaze", "_ablation"))
    if len(merged) != len(df_gaze) or len(merged) != len(df_abl):
        raise RuntimeError(
            f"Faithfulness paired merge count mismatch: merged={len(merged)}, "
            f"gaze={len(df_gaze)}, ablation={len(df_abl)}"
        )
    merged.to_csv(
        os.path.join(paths.table_dir, "r1_matched_refit_faithfulness_per_image.csv"),
        index=False,
    )

    metric_cols = ["aopc_auc", "nss", "cc"] + [f"k_{int(k * 100)}pct" for k in k_levels]
    summary: Dict[str, Any] = {
        "gaze_refit": {},
        "ablation_refit": {},
        "paired_diff_gaze_minus_ablation": {},
    }
    for col in metric_cols:
        g_vals = merged[f"{col}_gaze"].values
        a_vals = merged[f"{col}_ablation"].values
        summary["gaze_refit"][col] = bootstrap_mean_ci(g_vals, n_boot=n_boot, seed=42)
        summary["ablation_refit"][col] = bootstrap_mean_ci(a_vals, n_boot=n_boot, seed=42)
        summary["paired_diff_gaze_minus_ablation"][col] = bootstrap_paired_diff_ci(
            a_vals, g_vals, n_boot=n_boot, seed=42
        )

    if os.path.isfile(paths.gaze_refit_ckpt):
        orig_model = _load_model_from_ckpt(paths.gaze_refit_ckpt, cfg, paths, device)
        df_orig = _eval_faithfulness_on_loader(orig_model, test_loader, device, paths, k_levels)
        del orig_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        summary["original_stage2_refit_parity"] = {
            col: bootstrap_mean_ci(df_orig[col].values, n_boot=n_boot, seed=42)
            for col in ("aopc_auc", "nss", "cc")
        }

    atomic_write_json(os.path.join(paths.table_dir, "r1_matched_refit_faithfulness.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# 5. Logit-Branch Architectural Decomposition (R2.2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _decompose_model_logits(
    model: Any,
    loader: Any,
    device: torch.device,
    paths: ReviewPaths,
) -> Dict[str, Any]:
    """
    Compute mil_logits = seg_map.flatten(1).max(dim=1).values.unsqueeze(1)
    and z_glob = cls_logits - beta * mil_logits without modifying core_modules.py.
    """
    attach_drive_code_to_syspath(paths)
    from negative_result_stats import _safe_auroc  # type: ignore

    model.eval()
    beta = float(getattr(model, "_cls_seg_blend", 0.5))
    z_glob_all: List[float] = []
    mil_term_all: List[float] = []
    cls_all: List[float] = []
    y_all: List[int] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        cls_logits, seg_map, _, _ = model(images)
        mil_logits = seg_map.flatten(1).max(dim=1).values.unsqueeze(1)
        mil_term = beta * mil_logits
        z_glob = cls_logits - mil_term

        z_glob_all.extend(z_glob.reshape(-1).cpu().numpy().tolist())
        mil_term_all.extend(mil_term.reshape(-1).cpu().numpy().tolist())
        cls_all.extend(cls_logits.reshape(-1).cpu().numpy().tolist())
        y_all.extend(batch["has_lesion_gt"].reshape(-1).cpu().numpy().astype(int).tolist())

    zg = np.asarray(z_glob_all, dtype=np.float64)
    mt = np.asarray(mil_term_all, dtype=np.float64)
    cl = np.asarray(cls_all, dtype=np.float64)
    y = np.asarray(y_all, dtype=np.int64)

    mean_abs_zg = float(np.mean(np.abs(zg)))
    mean_abs_mt = float(np.mean(np.abs(mt)))

    def _safe_corr(fn: Any, a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan")
        r, _ = fn(a, b)
        return float(r)

    return {
        "beta": beta,
        "n_images": int(len(y)),
        "mean_abs_z_glob": mean_abs_zg,
        "mean_abs_beta_mil": mean_abs_mt,
        "magnitude_ratio_z_glob_over_mil": mean_abs_zg / max(mean_abs_mt, 1e-12),
        "pearson_z_glob_vs_cls": _safe_corr(pearsonr, zg, cl),
        "spearman_z_glob_vs_cls": _safe_corr(spearmanr, zg, cl),
        "pearson_beta_mil_vs_cls": _safe_corr(pearsonr, mt, cl),
        "spearman_beta_mil_vs_cls": _safe_corr(spearmanr, mt, cl),
        "auroc_z_glob": _safe_auroc(y, zg),
        "auroc_beta_mil": _safe_auroc(y, mt),
        "auroc_cls_logits": _safe_auroc(y, cl),
    }


def audit_logit_decomposition(
    paths: ReviewPaths,
    device: torch.device,
    seed: int = 42,
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """R2.2: Run logit-branch decomposition on matched Block C refits on tdd_test."""
    staged = data_root or stage_tdd_to_local(paths)
    cfg = load_stage2_config(paths)
    loaders = build_seeded_refit_loaders(cfg, paths, staged, seed=seed)
    test_loader = loaders["tdd_test"]

    rows: List[Dict[str, Any]] = []
    for tag in ("gaze", "ablation"):
        run_id = make_run_id("refit", tag, seed)
        ckpt = os.path.join(paths.ckpt_dir, f"{run_id}_best.pth")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"Missing refit checkpoint for R2.2: {ckpt}")
        model = _load_model_from_ckpt(ckpt, cfg, paths, device)
        rec = _decompose_model_logits(model, test_loader, device, paths)
        rec["model"] = run_id
        rows.append(rec)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {"rows": rows}
    atomic_write_json(os.path.join(paths.table_dir, "r1_logit_decomposition.json"), payload)
    pd.DataFrame(rows).to_csv(
        os.path.join(paths.table_dir, "r1_logit_decomposition.csv"), index=False
    )
    return payload


# ---------------------------------------------------------------------------
# 6. Computational Complexity & Runtime Profiling (R2.9)
# ---------------------------------------------------------------------------

def _measure_latency_ms(
    fn: Any,
    device: torch.device,
    n_warmup: int = 10,
    n_iters: int = 50,
) -> Dict[str, float]:
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms: List[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _estimate_flops(model: Any, sample_input: torch.Tensor) -> Optional[float]:
    """Best-effort forward FLOPs via thop or fvcore (returns None if unavailable)."""
    try:
        from thop import profile  # type: ignore

        macs, _ = profile(model, inputs=(sample_input,), verbose=False)
        return float(macs * 2.0)
    except Exception:
        pass
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore

        return float(FlopCountAnalysis(model, sample_input).total())
    except Exception:
        pass
    return None


def _profile_resnet50_baseline(device: torch.device) -> Optional[Dict[str, Any]]:
    """Profile ResNet-50 binary classifier baseline for R2.9 side-by-side comparison."""
    try:
        from torchvision.models import resnet50  # type: ignore

        r50 = resnet50(weights=None)
        r50.fc = nn.Linear(r50.fc.in_features, 1)
        r50 = r50.to(device).eval()
    except Exception:
        return None

    total_p = int(sum(p.numel() for p in r50.parameters()))
    trainable_p = int(sum(p.numel() for p in r50.parameters() if p.requires_grad))
    x_dev = torch.randn(1, 3, 224, 224, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_lat = _measure_latency_ms(lambda: r50(x_dev), device) if device.type == "cuda" else None
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    # Run FLOPs profiler AFTER GPU latency (thop may attach hooks/buffers)
    flops = _estimate_flops(r50, x_dev)

    r50_cpu = resnet50(weights=None)
    r50_cpu.fc = nn.Linear(r50_cpu.fc.in_features, 1)
    r50_cpu.eval()
    x_cpu = torch.randn(1, 3, 224, 224)
    cpu_lat = _measure_latency_ms(lambda: r50_cpu(x_cpu), torch.device("cpu"), n_warmup=3, n_iters=15)
    del r50_cpu, r50
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "total_params": total_p,
        "trainable_params": trainable_p,
        "trainable_pct": 100.0 * trainable_p / max(total_p, 1),
        "forward_flops_224x224": flops,
        "gpu_inference_latency_bs1": gpu_lat,
        "cpu_inference_latency_bs1": cpu_lat,
        "inference_peak_vram_mb": peak_vram,
    }


def audit_complexity_profile(
    paths: ReviewPaths,
    device: torch.device,
) -> Dict[str, Any]:
    """
    R2.9: Measure parameter counts, forward FLOPs, GPU/CPU inference latency,
    KL overhead, peak VRAM, and aggregate per-fold training wall-clock time
    for Swin-T+LoRA (Gaze & Ablation) and ResNet-50 baseline.
    """
    attach_drive_code_to_syspath(paths)
    from core_modules import compute_gaze_kl_loss  # type: ignore

    cfg = load_stage2_config(paths)
    model, _ = build_stage2_model_and_optimizer(cfg, paths, device, load_stage1=False)
    model.eval()

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    enc_trainable = int(sum(p.numel() for p in model.encoder.parameters() if p.requires_grad))
    dec_trainable = int(sum(p.numel() for p in model.decoder.parameters() if p.requires_grad))
    cls_trainable = int(sum(p.numel() for p in model.cls_head.parameters() if p.requires_grad))

    x_dev = torch.randn(1, 3, 224, 224, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_lat = _measure_latency_ms(lambda: model(x_dev), device) if device.type == "cuda" else None
    infer_peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    bs = int(cfg.get("chosen_batch_size", 64))
    dummy_attn = torch.rand(bs, 7, 7, device=device)
    dummy_gaze = torch.rand(bs, 48, 48, device=device)
    dummy_mask = torch.ones(bs, dtype=torch.bool, device=device)
    kl_lat = _measure_latency_ms(
        lambda: compute_gaze_kl_loss("DUAL_ARM", dummy_attn, dummy_gaze, dummy_mask),
        device,
        n_warmup=10,
        n_iters=50,
    )

    # Measure CPU latency before FLOPs profiling (thop may mutate model with hooks/buffers)
    model_cpu = model.to("cpu")
    x_cpu = torch.randn(1, 3, 224, 224)
    cpu_lat = _measure_latency_ms(lambda: model_cpu(x_cpu), torch.device("cpu"), n_warmup=3, n_iters=15)

    flops_forward = _estimate_flops(model_cpu, x_cpu)
    del model_cpu, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    resnet_profile = _profile_resnet50_baseline(device)

    train_timing_by_arm: Dict[str, List[float]] = {}
    epoch_timing_by_arm: Dict[str, List[float]] = {}
    vram_by_arm: Dict[str, List[float]] = {}
    resumed_by_arm: Dict[str, int] = {}
    if os.path.isdir(paths.summary_dir):
        for fname in sorted(os.listdir(paths.summary_dir)):
            if not fname.endswith("_summary.json") or not fname.startswith("r1_cv_"):
                continue
            s = _load_json(os.path.join(paths.summary_dir, fname))
            if s.get("status") != "completed":
                continue
            tag = str(s.get("arm_tag", "unknown"))
            train_timing_by_arm.setdefault(tag, []).append(float(s.get("wall_clock_sec", float("nan"))))
            epoch_timing_by_arm.setdefault(tag, []).append(float(s.get("mean_epoch_sec", float("nan"))))
            vram_by_arm.setdefault(tag, []).append(float(s.get("peak_vram_mb", float("nan"))))
            resumed_by_arm[tag] = resumed_by_arm.get(tag, 0) + (1 if s.get("was_resumed") else 0)

    arm_rows: List[Dict[str, Any]] = []
    for tag in sorted(train_timing_by_arm.keys()):
        w = _mean_std(train_timing_by_arm[tag])
        e = _mean_std(epoch_timing_by_arm[tag])
        v = _mean_std(vram_by_arm[tag])
        arm_rows.append({
            "arm_tag": tag,
            "n_folds": w["n"],
            "n_resumed_folds": resumed_by_arm.get(tag, 0),
            "wall_clock_sec_mean": w["mean"],
            "wall_clock_sec_std": w["std"],
            "mean_epoch_sec_mean": e["mean"],
            "mean_epoch_sec_std": e["std"],
            "peak_vram_mb_mean": v["mean"],
        })

    payload = {
        "hardware_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "swin_gaze_params": {
            "total": total_params,
            "trainable": trainable_params,
            "trainable_pct": 100.0 * trainable_params / max(total_params, 1),
            "encoder_lora_trainable": enc_trainable,
            "decoder_trainable": dec_trainable,
            "cls_head_trainable": cls_trainable,
        },
        "forward_flops_224x224": flops_forward,
        "gpu_inference_latency_bs1": gpu_lat,
        "cpu_inference_latency_bs1": cpu_lat,
        "inference_peak_vram_mb": infer_peak_vram_mb,
        "gaze_kl_overhead_bs64": kl_lat,
        "resnet50_baseline_profile": resnet_profile,
        "cv_training_runtime_by_arm": arm_rows,
    }
    atomic_write_json(os.path.join(paths.table_dir, "r1_complexity_profile.json"), payload)
    if arm_rows:
        pd.DataFrame(arm_rows).to_csv(
            os.path.join(paths.table_dir, "r1_complexity_profile.csv"), index=False
        )
    return payload


# ---------------------------------------------------------------------------
# Master Block D orchestrator & CLI
# ---------------------------------------------------------------------------

def run_block_d_all(
    paths: ReviewPaths,
    device: torch.device,
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 6 Block D audit suites and return a combined status dictionary."""
    staged = data_root or stage_tdd_to_local(paths)
    out: Dict[str, Any] = {}
    print("\n=== Block D.1: 3-Seed Paired Summary (R1.3) ===")
    out["block_a_3seed"] = audit_block_a_3seed(paths)
    print("\n=== Block D.2: Uniform Table 4 (R2.6 / R2.4c) ===")
    out["table4_uniform"] = audit_uniform_table4(paths)
    print("\n=== Block D.3: Train + Test NSS/CC Manipulation Check (R2.4b) ===")
    out["manipulation_nss_cc"] = audit_manipulation_nss_cc(paths, device, data_root=staged)
    print("\n=== Block D.4: Matched Refit-vs-Refit Faithfulness (R1.4) ===")
    out["matched_refit_faithfulness"] = audit_matched_refit_faithfulness(paths, device, data_root=staged)
    print("\n=== Block D.5: Logit-Branch Decomposition (R2.2) ===")
    out["logit_decomposition"] = audit_logit_decomposition(paths, device, data_root=staged)
    print("\n=== Block D.6: Complexity & Runtime Profile (R2.9) ===")
    out["complexity_profile"] = audit_complexity_profile(paths, device)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="JIIM Round-1 Revision Block D Audit Engine")
    parser.add_argument(
        "--task",
        choices=("all", "3seed", "table4", "nss_cc", "faithfulness", "logit", "complexity"),
        default="all",
    )
    parser.add_argument("--drive-root", default="/content/drive/MyDrive/DENTAL")
    parser.add_argument("--local-data-root", default="/content/tdd_local")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = setup_review_paths(drive_root=args.drive_root, local_data_root=args.local_data_root)
    staged = stage_tdd_to_local(paths)

    if args.task == "all":
        run_block_d_all(paths, device, data_root=staged)
    elif args.task == "3seed":
        audit_block_a_3seed(paths)
    elif args.task == "table4":
        audit_uniform_table4(paths)
    elif args.task == "nss_cc":
        audit_manipulation_nss_cc(paths, device, data_root=staged)
    elif args.task == "faithfulness":
        audit_matched_refit_faithfulness(paths, device, data_root=staged)
    elif args.task == "logit":
        audit_logit_decomposition(paths, device, data_root=staged)
    elif args.task == "complexity":
        audit_complexity_profile(paths, device)


if __name__ == "__main__":
    main()
