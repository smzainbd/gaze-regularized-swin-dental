"""
Training engine for JIIM Round-1 Revision (review_1/code/r1_train_runner.py).

Implements Blocks 0, A, B, and C with exact protocol parity to stage2_cv.py
and stage2_refit.py while keeping original DENTAL/ files strictly read-only:
  - Block 0 (smoke): 1-epoch end-to-end verification.
  - Block A: 3-seed paired CV (seeds=[42, 123, 2026], lambda in {0.0, 0.05}, 5 folds).
  - Block B: Dose-response lambda sweep (seed=42, lambda in {0.2, 1.0, 5.0}, 5 folds).
  - Block C: Matched full-pool refits (seed=42, lambda in {0.0, 0.05}, 900 images, 17 epochs).

Key guarantees:
  - Exact OneCycleLR (pct_start=0.1, grad_accum=2) & pseudo_label_loss parity.
  - Logs per-epoch sample-weighted train_kl, val_kl (every epoch in CV), main_loss,
    aux_loss, pseudo_loss, grad_norm_pre_clip, and epoch_sec (R2.4a & R2.9).
  - When gaze_lam == 0.0 (ablation), computes train_kl under torch.no_grad() for
    logging only so zero gaze gradient enters the autograd graph.
  - Early stopping & best-checkpoint selection strictly on eval_interval=2 cadence.
  - Refit mode sets val_loader=None, disables early stopping, trains fixed 17 epochs,
    and saves epoch-16 weights directly as *_best.pth.
  - Drive-FUSE-safe atomic checkpoint & JSON persistence, duplicate-epoch history
    guard, accumulated wall-clock timing across resumes, and *_last.pth cleanup.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from r1_common import (
    ReviewPaths,
    atomic_write_json,
    attach_drive_code_to_syspath,
    build_seeded_refit_loaders,
    build_seeded_tdd_loaders,
    build_stage2_model_and_optimizer,
    evaluate_loader_with_kl,
    is_run_complete,
    load_stage2_config,
    safe_torch_load,
    set_all_seeds,
    setup_review_paths,
    stage_tdd_to_local,
)


# ---------------------------------------------------------------------------
# Helpers: naming, atomic checkpoint I/O, pseudo-labels, resume, cleanup
# ---------------------------------------------------------------------------

def format_lambda_tag(gaze_lambda: float) -> str:
    """Canonical short tag for a gaze_lambda value."""
    lam = float(gaze_lambda)
    if abs(lam) < 1e-12:
        return "ablation"
    if abs(lam - 0.05) < 1e-12:
        return "gaze"
    s = f"{lam:g}".replace(".", "p")
    return f"lam{s}"


def make_run_id(
    mode: str,
    arm_tag: str,
    seed: int,
    fold: Optional[int] = None,
) -> str:
    if mode == "cv":
        if fold is None:
            raise ValueError("fold must be provided for mode='cv'")
        return f"r1_cv_{arm_tag}_s{int(seed)}_f{int(fold)}"
    if mode == "refit":
        return f"r1_refit_{arm_tag}_s{int(seed)}"
    if mode == "smoke":
        return f"r1_smoke_{arm_tag}_s{int(seed)}_f{int(fold or 0)}"
    raise ValueError(f"Unsupported mode: {mode}")


def _atomic_torch_save(obj: Any, path: str) -> None:
    """Write PyTorch checkpoint atomically via temp file + os.replace (Drive FUSE safe)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _optimizer_steps_per_epoch(train_loader: Any, grad_accum: int) -> int:
    return max(1, math.ceil(len(train_loader) / max(int(grad_accum), 1)))


def _build_pseudo_label_map_safe(
    cfg: Dict[str, Any],
    train_eval_loader: Any,
    paths: ReviewPaths,
    device: torch.device,
) -> Dict[str, float]:
    """Build Stage-1 confident negative pseudo-labels using safe_torch_load."""
    if not cfg.get("use_pseudo_labels", False):
        return {}
    attach_drive_code_to_syspath(paths)
    from core_modules import SwinGazeModel, build_stage1_pseudo_labels  # type: ignore
    from r1_common import ensure_peft_torchao_compat
    ensure_peft_torchao_compat()

    s1_cfg = dict(cfg)
    s1_cfg["cls_seg_blend"] = 0.0
    s1_model = SwinGazeModel(s1_cfg).to(device)
    ck = safe_torch_load(paths.stage1_ckpt, map_location=device)
    state = ck.get("model", ck) if isinstance(ck, dict) else ck
    s1_model.load_state_dict(state, strict=False)
    neg_t = float(cfg.get("pseudo_neg_thresh", 0.15))
    pseudo = build_stage1_pseudo_labels(s1_model, train_eval_loader, device, neg_thresh=neg_t)
    del s1_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pseudo


def _try_resume(
    last_ckpt_path: str,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    resume: bool,
) -> Tuple[int, float, int, int, float, bool]:
    """
    Resume from *_last.pth if present.
    Returns (start_epoch, best_auroc, best_epoch, epochs_no_improve, prior_elapsed_sec, was_resumed).
    """
    if not resume or not os.path.isfile(last_ckpt_path):
        return 0, -1.0, -1, 0, 0.0, False
    ck = safe_torch_load(last_ckpt_path, map_location=device)
    start_epoch = int(ck.get("epoch", -1)) + 1
    best_auroc = float(ck.get("best_auroc", -1.0))
    best_epoch = int(ck.get("best_epoch", -1))
    epochs_no_improve = int(ck.get("epochs_no_improve", 0))
    prior_elapsed_sec = float(ck.get("elapsed_sec", 0.0))
    try:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None and "scheduler" in ck:
            scheduler.load_state_dict(ck["scheduler"])
        print(
            f"[r1_train] Resumed {os.path.basename(last_ckpt_path)} "
            f"at epoch {start_epoch} (best_auroc={best_auroc:.4f}, prior_sec={prior_elapsed_sec:.1f})"
        )
        return start_epoch, best_auroc, best_epoch, epochs_no_improve, prior_elapsed_sec, True
    except (ValueError, RuntimeError, KeyError) as exc:
        print(f"[r1_train] Partial resume from {last_ckpt_path}: {exc}")
        model.load_state_dict(ck["model"])
        return start_epoch, best_auroc, best_epoch, epochs_no_improve, prior_elapsed_sec, True


def _load_filtered_history(history_path: str, start_epoch: int) -> List[Dict[str, Any]]:
    """Load prior history and strip any epochs >= start_epoch to prevent duplicates."""
    if start_epoch <= 0 or not os.path.isfile(history_path):
        return []
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            return []
        return [r for r in raw if int(r.get("epoch", -1)) < start_epoch]
    except (OSError, ValueError, TypeError):
        return []


def _cleanup_last_ckpt(last_ckpt_path: str) -> None:
    """Remove resumable *_last.pth once the run has completed and written summary.json."""
    if os.path.isfile(last_ckpt_path):
        try:
            os.remove(last_ckpt_path)
        except OSError as exc:
            print(f"[r1_train] Warning: could not remove {last_ckpt_path}: {exc}")


# ---------------------------------------------------------------------------
# Core single-run training engine (CV mode & Refit mode)
# ---------------------------------------------------------------------------

def train_single_run(
    paths: ReviewPaths,
    device: torch.device,
    mode: str,
    gaze_lambda_max: float,
    seed: int = 42,
    fold: Optional[int] = None,
    arm_tag: Optional[str] = None,
    num_epochs_override: Optional[int] = None,
    resume: bool = True,
    smoke_test: bool = False,
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute one complete CV fold, Refit run, or 1-epoch smoke test.
    Returns the completed summary dictionary (loading cached summary if already complete).
    """
    if mode not in ("cv", "refit", "smoke"):
        raise ValueError(f"Invalid mode={mode!r}; expected 'cv', 'refit', or 'smoke'")

    resolved_tag = arm_tag or format_lambda_tag(gaze_lambda_max)
    run_id = make_run_id(mode=mode, arm_tag=resolved_tag, seed=seed, fold=fold)

    last_ckpt = os.path.join(paths.ckpt_dir, f"{run_id}_last.pth")
    best_ckpt = os.path.join(paths.ckpt_dir, f"{run_id}_best.pth")
    history_path = os.path.join(paths.history_dir, f"{run_id}_history.json")
    summary_path = os.path.join(paths.summary_dir, f"{run_id}_summary.json")
    preds_path = os.path.join(paths.table_dir, f"{run_id}_preds.npz")

    if resume and is_run_complete(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        _cleanup_last_ckpt(last_ckpt)
        print(f"[r1_train] Skipping completed run: {run_id}")
        return cached

    staged_root = data_root or stage_tdd_to_local(paths)
    attach_drive_code_to_syspath(paths)
    from core_modules import (  # type: ignore
        classification_loss,
        compute_gaze_kl_loss,
        pseudo_label_loss,
        segmentation_aux_loss,
    )
    from dental_dataset import verify_tufts_anomaly_masks  # type: ignore

    mask_ok, mask_msg = verify_tufts_anomaly_masks(
        staged_root, image_root=staged_root, csv_relpath="splits/train_split.csv"
    )
    if not mask_ok:
        raise RuntimeError(f"Anomaly mask verification failed: {mask_msg}")

    set_all_seeds(seed)
    cfg = load_stage2_config(paths, overrides={"gaze_lambda": float(gaze_lambda_max)})

    is_refit = mode == "refit"
    if smoke_test or mode == "smoke":
        num_epochs = 1
    elif num_epochs_override is not None:
        num_epochs = int(num_epochs_override)
    elif is_refit:
        num_epochs = 17
    else:
        num_epochs = int(cfg.get("num_epochs_stage2", 35))

    accum = int(cfg["chosen_grad_accum"])
    eval_interval = int(cfg.get("eval_interval", 2))
    save_interval = int(cfg.get("save_interval", 5))
    patience = int(cfg.get("early_stop_patience", 10))
    warmup_epochs = int(cfg.get("gaze_warmup_epochs", 8))
    aux_weight = float(cfg.get("aux_weight", 0.35))
    aux_dice_w = float(cfg.get("aux_dice_weight", 0.5))
    pseudo_w = float(cfg.get("pseudo_label_weight", 0.25))
    label_smooth = float(cfg.get("label_smooth", 0.05))
    lr = float(cfg.get("stage2_learning_rate", cfg["learning_rate"]))

    if is_refit:
        loaders = build_seeded_refit_loaders(cfg, paths, staged_root, seed=seed)
        val_loader = None
    else:
        fold_id = 0 if fold is None else int(fold)
        loaders = build_seeded_tdd_loaders(cfg, paths, staged_root, fold=fold_id, seed=seed)
        val_loader = loaders["tdd_val"]

    train_loader = loaders["tdd_train"]
    train_eval_loader = loaders["tdd_train_eval"]
    test_loader = loaders["tdd_test"]
    train_df = loaders["train_df"]

    n_pos = int(train_df["has_lesion_gt"].sum())
    n_neg = int((train_df["has_lesion_gt"] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device, dtype=torch.float32)

    model, optimizer = build_stage2_model_and_optimizer(cfg, paths, device, load_stage1=True)
    pseudo_map = _build_pseudo_label_map_safe(cfg, train_eval_loader, paths, device)

    steps_per_epoch = _optimizer_steps_per_epoch(train_loader, accum)
    total_steps = max(steps_per_epoch * num_epochs, 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[lr / 10.0, lr, lr],
        total_steps=total_steps,
        pct_start=0.1,
    )

    (
        start_epoch,
        best_auroc,
        best_epoch,
        epochs_no_improve,
        prior_elapsed_sec,
        was_resumed,
    ) = _try_resume(last_ckpt, model, optimizer, scheduler, device, resume)
    history = _load_filtered_history(history_path, start_epoch)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    all_params = [p for g in optimizer.param_groups for p in g["params"]]

    def _opt_step() -> float:
        gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        return gnorm

    model.train()
    for epoch in range(start_epoch, num_epochs):
        ep_t0 = time.perf_counter()
        gaze_lam = float(gaze_lambda_max) * min(1.0, (epoch + 1) / max(warmup_epochs, 1))
        optimizer.zero_grad()

        run_loss = 0.0
        run_main = 0.0
        run_aux = 0.0
        run_pseudo = 0.0
        kl_weighted_sum = 0.0
        n_gaze_total = 0
        grad_norms: List[float] = []
        n_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"{run_id} E{epoch:02d}/{num_epochs - 1:02d}",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
        )
        for step, batch in enumerate(pbar):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["has_lesion_gt"].to(device).float()
            targets_smooth = targets * (1.0 - label_smooth) + label_smooth * 0.5
            has_gaze = batch["has_gaze_map"].to(device).bool()
            gaze_maps = batch["gaze_map"].to(device, non_blocking=True)
            anomaly_masks = batch["bbox_mask"].to(device, non_blocking=True)
            image_ids = batch.get("image_id", [])

            logits, seg_map, last_attn, _ = model(images)
            main_loss = classification_loss(logits, targets_smooth, cfg, pos_weight=pos_weight)
            aux_loss = aux_weight * segmentation_aux_loss(
                seg_map, anomaly_masks, pos_weight=pos_weight, dice_weight=aux_dice_w
            )
            pl_loss = pseudo_label_loss(logits, image_ids, pseudo_map, device, weight=pseudo_w)

            if gaze_lam > 0.0:
                gaze_kl = compute_gaze_kl_loss("DUAL_ARM", last_attn, gaze_maps, has_gaze)
                loss = main_loss + gaze_lam * gaze_kl + aux_loss + pl_loss
            else:
                with torch.no_grad():
                    gaze_kl = compute_gaze_kl_loss(
                        "DUAL_ARM", last_attn.detach(), gaze_maps, has_gaze
                    )
                loss = main_loss + aux_loss + pl_loss

            (loss / accum).backward()

            run_loss += float(loss.item())
            run_main += float(main_loss.item())
            run_aux += float(aux_loss.item())
            run_pseudo += float(pl_loss.item())
            n_gaze_batch = int(has_gaze.sum().item())
            if n_gaze_batch > 0:
                kl_weighted_sum += float(gaze_kl.item()) * n_gaze_batch
                n_gaze_total += n_gaze_batch
            n_batches += 1

            if (step + 1) % accum == 0:
                grad_norms.append(_opt_step())
                pbar.set_postfix(loss=f"{run_loss / max(n_batches, 1):.4f}")

        pbar.close()
        if n_batches % accum != 0:
            grad_norms.append(_opt_step())

        rec: Dict[str, Any] = {
            "run_id": run_id,
            "mode": mode,
            "seed": int(seed),
            "fold": int(fold) if fold is not None else None,
            "epoch": int(epoch),
            "gaze_lambda_max": float(gaze_lambda_max),
            "gaze_lambda": float(gaze_lam),
            "loss": run_loss / max(n_batches, 1),
            "main_loss": run_main / max(n_batches, 1),
            "aux_loss": run_aux / max(n_batches, 1),
            "pseudo_loss": run_pseudo / max(n_batches, 1),
            "train_kl": (kl_weighted_sum / n_gaze_total) if n_gaze_total > 0 else float("nan"),
            "grad_norm_pre_clip": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "epoch_sec": float(time.perf_counter() - ep_t0),
        }

        if not is_refit and val_loader is not None:
            # Always evaluate val_kl every epoch for smooth R2.4a manipulation-check curves
            val_eval = evaluate_loader_with_kl(model, val_loader, device, paths=paths)
            val_m = val_eval["metrics"]
            rec["val_kl"] = float(val_m["gaze_kl"])
            rec["val_AUROC"] = float(val_m["AUROC"])
            rec["val_Dice"] = float(val_m["Dice"])

            is_eval_epoch = (epoch % eval_interval == 0) or (epoch == num_epochs - 1)
            rec["is_eval_epoch"] = bool(is_eval_epoch)

            if is_eval_epoch:
                auroc = float(val_m["AUROC"])
                if np.isfinite(auroc) and auroc > best_auroc:
                    best_auroc = auroc
                    best_epoch = int(epoch)
                    epochs_no_improve = 0
                    _atomic_torch_save(
                        {
                            "model": model.state_dict(),
                            "epoch": int(epoch),
                            "best_auroc": best_auroc,
                            "seed": int(seed),
                            "fold": int(fold) if fold is not None else None,
                            "gaze_lambda_max": float(gaze_lambda_max),
                        },
                        best_ckpt,
                    )
                else:
                    epochs_no_improve += eval_interval

            model.train()

        history.append(rec)
        atomic_write_json(history_path, history)

        elapsed_so_far = prior_elapsed_sec + float(time.perf_counter() - t_start)
        if ((epoch + 1) % save_interval == 0) or (epoch == num_epochs - 1):
            _atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": int(epoch),
                    "best_auroc": float(best_auroc),
                    "best_epoch": int(best_epoch),
                    "epochs_no_improve": int(epochs_no_improve),
                    "elapsed_sec": elapsed_so_far,
                    "seed": int(seed),
                    "fold": int(fold) if fold is not None else None,
                    "gaze_lambda_max": float(gaze_lambda_max),
                },
                last_ckpt,
            )

        msg = (
            f"[{run_id}] E{epoch:02d}: loss={rec['loss']:.4f} "
            f"train_kl={rec['train_kl']:.4f} gnorm={rec['grad_norm_pre_clip']:.3f}"
        )
        if not is_refit:
            msg += f" | val_kl={rec['val_kl']:.4f} val_AUROC={rec['val_AUROC']:.4f} best={best_auroc:.4f}"
        print(msg)

        if not is_refit and epochs_no_improve >= patience:
            print(f"[{run_id}] Early stop at epoch {epoch} (no val gain for {epochs_no_improve} epochs)")
            break

    wall_clock_sec = prior_elapsed_sec + float(time.perf_counter() - t_start)
    mean_epoch_sec = (
        float(np.mean([float(r["epoch_sec"]) for r in history if "epoch_sec" in r]))
        if history
        else 0.0
    )
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    if is_refit:
        best_epoch = num_epochs - 1
        _atomic_torch_save(
            {
                "model": model.state_dict(),
                "epoch": int(best_epoch),
                "n_train": int(len(train_df)),
                "refit": True,
                "seed": int(seed),
                "gaze_lambda_max": float(gaze_lambda_max),
            },
            best_ckpt,
        )
    elif os.path.isfile(best_ckpt):
        best_ck = safe_torch_load(best_ckpt, map_location=device)
        model.load_state_dict(best_ck["model"])

    # Final evaluation on held-out test (and val in CV mode)
    test_eval = evaluate_loader_with_kl(model, test_loader, device, paths=paths)
    if not is_refit and val_loader is not None:
        val_eval_final = evaluate_loader_with_kl(model, val_loader, device, paths=paths)
        val_metrics_out = {k: float(v) for k, v in val_eval_final["metrics"].items()}
        np.savez(
            preds_path,
            val_targets=val_eval_final["targets"],
            val_probs=val_eval_final["probs"],
            val_image_ids=val_eval_final["image_ids"],
            test_targets=test_eval["targets"],
            test_probs=test_eval["probs"],
            test_image_ids=test_eval["image_ids"],
        )
    else:
        val_metrics_out = {}
        np.savez(
            preds_path,
            test_targets=test_eval["targets"],
            test_probs=test_eval["probs"],
            test_image_ids=test_eval["image_ids"],
        )

    test_metrics_out = {k: float(v) for k, v in test_eval["metrics"].items()}

    summary: Dict[str, Any] = {
        "status": "completed",
        "run_id": run_id,
        "mode": mode,
        "arm_tag": resolved_tag,
        "seed": int(seed),
        "fold": int(fold) if fold is not None else None,
        "gaze_lambda_max": float(gaze_lambda_max),
        "num_epochs_planned": int(num_epochs),
        "epochs_completed": int(len(history)),
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_auroc) if not is_refit else None,
        "val_metrics": val_metrics_out,
        "test_metrics": test_metrics_out,
        "wall_clock_sec": wall_clock_sec,
        "mean_epoch_sec": mean_epoch_sec,
        "was_resumed": bool(was_resumed),
        "peak_vram_mb": peak_vram_mb,
        "checkpoint_best": best_ckpt,
        "history_path": history_path,
        "preds_path": preds_path,
    }
    atomic_write_json(summary_path, summary)
    _cleanup_last_ckpt(last_ckpt)

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


# ---------------------------------------------------------------------------
# Block orchestrators (Block 0 Smoke, Block A, Block B, Block C)
# ---------------------------------------------------------------------------

def run_smoke_test(
    paths: ReviewPaths,
    device: torch.device,
    data_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Block 0: 1-epoch smoke test verifying staging, Stage-1 load, KL logging, and atomic JSON."""
    staged = data_root or stage_tdd_to_local(paths)
    return train_single_run(
        paths=paths,
        device=device,
        mode="smoke",
        gaze_lambda_max=0.05,
        seed=42,
        fold=0,
        arm_tag="gaze",
        resume=False,
        smoke_test=True,
        data_root=staged,
    )


def run_block_a(
    paths: ReviewPaths,
    device: torch.device,
    seeds: Sequence[int] = (42, 123, 2026),
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    resume: bool = True,
    data_root: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Block A: 3-seed paired CV (gaze lambda=0.05 vs ablation lambda=0.0, 5 folds = 30 runs)."""
    staged = data_root or stage_tdd_to_local(paths)
    results: List[Dict[str, Any]] = []
    for seed in seeds:
        for fold in folds:
            for lam, tag in ((0.05, "gaze"), (0.0, "ablation")):
                print(f"\n=== Block A | seed={seed} fold={fold} arm={tag} (lam={lam}) ===")
                res = train_single_run(
                    paths=paths,
                    device=device,
                    mode="cv",
                    gaze_lambda_max=lam,
                    seed=int(seed),
                    fold=int(fold),
                    arm_tag=tag,
                    resume=resume,
                    data_root=staged,
                )
                results.append(res)
    return results


def run_block_b(
    paths: ReviewPaths,
    device: torch.device,
    lambdas: Sequence[float] = (0.2, 1.0, 5.0),
    seed: int = 42,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    resume: bool = True,
    data_root: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Block B: Dose-response lambda sweep (seed=42, lambda in {0.2, 1.0, 5.0}, 5 folds = 15 runs)."""
    staged = data_root or stage_tdd_to_local(paths)
    results: List[Dict[str, Any]] = []
    for lam in lambdas:
        tag = format_lambda_tag(lam)
        for fold in folds:
            print(f"\n=== Block B | seed={seed} fold={fold} lam={lam} ({tag}) ===")
            res = train_single_run(
                paths=paths,
                device=device,
                mode="cv",
                gaze_lambda_max=float(lam),
                seed=int(seed),
                fold=int(fold),
                arm_tag=tag,
                resume=resume,
                data_root=staged,
            )
            results.append(res)
    return results


def run_block_c(
    paths: ReviewPaths,
    device: torch.device,
    seed: int = 42,
    num_epochs: int = 17,
    resume: bool = True,
    data_root: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Block C: Matched full-pool refits (900 images, 17 epochs, gaze 0.05 vs ablation 0.0)."""
    staged = data_root or stage_tdd_to_local(paths)
    results: List[Dict[str, Any]] = []
    for lam, tag in ((0.05, "gaze"), (0.0, "ablation")):
        print(f"\n=== Block C | Refit seed={seed} arm={tag} (lam={lam}, epochs={num_epochs}) ===")
        res = train_single_run(
            paths=paths,
            device=device,
            mode="refit",
            gaze_lambda_max=lam,
            seed=int(seed),
            fold=None,
            arm_tag=tag,
            num_epochs_override=int(num_epochs),
            resume=resume,
            data_root=staged,
        )
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="JIIM Round-1 Revision Training Runner")
    parser.add_argument(
        "--block",
        choices=("smoke", "A", "B", "C", "all"),
        default="smoke",
        help="Which experimental block to run.",
    )
    parser.add_argument(
        "--drive-root",
        default="/content/drive/MyDrive/DENTAL",
        help="Path to DENTAL project root on Google Drive.",
    )
    parser.add_argument(
        "--local-data-root",
        default="/content/tdd_local",
        help="Local SSD staging path for TDD data.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume from completed summaries and *_last.pth checkpoints.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = setup_review_paths(
        drive_root=args.drive_root,
        local_data_root=args.local_data_root,
    )
    staged = stage_tdd_to_local(paths)
    resume = not args.no_resume

    if args.block == "smoke":
        run_smoke_test(paths, device, data_root=staged)
    elif args.block == "A":
        run_block_a(paths, device, resume=resume, data_root=staged)
    elif args.block == "B":
        run_block_b(paths, device, resume=resume, data_root=staged)
    elif args.block == "C":
        run_block_c(paths, device, resume=resume, data_root=staged)
    elif args.block == "all":
        run_block_a(paths, device, resume=resume, data_root=staged)
        run_block_b(paths, device, resume=resume, data_root=staged)
        run_block_c(paths, device, resume=resume, data_root=staged)


if __name__ == "__main__":
    main()
