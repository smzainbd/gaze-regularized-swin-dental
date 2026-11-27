"""
Shared utilities for JIIM Round-1 Revision (review_1/code/r1_common.py).

Design guarantees:
- Read-only access to the original DENTAL repository (never overwrites original
  checkpoints, results, splits, or source modules).
- All revision outputs are written strictly under review_1/result/.
- Deterministic per-seed DataLoader sampling, generator state, and worker
  initialization so paired Gaze vs. Ablation arms share identical data streams
  across seeds (42, 123, 2026).
- Exact sample-weighted KL divergence evaluation (handles uneven final batches).
- Safe PyTorch >=2.6 checkpoint loading and atomic JSON persistence for Colab.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import random
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler


# ---------------------------------------------------------------------------
# 1. Path management & read-only import wiring
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReviewPaths:
    drive_root: str
    review_root: str
    code_dir: str
    result_dir: str
    manuscript_dir: str
    ckpt_dir: str
    history_dir: str
    summary_dir: str
    table_dir: str
    figure_dir: str
    stage1_ckpt: str
    gaze_refit_ckpt: str
    config_path: str
    local_data_root: str


def setup_review_paths(
    drive_root: str = "/content/drive/MyDrive/DENTAL",
    local_data_root: Optional[str] = "/content/tdd_local",
    create_result_dirs: bool = True,
) -> ReviewPaths:
    """Resolve all Drive and local-staging paths without touching original dirs."""
    drive_root = os.path.abspath(drive_root)
    review_root = os.path.join(drive_root, "review_1")
    code_dir = os.path.join(review_root, "code")
    result_dir = os.path.join(review_root, "result")
    manuscript_dir = os.path.join(review_root, "manuscript")

    ckpt_dir = os.path.join(result_dir, "checkpoints")
    history_dir = os.path.join(result_dir, "histories")
    summary_dir = os.path.join(result_dir, "summaries")
    table_dir = os.path.join(result_dir, "tables")
    figure_dir = os.path.join(result_dir, "figures")

    if create_result_dirs:
        for d in (result_dir, ckpt_dir, history_dir, summary_dir, table_dir, figure_dir):
            os.makedirs(d, exist_ok=True)

    resolved_local = os.path.abspath(local_data_root) if local_data_root else drive_root

    return ReviewPaths(
        drive_root=drive_root,
        review_root=review_root,
        code_dir=code_dir,
        result_dir=result_dir,
        manuscript_dir=manuscript_dir,
        ckpt_dir=ckpt_dir,
        history_dir=history_dir,
        summary_dir=summary_dir,
        table_dir=table_dir,
        figure_dir=figure_dir,
        stage1_ckpt=os.path.join(drive_root, "checkpoints", "stage1_best.pth"),
        gaze_refit_ckpt=os.path.join(drive_root, "checkpoints", "stage2_refit_best.pth"),
        config_path=os.path.join(drive_root, "config.json"),
        local_data_root=resolved_local,
    )


def attach_drive_code_to_syspath(paths: ReviewPaths) -> None:
    """Idempotently add review_1/code/ (highest priority) and original DENTAL/ to sys.path."""
    for p in (paths.drive_root, paths.code_dir):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# 2. Deterministic seeding
# ---------------------------------------------------------------------------

def set_all_seeds(seed: int) -> None:
    """Lock Python, NumPy, and PyTorch RNGs for reproducible multi-seed runs."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_int)
        torch.cuda.manual_seed_all(seed_int)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_worker_init_fn(base_seed: Optional[int] = None):
    """
    Deterministic per-epoch DataLoader worker seeding.

    PyTorch's DataLoader advances its seeded `generator` (dl_gen) at the start
    of each epoch and initializes each worker's `torch.initial_seed()` to a
    fresh, epoch-specific deterministic value before calling `worker_init_fn`.
    Seeding `random`, `numpy`, and `torch` from `torch.initial_seed()` ensures
    that data augmentations (flip, rotation, translation, colour jitter in
    `DentalDataset._sync_augment`) do NOT repeat across epochs while remaining
    100% identical between paired Gaze and Ablation runs.
    """
    _ = base_seed  # retained in signature for backward compatibility

    def _init_fn(worker_id: int) -> None:
        _ = worker_id
        worker_seed = int(torch.initial_seed()) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_fn


# ---------------------------------------------------------------------------
# 3. Safe checkpoint I/O & atomic JSON resume markers
# ---------------------------------------------------------------------------

def safe_torch_load(path: str, map_location: Any = "cpu") -> Any:
    """Load PyTorch checkpoints cleanly across PyTorch <2.6 and >=2.6."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def atomic_write_json(path: str, payload: Any) -> None:
    """Write JSON atomically via temp-file + os.replace (Drive FUSE safe)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                # Google Drive FUSE mounts may reject fsync with EINVAL/EOPNOTSUPP
                pass
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def is_run_complete(summary_path: str) -> bool:
    """Return True iff summary_path exists, parses as JSON, and status=='completed'."""
    if not os.path.isfile(summary_path):
        return False
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return isinstance(data, dict) and data.get("status") == "completed"
    except (OSError, ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# 4. Colab local-SSD data staging & 900-file gaze integrity verification
# ---------------------------------------------------------------------------

def _count_files(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    return sum(
        1 for entry in os.scandir(directory)
        if entry.is_file() and not entry.name.startswith(".")
    )


def verify_gaze_maps_present(
    data_root: str,
    expected_train_count: int = 900,
    expected_test_count: int = 100,
) -> Dict[str, int]:
    """
    Explicitly verify that all 900 training gaze `.npy` files (and 100 test
    gaze `.npy` files) referenced by splits/train_split.csv and
    splits/test_split.csv exist and are non-empty under data_root.

    Prevents DentalDataset._load_gaze from ever silently falling back to an
    all-zero (48, 48) array if a `.npy` file is missing or dropped during copy.
    """
    train_csv = os.path.join(data_root, "splits", "train_split.csv")
    test_csv = os.path.join(data_root, "splits", "test_split.csv")
    if not os.path.isfile(train_csv):
        raise FileNotFoundError(f"Missing train_split.csv under {data_root}: {train_csv}")
    if not os.path.isfile(test_csv):
        raise FileNotFoundError(f"Missing test_split.csv under {data_root}: {test_csv}")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    if len(train_df) != expected_train_count:
        raise RuntimeError(
            f"Expected {expected_train_count} rows in {train_csv}, found {len(train_df)}"
        )
    if len(test_df) != expected_test_count:
        raise RuntimeError(
            f"Expected {expected_test_count} rows in {test_csv}, found {len(test_df)}"
        )

    missing_train: List[str] = []
    for _, row in train_df.iterrows():
        rel_path = str(row.get("gaze_map_path", "")).strip()
        has_gaze = int(row.get("has_gaze_map", 0))
        full_path = rel_path if os.path.isabs(rel_path) else os.path.join(data_root, rel_path)
        if has_gaze != 1 or not rel_path or not os.path.isfile(full_path) or os.path.getsize(full_path) == 0:
            missing_train.append(f"id={row.get('id')} ({rel_path})")

    missing_test: List[str] = []
    for _, row in test_df.iterrows():
        rel_path = str(row.get("gaze_map_path", "")).strip()
        has_gaze = int(row.get("has_gaze_map", 0))
        full_path = rel_path if os.path.isabs(rel_path) else os.path.join(data_root, rel_path)
        if has_gaze != 1 or not rel_path or not os.path.isfile(full_path) or os.path.getsize(full_path) == 0:
            missing_test.append(f"id={row.get('id')} ({rel_path})")

    if missing_train or missing_test:
        raise FileNotFoundError(
            f"Gaze .npy verification failed under {data_root}: "
            f"missing_train={len(missing_train)}/{expected_train_count} "
            f"(first 5: {missing_train[:5]}), "
            f"missing_test={len(missing_test)}/{expected_test_count} "
            f"(first 5: {missing_test[:5]})"
        )

    return {
        "n_train_gaze_verified": len(train_df),
        "n_test_gaze_verified": len(test_df),
    }


def _staged_tree_valid(dst_root: str) -> bool:
    """Verify all staged TDD folders, split CSVs, and all 900+100 gaze .npy files are present."""
    required_dirs = (
        os.path.join(dst_root, "data/tdd/Radiographs"),
        os.path.join(dst_root, "data/tdd/Expert/mask"),
        os.path.join(dst_root, "gaze_maps_48x48"),
    )
    required_csvs = (
        os.path.join(dst_root, "splits/train_split.csv"),
        os.path.join(dst_root, "splits/test_split.csv"),
    )
    if not (
        all(_count_files(d) >= 900 for d in required_dirs)
        and all(os.path.isfile(c) for c in required_csvs)
    ):
        return False
    try:
        verify_gaze_maps_present(dst_root)
        return True
    except Exception:
        return False


def stage_tdd_to_local(paths: ReviewPaths, force: bool = False) -> str:
    """
    Stage TDD radiographs, expert masks, 48x48 gaze maps, and split CSVs from
    Drive to paths.local_data_root so DataLoader reads hit local NVMe SSD.
    Explicitly verifies all 900 train and 100 test gaze .npy files exist.
    Returns the verified local_data_root path.
    """
    dst_root = paths.local_data_root
    if os.path.abspath(dst_root) == os.path.abspath(paths.drive_root):
        if not _staged_tree_valid(dst_root):
            raise FileNotFoundError(f"TDD data incomplete under {dst_root}")
        return dst_root

    sentinel = os.path.join(dst_root, ".tdd_staged_ok")
    if os.path.isfile(sentinel) and not force and _staged_tree_valid(dst_root):
        return dst_root

    os.makedirs(dst_root, exist_ok=True)

    dir_pairs = [
        ("data/tdd/Radiographs", "data/tdd/Radiographs"),
        ("data/tdd/Expert/mask", "data/tdd/Expert/mask"),
        ("gaze_maps_48x48", "gaze_maps_48x48"),
    ]
    for src_rel, dst_rel in dir_pairs:
        src_dir = os.path.join(paths.drive_root, src_rel)
        dst_dir = os.path.join(dst_root, dst_rel)
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(f"Required source directory missing on Drive: {src_dir}")
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

    src_splits = os.path.join(paths.drive_root, "splits")
    dst_splits = os.path.join(dst_root, "splits")
    os.makedirs(dst_splits, exist_ok=True)
    required_csvs = ("train_split.csv", "test_split.csv")
    optional_csvs = ("val_split.csv", "dentex_test_split.csv")
    for fname in required_csvs:
        src_f = os.path.join(src_splits, fname)
        if not os.path.isfile(src_f):
            raise FileNotFoundError(f"Required split CSV missing on Drive: {src_f}")
        shutil.copy2(src_f, os.path.join(dst_splits, fname))
    for fname in optional_csvs:
        src_f = os.path.join(src_splits, fname)
        if os.path.isfile(src_f):
            shutil.copy2(src_f, os.path.join(dst_splits, fname))

    n_imgs = _count_files(os.path.join(dst_root, "data/tdd/Radiographs"))
    n_masks = _count_files(os.path.join(dst_root, "data/tdd/Expert/mask"))
    n_gaze = _count_files(os.path.join(dst_root, "gaze_maps_48x48"))
    if n_imgs < 900 or n_masks < 900 or n_gaze < 900:
        raise RuntimeError(
            f"Staged TDD verification failed (expected >=900 files each): "
            f"imgs={n_imgs}, masks={n_masks}, gaze={n_gaze}"
        )
    gaze_counts = verify_gaze_maps_present(dst_root)

    atomic_write_json(
        sentinel,
        {
            "status": "ok",
            "n_radiographs": n_imgs,
            "n_expert_masks": n_masks,
            "n_gaze_maps": n_gaze,
            **gaze_counts,
            "source_drive_root": paths.drive_root,
        },
    )
    return dst_root


# ---------------------------------------------------------------------------
# 5. Config & Stage-2 model/optimizer construction (strict Stage-1 requirement)
# ---------------------------------------------------------------------------

def load_stage2_config(
    paths: ReviewPaths,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load DENTAL/config.json read-only and apply Stage-2 defaults + overrides."""
    if not os.path.isfile(paths.config_path):
        raise FileNotFoundError(f"Base config.json not found: {paths.config_path}")
    with open(paths.config_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = json.load(f)

    # Mirror stage2_train_utils.apply_stage2_config
    cfg["cls_seg_blend"] = float(cfg.get("stage2_cls_seg_blend", cfg.get("cls_seg_blend", 0.5)))
    if overrides:
        cfg.update(overrides)
    return cfg



def ensure_peft_torchao_compat() -> None:
    """Disable peft's torchao dispatch if Colab's preinstalled torchao is <0.16.0."""
    try:
        import peft.import_utils as _peft_iu
        if hasattr(_peft_iu, "is_torchao_available"):
            try:
                _peft_iu.is_torchao_available()
            except ImportError:
                _peft_iu.is_torchao_available = lambda: False
                try:
                    import peft.tuners.lora.torchao as _peft_ao
                    _peft_ao.is_torchao_available = lambda: False
                except Exception:
                    pass
    except Exception:
        pass


def build_stage2_model_and_optimizer(
    cfg: Dict[str, Any],
    paths: ReviewPaths,
    device: torch.device,
    load_stage1: bool = True,
) -> Tuple[Any, torch.optim.Optimizer]:
    """
    Build SwinGazeModel + 3-group AdamW matching original Stage-2 protocol.
    Fails loudly if load_stage1=True and stage1_best.pth is missing or incomplete.
    """
    attach_drive_code_to_syspath(paths)
    from core_modules import SwinGazeModel  # type: ignore

    ensure_peft_torchao_compat()
    model = SwinGazeModel(cfg).to(device)
    model.verify_lora_applied()

    if load_stage1:
        ck = safe_torch_load(paths.stage1_ckpt, map_location=device)
        state = ck.get("model", ck) if isinstance(ck, dict) else ck
        res = model.load_state_dict(state, strict=False)
        if res.missing_keys:
            raise RuntimeError(
                f"Stage-1 checkpoint missing expected model keys: {res.missing_keys[:10]}"
            )
        if res.unexpected_keys:
            print(f"[r1_common] Note: Stage-1 checkpoint unexpected keys: {res.unexpected_keys[:10]}")

    lr = float(cfg.get("stage2_learning_rate", cfg["learning_rate"]))
    wd = float(cfg.get("weight_decay", 1e-3))
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    decoder_params = list(model.decoder.parameters())
    cls_params = list(model.cls_head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr / 10.0},
            {"params": decoder_params, "lr": lr},
            {"params": cls_params, "lr": lr},
        ],
        weight_decay=wd,
    )
    return model, optimizer


# ---------------------------------------------------------------------------
# 6. Seeded TDD DataLoaders (paired Gaze vs. Ablation stream guarantee)
# ---------------------------------------------------------------------------

def _make_seeded_weighted_sampler(
    df: pd.DataFrame,
    multiplier: int,
    lesion_boost: float,
    seed: int,
) -> WeightedRandomSampler:
    """Exact mirror of dental_dataset.make_weighted_sampler for TDD with explicit Generator."""
    labels = df["has_lesion_gt"].values
    n_total = len(labels)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    w_pos = n_total / (2.0 * max(n_pos, 1))
    w_neg = n_total / (2.0 * max(n_neg, 1))
    if float(lesion_boost) > 1.0:
        w_pos *= float(lesion_boost)
    weights = [w_pos if int(l) == 1 else w_neg for l in labels]
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights) * int(multiplier),
        replacement=True,
        generator=gen,
    )


def build_seeded_tdd_loaders(
    cfg: Dict[str, Any],
    paths: ReviewPaths,
    data_root: str,
    fold: int,
    seed: int,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build deterministic 5-fold TDD loaders from data_root (local SSD).
    Returns:
      - tdd_train (augmented, seeded WeightedRandomSampler + seeded DataLoader generator)
      - tdd_train_eval (unaugmented, shuffle=False — for train NSS/CC & pseudo-labels)
      - tdd_val (unaugmented, shuffle=False)
      - tdd_test (unaugmented, shuffle=False)
      - train_df, val_df, test_df
    """
    attach_drive_code_to_syspath(paths)
    from dental_dataset import DentalDataset  # type: ignore

    verify_gaze_maps_present(data_root)

    bs = int(batch_size or cfg["chosen_batch_size"])
    nw = (0 if os.name == "nt" else 2) if num_workers is None else int(num_workers)
    pin = bool(torch.cuda.is_available())

    train_csv = os.path.join(data_root, "splits", "train_split.csv")
    test_csv = os.path.join(data_root, "splits", "test_split.csv")
    train_df_full = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    if "fold" not in train_df_full.columns:
        raise ValueError(f"'fold' column missing from {train_csv}")

    fold_id = int(fold)
    fold_val_df = train_df_full[train_df_full["fold"] == fold_id].reset_index(drop=True)
    fold_train_df = train_df_full[train_df_full["fold"] != fold_id].reset_index(drop=True)
    if len(fold_val_df) == 0 or len(fold_train_df) == 0:
        raise ValueError(
            f"Invalid fold {fold_id}: train={len(fold_train_df)}, val={len(fold_val_df)}"
        )

    train_ds = DentalDataset(train_csv, data_root, augment=True, image_root=data_root, df=fold_train_df)
    train_eval_ds = DentalDataset(train_csv, data_root, augment=False, image_root=data_root, df=fold_train_df)
    val_ds = DentalDataset(train_csv, data_root, augment=False, image_root=data_root, df=fold_val_df)
    test_ds = DentalDataset(test_csv, data_root, augment=False, image_root=data_root, df=test_df)

    mult = int(cfg.get("dataset_multiplier", 3))
    lesion_boost = float(cfg.get("lesion_sampler_boost", 1.5))
    sampler = _make_seeded_weighted_sampler(
        fold_train_df, multiplier=mult, lesion_boost=lesion_boost, seed=int(seed) + fold_id,
    )
    worker_seed = int(seed) + fold_id * 31
    worker_fn = make_worker_init_fn(worker_seed)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(worker_seed)

    return {
        "tdd_train": DataLoader(
            train_ds, batch_size=bs, sampler=sampler,
            num_workers=nw, pin_memory=pin, drop_last=True,
            worker_init_fn=worker_fn, generator=dl_gen,
        ),
        "tdd_train_eval": DataLoader(
            train_eval_ds, batch_size=bs, shuffle=False,
            num_workers=nw, pin_memory=pin,
        ),
        "tdd_val": DataLoader(
            val_ds, batch_size=bs, shuffle=False,
            num_workers=nw, pin_memory=pin,
        ),
        "tdd_test": DataLoader(
            test_ds, batch_size=bs, shuffle=False,
            num_workers=nw, pin_memory=pin,
        ),
        "train_df": fold_train_df,
        "val_df": fold_val_df,
        "test_df": test_df,
    }


def build_seeded_refit_loaders(
    cfg: Dict[str, Any],
    paths: ReviewPaths,
    data_root: str,
    seed: int = 42,
    batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Build deterministic full-pool (900-image) refit loaders for matched Gaze/Ablation refits."""
    attach_drive_code_to_syspath(paths)
    from dental_dataset import DentalDataset  # type: ignore

    verify_gaze_maps_present(data_root)

    bs = int(batch_size or cfg["chosen_batch_size"])
    nw = (0 if os.name == "nt" else 2) if num_workers is None else int(num_workers)
    pin = bool(torch.cuda.is_available())

    train_csv = os.path.join(data_root, "splits", "train_split.csv")
    test_csv = os.path.join(data_root, "splits", "test_split.csv")
    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    test_df = pd.read_csv(test_csv).reset_index(drop=True)

    train_ds = DentalDataset(train_csv, data_root, augment=True, image_root=data_root, df=train_df)
    train_eval_ds = DentalDataset(train_csv, data_root, augment=False, image_root=data_root, df=train_df)
    test_ds = DentalDataset(test_csv, data_root, augment=False, image_root=data_root, df=test_df)

    mult = int(cfg.get("dataset_multiplier", 3))
    lesion_boost = float(cfg.get("lesion_sampler_boost", 1.5))
    sampler = _make_seeded_weighted_sampler(
        train_df, multiplier=mult, lesion_boost=lesion_boost, seed=int(seed),
    )
    worker_fn = make_worker_init_fn(int(seed))
    dl_gen = torch.Generator()
    dl_gen.manual_seed(int(seed))

    return {
        "tdd_train": DataLoader(
            train_ds, batch_size=bs, sampler=sampler,
            num_workers=nw, pin_memory=pin, drop_last=True,
            worker_init_fn=worker_fn, generator=dl_gen,
        ),
        "tdd_train_eval": DataLoader(
            train_eval_ds, batch_size=bs, shuffle=False,
            num_workers=nw, pin_memory=pin,
        ),
        "tdd_test": DataLoader(
            test_ds, batch_size=bs, shuffle=False,
            num_workers=nw, pin_memory=pin,
        ),
        "train_df": train_df,
        "test_df": test_df,
    }


# ---------------------------------------------------------------------------
# 7. Exact sample-weighted KL + detection evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_loader_with_kl(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    paths: Optional[ReviewPaths] = None,
    threshold: Optional[float] = None,
    compute_kl_fn: Optional[Any] = None,
    compute_metrics_fn: Optional[Any] = None,
    calibrate_thresh_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Evaluate detection metrics AND exact sample-weighted gaze KL divergence
    D_KL(g || a) on a DataLoader (works identically for lambda>0 and lambda=0).
    """
    if paths is not None:
        attach_drive_code_to_syspath(paths)
    if compute_kl_fn is None or compute_metrics_fn is None or calibrate_thresh_fn is None:
        from core_modules import (  # type: ignore
            calibrate_decision_threshold,
            compute_gaze_kl_loss,
            compute_metrics,
        )
        compute_kl_fn = compute_kl_fn or compute_gaze_kl_loss
        compute_metrics_fn = compute_metrics_fn or compute_metrics
        calibrate_thresh_fn = calibrate_thresh_fn or calibrate_decision_threshold

    was_training = model.training
    model.eval()

    targets_list: List[float] = []
    probs_list: List[float] = []
    ids_list: List[str] = []
    kl_weighted_sum = 0.0
    n_gaze_total = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits, _, last_attn, _ = model(images)
        probs = torch.sigmoid(logits.reshape(-1))

        probs_list.extend(probs.detach().cpu().numpy().tolist())
        targets_list.extend(batch["has_lesion_gt"].reshape(-1).cpu().numpy().tolist())
        raw_ids = batch.get("image_id", batch.get("id", []))
        ids_list.extend([str(x) for x in raw_ids])

        if "has_gaze_map" in batch and "gaze_map" in batch:
            has_gaze = batch["has_gaze_map"].to(device, non_blocking=True).bool()
            n_gaze = int(has_gaze.sum().item())
            if n_gaze > 0:
                gaze_maps = batch["gaze_map"].to(device, non_blocking=True)
                kl_batch = compute_kl_fn("DUAL_ARM", last_attn, gaze_maps, has_gaze)
                kl_weighted_sum += float(kl_batch.item()) * n_gaze
                n_gaze_total += n_gaze

    if was_training:
        model.train()

    if not targets_list:
        raise ValueError("evaluate_loader_with_kl received an empty DataLoader.")

    targets = np.asarray(targets_list, dtype=np.int64)
    probs_arr = np.asarray(probs_list, dtype=np.float64)
    opt_thresh = (
        float(calibrate_thresh_fn(targets, probs_arr))
        if threshold is None
        else float(threshold)
    )
    preds = (probs_arr > opt_thresh).astype(np.int64)
    metrics = compute_metrics_fn(targets, preds, probs_arr)
    metrics["opt_threshold"] = opt_thresh
    metrics["gaze_kl"] = (kl_weighted_sum / n_gaze_total) if n_gaze_total > 0 else float("nan")
    metrics["n_gaze_samples"] = int(n_gaze_total)

    return {
        "metrics": metrics,
        "targets": targets,
        "preds": preds,
        "probs": probs_arr,
        "image_ids": np.asarray(ids_list),
    }
