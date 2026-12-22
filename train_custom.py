#!/usr/bin/env python3
"""Training / LOSO evaluation pipeline for the German 20-class KWS task.

Classes 0..18 are the existing 19 German command folders in sorted order.
Class 19 is ``20_No_Command`` (silence / background noise / no-command).  It is
built from real background-noise windows (fixed 70/10/20 train/val/eval split)
plus deterministic low-level synthetic white/pink noise.  There is NO separate
out-of-vocabulary speech corpus: unknown speech rejection relies on the
confidence threshold, not on class-19 training data.

Examples
--------
Prepare the cached noise windows once (GStreamer decode + soundfile windows):
    python negative_data.py --prepare

Fast CPU smoke test using real and synthetic negatives:
    python train_custom.py --smoke-test

One-fold pilot comparing negative fractions:
    python train_custom.py --speaker a10og --negative-fraction 0.05 --epochs 30
    python train_custom.py --speaker a10og --negative-fraction 0.10 --epochs 30

Full 11-speaker leave-one-speaker-out evaluation:
    python train_custom.py --epochs 80 --batch-size 32 --num-workers 0 --lr 0.02 --bf16

Selected folds:
    python train_custom.py --speaker o08ea
    python train_custom.py --folds o08ea,c12zc

Final model on all 11 speakers (for export):
    python train_custom.py --train-all --epochs 80 --batch-size 32 --num-workers 0 --lr 0.02 --bf16
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import hashlib
import json
import math
import os
import pickle
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from bcresnet import BCResNets
from custom_data import (
    AugmentConfig,
    KWSWaveDataset,
    LogMelFeature,
    Sample,
    TARGET_SAMPLES,
    NO_COMMAND_LABEL,
    discover_samples,
    limit_samples_per_class,
    split_validation_samples,
    validate_dataset,
)
from negative_data import (
    BackgroundAugmenter,
    DEFAULT_CACHE_DIR,
    DEFAULT_SOURCE,
    DEFAULT_SPLIT_SALT,
    DEFAULT_SYNTHETIC_RMS_LEVELS_DB,
    NO_COMMAND_INDEX,
    NegativeItem,
    NegativePools,
    build_negative_pools,
    limit_pools_for_smoke,
    prepare_background_cache,
)

NUM_CLASSES = 20
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(_worker_id: int) -> None:
    # Keep DataLoader workers single-threaded to avoid CPU oversubscription.
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def _hash_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def parse_folds(args: argparse.Namespace, speakers: Sequence[str]) -> List[str]:
    selected: List[str] = []
    raw_parts: List[str] = []
    if args.folds:
        raw_parts.extend(p.strip() for p in args.folds.split(",") if p.strip())
    if args.speaker:
        raw_parts.append(args.speaker.strip())
    if not raw_parts:
        return list(speakers)

    for part in raw_parts:
        if part in speakers:
            selected.append(part)
        elif part.isdigit():
            idx = int(part)
            if 0 <= idx < len(speakers):
                selected.append(speakers[idx])
            else:
                raise ValueError(f"Fold index {idx} out of range (0..{len(speakers)-1})")
        else:
            raise ValueError(f"Unknown speaker/fold '{part}'. Available: {list(speakers)}")
    seen = set()
    unique = []
    for s in selected:
        if s not in seen:
            unique.append(s)
            seen.add(s)
    return unique


def build_model(tau: float, num_classes: int = NUM_CLASSES) -> BCResNets:
    return BCResNets(int(round(tau * 8)), num_classes=num_classes)


def maybe_warm_start(model: nn.Module, args: argparse.Namespace) -> bool:
    """Optionally initialize the model from an existing checkpoint.

    Supports:
    * 19-class checkpoint -> 20-class expansion: backbone and first 19 command
      output rows are copied; the appended class-19 row is initialized to the
      mean of the 19 command rows.
    * 20-class checkpoint -> 20-class continuation (e.g. a second cosine cycle
      from a v2 fold/final model, preserving the same speaker-disjoint split).
    """
    if not args.warm_start:
        return False
    path = Path(args.warm_start)
    if not path.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {path}")
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    old_state = payload["model_state_dict"]
    old_rows = int(payload.get("num_classes", len(payload.get("labels", [])) or 19))
    if old_rows not in (19, NUM_CLASSES):
        raise ValueError(f"Warm-start checkpoint must have 19 or 20 classes, got {old_rows}")
    target = model.state_dict()
    loaded = 0
    expanded = False
    for key, old_val in old_state.items():
        if key not in target:
            continue
        new_val = target[key]
        if old_val.shape == new_val.shape:
            new_val.copy_(old_val)
            loaded += 1
        elif (
            old_rows == 19
            and key in ("classifier.5.weight", "classifier.5.bias")
            and old_val.shape[0] == 19
            and new_val.shape[0] == 20
        ):
            # Append a new class-19 output row initialized to the mean of the
            # 19 existing command rows.
            new_val[:19].copy_(old_val)
            new_val[19].copy_(old_val.float().mean(dim=0).to(dtype=new_val.dtype))
            loaded += 1
            expanded = True
        else:
            print(f"[warm-start] skipping shape-mismatched key {key}: {tuple(old_val.shape)} vs {tuple(new_val.shape)}")
    model.load_state_dict(target)
    if expanded:
        print(f"[warm-start] loaded {loaded} tensors from {path}; appended class-19 output row")
    else:
        print(f"[warm-start] loaded {loaded} tensors from {path} (20-class continuation)")
    return True


def _rotate_indices(length: int, quota: int, epoch: int, seed: int, salt: str) -> List[int]:
    """Select ``quota`` indices without replacement, rotating through the full pool.

    Successive epochs advance a global offset through a deterministic seeded
    permutation; when the pool is exhausted a fresh deterministic permutation
    is generated.  This guarantees all pool items are eventually visited and the
    same few snippets are not reused every epoch.
    """
    if quota <= 0 or length <= 0:
        return []
    if quota >= length:
        # Rare for very small smoke pools: still deterministic.
        rng = np.random.default_rng(seed + epoch * 1_000_003 + _hash_int(salt) % 100_000_019)
        return rng.permutation(length).tolist()
    selected: List[int] = []
    start = epoch * quota
    end = start + quota
    for pos in range(start, end):
        cycle = pos // length
        within = pos % length
        rng = np.random.default_rng(seed + cycle * 1_000_003 + _hash_int(salt) % 100_000_019)
        perm = rng.permutation(length)
        selected.append(int(perm[within]))
    return selected


class NegativeTrainDataset(Dataset):
    """Class-19 training pool with deterministic per-epoch rotation and gain."""

    def __init__(
        self,
        pools: NegativePools,
        quota: int,
        seed: int,
        real_mix_fraction: Optional[float] = None,
    ):
        self.pools = pools
        self.seed = int(seed)
        self.epoch = 0
        self.real_items = [it for it in pools.train if it.source == "real_bg"]
        self.synth_items = [it for it in pools.train if it.source == "synthetic"]
        self.quota = int(quota)
        mix = pools.real_mix_fraction if real_mix_fraction is None else float(real_mix_fraction)
        q_real = int(round(self.quota * mix))
        q_real = min(q_real, len(self.real_items)) if self.real_items else 0
        q_synth = self.quota - q_real
        if q_synth > len(self.synth_items):
            q_synth = len(self.synth_items)
            q_real = min(len(self.real_items), self.quota - q_synth)
        self.quota_real = q_real
        self.quota_synth = q_synth
        self.feature = LogMelFeature()
        self._chosen: List[Tuple[str, NegativeItem]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        real_idx = _rotate_indices(len(self.real_items), self.quota_real, self.epoch, self.seed, "real")
        synth_idx = _rotate_indices(len(self.synth_items), self.quota_synth, self.epoch, self.seed, "synth")
        chosen = [("real", self.real_items[i]) for i in real_idx] + [
            ("synth", self.synth_items[i]) for i in synth_idx
        ]
        rng = np.random.default_rng(self.seed + self.epoch * 7_919 + 17)
        rng.shuffle(chosen)
        self._chosen = chosen

    def __len__(self) -> int:
        return len(self._chosen)

    def __getitem__(self, idx: int):
        _src, item = self._chosen[idx]
        wave = self.pools.waveform(item, epoch=self.epoch, training=True)
        with torch.no_grad():
            feat = self.feature(wave.unsqueeze(0)).squeeze(0)
        return feat, NO_COMMAND_INDEX, idx


class EpochTrainDataset(Dataset):
    """All command samples once per epoch + class-19 quota only.

    Every one of the 19 command classes is retained in every epoch.  Negative
    samples never replace command samples; they are appended up to the
    configured effective fraction ``f = n_neg / (n_cmd + n_neg)``.
    """

    def __init__(
        self,
        command_ds: KWSWaveDataset,
        negative_ds: NegativeTrainDataset,
        negative_fraction: float,
    ):
        self.command_ds = command_ds
        self.negative_ds = negative_ds
        self.negative_fraction = float(negative_fraction)
        if not (0.0 <= self.negative_fraction < 1.0):
            raise ValueError(f"negative_fraction must be in [0,1), got {negative_fraction}")
        self.n_cmd = len(command_ds)
        self.n_neg = int(round(self.n_cmd * self.negative_fraction / max(1e-9, 1.0 - self.negative_fraction)))
        if negative_fraction > 0 and self.n_neg == 0 and self.n_cmd > 0:
            self.n_neg = 1
        # Rebuild the negative dataset quota now that n_neg is known.
        self.negative_ds.quota = self.n_neg
        mix = self.negative_ds.pools.real_mix_fraction
        q_real = int(round(self.n_neg * mix))
        q_real = min(q_real, len(self.negative_ds.real_items)) if self.negative_ds.real_items else 0
        q_synth = self.n_neg - q_real
        if q_synth > len(self.negative_ds.synth_items):
            q_synth = len(self.negative_ds.synth_items)
            q_real = min(len(self.negative_ds.real_items), self.n_neg - q_synth)
        self.negative_ds.quota_real = q_real
        self.negative_ds.quota_synth = q_synth
        self.negative_ds.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.command_ds.epoch = int(epoch)
        self.negative_ds.set_epoch(epoch)

    def __len__(self) -> int:
        return self.n_cmd + self.n_neg

    def __getitem__(self, idx: int):
        if idx < self.n_cmd:
            feat, label, sample_idx = self.command_ds[idx]
            return feat, label, sample_idx
        feat, label, neg_idx = self.negative_ds[idx - self.n_cmd]
        return feat, label, -(neg_idx + 1)


class NegativeEvalDataset(Dataset):
    """Fixed deterministic validation/held-out negative feature dataset."""

    def __init__(
        self,
        items: Sequence[NegativeItem],
        pools: NegativePools,
        precompute_features: bool = True,
    ):
        self.items = list(items)
        self.pools = pools
        self.feature = LogMelFeature()
        self._cache: Optional[torch.Tensor] = None
        if precompute_features:
            feats = []
            with torch.no_grad():
                for item in self.items:
                    wave = pools.waveform(item, epoch=0, training=False)
                    feats.append(self.feature(wave.unsqueeze(0)).squeeze(0))
            self._cache = (
                torch.stack(feats, dim=0)
                if feats
                else torch.empty(0, 1, 40, 301, dtype=torch.float32)
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        if self._cache is not None:
            feat = self._cache[idx]
        else:
            item = self.items[idx]
            wave = self.pools.waveform(item, epoch=0, training=False)
            with torch.no_grad():
                feat = self.feature(wave.unsqueeze(0)).squeeze(0)
        return feat, NO_COMMAND_INDEX, idx


def make_augment_config(args: argparse.Namespace) -> AugmentConfig:
    return AugmentConfig(
        enabled=not args.no_augment,
        time_shift_s=args.time_shift,
        gain_min=args.gain_min,
        gain_max=args.gain_max,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
        specaugment=not args.no_specaugment,
        specaug_prob=args.specaug_prob,
        freq_mask_param=args.freq_mask_param,
        time_mask_param=args.time_mask_param,
        freq_mask_num=args.freq_mask_num,
        time_mask_num=args.time_mask_num,
        noise_prob=args.noise_prob,
        noise_max_amp=args.noise_amp,
        bg_aug_prob=args.bg_aug_prob,
        bg_aug_snr_min_db=args.bg_aug_snr_min_db,
        bg_aug_snr_max_db=args.bg_aug_snr_max_db,
        specaug_fill=args.specaug_fill,
        pitch_prob=args.pitch_prob,
        pitch_semitones_min=args.pitch_semitones_min,
        pitch_semitones_max=args.pitch_semitones_max,
        vtlp_prob=args.vtlp_prob,
        vtlp_alpha_min=args.vtlp_alpha_min,
        vtlp_alpha_max=args.vtlp_alpha_max,
        rir_prob=args.rir_prob,
        rir_dir=args.rir_dir,
        rir_real_prob=args.rir_real_prob,
        rir_rt60_min=args.rir_rt60_min,
        rir_rt60_max=args.rir_rt60_max,
        rir_wet_min=args.rir_wet_min,
        rir_wet_max=args.rir_wet_max,
        eq_prob=args.eq_prob,
        eq_tilt_min_db_per_octave=args.eq_tilt_min,
        eq_tilt_max_db_per_octave=args.eq_tilt_max,
        eq_highpass_min_hz=args.eq_highpass_min_hz,
        eq_highpass_max_hz=args.eq_highpass_max_hz,
        eq_lowpass_min_hz=args.eq_lowpass_min_hz,
        eq_lowpass_max_hz=args.eq_lowpass_max_hz,
        mixup_alpha=args.mixup_alpha,
        mixup_prob=args.mixup_prob,
        clean_prob=args.clean_prob,
    )


def make_train_loaders(
    args: argparse.Namespace,
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    heldout_samples: Optional[Sequence[Sample]],
    negative_pools: NegativePools,
    seed: int,
    command_labels: Optional[Sequence[str]] = None,
):
    original_train_samples = list(train_samples)
    if command_labels is not None:
        train_samples, oversample_map = expand_oversampled_command_samples(
            original_train_samples, command_labels, args.class_oversample
        )
    else:
        oversample_map = parse_class_oversample_specs(args.class_oversample, [])
    aug_cfg = make_augment_config(args)
    bg_augmenter = (
        BackgroundAugmenter(negative_pools, real_prob=args.bg_aug_real_prob)
        if (args.bg_aug_prob > 0 and not args.no_augment)
        else None
    )
    command_train_ds = KWSWaveDataset(
        train_samples,
        augment=True,
        augment_cfg=aug_cfg,
        noise_dir=args.noise_dir,
        seed=seed,
        precompute_features=False,
        bg_augmenter=bg_augmenter,
        preload_waveforms=args.preload_waveforms,
    )
    # NegativeTrainDataset needs quota only after EpochTrainDataset is built;
    # create with temporary quota=0 and let EpochTrainDataset set it.
    neg_train_ds = NegativeTrainDataset(negative_pools, quota=0, seed=seed)
    train_ds = EpochTrainDataset(command_train_ds, neg_train_ds, args.negative_fraction)

    def no_aug_loader(samples: Sequence[Sample], pools_items: Sequence[NegativeItem]):
        cmd_ds = (
            KWSWaveDataset(samples, augment=False, precompute_features=True)
            if len(samples) > 0
            else None
        )
        neg_ds = (
            NegativeEvalDataset(pools_items, negative_pools, precompute_features=True)
            if len(pools_items) > 0
            else None
        )
        cmd_loader = (
            DataLoader(
                cmd_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
            )
            if cmd_ds is not None
            else None
        )
        neg_loader = (
            DataLoader(
                neg_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
            )
            if neg_ds is not None
            else None
        )
        return cmd_ds, cmd_loader, neg_ds, neg_loader

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader_generator = g
    val_cmd_ds, val_cmd_loader, val_neg_ds, val_neg_loader = no_aug_loader(
        val_samples, negative_pools.val
    )
    heldout_cmd_ds, heldout_cmd_loader, heldout_neg_ds, heldout_neg_loader = no_aug_loader(
        heldout_samples or [], negative_pools.eval
    )
    return {
        "aug_cfg": aug_cfg,
        "train_ds": train_ds,
        "class_oversample_map": oversample_map,
        "original_train_samples": original_train_samples,
        "train_loader": None,  # DataLoader built per epoch with deterministic shuffle
        "train_generator": train_loader_generator,
        "val_cmd_ds": val_cmd_ds,
        "val_cmd_loader": val_cmd_loader,
        "val_neg_ds": val_neg_ds,
        "val_neg_loader": val_neg_loader,
        "heldout_cmd_ds": heldout_cmd_ds,
        "heldout_cmd_loader": heldout_cmd_loader,
        "heldout_neg_ds": heldout_neg_ds,
        "heldout_neg_loader": heldout_neg_loader,
    }


@torch.no_grad()
def evaluate_logits(
    model: nn.Module, loader: DataLoader, device: torch.device, num_samples: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    model.eval()
    logits_all = torch.zeros(num_samples, NUM_CLASSES)
    labels_all = torch.zeros(num_samples, dtype=torch.long)
    indices_all = torch.zeros(num_samples, dtype=torch.long)
    total_loss = 0.0
    total = 0
    for feats, labels, idx in loader:
        feats = feats.to(device)
        labels_dev = labels.to(device)
        logits = model(feats)
        loss = F.cross_entropy(logits, labels_dev, reduction="sum")
        total_loss += float(loss.item())
        total += int(labels.numel())
        logits_all[idx] = logits.detach().cpu().float()
        labels_all[idx] = labels.long()
        indices_all[idx] = idx.long()
    return logits_all, labels_all, indices_all, total_loss / max(1, total)


def compute_confusion_and_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]
) -> Dict[str, object]:
    c = len(labels)
    cm = np.zeros((c, c), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        ti, pi = int(t), int(p)
        if 0 <= ti < c and 0 <= pi < c:
            cm[ti, pi] += 1

    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for i, name in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positives": tp,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    total = int(len(y_true))
    accuracy = float(np.mean(y_true == y_pred)) if total > 0 else 0.0
    macro = {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
    }
    weighted = {
        "precision": float(np.average(precisions, weights=supports)) if sum(supports) else 0.0,
        "recall": float(np.average(recalls, weights=supports)) if sum(supports) else 0.0,
        "f1": float(np.average(f1s, weights=supports)) if sum(supports) else 0.0,
    }
    return {
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "accuracy": accuracy,
        "macro_avg": macro,
        "weighted_avg": weighted,
        "num_samples": total,
    }


def compute_command_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    command_labels: Sequence[str],
) -> Dict[str, object]:
    """19-command-only metrics on command samples with 20-class predictions.

    Predictions of class 19 count as missed/false-negative commands for recall
    and accuracy, and are also reported separately as ``rejected_by_class19``.
    The 19x19 confusion matrix only contains predicted command classes 0..18.
    """
    n = len(command_labels)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        ti, pi = int(t), int(p)
        if 0 <= ti < n and 0 <= pi < n:
            cm[ti, pi] += 1
    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for i, name in enumerate(command_labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        support = int(np.sum(y_true == i))
        fn = support - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positives": tp,
            "false_negatives": int(fn),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)
    total = int(len(y_true))
    rejected = int(np.sum(y_pred == NO_COMMAND_INDEX))
    wrong_cmd = int(np.sum((y_pred != NO_COMMAND_INDEX) & (y_pred != y_true)))
    closed_mask = y_pred != NO_COMMAND_INDEX
    closed_acc = (
        float(np.mean(y_pred[closed_mask] == y_true[closed_mask]))
        if int(closed_mask.sum()) > 0
        else 0.0
    )
    return {
        "accuracy": float(np.mean(y_pred == y_true)) if total > 0 else 0.0,
        "closed_set_accuracy": closed_acc,
        "macro_avg": {
            "precision": float(np.mean(precisions)),
            "recall": float(np.mean(recalls)),
            "f1": float(np.mean(f1s)),
        },
        "weighted_avg": {
            "precision": float(np.average(precisions, weights=supports)) if sum(supports) else 0.0,
            "recall": float(np.average(recalls, weights=supports)) if sum(supports) else 0.0,
            "f1": float(np.average(f1s, weights=supports)) if sum(supports) else 0.0,
        },
        "per_class": per_class,
        "per_command": per_class,
        "confusion_matrix": cm.tolist(),
        "num_samples": total,
        "rejected_by_class19_count": rejected,
        "rejected_by_class19_fraction": rejected / total if total > 0 else 0.0,
        "wrong_command_predictions": wrong_cmd,
    }


def negative_rejection_breakdown(
    items: Sequence[NegativeItem],
    probs: np.ndarray,
    pred: np.ndarray,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    """Negative rejection recall / FAR overall, by source and by kind."""

    def _stats(mask: np.ndarray) -> Dict[str, object]:
        if not mask.any():
            return {"num_samples": 0, "rejection_recall": None, "far": None, "accepted_commands": 0}
        idx = np.where(mask)[0]
        p = probs[idx]
        pr = pred[idx]
        conf = p.max(axis=1)
        if threshold is None:
            rejected = pr == NO_COMMAND_INDEX
        else:
            # Inference policy: class-19 argmax rejects regardless of threshold;
            # otherwise command is accepted only if top-1 prob >= threshold.
            rejected = (pr == NO_COMMAND_INDEX) | (conf < float(threshold))
        accepted = ~rejected
        n = int(len(idx))
        return {
            "num_samples": n,
            "rejected": int(rejected.sum()),
            "accepted_commands": int(accepted.sum()),
            "rejection_recall": float(rejected.mean()),
            "far": float(accepted.mean()),
            "raw_class19_argmax_rate": float(np.mean(pr == NO_COMMAND_INDEX)),
        }

    all_mask = np.ones(len(items), dtype=bool)
    real_mask = np.array([it.source == "real_bg" for it in items], dtype=bool)
    synth_mask = np.array([it.source == "synthetic" for it in items], dtype=bool)
    kinds = sorted({it.kind for it in items})
    by_kind = {
        k: _stats(np.array([it.kind == k for it in items], dtype=bool)) for k in kinds
    }
    return {
        "threshold": threshold,
        "all": _stats(all_mask),
        "by_source": {"real_bg": _stats(real_mask), "synthetic": _stats(synth_mask)},
        "by_kind": by_kind,
    }


def analyze_threshold(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, object]:
    """Threshold sweep using 20-class argmax + class-19 rejection policy.

    For each threshold t:
      * class-19 argmax => rejected regardless of t;
      * command argmax => accepted only if top-1 probability >= t;
      * negatives => false accept iff predicted command and prob >= t.

    Recommended threshold follows the same precision/coverage policy as the
    preserved 19-class baseline, extended with a held-out negative FAR ceiling:
    lowest threshold with accepted-command accuracy >= target (0.75), command
    coverage >= 0.25 and negative FAR <= 0.01.  If the target is unreachable the
    target is relaxed to the maximum accepted-command accuracy meeting the
    coverage and FAR constraints.
    """
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    cmd_mask = y_true != NO_COMMAND_INDEX
    neg_mask = ~cmd_mask
    n_cmd = int(cmd_mask.sum())
    n_neg = int(neg_mask.sum())

    def stats_at(t: float) -> Dict[str, object]:
        if n_cmd:
            pred_cmd = pred[cmd_mask]
            conf_cmd = conf[cmd_mask]
            true_cmd = y_true[cmd_mask]
            accepted_cmd = (pred_cmd != NO_COMMAND_INDEX) & (conf_cmd >= t)
            correct_cmd = accepted_cmd & (pred_cmd == true_cmd)
            wrong_accepted_cmd = accepted_cmd & (pred_cmd != true_cmd)
            cmd_coverage = float(accepted_cmd.mean())
            cmd_correct_accept_rate = float(correct_cmd.mean())
            cmd_accepted_acc = (
                float(correct_cmd.sum() / accepted_cmd.sum()) if int(accepted_cmd.sum()) > 0 else None
            )
            cmd_rejected_by19 = int((pred_cmd == NO_COMMAND_INDEX).sum())
            cmd_rejected_below = int(((pred_cmd != NO_COMMAND_INDEX) & (conf_cmd < t)).sum())
        else:
            accepted_cmd = np.zeros(0, dtype=bool)
            cmd_coverage = 0.0
            cmd_correct_accept_rate = 0.0
            cmd_accepted_acc = None
            wrong_accepted_cmd = np.zeros(0, dtype=bool)
            cmd_rejected_by19 = 0
            cmd_rejected_below = 0
        if n_neg:
            pred_neg = pred[neg_mask]
            conf_neg = conf[neg_mask]
            false_accept_neg = (pred_neg != NO_COMMAND_INDEX) & (conf_neg >= t)
            neg_rej = 1.0 - float(false_accept_neg.mean())
            neg_far = float(false_accept_neg.mean())
            neg_rej_by19 = float(np.mean(pred_neg == NO_COMMAND_INDEX))
            neg_rejected_below = int(
                ((pred_neg != NO_COMMAND_INDEX) & (conf_neg < t)).sum()
            )
        else:
            neg_rej = 0.0
            neg_far = 0.0
            neg_rej_by19 = 0.0
            neg_rejected_below = 0
        balanced = 0.5 * cmd_correct_accept_rate + 0.5 * neg_rej
        # Additional diagnostic: penalize wrong accepted commands as well as
        # false accepts on negatives (Youden-like balanced score).
        penalized = (
            0.5 * ((cmd_correct_accept_rate - (accepted_cmd.mean() - cmd_correct_accept_rate)))
            + 0.5 * neg_rej
            if n_cmd
            else 0.5 * neg_rej
        )
        return {
            "threshold": float(t),
            "command_coverage": cmd_coverage,
            "command_correct_accept_rate": cmd_correct_accept_rate,
            "command_accuracy_on_accepted": cmd_accepted_acc,
            "command_thresholded_accuracy": cmd_correct_accept_rate,
            "accepted_correct_commands": int(correct_cmd.sum()) if n_cmd else 0,
            "accepted_wrong_commands": int(wrong_accepted_cmd.sum()) if n_cmd else 0,
            "command_rejected_by_class19": cmd_rejected_by19,
            "command_rejected_below_threshold": cmd_rejected_below,
            "negative_rejection_rate": neg_rej,
            "negative_far": neg_far,
            "negative_rejected_by_class19_rate": neg_rej_by19,
            "negative_rejected_below_threshold": neg_rejected_below,
            "balanced_decision_accuracy": balanced,
            "penalized_balanced_decision_accuracy": float(penalized),
        }

    grid = [round(i * 0.01, 2) for i in range(0, 100)]
    grid_stats = [stats_at(t) for t in grid]
    target_accepted_accuracy = 0.75
    min_command_coverage = 0.25
    max_negative_far = 0.01

    def meets_constraints(s: Dict[str, object]) -> bool:
        acc = s["command_accuracy_on_accepted"]
        return bool(
            s["command_coverage"] >= min_command_coverage
            and s["negative_far"] <= max_negative_far
            and acc is not None
            and acc >= target_accepted_accuracy
        )

    feasible = [s for s in grid_stats if meets_constraints(s)]
    if feasible:
        chosen = min(feasible, key=lambda s: s["threshold"])
        target_achieved = True
    else:
        # Relax the accepted-accuracy target to the best achievable under the
        # coverage >= 25% and FAR <= 1% constraints.
        candidates = [
            s
            for s in grid_stats
            if s["command_coverage"] >= min_command_coverage
            and s["negative_far"] <= max_negative_far
            and s["command_accuracy_on_accepted"] is not None
        ]
        if not candidates:
            candidates = [
                s for s in grid_stats if s["command_accuracy_on_accepted"] is not None
            ]
        if candidates:
            best_acc = max(float(s["command_accuracy_on_accepted"]) for s in candidates)
            ties = [
                s
                for s in candidates
                if abs(float(s["command_accuracy_on_accepted"]) - best_acc) <= 1e-12
            ]
            chosen = min(ties, key=lambda s: s["threshold"])
        else:
            # Degenerate smoke/small-run case: no command was ever accepted
            # (e.g. all predictions are class 19).  Fall back to threshold 0
            # so aggregation still succeeds and records the failure.
            chosen = stats_at(0.0)
        target_achieved = False

    coarse = [stats_at(round(i * 0.05, 2)) for i in range(0, 21)]
    defaults = {f"{t:.2f}": stats_at(t) for t in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]}
    return {
        "selection_rule": (
            "Lowest threshold with accepted-command accuracy >= target, command coverage >= 25% "
            "and held-out negative FAR <= 1%; if target is unreachable, relax the accepted-command "
            "accuracy target to the best achievable under the coverage and FAR constraints. "
            "This mirrors the 19-class baseline threshold policy and adds an explicit FAR ceiling. "
            "Class-19 argmax always rejects; command predictions are accepted only if top-1 "
            "softmax probability >= threshold."
        ),
        "target_accepted_accuracy": target_accepted_accuracy,
        "min_command_coverage": min_command_coverage,
        "max_negative_far": max_negative_far,
        "target_achieved": target_achieved,
        "recommended_threshold": float(chosen["threshold"]),
        "at_recommended_threshold": chosen,
        "at_default_thresholds": defaults,
        "sweep_step_0.05": coarse,
        "num_command_samples": n_cmd,
        "num_negative_samples": n_neg,
        "raw_argmax_at_threshold_0": stats_at(0.0),
    }


def save_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    csv_path: Path,
    png_path: Path,
    title: str = "LOSO Confusion Matrix (rows=true, cols=predicted)",
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true_command"] + list(labels))
        for i, name in enumerate(labels):
            writer.writerow([name] + [int(v) for v in cm[i]])

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(labels)
        fig, ax = plt.subplots(figsize=(16 if n > 19 else 14, 14 if n > 19 else 12))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        short = [f"{i}:{name}" for i, name in enumerate(labels)]
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(short, rotation=70, ha="right", fontsize=8)
        ax.set_yticklabels(short, fontsize=8)
        thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = int(cm[i, j])
                if val > 0:
                    ax.text(
                        j,
                        i,
                        str(val),
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if val > thresh else "black",
                    )
        fig.tight_layout()
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"[warn] could not render confusion matrix PNG: {exc}")


def soft_target_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float,
    num_classes: int = NUM_CLASSES,
    sample_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy supporting hard labels, soft targets, label smoothing,
    per-sample class weights and optional focal modulation.

    With ``sample_weights=None`` and ``focal_gamma=0`` this is bit-identical to
    the legacy v2 loss.
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if targets.ndim == 1:
        target = F.one_hot(targets.long(), num_classes=num_classes).to(log_probs.dtype)
    else:
        target = targets.to(log_probs.dtype)
    if label_smoothing > 0.0:
        target = target * (1.0 - label_smoothing) + label_smoothing / float(num_classes)
    ce = -(target * log_probs).sum(dim=-1)
    if focal_gamma and focal_gamma > 0.0:
        probs = log_probs.exp()
        p_t = (probs * target).sum(dim=-1).clamp(min=1e-8, max=1.0)
        ce = ((1.0 - p_t).clamp(min=0.0) ** float(focal_gamma)) * ce
    if sample_weights is not None:
        w = sample_weights.to(device=ce.device, dtype=ce.dtype)
        return (ce * w).sum() / w.sum().clamp(min=1e-8)
    return ce.mean()


def compute_command_class_weights(
    counts: Sequence[int],
    mode: str = "none",
    beta: float = 0.999,
) -> Optional[np.ndarray]:
    """Compute 20-class CE weights from the training-fold command counts.

    Only the 19 command classes are re-weighted; class 19 keeps weight 1.0 so
    negative rejection is not silently changed.  Command weights are normalized
    to mean 1.0 across the 19 commands (``mode='inverse'`` = inverse frequency,
    ``mode='effective'`` = effective-number class-balanced weighting).
    """
    if mode == "none":
        return None
    if mode not in ("inverse", "effective"):
        raise ValueError(f"Unknown class weighting mode: {mode}")
    raw: List[float] = []
    for c in range(19):
        n = max(1, int(counts[c]))
        if mode == "inverse":
            raw.append(1.0 / float(n))
        else:
            b = min(max(float(beta), 0.0), 0.999999)
            raw.append((1.0 - b) / max(1e-12, 1.0 - b**n))
    mean_raw = float(np.mean(raw))
    weights = [r / mean_raw for r in raw] + [1.0]
    return np.asarray(weights, dtype=np.float64)


def parse_class_oversample_specs(
    specs: Optional[Sequence[str]],
    labels: Sequence[str],
) -> Dict[int, int]:
    """Parse ``--class-oversample LABEL_OR_INDEX=FACTOR`` entries.

    Factors are integer repeat counts for command classes 0..18; factor 1 is
    a no-op.  Returns an index -> factor mapping.  Invalid/unknown targets are
    rejected instead of silently changing the wrong class.
    """
    mapping: Dict[int, int] = {}
    if not specs:
        return mapping
    label_to_idx = {name: idx for idx, name in enumerate(labels)}
    for raw in specs:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(
                f"--class-oversample expects LABEL_OR_INDEX=FACTOR, got {raw!r}"
            )
        key, value = text.rsplit("=", 1)
        key = key.strip()
        value = value.strip()
        try:
            factor = int(value)
        except ValueError as exc:
            raise ValueError(
                f"--class-oversample factor must be an integer, got {raw!r}"
            ) from exc
        if factor < 1:
            raise ValueError(
                f"--class-oversample factor must be >= 1, got {raw!r}"
            )
        if key.isdigit():
            idx = int(key)
        elif key in label_to_idx:
            idx = int(label_to_idx[key])
        else:
            raise ValueError(
                f"Unknown --class-oversample target {key!r}. "
                f"Available command labels: {list(labels)}"
            )
        if idx < 0 or idx >= 19:
            raise ValueError(
                f"--class-oversample target index must be 0..18, got {raw!r}"
            )
        mapping[idx] = factor
    return mapping


def expand_oversampled_command_samples(
    samples: Sequence[Sample],
    command_labels: Sequence[str],
    specs: Optional[Sequence[str]],
) -> Tuple[List[Sample], Dict[int, int]]:
    """Repeat selected command training samples for per-epoch oversampling.

    The expanded list is deterministic; each repeated slot gets its own dataset
    index, so augmentation RNG differs between copies and across epochs.  With
    no specs the input list is returned unchanged (preserving v2 RNG order).
    """
    mapping = parse_class_oversample_specs(specs, command_labels)
    if not mapping or all(f <= 1 for f in mapping.values()):
        return list(samples), mapping
    expanded: List[Sample] = []
    for sample in samples:
        factor = mapping.get(int(sample.label), 1)
        expanded.extend([sample] * factor)
    return expanded, mapping


def make_class_balanced_sample_weights(train_ds: "EpochTrainDataset") -> torch.Tensor:
    """Per-sample sampler weights preserving the configured negative fraction.

    Command classes receive equal total sampling mass (with replacement) while
    the negative class keeps its configured fraction f = n_neg / n_total.
    """
    command_samples = train_ds.command_ds.samples
    counts: Dict[int, int] = {}
    for s in command_samples:
        counts[s.label] = counts.get(s.label, 0) + 1
    n_cmd = len(command_samples)
    n_neg = int(train_ds.n_neg)
    total = n_cmd + n_neg
    f = float(n_neg) / float(max(1, total))
    weights: List[float] = []
    for s in command_samples:
        n_c = max(1, counts.get(s.label, 1))
        weights.append((1.0 - f) / (19.0 * float(n_c)))
    if n_neg > 0:
        weights.extend([f / float(n_neg)] * n_neg)
    return torch.tensor(weights, dtype=torch.double)


def scale_augment_config(cfg: AugmentConfig, scale: float) -> AugmentConfig:
    """Interpolate an augmentation config between clean (scale=0) and full."""
    s = max(0.0, min(1.0, float(scale)))
    if s >= 1.0:
        return cfg

    def prob(v: float) -> float:
        return max(0.0, min(1.0, float(v) * s))

    return AugmentConfig(
        enabled=cfg.enabled,
        time_shift_s=cfg.time_shift_s * s,
        gain_min=1.0 - s * (1.0 - cfg.gain_min),
        gain_max=1.0 + s * (cfg.gain_max - 1.0),
        speed_min=1.0 - s * (1.0 - cfg.speed_min),
        speed_max=1.0 + s * (cfg.speed_max - 1.0),
        specaugment=cfg.specaugment,
        specaug_prob=prob(cfg.specaug_prob),
        freq_mask_param=cfg.freq_mask_param,
        time_mask_param=cfg.time_mask_param,
        freq_mask_num=cfg.freq_mask_num,
        time_mask_num=cfg.time_mask_num,
        noise_prob=prob(cfg.noise_prob),
        noise_max_amp=cfg.noise_max_amp,
        bg_aug_prob=prob(cfg.bg_aug_prob),
        bg_aug_snr_min_db=cfg.bg_aug_snr_min_db,
        bg_aug_snr_max_db=cfg.bg_aug_snr_max_db,
        specaug_fill=cfg.specaug_fill,
        pitch_prob=prob(cfg.pitch_prob),
        pitch_semitones_min=cfg.pitch_semitones_min * s,
        pitch_semitones_max=cfg.pitch_semitones_max * s,
        vtlp_prob=prob(cfg.vtlp_prob),
        vtlp_alpha_min=1.0 + s * (cfg.vtlp_alpha_min - 1.0),
        vtlp_alpha_max=1.0 + s * (cfg.vtlp_alpha_max - 1.0),
        rir_prob=prob(cfg.rir_prob),
        rir_dir=cfg.rir_dir,
        rir_real_prob=cfg.rir_real_prob,
        rir_rt60_min=cfg.rir_rt60_min,
        rir_rt60_max=cfg.rir_rt60_max,
        rir_wet_min=1.0 - s * (1.0 - cfg.rir_wet_min),
        rir_wet_max=1.0 - s * (1.0 - cfg.rir_wet_max),
        eq_prob=prob(cfg.eq_prob),
        eq_tilt_min_db_per_octave=cfg.eq_tilt_min_db_per_octave * s,
        eq_tilt_max_db_per_octave=cfg.eq_tilt_max_db_per_octave * s,
        eq_highpass_min_hz=cfg.eq_highpass_min_hz,
        eq_highpass_max_hz=cfg.eq_highpass_max_hz,
        eq_lowpass_min_hz=cfg.eq_lowpass_min_hz,
        eq_lowpass_max_hz=cfg.eq_lowpass_max_hz,
        mixup_alpha=cfg.mixup_alpha,
        mixup_prob=prob(cfg.mixup_prob),
        clean_prob=cfg.clean_prob,
    )


def fit_temperature_scaling(
    logits: np.ndarray, labels: np.ndarray
) -> Tuple[float, float, float]:
    """Fit a scalar temperature on inner-validation logits (NLL minimization).

    Returns ``(temperature, nll_before, nll_after)``.  Used only with
    speaker-disjoint inner validation data, never held-out speakers/negatives.
    """
    if len(logits) == 0:
        return 1.0, 0.0, 0.0
    x = torch.as_tensor(np.asarray(logits, dtype=np.float64), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long)

    def nll(t: float) -> float:
        return float(F.cross_entropy(x / float(t), y).item())

    nll_before = nll(1.0)
    grid = np.arange(0.05, 5.0001, 0.01)
    vals = [nll(float(t)) for t in grid]
    best_t = float(grid[int(np.argmin(vals))])
    around = np.arange(max(0.05, best_t - 0.02), best_t + 0.0201, 0.0005)
    vals2 = [nll(float(t)) for t in around]
    best_t = float(around[int(np.argmin(vals2))])
    best_nll = min(min(vals), min(vals2))
    return best_t, nll_before, float(best_nll)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    args: argparse.Namespace,
    labels: Sequence[str],
    heldout_speaker: Optional[str],
    trained_speakers: Sequence[str],
    best_epoch: int,
    best_val_acc: Optional[float],
    best_val_loss: Optional[float],
    seed: int,
    best_val_score: Optional[float] = None,
    warm_start_used: bool = False,
    state_type: str = "raw",
    candidate_states: Optional[Dict[str, object]] = None,
    calibration: Optional[Dict[str, object]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(labels) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} labels, got {len(labels)}")
    payload = {
        "model_state_dict": state_dict,
        "model_class": "BCResNets",
        "tau": float(args.tau),
        "base_c": int(round(args.tau * 8)),
        "num_classes": NUM_CLASSES,
        "labels": list(labels),
        "class_semantics": {
            "commands": "indices 0..18: existing 19 German command labels",
            "no_command": "index 19: 20_No_Command (silence/background/no-command)",
        },
        "heldout_speaker": heldout_speaker,
        "trained_speakers": list(trained_speakers),
        "best_epoch": int(best_epoch),
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "best_selection_score": best_val_score,
        "seed": int(seed),
        "warm_start_used": bool(warm_start_used),
        "warm_start_checkpoint": args.warm_start if warm_start_used else None,
        "negative_fraction": float(args.negative_fraction),
        "val_mode": args.val_mode,
        "val_fraction": float(args.val_fraction),
        "val_split_salt": args.val_split_salt,
        "selected_state_type": state_type,
        "candidate_states": candidate_states,
        "calibration": calibration,
        "training_method": {
            "class_weighting": args.class_weighting,
            "effective_number_beta": args.effective_number_beta,
            "focal_gamma": args.focal_gamma,
            "class_balanced_sampling": bool(args.class_balanced_sampling),
            "class_oversample": list(args.class_oversample),
            "ema_decay": args.ema_decay,
            "ema_start_epoch": args.ema_start_epoch,
            "topk_avg": args.topk_avg,
            "model_select": args.model_select,
            "clean_prob": args.clean_prob,
            "aug_curriculum_epochs": args.aug_curriculum_epochs,
            "aug_curriculum_start": args.aug_curriculum_start,
            "calibrate_temperature": bool(args.calibrate_temperature),
            "preload_waveforms": bool(args.preload_waveforms),
        },
        "extended_augmentation": {
            "pitch_prob": args.pitch_prob,
            "pitch_semitones_min": args.pitch_semitones_min,
            "pitch_semitones_max": args.pitch_semitones_max,
            "vtlp_prob": args.vtlp_prob,
            "vtlp_alpha_min": args.vtlp_alpha_min,
            "vtlp_alpha_max": args.vtlp_alpha_max,
            "rir_prob": args.rir_prob,
            "rir_dir": args.rir_dir,
            "rir_real_prob": args.rir_real_prob,
            "rir_rt60_min": args.rir_rt60_min,
            "rir_rt60_max": args.rir_rt60_max,
            "rir_wet_min": args.rir_wet_min,
            "rir_wet_max": args.rir_wet_max,
            "eq_prob": args.eq_prob,
            "eq_tilt_min": args.eq_tilt_min,
            "eq_tilt_max": args.eq_tilt_max,
            "specaug_prob": args.specaug_prob,
            "freq_mask_param": args.freq_mask_param,
            "time_mask_param": args.time_mask_param,
            "freq_mask_num": args.freq_mask_num,
            "time_mask_num": args.time_mask_num,
            "mixup_alpha": args.mixup_alpha,
            "mixup_prob": args.mixup_prob,
            "clean_prob": args.clean_prob,
        },
        "args": {
            "tau": args.tau,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
            "negative_fraction": args.negative_fraction,
            "negative_real_fraction": args.negative_real_fraction,
            "noise_split_salt": args.noise_split_salt,
            "bg_aug_prob": args.bg_aug_prob,
            "warm_start": args.warm_start,
            "class_weighting": args.class_weighting,
            "class_oversample": list(args.class_oversample),
            "focal_gamma": args.focal_gamma,
            "ema_decay": args.ema_decay,
            "topk_avg": args.topk_avg,
            "model_select": args.model_select,
            "calibrate_temperature": bool(args.calibrate_temperature),
        },
    }
    torch.save(payload, str(path))


def train_single_model(
    args: argparse.Namespace,
    labels: Sequence[str],
    command_labels: Sequence[str],
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    heldout_samples: Optional[Sequence[Sample]],
    heldout_name: Optional[str],
    trained_speakers: Sequence[str],
    negative_pools: NegativePools,
    seed: int,
    verbose_prefix: str = "",
):
    device = torch.device(args.device)
    set_seed(seed)
    bundle = make_train_loaders(
        args,
        train_samples,
        val_samples,
        heldout_samples,
        negative_pools,
        seed,
        command_labels=command_labels,
    )
    train_ds: EpochTrainDataset = bundle["train_ds"]
    val_cmd_loader = bundle["val_cmd_loader"]
    val_cmd_ds = bundle["val_cmd_ds"]
    val_neg_loader = bundle["val_neg_loader"]
    val_neg_ds = bundle["val_neg_ds"]
    heldout_cmd_loader = bundle["heldout_cmd_loader"]
    heldout_cmd_ds = bundle["heldout_cmd_ds"]
    heldout_neg_loader = bundle["heldout_neg_loader"]
    heldout_neg_ds = bundle["heldout_neg_ds"]

    # Training-fold class distribution (never uses validation/held-out data).
    command_counts = [0] * 19
    for s in train_ds.command_ds.samples:
        command_counts[int(s.label)] += 1
    class_weights_np = compute_command_class_weights(
        command_counts, args.class_weighting, args.effective_number_beta
    )
    class_weights_t = (
        torch.tensor(class_weights_np, dtype=torch.float32, device=device)
        if class_weights_np is not None
        else None
    )
    sampler_weights = (
        make_class_balanced_sample_weights(train_ds)
        if args.class_balanced_sampling
        else None
    )

    model = build_model(args.tau, NUM_CLASSES).to(device)
    warm_start_used = maybe_warm_start(model, args)
    lr = float(args.warm_start_lr) if (warm_start_used and args.warm_start_lr is not None) else (
        float(args.lr) * float(args.warm_start_lr_scale) if warm_start_used else float(args.lr)
    )
    base_aug_cfg = copy.deepcopy(bundle["aug_cfg"])
    aug_cfg = bundle["aug_cfg"]
    use_mixup = (
        aug_cfg.enabled
        and aug_cfg.mixup_alpha > 0.0
        and aug_cfg.mixup_prob > 0.0
    )
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    ema_enabled = bool(args.ema_decay and args.ema_decay > 0.0)
    ema_shadow: Optional[Dict[str, torch.Tensor]] = None
    ema_updates = 0
    ema_start_epoch = max(1, int(args.ema_start_epoch))
    if ema_enabled:
        ema_shadow = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    topk_k = int(args.topk_avg or 0)
    topk_entries: List[Tuple[float, float, int, Dict[str, torch.Tensor]]] = []
    aux_model = None
    if ema_enabled or topk_k > 1:
        # Build the evaluation-only auxiliary model without consuming the main
        # model's global RNG stream (dropout masks must match the legacy path).
        with torch.random.fork_rng(devices=[]):
            aux_model = build_model(args.tau, NUM_CLASSES).to(device)

    # DataLoader is created once per fold; shuffle order is re-seeded each epoch.
    def make_train_loader(epoch_seed: int) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(int(epoch_seed))
        if sampler_weights is not None:
            sampler = WeightedRandomSampler(
                sampler_weights,
                num_samples=len(train_ds),
                replacement=True,
                generator=g,
            )
            return DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=False,
                sampler=sampler,
                num_workers=args.num_workers,
                drop_last=False,
                worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
            )
        return DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=False,
            generator=g,
            worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        )

    def evaluate_validation_on(mdl):
        out = {
            "val_loss": None,
            "val_command_acc": None,
            "val_command_macro_f1": None,
            "val_neg_rej": None,
            "val_neg_far": None,
            "val_score": None,
        }
        if (
            val_cmd_loader is not None
            and val_cmd_ds is not None
            and len(val_cmd_ds) > 0
        ):
            val_cmd_logits, val_cmd_labels, _, val_cmd_loss = evaluate_logits(
                mdl, val_cmd_loader, device, len(val_cmd_ds)
            )
            val_cmd_probs = torch.softmax(val_cmd_logits, dim=-1).numpy()
            val_cmd_pred = val_cmd_probs.argmax(axis=1)
            val_command_acc = float(np.mean(val_cmd_pred == val_cmd_labels.numpy()))
            val_cmd_metrics = compute_command_metrics(
                val_cmd_labels.numpy(), val_cmd_pred, command_labels
            )
            val_command_macro_f1 = float(val_cmd_metrics["macro_avg"]["f1"])
            if val_neg_loader is not None and val_neg_ds is not None and len(val_neg_ds) > 0:
                val_neg_logits, val_neg_labels, _, val_neg_loss = evaluate_logits(
                    mdl, val_neg_loader, device, len(val_neg_ds)
                )
                val_neg_probs = torch.softmax(val_neg_logits, dim=-1).numpy()
                val_neg_pred = val_neg_probs.argmax(axis=1)
                val_neg_rej = float(np.mean(val_neg_pred == NO_COMMAND_INDEX))
                val_neg_far = 1.0 - val_neg_rej
            else:
                val_neg_loss = 0.0
                val_neg_rej = 0.0
                val_neg_far = 0.0
            n_total_val = len(val_cmd_ds) + (len(val_neg_ds) if val_neg_ds is not None else 0)
            val_loss = (
                val_cmd_loss * len(val_cmd_ds)
                + val_neg_loss * (len(val_neg_ds) if val_neg_ds is not None else 0)
            ) / max(1, n_total_val)
            val_score = (
                0.40 * val_command_acc
                + 0.30 * val_command_macro_f1
                + 0.30 * float(val_neg_rej)
            )
            out.update(
                {
                    "val_loss": val_loss,
                    "val_command_acc": val_command_acc,
                    "val_command_macro_f1": val_command_macro_f1,
                    "val_neg_rej": val_neg_rej,
                    "val_neg_far": val_neg_far,
                    "val_score": val_score,
                }
            )
        return out

    steps_per_epoch = max(1, int(math.ceil(len(train_ds) / args.batch_size)))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(round(max(0.0, args.warmup_epochs) * steps_per_epoch))
    warmup_steps = min(warmup_steps, total_steps)

    def lr_at(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return lr
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cos)

    best_state = None
    best_epoch = 0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_val_score = -1.0
    best_ema_state = None
    best_ema_epoch = 0
    best_ema_val_acc = -1.0
    best_ema_val_loss = float("inf")
    best_ema_val_score = -1.0
    step = 0
    history = []
    if warm_start_used:
        # Keep the initialization itself as a selectable raw state so a short
        # continuation can never overwrite a better pre-existing checkpoint on
        # inner-validation score.
        init_val_info = evaluate_validation_on(model)
        if init_val_info["val_score"] is not None:
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_epoch = 0
            best_val_acc = float(init_val_info["val_command_acc"])
            best_val_loss = float(init_val_info["val_loss"])
            best_val_score = float(init_val_info["val_score"])
            print(
                f"{verbose_prefix}warm-start initial state: "
                f"val_loss={best_val_loss:.4f} val_cmd_acc={best_val_acc:.4f} "
                f"val_score={best_val_score:.4f}"
            )
    print(
        f"{verbose_prefix}train samples/epoch={len(train_ds)} "
        f"({train_ds.n_cmd} commands + {train_ds.n_neg} negatives; "
        f"effective negative fraction={train_ds.n_neg / max(1, len(train_ds)):.4f})"
        + (
            f"; mixup alpha={aug_cfg.mixup_alpha:.2f} prob={aug_cfg.mixup_prob:.2f}"
            if use_mixup
            else ""
        )
        + (
            f"; class_weighting={args.class_weighting}"
            if class_weights_t is not None
            else ""
        )
        + (
            f"; focal_gamma={args.focal_gamma:.2f}"
            if args.focal_gamma and args.focal_gamma > 0
            else ""
        )
        + (
            f"; ema_decay={args.ema_decay}"
            if ema_enabled
            else ""
        )
        + (
            f"; class_oversample={bundle['class_oversample_map']}"
            if any(f > 1 for f in bundle["class_oversample_map"].values())
            else ""
        )
    )

    for epoch in range(1, args.epochs + 1):
        if args.aug_curriculum_epochs and args.aug_curriculum_epochs > 0:
            ramp = float(args.aug_curriculum_epochs)
            start_scale = float(args.aug_curriculum_start)
            frac = min(1.0, float(epoch - 1) / max(1e-9, ramp))
            aug_scale = start_scale + (1.0 - start_scale) * frac
            train_ds.command_ds.augment_cfg = scale_augment_config(base_aug_cfg, aug_scale)
        else:
            aug_scale = 1.0
        train_ds.set_epoch(epoch)
        if ema_enabled and epoch == ema_start_epoch:
            ema_shadow = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.train()
        train_loader = make_train_loader(seed + epoch * 104_729)
        mixup_rng = np.random.default_rng(seed + epoch * 7_919 + 31)
        total_loss = 0.0
        correct = 0
        seen = 0
        cmd_seen = 0
        neg_seen = 0
        t0 = time.time()
        for feats, targets, _idx in train_loader:
            step_lr = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            feats = feats.to(device, non_blocking=False)
            targets = targets.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            use_bf16 = bool(args.bf16 and device.type == "cpu")
            soft_targets = None
            mixed_feats = feats
            apply_mixup = (
                use_mixup
                and int(targets.numel()) > 1
                and float(mixup_rng.random()) < aug_cfg.mixup_prob
            )
            if apply_mixup:
                lam = float(mixup_rng.beta(aug_cfg.mixup_alpha, aug_cfg.mixup_alpha))
                perm = torch.randperm(feats.size(0), device=feats.device)
                mixed_feats = lam * feats + (1.0 - lam) * feats[perm]
                onehot = F.one_hot(targets.long(), NUM_CLASSES).to(torch.float32)
                soft_targets = lam * onehot + (1.0 - lam) * onehot[perm]
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(mixed_feats)
            sample_weights = class_weights_t[targets] if class_weights_t is not None else None
            loss = (
                soft_target_cross_entropy(
                    logits,
                    soft_targets,
                    args.label_smoothing,
                    sample_weights=sample_weights,
                    focal_gamma=args.focal_gamma,
                )
                if soft_targets is not None
                else soft_target_cross_entropy(
                    logits,
                    targets,
                    args.label_smoothing,
                    sample_weights=sample_weights,
                    focal_gamma=args.focal_gamma,
                )
            )
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step += 1
            if ema_enabled and epoch >= ema_start_epoch:
                ema_updates += 1
                decay = min(
                    float(args.ema_decay),
                    float(1 + ema_updates) / float(10 + ema_updates),
                )
                with torch.no_grad():
                    current = model.state_dict()
                    for k, v in current.items():
                        if ema_shadow[k].is_floating_point():
                            ema_shadow[k].mul_(decay).add_(
                                v.detach().cpu().to(ema_shadow[k].dtype), alpha=1.0 - decay
                            )
                        else:
                            ema_shadow[k].copy_(v.detach().cpu())

            bs = int(targets.numel())
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += bs
            cmd_seen += int((targets != NO_COMMAND_INDEX).sum().item())
            neg_seen += int((targets == NO_COMMAND_INDEX).sum().item())

        train_loss = total_loss / max(1, seen)
        train_acc = correct / max(1, seen)

        val_info = evaluate_validation_on(model)
        val_loss = val_info["val_loss"]
        val_command_acc = val_info["val_command_acc"]
        val_command_macro_f1 = val_info["val_command_macro_f1"]
        val_neg_rej = val_info["val_neg_rej"]
        val_neg_far = val_info["val_neg_far"]
        val_score = val_info["val_score"]
        if val_score is not None:
            improved = (val_score > best_val_score + 1e-9) or (
                abs(val_score - best_val_score) <= 1e-9 and val_loss < best_val_loss
            )
        else:
            improved = epoch == args.epochs

        if improved:
            best_epoch = epoch
            best_val_acc = float(val_command_acc) if val_command_acc is not None else float("nan")
            best_val_loss = float(val_loss) if val_loss is not None else float("nan")
            best_val_score = float(val_score) if val_score is not None else float("nan")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ema_val_info = None
        if ema_enabled and epoch >= ema_start_epoch and ema_shadow is not None and aux_model is not None:
            aux_model.load_state_dict(ema_shadow)
            ema_val_info = evaluate_validation_on(aux_model)
            ema_score = ema_val_info["val_score"]
            if ema_score is not None:
                ema_improved = (ema_score > best_ema_val_score + 1e-9) or (
                    abs(ema_score - best_ema_val_score) <= 1e-9
                    and ema_val_info["val_loss"] < best_ema_val_loss
                )
                if ema_improved:
                    best_ema_epoch = epoch
                    best_ema_val_acc = float(ema_val_info["val_command_acc"])
                    best_ema_val_loss = float(ema_val_info["val_loss"])
                    best_ema_val_score = float(ema_score)
                    best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_shadow.items()}

        if topk_k > 1 and val_score is not None:
            state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            topk_entries.append((float(val_score), float(val_loss), int(epoch), state_cpu))
            topk_entries.sort(key=lambda e: (e[0], -e[1]), reverse=True)
            topk_entries = topk_entries[:topk_k]

        record = {
            "epoch": epoch,
            "lr": lr_at(max(0, step - 1)),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_command_samples": cmd_seen,
            "train_negative_samples": neg_seen,
            "val_loss": val_loss,
            "val_command_accuracy": val_command_acc,
            "val_command_macro_f1": val_command_macro_f1,
            "val_negative_rejection_recall": val_neg_rej,
            "val_negative_far_raw": val_neg_far,
            "val_selection_score": val_score,
            "seconds": time.time() - t0,
        }
        if args.aug_curriculum_epochs and args.aug_curriculum_epochs > 0:
            record["aug_scale"] = float(aug_scale)
        if ema_val_info is not None:
            record.update(
                {
                    "ema_val_loss": ema_val_info["val_loss"],
                    "ema_val_command_accuracy": ema_val_info["val_command_acc"],
                    "ema_val_command_macro_f1": ema_val_info["val_command_macro_f1"],
                    "ema_val_negative_rejection_recall": ema_val_info["val_neg_rej"],
                    "ema_val_selection_score": ema_val_info["val_score"],
                }
            )
        history.append(record)
        dt = time.time() - t0
        val_str = (
            f" val_loss={val_loss:.4f} val_cmd_acc={val_command_acc:.4f} "
            f"val_cmd_f1={val_command_macro_f1:.4f} val_neg_rej={val_neg_rej:.4f} "
            f"val_score={val_score:.4f}"
            if val_loss is not None
            else ""
        )
        if ema_val_info is not None and ema_val_info["val_score"] is not None:
            val_str += (
                f" ema_val_score={ema_val_info['val_score']:.4f} "
                f"ema_cmd_acc={ema_val_info['val_command_acc']:.4f}"
            )
        print(
            f"{verbose_prefix}epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}{val_str} ({dt:.1f}s)"
        )

    assert best_state is not None

    # Candidate 3: top-k checkpoint soup (uniform average of the best raw
    # checkpoints ranked by the leakage-free inner-validation score).
    soup_state = None
    soup_val_info = None
    soup_topk_used = 0
    if topk_k > 1 and len(topk_entries) > 0:
        entries = topk_entries
        soup_state = {}
        for k in entries[0][3].keys():
            vals = [e[3][k] for e in entries]
            if vals[0].is_floating_point():
                soup_state[k] = torch.stack([v.float() for v in vals], dim=0).mean(dim=0).to(vals[0].dtype)
            else:
                soup_state[k] = vals[0].clone()
        soup_topk_used = len(entries)
        if aux_model is None:
            aux_model = build_model(args.tau, NUM_CLASSES).to(device)
        aux_model.load_state_dict(soup_state)
        soup_val_info = evaluate_validation_on(aux_model)

    candidates: Dict[str, Dict[str, object]] = {
        "raw": {
            "state": best_state,
            "epoch": int(best_epoch),
            "val_loss": float(best_val_loss),
            "val_acc": float(best_val_acc),
            "val_score": float(best_val_score),
        }
    }
    if best_ema_state is not None:
        candidates["ema"] = {
            "state": best_ema_state,
            "epoch": int(best_ema_epoch),
            "val_loss": float(best_ema_val_loss),
            "val_acc": float(best_ema_val_acc),
            "val_score": float(best_ema_val_score),
        }
    if soup_state is not None and soup_val_info is not None and soup_val_info["val_score"] is not None:
        candidates["soup"] = {
            "state": soup_state,
            "epoch": int(max((e[2] for e in topk_entries), default=0)),
            "val_loss": float(soup_val_info["val_loss"]),
            "val_acc": float(soup_val_info["val_command_acc"]),
            "val_score": float(soup_val_info["val_score"]),
        }

    select_mode = str(args.model_select)
    if select_mode == "best":
        chosen_name = max(
            candidates.keys(),
            key=lambda n: (float(candidates[n]["val_score"]), -float(candidates[n]["val_loss"])),
        )
    elif select_mode in candidates:
        chosen_name = select_mode
    else:
        chosen_name = "raw"
    chosen = candidates[chosen_name]
    selected_state = chosen["state"]
    selected_state_type = chosen_name
    selected_epoch = int(chosen["epoch"])
    selected_val_acc = float(chosen["val_acc"])
    selected_val_loss = float(chosen["val_loss"])
    selected_val_score = float(chosen["val_score"])
    candidate_meta = {
        name: {
            "epoch": int(c["epoch"]),
            "val_acc": float(c["val_acc"]),
            "val_loss": float(c["val_loss"]),
            "val_score": float(c["val_score"]),
        }
        for name, c in candidates.items()
    }
    if soup_state is not None and soup_val_info is not None and soup_val_info["val_score"] is None:
        candidate_meta["soup_computed"] = {"val_score": None, "topk_used": soup_topk_used}

    model.load_state_dict(selected_state)
    model.eval()

    # Leakage-free temperature scaling: fitted ONLY on the speaker-disjoint
    # inner-validation commands + fixed validation noise pool.  The held-out
    # speaker and held-out negative pool are never used.
    temperature = 1.0
    calibration_info = None
    if args.calibrate_temperature:
        val_logits_parts: List[np.ndarray] = []
        val_labels_parts: List[np.ndarray] = []
        if val_cmd_loader is not None and val_cmd_ds is not None and len(val_cmd_ds) > 0:
            l, y, _, _ = evaluate_logits(model, val_cmd_loader, device, len(val_cmd_ds))
            val_logits_parts.append(l.numpy())
            val_labels_parts.append(y.numpy())
        if val_neg_loader is not None and val_neg_ds is not None and len(val_neg_ds) > 0:
            l, y, _, _ = evaluate_logits(model, val_neg_loader, device, len(val_neg_ds))
            val_logits_parts.append(l.numpy())
            val_labels_parts.append(y.numpy())
        if val_logits_parts:
            all_l = np.concatenate(val_logits_parts, axis=0)
            all_y = np.concatenate(val_labels_parts, axis=0)
        else:
            all_l = np.zeros((0, NUM_CLASSES), dtype=np.float32)
            all_y = np.zeros((0,), dtype=np.int64)
        temperature, nll_before, nll_after = fit_temperature_scaling(all_l, all_y)
        calibration_info = {
            "fit_source": "speaker-disjoint inner validation commands + fixed validation noise pool",
            "temperature": float(temperature),
            "val_nll_before": float(nll_before),
            "val_nll_after": float(nll_after),
            "num_val_samples": int(len(all_y)),
        }

    heldout_command_predictions: List[Dict[str, object]] = []
    heldout_negative_predictions: List[Dict[str, object]] = []
    heldout_metrics = None
    if (
        heldout_cmd_loader is not None
        and heldout_cmd_ds is not None
        and len(heldout_cmd_ds) > 0
    ):
        cmd_logits, cmd_y, _, cmd_loss = evaluate_logits(
            model, heldout_cmd_loader, device, len(heldout_cmd_ds)
        )
        cmd_probs = torch.softmax(cmd_logits, dim=-1).numpy()
        cmd_probs_cal = (
            torch.softmax(cmd_logits / float(temperature), dim=-1).numpy()
            if args.calibrate_temperature
            else None
        )
        cmd_y_np = cmd_y.numpy()
        cmd_pred = cmd_probs.argmax(axis=1)
        cmd_metrics = compute_command_metrics(cmd_y_np, cmd_pred, command_labels)
        neg_metrics_raw = None
        neg_metrics_cal_raw = None
        neg_loss = 0.0
        if heldout_neg_loader is not None and heldout_neg_ds is not None and len(heldout_neg_ds) > 0:
            neg_logits, neg_y, _, neg_loss = evaluate_logits(
                model, heldout_neg_loader, device, len(heldout_neg_ds)
            )
            neg_probs = torch.softmax(neg_logits, dim=-1).numpy()
            neg_probs_cal = (
                torch.softmax(neg_logits / float(temperature), dim=-1).numpy()
                if args.calibrate_temperature
                else None
            )
            neg_pred = neg_probs.argmax(axis=1)
            neg_metrics_raw = negative_rejection_breakdown(
                negative_pools.eval, neg_probs, neg_pred, threshold=None
            )
            for i, item in enumerate(negative_pools.eval):
                row = {
                    "item": item,
                    "probabilities": neg_probs[i].astype(float).tolist(),
                    "pred_idx": int(neg_pred[i]),
                    "confidence": float(neg_probs[i].max()),
                    "true_idx": NO_COMMAND_INDEX,
                    "fold_speaker": heldout_name,
                }
                if neg_probs_cal is not None:
                    row["calibrated_probabilities"] = neg_probs_cal[i].astype(float).tolist()
                    row["temperature"] = float(temperature)
                heldout_negative_predictions.append(row)
        n_ho = len(heldout_cmd_ds) + (len(heldout_neg_ds) if heldout_neg_ds is not None else 0)
        heldout_loss = (
            cmd_loss * len(heldout_cmd_ds)
            + neg_loss * (len(heldout_neg_ds) if heldout_neg_ds is not None else 0)
        ) / max(1, n_ho)
        heldout_metrics = {
            "speaker": heldout_name,
            "num_command_samples": int(len(heldout_cmd_ds)),
            "num_negative_samples": int(len(heldout_neg_ds)) if heldout_neg_ds is not None else 0,
            "accuracy": float(cmd_metrics["accuracy"]),
            "loss": float(heldout_loss),
            "command_metrics": cmd_metrics,
            "negative_metrics_raw": neg_metrics_raw,
            "selected_state_type": selected_state_type,
            "selected_epoch": selected_epoch,
            "temperature": float(temperature) if args.calibrate_temperature else None,
            "calibration": calibration_info,
        }
        print(
            f"{verbose_prefix}held-out speaker {heldout_name}: "
            f"command_acc={cmd_metrics['accuracy']:.4f} "
            f"command_macro_f1={cmd_metrics['macro_avg']['f1']:.4f} "
            f"neg_rejection={neg_metrics_raw['all']['rejection_recall'] if neg_metrics_raw else float('nan'):.4f} "
            f"state={selected_state_type}@{selected_epoch} "
            f"n_cmd={len(heldout_cmd_ds)} n_neg={len(heldout_neg_ds) if heldout_neg_ds is not None else 0}"
        )
        for i, sample in enumerate(heldout_samples or []):
            row = {
                "sample": sample,
                "probabilities": cmd_probs[i].astype(float).tolist(),
                "true_idx": int(sample.label),
                "pred_idx": int(cmd_pred[i]),
                "confidence": float(cmd_probs[i].max()),
                "fold_speaker": heldout_name,
            }
            if cmd_probs_cal is not None:
                row["calibrated_probabilities"] = cmd_probs_cal[i].astype(float).tolist()
                row["temperature"] = float(temperature)
            heldout_command_predictions.append(row)

    return {
        "model": model,
        "best_state": selected_state,
        "best_epoch": selected_epoch,
        "best_val_acc": None if math.isnan(selected_val_acc) else selected_val_acc,
        "best_val_loss": None if math.isnan(selected_val_loss) else selected_val_loss,
        "best_val_score": None if math.isnan(selected_val_score) else selected_val_score,
        "selected_state_type": selected_state_type,
        "selected_epoch": selected_epoch,
        "candidate_states": candidate_meta,
        "raw_best_epoch": int(best_epoch),
        "raw_best_val_score": None if math.isnan(best_val_score) else float(best_val_score),
        "raw_best_val_acc": None if math.isnan(best_val_acc) else float(best_val_acc),
        "ema_best_epoch": int(best_ema_epoch) if best_ema_state is not None else None,
        "ema_best_val_score": (
            None if best_ema_state is None or math.isnan(best_ema_val_score) else float(best_ema_val_score)
        ),
        "soup_val_score": (
            float(soup_val_info["val_score"])
            if soup_val_info is not None and soup_val_info["val_score"] is not None
            else None
        ),
        "soup_topk_used": int(soup_topk_used),
        "temperature": float(temperature) if args.calibrate_temperature else None,
        "calibration": calibration_info,
        "class_weighting": args.class_weighting,
        "class_weights": class_weights_np.tolist() if class_weights_np is not None else None,
        "class_balanced_sampling": bool(args.class_balanced_sampling),
        "class_oversample": list(args.class_oversample),
        "class_oversample_map": bundle["class_oversample_map"],
        "train_command_samples_original": len(bundle["original_train_samples"]),
        "warm_start_used": warm_start_used,
        "history": history,
        "heldout_metrics": heldout_metrics,
        "heldout_predictions": heldout_command_predictions,
        "heldout_command_predictions": heldout_command_predictions,
        "heldout_negative_predictions": heldout_negative_predictions,
        "train_command_samples": train_ds.n_cmd,
        "train_negative_samples_per_epoch": train_ds.n_neg,
        "effective_negative_fraction": train_ds.n_neg / max(1, len(train_ds)),
    }


def negative_oof_fold_speaker(item_id: str, speakers: Sequence[str], salt: str) -> str:
    idx = _hash_int(f"{salt}:negative-oof-fold:{item_id}") % len(speakers)
    return speakers[idx]


def write_oof_predictions_csv(
    command_predictions: List[Dict[str, object]],
    negative_predictions: List[Dict[str, object]],
    labels: Sequence[str],
    path: Path,
    all_samples: Sequence[Sample],
    all_speakers: Sequence[str],
    noise_salt: str,
) -> None:
    order = {s.relative_path: i for i, s in enumerate(all_samples)}
    command_predictions_sorted = sorted(
        command_predictions, key=lambda r: order.get(r["sample"].relative_path, 10**9)
    )
    negative_predictions_sorted = sorted(
        negative_predictions, key=lambda r: (r["item"].source, r["item"].id)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "sample_index",
            "relative_path",
            "command",
            "variation",
            "speaker",
            "true_label",
            "true_idx",
            "pred_idx",
            "pred_command",
            "confidence",
            "correct",
            "fold",
            "negative_source",
            "negative_kind",
            "negative_id",
        ] + [f"prob_{i}" for i in range(len(labels))]
        writer.writerow(header)
        for r in command_predictions_sorted:
            s: Sample = r["sample"]
            probs = r["probabilities"]
            pred_idx = int(r["pred_idx"])
            true_idx = int(r["true_idx"])
            writer.writerow(
                [
                    order.get(s.relative_path, -1),
                    s.relative_path,
                    s.command,
                    s.variation,
                    s.speaker,
                    s.command,
                    true_idx,
                    pred_idx,
                    labels[pred_idx],
                    f"{float(r['confidence']):.8f}",
                    int(pred_idx == true_idx),
                    r.get("fold_speaker", ""),
                    "",
                    "",
                    "",
                ]
                + [f"{float(p):.8f}" for p in probs]
            )
        base_idx = len(all_samples)
        for j, r in enumerate(negative_predictions_sorted):
            item: NegativeItem = r["item"]
            probs = r["probabilities"]
            pred_idx = int(r["pred_idx"])
            true_idx = NO_COMMAND_INDEX
            fold_speaker = negative_oof_fold_speaker(item.id, all_speakers, noise_salt)
            writer.writerow(
                [
                    base_idx + j,
                    item.relative_path(),
                    NO_COMMAND_LABEL,
                    item.kind,
                    "negative",
                    NO_COMMAND_LABEL,
                    true_idx,
                    pred_idx,
                    labels[pred_idx],
                    f"{float(r['confidence']):.8f}",
                    int(pred_idx == true_idx),
                    fold_speaker,
                    item.source,
                    item.kind,
                    item.id,
                ]
                + [f"{float(p):.8f}" for p in probs]
            )


def aggregate_and_save_results(
    args: argparse.Namespace,
    labels: Sequence[str],
    command_labels: Sequence[str],
    all_samples: Sequence[Sample],
    all_speakers: Sequence[str],
    dataset_summary: Dict[str, object],
    negative_pool_summary: Dict[str, object],
    fold_results: List[Dict[str, object]],
    fold_command_predictions: List[Dict[str, object]],
    fold_negative_predictions_by_fold: Dict[str, List[Dict[str, object]]],
    negative_pools: NegativePools,
) -> Dict[str, object]:
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    speakers_run = [fr["speaker"] for fr in fold_results]
    # Command OOF rows: one per held-out speaker fold (as in the 19-class baseline).
    y_true_cmd = np.array([int(r["true_idx"]) for r in fold_command_predictions], dtype=np.int64)
    probs_cmd = (
        np.array([r["probabilities"] for r in fold_command_predictions], dtype=np.float64)
        if fold_command_predictions
        else np.zeros((0, len(labels)))
    )
    pred_cmd = probs_cmd.argmax(axis=1) if len(probs_cmd) else np.zeros(0, dtype=np.int64)

    # Negative OOF rows: each fixed held-out negative item appears once, using
    # the fold model assigned deterministically by hash(item_id) mod #speakers.
    neg_oof_rows = []
    for fold_speaker in all_speakers:
        if fold_speaker not in speakers_run:
            continue
        for r in fold_negative_predictions_by_fold.get(fold_speaker, []):
            item: NegativeItem = r["item"]
            assigned = negative_oof_fold_speaker(item.id, all_speakers, args.noise_split_salt)
            if assigned == fold_speaker:
                neg_oof_rows.append(r)
    # Defensive: if some item was not present (e.g. smoke capped pool), keep its
    # assigned fold's prediction if that fold ran.
    seen_ids = {r["item"].id for r in neg_oof_rows}
    for fold_speaker in all_speakers:
        if fold_speaker not in speakers_run:
            continue
        for r in fold_negative_predictions_by_fold.get(fold_speaker, []):
            item = r["item"]
            if item.id in seen_ids:
                continue
            assigned = negative_oof_fold_speaker(item.id, all_speakers, args.noise_split_salt)
            if assigned == fold_speaker or assigned not in speakers_run:
                neg_oof_rows.append(r)
                seen_ids.add(item.id)
    neg_oof_rows.sort(key=lambda r: (r["item"].source, r["item"].id))

    neg_y_true = np.full(len(neg_oof_rows), NO_COMMAND_INDEX, dtype=np.int64)
    neg_probs = (
        np.array([r["probabilities"] for r in neg_oof_rows], dtype=np.float64)
        if neg_oof_rows
        else np.zeros((0, len(labels)))
    )
    neg_pred = neg_probs.argmax(axis=1) if len(neg_probs) else np.zeros(0, dtype=np.int64)

    y_true = np.concatenate([y_true_cmd, neg_y_true])
    probs = np.concatenate([probs_cmd, neg_probs], axis=0)
    pred = probs.argmax(axis=1) if len(probs) else np.zeros(0, dtype=np.int64)
    is_cmd = y_true != NO_COMMAND_INDEX
    is_neg = ~is_cmd

    overall = compute_confusion_and_metrics(y_true, pred, labels)
    command_metrics = compute_command_metrics(y_true_cmd, pred_cmd, command_labels)
    threshold_analysis = analyze_threshold(probs, y_true)
    recommended_threshold = float(threshold_analysis["recommended_threshold"])
    negative_items_oof = [r["item"] for r in neg_oof_rows]
    neg_raw = negative_rejection_breakdown(negative_items_oof, neg_probs, neg_pred, threshold=None)
    neg_thr = negative_rejection_breakdown(
        negative_items_oof, neg_probs, neg_pred, threshold=recommended_threshold
    )

    # Thresholded command metrics using the same inference policy.
    pred_cmd_thr = pred_cmd.copy()
    conf_cmd = probs_cmd.max(axis=1) if len(probs_cmd) else np.zeros(0)
    rejected_below = (pred_cmd_thr != NO_COMMAND_INDEX) & (conf_cmd < recommended_threshold)
    pred_cmd_thr[rejected_below] = NO_COMMAND_INDEX
    command_metrics_thresholded = compute_command_metrics(y_true_cmd, pred_cmd_thr, command_labels)
    # Clarify rejection accounting for the thresholded command metrics.
    thr_info = threshold_analysis["at_recommended_threshold"]
    command_metrics_thresholded["rejected_by_class19_only_count"] = int(
        thr_info["command_rejected_by_class19"]
    )
    command_metrics_thresholded["rejected_below_threshold_count"] = int(
        thr_info["command_rejected_below_threshold"]
    )
    command_metrics_thresholded["rejected_total_count"] = int(
        thr_info["command_rejected_by_class19"]
        + thr_info["command_rejected_below_threshold"]
    )
    command_metrics_thresholded["rejected_total_fraction"] = (
        command_metrics_thresholded["rejected_total_count"] / max(1, len(y_true_cmd))
    )
    command_metrics["rejected_by_class19_only_count"] = int(
        command_metrics["rejected_by_class19_count"]
    )
    command_metrics["rejected_total_count"] = int(command_metrics["rejected_by_class19_count"])
    command_metrics["rejected_total_fraction"] = command_metrics["rejected_by_class19_fraction"]

    per_speaker = {}
    for sp in speakers_run:
        mask = np.array([r["sample"].speaker == sp for r in fold_command_predictions], dtype=bool)
        if mask.any():
            true_sp = y_true_cmd[mask]
            raw_sp = pred_cmd[mask]
            thr_sp = pred_cmd_thr[mask]
            accepted_sp = thr_sp != NO_COMMAND_INDEX
            n_sp = int(mask.sum())
            per_speaker[sp] = {
                "accuracy": float((raw_sp == true_sp).mean()),
                "thresholded_accuracy": float((thr_sp == true_sp).mean()),
                "thresholded_coverage": float(accepted_sp.mean()),
                "thresholded_accuracy_on_accepted": (
                    float((thr_sp[accepted_sp] == true_sp[accepted_sp]).mean())
                    if accepted_sp.any()
                    else None
                ),
                "num_samples": n_sp,
                "negative_fold_metrics_raw": None,
            }
    # Per-fold negative metrics across ALL fold models (each fold model scored on
    # the full fixed held-out negative pool) at raw argmax and at threshold.
    for fr in fold_results:
        fold_neg_preds = fold_negative_predictions_by_fold.get(fr["speaker"], [])
        if fold_neg_preds:
            items = [r["item"] for r in fold_neg_preds]
            fp = np.array([r["probabilities"] for r in fold_neg_preds], dtype=np.float64)
            fpred = fp.argmax(axis=1)
            raw = negative_rejection_breakdown(items, fp, fpred, threshold=None)
            thr = negative_rejection_breakdown(items, fp, fpred, threshold=recommended_threshold)
            fr["negative_metrics_raw_all_folds_pool"] = raw
            fr["negative_metrics_at_threshold_all_folds_pool"] = thr
        if fr["speaker"] in per_speaker:
            per_speaker[fr["speaker"]]["negative_fold_metrics_raw"] = fr.get(
                "negative_metrics_raw_all_folds_pool"
            )
            per_speaker[fr["speaker"]]["negative_fold_metrics_at_threshold"] = fr.get(
                "negative_metrics_at_threshold_all_folds_pool"
            )

    # Confusion matrices
    cm20 = np.array(overall["confusion_matrix"], dtype=np.int64)
    labels_map = {str(i): name for i, name in enumerate(labels)}
    save_confusion_matrix(
        cm20,
        labels,
        results_dir / "confusion_matrix.csv",
        results_dir / "confusion_matrix.png",
        title="20-class LOSO Confusion Matrix (rows=true, cols=predicted)",
    )
    cm_cmd = np.array(command_metrics["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(
        cm_cmd,
        command_labels,
        results_dir / "confusion_matrix_commands.csv",
        results_dir / "confusion_matrix_commands.png",
        title="19-command-only LOSO Confusion Matrix (rows=true, cols=predicted command; class-19 predictions omitted)",
    )
    write_oof_predictions_csv(
        fold_command_predictions,
        neg_oof_rows,
        labels,
        results_dir / "out_of_fold_predictions.csv",
        all_samples,
        all_speakers,
        args.noise_split_salt,
    )

    # Baseline comparison (preserved 19-class artifacts in results/).
    baseline_per_command = {}
    baseline_path = Path("results/metrics.json")
    if baseline_path.is_file():
        try:
            with open(baseline_path, encoding="utf-8") as f:
                bm = json.load(f)
            baseline_per_command = bm.get("per_command", {})
        except Exception:
            baseline_per_command = {}
    baseline_comparison = {
        "baseline_19_class": {
            "source": "results/metrics.json (preserved 19-class LOSO baseline)",
            "overall_accuracy": 0.4827586206896552,
            "macro_f1": 0.4806435580288561,
            "recommended_threshold": 0.59,
            "num_command_samples": 1450,
        },
        "new_20_class_command_only": {
            "accuracy": command_metrics["accuracy"],
            "closed_set_accuracy": command_metrics["closed_set_accuracy"],
            "macro_f1": command_metrics["macro_avg"]["f1"],
            "thresholded_accuracy": command_metrics_thresholded["accuracy"],
            "thresholded_macro_f1": command_metrics_thresholded["macro_avg"]["f1"],
            "rejected_by_class19_fraction": command_metrics["rejected_by_class19_fraction"],
        },
        "delta_command_only_accuracy_vs_baseline": command_metrics["accuracy"]
        - 0.4827586206896552,
        "delta_command_only_macro_f1_vs_baseline": command_metrics["macro_avg"]["f1"]
        - 0.4806435580288561,
        "note": (
            "20-class overall accuracy includes held-out negatives and is therefore not directly "
            "comparable to the 19-class baseline; compare command-only metrics and negative rejection/FAR."
        ),
    }

    calibration_summary = None
    if any(
        "calibrated_probabilities" in r
        for r in list(fold_command_predictions)
        + [row for rows in fold_negative_predictions_by_fold.values() for row in rows]
    ):
        probs_cmd_cal = (
            np.array([r.get("calibrated_probabilities", r["probabilities"]) for r in fold_command_predictions], dtype=np.float64)
            if fold_command_predictions
            else np.zeros((0, len(labels)))
        )
        probs_neg_cal = (
            np.array([r.get("calibrated_probabilities", r["probabilities"]) for r in neg_oof_rows], dtype=np.float64)
            if neg_oof_rows
            else np.zeros((0, len(labels)))
        )
        probs_cal = np.concatenate([probs_cmd_cal, probs_neg_cal], axis=0)
        pred_cmd_cal = probs_cmd_cal.argmax(axis=1) if len(probs_cmd_cal) else np.zeros(0, dtype=np.int64)
        thr_cal = analyze_threshold(probs_cal, y_true)
        rec_thr_cal = float(thr_cal["recommended_threshold"])
        conf_cmd_cal = probs_cmd_cal.max(axis=1) if len(probs_cmd_cal) else np.zeros(0)
        pred_cmd_cal_thr = pred_cmd_cal.copy()
        if len(pred_cmd_cal_thr):
            pred_cmd_cal_thr[
                (pred_cmd_cal_thr != NO_COMMAND_INDEX) & (conf_cmd_cal < rec_thr_cal)
            ] = NO_COMMAND_INDEX
        calibration_summary = {
            "fit_source": "speaker-disjoint inner validation commands + fixed validation noise pool only",
            "note": "Temperature scaling is monotonic: raw argmax accuracy/macro-F1 and raw negative rejection are unchanged; calibrated threshold behavior is reported separately.",
            "per_fold": {
                fr["speaker"]: fr.get("calibration") for fr in fold_results if fr.get("calibration") is not None
            },
            "calibrated_threshold_analysis": thr_cal,
            "calibrated_recommended_threshold": rec_thr_cal,
            "calibrated_command_only_metrics_at_threshold": compute_command_metrics(
                y_true_cmd, pred_cmd_cal_thr, command_labels
            ),
            "calibrated_negative_metrics_at_threshold": negative_rejection_breakdown(
                negative_items_oof,
                probs_neg_cal,
                probs_neg_cal.argmax(axis=1) if len(probs_neg_cal) else np.zeros(0, dtype=np.int64),
                threshold=rec_thr_cal,
            ),
        }

    rare_class_warnings = []
    for i, name in enumerate(command_labels):
        pc = command_metrics["per_command"][name]
        if pc["support"] < 50 or name == "11_Stop movement":
            b_rec = baseline_per_command.get(name, {}).get("recall")
            warning = {
                "command": name,
                "index": i,
                "support": pc["support"],
                "recall": pc["recall"],
                "precision": pc["precision"],
                "f1": pc["f1"],
                "baseline_recall": b_rec,
                "recall_delta_vs_baseline": (pc["recall"] - b_rec) if b_rec is not None else None,
                "thresholded_recall": command_metrics_thresholded["per_command"][name]["recall"],
            }
            if pt := command_metrics_thresholded["per_command"][name]:
                warning["thresholded_recall"] = pt["recall"]
            rare_class_warnings.append(warning)

    # Per-fold negative metrics at threshold already attached to fold_results.
    for fr in fold_results:
        hist_json = {
            "speaker": fr["speaker"],
            "best_epoch": fr.get("best_epoch"),
            "best_val_acc": fr.get("best_val_acc"),
            "best_val_score": fr.get("best_val_score"),
            "best_val_loss": fr.get("best_val_loss"),
            "selected_state_type": fr.get("selected_state_type"),
            "selected_epoch": fr.get("selected_epoch"),
            "candidate_states": fr.get("candidate_states"),
            "temperature": fr.get("temperature"),
            "calibration": fr.get("calibration"),
            "history": fr.get("history", []),
            "heldout_metrics": fr.get("heldout_metrics"),
            "negative_metrics_raw_all_folds_pool": fr.get("negative_metrics_raw_all_folds_pool"),
            "negative_metrics_at_threshold_all_folds_pool": fr.get(
                "negative_metrics_at_threshold_all_folds_pool"
            ),
        }
        fold_dir = results_dir / "folds"
        fold_dir.mkdir(parents=True, exist_ok=True)
        with open(fold_dir / f"fold_{fr['speaker']}.json", "w", encoding="utf-8") as fh:
            json.dump(hist_json, fh, indent=2)

    metrics = {
        "task": "German 19-command + no-command (20-class) keyword spotting",
        "evaluation": (
            "leave-one-speaker-out (LOSO)"
            if len(fold_results) == len(all_speakers)
            else "selected speaker folds"
        ),
        "class_semantics": {
            "num_classes": NUM_CLASSES,
            "commands": "indices 0..18: existing 19 German command labels (unchanged order)",
            "no_command": "index 19: 20_No_Command = silence / background noise / no-command",
            "oov_speech_policy": (
                "No separate out-of-vocabulary speech corpus is available and the model was NOT "
                "trained on OOV speech. Unknown speech rejection relies on the confidence threshold; "
                "class 19 was trained on real background noise and synthetic low-level noise."
            ),
        },
        "speakers_included": speakers_run,
        "num_samples_evaluated": int(len(y_true)),
        "num_command_samples_evaluated": int(len(y_true_cmd)),
        "num_negative_samples_evaluated": int(len(neg_y_true)),
        "overall_accuracy": float(overall["accuracy"]),
        "loso_accuracy": float(overall["accuracy"]),
        "macro_avg": overall["macro_avg"],
        "weighted_avg": overall["weighted_avg"],
        "per_class": overall["per_class"],
        "per_command": command_metrics["per_command"],
        "command_only_metrics": command_metrics,
        "command_only_metrics_at_threshold": command_metrics_thresholded,
        "negative_metrics_raw_argmax": neg_raw,
        "negative_metrics_at_threshold": neg_thr,
        "negative_breakdown_note": (
            "real_bg = held-out windows from the single real background recording at fixed deterministic "
            "attenuation; synthetic_white/pink = low-level Gaussian synthetic noise. Breakdown is by source and kind."
        ),
        "per_speaker": per_speaker,
        "labels": labels_map,
        "confusion_matrix": cm20.tolist(),
        "confusion_matrix_commands": cm_cmd.tolist(),
        "confusion_matrix_csv": str(results_dir / "confusion_matrix.csv"),
        "confusion_matrix_png": str(results_dir / "confusion_matrix.png"),
        "confusion_matrix_commands_csv": str(results_dir / "confusion_matrix_commands.csv"),
        "confusion_matrix_commands_png": str(results_dir / "confusion_matrix_commands.png"),
        "out_of_fold_predictions_csv": str(results_dir / "out_of_fold_predictions.csv"),
        "recommended_threshold": recommended_threshold,
        "threshold_analysis": threshold_analysis,
        "calibration": calibration_summary,
        "baseline_comparison": baseline_comparison,
        "rare_class_warnings": rare_class_warnings,
        "folds": fold_results,
        "dataset": dataset_summary,
        "negative_pool": negative_pool_summary,
        "negative_oof_fold_assignment_rule": (
            "Each fixed held-out negative item is assigned to exactly one OOF fold via "
            "SHA-256('<noise_split_salt>:negative-oof-fold:<item_id>')[:8] mod num_speakers; "
            "per-fold negative metrics are additionally reported for every fold model over the full held-out pool."
        ),
        "config": {
            "tau": args.tau,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "device": args.device,
            "optimizer": args.optimizer,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "label_smoothing": args.label_smoothing,
            "warmup_epochs": args.warmup_epochs,
            "seed": args.seed,
            "val_fraction": args.val_fraction,
            "val_split_salt": args.val_split_salt,
            "negative_fraction": args.negative_fraction,
            "negative_real_fraction": args.negative_real_fraction,
            "noise_split_salt": args.noise_split_salt,
            "noise_train_frac": args.noise_train_frac,
            "noise_val_frac": args.noise_val_frac,
            "synthetic_types": args.synthetic_types,
            "synthetic_rms_levels_db": args.synthetic_rms_levels_db,
            "real_noise_gain_min_db": args.real_noise_gain_min_db,
            "real_noise_gain_max_db": args.real_noise_gain_max_db,
            "bg_aug_prob": args.bg_aug_prob,
            "bg_aug_snr_min_db": args.bg_aug_snr_min_db,
            "bg_aug_snr_max_db": args.bg_aug_snr_max_db,
            "bg_aug_real_prob": args.bg_aug_real_prob,
            "time_shift": args.time_shift,
            "gain_min": args.gain_min,
            "gain_max": args.gain_max,
            "speed_min": args.speed_min,
            "speed_max": args.speed_max,
            "specaug_prob": args.specaug_prob,
            "freq_mask_param": args.freq_mask_param,
            "time_mask_param": args.time_mask_param,
            "freq_mask_num": args.freq_mask_num,
            "time_mask_num": args.time_mask_num,
            "specaug_fill": args.specaug_fill,
            "no_augment": args.no_augment,
            "no_specaugment": args.no_specaugment,
            "bf16": args.bf16,
            "tau_choices": [1.0, 1.5, 2.0, 3.0, 6.0, 8.0],
            "warm_start": args.warm_start,
            "warm_start_dir": args.warm_start_dir,
            "warm_start_used": any(fr.get("warm_start_used") for fr in fold_results),
            "warm_start_lr": args.warm_start_lr,
            "warm_start_lr_scale": args.warm_start_lr_scale,
            "val_mode": args.val_mode,
            "val_speakers_arg": args.val_speakers,
            "pitch_prob": args.pitch_prob,
            "pitch_semitones_min": args.pitch_semitones_min,
            "pitch_semitones_max": args.pitch_semitones_max,
            "vtlp_prob": args.vtlp_prob,
            "vtlp_alpha_min": args.vtlp_alpha_min,
            "vtlp_alpha_max": args.vtlp_alpha_max,
            "rir_prob": args.rir_prob,
            "rir_dir": args.rir_dir,
            "rir_real_prob": args.rir_real_prob,
            "rir_rt60_min": args.rir_rt60_min,
            "rir_rt60_max": args.rir_rt60_max,
            "rir_wet_min": args.rir_wet_min,
            "rir_wet_max": args.rir_wet_max,
            "eq_prob": args.eq_prob,
            "eq_tilt_min": args.eq_tilt_min,
            "eq_tilt_max": args.eq_tilt_max,
            "eq_highpass_min_hz": args.eq_highpass_min_hz,
            "eq_highpass_max_hz": args.eq_highpass_max_hz,
            "eq_lowpass_min_hz": args.eq_lowpass_min_hz,
            "eq_lowpass_max_hz": args.eq_lowpass_max_hz,
            "mixup_alpha": args.mixup_alpha,
            "mixup_prob": args.mixup_prob,
            "clean_prob": args.clean_prob,
            "class_weighting": args.class_weighting,
            "effective_number_beta": args.effective_number_beta,
            "focal_gamma": args.focal_gamma,
            "class_balanced_sampling": bool(args.class_balanced_sampling),
            "class_oversample": list(args.class_oversample),
            "class_oversample_map": (
                {str(k): int(v) for k, v in (fold_results[0].get("class_oversample_map") or {}).items()}
                if fold_results
                else {}
            ),
            "ema_decay": args.ema_decay,
            "ema_start_epoch": args.ema_start_epoch,
            "topk_avg": args.topk_avg,
            "model_select": args.model_select,
            "aug_curriculum_epochs": args.aug_curriculum_epochs,
            "aug_curriculum_start": args.aug_curriculum_start,
            "calibrate_temperature": bool(args.calibrate_temperature),
            "preload_waveforms": bool(args.preload_waveforms),
            "smoke_test": args.smoke_test,
        },
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(results_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_map, f, indent=2, ensure_ascii=False)
    return metrics


def execute_loso_fold(
    args: argparse.Namespace,
    labels: Sequence[str],
    command_labels: Sequence[str],
    samples: Sequence[Sample],
    speakers: Sequence[str],
    heldout_speaker: str,
    negative_pools: NegativePools,
):
    """Train/evaluate one LOSO fold and save its checkpoint (reused by parallel runner)."""
    speaker_fold_idx = speakers.index(heldout_speaker)
    fold_seed = args.seed + speaker_fold_idx * 1009
    set_seed(fold_seed)
    heldout_pool = [s for s in samples if s.speaker == heldout_speaker]
    train_pool = [s for s in samples if s.speaker != heldout_speaker]
    explicit_val = (
        [s.strip() for s in args.val_speakers.split(",") if s.strip()]
        if args.val_speakers and args.val_mode == "speaker"
        else None
    )
    train_samples, val_samples, val_speaker_names = split_validation_samples(
        train_pool,
        args.val_fraction,
        mode=args.val_mode,
        salt=args.val_split_salt,
        explicit_speakers=explicit_val,
    )
    if args.max_samples_per_class:
        train_samples = limit_samples_per_class(train_samples, args.max_samples_per_class)
        val_samples = limit_samples_per_class(val_samples, args.max_samples_per_class)
        heldout_pool = limit_samples_per_class(heldout_pool, args.max_samples_per_class)

    trained_speakers = sorted({s.speaker for s in train_samples})
    print(
        f"\n=== Fold {speakers.index(heldout_speaker)+1}/{len(speakers)}: held-out speaker {heldout_speaker} ===\n"
        f"train={len(train_samples)} commands ({len(trained_speakers)} speakers), "
        f"val={len(val_samples)} commands (val speakers={val_speaker_names}, mode={args.val_mode}), "
        f"heldout={len(heldout_pool)} commands + "
        f"{len(negative_pools.eval)} negative eval items",
        flush=True,
    )
    fold_args = copy.copy(args)
    if args.warm_start_dir:
        fold_warm_start = Path(args.warm_start_dir) / f"fold_{heldout_speaker}.pt"
        if not fold_warm_start.is_file():
            raise FileNotFoundError(
                f"Per-fold warm-start checkpoint not found: {fold_warm_start}"
            )
        fold_args.warm_start = str(fold_warm_start)
    result = train_single_model(
        fold_args,
        labels,
        command_labels,
        train_samples,
        val_samples,
        heldout_pool,
        heldout_speaker,
        trained_speakers,
        negative_pools=negative_pools,
        seed=fold_seed,
        verbose_prefix=f"[{heldout_speaker}] ",
    )
    checkpoint_dir = Path(fold_args.checkpoint_dir)
    ckpt_path = checkpoint_dir / f"fold_{heldout_speaker}.pt"
    save_checkpoint(
        ckpt_path,
        result["model"],
        result["best_state"],
        fold_args,
        labels,
        heldout_speaker=heldout_speaker,
        trained_speakers=trained_speakers,
        best_epoch=result["best_epoch"],
        best_val_acc=result["best_val_acc"],
        best_val_loss=result["best_val_loss"],
        seed=fold_seed,
        best_val_score=result["best_val_score"],
        warm_start_used=result["warm_start_used"],
        state_type=result.get("selected_state_type", "raw"),
        candidate_states=result.get("candidate_states"),
        calibration=result.get("calibration"),
    )
    heldout_metrics = result["heldout_metrics"] or {}
    fold_entry = {
        "speaker": heldout_speaker,
        "checkpoint": str(ckpt_path),
        "best_epoch": result["best_epoch"],
        "best_val_acc": result["best_val_acc"],
        "best_val_loss": result["best_val_loss"],
        "best_val_score": result["best_val_score"],
        "selected_state_type": result.get("selected_state_type", "raw"),
        "selected_epoch": result.get("selected_epoch", result["best_epoch"]),
        "candidate_states": result.get("candidate_states"),
        "raw_best_epoch": result.get("raw_best_epoch"),
        "raw_best_val_score": result.get("raw_best_val_score"),
        "ema_best_epoch": result.get("ema_best_epoch"),
        "ema_best_val_score": result.get("ema_best_val_score"),
        "soup_val_score": result.get("soup_val_score"),
        "temperature": result.get("temperature"),
        "calibration": result.get("calibration"),
        "class_weighting": result.get("class_weighting"),
        "class_weights": result.get("class_weights"),
        "class_balanced_sampling": result.get("class_balanced_sampling"),
        "class_oversample": result.get("class_oversample"),
        "class_oversample_map": result.get("class_oversample_map"),
        "train_command_samples_original": result.get("train_command_samples_original"),
        "warm_start_used": result["warm_start_used"],
        "heldout_metrics": heldout_metrics,
        "heldout_accuracy": heldout_metrics.get("accuracy"),
        "heldout_loss": heldout_metrics.get("loss"),
        "heldout_command_metrics": heldout_metrics.get("command_metrics"),
        "heldout_negative_metrics_raw": heldout_metrics.get("negative_metrics_raw"),
        "num_heldout": heldout_metrics.get("num_command_samples"),
        "num_heldout_command": heldout_metrics.get("num_command_samples"),
        "num_heldout_negative": heldout_metrics.get("num_negative_samples"),
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "val_mode": args.val_mode,
        "val_speakers": val_speaker_names,
        "train_command_samples": result["train_command_samples"],
        "train_negative_samples_per_epoch": result["train_negative_samples_per_epoch"],
        "effective_negative_fraction": result["effective_negative_fraction"],
        "trained_speakers": trained_speakers,
        "history": result["history"],
    }
    return (
        fold_entry,
        result["heldout_command_predictions"],
        result["heldout_negative_predictions"],
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-dir", default="data/Snippets_3s_16k")
    p.add_argument("--manifest", default="data/snippets_3s_16k_manifest.csv")
    p.add_argument("--tau", type=float, default=1.0, choices=[1.0, 1.5, 2.0, 3.0, 6.0, 8.0])
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--warmup-epochs", type=float, default=2.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument(
        "--val-mode",
        choices=["speaker", "sample"],
        default="speaker",
        help=(
            "speaker: deterministic speaker-disjoint validation (default, recommended); "
            "sample: legacy sample-level hash split (same speakers leak across train/val)"
        ),
    )
    p.add_argument(
        "--val-speakers",
        default=None,
        help="Optional comma-separated explicit validation speaker IDs (only with --val-mode speaker)",
    )
    p.add_argument("--val-split-salt", default="kws19-val-v1")
    p.add_argument("--speaker", default=None, help="Train/evaluate a single held-out speaker fold")
    p.add_argument("--folds", default=None, help="Comma-separated speaker names or indices")
    p.add_argument("--train-all", action="store_true", help="Train one final model on all speakers")
    p.add_argument("--smoke-test", action="store_true", help="Fast CPU smoke run (small subset, 2 epochs)")
    p.add_argument("--results-dir", default="results20")
    p.add_argument("--checkpoint-dir", default="checkpoints20")
    p.add_argument("--max-samples-per-class", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bf16", action="store_true", help="Use CPU bfloat16 autocast for faster training")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-specaugment", action="store_true")
    p.add_argument("--time-shift", type=float, default=0.15)
    p.add_argument("--gain-min", type=float, default=0.85)
    p.add_argument("--gain-max", type=float, default=1.15)
    p.add_argument("--speed-min", type=float, default=0.95)
    p.add_argument("--speed-max", type=float, default=1.05)
    p.add_argument("--specaug-prob", type=float, default=0.25)
    p.add_argument("--freq-mask-param", type=int, default=2)
    p.add_argument("--time-mask-param", type=int, default=10)
    p.add_argument("--freq-mask-num", type=int, default=1)
    p.add_argument("--time-mask-num", type=int, default=1)
    p.add_argument("--specaug-fill", type=float, default=None)
    # Extended waveform/feature augmentations (disabled by default).
    p.add_argument("--pitch-prob", type=float, default=1.0)
    p.add_argument("--pitch-semitones-min", type=float, default=0.0)
    p.add_argument("--pitch-semitones-max", type=float, default=0.0)
    p.add_argument("--vtlp-prob", type=float, default=0.0)
    p.add_argument("--vtlp-alpha-min", type=float, default=0.9)
    p.add_argument("--vtlp-alpha-max", type=float, default=1.1)
    p.add_argument("--rir-prob", type=float, default=0.0)
    p.add_argument("--rir-dir", default=None, help="Optional directory of real RIR audio files")
    p.add_argument("--rir-real-prob", type=float, default=0.75)
    p.add_argument("--rir-rt60-min", type=float, default=0.1)
    p.add_argument("--rir-rt60-max", type=float, default=0.8)
    p.add_argument("--rir-wet-min", type=float, default=0.15)
    p.add_argument("--rir-wet-max", type=float, default=0.5)
    p.add_argument("--eq-prob", type=float, default=0.0)
    p.add_argument("--eq-tilt-min", type=float, default=-2.0)
    p.add_argument("--eq-tilt-max", type=float, default=2.0)
    p.add_argument("--eq-highpass-min-hz", type=float, default=50.0)
    p.add_argument("--eq-highpass-max-hz", type=float, default=300.0)
    p.add_argument("--eq-lowpass-min-hz", type=float, default=3200.0)
    p.add_argument("--eq-lowpass-max-hz", type=float, default=7800.0)
    p.add_argument("--mixup-alpha", type=float, default=0.0, help="Beta alpha for feature mixup; 0 disables")
    p.add_argument("--mixup-prob", type=float, default=1.0)
    # Legacy optional --noise-dir augmentation (kept configurable).
    p.add_argument("--noise-dir", default=None)
    p.add_argument("--noise-prob", type=float, default=0.5)
    p.add_argument("--noise-amp", type=float, default=0.10)
    # 20-class negative data options
    p.add_argument("--noise-cache", default=DEFAULT_CACHE_DIR)
    p.add_argument("--bg-source", default=DEFAULT_SOURCE)
    p.add_argument("--negative-fraction", type=float, default=0.05)
    p.add_argument("--negative-real-fraction", type=float, default=0.55)
    p.add_argument("--noise-split-salt", default=DEFAULT_SPLIT_SALT)
    p.add_argument("--noise-train-frac", type=float, default=0.70)
    p.add_argument("--noise-val-frac", type=float, default=0.10)
    p.add_argument("--synthetic-types", default="white,pink")
    p.add_argument(
        "--synthetic-rms-levels-db",
        default=",".join(str(v) for v in DEFAULT_SYNTHETIC_RMS_LEVELS_DB),
    )
    p.add_argument("--real-noise-gain-min-db", type=float, default=-30.0)
    p.add_argument("--real-noise-gain-max-db", type=float, default=0.0)
    p.add_argument("--bg-aug-prob", type=float, default=0.25)
    p.add_argument("--bg-aug-snr-min-db", type=float, default=5.0)
    p.add_argument("--bg-aug-snr-max-db", type=float, default=20.0)
    p.add_argument("--bg-aug-real-prob", type=float, default=0.75)
    # Optional warm-start from a 19-class checkpoint
    p.add_argument("--warm-start", default=None, help="Existing 19-class checkpoint (expand to 20) or 20-class checkpoint (continue training)")
    p.add_argument(
        "--warm-start-dir",
        default=None,
        help="Directory containing per-fold checkpoints fold_<heldout_speaker>.pt for LOSO warm-start continuation",
    )
    p.add_argument("--warm-start-lr", type=float, default=None)
    p.add_argument("--warm-start-lr-scale", type=float, default=0.25)
    p.add_argument("--final-checkpoint-name", default="final_all.pt")
    # Step-1 single-model training options (all defaults preserve v2 behavior).
    p.add_argument(
        "--class-weighting",
        choices=["none", "inverse", "effective"],
        default="none",
        help="Command-class CE weighting: none (v2), inverse frequency, or effective-number balanced",
    )
    p.add_argument("--effective-number-beta", type=float, default=0.999)
    p.add_argument("--focal-gamma", type=float, default=0.0, help="Focal-loss gamma (0 = standard CE)")
    p.add_argument(
        "--class-balanced-sampling",
        action="store_true",
        help="Use weighted sampling with replacement to equalize command-class counts per epoch",
    )
    p.add_argument(
        "--class-oversample",
        action="append",
        default=[],
        metavar="LABEL_OR_INDEX=FACTOR",
        help=(
            "Repeat selected training command class(es) per epoch, e.g. "
            "--class-oversample '11_Stop movement=4'. Repeatable; default off."
        ),
    )
    p.add_argument("--ema-decay", type=float, default=0.0, help="EMA decay (0 disables EMA)")
    p.add_argument("--ema-start-epoch", type=int, default=1)
    p.add_argument(
        "--topk-avg",
        type=int,
        default=0,
        help="Average the top-k raw checkpoints by inner-val score (0/1 disables model soup)",
    )
    p.add_argument(
        "--model-select",
        choices=["raw", "ema", "soup", "best"],
        default="raw",
        help="Which inner-validation-selected state to evaluate/save (default raw = v2 behavior)",
    )
    p.add_argument(
        "--clean-prob",
        type=float,
        default=0.0,
        help="Fraction of command training clips kept un-augmented",
    )
    p.add_argument(
        "--aug-curriculum-epochs",
        type=float,
        default=0.0,
        help="Linear augmentation ramp from --aug-curriculum-start to 1.0 over this many epochs (0 disables)",
    )
    p.add_argument("--aug-curriculum-start", type=float, default=0.2)
    p.add_argument(
        "--calibrate-temperature",
        action="store_true",
        help="Fit temperature scaling on speaker-disjoint inner validation (never held-out data)",
    )
    p.add_argument(
        "--preload-waveforms",
        action="store_true",
        help="Cache decoded training waveforms in memory (I/O optimisation; no recipe change)",
    )
    p.add_argument(
        "--fold-parallel",
        type=int,
        default=1,
        help="Run LOSO folds in parallel worker subprocesses (default 1 = serial)",
    )
    p.add_argument("--fold-worker-threads", type=int, default=1)
    p.add_argument("--fold-worker-num-workers", type=int, default=1)
    p.add_argument("--fold-worker-output", default=None, help=argparse.SUPPRESS)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.smoke_test:
        args.epochs = 2
        args.batch_size = 16
        args.num_workers = 0
        args.max_samples_per_class = args.max_samples_per_class or 4
        args.val_fraction = 0.25
        args.tau = 1.0
        args.results_dir = args.results_dir if args.results_dir != "results20" else "results20/smoke"
        args.checkpoint_dir = (
            args.checkpoint_dir if args.checkpoint_dir != "checkpoints20" else "checkpoints20/smoke"
        )
        if not (args.speaker or args.folds):
            args.speaker = "a10og"

    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)

    print("Loading and validating command dataset...")
    command_labels, samples = discover_samples(args.data_dir)
    dataset_summary = validate_dataset(args.data_dir, command_labels, samples, args.manifest)
    speakers = sorted({s.speaker for s in samples})
    labels = list(command_labels) + [NO_COMMAND_LABEL]
    if len(labels) != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} classes, got {len(labels)}")
    print(
        f"Dataset OK: {len(samples)} files, {len(command_labels)} command classes, "
        f"{len(speakers)} speakers: {speakers}"
    )
    print("Labels (19 sorted command folders -> 0..18, plus class 19):")
    for i, name in enumerate(labels):
        print(f"  {i:2d}: {name}")

    results_dir = Path(args.results_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "dataset_validation.json", "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)

    # Prepare fixed negative pools ONCE (deterministic across all LOSO folds).
    print("Preparing/loading cached background-noise windows...")
    meta = prepare_background_cache(args.noise_cache, args.bg_source)
    full_pools = build_negative_pools(
        cache_dir=args.noise_cache,
        salt=args.noise_split_salt,
        split_fractions=(args.noise_train_frac, args.noise_val_frac, 1.0 - args.noise_train_frac - args.noise_val_frac),
        real_mix_fraction=args.negative_real_fraction,
        synthetic_types=[s.strip() for s in args.synthetic_types.split(",") if s.strip()],
        synthetic_rms_levels_db=[float(v) for v in args.synthetic_rms_levels_db.split(",") if v.strip()],
        seed=args.seed,
        gain_min_db=args.real_noise_gain_min_db,
        gain_max_db=args.real_noise_gain_max_db,
    )
    negative_pool_summary = full_pools.summary()
    if args.smoke_test:
        negative_pool_summary["smoke_test_runtime_pool_capped"] = True
        negative_pool_summary["smoke_test_runtime_note"] = (
            "Full pools were built and validated; only small deterministic subsets are used at runtime in --smoke-test."
        )
    with open(results_dir / "negative_pool.json", "w", encoding="utf-8") as f:
        json.dump(negative_pool_summary, f, indent=2)
    # Save per-window split CSV for reproducibility/audit.
    try:
        from negative_data import _write_split_csv

        _write_split_csv(meta, full_pools, results_dir / "negative_split.csv")
    except Exception as exc:
        print(f"[warn] could not write negative_split.csv: {exc}")
    print(
        "Negative pools: "
        + ", ".join(
            f"{k}={negative_pool_summary['pools'][k]['total']} "
            f"(real={negative_pool_summary['pools'][k]['real_bg']}, "
            f"synth={negative_pool_summary['pools'][k]['synthetic']})"
            for k in ("train", "val", "eval")
        )
        + f"; disjoint={negative_pool_summary['disjoint_real_pools_verified']}"
    )
    negative_pools = limit_pools_for_smoke(full_pools, per_split=8) if args.smoke_test else full_pools

    if args.fold_worker_output:
        folds = parse_folds(args, speakers)
        if len(folds) != 1:
            raise ValueError(f"--fold-worker-output requires exactly one fold, got {folds}")
        fold_entry, cmd_preds, neg_preds = execute_loso_fold(
            args, labels, command_labels, samples, speakers, folds[0], negative_pools
        )
        with open(args.fold_worker_output, "wb") as fh:
            pickle.dump((fold_entry, cmd_preds, neg_preds), fh)
        return 0

    if args.train_all:
        set_seed(args.seed)
        explicit_val = (
            [s.strip() for s in args.val_speakers.split(",") if s.strip()]
            if args.val_speakers and args.val_mode == "speaker"
            else None
        )
        if args.val_mode == "speaker" and not explicit_val and len(speakers) < 2:
            raise ValueError("Speaker-grouped validation needs at least two speakers in the training pool.")
        train_samples, val_samples, val_speaker_names = split_validation_samples(
            samples,
            args.val_fraction,
            mode=args.val_mode,
            salt=args.val_split_salt,
            explicit_speakers=explicit_val,
        )
        if args.max_samples_per_class:
            train_samples = limit_samples_per_class(train_samples, args.max_samples_per_class)
            val_samples = limit_samples_per_class(val_samples, args.max_samples_per_class)
        print(
            f"Training final all-speaker model: train={len(train_samples)}, val={len(val_samples)} "
            f"(val speakers={val_speaker_names}, mode={args.val_mode}), "
            f"neg_fraction={args.negative_fraction}, tau={args.tau}, epochs={args.epochs}, device={args.device}"
        )
        seed = args.seed + 901
        result = train_single_model(
            args,
            labels,
            command_labels,
            train_samples,
            val_samples,
            heldout_samples=None,
            heldout_name=None,
            trained_speakers=speakers,
            negative_pools=negative_pools,
            seed=seed,
            verbose_prefix="[final] ",
        )
        ckpt_path = checkpoint_dir / args.final_checkpoint_name
        save_checkpoint(
            ckpt_path,
            result["model"],
            result["best_state"],
            args,
            labels,
            heldout_speaker=None,
            trained_speakers=speakers,
            best_epoch=result["best_epoch"],
            best_val_acc=result["best_val_acc"],
            best_val_loss=result["best_val_loss"],
            seed=seed,
            best_val_score=result["best_val_score"],
            warm_start_used=result["warm_start_used"],
            state_type=result.get("selected_state_type", "raw"),
            candidate_states=result.get("candidate_states"),
            calibration=result.get("calibration"),
        )
        summary = {
            "checkpoint": str(ckpt_path),
            "best_epoch": result["best_epoch"],
            "best_val_acc": result["best_val_acc"],
            "best_val_loss": result["best_val_loss"],
            "best_val_score": result["best_val_score"],
            "warm_start_used": result["warm_start_used"],
            "trained_speakers": speakers,
            "num_train": len(train_samples),
            "num_train_effective": result["train_command_samples"],
            "num_val": len(val_samples),
            "val_mode": args.val_mode,
            "val_speakers": val_speaker_names,
            "train_command_samples": result["train_command_samples"],
            "class_oversample": result.get("class_oversample"),
            "class_oversample_map": result.get("class_oversample_map"),
            "train_negative_samples_per_epoch": result["train_negative_samples_per_epoch"],
            "effective_negative_fraction": result["effective_negative_fraction"],
            "history": result["history"],
            "labels": {str(i): n for i, n in enumerate(labels)},
            "negative_pool": negative_pool_summary,
        }
        with open(results_dir / "final_train_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved final checkpoint: {ckpt_path}")
        return 0

    # LOSO / selected folds
    folds = parse_folds(args, speakers)
    print(f"Fold(s) to run: {folds}", flush=True)
    fold_results = []
    fold_command_predictions: List[Dict[str, object]] = []
    fold_negative_predictions_by_fold: Dict[str, List[Dict[str, object]]] = {}
    if args.fold_parallel and args.fold_parallel > 1 and len(folds) > 1:
        tmp_root = tempfile.mkdtemp(
            prefix="kws_loso_parallel_",
            dir="/tmp/opencode" if Path("/tmp/opencode").is_dir() else None,
        )
        print(
            f"Running {len(folds)} fold(s) with --fold-parallel {args.fold_parallel} "
            f"(worker threads={args.fold_worker_threads}, workers={args.fold_worker_num_workers})",
            flush=True,
        )
        base_argv = list(sys.argv[1:]) if argv is None else list(argv)
        # Remove any conflicting selection/results flags from base argv; they are overridden below.
        def run_one(spk: str):
            out_pkl = Path(tmp_root) / f"fold_{spk}.pkl"
            fold_results_dir = Path(tmp_root) / f"results_{spk}"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                *base_argv,
                "--folds", "",
                "--speaker", spk,
                "--fold-parallel", "1",
                "--results-dir", str(fold_results_dir),
                "--threads", str(args.fold_worker_threads),
                "--num-workers", str(args.fold_worker_num_workers),
                "--fold-worker-output", str(out_pkl),
            ]
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"Parallel fold {spk} failed with exit code {proc.returncode}")
            with open(out_pkl, "rb") as fh:
                return pickle.load(fh)

        outputs: Dict[str, Tuple[Dict[str, object], list, list]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.fold_parallel)) as ex:
            futures = {ex.submit(run_one, spk): spk for spk in folds}
            for fut in concurrent.futures.as_completed(futures):
                spk = futures[fut]
                outputs[spk] = fut.result()
        for spk in folds:
            fold_entry, cmd_preds, neg_preds = outputs[spk]
            fold_results.append(fold_entry)
            fold_command_predictions.extend(cmd_preds)
            fold_negative_predictions_by_fold[spk] = neg_preds
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        for heldout_speaker in folds:
            fold_entry, cmd_preds, neg_preds = execute_loso_fold(
                args, labels, command_labels, samples, speakers, heldout_speaker, negative_pools
            )
            fold_results.append(fold_entry)
            fold_command_predictions.extend(cmd_preds)
            fold_negative_predictions_by_fold[heldout_speaker] = neg_preds

    metrics = aggregate_and_save_results(
        args,
        labels,
        command_labels,
        samples,
        speakers,
        dataset_summary,
        negative_pool_summary,
        fold_results,
        fold_command_predictions,
        fold_negative_predictions_by_fold,
        negative_pools,
    )
    print(
        f"\nEvaluation complete over {len(folds)} fold(s): "
        f"20-class acc={metrics['overall_accuracy']:.4f}, "
        f"20-class macro_f1={metrics['macro_avg']['f1']:.4f}, "
        f"command-only acc={metrics['command_only_metrics']['accuracy']:.4f}, "
        f"command-only macro_f1={metrics['command_only_metrics']['macro_avg']['f1']:.4f}, "
        f"neg rejection(raw)={metrics['negative_metrics_raw_argmax']['all']['rejection_recall']:.4f}, "
        f"threshold={metrics['recommended_threshold']:.2f}"
    )
    print(f"Artifacts saved under {results_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
