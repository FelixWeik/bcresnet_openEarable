#!/usr/bin/env python3
"""Training / LOSO evaluation pipeline for the German 19-command KWS dataset.

Examples
--------
Smoke test (fast, CPU, one fold):
    python train_custom.py --smoke-test

Full 11-speaker leave-one-speaker-out evaluation:
    python train_custom.py --epochs 30 --batch-size 32 --num-workers 2

Selected folds:
    python train_custom.py --speaker o08ea
    python train_custom.py --folds o08ea,c12zc

Final model on all 11 speakers (for export):
    python train_custom.py --train-all --epochs 35
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bcresnet import BCResNets
from custom_data import (
    AugmentConfig,
    KWSWaveDataset,
    Sample,
    TARGET_SAMPLES,
    deterministic_split_by_hash,
    discover_samples,
    limit_samples_per_class,
    validate_dataset,
)

NUM_CLASSES = 19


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
    # de-duplicate while preserving order
    seen = set()
    unique = []
    for s in selected:
        if s not in seen:
            unique.append(s)
            seen.add(s)
    return unique


def build_model(tau: float, num_classes: int = NUM_CLASSES) -> BCResNets:
    return BCResNets(int(round(tau * 8)), num_classes=num_classes)


def make_datasets(
    args: argparse.Namespace,
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    heldout_samples: Optional[Sequence[Sample]],
):
    aug_cfg = AugmentConfig(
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
        specaug_fill=args.specaug_fill,
    )
    train_ds = KWSWaveDataset(
        train_samples,
        augment=True,
        augment_cfg=aug_cfg,
        noise_dir=args.noise_dir,
        seed=args.seed,
        precompute_features=False,
    )
    val_ds = KWSWaveDataset(val_samples, augment=False, precompute_features=True) if val_samples else None
    heldout_ds = (
        KWSWaveDataset(heldout_samples, augment=False, precompute_features=True)
        if heldout_samples
        else None
    )
    return train_ds, val_ds, heldout_ds


def make_loaders(args: argparse.Namespace, train_ds, val_ds, heldout_ds, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
        generator=g,
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        )
        if val_ds is not None
        else None
    )
    heldout_loader = (
        DataLoader(
            heldout_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        )
        if heldout_ds is not None
        else None
    )
    return train_loader, val_loader, heldout_loader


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
        cm[int(t), int(p)] += 1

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

    total = int(cm.sum())
    accuracy = float(np.trace(cm) / total) if total > 0 else 0.0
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
        "per_command": per_class,
        "accuracy": accuracy,
        "macro_avg": macro,
        "weighted_avg": weighted,
        "num_samples": total,
    }


def analyze_threshold(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, object]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == y_true
    base_acc = float(correct.mean()) if len(correct) else 0.0

    def stats_at(t: float) -> Dict[str, object]:
        accepted = conf >= t
        n_acc = int(accepted.sum())
        coverage = float(accepted.mean()) if len(accepted) else 0.0
        accepted_acc = float(correct[accepted].mean()) if n_acc > 0 else None
        return {
            "threshold": float(t),
            "coverage": coverage,
            "accepted": n_acc,
            "rejected": int(len(accepted) - n_acc),
            "rejected_fraction": 1.0 - coverage,
            "accepted_accuracy": accepted_acc,
            "accepted_errors": int((~correct[accepted]).sum()) if n_acc > 0 else 0,
        }

    grid = [round(i * 0.01, 2) for i in range(0, 100)]
    grid_stats = [stats_at(t) for t in grid]
    eligible = [s for s in grid_stats if s["coverage"] >= 0.25]

    chosen = None
    target_used = None
    # Prefer the lowest threshold that reaches high accepted precision while
    # retaining at least 25% coverage; relax target if needed.
    for target in [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]:
        cands = [s for s in eligible if s["accepted_accuracy"] is not None and s["accepted_accuracy"] >= target]
        if cands:
            chosen = cands[0]  # grid sorted ascending -> lowest threshold = max coverage
            target_used = target
            break
    if chosen is None:
        # Fallback: highest accepted accuracy among candidates with >=25% coverage
        chosen = max(
            eligible,
            key=lambda s: (s["accepted_accuracy"] if s["accepted_accuracy"] is not None else -1.0, s["coverage"]),
        )
        target_used = "max_accuracy"

    coarse = [stats_at(round(i * 0.05, 2)) for i in range(0, 21)]
    defaults = {f"{t:.2f}": stats_at(t) for t in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]}
    return {
        "base_oof_accuracy_at_0": base_acc,
        "selection_rule": (
            "Lowest threshold with coverage >= 0.25 and accepted accuracy >= target "
            "(target relaxed from 0.95 to 0.70); fallback = max accepted accuracy at >=25% coverage."
        ),
        "target_accepted_accuracy": target_used,
        "recommended_threshold": float(chosen["threshold"]),
        "at_recommended_threshold": chosen,
        "at_default_thresholds": defaults,
        "sweep_step_0.05": coarse,
    }


def save_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    csv_path: Path,
    png_path: Path,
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

        fig, ax = plt.subplots(figsize=(16, 14))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("LOSO Confusion Matrix (rows=true, cols=predicted)", fontsize=14)
        ax.set_xlabel("Predicted command")
        ax.set_ylabel("True command")
        short = [f"{i}:{name}" for i, name in enumerate(labels)]
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": state_dict,
        "model_class": "BCResNets",
        "tau": float(args.tau),
        "base_c": int(round(args.tau * 8)),
        "num_classes": NUM_CLASSES,
        "labels": list(labels),
        "heldout_speaker": heldout_speaker,
        "trained_speakers": list(trained_speakers),
        "best_epoch": int(best_epoch),
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "seed": int(seed),
        "args": {
            "tau": args.tau,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
        },
    }
    torch.save(payload, str(path))


def train_single_model(
    args: argparse.Namespace,
    labels: Sequence[str],
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    heldout_samples: Optional[Sequence[Sample]],
    heldout_name: Optional[str],
    trained_speakers: Sequence[str],
    seed: int,
    verbose_prefix: str = "",
):
    device = torch.device(args.device)
    set_seed(seed)

    train_ds, val_ds, heldout_ds = make_datasets(args, train_samples, val_samples, heldout_samples)
    train_loader, val_loader, heldout_loader = make_loaders(args, train_ds, val_ds, heldout_ds, seed)

    model = build_model(args.tau, NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(round(max(0.0, args.warmup_epochs) * steps_per_epoch))
    warmup_steps = min(warmup_steps, total_steps)

    def lr_at(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return args.lr
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(total_steps - warmup_steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cos)

    best_state = None
    best_epoch = 0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    step = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_ds.epoch = epoch
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0
        t0 = time.time()
        for feats, targets, _idx in train_loader:
            lr = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            feats = feats.to(device, non_blocking=False)
            targets = targets.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            use_bf16 = bool(args.bf16 and device.type == "cpu")
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(feats)
                loss = criterion(logits.float(), targets)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step += 1

            bs = int(targets.numel())
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += bs

        train_loss = total_loss / max(1, seen)
        train_acc = correct / max(1, seen)

        val_loss = None
        val_acc = None
        if val_loader is not None and val_ds is not None and len(val_ds) > 0:
            val_logits, val_labels, _, val_loss = evaluate_logits(
                model, val_loader, device, len(val_ds)
            )
            val_pred = val_logits.argmax(dim=1)
            val_acc = float((val_pred == val_labels).float().mean().item())
            improved = (val_acc > best_val_acc + 1e-9) or (
                abs(val_acc - best_val_acc) <= 1e-9 and val_loss < best_val_loss
            )
        else:
            # No validation split: keep the last epoch (cosine schedule finished).
            improved = epoch == args.epochs

        if improved:
            best_epoch = epoch
            best_val_acc = float(val_acc) if val_acc is not None else float("nan")
            best_val_loss = float(val_loss) if val_loss is not None else float("nan")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        record = {
            "epoch": epoch,
            "lr": lr_at(max(0, step - 1)),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "seconds": time.time() - t0,
        }
        history.append(record)
        dt = time.time() - t0
        val_str = (
            f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            if val_loss is not None and val_acc is not None
            else ""
        )
        print(
            f"{verbose_prefix}epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}{val_str} ({dt:.1f}s)"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    heldout_predictions = []
    heldout_metrics = None
    if heldout_loader is not None and heldout_ds is not None and len(heldout_ds) > 0:
        logits, y_true, idx, heldout_loss = evaluate_logits(
            model, heldout_loader, device, len(heldout_ds)
        )
        probs = torch.softmax(logits, dim=-1).numpy()
        y_true_np = y_true.numpy()
        pred_np = probs.argmax(axis=1)
        heldout_metrics = {
            "speaker": heldout_name,
            "num_samples": int(len(heldout_ds)),
            "accuracy": float((pred_np == y_true_np).mean()),
            "loss": float(heldout_loss),
        }
        print(
            f"{verbose_prefix}held-out speaker {heldout_name}: "
            f"acc={heldout_metrics['accuracy']:.4f} loss={heldout_loss:.4f} "
            f"n={heldout_metrics['num_samples']}"
        )
        # heldout_samples order matches dataset index
        for i, sample in enumerate(heldout_samples):
            heldout_predictions.append(
                {
                    "sample": sample,
                    "probabilities": probs[i].astype(float).tolist(),
                    "true_idx": int(sample.label),
                    "pred_idx": int(pred_np[i]),
                    "confidence": float(probs[i].max()),
                }
            )

    return {
        "model": model,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_val_acc": None if math.isnan(best_val_acc) else best_val_acc,
        "best_val_loss": None if math.isnan(best_val_loss) else best_val_loss,
        "history": history,
        "heldout_metrics": heldout_metrics,
        "heldout_predictions": heldout_predictions,
    }


def write_oof_predictions_csv(
    predictions: List[Dict[str, object]],
    labels: Sequence[str],
    path: Path,
    all_samples: Sequence[Sample],
) -> None:
    order = {s.relative_path: i for i, s in enumerate(all_samples)}
    predictions_sorted = sorted(
        predictions, key=lambda r: order.get(r["sample"].relative_path, 10**9)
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
        ] + [f"prob_{i}" for i in range(len(labels))]
        writer.writerow(header)
        for r in predictions_sorted:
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
                ]
                + [f"{float(p):.8f}" for p in probs]
            )


def aggregate_and_save_results(
    args: argparse.Namespace,
    labels: Sequence[str],
    all_samples: Sequence[Sample],
    dataset_summary: Dict[str, object],
    fold_results: List[Dict[str, object]],
    fold_predictions: List[Dict[str, object]],
) -> Dict[str, object]:
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    speakers_run = [fr["speaker"] for fr in fold_results]
    y_true = np.array([int(r["true_idx"]) for r in fold_predictions], dtype=np.int64)
    probs = np.array([r["probabilities"] for r in fold_predictions], dtype=np.float64)
    pred = probs.argmax(axis=1) if len(probs) else np.zeros(0, dtype=np.int64)

    overall = compute_confusion_and_metrics(y_true, pred, labels)

    per_speaker = {}
    for sp in speakers_run:
        mask = np.array([r["sample"].speaker == sp for r in fold_predictions], dtype=bool)
        if mask.any():
            per_speaker[sp] = {
                "accuracy": float((pred[mask] == y_true[mask]).mean()),
                "num_samples": int(mask.sum()),
            }

    # Confusion matrix artifacts
    cm = np.array(overall["confusion_matrix"], dtype=np.int64)
    save_confusion_matrix(
        cm,
        labels,
        results_dir / "confusion_matrix.csv",
        results_dir / "confusion_matrix.png",
    )
    write_oof_predictions_csv(
        fold_predictions, labels, results_dir / "out_of_fold_predictions.csv", all_samples
    )

    threshold_analysis = analyze_threshold(probs, y_true)
    labels_map = {str(i): name for i, name in enumerate(labels)}

    metrics = {
        "task": "German 19-command keyword spotting",
        "evaluation": "leave-one-speaker-out (LOSO)" if len(fold_results) == 11 else "selected speaker folds",
        "speakers_included": speakers_run,
        "num_samples_evaluated": int(len(y_true)),
        "overall_accuracy": float(overall["accuracy"]),
        "loso_accuracy": float(overall["accuracy"]),
        "macro_avg": overall["macro_avg"],
        "weighted_avg": overall["weighted_avg"],
        "per_speaker": per_speaker,
        "per_command": overall["per_command"],
        "labels": labels_map,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_csv": str(results_dir / "confusion_matrix.csv"),
        "confusion_matrix_png": str(results_dir / "confusion_matrix.png"),
        "out_of_fold_predictions_csv": str(results_dir / "out_of_fold_predictions.csv"),
        "recommended_threshold": threshold_analysis["recommended_threshold"],
        "threshold_analysis": threshold_analysis,
        "folds": fold_results,
        "dataset": dataset_summary,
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
        },
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(results_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_map, f, indent=2)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/Snippets_3s_16k")
    p.add_argument("--manifest", default="data/snippets_3s_16k_manifest.csv")
    p.add_argument("--tau", type=float, default=1.0, choices=[1.0, 1.5, 2.0, 3.0, 6.0, 8.0])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--warmup-epochs", type=float, default=2.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--speaker", default=None, help="Train/evaluate a single held-out speaker fold")
    p.add_argument("--folds", default=None, help="Comma-separated speaker names or indices")
    p.add_argument("--train-all", action="store_true", help="Train one final model on all speakers")
    p.add_argument("--smoke-test", action="store_true", help="Fast CPU smoke run (small subset, 2 epochs)")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--noise-dir", default=None)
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
    p.add_argument("--noise-prob", type=float, default=0.5)
    p.add_argument("--noise-amp", type=float, default=0.10)
    p.add_argument("--final-checkpoint-name", default="final_all.pt")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.smoke_test:
        # Fast path: tiny subset, 2 epochs, 1 fold, no workers.
        args.epochs = 2
        args.batch_size = 16
        args.num_workers = 0
        args.max_samples_per_class = args.max_samples_per_class or 4
        args.val_fraction = 0.25
        args.tau = 1.0
        args.results_dir = args.results_dir if args.results_dir != "results" else "results/smoke"
        args.checkpoint_dir = (
            args.checkpoint_dir if args.checkpoint_dir != "checkpoints" else "checkpoints/smoke"
        )
        if not (args.speaker or args.folds):
            args.speaker = "a10og"  # first sorted speaker; one fast fold

    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)

    print("Loading and validating dataset...")
    labels, samples = discover_samples(args.data_dir)
    dataset_summary = validate_dataset(args.data_dir, labels, samples, args.manifest)
    speakers = sorted({s.speaker for s in samples})
    print(
        f"Dataset OK: {len(samples)} files, {len(labels)} classes, "
        f"{len(speakers)} speakers: {speakers}"
    )
    print("Labels (sorted folders -> 0..18):")
    for i, name in enumerate(labels):
        print(f"  {i:2d}: {name}")

    results_dir = Path(args.results_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "dataset_validation.json", "w", encoding="utf-8") as f:
        json.dump(dataset_summary, f, indent=2)

    if args.train_all:
        set_seed(args.seed)
        train_samples, val_samples = deterministic_split_by_hash(samples, args.val_fraction)
        if args.max_samples_per_class:
            train_samples = limit_samples_per_class(train_samples, args.max_samples_per_class)
            val_samples = limit_samples_per_class(val_samples, args.max_samples_per_class)
        print(
            f"Training final all-speaker model: train={len(train_samples)}, val={len(val_samples)}, "
            f"tau={args.tau}, epochs={args.epochs}, device={args.device}"
        )
        seed = args.seed + 901
        result = train_single_model(
            args,
            labels,
            train_samples,
            val_samples,
            heldout_samples=None,
            heldout_name=None,
            trained_speakers=speakers,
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
        )
        summary = {
            "checkpoint": str(ckpt_path),
            "best_epoch": result["best_epoch"],
            "best_val_acc": result["best_val_acc"],
            "best_val_loss": result["best_val_loss"],
            "trained_speakers": speakers,
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "history": result["history"],
            "labels": {str(i): n for i, n in enumerate(labels)},
        }
        with open(results_dir / "final_train_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved final checkpoint: {ckpt_path}")
        return 0

    # LOSO / selected folds
    folds = parse_folds(args, speakers)
    print(f"Fold(s) to run: {folds}")
    fold_results = []
    fold_predictions: List[Dict[str, object]] = []
    for fold_idx, heldout_speaker in enumerate(folds):
        fold_seed = args.seed + fold_idx * 1009
        set_seed(fold_seed)
        heldout_pool = [s for s in samples if s.speaker == heldout_speaker]
        train_pool = [s for s in samples if s.speaker != heldout_speaker]
        train_samples, val_samples = deterministic_split_by_hash(train_pool, args.val_fraction)
        if args.max_samples_per_class:
            train_samples = limit_samples_per_class(train_samples, args.max_samples_per_class)
            val_samples = limit_samples_per_class(val_samples, args.max_samples_per_class)
            heldout_pool = limit_samples_per_class(heldout_pool, args.max_samples_per_class)

        trained_speakers = sorted({s.speaker for s in train_samples})
        print(
            f"\n=== Fold {fold_idx+1}/{len(folds)}: held-out speaker {heldout_speaker} ===\n"
            f"train={len(train_samples)} ({len(trained_speakers)} speakers), "
            f"val={len(val_samples)}, heldout={len(heldout_pool)}"
        )
        result = train_single_model(
            args,
            labels,
            train_samples,
            val_samples,
            heldout_pool,
            heldout_speaker,
            trained_speakers,
            seed=fold_seed,
            verbose_prefix=f"[{heldout_speaker}] ",
        )
        ckpt_path = checkpoint_dir / f"fold_{heldout_speaker}.pt"
        save_checkpoint(
            ckpt_path,
            result["model"],
            result["best_state"],
            args,
            labels,
            heldout_speaker=heldout_speaker,
            trained_speakers=trained_speakers,
            best_epoch=result["best_epoch"],
            best_val_acc=result["best_val_acc"],
            best_val_loss=result["best_val_loss"],
            seed=fold_seed,
        )
        fold_results.append(
            {
                "speaker": heldout_speaker,
                "checkpoint": str(ckpt_path),
                "best_epoch": result["best_epoch"],
                "best_val_acc": result["best_val_acc"],
                "best_val_loss": result["best_val_loss"],
                "heldout_accuracy": result["heldout_metrics"]["accuracy"],
                "heldout_loss": result["heldout_metrics"]["loss"],
                "num_heldout": result["heldout_metrics"]["num_samples"],
                "num_train": len(train_samples),
                "num_val": len(val_samples),
                "trained_speakers": trained_speakers,
                "history": result["history"],
            }
        )
        fold_predictions.extend(result["heldout_predictions"])

    metrics = aggregate_and_save_results(
        args, labels, samples, dataset_summary, fold_results, fold_predictions
    )
    print(
        f"\nEvaluation complete over {len(folds)} fold(s), "
        f"{metrics['num_samples_evaluated']} samples: "
        f"accuracy={metrics['overall_accuracy']:.4f}, "
        f"macro_f1={metrics['macro_avg']['f1']:.4f}, "
        f"recommended_threshold={metrics['recommended_threshold']:.2f}"
    )
    print(f"Artifacts saved under {results_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
