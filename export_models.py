#!/usr/bin/env python3
"""Export a trained BC-ResNet checkpoint (19 or 20 classes) to ONNX/TFLite float32.

For the new 20-class model the exported graph embeds the complete log-mel
frontend:

    input  float32 [1, 1, 48000]  normalized PCM16 (int16 / 32768.0)
    output float32 [1, 20]        raw logits (indices 0..18 commands, 19 No_Command)

The legacy 19-class exports in ``exports/`` are preserved untouched.  Default
paths for this script target the 20-class artifacts in ``exports20/``.

Steps:
  1. Verify the fixed-op log-mel frontend against utils.LogMel.
  2. Fold BatchNorm and lower SubSpectralNorm to plain operations.
  3. Export ONNX (opset >= 17) and verify with onnxruntime against PyTorch.
  4. Convert ONNX -> TFLite float32 with onnx2tf and verify with LiteRT/TFLite.
  5. Write labels.json, export_manifest.json and copy evaluation artifacts.

Verification uses deterministic held-out command WAVs plus deterministic
held-out negative/noise clips (real background + synthetic) from the fixed
held-out evaluation pool.

Example:
    python export_models.py --checkpoint checkpoints20/final_all.pt --results-dir results20
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from bcresnet import BCResNets
from custom_data import (
    NO_COMMAND_LABEL,
    SR,
    TARGET_SAMPLES,
    AugmentConfig,
    Sample,
    deterministic_split_by_hash,
    discover_samples,
    load_wav_pcm16,
)
from export_frontend import ExportLogMel, reference_log_mel, verify_export_frontend
from export_wrapper import ExportKWSModel, build_export_model, verify_export_model
from negative_data import (
    DEFAULT_CACHE_DIR,
    DEFAULT_SPLIT_SALT,
    DEFAULT_SYNTHETIC_RMS_LEVELS_DB,
    NegativeItem,
    build_negative_pools,
    prepare_background_cache,
)


def key_to_tensor_paths(model_path: Path) -> Dict[str, str]:
    return {"onnx": str(model_path)}


def load_checkpoint(path: Path):
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    labels = list(payload.get("labels", []))
    if not labels:
        raise ValueError(f"Checkpoint {path} has no labels list.")
    tau = float(payload.get("tau", 1.0))
    num_classes = int(payload.get("num_classes", len(labels)))
    model = BCResNets(int(round(tau * 8)), num_classes=num_classes).eval()
    model.load_state_dict(payload["model_state_dict"])
    return payload, model, labels, tau


def select_verification_samples(
    samples: Sequence[Sample],
    args: argparse.Namespace,
    heldout_speakers: Optional[Sequence[str]] = None,
) -> List[Sample]:
    """Pick deterministic held-out verification WAVs.

    When the results directory records a speaker-disjoint validation split
    (the default for new runs), commands from those validation speakers were
    excluded from final all-speaker training and are used first.  Otherwise
    fall back to the deterministic sample-hash validation bucket.
    """
    pool: List[Sample] = []
    if heldout_speakers:
        heldout_set = set(heldout_speakers)
        pool = [s for s in samples if s.speaker in heldout_set]
    if args.verify_speaker:
        pool = [s for s in pool if s.speaker == args.verify_speaker] or [
            s for s in samples if s.speaker == args.verify_speaker
        ]
    if not pool:
        _, val_samples = deterministic_split_by_hash(samples, args.verify_val_fraction)
        pool = val_samples if val_samples else list(samples)
    if not pool:
        pool = list(samples)
    n = min(args.verify_samples, len(pool))
    if n <= 0:
        return []
    if n >= len(pool):
        return list(pool)
    indices = np.linspace(0, len(pool) - 1, n).round().astype(int)
    # unique preserving order
    seen = set()
    out = []
    for idx in indices:
        idx = int(idx)
        if idx not in seen:
            seen.add(idx)
            out.append(pool[idx])
    return out


def load_audio_batch(samples: Sequence[Sample]) -> torch.Tensor:
    waves = [load_wav_pcm16(s.path) for s in samples]
    return torch.stack(waves, dim=0).unsqueeze(1)  # [N,1,48000]


def select_verification_negatives(
    args: argparse.Namespace, num_samples: int
) -> Tuple[List[NegativeItem], torch.Tensor]:
    """Deterministic held-out negative clips (real background + synthetic)."""
    if num_samples <= 0:
        return [], torch.empty(0, 1, TARGET_SAMPLES)
    prepare_background_cache(args.noise_cache, args.bg_source)
    pools = build_negative_pools(
        cache_dir=args.noise_cache,
        salt=args.noise_split_salt,
        split_fractions=(0.70, 0.10, 0.20),
        real_mix_fraction=args.negative_real_fraction,
        synthetic_types=[s.strip() for s in args.synthetic_types.split(",") if s.strip()],
        synthetic_rms_levels_db=[float(v) for v in args.synthetic_rms_levels_db.split(",") if v.strip()],
        seed=args.seed,
        gain_min_db=args.real_noise_gain_min_db,
        gain_max_db=args.real_noise_gain_max_db,
    )
    pool = list(pools.eval)
    # Select deterministically, balanced real/synthetic.
    real = [it for it in pool if it.source == "real_bg"]
    synth = [it for it in pool if it.source == "synthetic"]
    n_real = min(len(real), max(1, num_samples // 2))
    n_synth = min(len(synth), max(1, num_samples - n_real))
    n_real = min(len(real), max(1, num_samples - n_synth))

    def pick(lst, n):
        if n <= 0:
            return []
        if n >= len(lst):
            return list(lst)
        idxs = np.linspace(0, len(lst) - 1, n).round().astype(int)
        return [lst[int(i)] for i in dict.fromkeys(idxs.tolist())]

    items = pick(real, n_real) + pick(synth, n_synth)
    waves = [pools.waveform(it, epoch=0, training=False) for it in items]
    batch = torch.stack(waves, dim=0).unsqueeze(1) if waves else torch.empty(0, 1, TARGET_SAMPLES)
    return items, batch


def run_onnx_samples(
    session, input_name: str, audio_batch: torch.Tensor
) -> np.ndarray:
    outputs = []
    arr = audio_batch.numpy().astype(np.float32)
    for i in range(arr.shape[0]):
        out = session.run(None, {input_name: arr[i : i + 1]})[0]
        outputs.append(np.asarray(out, dtype=np.float32).reshape(1, -1))
    return np.concatenate(outputs, axis=0)


def run_tflite_samples(tflite_path: Path, audio_batch: torch.Tensor) -> Tuple[np.ndarray, dict]:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        try:
            from tflite_runtime.interpreter import Interpreter
        except Exception:
            from tensorflow.lite.python.interpreter import Interpreter

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    inp_info = {
        "name": inp.get("name"),
        "shape": [int(v) for v in inp.get("shape", [])],
        "dtype": np.dtype(inp.get("dtype")).name,
    }
    out_info = {
        "name": out.get("name"),
        "shape": [int(v) for v in out.get("shape", [])],
        "dtype": np.dtype(out.get("dtype")).name,
    }

    arr = audio_batch.numpy().astype(np.float32)
    outputs = []
    for i in range(arr.shape[0]):
        x = arr[i : i + 1]
        if tuple(inp_info["shape"]) != tuple(x.shape):
            if int(np.prod(inp_info["shape"])) == x.size:
                x = x.reshape(inp_info["shape"])
            else:
                raise RuntimeError(
                    f"TFLite input shape {inp_info['shape']} incompatible with {x.shape}"
                )
        interp.set_tensor(inp["index"], x.astype(inp["dtype"]))
        interp.invoke()
        y = interp.get_tensor(out["index"])
        outputs.append(np.asarray(y, dtype=np.float32).reshape(1, -1))
    return np.concatenate(outputs, axis=0), {"input": inp_info, "output": out_info}


def convert_onnx_to_tflite(
    onnx_path: Path, output_tflite: Path, work_root: Optional[str] = None
) -> Tuple[bool, str, Optional[Path]]:
    """Run onnx2tf to produce a float32 TFLite flatbuffer."""
    exe = Path(sys.executable).parent / "onnx2tf"
    cmd_exe = str(exe) if exe.is_file() else "onnx2tf"
    tmp_dir = tempfile.mkdtemp(
        prefix="onnx2tf_", dir=work_root if work_root and Path(work_root).is_dir() else None
    )
    out_dir = Path(tmp_dir) / "out"
    cmd = [
        cmd_exe,
        "-i",
        str(onnx_path),
        "-o",
        str(out_dir),
        "-kat",
        "audio",  # preserve ONNX input shape [1,1,48000]
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        log = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
        if proc.returncode != 0:
            return False, f"onnx2tf exited {proc.returncode}:\n{log[-4000:]}", None
        candidates = sorted(out_dir.glob("*_float32.tflite"))
        if not candidates:
            candidates = sorted(out_dir.glob("*.tflite"))
        # Prefer float32 by name
        float32 = [p for p in candidates if "float32" in p.name]
        chosen = float32[0] if float32 else (candidates[0] if candidates else None)
        if chosen is None:
            return False, f"No .tflite file produced by onnx2tf.\n{log[-4000:]}", None
        output_tflite.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(chosen, output_tflite)
        return True, log[-2000:], output_tflite
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints20/final_all.pt")
    p.add_argument("--output-dir", default="exports20")
    p.add_argument("--results-dir", default="results20")
    p.add_argument("--data-dir", default="data/Snippets_3s_16k")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--verify-samples", type=int, default=48)
    p.add_argument("--verify-negatives", type=int, default=16)
    p.add_argument("--verify-val-fraction", type=float, default=0.10)
    p.add_argument("--verify-speaker", default=None)
    p.add_argument("--threshold", type=float, default=None, help="Override recommended threshold")
    p.add_argument("--skip-tflite", action="store_true")
    p.add_argument("--tflite-name", default="bcresnet20.tflite")
    p.add_argument("--onnx-name", default="bcresnet20.onnx")
    p.add_argument("--noise-cache", default=DEFAULT_CACHE_DIR)
    p.add_argument("--bg-source", default="data/NeuroOP_Geräusche_echt_241111.m4a")
    p.add_argument("--noise-split-salt", default=DEFAULT_SPLIT_SALT)
    p.add_argument("--negative-real-fraction", type=float, default=0.55)
    p.add_argument("--synthetic-types", default="white,pink")
    p.add_argument("--synthetic-rms-levels-db", default=",".join(str(v) for v in DEFAULT_SYNTHETIC_RMS_LEVELS_DB))
    p.add_argument("--real-noise-gain-min-db", type=float, default=-30.0)
    p.add_argument("--real-noise-gain-max-db", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir)

    print(f"Loading checkpoint: {ckpt_path}")
    payload, raw_model, labels, tau = load_checkpoint(ckpt_path)
    print(f"Model: BCResNet tau={tau} base_c={int(round(tau*8))}, classes={len(labels)}")

    # Verify class ordering against dataset folders
    dataset_labels, samples = discover_samples(args.data_dir)
    expected_labels = list(dataset_labels)
    if len(labels) == 20:
        expected_labels = expected_labels + [NO_COMMAND_LABEL]
    if list(labels) != expected_labels:
        raise ValueError(
            f"Checkpoint labels do not match expected sorted labels.\n"
            f"checkpoint={labels}\nexpected={expected_labels}"
        )

    # Save labels.json (index string -> command name)
    labels_map = {str(i): name for i, name in enumerate(labels)}
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_map, f, indent=2, ensure_ascii=False)

    # Build export model (frontend + folded backbone)
    export_model = build_export_model(raw_model).eval()
    print("Prepared export wrapper (BN folded, SubSpectralNorm lowered, fixed-op log-mel).")

    # Verification samples: use the final model's speaker-disjoint validation
    # speakers when available, otherwise the deterministic sample-hash bucket.
    heldout_verify_speakers: List[str] = []
    final_summary = None
    summary_path = results_dir / "final_train_summary.json"
    if summary_path.is_file():
        try:
            with open(summary_path, encoding="utf-8") as f:
                final_summary = json.load(f)
            if final_summary.get("val_mode") == "speaker":
                heldout_verify_speakers = list(final_summary.get("val_speakers") or [])
        except Exception:
            final_summary = None
    verify_samples = select_verification_samples(
        samples, args, heldout_speakers=heldout_verify_speakers
    )
    verify_command_batch = load_audio_batch(verify_samples)
    verify_neg_items: List[NegativeItem] = []
    verify_neg_batch = torch.empty(0, 1, TARGET_SAMPLES)
    if len(labels) == 20:
        verify_neg_items, verify_neg_batch = select_verification_negatives(
            args, args.verify_negatives
        )
    elif args.verify_negatives > 0 and Path(args.noise_cache).is_dir():
        try:
            verify_neg_items, verify_neg_batch = select_verification_negatives(
                args, args.verify_negatives
            )
        except Exception as exc:
            print(f"[warn] no negative verification for 19-class checkpoint: {exc}")
    if verify_neg_batch.shape[0] > 0:
        audio_batch = torch.cat([verify_command_batch, verify_neg_batch], dim=0)
    else:
        audio_batch = verify_command_batch
    print(
        f"Verification samples: {len(verify_samples)} held-out command WAVs + "
        f"{len(verify_neg_items)} held-out negative clips "
        f"({sum(1 for it in verify_neg_items if it.source == 'real_bg')} real_bg, "
        f"{sum(1 for it in verify_neg_items if it.source == 'synthetic')} synthetic)"
    )

    # 1) Frontend parity vs utils.LogMel
    print("Verifying log-mel frontend against utils.LogMel ...")
    frontend_parity = verify_export_frontend(audio_batch, export_model.logmel)
    print(
        f"  frontend max_abs_error={frontend_parity['max_abs_error']:.6g}, "
        f"mean_abs_error={frontend_parity['mean_abs_error']:.6g}"
    )

    # 2) Export wrapper parity vs raw PyTorch model + reference log-mel
    print("Verifying export wrapper against raw PyTorch model ...")
    wrapper_parity = verify_export_model(export_model, raw_model, audio_batch)
    print(
        f"  wrapper max_abs_logit_error={wrapper_parity['max_abs_logit_error']:.6g}, "
        f"mean={wrapper_parity['mean_abs_logit_error']:.6g}, "
        f"top1_agreement={wrapper_parity['top1_agreement']:.4f}"
    )

    # 3) ONNX export
    onnx_path = out_dir / args.onnx_name
    example_input = audio_batch[0:1].clone()
    print(f"Exporting ONNX (opset {args.opset}) -> {onnx_path} ...")
    torch.onnx.export(
        export_model,
        (example_input,),
        str(onnx_path),
        opset_version=args.opset,
        input_names=["audio"],
        output_names=["logits"],
        training=torch.onnx.TrainingMode.EVAL,
        do_constant_folding=True,
        export_params=True,
        dynamo=False,
    )
    import onnx

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    opset_import = [(o.domain or "ai.onnx", int(o.version)) for o in onnx_model.opset_import]

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_inputs = [
        {"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()
    ]
    onnx_outputs = [
        {"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()
    ]
    input_name = sess.get_inputs()[0].name
    print("Running onnxruntime parity checks ...")
    onnx_logits = run_onnx_samples(sess, input_name, audio_batch)

    with torch.no_grad():
        torch_logits = export_model(audio_batch).numpy().astype(np.float32)
        raw_logits = raw_model(reference_log_mel(audio_batch)).numpy().astype(np.float32)

    onnx_diff = np.abs(onnx_logits - torch_logits)
    onnx_vs_torch = {
        "max_abs_logit_error": float(onnx_diff.max()),
        "mean_abs_logit_error": float(onnx_diff.mean()),
        "top1_agreement": float((onnx_logits.argmax(1) == torch_logits.argmax(1)).mean()),
        "num_samples": int(onnx_logits.shape[0]),
    }
    onnx_vs_raw_diff = np.abs(onnx_logits - raw_logits)
    onnx_vs_raw = {
        "max_abs_logit_error": float(onnx_vs_raw_diff.max()),
        "mean_abs_logit_error": float(onnx_vs_raw_diff.mean()),
        "top1_agreement": float((onnx_logits.argmax(1) == raw_logits.argmax(1)).mean()),
    }
    print(
        f"  ONNX vs PyTorch: max={onnx_vs_torch['max_abs_logit_error']:.6g}, "
        f"mean={onnx_vs_torch['mean_abs_logit_error']:.6g}, "
        f"top1_agreement={onnx_vs_torch['top1_agreement']:.4f}"
    )

    # 4) TFLite conversion + validation
    tflite_info: Dict[str, object] = {
        "status": "skipped" if args.skip_tflite else "pending",
        "converter": "onnx2tf (flatbuffer_direct, float32)",
    }
    tflite_path = out_dir / args.tflite_name
    if not args.skip_tflite:
        print("Converting ONNX -> TFLite float32 with onnx2tf ...")
        ok, log_or_err, produced = convert_onnx_to_tflite(onnx_path, tflite_path)
        with open(out_dir / "onnx2tf.log", "w", encoding="utf-8") as f:
            f.write(log_or_err)
        if ok:
            print(f"  Wrote {tflite_path} ({tflite_path.stat().st_size} bytes)")
            try:
                tflite_logits, tflite_io = run_tflite_samples(tflite_path, audio_batch)
                tflite_diff_onnx = np.abs(tflite_logits - onnx_logits)
                tflite_diff_torch = np.abs(tflite_logits - torch_logits)
                tflite_info.update(
                    {
                        "status": "ok",
                        "file": tflite_path.name,
                        "size_bytes": int(tflite_path.stat().st_size),
                        "input": tflite_io["input"],
                        "output": tflite_io["output"],
                        "parity_vs_onnx": {
                            "max_abs_logit_error": float(tflite_diff_onnx.max()),
                            "mean_abs_logit_error": float(tflite_diff_onnx.mean()),
                            "top1_agreement": float(
                                (tflite_logits.argmax(1) == onnx_logits.argmax(1)).mean()
                            ),
                            "num_samples": int(tflite_logits.shape[0]),
                        },
                        "parity_vs_pytorch": {
                            "max_abs_logit_error": float(tflite_diff_torch.max()),
                            "mean_abs_logit_error": float(tflite_diff_torch.mean()),
                            "top1_agreement": float(
                                (tflite_logits.argmax(1) == torch_logits.argmax(1)).mean()
                            ),
                        },
                    }
                )
                print(
                    f"  TFLite vs ONNX: max={tflite_diff_onnx.max():.6g}, "
                    f"mean={tflite_diff_onnx.mean():.6g}, "
                    f"agreement={(tflite_logits.argmax(1) == onnx_logits.argmax(1)).mean():.4f}"
                )
            except Exception as exc:
                tflite_info.update({"status": "converted_validation_failed", "error": str(exc)})
                print(f"  [warn] TFLite validation failed: {exc}")
        else:
            tflite_info.update({"status": "failed", "error": log_or_err})
            print(f"  [warn] TFLite conversion failed; ONNX artifact is still valid.")
            print(log_or_err[-1200:])

    # 5) Copy evaluation artifacts & assemble manifest
    copied = {}
    for name in (
        "metrics.json",
        "confusion_matrix.csv",
        "confusion_matrix.png",
        "confusion_matrix_commands.csv",
        "confusion_matrix_commands.png",
    ):
        src = results_dir / name
        if src.is_file():
            dst = out_dir / name
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            copied[name] = dst.name

    metrics = None
    if (out_dir / "metrics.json").is_file():
        try:
            with open(out_dir / "metrics.json", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

    recommended_threshold = args.threshold
    threshold_source = "cli --threshold"
    if recommended_threshold is None and metrics is not None:
        recommended_threshold = metrics.get("recommended_threshold")
        threshold_source = f"{results_dir}/metrics.json (LOSO out-of-fold tuning)"
    if recommended_threshold is None:
        recommended_threshold = 0.5
        threshold_source = "fallback default (no metrics.json found)"

    negative_pool_summary = None
    neg_meta_path = results_dir / "negative_pool.json"
    if neg_meta_path.is_file():
        try:
            with open(neg_meta_path, encoding="utf-8") as f:
                negative_pool_summary = json.load(f)
        except Exception:
            negative_pool_summary = None

    is_20 = len(labels) == 20
    if is_20:
        threshold_behavior = (
            "Compute softmax over all 20 logits. If argmax == 19 (20_No_Command), reject as "
            "silence/background/no-command regardless of threshold. Otherwise accept the top-1 "
            "command only if its probability >= threshold; otherwise reject as uncertain / ask "
            "to repeat (never dispatch an action). No OOV speech corpus exists: unknown speech "
            "rejection relies on this confidence threshold, not on OOV training data."
        )
    else:
        threshold_behavior = (
            "Compute softmax over the 19 logits. Accept top-1 if max probability >= threshold; "
            "otherwise report the clip as uncertain/retry (do not trigger a command)."
        )
    manifest = {
        "model": {
            "name": f"BCResNet-{tau} (BCResNets base_c={int(round(tau * 8))})",
            "num_classes": len(labels),
            "tau": tau,
            "base_c": int(round(tau * 8)),
            "checkpoint": str(ckpt_path),
            "checkpoint_metadata": {
                "heldout_speaker": payload.get("heldout_speaker"),
                "trained_speakers": payload.get("trained_speakers"),
                "best_epoch": payload.get("best_epoch"),
                "best_val_acc": payload.get("best_val_acc"),
                "best_selection_score": payload.get("best_selection_score"),
                "val_mode": payload.get("val_mode"),
                "negative_fraction": payload.get("negative_fraction"),
                "warm_start_used": payload.get("warm_start_used"),
            },
        },
        "validation_protocol": {
            "final_training_summary": (
                {
                    "val_mode": final_summary.get("val_mode"),
                    "val_speakers": final_summary.get("val_speakers"),
                    "best_epoch": final_summary.get("best_epoch"),
                    "best_val_acc": final_summary.get("best_val_acc"),
                    "best_val_score": final_summary.get("best_val_score"),
                }
                if final_summary is not None
                else None
            ),
            "loso_metrics_config": (
                metrics.get("config") if metrics is not None else None
            ),
        },
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "labels_file": "labels.json",
        "labels": labels_map,
        "input": {
            "name": "audio",
            "shape": [1, 1, TARGET_SAMPLES],
            "dtype": "float32",
            "sample_rate": SR,
            "channels": 1,
            "duration_s": TARGET_SAMPLES / SR,
            "format": "mono PCM16 normalized by dividing by 32768.0, shape [1,1,48000]",
        },
        "output": {
            "name": "logits",
            "shape": [1, len(labels)],
            "dtype": "float32",
            "activation": "raw logits; apply softmax for class probabilities",
        },
        "class_semantics": {
            "num_classes": len(labels),
            "commands": "indices 0..18 are the 19 German command labels in sorted folder order",
            "no_command": (
                "index 19 = 20_No_Command (silence/background noise/no-command)"
                if is_20
                else None
            ),
            "oov_speech_note": (
                "No separate out-of-vocabulary speech corpus is available. The model was not trained "
                "on OOV speech; unknown speech rejection relies on the confidence threshold."
                if is_20
                else None
            ),
        },
        "mel_parameters": {
            "sample_rate": SR,
            "n_fft": 512,
            "win_length": 480,
            "hop_length": 160,
            "n_mels": 40,
            "power": 2.0,
            "window": "hann (periodic)",
            "center": True,
            "pad_mode": "reflect",
            "mel_scale": "htk",
            "f_min": 0.0,
            "f_max": 8000.0,
            "log_eps": 1e-6,
            "output_shape": [1, 1, 40, 301],
            "embedded": True,
        },
        "verification_samples": {
            "count": int(audio_batch.shape[0]),
            "command_count": len(verify_samples),
            "negative_count": len(verify_neg_items),
            "selection": (
                (
                    f"deterministic command WAVs from speaker-disjoint final-validation speakers "
                    f"{heldout_verify_speakers} (excluded from final training) plus "
                    if heldout_verify_speakers
                    else "deterministic validation hash bucket command WAVs (not used for training) plus "
                )
                + "deterministic held-out real/synthetic negative clips from the fixed evaluation pool"
            ),
            "heldout_verification_speakers": heldout_verify_speakers,
            "relative_paths": [s.relative_path for s in verify_samples],
            "negative_ids": [it.id for it in verify_neg_items],
            "negative_kinds": [it.kind for it in verify_neg_items],
        },
        "negative_data": negative_pool_summary,
        "frontend_parity_vs_utils_LogMel": frontend_parity,
        "export_wrapper_parity_vs_pytorch": wrapper_parity,
        "onnx": {
            "file": onnx_path.name,
            "size_bytes": int(onnx_path.stat().st_size),
            "opset": opset_import,
            "inputs": onnx_inputs,
            "outputs": onnx_outputs,
            "runtime_checked": "onnxruntime CPUExecutionProvider",
            "parity_vs_pytorch_export_wrapper": onnx_vs_torch,
            "parity_vs_raw_pytorch_model": onnx_vs_raw,
        },
        "tflite": tflite_info,
        "confidence_threshold": {
            "recommended": float(recommended_threshold),
            "source": threshold_source,
            "behavior": threshold_behavior,
        },
        "copied_evaluation_artifacts": copied,
        "loso_metrics_summary": (
            {
                "evaluation": metrics.get("evaluation"),
                "speakers_included": metrics.get("speakers_included"),
                "num_samples_evaluated": metrics.get("num_samples_evaluated"),
                "num_command_samples_evaluated": metrics.get("num_command_samples_evaluated"),
                "num_negative_samples_evaluated": metrics.get("num_negative_samples_evaluated"),
                "overall_accuracy": metrics.get("overall_accuracy"),
                "macro_f1": metrics.get("macro_avg", {}).get("f1"),
                "command_only_accuracy": metrics.get("command_only_metrics", {}).get("accuracy"),
                "command_only_macro_f1": metrics.get("command_only_metrics", {}).get("macro_avg", {}).get("f1"),
                "negative_rejection_recall_raw": metrics.get("negative_metrics_raw_argmax", {}).get("all", {}).get("rejection_recall"),
                "negative_far_raw": metrics.get("negative_metrics_raw_argmax", {}).get("all", {}).get("far"),
                "negative_rejection_recall_at_threshold": metrics.get("negative_metrics_at_threshold", {}).get("all", {}).get("rejection_recall"),
                "negative_far_at_threshold": metrics.get("negative_metrics_at_threshold", {}).get("all", {}).get("far"),
                "recommended_threshold": metrics.get("recommended_threshold"),
            }
            if metrics is not None
            else None
        ),
    }
    with open(out_dir / "export_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\nExport complete. Artifacts in {out_dir}/:")
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            print(f"  {p.name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
