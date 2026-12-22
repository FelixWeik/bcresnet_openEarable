#!/usr/bin/env python3
"""Predict top-3 classes for a 3 s, 16 kHz mono WAV file.

Supports the existing 19-class models and the new 20-class models (ONNX, TFLite,
or PyTorch checkpoints), auto-detected from the label/logit count.

Decision policy
---------------
* 19-class model: compute softmax over 19 logits; accept top-1 if its
  probability >= threshold, otherwise report uncertain/rejected.
* 20-class model: compute softmax over all 20 logits.  If argmax == 19
  (``20_No_Command``) reject as silence/background/no-command regardless of
  threshold.  Otherwise accept top-1 command only if its probability >= the
  tuned threshold; otherwise reject as uncertain / ask to repeat.

The model outputs raw logits; no softmax is inside the exported graphs.

Example:
    python predict_wav.py --wav path/to/audio.wav --model exports20_v2/bcresnet20_v2.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

from custom_data import SR, TARGET_SAMPLES

NO_COMMAND_INDEX = 19
NO_COMMAND_LABEL = "20_No_Command"


def load_labels(
    labels_path: Optional[Path],
    model_path: Optional[Path] = None,
    num_classes: Optional[int] = None,
) -> Dict[int, str]:
    candidates = []
    if labels_path is not None:
        candidates.append(labels_path)
    if model_path is not None:
        candidates.append(model_path.parent / "labels.json")
    candidates.extend(
        [
            Path("results20_v4/labels.json"),
            Path("exports20_v4/labels.json"),
            Path("results20_v3/labels.json"),
            Path("exports20_v3/labels.json"),
            Path("results20_v2/labels.json"),
            Path("exports20_v2/labels.json"),
            Path("results20/labels.json"),
            Path("exports20/labels.json"),
            Path("results/labels.json"),
            Path("exports/labels.json"),
        ]
    )
    fallback = None
    for p in candidates:
        if p and p.is_file():
            try:
                with open(p, encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    labels = {int(k): str(v) for k, v in raw.items()}
                elif isinstance(raw, list):
                    labels = {i: str(v) for i, v in enumerate(raw)}
                else:
                    continue
                if fallback is None:
                    fallback = labels
                if num_classes is None or len(labels) == num_classes:
                    return labels
            except Exception:
                continue
    if fallback is not None:
        return fallback
    raise FileNotFoundError(
        "labels.json not found; pass --labels or ensure an exports20*/labels.json or labels.json exists."
    )


def default_threshold(
    model_path: Optional[Path] = None,
    fallback: float = 0.5,
    num_classes: Optional[int] = None,
) -> float:
    candidates = []
    if model_path is not None:
        candidates.extend(
            [
                model_path.parent / "export_manifest.json",
                model_path.parent / "metrics.json",
            ]
        )
    if num_classes == 20 and model_path is not None and "v4" in str(model_path):
        candidates.extend(
            [
                Path("exports20_v4/export_manifest.json"),
                Path("exports20_v4/metrics.json"),
                Path("results20_v4/metrics.json"),
            ]
        )
    if num_classes == 20 and model_path is not None and "v3" in str(model_path):
        candidates.extend(
            [
                Path("exports20_v3/export_manifest.json"),
                Path("exports20_v3/metrics.json"),
                Path("results20_v3/metrics.json"),
            ]
        )
    if num_classes == 20:
        candidates.extend(
            [
                Path("exports20_v2/export_manifest.json"),
                Path("exports20_v2/metrics.json"),
                Path("results20_v2/metrics.json"),
                Path("results20_v2/final_train_summary.json"),
                Path("exports20/export_manifest.json"),
                Path("exports20/metrics.json"),
                Path("results20/metrics.json"),
                Path("results20/final_train_summary.json"),
            ]
        )
    candidates.extend(
        [
            Path("exports20/export_manifest.json"),
            Path("exports20/metrics.json"),
            Path("results20/metrics.json"),
            Path("results20/final_train_summary.json"),
            Path("exports/export_manifest.json"),
            Path("exports/metrics.json"),
            Path("results/metrics.json"),
        ]
    )
    for p in candidates:
        if p.is_file():
            try:
                with open(p, encoding="utf-8") as f:
                    obj = json.load(f)
                if "confidence_threshold" in obj and isinstance(obj["confidence_threshold"], dict):
                    val = obj["confidence_threshold"].get("recommended")
                    if val is not None:
                        return float(val)
                for key in ("recommended_threshold", "threshold"):
                    if key in obj and obj[key] is not None:
                        return float(obj[key])
                if "best_val_score" in obj:
                    # final_train_summary has no threshold; skip
                    continue
            except Exception:
                continue
    return fallback


def load_audio_for_inference(path: Path) -> np.ndarray:
    info = sf.info(str(path))
    if info.subtype == "PCM_16":
        data, sr = sf.read(str(path), dtype="int16", always_2d=False)
        x = np.asarray(data, dtype=np.float32) / 32768.0
    else:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        x = np.asarray(data, dtype=np.float32)
    if x.ndim > 1:
        x = x[:, 0]
    if sr != SR:
        wav = torch.from_numpy(x).view(1, -1)
        x = torchaudio.functional.resample(wav, sr, SR).view(-1).numpy()
    if x.size < TARGET_SAMPLES:
        x = np.pad(x, (0, TARGET_SAMPLES - x.size))
    elif x.size > TARGET_SAMPLES:
        x = x[:TARGET_SAMPLES]
    return x.reshape(1, 1, TARGET_SAMPLES).astype(np.float32)


def run_onnx(model_path: Path, audio: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    out = sess.run(None, {input_name: audio})
    return np.asarray(out[0], dtype=np.float32)


def run_tflite(model_path: Path, audio: np.ndarray) -> np.ndarray:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        try:
            from tflite_runtime.interpreter import Interpreter
        except Exception:
            from tensorflow.lite.python.interpreter import Interpreter

    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    interp.set_tensor(inp["index"], audio.astype(inp["dtype"]))
    interp.invoke()
    return np.asarray(interp.get_tensor(out["index"]), dtype=np.float32)


def run_checkpoint(
    model_path: Path, audio: np.ndarray, labels_path: Optional[Path]
) -> Tuple[np.ndarray, Optional[Dict[int, str]]]:
    from bcresnet import BCResNets
    from custom_data import LogMelFeature

    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
    tau = float(ckpt.get("tau", 1.0))
    labels_list = ckpt.get("labels")
    num_classes = int(ckpt.get("num_classes", len(labels_list) if labels_list else 19))
    model = BCResNets(int(round(tau * 8)), num_classes=num_classes).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    labels = None
    if labels_list:
        labels = {i: str(n) for i, n in enumerate(labels_list)}
    with torch.no_grad():
        x = torch.from_numpy(audio)
        feats = LogMelFeature()(x)
        logits = model(feats).numpy()
    return logits.astype(np.float32), labels


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--wav", required=True, help="Path to a 16 kHz mono WAV (3 s expected)")
    p.add_argument(
        "--model",
        default="exports20_v2/bcresnet20_v2.onnx",
        help=".onnx, .tflite, or .pt path (19-class and 20-class models supported)",
    )
    p.add_argument("--labels", default=None, help="labels.json path (default: next to model)")
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Confidence threshold (default: tuned value from manifest/metrics)",
    )
    p.add_argument("--threshold-if-missing", type=float, default=0.5)
    p.add_argument("--json", action="store_true", help="Print JSON result")
    args = p.parse_args(argv)

    wav_path = Path(args.wav)
    model_path = Path(args.model)
    if not wav_path.is_file():
        raise FileNotFoundError(wav_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    audio = load_audio_for_inference(wav_path)
    ckpt_labels = None
    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        logits = run_onnx(model_path, audio)
    elif suffix in (".tflite", ".lite"):
        logits = run_tflite(model_path, audio)
    elif suffix in (".pt", ".pth", ".ckpt"):
        logits, ckpt_labels = run_checkpoint(
            model_path, audio, Path(args.labels) if args.labels else None
        )
    else:
        raise ValueError(f"Unsupported model extension: {model_path.suffix}")

    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    num_classes = int(logits.shape[0])
    is_20_class = num_classes == 20 and (
        ckpt_labels is None or int(NO_COMMAND_INDEX) in ckpt_labels
    )

    if ckpt_labels is not None and args.labels is None:
        labels = ckpt_labels
    else:
        labels = load_labels(
            Path(args.labels) if args.labels else None,
            model_path if suffix != ".pt" else None,
            num_classes=num_classes,
        )
        if ckpt_labels is not None:
            labels = ckpt_labels

    threshold = args.threshold
    if threshold is None:
        threshold = default_threshold(
            model_path, fallback=args.threshold_if_missing, num_classes=num_classes
        )

    shifted = logits - logits.max()
    probs = np.exp(shifted) / np.exp(shifted).sum()
    top_k = np.argsort(-probs)[:3]
    top_idx = int(top_k[0])
    top_conf = float(probs[top_idx])

    top3 = [
        {
            "index": int(i),
            "command": labels.get(int(i), f"class_{i}"),
            "probability": float(probs[i]),
        }
        for i in top_k
    ]

    if is_20_class:
        if top_idx == NO_COMMAND_INDEX:
            accepted = False
            decision = "rejected_no_command"
            prediction = None
            rejection_reason = "top-1 is class 19 (20_No_Command): silence/background/no-command"
        elif top_conf >= threshold:
            accepted = True
            decision = "accepted"
            prediction = labels.get(top_idx, f"class_{top_idx}")
            rejection_reason = None
        else:
            accepted = False
            decision = "uncertain_below_threshold"
            prediction = None
            rejection_reason = (
                f"top-1 command confidence {top_conf:.4f} < threshold {threshold:.3f}; ask to repeat"
            )
        result = {
            "wav": str(wav_path),
            "model": str(model_path),
            "num_classes": num_classes,
            "threshold": float(threshold),
            "top3": top3,
            "top3_commands": top3,
            "prediction": prediction,
            "confidence": top_conf,
            "accepted": accepted,
            "decision": decision,
            "rejection_reason": rejection_reason,
            "no_command_rejected": top_idx == NO_COMMAND_INDEX,
        }
    else:
        accepted = bool(top_conf >= threshold)
        decision = "accepted" if accepted else "uncertain (below threshold)"
        result = {
            "wav": str(wav_path),
            "model": str(model_path),
            "num_classes": num_classes,
            "threshold": float(threshold),
            "top3": top3,
            "top3_commands": top3,
            "prediction": labels.get(top_idx, f"class_{top_idx}") if accepted else None,
            "confidence": top_conf,
            "accepted": accepted,
            "decision": decision,
            "rejection_reason": (
                None
                if accepted
                else f"top-1 confidence {top_conf:.4f} < threshold {threshold:.3f}"
            ),
            "no_command_rejected": False,
        }

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"WAV: {wav_path}")
        print(f"Model: {model_path} ({num_classes}-class)")
        print("Top-3:")
        for rank, item in enumerate(result["top3"], 1):
            status = ""
            if is_20_class and item["index"] == NO_COMMAND_INDEX:
                status = " [NO COMMAND / REJECT]"
            elif item["index"] == top_idx:
                status = " [accepted]" if accepted else " [below threshold]"
            print(
                f"  {rank}. {item['command']} (idx {item['index']}): "
                f"{item['probability']:.4f}{status}"
            )
        print(f"Threshold: {threshold:.3f}")
        if accepted:
            print(
                f"Decision: ACCEPTED -> {result['prediction']} "
                f"(confidence {result['confidence']:.4f})"
            )
        elif is_20_class and result["decision"] == "rejected_no_command":
            print(
                "Decision: REJECTED -> 20_No_Command (silence/background/no-command, "
                f"confidence {result['confidence']:.4f})"
            )
        else:
            print(
                f"Decision: UNCERTAIN / REJECTED (top-1 confidence "
                f"{result['confidence']:.4f} < threshold {threshold:.3f}; ask to repeat)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
