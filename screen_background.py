#!/usr/bin/env python3
"""Screen cached real background windows for spoken command phrases.

The dataset contains no out-of-vocabulary speech corpus and this script does not
perform speech recognition.  It uses the preserved 19-class LOSO baseline
checkpoints as a conservative command-phrase detector: a window is excluded
from all negative pools only if >= ``--min-agree`` of the 11 fold models agree
on the same command with high average softmax confidence.  The result (count
and indices) is stored in ``data/noise_cache/background_meta.json`` and in the
negative-pool metadata.

Usage:
    python screen_background.py --apply
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from bcresnet import BCResNets
from custom_data import LogMelFeature, SR, TARGET_SAMPLES
from negative_data import DEFAULT_CACHE_DIR, load_wav_pcm16, update_excluded_windows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--checkpoint-glob", default="checkpoints/fold_*.pt")
    p.add_argument("--min-agree", type=int, default=9)
    p.add_argument("--min-avg-prob", type=float, default=0.90)
    p.add_argument("--apply", action="store_true", help="Write exclusions into background_meta.json")
    p.add_argument("--json-out", default=None)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cache_dir = Path(args.cache_dir)
    meta_path = cache_dir / "background_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found; run negative_data.py --prepare first")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    ckpts = sorted(glob.glob(args.checkpoint_glob))
    if not ckpts:
        raise FileNotFoundError(
            f"No 19-class baseline checkpoints matched {args.checkpoint_glob}; cannot screen."
        )
    windows_dir = cache_dir / "windows_3s_16k"
    paths = [windows_dir / f"bg_{i:04d}.wav" for i in range(int(meta["num_windows"]))]
    feature = LogMelFeature()
    xs = torch.stack([load_wav_pcm16(p) for p in paths])
    feats = []
    with torch.no_grad():
        for i in range(0, len(xs), 64):
            feats.append(feature(xs[i : i + 64]))
        feats = torch.cat(feats)

    probs = []
    for ckpt in ckpts:
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        tau = float(payload.get("tau", 1.0))
        n_cls = int(payload.get("num_classes", len(payload.get("labels", [])) or 19))
        model = BCResNets(int(round(tau * 8)), num_classes=n_cls).eval()
        model.load_state_dict(payload["model_state_dict"])
        out = []
        with torch.no_grad():
            for i in range(0, len(feats), 64):
                out.append(torch.softmax(model(feats[i : i + 64]), dim=-1))
        probs.append(torch.cat(out).numpy())
    probs = np.stack(probs, axis=0)  # [num_models, num_windows, num_classes]
    avg = probs.mean(axis=0)
    avg_prob = avg.max(axis=1)
    avg_cls = avg.argmax(axis=1)
    agree = (probs.argmax(axis=2) == avg_cls[None, :]).sum(axis=0)
    flagged = np.where((avg_prob >= args.min_avg_prob) & (agree >= args.min_agree))[0].tolist()

    result: Dict[str, object] = {
        "screen_method": (
            "11 preserved 19-class LOSO fold models; window flagged only if >=min_agree models "
            "predict the same command and mean softmax probability >= min_avg_prob. "
            "This is a conservative command-phrase screen, not speech recognition/transcription."
        ),
        "num_models": len(ckpts),
        "num_windows": int(len(paths)),
        "min_agree": int(args.min_agree),
        "min_avg_prob": float(args.min_avg_prob),
        "flagged_window_indices": flagged,
        "flagged_count": len(flagged),
        "max_avg_command_prob": float(avg_prob.max()),
        "median_avg_command_prob": float(np.median(avg_prob)),
        "note": (
            "No automatic screen can prove the absence of all spoken command phrases. "
            "The recording was treated as an environmental-noise recording; any quiet non-command "
            "background voices, if present, remain part of the real-background class."
        ),
    }
    if args.apply:
        update_excluded_windows(
            cache_dir,
            flagged,
            reason=(
                f"Command-phrase screen: 19-class baseline ensemble (>= {args.min_agree}/"
                f"{len(ckpts)} models agreeing, avg prob >= {args.min_avg_prob}); "
                f"flagged={len(flagged)}"
            ),
        )
        result["applied"] = True
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
