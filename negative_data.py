#!/usr/bin/env python3
"""Negative / background-noise data pipeline for the 20-class KWS task.

Class 19 (``20_No_Command``) combines:

* real background-noise windows cut from a single 67 min recording
  (``data/NeuroOP_Geräusche_echt_241111.m4a``), decoded once with GStreamer to
  a cached 16 kHz mono PCM16 WAV and cut into 1,345 non-overlapping 3.0 s
  windows, and
* deterministic synthetic Gaussian white/pink (optionally brown) noise at
  several very low RMS levels.

Training and inference never decode the M4A file: ``soundfile`` reads the
cached PCM16 windows.  The M4A -> WAV preprocessing is explicit and fails loudly
with a clear error if GStreamer or the source file is missing.

Splits
------
Real-noise windows are split deterministically by a SHA-256 hash of
``"<salt>:split:window:<index>"`` into train (~70 %), validation (~10 %) and
held-out evaluation (~20 %) pools.  Synthetic items are generated separately
per pool.  The three pools are disjoint, fixed across all LOSO folds, and the
validation/held-out pools are never used for training (including command-noise
augmentation, which only draws from the train pool).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

SR = 16000
TARGET_SAMPLES = 48000
NO_COMMAND_INDEX = 19
NO_COMMAND_LABEL = "20_No_Command"

DEFAULT_SOURCE = "data/NeuroOP_Geräusche_echt_241111.m4a"
DEFAULT_CACHE_DIR = "data/noise_cache"
DEFAULT_SPLIT_SALT = "kws20-noise-split-v1"
DEFAULT_SPLIT_FRACTIONS = (0.70, 0.10, 0.20)  # train, val, eval (rest)
DEFAULT_SYNTHETIC_TYPES = ("white", "pink")
DEFAULT_SYNTHETIC_RMS_LEVELS_DB = (-75.0, -70.0, -65.0, -60.0, -55.0, -50.0, -45.0, -40.0, -35.0)


def _hash_fraction(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _hash_int(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def load_wav_pcm16(path: os.PathLike | str, target_samples: int = TARGET_SAMPLES) -> torch.Tensor:
    """Load a WAV as float32 mono PCM16 (int16 / 32768.0)."""
    data, sr = sf.read(str(path), dtype="int16", always_2d=False)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr} Hz")
    if data.ndim > 1:
        data = data[:, 0]
    x = torch.from_numpy(np.asarray(data, dtype=np.float32) / 32768.0)
    if x.numel() < target_samples:
        x = F.pad(x, (0, target_samples - x.numel()))
    elif x.numel() > target_samples:
        x = x[:target_samples]
    return x.contiguous()


def _gst_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def decode_m4a_to_wav(source: os.PathLike | str, output_wav: os.PathLike | str) -> None:
    """Decode the M4A source with GStreamer to 16 kHz mono PCM16 WAV."""
    source = Path(source)
    output_wav = Path(output_wav)
    if not source.is_file():
        raise FileNotFoundError(f"Background-noise source not found: {source}")
    gst = shutil.which("gst-launch-1.0")
    if gst is None:
        raise RuntimeError(
            "gst-launch-1.0 not found. Cannot decode the .m4a background recording; "
            "install GStreamer or supply a cached 16 kHz mono PCM16 WAV."
        )
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_wav.with_suffix(".tmp.wav")
    if tmp_path.exists():
        tmp_path.unlink()
    pipeline = (
        f"filesrc location={_gst_quote(str(source))} ! qtdemux ! avdec_aac ! "
        f"audioconvert ! audioresample ! "
        f"audio/x-raw,format=S16LE,rate={SR},channels=1 ! wavenc ! "
        f"filesink location={_gst_quote(str(tmp_path))}"
    )
    import shlex

    proc = subprocess.run([gst, "-q", *shlex.split(pipeline)], capture_output=True, text=True)
    if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size < 44:
        detail = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"GStreamer decoding failed (exit {proc.returncode}) for {source}.\n"
            f"Command: {gst} -q {pipeline}\n{detail[-3000:]}"
        )
    try:
        info = sf.info(str(tmp_path))
        if info.samplerate != SR or info.channels != 1 or info.subtype != "PCM_16":
            raise RuntimeError(
                f"Decoded audio has unexpected format: sr={info.samplerate}, "
                f"channels={info.channels}, subtype={info.subtype}"
            )
        if info.frames < TARGET_SAMPLES:
            raise RuntimeError(
                f"Decoded background audio is too short: {info.frames} frames"
            )
        os.replace(tmp_path, output_wav)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def prepare_background_cache(
    cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR,
    source: os.PathLike | str = DEFAULT_SOURCE,
    force: bool = False,
    windows_dir_name: str = "windows_3s_16k",
) -> Dict[str, object]:
    """Decode the M4A once and cache non-overlapping 3 s PCM16 windows.

    The function is idempotent.  Existing cached windows are reused unless
    ``force`` is true.  Returns the metadata dictionary stored in
    ``background_meta.json``.
    """
    cache_dir = Path(cache_dir)
    decoded_path = cache_dir / "background_16k_mono_pcm16.wav"
    windows_dir = cache_dir / windows_dir_name
    meta_path = cache_dir / "background_meta.json"
    source = Path(source)

    if not force and decoded_path.is_file():
        if meta_path.is_file():
            try:
                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                expected = [windows_dir / f"bg_{i:04d}.wav" for i in range(int(meta["num_windows"]))]
                if all(p.is_file() for p in expected):
                    return meta
            except Exception:
                pass
    if force and decoded_path.exists():
        decoded_path.unlink()
    if not decoded_path.is_file():
        print(f"[noise] decoding {source} -> {decoded_path} with GStreamer ...")
        decode_m4a_to_wav(source, decoded_path)
    info = sf.info(str(decoded_path))
    if info.samplerate != SR or info.channels != 1 or info.subtype != "PCM_16":
        raise RuntimeError(
            f"Cached background WAV has unexpected format: sr={info.samplerate}, "
            f"channels={info.channels}, subtype={info.subtype}"
        )
    n_windows = int(info.frames // TARGET_SAMPLES)
    if n_windows <= 0:
        raise RuntimeError(f"Decoded background audio has no complete 3 s windows ({info.frames} frames)")

    data, sr = sf.read(str(decoded_path), dtype="int16", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    assert sr == SR

    if force and windows_dir.exists():
        shutil.rmtree(windows_dir)
    windows_dir.mkdir(parents=True, exist_ok=True)
    windows_meta: List[Dict[str, object]] = []
    rms_values: List[float] = []
    for i in range(n_windows):
        start = i * TARGET_SAMPLES
        seg = np.ascontiguousarray(data[start : start + TARGET_SAMPLES])
        out = windows_dir / f"bg_{i:04d}.wav"
        if force or not out.is_file():
            sf.write(str(out), seg, SR, subtype="PCM_16")
        x = seg.astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(x * x)))
        rms_db = float(20.0 * math.log10(max(rms, 1e-12)))
        rms_values.append(rms_db)
        windows_meta.append(
            {
                "index": i,
                "file": f"{windows_dir_name}/{out.name}",
                "start_sample": start,
                "end_sample": start + TARGET_SAMPLES,
                "rms_dbfs": rms_db,
            }
        )
    rms_arr = np.asarray(rms_values, dtype=np.float64)
    meta: Dict[str, object] = {
        "source_m4a": str(source),
        "source_m4a_size_bytes": int(source.stat().st_size) if source.is_file() else None,
        "decoded_cache_wav": str(decoded_path),
        "decoded_cache_size_bytes": int(decoded_path.stat().st_size),
        "sample_rate": SR,
        "channels": 1,
        "subtype": "PCM_16",
        "decoded_frames": int(info.frames),
        "decoded_duration_s": float(info.frames / SR),
        "num_windows": n_windows,
        "window_samples": TARGET_SAMPLES,
        "window_duration_s": TARGET_SAMPLES / SR,
        "non_overlapping": True,
        "used_samples": n_windows * TARGET_SAMPLES,
        "unused_tail_samples": int(info.frames - n_windows * TARGET_SAMPLES),
        "rms_dbfs_median": float(np.median(rms_arr)),
        "rms_dbfs_min": float(np.min(rms_arr)),
        "rms_dbfs_max": float(np.max(rms_arr)),
        "rms_dbfs_mean": float(np.mean(rms_arr)),
        "windows_dir": str(windows_dir),
        "windows": windows_meta,
        "excluded_windows": [],
        "excluded_reason": None,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[noise] cached {n_windows} non-overlapping 3 s windows with median RMS "
        f"{meta['rms_dbfs_median']:.2f} dBFS"
    )
    return meta


def update_excluded_windows(
    cache_dir: os.PathLike | str, excluded_indices: Sequence[int], reason: str
) -> Dict[str, object]:
    """Record excluded window indices in the cache metadata."""
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "background_meta.json"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    valid = set(range(int(meta["num_windows"])))
    bad = [int(i) for i in excluded_indices if int(i) not in valid]
    if bad:
        raise ValueError(f"Excluded window indices outside 0..{meta['num_windows']-1}: {bad[:10]}")
    meta["excluded_windows"] = sorted({int(i) for i in excluded_indices})
    meta["excluded_reason"] = reason
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def split_real_windows(
    meta: Dict[str, object],
    salt: str = DEFAULT_SPLIT_SALT,
    fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
) -> Dict[str, List[int]]:
    """Deterministic SHA-256 hash-ranked split of real background window indices.

    Each non-excluded window is ranked by SHA-256('<salt>:split:window:<i>').
    The lowest 70 % of the hash ranking go to train, the next 10 % to
    validation and the remaining 20 % to held-out evaluation.  This gives
    exact target proportions while remaining deterministic and independent of
    order/platform.
    """
    train_frac = float(fractions[0])
    val_frac = float(fractions[1])
    if not (0.0 < train_frac < 1.0) or not (0.0 < val_frac < 1.0) or train_frac + val_frac >= 1.0:
        raise ValueError(f"Invalid split fractions: {fractions}")
    excluded = {int(i) for i in meta.get("excluded_windows", [])}
    available = [i for i in range(int(meta["num_windows"])) if i not in excluded]
    ranked = sorted(
        available,
        key=lambda i: hashlib.sha256(f"{salt}:split:window:{i}".encode("utf-8")).hexdigest(),
    )
    n_total = len(ranked)
    n_train = int(round(n_total * train_frac))
    n_val = int(round(n_total * val_frac))
    pools: Dict[str, List[int]] = {
        "train": sorted(ranked[:n_train]),
        "val": sorted(ranked[n_train : n_train + n_val]),
        "eval": sorted(ranked[n_train + n_val :]),
    }
    # Defensive disjointness checks
    s_tr, s_va, s_ev = set(pools["train"]), set(pools["val"]), set(pools["eval"])
    assert not (s_tr & s_va) and not (s_tr & s_ev) and not (s_va & s_ev)
    return pools


@dataclass
class NegativeItem:
    id: str
    split: str  # train / val / eval
    source: str  # real_bg / synthetic
    kind: str  # real_bg / white / pink / brown
    window_index: Optional[int] = None
    synth_index: Optional[int] = None
    rms_db: Optional[float] = None
    path: Optional[str] = None
    eval_gain_db: float = 0.0
    eval_seed: Optional[int] = None

    def relative_path(self) -> str:
        if self.source == "real_bg":
            return f"noise/real_bg/bg_{int(self.window_index):04d}.wav"
        return f"noise/synthetic_{self.kind}/{self.id}.wav"


def make_synthetic_noise(
    kind: str,
    rms_db: float,
    seed: int,
    n_samples: int = TARGET_SAMPLES,
) -> torch.Tensor:
    """Deterministic Gaussian white/pink/brown noise at a specified RMS level.

    Output is mono float32 in the same PCM16/32768 scale, zero-mean, scaled to
    ``rms_db`` dBFS.  The maximum default level (-35 dBFS) keeps peaks well
    below full scale, so no clipping is applied or needed.
    """
    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal(n_samples).astype(np.float64)
    if kind == "white":
        x = white
    else:
        if kind not in ("pink", "brown"):
            raise ValueError(f"Unknown synthetic noise kind: {kind}")
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / SR)
        freqs[0] = freqs[1] if len(freqs) > 1 else 1.0
        if kind == "pink":
            shaping = 1.0 / np.sqrt(freqs)
        else:
            shaping = 1.0 / freqs
        shaping[0] = 0.0
        x = np.fft.irfft(spec * shaping, n=n_samples).astype(np.float64)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x * x)))
    if not np.isfinite(rms) or rms <= 0:
        raise RuntimeError(f"Invalid synthetic noise RMS for kind={kind}")
    target_rms = 10.0 ** (float(rms_db) / 20.0)
    x = x * (target_rms / rms)
    peak = float(np.max(np.abs(x)))
    if not np.all(np.isfinite(x)):
        raise RuntimeError(f"Non-finite synthetic noise generated for kind={kind}")
    if peak >= 1.0:
        raise RuntimeError(f"Synthetic noise would exceed full scale: peak={peak:.4f}")
    return torch.from_numpy(x.astype(np.float32)).contiguous()


@dataclass
class NegativePools:
    cache_dir: Path
    meta: Dict[str, object]
    salt: str
    split_fractions: Tuple[float, float, float]
    real_mix_fraction: float
    synthetic_types: Tuple[str, ...]
    synthetic_rms_levels_db: Tuple[float, ...]
    seed: int
    gain_min_db: float
    gain_max_db: float
    train: List[NegativeItem] = field(default_factory=list)
    val: List[NegativeItem] = field(default_factory=list)
    eval: List[NegativeItem] = field(default_factory=list)
    real_split_indices: Dict[str, List[int]] = field(default_factory=dict)

    @property
    def all_items(self) -> List[NegativeItem]:
        return self.train + self.val + self.eval

    def waveform(self, item: NegativeItem, epoch: int = 0, training: bool = False) -> torch.Tensor:
        if item.source == "real_bg":
            x = load_wav_pcm16(item.path, TARGET_SAMPLES)
            if training:
                # Deterministic per (seed, epoch, item) random attenuation.
                h = _hash_fraction(f"{self.seed}:train-gain:{epoch}:{item.id}")
                gain_db = self.gain_min_db + h * (self.gain_max_db - self.gain_min_db)
            else:
                gain_db = float(item.eval_gain_db)
            return (x * float(10.0 ** (gain_db / 20.0))).clamp(-1.0, 1.0).contiguous()
        if training:
            seed = _hash_int(f"{self.seed}:synth-train:{epoch}:{item.id}")
            rms_db = float(item.rms_db) if item.rms_db is not None else 0.0
            # For training synthetic items vary the level slightly around the
            # configured low-level profile while staying in the configured range.
            return make_synthetic_noise(item.kind, rms_db, seed, TARGET_SAMPLES)
        seed = int(item.eval_seed) if item.eval_seed is not None else _hash_int(
            f"{self.seed}:{self.salt}:eval:{item.id}"
        )
        rms_db = float(item.rms_db) if item.rms_db is not None else 0.0
        return make_synthetic_noise(item.kind, rms_db, seed, TARGET_SAMPLES)

    def summary(self) -> Dict[str, object]:
        def counts(items: Sequence[NegativeItem]) -> Dict[str, int]:
            out: Dict[str, int] = {}
            for it in items:
                out[it.kind] = out.get(it.kind, 0) + 1
            return out

        by_split = {}
        for split_name, items in (("train", self.train), ("val", self.val), ("eval", self.eval)):
            by_split[split_name] = {
                "total": len(items),
                "real_bg": sum(1 for it in items if it.source == "real_bg"),
                "synthetic": sum(1 for it in items if it.source == "synthetic"),
                "by_kind": counts(items),
                "real_windows": len(self.real_split_indices.get(split_name, [])),
            }
        sets = {k: set(self.real_split_indices.get(k, [])) for k in ("train", "val", "eval")}
        return {
            "cache_dir": str(self.cache_dir),
            "source_m4a": self.meta.get("source_m4a"),
            "decoded_cache_wav": self.meta.get("decoded_cache_wav"),
            "decoded_duration_s": self.meta.get("decoded_duration_s"),
            "num_real_windows_total": self.meta.get("num_windows"),
            "num_real_windows_excluded": len(self.meta.get("excluded_windows", [])),
            "excluded_windows": self.meta.get("excluded_windows", []),
            "excluded_reason": self.meta.get("excluded_reason"),
            "real_window_rms_dbfs_median": self.meta.get("rms_dbfs_median"),
            "real_window_rms_dbfs_min": self.meta.get("rms_dbfs_min"),
            "real_window_rms_dbfs_max": self.meta.get("rms_dbfs_max"),
            "split_rule": (
                "Deterministic SHA-256 hash-ranked split: windows ordered by "
                "SHA-256('<salt>:split:window:<index>'); lowest train_frac go to train, "
                "next val_frac to validation, remaining to held-out evaluation. "
                "Synthetic pool counts are derived from each real pool at the configured real mix."
            ),
            "split_salt": self.salt,
            "split_fractions": {
                "train": self.split_fractions[0],
                "val": self.split_fractions[1],
                "eval": self.split_fractions[2],
            },
            "fixed_across_loso_folds": True,
            "heldout_and_val_never_used_for_training": True,
            "disjoint_real_pools_verified": bool(
                not (sets["train"] & sets["val"])
                and not (sets["train"] & sets["eval"])
                and not (sets["val"] & sets["eval"])
            ),
            "real_mix_fraction": self.real_mix_fraction,
            "synthetic_types": list(self.synthetic_types),
            "synthetic_rms_levels_db": list(self.synthetic_rms_levels_db),
            "real_noise_gain_range_db": [self.gain_min_db, self.gain_max_db],
            "real_noise_gain_policy": (
                "Training real-noise draws use deterministic per-(seed,epoch,item) uniform gain "
                "in the configured dB range; validation/held-out items use a fixed deterministic "
                "per-window gain in the same range (fixed across folds)."
            ),
            "synthetic_seed_policy": (
                "Evaluation synthetic clips are generated deterministically from (seed, salt, item id) "
                "and fixed across folds; training synthetic draws vary deterministically by epoch/item id."
            ),
            "pools": by_split,
            "seed": self.seed,
        }


def build_negative_pools(
    cache_dir: os.PathLike | str = DEFAULT_CACHE_DIR,
    salt: str = DEFAULT_SPLIT_SALT,
    split_fractions: Sequence[float] = DEFAULT_SPLIT_FRACTIONS,
    real_mix_fraction: float = 0.55,
    synthetic_types: Sequence[str] = DEFAULT_SYNTHETIC_TYPES,
    synthetic_rms_levels_db: Sequence[float] = DEFAULT_SYNTHETIC_RMS_LEVELS_DB,
    seed: int = 42,
    gain_min_db: float = -30.0,
    gain_max_db: float = 0.0,
) -> NegativePools:
    """Build fixed train/val/eval negative pools from cached real windows."""
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "background_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Noise cache metadata not found: {meta_path}. Run `python negative_data.py --prepare` first."
        )
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    if not (0.0 < real_mix_fraction < 1.0):
        raise ValueError(f"real_mix_fraction must be in (0,1), got {real_mix_fraction}")
    types = tuple(synthetic_types)
    if not types:
        raise ValueError("At least one synthetic noise type is required")
    levels = tuple(float(v) for v in synthetic_rms_levels_db)
    if not levels:
        raise ValueError("At least one synthetic RMS level is required")
    if gain_min_db > gain_max_db:
        raise ValueError("gain_min_db must be <= gain_max_db")
    fractions = tuple(float(v) for v in split_fractions)
    assert len(fractions) == 3

    real_split = split_real_windows(meta, salt=salt, fractions=fractions)
    windows_dir = cache_dir / str(meta.get("windows_dir", "windows_3s_16k"))
    # The windows_dir field in metadata may be relative or absolute.  Prefer the
    # cache-relative path so a moved repository still works.
    candidates_dir = cache_dir / "windows_3s_16k"
    if candidates_dir.is_dir() and all(
        (candidates_dir / f"bg_{i:04d}.wav").is_file()
        for split_name in ("train", "val", "eval")
        for i in real_split[split_name][:1]
    ):
        windows_dir = candidates_dir

    pools = NegativePools(
        cache_dir=cache_dir,
        meta=meta,
        salt=salt,
        split_fractions=(fractions[0], fractions[1], fractions[2]),
        real_mix_fraction=float(real_mix_fraction),
        synthetic_types=types,
        synthetic_rms_levels_db=levels,
        seed=int(seed),
        gain_min_db=float(gain_min_db),
        gain_max_db=float(gain_max_db),
        real_split_indices=real_split,
    )

    for split_name in ("train", "val", "eval"):
        items: List[NegativeItem] = []
        for win_idx in real_split[split_name]:
            p = windows_dir / f"bg_{win_idx:04d}.wav"
            if not p.is_file():
                raise FileNotFoundError(f"Cached noise window missing: {p}")
            g_frac = _hash_fraction(f"{seed}:{salt}:gain:{split_name}:{win_idx}")
            gain_db = gain_min_db + g_frac * (gain_max_db - gain_min_db)
            items.append(
                NegativeItem(
                    id=f"real_{split_name}_{win_idx:04d}",
                    split=split_name,
                    source="real_bg",
                    kind="real_bg",
                    window_index=int(win_idx),
                    path=str(p),
                    eval_gain_db=float(gain_db),
                )
            )
        n_real = len(real_split[split_name])
        n_synth = int(round(n_real * (1.0 - real_mix_fraction) / real_mix_fraction)) if n_real > 0 else 0
        for j in range(n_synth):
            kind = types[j % len(types)]
            rms_db = levels[(j // len(types)) % len(levels)]
            # Cycle also through levels per type so all kinds get all levels
            # as evenly as possible.
            rms_db = levels[j % len(levels)]
            item_id = f"synth_{split_name}_{j:04d}"
            item = NegativeItem(
                id=item_id,
                split=split_name,
                source="synthetic",
                kind=kind,
                synth_index=j,
                rms_db=float(rms_db),
                eval_seed=_hash_int(f"{seed}:{salt}:synthetic:{split_name}:{j}"),
            )
            items.append(item)
        setattr(pools, split_name, items)
    return pools


def limit_pools_for_smoke(pools: NegativePools, per_split: int = 8) -> NegativePools:
    """Return a copy of pools with small per-split subsets (metadata stays full).

    Only used by ``train_custom.py --smoke-test`` so the smoke test stays fast;
    the full split metadata is still validated first.
    """
    import copy

    p = copy.copy(pools)
    for split_name in ("train", "val", "eval"):
        items = getattr(pools, split_name)
        if not items:
            setattr(p, split_name, [])
            continue
        real = [it for it in items if it.source == "real_bg"]
        synth = [it for it in items if it.source == "synthetic"]
        n_real = min(len(real), max(1, int(round(per_split * pools.real_mix_fraction))))
        n_synth = min(len(synth), max(1, per_split - n_real))
        # Spread deterministic picks across the pool.
        def pick(lst, n):
            if n >= len(lst):
                return list(lst)
            idxs = np.linspace(0, len(lst) - 1, n).round().astype(int)
            return [lst[int(i)] for i in dict.fromkeys(idxs.tolist())]

        setattr(p, split_name, pick(real, n_real) + pick(synth, n_synth))
    return p


class BackgroundAugmenter:
    """Draws command-class augmentation noise ONLY from the train noise pool."""

    def __init__(self, pools: NegativePools, real_prob: float = 0.75):
        self.pools = pools
        self.real_prob = float(real_prob)
        self.real_items = [it for it in pools.train if it.source == "real_bg"]
        self.synth_items = [it for it in pools.train if it.source == "synthetic"]

    def sample(self, rng: np.random.Generator, epoch: int) -> torch.Tensor:
        use_real = (not self.synth_items) or (
            bool(self.real_items) and rng.random() < self.real_prob
        )
        items = self.real_items if use_real else self.synth_items
        idx = int(rng.integers(0, len(items)))
        wave = self.pools.waveform(items[idx], epoch=epoch, training=True)
        # Random circular shift of the background window so repeated draws vary.
        shift = int(rng.integers(0, wave.numel()))
        if shift:
            wave = torch.roll(wave, shifts=shift)
        return wave


def _write_split_csv(meta: Dict[str, object], pools: NegativePools, path: Path) -> None:
    import csv

    assignment = {}
    for split_name in ("train", "val", "eval"):
        for idx in pools.real_split_indices.get(split_name, []):
            assignment[int(idx)] = split_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["window_index", "split", "rms_dbfs", "excluded"])
        excluded = {int(i) for i in meta.get("excluded_windows", [])}
        for w in meta["windows"]:
            i = int(w["index"])
            writer.writerow(
                [i, assignment.get(i, "excluded") if i not in excluded else "excluded", w["rms_dbfs"], int(i in excluded)]
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true", help="Decode M4A and cache 3 s windows")
    p.add_argument("--force", action="store_true", help="Recreate decoded cache and windows")
    p.add_argument("--source", default=DEFAULT_SOURCE)
    p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    p.add_argument("--split-salt", default=DEFAULT_SPLIT_SALT)
    p.add_argument("--real-mix-fraction", type=float, default=0.55)
    p.add_argument("--synthetic-types", default="white,pink")
    p.add_argument("--synthetic-rms-levels-db", default=",".join(str(v) for v in DEFAULT_SYNTHETIC_RMS_LEVELS_DB))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--real-noise-gain-min-db", type=float, default=-30.0)
    p.add_argument("--real-noise-gain-max-db", type=float, default=0.0)
    p.add_argument("--json-out", default=None, help="Write pool summary JSON")
    p.add_argument("--split-csv-out", default=None, help="Write per-window split CSV")
    p.add_argument("--verify-only", action="store_true", help="Only load/verify cached pools")
    args = p.parse_args(argv)

    if args.prepare or args.force or args.verify_only:
        meta = prepare_background_cache(args.cache_dir, args.source, force=args.force)
    else:
        meta_path = Path(args.cache_dir) / "background_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"{meta_path} not found; pass --prepare to decode the M4A recording."
            )
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    pools = build_negative_pools(
        cache_dir=args.cache_dir,
        salt=args.split_salt,
        real_mix_fraction=args.real_mix_fraction,
        synthetic_types=args.synthetic_types.split(","),
        synthetic_rms_levels_db=[float(v) for v in args.synthetic_rms_levels_db.split(",")],
        seed=args.seed,
        gain_min_db=args.real_noise_gain_min_db,
        gain_max_db=args.real_noise_gain_max_db,
    )
    summary = pools.summary()
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    if args.split_csv_out:
        _write_split_csv(meta, pools, Path(args.split_csv_out))
    print(json.dumps(summary["pools"], indent=2))
    print(f"Disjoint real pools verified: {summary['disjoint_real_pools_verified']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
