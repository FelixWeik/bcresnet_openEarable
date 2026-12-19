"""Dataset, audio loading and feature extraction for the German 19-command KWS task.

All audio is decoded with soundfile (torchaudio's decoders are unavailable in the
target environment).  Log-mel features intentionally mirror ``utils.LogMel``:

    sample_rate=16000, n_fft=512, win_length=480, hop_length=160,
    n_mels=40, power=2.0, torchaudio defaults (center=True, reflect padding),
    log(mel + 1e-6).

For 3.000 s of 16 kHz audio this produces a [1, 40, 301] tensor.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

SR = 16000
TARGET_SAMPLES = 48000  # exactly 3.000 s
N_FFT = 512
WIN_LENGTH = 480
HOP_LENGTH = 160
N_MELS = 40
LOG_EPS = 1e-6
N_FRAMES = 301  # 1 + TARGET_SAMPLES // HOP_LENGTH


@dataclass
class Sample:
    relative_path: str
    path: Path
    command: str
    label: int
    variation: str
    speaker: str


@dataclass
class AugmentConfig:
    enabled: bool = True
    time_shift_s: float = 0.15
    gain_min: float = 0.85
    gain_max: float = 1.15
    speed_min: float = 0.95
    speed_max: float = 1.05
    specaugment: bool = True
    specaug_prob: float = 0.25
    freq_mask_param: int = 2
    time_mask_param: int = 10
    freq_mask_num: int = 1
    time_mask_num: int = 1
    noise_prob: float = 0.5
    noise_max_amp: float = 0.10
    # None -> fill masked bins with the per-utterance mean log-mel value.
    # Filling with 0 on raw log-mel features injects an unnaturally loud band
    # (silence is around -13.8), which slows training substantially.
    specaug_fill: Optional[float] = None


def discover_samples(data_dir: os.PathLike | str) -> Tuple[List[str], List[Sample]]:
    """Discover WAV files and deterministically build the class mapping.

    Class labels are the sorted top-level directories (``01_Trigger photo`` ->
    index 0, ..., ``19_Video off`` -> index 18).  Phrase-variation directories
    are never treated as classes.  Speaker ID is the WAV filename stem.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    class_dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)
    labels = [p.name for p in class_dirs]
    if len(labels) != 19:
        raise ValueError(f"Expected 19 command folders, found {len(labels)}: {labels}")

    samples: List[Sample] = []
    for class_idx, class_dir in enumerate(class_dirs):
        wavs = sorted(class_dir.rglob("*.wav"), key=lambda p: p.as_posix())
        if not wavs:
            raise ValueError(f"No WAV files found for class {class_dir.name}")
        for wav in wavs:
            rel = wav.relative_to(root)
            if len(rel.parts) != 3:
                raise ValueError(
                    f"Unexpected folder structure (expected <command>/<variation>/<speaker>.wav): {rel}"
                )
            variation = rel.parts[1]
            speaker = wav.stem
            samples.append(
                Sample(
                    relative_path=rel.as_posix(),
                    path=wav,
                    command=class_dir.name,
                    label=class_idx,
                    variation=variation,
                    speaker=speaker,
                )
            )
    # deterministic globally sorted order
    samples.sort(key=lambda s: (s.label, s.relative_path))
    return labels, samples


def validate_dataset(
    data_dir: os.PathLike | str,
    labels: Sequence[str],
    samples: Sequence[Sample],
    manifest_path: Optional[os.PathLike | str] = None,
) -> Dict[str, object]:
    """Validate class ordering, file format, lengths and speaker IDs."""
    root = Path(data_dir)
    errors: List[str] = []

    if list(labels) != sorted(labels):
        errors.append("Labels are not sorted.")
    if len(labels) != 19:
        errors.append(f"Expected 19 classes, got {len(labels)}.")

    expected_files = 1450
    if len(samples) != expected_files:
        errors.append(f"Expected {expected_files} WAV files, got {len(samples)}.")

    speakers = sorted({s.speaker for s in samples})
    if len(speakers) != 11:
        errors.append(f"Expected 11 speakers, got {len(speakers)}: {speakers}")

    bad_format: List[str] = []
    bad_len: List[str] = []
    for s in samples:
        info = sf.info(str(s.path))
        if info.samplerate != SR or info.channels != 1 or info.subtype != "PCM_16":
            bad_format.append(
                f"{s.relative_path}: sr={info.samplerate}, ch={info.channels}, subtype={info.subtype}"
            )
        if info.frames != TARGET_SAMPLES:
            bad_len.append(f"{s.relative_path}: {info.frames} samples")
    if bad_format:
        errors.append(f"{len(bad_format)} files have unexpected format; first: {bad_format[0]}")
    if bad_len:
        errors.append(f"{len(bad_len)} files have unexpected length; first: {bad_len[0]}")

    manifest_rows = None
    if manifest_path is not None and Path(manifest_path).is_file():
        import csv

        with open(manifest_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        manifest_rows = len(rows)
        manifest_paths = {r["relative_path"] for r in rows}
        dataset_paths = {s.relative_path for s in samples}
        if manifest_paths != dataset_paths:
            missing = sorted(dataset_paths - manifest_paths)[:3]
            extra = sorted(manifest_paths - dataset_paths)[:3]
            errors.append(
                f"Manifest/file mismatch: {len(dataset_paths - manifest_paths)} missing from manifest "
                f"{missing}, {len(manifest_paths - dataset_paths)} extra {extra}"
            )
        # Check manifest speaker/command agree with filename/folder-derived values
        by_path = {s.relative_path: s for s in samples}
        mismatches = 0
        for r in rows:
            s = by_path.get(r["relative_path"])
            if s and (r["speaker"] != s.speaker or r["command"] != s.command):
                mismatches += 1
        if mismatches:
            errors.append(f"{mismatches} manifest rows disagree with folder/speaker stem metadata.")

    summary: Dict[str, object] = {
        "data_dir": str(root),
        "num_files": len(samples),
        "num_classes": len(labels),
        "num_speakers": len(speakers),
        "speakers": speakers,
        "labels": list(labels),
        "sample_rate": SR,
        "samples_per_file": TARGET_SAMPLES,
        "duration_s": TARGET_SAMPLES / SR,
        "manifest_rows": manifest_rows,
        "valid": not errors,
        "errors": errors,
    }
    if errors:
        raise ValueError("Dataset validation failed:\n  - " + "\n  - ".join(errors))
    return summary


def load_wav_pcm16(path: os.PathLike | str, target_samples: int = TARGET_SAMPLES) -> torch.Tensor:
    """Load a WAV file as normalized float32 mono PCM16 (int16 / 32768.0)."""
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


class LogMelFeature(torch.nn.Module):
    """Training-time log-mel frontend identical to utils.LogMel."""

    def __init__(
        self,
        sample_rate: int = SR,
        n_fft: int = N_FFT,
        win_length: int = WIN_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
    ):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # Accept [T] or [B, T] or [B, 1, T]; return [B, 1, 40, 301]
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        return torch.log(self.mel(waveform) + LOG_EPS)


def waveform_augment(
    x: torch.Tensor,
    rng: np.random.Generator,
    cfg: AugmentConfig,
    noise_bank: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """Light, non-destructive waveform augmentation for 3 s clips.

    Speed perturbation uses linear resampling (which changes both tempo and
    pitch slightly), then crops/pads back to the fixed 3 s length.  Speech in
    this dataset sits near the centre of the 3 s window, so +-10 % speed and
    +-0.2 s shifts do not clip the utterance.
    """
    if not cfg.enabled:
        return x
    T = x.numel()

    # Speed / pitch perturbation (simple resampling, no codec dependency)
    if cfg.speed_max > cfg.speed_min:
        speed = float(rng.uniform(cfg.speed_min, cfg.speed_max))
        new_len = max(8, int(round(T / speed)))
        y = F.interpolate(
            x.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
        ).view(-1)
        if y.numel() >= T:
            y = y[:T]
        else:
            y = F.pad(y, (0, T - y.numel()))
        x = y

    # Random time shift within the 3 s window (zero-padded, no wrap-around)
    max_shift = int(round(cfg.time_shift_s * SR))
    if max_shift > 0:
        shift = int(rng.integers(-max_shift, max_shift + 1))
        if shift > 0:
            x = torch.cat([torch.zeros(shift, dtype=x.dtype), x[:-shift]])
        elif shift < 0:
            x = torch.cat([x[-shift:], torch.zeros(-shift, dtype=x.dtype)])

    # Optional background noise mixing
    if noise_bank and rng.random() < cfg.noise_prob:
        noise = noise_bank[int(rng.integers(0, len(noise_bank)))]
        if noise.numel() < T:
            reps = int(np.ceil(T / noise.numel()))
            noise = noise.repeat(reps)[:T]
        start = int(rng.integers(0, max(1, noise.numel() - T + 1)))
        noise = noise[start : start + T]
        amp = float(rng.uniform(0.0, cfg.noise_max_amp))
        x = x + amp * noise

    # Random gain
    if cfg.gain_max > cfg.gain_min:
        gain = float(rng.uniform(cfg.gain_min, cfg.gain_max))
        x = x * gain

    return torch.clamp(x, -1.0, 1.0)


def spec_augment_feature(
    feat: torch.Tensor,
    rng: np.random.Generator,
    cfg: AugmentConfig,
    mask_value: Optional[float] = None,
) -> torch.Tensor:
    """In-place SpecAugment on a [1, 40, 301] (or [40, 301]) log-mel tensor."""
    x = feat if feat.ndim == 3 else feat.unsqueeze(0)
    _, n_freq, n_time = x.shape
    if mask_value is None:
        mask_value = cfg.specaug_fill
    if mask_value is None:
        # Per-utterance mean is a neutral fill for raw (un-normalized) log-mel;
        # 0 would correspond to a loud spectral band because silence is ~ -13.8.
        mask_value = float(x.mean().item())

    if cfg.freq_mask_num > 0 and cfg.freq_mask_param > 0:
        max_f = min(cfg.freq_mask_param, n_freq)
        for _ in range(cfg.freq_mask_num):
            f = int(rng.integers(0, max_f + 1))
            if f > 0:
                f0 = int(rng.integers(0, n_freq - f + 1))
                x[:, f0 : f0 + f, :] = mask_value

    if cfg.time_mask_num > 0 and cfg.time_mask_param > 0:
        max_t = min(cfg.time_mask_param, n_time)
        for _ in range(cfg.time_mask_num):
            t = int(rng.integers(0, max_t + 1))
            if t > 0:
                t0 = int(rng.integers(0, n_time - t + 1))
                x[:, :, t0 : t0 + t] = mask_value
    return x


def load_noise_bank(noise_dir: Optional[os.PathLike | str]) -> List[torch.Tensor]:
    if not noise_dir:
        return []
    fuel = []
    wavs = sorted(Path(noise_dir).glob("**/*.wav"))
    for p in wavs:
        try:
            fuel.append(load_wav_pcm16(p, target_samples=TARGET_SAMPLES))
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] skipping noise file {p}: {exc}")
    if noise_dir and not fuel:
        raise ValueError(f"No usable WAV noise files found in {noise_dir}")
    return fuel


class KWSWaveDataset(Dataset):
    """Returns (log_mel [1,40,301], label, sample_index)."""

    def __init__(
        self,
        samples: Sequence[Sample],
        augment: bool = False,
        augment_cfg: Optional[AugmentConfig] = None,
        noise_dir: Optional[os.PathLike | str] = None,
        seed: int = 42,
        epoch: int = 0,
        precompute_features: bool = False,
    ):
        self.samples = list(samples)
        self.augment = augment
        self.augment_cfg = augment_cfg or AugmentConfig(enabled=augment)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.noise_bank = load_noise_bank(noise_dir) if augment and noise_dir else []
        self.feature = LogMelFeature()
        # Optionally cache features for validation / test (no augmentation).
        self._cache: Optional[torch.Tensor] = None
        if precompute_features and not augment:
            self._build_cache()

    def _build_cache(self) -> None:
        feats = []
        with torch.no_grad():
            for s in self.samples:
                x = load_wav_pcm16(s.path)
                feats.append(self.feature(x.unsqueeze(0)).squeeze(0))
        self._cache = torch.stack(feats, dim=0) if feats else torch.empty(0, 1, N_MELS, N_FRAMES)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self._cache is not None:
            feat = self._cache[idx]
        else:
            s = self.samples[idx]
            x = load_wav_pcm16(s.path)
            if self.augment:
                rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 97)
                x = waveform_augment(x, rng, self.augment_cfg, self.noise_bank)
                with torch.no_grad():
                    feat = self.feature(x.unsqueeze(0)).squeeze(0)
                if self.augment_cfg.specaugment and rng.random() < self.augment_cfg.specaug_prob:
                    feat = spec_augment_feature(feat, rng, self.augment_cfg)
            else:
                with torch.no_grad():
                    feat = self.feature(x.unsqueeze(0)).squeeze(0)
        return feat, self.samples[idx].label, idx


def deterministic_split_by_hash(
    samples: Sequence[Sample], val_fraction: float, salt: str = "kws19-val-v1"
) -> Tuple[List[Sample], List[Sample]]:
    """Deterministic, non-random sample-level validation split.

    This is used ONLY for checkpoint selection inside each LOSO fold; reported
    evaluation is always on a speaker held out entirely from training.  The
    split is a stable hash of the relative path, so it is reproducible across
    runs/platforms and independent of Python's ``random`` module.
    """
    if val_fraction <= 0:
        return list(samples), []
    train, val = [], []
    for s in samples:
        digest = hashlib.sha256((salt + ":" + s.relative_path).encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(2**64)
        (val if bucket < val_fraction else train).append(s)
    # Guarantee at least one validation item per class if a class is tiny
    present = {s.label for s in val}
    for s in samples:
        if s.label not in present:
            val.append(s)
            present.add(s.label)
    val_paths = {s.relative_path for s in val}
    train = [s for s in samples if s.relative_path not in val_paths]
    return train, val


def limit_samples_per_class(samples: Sequence[Sample], max_per_class: int) -> List[Sample]:
    if not max_per_class or max_per_class <= 0:
        return list(samples)
    counts: Dict[int, int] = {}
    out: List[Sample] = []
    for s in samples:
        c = counts.get(s.label, 0)
        if c < max_per_class:
            out.append(s)
            counts[s.label] = c + 1
    return out
