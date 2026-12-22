"""Dataset, audio loading and feature extraction for the German 19-command KWS task.

The 19 command folders map to indices 0..18; the 20-class pipeline appends
index 19 (``20_No_Command``) from ``negative_data.py``.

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

from augmentations import (
    apply_pitch_shift,
    apply_random_eq,
    apply_rir,
    apply_vtlp_feature,
    load_rir_bank,
)

SR = 16000
TARGET_SAMPLES = 48000  # exactly 3.000 s
N_FFT = 512
WIN_LENGTH = 480
HOP_LENGTH = 160
N_MELS = 40
LOG_EPS = 1e-6
N_FRAMES = 301  # 1 + TARGET_SAMPLES // HOP_LENGTH
NO_COMMAND_LABEL = "20_No_Command"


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
    # New 20-class pipeline: moderate background/synthetic noise augmentation
    # for the 19 command classes, drawing ONLY from the fixed train noise pool.
    bg_aug_prob: float = 0.0
    bg_aug_snr_min_db: float = 5.0
    bg_aug_snr_max_db: float = 20.0
    # None -> fill masked bins with the per-utterance mean log-mel value.
    # Filling with 0 on raw log-mel features injects an unnaturally loud band
    # (silence is around -13.8), which slows training substantially.
    specaug_fill: Optional[float] = None
    # --- Extended augmentation (all disabled by default for compatibility) ---
    # Duration-preserving pitch shift in semitones (on top of speed perturbation).
    pitch_prob: float = 1.0
    pitch_semitones_min: float = 0.0
    pitch_semitones_max: float = 0.0
    # VTLP-style frequency warping on the log-mel feature.
    vtlp_prob: float = 0.0
    vtlp_alpha_min: float = 0.9
    vtlp_alpha_max: float = 1.1
    # Room impulse response convolution (real bank and/or synthetic RIRs).
    rir_prob: float = 0.0
    rir_dir: Optional[str] = None
    rir_real_prob: float = 0.75
    rir_rt60_min: float = 0.1
    rir_rt60_max: float = 0.8
    rir_wet_min: float = 0.15
    rir_wet_max: float = 0.5
    # Random channel EQ (tilt / high-pass / low-pass).
    eq_prob: float = 0.0
    eq_tilt_min_db_per_octave: float = -2.0
    eq_tilt_max_db_per_octave: float = 2.0
    eq_highpass_min_hz: float = 50.0
    eq_highpass_max_hz: float = 300.0
    eq_lowpass_min_hz: float = 3200.0
    eq_lowpass_max_hz: float = 7800.0
    # Feature-level mixup (handled in the training loop with soft targets).
    mixup_alpha: float = 0.0
    mixup_prob: float = 1.0
    # Fraction of command training clips kept completely un-augmented.  This
    # preserves clean examples even when stronger augmentation is enabled.
    # Default 0.0 preserves the legacy v2 augmentation behaviour exactly.
    clean_prob: float = 0.0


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
    rir_bank: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """Configurable waveform augmentation for 3 s clips.

    Speed perturbation uses linear resampling (changes tempo and pitch
    together), optionally followed by an independent duration-preserving pitch
    shift, RIR convolution and channel EQ.  Speech in this dataset sits near
    the centre of the 3 s window, so moderate shifts do not clip the utterance.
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

    # Independent duration-preserving pitch perturbation.
    if cfg.pitch_prob > 0.0 and (
        cfg.pitch_semitones_max > cfg.pitch_semitones_min
        or abs(cfg.pitch_semitones_min) > 1e-6
    ):
        x = apply_pitch_shift(x, rng, cfg)

    # Room impulse response (real bank or synthetic RIRs).
    if cfg.rir_prob > 0.0:
        x = apply_rir(x, rng, cfg, rir_bank)

    # Random channel EQ.
    if cfg.eq_prob > 0.0:
        x = apply_random_eq(x, rng, cfg)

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


def mix_background_at_snr(
    x: torch.Tensor,
    noise: torch.Tensor,
    rng: np.random.Generator,
    cfg: AugmentConfig,
) -> torch.Tensor:
    """Mix a background-noise waveform into a command clip at a moderate SNR.

    SNR is defined relative to the active (non-zero) speech RMS of ``x`` so the
    trailing digital-zero padding does not artificially lower the speech level.
    """
    T = x.numel()
    if noise.numel() < T:
        reps = int(np.ceil(T / noise.numel()))
        noise = noise.repeat(reps)[:T]
    elif noise.numel() > T:
        start = int(rng.integers(0, noise.numel() - T + 1))
        noise = noise[start : start + T]
    active = x[torch.abs(x) > 1e-4]
    speech_rms = float(torch.sqrt(torch.mean(active * active)).item()) if active.numel() > 0 else float(
        torch.sqrt(torch.mean(x * x)).item()
    )
    noise_rms = float(torch.sqrt(torch.mean(noise * noise)).item())
    if speech_rms <= 1e-8 or noise_rms <= 1e-8:
        return x
    snr_db = float(rng.uniform(cfg.bg_aug_snr_min_db, cfg.bg_aug_snr_max_db))
    target_noise_rms = speech_rms / float(10.0 ** (snr_db / 20.0))
    y = x + noise * (target_noise_rms / noise_rms)
    return torch.clamp(y, -1.0, 1.0)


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
        bg_augmenter=None,
        preload_waveforms: bool = False,
    ):
        self.samples = list(samples)
        self.augment = augment
        self.augment_cfg = augment_cfg or AugmentConfig(enabled=augment)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.noise_bank = load_noise_bank(noise_dir) if augment and noise_dir else []
        self.rir_bank = (
            load_rir_bank(self.augment_cfg.rir_dir)
            if augment and self.augment_cfg.rir_prob > 0.0 and self.augment_cfg.rir_dir
            else []
        )
        # BackgroundAugmenter drawing only from the fixed train negative pool.
        self.bg_augmenter = bg_augmenter if augment else None
        self.feature = LogMelFeature()
        # Optional in-memory waveform cache for training (I/O optimisation only;
        # the same deterministic augmentation draws are applied as without it).
        self.preload_waveforms = bool(preload_waveforms and augment)
        self._waveforms: Optional[List[torch.Tensor]] = None
        if self.preload_waveforms:
            self._waveforms = [load_wav_pcm16(s.path) for s in self.samples]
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
            x = (
                self._waveforms[idx].clone()
                if self._waveforms is not None
                else load_wav_pcm16(s.path)
            )
            if self.augment:
                rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx * 97)
                # Keep a configurable fraction of samples clean.  The guard
                # short-circuits when clean_prob == 0, preserving the exact
                # RNG stream of the legacy v2 augmentation recipe.
                keep_clean = (
                    self.augment_cfg.enabled
                    and self.augment_cfg.clean_prob > 0.0
                    and rng.random() < self.augment_cfg.clean_prob
                )
                if not keep_clean:
                    x = waveform_augment(
                        x, rng, self.augment_cfg, self.noise_bank, self.rir_bank
                    )
                    if (
                        self.bg_augmenter is not None
                        and self.augment_cfg.enabled
                        and self.augment_cfg.bg_aug_prob > 0.0
                        and rng.random() < self.augment_cfg.bg_aug_prob
                    ):
                        noise = self.bg_augmenter.sample(rng, self.epoch)
                        x = mix_background_at_snr(x, noise, rng, self.augment_cfg)
                    with torch.no_grad():
                        feat = self.feature(x.unsqueeze(0)).squeeze(0)
                    if self.augment_cfg.vtlp_prob > 0.0:
                        feat = apply_vtlp_feature(feat, rng, self.augment_cfg)
                    if self.augment_cfg.specaugment and rng.random() < self.augment_cfg.specaug_prob:
                        feat = spec_augment_feature(feat, rng, self.augment_cfg)
                else:
                    with torch.no_grad():
                        feat = self.feature(x.unsqueeze(0)).squeeze(0)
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


def deterministic_speaker_split(
    samples: Sequence[Sample],
    val_fraction: float,
    salt: str = "kws19-val-v1",
    explicit_speakers: Optional[Sequence[str]] = None,
) -> Tuple[List[Sample], List[Sample], List[str]]:
    """Deterministic speaker-disjoint train/validation split.

    All samples of a selected validation speaker go to validation, so the
    validation score measures generalization to unseen speakers rather than
    the same-speaker hash split.  Speaker selection is a SHA-256 hash ranking
    of ``"<salt>:val-speaker:<speaker>"``, giving a stable, reproducible set
    independent of sample order.

    Returns ``(train_samples, val_samples, val_speakers)``.
    """
    speakers = sorted({s.speaker for s in samples})
    if not speakers:
        return [], [], []
    if val_fraction <= 0 and not explicit_speakers:
        return list(samples), [], []
    if explicit_speakers:
        requested = [sp.strip() for sp in explicit_speakers if str(sp).strip()]
        unknown = [sp for sp in requested if sp not in speakers]
        if unknown:
            raise ValueError(
                f"Requested validation speaker(s) not present in training pool: {unknown}. "
                f"Available: {speakers}"
            )
        val_speakers = sorted(set(requested))
        if len(val_speakers) >= len(speakers):
            raise ValueError(
                "Speaker validation split must leave at least one training speaker; "
                f"requested val_speakers={val_speakers}, available={speakers}"
            )
    else:
        if len(speakers) < 2:
            raise ValueError(
                "Speaker-grouped validation requires at least 2 speakers in the training pool; "
                f"got {speakers}. Use --val-mode sample or lower --val-fraction."
            )
        n_val = int(round(len(speakers) * float(val_fraction)))
        n_val = max(1, min(len(speakers) - 1, n_val))
        ranked = sorted(
            speakers,
            key=lambda sp: hashlib.sha256(
                f"{salt}:val-speaker:{sp}".encode("utf-8")
            ).hexdigest(),
        )
        val_speakers = sorted(ranked[:n_val])
    val_set = set(val_speakers)
    train = [s for s in samples if s.speaker not in val_set]
    val = [s for s in samples if s.speaker in val_set]
    return train, val, val_speakers


def split_validation_samples(
    samples: Sequence[Sample],
    val_fraction: float,
    mode: str = "speaker",
    salt: str = "kws19-val-v1",
    explicit_speakers: Optional[Sequence[str]] = None,
) -> Tuple[List[Sample], List[Sample], List[str]]:
    """Dispatch between speaker-grouped and legacy sample-level validation."""
    if mode == "sample":
        train, val = deterministic_split_by_hash(samples, val_fraction, salt=salt)
        val_speakers = sorted({s.speaker for s in val})
        return train, val, val_speakers
    if mode == "speaker":
        return deterministic_speaker_split(
            samples, val_fraction, salt=salt, explicit_speakers=explicit_speakers
        )
    raise ValueError(f"Unknown validation mode: {mode}")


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
