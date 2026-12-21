"""Configurable waveform/feature augmentations for the German KWS pipeline.

All functions are deterministic given the ``numpy.random.Generator`` passed in
from the dataset worker, so augmentations are reproducible per (seed, epoch,
sample) and identical across resumed runs.

New augmentation switches are disabled by default (probability 0 / empty
range), preserving the legacy baseline behaviour.  Enable them via CLI flags
in ``train_custom.py`` or by populating the corresponding ``AugmentConfig``
fields in ``custom_data.py``.

Implemented augmentations
-------------------------
* Independent pitch shifting (duration-preserving) in semitones.
* Real RIR convolution (``--rir-dir``) or synthetic exponentially-decaying
  room impulse responses with configurable RT60 / wet level.
* Random channel EQ: spectral tilt, high-pass and low-pass filtering.
* VTLP-style vocal-tract-length perturbation applied on the log-mel feature
  (linear frequency-axis warping).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import soundfile as sf
import torch

SR = 16000


def _ensure_length(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.numel() == length:
        return x
    if x.numel() > length:
        return x[:length].contiguous()
    return torch.nn.functional.pad(x, (0, length - x.numel())).contiguous()


def _fft_convolve_same(x: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
    """Truncated FFT convolution returning the first ``len(x)`` samples."""
    length = x.numel()
    total = length + ir.numel() - 1
    nfft = 1 << max(1, (total - 1).bit_length())
    X = torch.fft.rfft(x, n=nfft)
    H = torch.fft.rfft(ir, n=nfft)
    y = torch.fft.irfft(X * H, n=nfft)[:length]
    return y.to(x.dtype)


def load_rir_bank(rir_dir: Optional[str]) -> List[torch.Tensor]:
    """Load real room impulse responses from a directory (recursively).

    Supports WAV/FLAC/OGG files readable by soundfile.  Mono is taken from
    multichannel files; non-16 kHz files are resampled.  Each RIR is
    DC-removed, truncated to at most 2 s and normalized to unit L2 energy.
    """
    if not rir_dir:
        return []
    root = Path(rir_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"RIR directory not found: {root}")
    files = sorted(
        p
        for p in root.rglob("*")
        if p.suffix.lower() in {".wav", ".flac", ".ogg"}
    )
    bank: List[torch.Tensor] = []
    for p in files:
        try:
            data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] skipping unreadable RIR {p}: {exc}")
            continue
        if data.ndim > 1:
            data = data[:, 0]
        if data.size == 0:
            continue
        x = torch.from_numpy(np.asarray(data, dtype=np.float32)).contiguous()
        if sr != SR:
            try:
                import torchaudio

                x = torchaudio.functional.resample(x, int(sr), SR)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[warn] could not resample RIR {p} ({sr} Hz -> {SR} Hz): {exc}")
                continue
        if x.numel() > 2 * SR:
            x = x[: 2 * SR]
        x = x - x.mean()
        norm = float(torch.sqrt(torch.sum(x * x)).item())
        if not math.isfinite(norm) or norm <= 1e-8:
            continue
        bank.append((x / norm).contiguous())
    if not bank:
        raise ValueError(f"No usable RIR files found in {root}")
    return bank


def _synthesize_rir(rng: np.random.Generator, cfg) -> torch.Tensor:
    rt60 = float(rng.uniform(cfg.rir_rt60_min, cfg.rir_rt60_max))
    rt60 = max(0.03, rt60)
    predelay = int(rng.integers(0, max(1, int(0.015 * SR)) + 1))
    tail_len = max(16, int(round(rt60 * SR)))
    total_len = predelay + tail_len
    t = np.arange(tail_len, dtype=np.float64) / SR
    tau = rt60 / 6.907755278982137  # -60 dB decay constant
    tail = rng.standard_normal(tail_len).astype(np.float64) * np.exp(-t / tau)
    # Slightly smooth the noise tail so it behaves more like a diffuse room than
    # white static (a short moving-average filter).
    kernel_len = max(1, int(0.0015 * SR))
    if kernel_len > 1:
        kernel = np.ones(kernel_len, dtype=np.float64) / kernel_len
        tail = np.convolve(tail, kernel, mode="same")
    peak = float(np.max(np.abs(tail)))
    rir = np.zeros(total_len, dtype=np.float64)
    rir[predelay] = 1.0
    if peak > 1e-8:
        rir[predelay:] += (0.5 / peak) * tail
    x = torch.from_numpy(rir.astype(np.float32))
    x = x - x.mean()
    norm = float(torch.sqrt(torch.sum(x * x)).item())
    if norm > 1e-8:
        x = x / norm
    return x.contiguous()


def _stretch_waveform(
    waveform: torch.Tensor,
    rate: float,
    n_fft: int = 1024,
    win_length: int = 640,
    hop_length: int = 160,
) -> torch.Tensor:
    """Phase-vocoder time stretch (same algorithm as torchaudio.pitch_shift).

    Implemented locally because torchaudio's sinc resampler can pick very
    expensive rational kernels for arbitrary fractional pitch factors.  We
    stretch with the phase vocoder and resample back with fast linear
    interpolation, which is much faster and sufficient for augmentation.
    """
    import torchaudio

    shape = waveform.size()
    flat = waveform.reshape(-1, shape[-1])
    ori_len = shape[-1]
    window = torch.hann_window(window_length=win_length, device=waveform.device)
    spec = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    phase_advance = torch.linspace(
        0.0, math.pi * hop_length, spec.shape[-2], device=spec.device
    )[..., None]
    spec_stretched = torchaudio.functional.phase_vocoder(spec, rate, phase_advance)
    len_stretch = int(round(ori_len / rate))
    stretched = torch.istft(
        spec_stretched,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=len_stretch,
    )
    return stretched.view(*shape[:-1], len_stretch)


def apply_pitch_shift(x: torch.Tensor, rng: np.random.Generator, cfg) -> torch.Tensor:
    """Duration-preserving random pitch shift."""
    if cfg.pitch_prob <= 0.0 or cfg.pitch_semitones_max < cfg.pitch_semitones_min:
        return x
    if (
        abs(cfg.pitch_semitones_max - cfg.pitch_semitones_min) < 1e-9
        and abs(cfg.pitch_semitones_min) < 1e-6
    ):
        return x
    if rng.random() >= cfg.pitch_prob:
        return x
    steps = float(rng.uniform(cfg.pitch_semitones_min, cfg.pitch_semitones_max))
    if abs(steps) < 1e-3:
        return x
    target_len = x.numel()
    with torch.no_grad():
        rate = 2.0 ** (-steps / 12.0)
        stretched = _stretch_waveform(x.unsqueeze(0), rate)
        y = torch.nn.functional.interpolate(
            stretched.view(1, 1, -1),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).view(-1)
    return _ensure_length(y.to(x.dtype), target_len)


def apply_rir(
    x: torch.Tensor,
    rng: np.random.Generator,
    cfg,
    rir_bank: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """Convolve with a real or synthetic RIR and mix wet/dry."""
    if cfg.rir_prob <= 0.0:
        return x
    if rng.random() >= cfg.rir_prob:
        return x
    rir_bank = list(rir_bank or [])
    use_real = bool(rir_bank) and (rng.random() < cfg.rir_real_prob)
    if use_real:
        rir = rir_bank[int(rng.integers(0, len(rir_bank)))]
    else:
        rir = _synthesize_rir(rng, cfg)
    wet = float(rng.uniform(cfg.rir_wet_min, cfg.rir_wet_max))
    conv = _fft_convolve_same(x, rir)
    y = (1.0 - wet) * x + wet * conv
    return _ensure_length(y, x.numel())


def apply_random_eq(x: torch.Tensor, rng: np.random.Generator, cfg) -> torch.Tensor:
    """Random channel EQ: spectral tilt + high-pass + low-pass response."""
    if cfg.eq_prob <= 0.0:
        return x
    if rng.random() >= cfg.eq_prob:
        return x
    length = x.numel()
    spec = torch.fft.rfft(x)
    freqs = torch.fft.rfftfreq(length, d=1.0 / SR).to(x.device)
    safe_freqs = freqs.clamp(min=20.0)
    tilt = float(rng.uniform(cfg.eq_tilt_min_db_per_octave, cfg.eq_tilt_max_db_per_octave))
    hp_fc = float(rng.uniform(cfg.eq_highpass_min_hz, cfg.eq_highpass_max_hz))
    lp_fc = float(rng.uniform(cfg.eq_lowpass_min_hz, cfg.eq_lowpass_max_hz))
    gain_db = tilt * torch.log2(safe_freqs / 1000.0)
    mag = torch.pow(10.0, gain_db / 20.0)
    hp_ratio = (freqs / hp_fc) ** 2
    hp = hp_ratio / (1.0 + hp_ratio + 1e-12)
    lp_ratio = (freqs / lp_fc) ** 2
    lp = 1.0 / (1.0 + lp_ratio + 1e-12)
    y = torch.fft.irfft(spec * mag * hp * lp, n=length).to(x.dtype)
    orig_rms = float(torch.sqrt(torch.mean(x * x)).item())
    new_rms = float(torch.sqrt(torch.mean(y * y)).item())
    if orig_rms > 1e-8 and new_rms > 1e-8:
        y = y * (orig_rms / new_rms)
    return _ensure_length(y, length)


def apply_vtlp_feature(feature: torch.Tensor, rng: np.random.Generator, cfg) -> torch.Tensor:
    """Vocal tract length perturbation via frequency-axis warping on log-mel.

    Works on ``[1, F, T]`` or ``[F, T]`` tensors; random warp factor in
    ``[vtlp_alpha_min, vtlp_alpha_max]`` around the mel-bin centre.
    """
    if cfg.vtlp_prob <= 0.0:
        return feature
    if rng.random() >= cfg.vtlp_prob:
        return feature
    alpha = float(rng.uniform(cfg.vtlp_alpha_min, cfg.vtlp_alpha_max))
    if abs(alpha - 1.0) < 1e-4:
        return feature
    squeeze = feature.ndim == 2
    x = feature.unsqueeze(0) if squeeze else feature
    n_freq = x.shape[-2]
    idx = torch.arange(n_freq, dtype=x.dtype, device=x.device)
    center = (n_freq - 1) / 2.0
    src = ((idx - center) / alpha + center).clamp(0.0, float(n_freq - 1))
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=n_freq - 1)
    w = (src - lo.to(src.dtype)).view(1, n_freq, 1)
    out = x[:, lo, :] * (1.0 - w) + x[:, hi, :] * w
    return out.squeeze(0) if squeeze else out
