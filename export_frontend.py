"""Export-friendly log-mel frontend for ONNX / TFLite.

The frontend accepts raw normalized PCM16 audio ``[B, 1, 48000]``
(float32, int16 / 32768.0) and produces ``[B, 1, 40, 301]`` log-mel features.

It reproduces ``utils.LogMel`` (torchaudio MelSpectrogram defaults):

    sr=16000, n_fft=512, win_length=480, hop_length=160, n_mels=40,
    power=2, center=True with reflect padding, Hann window, HTK mel scale,
    log(mel + 1e-6).

Instead of calling torch.fft / STFT (which is poorly supported by TFLite), the
frontend extracts frames with reshape/slice/concat and computes the DFT with two
fixed matmuls (cosine/sine bases with the Hann window folded in).  All ops are
standard ONNX/TFLite float32 operations (Pad, Slice, Concat, MatMul, Mul, Add,
Transpose, Log).
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

SR = 16000
TARGET_SAMPLES = 48000
N_FFT = 512
WIN_LENGTH = 480
HOP_LENGTH = 160
N_MELS = 40
N_FRAMES = 301
LOG_EPS = 1e-6

# reflect pad 256 each side -> 48512; pad 288 zeros -> 48800 = 305 * 160.
_PAD_REFLECT = N_FFT // 2
_BLOCK = HOP_LENGTH
_NUM_BLOCKS = 305
_PAD_ZERO = _NUM_BLOCKS * _BLOCK - (TARGET_SAMPLES + 2 * _PAD_REFLECT)  # 288
_N_FREQS = N_FFT // 2 + 1  # 257


def reference_log_mel(x: torch.Tensor) -> torch.Tensor:
    """Reference matching utils.LogMel (torchaudio MelSpectrogram defaults)."""
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    ).to(x.device)
    if x.ndim == 2:
        x = x.unsqueeze(1)
    return torch.log(mel(x) + LOG_EPS)


class ExportLogMel(nn.Module):
    """Fixed-operation log-mel frontend with identical math to LogMelFeature."""

    def __init__(self) -> None:
        super().__init__()

        # Hann window (periodic, torch.hann_window default periodic=True) padded
        # centrally from win_length=480 to n_fft=512, matching torch.stft.
        window = F.pad(torch.hann_window(WIN_LENGTH), ((N_FFT - WIN_LENGTH) // 2,) * 2)

        n = torch.arange(N_FFT, dtype=torch.float64)[:, None]
        k = torch.arange(_N_FREQS, dtype=torch.float64)[None, :]
        angle = 2.0 * torch.pi * n * k / N_FFT
        # Fold the window into the DFT basis; cast from float64 for accuracy.
        dft_cos = (torch.cos(angle) * window.double()[:, None]).to(torch.float32)
        dft_sin = (-torch.sin(angle) * window.double()[:, None]).to(torch.float32)

        mel_basis = torchaudio.functional.melscale_fbanks(
            n_freqs=_N_FREQS,
            f_min=0.0,
            f_max=SR / 2.0,
            n_mels=N_MELS,
            sample_rate=SR,
            norm=None,
            mel_scale="htk",
        ).to(torch.float32)  # [257, 40]

        self.register_buffer("dft_cos", dft_cos)
        self.register_buffer("dft_sin", dft_sin)
        self.register_buffer("mel_basis", mel_basis)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 2:
            audio = audio.unsqueeze(1)
        if audio.ndim != 3 or audio.shape[1] != 1:
            raise ValueError(f"Expected input [B,1,{TARGET_SAMPLES}], got {tuple(audio.shape)}")
        if audio.shape[-1] != TARGET_SAMPLES:
            raise ValueError(f"Expected {TARGET_SAMPLES} samples, got {audio.shape[-1]}")
        batch = audio.shape[0]

        # Reflect padding (center=True) then zero pad to a multiple of 160.
        x = F.pad(audio, (_PAD_REFLECT, _PAD_REFLECT), mode="reflect")  # [B,1,48512]
        x = F.pad(x, (0, _PAD_ZERO))  # [B,1,48800]
        blocks = x.reshape(batch, _NUM_BLOCKS, _BLOCK)  # non-overlapping 10 ms blocks

        # Build overlapping 512-sample frames for t = 0..300.
        frames = torch.cat(
            [
                blocks[:, 0:N_FRAMES, :],
                blocks[:, 1 : N_FRAMES + 1, :],
                blocks[:, 2 : N_FRAMES + 2, :],
                blocks[:, 3 : N_FRAMES + 3, :],
            ],
            dim=-1,
        )  # [B,301,640]
        frames = frames[..., :N_FFT]  # [B,301,512]

        real = torch.matmul(frames, self.dft_cos)  # [B,301,257]
        imag = torch.matmul(frames, self.dft_sin)
        power = real * real + imag * imag  # [B,301,257]
        mel = torch.matmul(power, self.mel_basis)  # [B,301,40]
        log_mel = torch.log(mel + LOG_EPS)  # [B,301,40]
        return log_mel.transpose(1, 2).unsqueeze(1)  # [B,1,40,301]


def verify_export_frontend(
    audio_batch: torch.Tensor,
    export_frontend: ExportLogMel | None = None,
    use_utils_logmel: bool = True,
) -> Dict[str, float]:
    """Compare ExportLogMel against utils.LogMel / torchaudio reference."""
    if export_frontend is None:
        export_frontend = ExportLogMel()
    export_frontend.eval()
    if audio_batch.ndim == 2:
        audio_batch = audio_batch.unsqueeze(1)

    with torch.no_grad():
        out = export_frontend(audio_batch)
        if use_utils_logmel:
            # Import lazily: utils prints the GSC label dict at import time.
            from utils import LogMel

            ref_mod = LogMel(device=audio_batch.device)
            ref = ref_mod(audio_batch)
        else:
            ref = reference_log_mel(audio_batch)

    diff = (ref - out).abs()
    return {
        "max_abs_error": float(diff.max().item()),
        "mean_abs_error": float(diff.mean().item()),
        "ref_shape": list(ref.shape),
        "out_shape": list(out.shape),
        "samples_checked": int(audio_batch.shape[0]),
    }
