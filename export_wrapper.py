"""Export preparation for BC-ResNet: fold BatchNorm, lower SubSpectralNorm,
and attach the fixed-operation log-mel frontend."""

from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn

from export_frontend import ExportLogMel, reference_log_mel
from subspectralnorm import SubSpectralNorm


class ExportSubSpectralNorm(nn.Module):
    """Eval-mode SubSpectralNorm as a plain per-(channel, subband) affine map.

    SubSpectralNorm reshapes [B,C,H,W] -> [B,C*G,H/G,W] and applies a
    BatchNorm2d over the C*G channels.  In eval mode this is an elementwise
    scale/bias that depends only on output channel and frequency subband.  We
    expand it to [1,C,H,1] buffers and use broadcast Mul/Add, which convert
    cleanly to ONNX and TFLite without any custom operator or dynamic reshape.
    """

    def __init__(self, ssn: SubSpectralNorm, spatial_h: int):
        super().__init__()
        if ssn.sub_dim not in (2, -2):
            raise ValueError(f"Unsupported SubSpectralNorm dim={ssn.sub_dim}")
        if spatial_h % ssn.spec_groups != 0:
            raise ValueError(
                f"Frequency height {spatial_h} not divisible by {ssn.spec_groups}"
            )

        bn = ssn.ssnorm
        if not isinstance(bn, nn.BatchNorm2d):
            raise TypeError("ExportSubSpectralNorm expects a BatchNorm2d SubSpectralNorm")
        if not bn.affine:
            weight = torch.ones_like(bn.running_var)
            bias = torch.zeros_like(bn.running_mean)
        else:
            weight = bn.weight.detach().float()
            bias = bn.bias.detach().float()

        running_mean = bn.running_mean.detach().float()
        running_var = bn.running_var.detach().float()
        scale = weight / torch.sqrt(running_var + bn.eps)
        offset = bias - running_mean * scale  # [C*G]

        n_features = scale.numel() // ssn.spec_groups
        step = spatial_h // ssn.spec_groups
        scale_full = (
            scale.view(n_features, ssn.spec_groups, 1)
            .repeat(1, 1, step)
            .reshape(1, n_features, spatial_h, 1)
        )
        offset_full = (
            offset.view(n_features, ssn.spec_groups, 1)
            .repeat(1, 1, step)
            .reshape(1, n_features, spatial_h, 1)
        )
        self.register_buffer("scale", scale_full.to(dtype=torch.float32))
        self.register_buffer("offset", offset_full.to(dtype=torch.float32))
        self.spec_groups = ssn.spec_groups
        self.spatial_h = spatial_h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.offset


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    with torch.no_grad():
        if bn.affine:
            gamma = bn.weight.detach().to(device=conv.weight.device, dtype=conv.weight.dtype)
            beta = bn.bias.detach().to(device=conv.weight.device, dtype=conv.weight.dtype)
        else:
            gamma = torch.ones(bn.num_features, device=conv.weight.device, dtype=conv.weight.dtype)
            beta = torch.zeros(bn.num_features, device=conv.weight.device, dtype=conv.weight.dtype)
        mean = bn.running_mean.detach().to(device=conv.weight.device, dtype=conv.weight.dtype)
        var = bn.running_var.detach().to(device=conv.weight.device, dtype=conv.weight.dtype)
        scale = gamma / torch.sqrt(var + bn.eps)
        fused.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
        bias = beta - mean * scale
        if conv.bias is not None:
            bias = bias + conv.bias * scale
        fused.bias.copy_(bias)

    for p in fused.parameters():
        p.requires_grad_(False)
    return fused


def _convert_module(module: nn.Module, h_map: Dict[int, int]) -> nn.Module:
    if isinstance(module, SubSpectralNorm):
        return ExportSubSpectralNorm(module, h_map[id(module)])

    if isinstance(module, (nn.Dropout, nn.Dropout2d)):
        return nn.Identity()

    if isinstance(module, nn.Sequential):
        children = [_convert_module(c, h_map) for c in module.children()]
        merged = []
        i = 0
        while i < len(children):
            cur = children[i]
            if (
                isinstance(cur, nn.Conv2d)
                and i + 1 < len(children)
                and isinstance(children[i + 1], nn.BatchNorm2d)
            ):
                merged.append(_fuse_conv_bn(cur, children[i + 1]))
                i += 2
            else:
                merged.append(cur)
                i += 1
        return nn.Sequential(*merged)

    if isinstance(module, nn.ModuleList):
        for i in range(len(module)):
            module[i] = _convert_module(module[i], h_map)
        return module

    for name, child in list(module.named_children()):
        setattr(module, name, _convert_module(child, h_map))
    return module


def prepare_model_for_export(
    model: nn.Module, input_shape=(1, 1, 40, 301)
) -> nn.Module:
    """Return a deep-copied, eval-mode backbone with BN/SSN folded for export."""
    backbone = copy.deepcopy(model).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    h_map: Dict[int, int] = {}
    hooks = []

    def make_hook(key):
        def hook(_m, _inp, out):
            h_map[key] = int(out.shape[2])

        return hook

    for mod in backbone.modules():
        if isinstance(mod, SubSpectralNorm):
            hooks.append(mod.register_forward_hook(make_hook(id(mod))))

    with torch.no_grad():
        dummy = torch.zeros(input_shape)
        backbone(dummy)
    for h in hooks:
        h.remove()

    return _convert_module(backbone, h_map).eval()


class ExportKWSModel(nn.Module):
    """Raw audio [B,1,48000] -> raw logits [B,num_classes] (20 for the new model)."""

    def __init__(self, backbone: nn.Module, logmel: nn.Module | None = None):
        super().__init__()
        self.logmel = logmel if logmel is not None else ExportLogMel()
        self.backbone = backbone

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        features = self.logmel(audio)
        return self.backbone(features)


def build_export_model(model: nn.Module) -> ExportKWSModel:
    backbone = prepare_model_for_export(model)
    return ExportKWSModel(backbone, ExportLogMel()).eval()


def verify_export_model(
    export_model: ExportKWSModel, raw_model: nn.Module, audio_batch: torch.Tensor
) -> Dict[str, float]:
    """Compare export wrapper logits against raw model + reference log-mel."""
    export_model.eval()
    raw_model.eval()
    with torch.no_grad():
        export_logits = export_model(audio_batch)
        features = reference_log_mel(audio_batch)
        raw_logits = raw_model(features)
    diff = (export_logits - raw_logits).abs()
    pred_export = export_logits.argmax(dim=1)
    pred_raw = raw_logits.argmax(dim=1)
    agreement = float((pred_export == pred_raw).float().mean().item())
    return {
        "max_abs_logit_error": float(diff.max().item()),
        "mean_abs_logit_error": float(diff.mean().item()),
        "top1_agreement": agreement,
        "num_samples": int(audio_batch.shape[0]),
    }
