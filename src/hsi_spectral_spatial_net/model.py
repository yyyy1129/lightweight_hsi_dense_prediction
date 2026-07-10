"""Core PyTorch implementation of the proposed spectral-spatial network.

The model is intentionally self-contained. It depends only on PyTorch and
implements the three architectural components described in the paper:

1. Spectral Token Stem with pooled, normalized, and statistical descriptors.
2. CoordSK blocks for coordinate-aware and selective-kernel feature mixing.
3. DecoderFuse units for lightweight skip-guided feature reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _same_padding(kernel_size: int | tuple[int, int], dilation: int = 1) -> int | tuple[int, int]:
    if isinstance(kernel_size, tuple):
        return tuple(dilation * (k // 2) for k in kernel_size)
    return dilation * (kernel_size // 2)


class ConvBNAct(nn.Sequential):
    """Convolution, batch normalization, and optional SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=_same_padding(kernel_size, dilation),
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True) if act else nn.Identity(),
        )


class SpectralTokenStem(nn.Module):
    """Pool+Norm+Stats spectral descriptor stem.

    Args:
        in_channels: Number of input spectral bands.
        out_channels: Output feature channels.
        bins: Number of pooled spectral bins. The paper uses 12 by default.

    For each pixel, the stem constructs three descriptor groups:
        pooled spectrum:      bins channels
        normalized spectrum:  bins channels
        statistics:           mean, std, range, average spectral slope
    The concatenated descriptors are projected to ``out_channels`` feature maps.
    """

    def __init__(self, in_channels: int, out_channels: int, bins: int = 12) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive.")
        if bins < 1:
            raise ValueError("bins must be positive.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bins = bins

        descriptor_channels = bins * 2 + 4
        self.smooth = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=False)
        self.project = nn.Sequential(
            ConvBNAct(descriptor_channels, out_channels, 3),
            ConvBNAct(out_channels, out_channels, 3, groups=out_channels),
            ConvBNAct(out_channels, out_channels, 1),
        )

    def _pool_bands(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        sequence = x.permute(0, 2, 3, 1).reshape(batch * height * width, 1, channels)
        tokens = F.adaptive_avg_pool1d(sequence, self.bins)
        tokens = self.smooth(tokens)
        return tokens.reshape(batch, height, width, self.bins).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected input shape (N, C, H, W), got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} spectral bands, got {x.shape[1]}")

        pooled = self._pool_bands(x)

        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        normalized = self._pool_bands((x - mean) / std)

        if x.shape[1] > 1:
            slope = (x[:, 1:] - x[:, :-1]).abs().mean(dim=1, keepdim=True)
        else:
            slope = x.abs().mean(dim=1, keepdim=True)

        stats = torch.cat(
            [
                mean,
                std,
                x.amax(dim=1, keepdim=True) - x.amin(dim=1, keepdim=True),
                slope,
            ],
            dim=1,
        )
        return self.project(torch.cat([pooled, normalized, stats], dim=1))


class CoordAxisBlock(nn.Module):
    """Coordinate-aware directional aggregation branch."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pre = ConvBNAct(channels, channels, 1)
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.row_proj = nn.Conv2d(hidden, channels, 1, bias=False)
        self.col_proj = nn.Conv2d(hidden, channels, 1, bias=False)
        self.mix = ConvBNAct(channels, channels, 1, act=False)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pre(x)
        row = z.mean(dim=3, keepdim=True)
        col = z.mean(dim=2, keepdim=True).transpose(2, 3)
        coord = torch.cat([row, col], dim=2)
        coord = self.shared(coord)
        row_gate, col_gate = torch.split(coord, [row.shape[2], col.shape[2]], dim=2)
        col_gate = col_gate.transpose(2, 3)
        gate = torch.sigmoid(self.row_proj(row_gate)) * torch.sigmoid(self.col_proj(col_gate))
        out = self.mix(z * gate)
        return F.silu(x + out * self.scale, inplace=True)


class SelectiveKernelLiteBlock(nn.Module):
    """Lightweight local branch with adaptive 3x3/5x5 depthwise selection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(8, channels // 4)
        self.pre = ConvBNAct(channels, channels, 1)
        self.branch3 = ConvBNAct(channels, channels, 3, groups=channels)
        self.branch5 = ConvBNAct(channels, channels, 5, groups=channels)
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels * 2, 1),
        )
        self.mix = ConvBNAct(channels, channels, 1, act=False)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pre(x)
        batch, channels, _, _ = z.shape
        branches = torch.stack([self.branch3(z), self.branch5(z)], dim=1)
        weights = self.router(z).view(batch, 2, channels, 1, 1).softmax(dim=1)
        out = self.mix((branches * weights).sum(dim=1))
        return F.silu(x + out * self.scale, inplace=True)


class CoordSKBlock(nn.Module):
    """CoordSK feature mixer.

    The block fuses a coordinate-aware branch with a selective-kernel local
    branch, then adds the result back to the input with a learnable scale.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.coord = CoordAxisBlock(channels)
        self.sk = SelectiveKernelLiteBlock(channels)
        self.mix = ConvBNAct(channels * 2, channels, 1, act=False)
        self.scale = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.04)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coord_delta = self.coord(x) - x
        sk_delta = self.sk(x) - x
        out = self.mix(torch.cat([coord_delta, sk_delta], dim=1))
        return F.silu(x + out * self.scale, inplace=True)


class Stage(nn.Module):
    """Downsampling stage followed by CoordSK blocks."""

    def __init__(self, in_channels: int, out_channels: int, blocks: int = 1) -> None:
        super().__init__()
        self.down = ConvBNAct(in_channels, out_channels, 3, stride=2)
        self.blocks = nn.Sequential(*[CoordSKBlock(out_channels) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(x))


class DecoderFuse(nn.Module):
    """Lightweight guided decoder fusion.

    A shallow feature and a deeper feature are channel-aligned, the deep feature
    is upsampled, and a small gate uses shallow/deep summary cues to guide the
    fused output.
    """

    def __init__(self, shallow_channels: int, deep_channels: int, out_channels: int) -> None:
        super().__init__()
        self.shallow = ConvBNAct(shallow_channels, out_channels, 1)
        self.deep = ConvBNAct(deep_channels, out_channels, 1)
        self.pre = ConvBNAct(out_channels * 2, out_channels, 1)
        self.gate = nn.Sequential(
            ConvBNAct(out_channels * 2 + 3, out_channels, 1),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, shallow: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        shallow_aligned = self.shallow(shallow)
        deep_aligned = self.deep(deep)
        deep_aligned = F.interpolate(
            deep_aligned,
            size=shallow_aligned.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self.pre(torch.cat([shallow_aligned, deep_aligned], dim=1))
        stats = torch.cat(
            [
                (shallow_aligned - deep_aligned).abs().mean(dim=1, keepdim=True),
                shallow_aligned.mean(dim=1, keepdim=True),
                deep_aligned.mean(dim=1, keepdim=True),
            ],
            dim=1,
        )
        gate = self.gate(torch.cat([shallow_aligned, deep_aligned, stats], dim=1))
        return fused * gate + shallow_aligned * (1.0 - gate)


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int
    num_classes: int
    width: int = 32
    bins: int = 12


class SpectralSpatialSegmentationNet(nn.Module):
    """Compact spectral-spatial segmentation network.

    Args:
        in_channels: Number of input hyperspectral bands.
        num_classes: Number of semantic classes.
        width: Base channel width. The paper uses 32.
        bins: Number of pooled spectral bins. The paper uses 12 by default.

    Input shape: ``(N, C, H, W)``.
    Output shape: ``(N, num_classes, H, W)``.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        width: int = 32,
        bins: int = 12,
    ) -> None:
        super().__init__()
        self.config = ModelConfig(in_channels, num_classes, width, bins)
        self.stem = nn.Sequential(
            SpectralTokenStem(in_channels, width, bins=bins),
            CoordSKBlock(width),
        )
        self.down4 = Stage(width, width * 2, blocks=1)
        self.down8 = Stage(width * 2, width * 3, blocks=1)
        self.down16 = Stage(width * 3, width * 4, blocks=2)
        self.fuse8 = DecoderFuse(width * 3, width * 4, width * 2)
        self.fuse4 = DecoderFuse(width * 2, width * 2, width)
        self.fuse2 = DecoderFuse(width, width, width)
        self.head = nn.Sequential(
            CoordSKBlock(width),
            ConvBNAct(width, width, 3),
            nn.Conv2d(width, num_classes, 1),
        )

    @staticmethod
    def _pad_to_multiple(x: torch.Tensor, multiple: int = 16) -> tuple[torch.Tensor, tuple[int, int]]:
        height, width = x.shape[-2:]
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        return x, (pad_h, pad_w)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x, _ = self._pad_to_multiple(x)
        f1 = self.stem(x)
        f2 = self.down4(f1)
        f3 = self.down8(f2)
        f4 = self.down16(f3)
        d1 = self.fuse8(f3, f4)
        d2 = self.fuse4(f2, d1)
        d3 = self.fuse2(f1, d2)
        return {"f1": f1, "f2": f2, "f3": f3, "f4": f4, "d1": d1, "d2": d2, "d3": d3}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_h, original_w = x.shape[-2:]
        padded, (pad_h, pad_w) = self._pad_to_multiple(x)

        f1 = self.stem(padded)
        f2 = self.down4(f1)
        f3 = self.down8(f2)
        f4 = self.down16(f3)
        d1 = self.fuse8(f3, f4)
        d2 = self.fuse4(f2, d1)
        d3 = self.fuse2(f1, d2)
        logits = self.head(d3)
        logits = F.interpolate(logits, size=padded.shape[-2:], mode="bilinear", align_corners=False)

        if pad_h or pad_w:
            logits = logits[..., :original_h, :original_w]
        return logits


def build_model(
    in_channels: int,
    num_classes: int,
    width: int = 32,
    bins: int = 12,
) -> SpectralSpatialSegmentationNet:
    """Build the default model used by the paper."""

    return SpectralSpatialSegmentationNet(
        in_channels=in_channels,
        num_classes=num_classes,
        width=width,
        bins=bins,
    )


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters."""

    parameters: Iterable[nn.Parameter]
    if trainable_only:
        parameters = (p for p in model.parameters() if p.requires_grad)
    else:
        parameters = model.parameters()
    return sum(p.numel() for p in parameters)
