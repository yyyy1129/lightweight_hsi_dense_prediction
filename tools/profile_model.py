"""Profile parameter count, optional FLOPs, and simple single-image FPS."""

from __future__ import annotations

import argparse
import time

import torch

from hsi_spectral_spatial_net import build_model, count_parameters


DATASET_PRESETS = {
    "hyko2": {"channels": 15, "classes": 11, "height": 254, "width": 510},
    "hsidrive": {"channels": 25, "classes": 10, "height": 216, "width": 409},
}


@torch.no_grad()
def measure_fps(model: torch.nn.Module, sample: torch.Tensor, warmup: int, timed: int) -> float:
    for _ in range(warmup):
        _ = model(sample)
    if sample.is_cuda:
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(timed):
        _ = model(sample)
    if sample.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return timed / elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASET_PRESETS), default="hsidrive")
    parser.add_argument("--channels", type=int)
    parser.add_argument("--classes", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--base-width", type=int, default=32)
    parser.add_argument("--bins", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--timed", type=int, default=80)
    parser.add_argument("--flops", action="store_true", help="Estimate FLOPs with thop if installed.")
    args = parser.parse_args()

    preset = dict(DATASET_PRESETS[args.dataset])
    for key in ("channels", "classes", "height", "width"):
        value = getattr(args, key)
        if value is not None:
            preset[key] = value

    device = torch.device(args.device)
    model = build_model(
        in_channels=preset["channels"],
        num_classes=preset["classes"],
        width=args.base_width,
        bins=args.bins,
    ).eval().to(device)
    sample = torch.randn(1, preset["channels"], preset["height"], preset["width"], device=device)

    params = count_parameters(model) / 1e6
    print(f"dataset={args.dataset}")
    print(f"input_shape={tuple(sample.shape)}")
    print(f"trainable_params_m={params:.6f}")

    if args.flops:
        try:
            from thop import profile
        except ImportError as exc:
            raise SystemExit("Install thop to use --flops: pip install thop") from exc
        macs, _ = profile(model, inputs=(sample,), verbose=False)
        print(f"macs_g={macs / 1e9:.6f}")
        print(f"flops_g={2.0 * macs / 1e9:.6f}")

    fps = measure_fps(model, sample, warmup=args.warmup, timed=args.timed)
    print(f"fps={fps:.2f}")


if __name__ == "__main__":
    main()
