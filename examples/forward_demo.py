"""Run a minimal forward pass with synthetic hyperspectral input."""

from __future__ import annotations

import argparse

import torch

from hsi_spectral_spatial_net import build_model, count_parameters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, default=25)
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--height", type=int, default=216)
    parser.add_argument("--width", type=int, default=409)
    parser.add_argument("--base-width", type=int, default=32)
    parser.add_argument("--bins", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = build_model(
        in_channels=args.channels,
        num_classes=args.classes,
        width=args.base_width,
        bins=args.bins,
    ).to(device)
    model.eval()

    x = torch.randn(1, args.channels, args.height, args.width, device=device)
    with torch.no_grad():
        y = model(x)

    print(f"input_shape={tuple(x.shape)}")
    print(f"output_shape={tuple(y.shape)}")
    print(f"trainable_params={count_parameters(model)}")


if __name__ == "__main__":
    main()
