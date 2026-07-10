"""Smoke-test the model on paper-like and odd input sizes."""

from __future__ import annotations

import torch

from hsi_spectral_spatial_net import build_model, count_parameters


def run_case(channels: int, classes: int, height: int, width: int) -> None:
    model = build_model(channels, classes, width=32, bins=12).eval()
    x = torch.randn(1, channels, height, width)
    with torch.no_grad():
        y = model(x)
    expected = (1, classes, height, width)
    assert tuple(y.shape) == expected, f"expected {expected}, got {tuple(y.shape)}"
    print(
        f"ok channels={channels} classes={classes} size={height}x{width} "
        f"params={count_parameters(model)} output={tuple(y.shape)}"
    )


def main() -> None:
    run_case(15, 11, 254, 510)
    run_case(25, 10, 216, 409)
    run_case(25, 10, 121, 257)


if __name__ == "__main__":
    main()
