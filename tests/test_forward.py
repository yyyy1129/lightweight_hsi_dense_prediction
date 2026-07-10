import torch

from hsi_spectral_spatial_net import build_model, count_parameters


def test_forward_preserves_spatial_size() -> None:
    model = build_model(in_channels=25, num_classes=10, width=32, bins=12)
    model.eval()
    x = torch.randn(1, 25, 121, 257)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 10, 121, 257)
    assert count_parameters(model) > 0
