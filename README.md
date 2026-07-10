# Lightweight Spectral-Spatial Network for Hyperspectral Dense Prediction

This repository provides a clean PyTorch implementation of the core network
used in the paper submission to *The Journal of Supercomputing*:

**A Lightweight Spectral-Spatial Network for Efficient Hyperspectral Dense Prediction**

The code is designed to reproduce the core architecture rather than the full
private training environment. It includes the model definition, a synthetic
forward-pass demo, a small profiling script, and dataset-specific configuration
examples for HyKo2 and HSI-Drive.

## Architecture

The model contains three main components:

- **Spectral Token Stem**: converts an input hyperspectral cube into compact
  spectral-spatial features using pooled spectral tokens, normalized spectral
  tokens, and band-wise statistics.
- **CoordSK block**: mixes features with coordinate-aware directional
  aggregation and adaptive local-scale selection.
- **DecoderFuse**: performs lightweight skip-guided fusion from deep to shallow
  decoder features.

Default paper configuration:

- base width: `32`
- spectral bins: `12`
- HyKo2 input: `15 x 254 x 510`, `11` classes
- HSI-Drive input: `25 x 216 x 409`, `10` classes

## Paper Figures

### Network Overview

![Network overview](assets/figures/network_overview.png)

### Encoder-Decoder Layout

![Encoder-decoder layout](assets/figures/encoder_decoder_layout.png)

### Main Modules

![CoordSK block](assets/figures/coordsk_block.png)

![DecoderFuse module](assets/figures/decoder_fuse.png)

### Experimental Results

![Accuracy-efficiency trade-offs](assets/figures/accuracy_efficiency_tradeoffs.png)

![Stem bin-count ablation curves](assets/figures/stem_bin_ablation_curves.png)

![Validation Jaccard convergence](assets/figures/validation_jaccard_convergence.png)

## Installation

```bash
git clone <repo-url>
cd lightweight_hsi_dense_prediction
python -m pip install -e ".[dev]"
```

For a minimal runtime environment, PyTorch is sufficient:

```bash
python -m pip install torch numpy
python -m pip install -e .
```

## Minimal Forward Pass

```bash
python examples/forward_demo.py --channels 25 --classes 10 --height 216 --width 409
```

Expected output shape:

```text
input_shape=(1, 25, 216, 409)
output_shape=(1, 10, 216, 409)
```

The model also handles input sizes that are not divisible by 16 by padding
internally and cropping logits back to the original spatial size.

## Python API

```python
import torch
from hsi_spectral_spatial_net import build_model

model = build_model(in_channels=25, num_classes=10, width=32, bins=12)
model.eval()

x = torch.randn(1, 25, 216, 409)
with torch.no_grad():
    logits = model(x)

print(logits.shape)  # (1, 10, 216, 409)
```

## Profiling

```bash
python tools/profile_model.py --dataset hsidrive
python tools/profile_model.py --dataset hyko2 --flops
```

The `--flops` option uses `thop` and is intended for relative arithmetic
complexity comparison under the same software setting.

## Training Notes

The original experiments used the HS3-Bench-style raw-hyperspectral protocol.
The public code here does not redistribute HyKo2 or HSI-Drive. Please obtain
the datasets from their official sources and adapt your data loader to return:

- image tensor: `(C, H, W)` or batched `(N, C, H, W)`
- label tensor: `(H, W)` or batched `(N, H, W)`

The configuration files in `configs/` summarize the paper settings:

- `configs/hyko2.yaml`: 15 input bands, 11 classes, 500 epochs
- `configs/hsidrive.yaml`: 25 input bands, 10 classes, 300 epochs

A standard training loop can use:

```python
criterion = torch.nn.CrossEntropyLoss(ignore_index=255)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
```

## Quick Test

```bash
python tools/smoke_test.py
pytest -q
```

`pytest` is optional. The smoke test only requires PyTorch.

## Citation

If this code is useful for your research, please cite the associated paper once
it is available.
