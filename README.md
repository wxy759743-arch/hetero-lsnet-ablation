# Hetero-LSNet ablation models

PyTorch implementations of the models used in the component, matched-head, and factorial ablations in *Hetero-LSNet: Structured Trend–Residual Training and Foldable Linear Forecasting*.

| Variant | Model |
| --- | --- |
| `full` | Full Hetero-LSNet with adaptive trend and residual spectral gating |
| `nofreq` | Full trend estimation with the spectral gate bypassed |
| `ma25` | Fixed 25-point moving-average trend with spectral gating |
| `base_only` | One head on the normalized history |
| `three_head_z` | Three matched heads on the normalized history |
| `ma25_nofreq` | Fixed 25-point moving-average trend with the spectral gate bypassed |

All variants take a tensor shaped `(batch, 336, channels)` and return `(batch, horizon, channels)`. The evaluated horizons are 96, 192, 336, and 720 samples. Each prediction head has factorization dimension 64.

## Try a forward pass

Install the PyTorch dependency from the repository root.

```bash
python -m pip install -r requirements.txt
```

```python
import torch
from hetero_lsnet import build_model

model = build_model("nofreq", channels=7, horizon=96).eval()
history = torch.randn(2, 336, 7)
with torch.inference_mode():
    prediction = model(history)
print(prediction.shape)  # torch.Size([2, 96, 7])
```

The example uses synthetic inputs and freshly initialized weights. The four underlying model source files are preserved from the corresponding experiments. The common builder supplies the study model settings for the selected variant.
