"""Models for the Hetero-LSNet forecasting ablations."""

from types import SimpleNamespace

from ._ablation import Model as AblationModel
from ._full import Model as FullModel
from ._ma25_nofreq import make_ma25_nofreq
from ._three_head_z import make_three_head_z

VARIANTS = ("full", "nofreq", "ma25", "base_only", "three_head_z", "ma25_nofreq")


def build_model(variant: str, channels: int, horizon: int):
    """Build a study model with a 336-observation history and rank-64 heads."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Expected one of {VARIANTS}.")
    if channels < 1 or horizon not in (96, 192, 336, 720):
        raise ValueError("Use a positive channel count and a horizon of 96, 192, 336, or 720.")

    config = SimpleNamespace(seq_len=336, pred_len=horizon, enc_in=channels,
                             model="Hetero_LSNet", dropout=0.1)
    config.ablation_variant = {
        "full": "Full Model",
        "nofreq": "w/o Freq Filter",
        "ma25": "w/o Gaussian Kernel",
        "base_only": "w/o All Modules",
        "three_head_z": "Full Model",
        "ma25_nofreq": "w/o Freq Filter",
    }[variant]

    if variant == "full":
        return FullModel(config)
    if variant == "three_head_z":
        return make_three_head_z(FullModel, config)
    if variant == "ma25_nofreq":
        return make_ma25_nofreq(AblationModel, config)
    return AblationModel(config)
