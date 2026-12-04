"""Configuration dataclasses and 4 locked compact OSR run presets (<= 5M inference params)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

# Keep Hugging Face / timm model cache inside local workspace
_LOCAL_HF_CACHE = Path(__file__).resolve().parent / "cache" / "_hf_cache"
os.environ.setdefault("HF_HOME", str(_LOCAL_HF_CACHE))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

KNOWN_CLASSES: tuple[str, ...] = ("altair", "deneb", "hadar", "naos", "vega")
UNKNOWN_LABEL: str = "unknown"
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(KNOWN_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(KNOWN_CLASSES)}

MAX_INFERENCE_PARAMS: int = 5_000_000

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CACHE_DIR = Path("cache")
DEFAULT_WEIGHTS_DIR = Path("weights")
DEFAULT_OUTPUTS_DIR = Path("outputs")
DEFAULT_SUBMISSIONS_DIR = Path("submissions")


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    timm_name: str
    img_size: int = 256
    in_chans: int = 6
    is_vit: bool = False
    channels_last: bool = True
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    batch_size: int = 64
    grad_accum: int = 1
    lp_lr: float = 2e-3
    ft_lr: float = 3e-4
    llrd: float = 0.80
    drop_path_rate: float = 0.15
    weight_decay: float = 0.05
    timm_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunPreset:
    name: str
    description: str
    backbones: tuple[BackboneSpec, ...]
    use_asinh_6ch: bool = True
    asinh_alpha: float = 10.0
    head_type: str = "subcenter_cosine"  # "subcenter_cosine" or "linear"
    sub_centers: int = 3
    cosine_scale: float = 16.0
    label_smoothing: float = 0.05
    # Discarded training-only auxiliary objectives (zero inference params)
    supcon_weight: float = 0.15
    supcon_temp: float = 0.10
    supcon_dim: int = 128
    npos_weight: float = 0.10
    npos_start_epoch: int = 3
    npos_queue_per_class: int = 256
    npos_k: int = 15
    physics_aux_weight: float = 0.0
    vicreg_weight: float = 0.0
    use_viper: bool = False
    viper_prob: float = 0.25
    viper_weight: float = 0.10
    use_pixel_oe: bool = False
    pixel_oe_prob: float = 0.20
    pixel_oe_weight: float = 0.10
    # Training schedule defaults
    lp_epochs: int = 2
    ft_epochs: int = 18
    loco_lp_epochs: int = 1
    loco_ft_epochs: int = 10
    warmup_epochs: int = 1
    ema_decay: float = 0.996
    artifact_aug_p: float = 0.15
    grad_clip_norm: float = 1.0


@dataclass(frozen=True)
class OODConfig:
    vim_var_ratio: float = 0.95
    priors: tuple[float, ...] = (0.26, 0.28, 0.30, 0.32)
    q_min: float = 0.86
    q_max: float = 0.93
    min_w_final: float = 0.70
    max_w_mid: float = 0.15
    max_w_astro: float = 0.15
    max_w_disagree: float = 0.15
    default_id_quantile: float = 0.88


_FEMTO_6CH = BackboneSpec(
    name="convnextv2_femto",
    timm_name="convnextv2_femto.fcmae_ft_in1k",
    img_size=256,
    in_chans=6,
    is_vit=False,
    channels_last=True,
    batch_size=64,
    grad_accum=1,
    lp_lr=2e-3,
    ft_lr=3e-4,
    llrd=0.80,
    drop_path_rate=0.15,
    weight_decay=0.05,
)

_FEMTO_3CH = BackboneSpec(
    name="convnextv2_femto_rgb",
    timm_name="convnextv2_femto.fcmae_ft_in1k",
    img_size=256,
    in_chans=3,
    is_vit=False,
    channels_last=True,
    batch_size=64,
    grad_accum=1,
    lp_lr=2e-3,
    ft_lr=3e-4,
    llrd=0.80,
    drop_path_rate=0.15,
    weight_decay=0.05,
)

_ATTO_6CH = BackboneSpec(
    name="convnextv2_atto",
    timm_name="convnextv2_atto.fcmae_ft_in1k",
    img_size=256,
    in_chans=6,
    is_vit=False,
    channels_last=True,
    batch_size=64,
    grad_accum=1,
    lp_lr=2e-3,
    ft_lr=3.5e-4,
    llrd=0.80,
    drop_path_rate=0.12,
    weight_decay=0.05,
)

_MVIT2_6CH = BackboneSpec(
    name="mobilevitv2_050",
    timm_name="mobilevitv2_050.cvnets_in1k",
    img_size=256,
    in_chans=6,
    is_vit=True,  # Enables MobileViTv2 transformer token-permutation ViPER!
    channels_last=True,
    batch_size=64,
    grad_accum=1,
    lp_lr=2e-3,
    ft_lr=4e-4,
    llrd=0.85,
    drop_path_rate=0.10,
    weight_decay=0.05,
)

# 4 locked compliant run presets (every preset <= 5,000,000 inference params)
RUN_PRESETS: dict[str, RunPreset] = {
    "femto_max": RunPreset(
        name="femto_max",
        description="Run 1: ConvNeXt-V2-Femto (~4.86M) 6-ch Lupton asinh + Sub-Center Cosine + SupCon + NPOS + 40-D Astro Bank",
        backbones=(_FEMTO_6CH,),
        use_asinh_6ch=True,
        asinh_alpha=10.0,
        head_type="subcenter_cosine",
        sub_centers=3,
        cosine_scale=16.0,
        supcon_weight=0.15,
        npos_weight=0.10,
        use_pixel_oe=False,
    ),
    "femto_synth": RunPreset(
        name="femto_synth",
        description="Run 2: FEMTO-MAX + physics pixel-space synthetic morphological Outlier Exposure",
        backbones=(_FEMTO_6CH,),
        use_asinh_6ch=True,
        asinh_alpha=10.0,
        head_type="subcenter_cosine",
        sub_centers=3,
        cosine_scale=16.0,
        supcon_weight=0.15,
        npos_weight=0.10,
        use_pixel_oe=True,
        pixel_oe_prob=0.20,
        pixel_oe_weight=0.10,
    ),
    "femto_clean": RunPreset(
        name="femto_clean",
        description="Run 3: Clean ConvNeXt-V2-Femto 3-ch RGB linear-head baseline (CE only, no aux heads)",
        backbones=(_FEMTO_3CH,),
        use_asinh_6ch=False,
        head_type="linear",
        supcon_weight=0.0,
        npos_weight=0.0,
        use_pixel_oe=False,
    ),
    "ens_hybrid": RunPreset(
        name="ens_hybrid",
        description="Run 4: Compliant 2-model CNN+Attention hybrid (ConvNeXt-V2-Atto 3.39M + MobileViTv2-050 1.12M = 4.52M <= 5M) + Physics Aux + SupCon + VICReg + ViPER",
        backbones=(_ATTO_6CH, _MVIT2_6CH),
        use_asinh_6ch=True,
        asinh_alpha=10.0,
        head_type="subcenter_cosine",
        sub_centers=3,
        cosine_scale=16.0,
        supcon_weight=0.15,
        npos_weight=0.10,
        physics_aux_weight=0.10,
        vicreg_weight=0.05,
        use_viper=True,
        viper_prob=0.25,
        viper_weight=0.10,
        use_pixel_oe=False,
    ),
}


def get_preset(name: str) -> RunPreset:
    key = name.strip().lower()
    if key not in RUN_PRESETS:
        raise ValueError(f"Unknown run preset '{name}'. Available: {list(RUN_PRESETS.keys())}")
    return RUN_PRESETS[key]
