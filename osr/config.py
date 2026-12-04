"""Model registry, frozen giant registry, default hyperparameters, and paths for Galaxy OSR v3."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

# Keep Hugging Face / timm model cache inside workspace so training runs fully offline/sandboxed
_LOCAL_HF_CACHE = Path(__file__).resolve().parent.parent / "cache" / "_hf_cache"
os.environ.setdefault("HF_HOME", str(_LOCAL_HF_CACHE))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

KNOWN_CLASSES: tuple[str, ...] = ("altair", "deneb", "hadar", "naos", "vega")
UNKNOWN_LABEL: str = "unknown"
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(KNOWN_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(KNOWN_CLASSES)}

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CACHE_DIR = Path("cache")
DEFAULT_SUBMISSIONS_DIR = Path("submissions")

DEFAULT_MODELS: tuple[str, ...] = (
    "dinov2_reg4_base",
    "convnextv2_base",
    "eva02_base",
    "siglip_256",
    "convnextv2_tiny_asinh",
)
DEFAULT_FROZEN_MODELS: tuple[str, ...] = (
    "frozen_dinov2_reg4_large",
    "frozen_siglip_so400m",
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    timm_name: str
    img_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    is_vit: bool
    channels_last: bool
    default_viper: bool
    batch_size: int
    grad_accum: int
    lp_lr: float
    ft_lr: float
    llrd: float
    drop_path_rate: float
    weight_decay: float
    default_preprocess: str = "rgb"
    default_asinh_alpha: float = 10.0
    timm_kwargs: dict[str, Any] = field(default_factory=dict)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "dinov2_reg4_base": ModelSpec(
        name="dinov2_reg4_base",
        timm_name="vit_base_patch14_reg4_dinov2.lvd142m",
        img_size=252,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=True,
        channels_last=False,
        default_viper=True,
        batch_size=16,
        grad_accum=4,
        lp_lr=1e-3,
        ft_lr=1.5e-4,
        llrd=0.80,
        drop_path_rate=0.15,
        weight_decay=0.05,
        timm_kwargs={"img_size": 252, "dynamic_img_size": True},
    ),
    # Backward-compatible alias for v2 scripts
    "dinov2_reg4": ModelSpec(
        name="dinov2_reg4",
        timm_name="vit_base_patch14_reg4_dinov2.lvd142m",
        img_size=252,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=True,
        channels_last=False,
        default_viper=True,
        batch_size=16,
        grad_accum=4,
        lp_lr=1e-3,
        ft_lr=1.5e-4,
        llrd=0.80,
        drop_path_rate=0.15,
        weight_decay=0.05,
        timm_kwargs={"img_size": 252, "dynamic_img_size": True},
    ),
    "convnextv2_base": ModelSpec(
        name="convnextv2_base",
        timm_name="convnextv2_base.fcmae_ft_in22k_in1k",
        img_size=256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=False,
        channels_last=True,
        default_viper=False,
        batch_size=16,
        grad_accum=4,
        lp_lr=1e-3,
        ft_lr=1.5e-4,
        llrd=0.80,
        drop_path_rate=0.20,
        weight_decay=0.05,
        timm_kwargs={},
    ),
    "eva02_base": ModelSpec(
        name="eva02_base",
        timm_name="eva02_base_patch14_448.mim_in22k_ft_in22k_in1k",
        img_size=224,
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        is_vit=True,
        channels_last=False,
        default_viper=True,
        batch_size=16,
        grad_accum=4,
        lp_lr=1e-3,
        ft_lr=1.5e-4,
        llrd=0.80,
        drop_path_rate=0.15,
        weight_decay=0.05,
        timm_kwargs={"img_size": 224, "dynamic_img_size": True},
    ),
    "swinv2_base": ModelSpec(
        name="swinv2_base",
        timm_name="swinv2_base_window8_256.ms_in1k",
        img_size=256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=False,
        channels_last=False,
        default_viper=False,
        batch_size=16,
        grad_accum=4,
        lp_lr=1e-3,
        ft_lr=1.5e-4,
        llrd=0.80,
        drop_path_rate=0.20,
        weight_decay=0.05,
        timm_kwargs={},
    ),
    "siglip_256": ModelSpec(
        name="siglip_256",
        timm_name="vit_base_patch16_siglip_256.v2_webli",
        img_size=256,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        is_vit=True,
        channels_last=False,
        default_viper=True,
        batch_size=32,
        grad_accum=2,
        lp_lr=1e-3,
        ft_lr=1.5e-4,
        llrd=0.80,
        drop_path_rate=0.15,
        weight_decay=0.05,
        timm_kwargs={},
    ),
    "convnextv2_tiny": ModelSpec(
        name="convnextv2_tiny",
        timm_name="convnextv2_tiny.fcmae_ft_in22k_in1k",
        img_size=256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=False,
        channels_last=True,
        default_viper=False,
        batch_size=32,
        grad_accum=2,
        lp_lr=1e-3,
        ft_lr=2e-4,
        llrd=0.80,
        drop_path_rate=0.15,
        weight_decay=0.05,
        timm_kwargs={},
    ),
    "convnextv2_tiny_asinh": ModelSpec(
        name="convnextv2_tiny_asinh",
        timm_name="convnextv2_tiny.fcmae_ft_in22k_in1k",
        img_size=256,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=False,
        channels_last=True,
        default_viper=False,
        batch_size=32,
        grad_accum=2,
        lp_lr=1e-3,
        ft_lr=2e-4,
        llrd=0.80,
        drop_path_rate=0.15,
        weight_decay=0.05,
        default_preprocess="asinh",
        default_asinh_alpha=10.0,
        timm_kwargs={},
    ),
}

FROZEN_REGISTRY: dict[str, ModelSpec] = {
    "frozen_dinov2_reg4_large": ModelSpec(
        name="frozen_dinov2_reg4_large",
        timm_name="vit_large_patch14_reg4_dinov2.lvd142m",
        img_size=252,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        is_vit=True,
        channels_last=False,
        default_viper=False,
        batch_size=32,
        grad_accum=1,
        lp_lr=0.0,
        ft_lr=0.0,
        llrd=1.0,
        drop_path_rate=0.0,
        weight_decay=0.0,
        timm_kwargs={"img_size": 252, "dynamic_img_size": True},
    ),
    "frozen_siglip_so400m": ModelSpec(
        name="frozen_siglip_so400m",
        timm_name="vit_so400m_patch14_siglip_224.v2_webli",
        img_size=224,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        is_vit=True,
        channels_last=False,
        default_viper=False,
        batch_size=32,
        grad_accum=1,
        lp_lr=0.0,
        ft_lr=0.0,
        llrd=1.0,
        drop_path_rate=0.0,
        weight_decay=0.0,
        timm_kwargs={},
    ),
}


@dataclass
class TrainConfig:
    lp_epochs: int = 2
    ft_epochs: int = 12
    warmup_epochs: int = 1
    label_smoothing: float = 0.05
    supcon_weight: float = 0.15
    supcon_temp: float = 0.10
    supcon_dim: int = 128
    ema_decay: float = 0.997
    use_ema: bool = True
    use_viper: bool | None = None  # None -> use spec.default_viper
    viper_prob: float = 0.25
    viper_weight: float = 0.10
    viper_slice_ratio: float = 0.50
    preprocess: str | None = None  # None -> use spec.default_preprocess
    asinh_alpha: float | None = None  # None -> use spec.default_asinh_alpha
    artifact_aug_p: float = 0.15
    val_ratio: float = 0.10
    loco_val_ratio: float = 0.20
    num_workers: int = 6
    seed: int = 42
    amp: bool = True
    compile_model: bool = False
    grad_clip_norm: float = 1.0
    eval_batch_size: int = 64
    batch_size_override: int | None = None
    lr_override: float | None = None


def get_model_spec(name: str) -> ModelSpec:
    key = name.strip().lower()
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]
    if key in FROZEN_REGISTRY:
        return FROZEN_REGISTRY[key]
    raise ValueError(
        f"Unknown model '{name}'. Available FT: {list(MODEL_REGISTRY.keys())}, Frozen: {list(FROZEN_REGISTRY.keys())}"
    )
