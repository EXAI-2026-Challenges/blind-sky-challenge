"""Configuration for Zoobot ConvNeXt-Nano Teacher -> <= 5M Relational/Embedding KD Pipeline (Zero LOCO)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

_LOCAL_HF_CACHE = Path(__file__).resolve().parent / "cache" / "_hf_cache"
os.environ.setdefault("HF_HOME", str(_LOCAL_HF_CACHE))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

KNOWN_CLASSES: tuple[str, ...] = ("altair", "deneb", "hadar", "naos", "vega")
UNKNOWN_LABEL: str = "unknown"
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(KNOWN_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(KNOWN_CLASSES)}

MAX_INFERENCE_PARAMS: int = 5_000_000

ZOOBOT_HF_REPO: str = "mwalmsley/zoobot-encoder-efficientnet_b0"
TEACHER_HF_REPO: str = "mwalmsley/zoobot-encoder-convnext_nano"
FEMTO_HF_REPO: str = "timm/convnextv2_femto.fcmae_ft_in1k"
MICRO_HF_REPO: str = "timm/mobilenetv2_050.lamb_in1k"

BASE_ZOOBOT_PATH: Path = Path("base/zoobot_efficientnet_b0.safetensors")
BASE_TEACHER_PATH: Path = Path("base/zoobot_convnext_nano.safetensors")
BASE_FEMTO_PATH: Path = Path("base/convnextv2_femto.safetensors")
BASE_MICRO_PATH: Path = Path("base/mobilenetv2_050.safetensors")

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CACHE_DIR = Path("cache")
DEFAULT_WEIGHTS_DIR = Path("weights")
DEFAULT_OUTPUTS_DIR = Path("outputs")
DEFAULT_SUBMISSIONS_DIR = Path("submissions")

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
UNIT_MEAN: tuple[float, float, float] = (0.0, 0.0, 0.0)
UNIT_STD: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class ModelRunConfig:
    model_key: str        # "zoobot", "femto", "zoobot_cnx_nano", "micro_6ch"
    filename: str
    img_size: int
    in_chans: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    asinh_alpha: float = 10.0
    lp_epochs: int = 2
    lp_lr: float = 3e-3
    ft_epochs: int = 12
    warmup_epochs: int = 1
    ft_lr: float = 1.5e-4
    llrd: float = 0.80
    weight_decay: float = 0.01
    l2sp_weight: float = 1e-3
    label_smoothing: float = 0.05
    ema_decay: float = 0.996
    grad_clip_norm: float = 1.0
    batch_size: int = 64
    eval_batch_size: int = 64
    num_workers: int = 6


# Step 1: Modern Galaxy Zoo ConvNeXt-Nano Teacher (14.96M, training-only, NEVER saved in weights/)
TEACHER_CNX_NANO_CFG = ModelRunConfig(
    model_key="zoobot_cnx_nano",
    filename="zoobot_convnext_nano_ft.safetensors",
    img_size=224,
    in_chans=3,
    mean=UNIT_MEAN,
    std=UNIT_STD,
    lp_epochs=2,
    lp_lr=3e-3,
    ft_epochs=10,
    warmup_epochs=1,
    ft_lr=1.5e-4,
    llrd=0.80,
    weight_decay=0.01,
    l2sp_weight=1e-3,
    label_smoothing=0.05,
    ema_decay=0.996,
)

# Step 2: Self-Contained Control — Clean CE + L2-SP Zoobot EfficientNet-B0 (4,056,018 elems <= 5M)
ZOOBOT_E0_L2SP_CFG = ModelRunConfig(
    model_key="zoobot",
    filename="zoobot_efficientnet_b0.safetensors",
    img_size=224,
    in_chans=3,
    mean=UNIT_MEAN,
    std=UNIT_STD,
    lp_epochs=2,
    lp_lr=3e-3,
    ft_epochs=12,
    warmup_epochs=1,
    ft_lr=1.5e-4,
    llrd=0.80,
    weight_decay=0.01,
    l2sp_weight=1e-3,
    label_smoothing=0.05,
    ema_decay=0.996,
)

# Step 3A: Student A — Distilled Zoobot EfficientNet-B0 (4,056,018 elems <= 5M)
ZOOBOT_E0_KD_CFG = ModelRunConfig(
    model_key="zoobot",
    filename="zoobot_efficientnet_b0.safetensors",
    img_size=224,
    in_chans=3,
    mean=UNIT_MEAN,
    std=UNIT_STD,
    lp_epochs=2,
    lp_lr=3e-3,
    ft_epochs=16,
    warmup_epochs=1,
    ft_lr=2.0e-4,
    llrd=0.82,
    weight_decay=0.01,
    l2sp_weight=5e-4,
    label_smoothing=0.03,
    ema_decay=0.996,
)

# Step 3B: Student B — Distilled ConvNeXt-V2-Femto (4,850,165 elems <= 5M, ZERO BatchNorm!)
FEMTO_KD_CFG = ModelRunConfig(
    model_key="femto",
    filename="convnextv2_femto.safetensors",
    img_size=224,
    in_chans=3,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    lp_epochs=2,
    lp_lr=3e-3,
    ft_epochs=22,
    warmup_epochs=2,
    ft_lr=3.5e-4,
    llrd=0.82,
    weight_decay=0.05,
    l2sp_weight=0.0,
    label_smoothing=0.03,
    ema_decay=0.996,
)


@dataclass(frozen=True)
class KDConfig:
    """Relational + Embedding + Logit Knowledge Distillation weights."""
    w_ce: float = 0.30
    w_kd: float = 0.70
    kd_temp: float = 2.0
    w_cos: float = 1.5
    w_ctr: float = 0.5
    w_rel: float = 2.0


@dataclass(frozen=True)
class OODConfig:
    val_ratio: float = 0.15
    seed: int = 42
    pca_k: int = 256
    shrink_lam_full: float = 0.10
    shrink_lam_pca: float = 0.05
    default_id_quantile: float = 0.92
    q_sweep: tuple[float, ...] = (0.90, 0.92, 0.94, 0.95)
    # Fixed inductive fusion weights (zero test peeking, zero LOCO overfitting)
    solo_norm5_w: float = 0.95
    solo_astro_w: float = 0.05
    hybrid_zoobot_logit_w: float = 0.85
    hybrid_micro_logit_w: float = 0.15
    hybrid_zoobot_ood_w: float = 0.82
    hybrid_micro_ood_w: float = 0.08
    hybrid_disagree_ood_w: float = 0.05
    hybrid_astro_ood_w: float = 0.05
