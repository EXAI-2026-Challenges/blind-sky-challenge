"""Configuration for Zoobot Final Push: 4-Seed Gentle Model Soup + v3_spatial_norm (4.056M <= 5M, Zero LOCO)."""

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
BASE_ZOOBOT_PATH: Path = Path("base/zoobot_efficientnet_b0.safetensors")
MODEL_FILENAME: str = "zoobot_efficientnet_b0.safetensors"

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CACHE_DIR = Path("cache")
DEFAULT_WEIGHTS_DIR = Path("weights")
DEFAULT_OUTPUTS_DIR = Path("outputs")
DEFAULT_SUBMISSIONS_DIR = Path("submissions")

UNIT_MEAN: tuple[float, float, float] = (0.0, 0.0, 0.0)
UNIT_STD: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class SoupMemberSpec:
    member_id: int
    seed: int
    ft_epochs: int
    ft_lr: float
    llrd: float
    label_smoothing: float


SOUP_MEMBERS: tuple[SoupMemberSpec, ...] = (
    SoupMemberSpec(member_id=0, seed=42, ft_epochs=10, ft_lr=1.5e-4, llrd=0.80, label_smoothing=0.05),
    SoupMemberSpec(member_id=1, seed=101, ft_epochs=10, ft_lr=1.3e-4, llrd=0.80, label_smoothing=0.05),
    SoupMemberSpec(member_id=2, seed=202, ft_epochs=11, ft_lr=1.6e-4, llrd=0.78, label_smoothing=0.04),
    SoupMemberSpec(member_id=3, seed=303, ft_epochs=9, ft_lr=1.4e-4, llrd=0.82, label_smoothing=0.05),
)


@dataclass(frozen=True)
class ZoobotSoupConfig:
    img_size: int = 224
    in_chans: int = 3
    mean: tuple[float, float, float] = UNIT_MEAN
    std: tuple[float, float, float] = UNIT_STD
    readout: str = "ctr_blend"  # 0.5 * emb_final + 0.5 * emb_ctr -> nn.Linear(1280, 5)
    lp_epochs: int = 15
    lp_lr: float = 3e-3
    lp_wd: float = 1e-2
    warmup_epochs: int = 1
    weight_decay: float = 0.05
    ema_decay: float = 0.996
    grad_clip_norm: float = 1.0
    batch_size: int = 64
    eval_batch_size: int = 64
    num_workers: int = 6


SOUP_CFG = ZoobotSoupConfig()


@dataclass(frozen=True)
class OODConfig:
    val_ratio: float = 0.15
    seed: int = 42
    pca_k: int = 256
    shrink_lam_full: float = 0.10
    shrink_lam_pca: float = 0.05
    norm7_weight: float = 0.95
    astro_weight: float = 0.05
    default_id_quantile: float = 0.92
    q_sweep: tuple[float, ...] = (0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95)
    export_qs: tuple[float, ...] = (0.89, 0.90, 0.91, 0.92, 0.93, 0.94)
