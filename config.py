"""Plan B Configuration: matthieulel/convnextv2-femto-1k-224-galaxy10-decals-full-v2 (<= 5M, Zero LOCO)."""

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
GAL10_HF_REPO: str = "matthieulel/convnextv2-femto-1k-224-galaxy10-decals-full-v2"
BASE_GAL10_PATH: Path = Path("base/gal10_convnextv2_femto.safetensors")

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
class Gal10RunConfig:
    filename: str = "gal10_convnextv2_femto.safetensors"
    preprocess: str = "224_crop875_in1k"  # Locked strictly by holdout val probe (0.7527 map5 / 0.9093 LR)
    img_size: int = 224
    center_crop: bool = True
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    # Stage 0 linear head fit on cached 8xD4 emb_final
    head_epochs: int = 20
    head_lr: float = 3e-3
    head_wd: float = 1e-2
    head_label_smoothing: float = 0.05
    # Stage 1 gentle feature-preserving fine-tune
    ft_epochs: int = 6
    warmup_epochs: int = 1
    ft_lr: float = 5e-5
    llrd: float = 0.80
    weight_decay: float = 0.05
    ema_decay: float = 0.996
    ft_label_smoothing: float = 0.03
    kd10_weight: float = 1.0
    kd10_temp: float = 2.0
    l2sp_mean_weight: float = 2e-3
    grad_clip_norm: float = 1.0
    batch_size: int = 64
    eval_batch_size: int = 64
    num_workers: int = 6


GAL10_CFG = Gal10RunConfig()


@dataclass(frozen=True)
class OODConfig:
    val_ratio: float = 0.15
    seed: int = 42
    pca_k: int = 192  # Half of 384-d ConvNeXt-V2-Femto embedding
    shrink_lam_full: float = 0.10
    shrink_lam_pca: float = 0.05
    default_fusion: str = "F_50_50"
    default_id_quantile: float = 0.95
    q_sweep: tuple[float, ...] = (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98)
    export_qs: tuple[float, ...] = (0.92, 0.94, 0.95, 0.96, 0.97)
