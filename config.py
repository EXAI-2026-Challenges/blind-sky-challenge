"""Configuration for Phase 1 (v4_master, 4.056M) + Phase 2 (5-Fold Shared-Base Zoobot LoRA, 4.746M <= 5M)."""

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

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CACHE_DIR = Path("cache")
DEFAULT_WEIGHTS_DIR = Path("weights")
DEFAULT_OUTPUTS_DIR = Path("outputs")
DEFAULT_SUBMISSIONS_DIR = Path("submissions")

UNIT_MEAN: tuple[float, float, float] = (0.0, 0.0, 0.0)
UNIT_STD: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class LoRA5FoldConfig:
    filename: str = "zoobot_5fold_lora.safetensors"
    img_size: int = 224
    in_chans: int = 3
    mean: tuple[float, float, float] = UNIT_MEAN
    std: tuple[float, float, float] = UNIT_STD
    num_folds: int = 5
    lora_rank: int = 4
    lora_alpha: float = 8.0
    epochs: int = 12
    warmup_epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    ema_decay: float = 0.995
    grad_clip_norm: float = 1.0
    outer_star_p: float = 0.15
    batch_size: int = 64
    eval_batch_size: int = 64
    num_workers: int = 6
    seed: int = 42


LORA_CFG = LoRA5FoldConfig()


@dataclass(frozen=True)
class OODConfig:
    val_ratio: float = 0.15
    seed: int = 42
    react_q_hi: float = 0.98
    react_q_2side_lo: float = 0.03
    react_q_2side_hi: float = 0.97
    pca_k: int = 256
    studt_pca_k: int = 128
    studt_df: float = 10.0
    studt_shrink_pool: float = 0.50
    shrink_lam_full: float = 0.10
    shrink_lam_pca: float = 0.05
    xmod_ridge_alpha: float = 10.0
    xmod_maha_lam: float = 0.05
    rev_drift_ridge_alpha: float = 10.0
    rev_drift_maha_lam: float = 0.10
    default_id_quantile: float = 0.92
    q_sweep: tuple[float, ...] = (0.89, 0.90, 0.91, 0.92, 0.93, 0.94)
    export_qs: tuple[float, ...] = (0.90, 0.91, 0.92, 0.93, 0.94)
