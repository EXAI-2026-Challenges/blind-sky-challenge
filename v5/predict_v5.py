"""v5 strictly per-sample inductive, deterministic fp32 8xD4 predictor (hard-asserts <= 5,000,000 on load).

  python -m v5.predict_v5 --run fdv_nano_r12 [--fusion S_fdv_core] [--q 0.92] --out submissions/submission.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, DEFAULT_WEIGHTS_DIR, KNOWN_CLASSES, MAX_INFERENCE_PARAMS, UNKNOWN_LABEL
from ood_scoring import smoothed_val_quantile
from v5.branch_net import MultiBranchZoobot
from v5 import cues
from v5.common import _astro_cached, get_device, load_test_bundle
from v5.extract import extract_multibranch
from v5.gpu_data import GpuImageBank
from v5.ood_v5 import V5Scorer, load_bank


def load_run(run: str, weights_dir: Path, device: torch.device) -> tuple[MultiBranchZoobot, V5Scorer, dict, int]:
    rd = weights_dir / run
    non_bank = sorted(p for p in rd.glob("*.safetensors") if "bank" not in p.name.lower())
    total = 0
    for p in non_bank:
        with safe_open(str(p), framework="pt") as f:
            for k in f.keys():
                total += int(np.prod(f.get_slice(k).get_shape()))
    if total > MAX_INFERENCE_PARAMS:
        raise RuntimeError(f"COMPLIANCE FAILURE: {rd} non-bank elements {total:,} > {MAX_INFERENCE_PARAMS:,}")
    scorer, meta = load_bank(rd / "train_bank.safetensors")
    mp = rd / meta["model_filename"]
    with safe_open(str(mp), framework="pt") as f:
        mmeta = dict(f.metadata())
    net = MultiBranchZoobot.from_export(load_file(str(mp)), mmeta).to(device).eval()
    return net, scorer, meta, total


def tau_for(meta: dict, fusion: str, q: float | None) -> float:
    if q is None:
        return float(meta["taus"][fusion])
    return smoothed_val_quantile(meta["va_fusions"][fusion], q)


def predict_arrays(net: MultiBranchZoobot, scorer: V5Scorer, meta: dict, images_u8: np.ndarray, astro: np.ndarray,
                   device: torch.device, batch_size: int = 64) -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
    bank = GpuImageBank(images_u8, device)
    feats = extract_multibranch(net, bank, np.arange(len(images_u8)), net.roles, batch_size=batch_size)
    del bank
    blocks = scorer.blocks(feats, astro)
    preds = feats["T"]["logits"].argmax(-1).astype(np.int64)
    blocks.update(apply_post(scorer, meta, blocks, preds, astro, images_u8))
    return feats, blocks, preds


def apply_post(scorer: V5Scorer, meta: dict, blocks: dict[str, np.ndarray], preds: np.ndarray, astro: np.ndarray,
               images_u8: np.ndarray) -> dict[str, np.ndarray]:
    """Adds `S_final` (cue-stacked score) when the bank carries a post spec. Strictly per-sample."""
    post = meta.get("post")
    if not post:
        return {}
    nu = cues.nuisance_array(images_u8) if float(post.get("nuis_lam", 0.0)) > 0.0 else None
    return {"S_final": cues.compose(post, meta["cue_tensors"], blocks, preds, scorer.astro_scaler.transform(astro), nu,
                                    meta["phys_cal"])}


def load_test_from_csv(data_dir: Path, test_csv: Path) -> dict:
    """Competition interface: ids come from TEST_CSV (any order / subset), images from DATA_DIR/test/.
    Always decodes into a FRESH temp cache (cached astro features are only shape-checked, so a reused cache could be stale)."""
    from data import load_or_build_image_cache
    df = pd.read_csv(test_csv)
    df = pd.DataFrame({"id": df["id" if "id" in df.columns else df.columns[0]].astype(str)}).reset_index(drop=True)
    with tempfile.TemporaryDirectory() as td:
        images = load_or_build_image_cache(df, data_dir / "test", "test", cache_root=Path(td))
        astro = _astro_cached(images, Path(td), "test")
    return {"df": df, "ids": df["id"].to_numpy(), "images": images, "astro": astro}


def to_labels(preds: np.ndarray, scores: np.ndarray, tau: float) -> list[str]:
    return [UNKNOWN_LABEL if float(s) > tau else KNOWN_CLASSES[int(c)] for c, s in zip(preds, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--fusion", default=None)
    p.add_argument("--q", type=float, default=None, help="ID quantile for tau (default: bank's q=0.92)")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--test-csv", type=Path, default=None, help="competition mode: ids to answer (any order/subset); images in <data-dir>/test/")
    p.add_argument("--out", type=Path, default=Path("submissions/submission.csv"))
    a = p.parse_args()
    t0 = time.perf_counter()
    dev = get_device()
    net, scorer, meta, total = load_run(a.run, a.weights_dir, dev)
    fusion = a.fusion or meta["active_fusion"]
    T = load_test_from_csv(a.data_dir, a.test_csv) if a.test_csv else load_test_bundle(a.data_dir, a.cache_dir)
    _, blocks, preds = predict_arrays(net, scorer, meta, T["images"], T["astro"], dev)
    tau = tau_for(meta, fusion, a.q)
    sub = pd.DataFrame({"id": T["ids"], "label": to_labels(preds, blocks[fusion], tau)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(a.out, index=False)
    print(f"[predict_v5] {a.run} ({total:,} elems) fusion={fusion} tau={tau:+.4f} -> {a.out} in {time.perf_counter()-t0:.0f}s | "
          f"{sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
