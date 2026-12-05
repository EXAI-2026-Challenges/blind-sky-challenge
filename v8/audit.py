"""Training data profiles, result tables, and Kaggle-downloadable diagnostics."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from astro_features import ASTRO_DIM, extract_astro_batch
from config import KNOWN_CLASSES
from data import build_holdout_split, decode_one, load_train_df, resolve_image_path
from v8.extraction import atomic_bytes, write_json
from v8.scoring import QUALITY, UNKNOWN, clean_metrics

LABELS = (*KNOWN_CLASSES, "unknown")


def images_for(root: Path, ids: np.ndarray) -> np.ndarray:
    paths = [resolve_image_path(root, str(image_id)) for image_id in ids]
    images = np.empty((len(paths), 256, 256, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, img in enumerate(pool.map(decode_one, paths)):
            images[i] = img
    return images


def descriptors(images: np.ndarray) -> np.ndarray:
    values = extract_astro_batch(images, num_threads=4)
    if values.shape != (len(images), ASTRO_DIM) or not np.isfinite(values).all():
        raise ValueError("Invalid image descriptors")
    return values


def load_images_and_descriptors(
    data: Path, split: str, ids: np.ndarray, decoded_cache: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if decoded_cache is not None:
        try:
            cached_ids = np.load(decoded_cache / f"{split}_ids.npy", allow_pickle=False)
            astro = np.load(decoded_cache / f"{split}_astro_88d.npy", allow_pickle=False)
            images = np.load(decoded_cache / f"{split}_images.npy", mmap_mode="r", allow_pickle=False)
            if (np.array_equal(ids, cached_ids) and images.shape == (len(ids), 256, 256, 3)
                    and images.dtype == np.uint8 and astro.shape == (len(ids), ASTRO_DIM)
                    and np.isfinite(astro).all()):
                print(f"[v8] Reusing ID-aligned decoded {split} cache", flush=True)
                return images, astro
        except (OSError, ValueError):
            pass
    images = images_for(data / split, ids)
    return images, descriptors(images)


def data_audit(data: Path, out: Path, decoded_cache: Path | None = None) -> tuple:
    train = load_train_df(data)
    ids = train.id.to_numpy(dtype=str)
    if len(set(ids)) != len(ids) or set(train.label) != set(KNOWN_CLASSES):
        raise ValueError("Training CSV must have unique IDs and the five known classes")
    tr, holdout = build_holdout_split(train)
    images, astro = load_images_and_descriptors(data, "train", ids, decoded_cache)
    hashes = [hashlib.blake2b(img, digest_size=16).hexdigest() for img in images]
    buckets = Counter(hashes)
    roughness_size = {}
    for c in ("naos", "vega"):
        group = train.label.to_numpy() == c
        corr = pd.DataFrame(astro[group][:, [16, 62]]).corr(method="spearman").iat[0, 1]
        roughness_size[c] = float(corr) if np.isfinite(corr) else None
    write_json(out / "data_profile.json", {
        "rows": len(ids), "unique_ids": len(set(ids)),
        "label_counts": {name: int(n) for name, n in train.label.value_counts().items()},
        "identical_decoded_groups": sum(count > 1 for count in buckets.values()),
        "duplicate_rows": len(ids) - len(buckets),
        "duplicate_groups_across_v6_split": len(set(np.asarray(hashes)[tr]) & set(np.asarray(hashes)[holdout])),
        "descriptor_count": astro.shape[1],
        "nonfinite_descriptors": 0,
        "roughness_size_spearman": roughness_size,
    })

    rows = []
    chosen = {**QUALITY, "spiral_coherence": 47, "phase_twist_mid_out": 58, "outer_roughness": 62}
    for name in KNOWN_CLASSES:
        group = train.label.to_numpy() == name
        for feature, col in chosen.items():
            lo, med, hi = np.quantile(astro[group, col], (0.10, 0.50, 0.90))
            rows.append({"class": name, "feature": feature, "n": int(group.sum()), "p10": lo, "median": med, "p90": hi})
    pd.DataFrame(rows).to_csv(out / "descriptor_profiles.csv", index=False)
    return train, images, astro, tr, holdout


def tables(
    out: Path, split: str, variant: str, y: np.ndarray, predictions: np.ndarray,
    astro: np.ndarray, bins: dict[str, np.ndarray],
) -> None:
    rows = []
    for c, label in enumerate(KNOWN_CLASSES):
        group = y == c
        for f, col in QUALITY.items():
            which = np.searchsorted(bins[f], astro[:, col], side="right")
            for bucket in range(4):
                sel = group & (which == bucket)
                if sel.any():
                    rows.append({
                        "class": label, "feature": f, "quartile": bucket + 1, "n": int(sel.sum()),
                        **clean_metrics(y[sel], predictions[sel]),
                    })
    pd.DataFrame(rows).to_csv(out / f"{split}_{variant}_slices.csv", index=False)
    counts = np.bincount((UNKNOWN + 1) * y + predictions, minlength=(UNKNOWN + 1) ** 2)
    pd.DataFrame(counts.reshape(UNKNOWN + 1, UNKNOWN + 1)[:UNKNOWN],
                 index=KNOWN_CLASSES, columns=LABELS).to_csv(out / f"{split}_{variant}_confusion.csv")


def plot_profiles(out: Path) -> None:
    try:
        import matplotlib
    except ModuleNotFoundError:
        print("[v8] matplotlib unavailable. Descriptor profiles are available as CSV.", flush=True)
        return
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    p = pd.read_csv(out / "descriptor_profiles.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, feature in zip(axes, ("half_light_radius", "outer_roughness")):
        values = p[p.feature == feature]
        ax.errorbar(values["class"], values["median"],
                    yerr=[values["median"] - values.p10, values.p90 - values["median"]], fmt="o", capsize=4)
        ax.set_title(feature.replace("_", " ").capitalize())
        ax.set_ylabel("Median and 10th–90th percentile")
    fig.savefig(out / "training_profiles.png", dpi=140)
    plt.close(fig)


def package(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    profile_path = out / "data_profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
    gate_file = out / "promotion.json"
    gate = json.loads(gate_file.read_text()) if gate_file.is_file() else {}
    lines = [
        "# Blind Sky v8 sandbox", "", f"**Status** {manifest['status']}", "",
        f"**Detail** {manifest.get('detail', '')}", "",
        f"**Labeled training images** {profile.get('rows', 'unavailable')}", "",
        f"**Challenger** {gate.get('challenger', 'none')}", "",
        f"**Locked probe audit** {gate.get('passed', 'unavailable')}", "",
    ]
    if profile.get("roughness_size_spearman"):
        correlations = profile["roughness_size_spearman"]
        lines.extend([
            "**Outer roughness versus half-light radius** " + ", ".join(
                f"{name} {value:+.2f}" for name, value in correlations.items() if value is not None
            ),
            "",
        ])
    if gate:
        lines += [
            f"**Proxy score gains** " + ", ".join(f"{k} {v:+.4f}" for k, v in gate["proxy_gains"].items()),
            "",
            f"**Paired 95% interval** {gate['paired_ci95'][0]:+.4f} to {gate['paired_ci95'][1]:+.4f}",
            "",
            f"**Challenger elements** {gate['inference_elements'][gate['challenger']]:,}",
            "",
            "**Promotion checks**",
            "",
            *(f"- {name.replace('_', ' ')} · {'pass' if passed else 'fail'}" for name, passed in gate["checks"].items()),
            "",
        ]
    lines += [
        "Probe metrics use edited training images. Sim297 and Sim302 use unlabeled test predictions and assumed priors.",
        "The mounted v6 checkpoint is the starting point. Cold offline training reproducibility is a separate audit.",
    ]
    atomic_bytes(out / "report.md", ("\n".join(lines) + "\n").encode())
    archive = out / ".diagnostics.partial.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as dest:
        for file in sorted(out.iterdir()):
            if file.is_file() and file.suffix in (".csv", ".json", ".log", ".md", ".png") and not file.name.startswith("."):
                dest.write(file, file.name)
    archive.replace(out / "diagnostics.zip")
