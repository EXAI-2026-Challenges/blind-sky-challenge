"""Run the frozen v6 scoring study and export its diagnostics and passing candidate."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import time
from tempfile import TemporaryDirectory
import traceback

import cv2
import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from config import CLASS_TO_IDX, KNOWN_CLASSES, MAX_INFERENCE_PARAMS
from data import load_test_df
from ood_scoring import RankProbitCalibrator, simulate_per_class_uk
from v6.ood_v6 import T_KEYS, load_bank_v6
from v6.predict_v6 import tau_for_v6
from v8 import audit
from v8.extraction import extract, model_elements, read_cache, sha256, take_features, write_json
from v8.scoring import (
    Adjustments, FAMILIES, FUSION, PRIORS, PROBE_KINDS, PROBE_VARIANT, QUALITY, SPIRALS, VARIANTS,
    Predictions, choose_challenger, make_probes, predict_labels, promotion_gate, proxy_metrics, threshold,
)

RUN = "v6_dual_r8"
EXPECTED_ELEMENTS = 4_894_009
PARITY_CSV = f"{RUN}_{FUSION}_q92.csv"
PROBE_ORDER = ("attenuation_edit", "attenuation_sham", "phase_edit")


class TimeBudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    started: float
    seconds: float
    timings: dict

    @contextmanager
    def phase(self, name: str, minute: int):
        phase_started = time.monotonic()
        remaining = min(self.seconds * minute / 60, self.seconds - 5) - (phase_started - self.started)
        if remaining <= 0:
            raise TimeBudgetExceeded(f"Time budget exhausted before {name}")

        def expire(*_):
            raise TimeBudgetExceeded(f"Time budget exhausted during {name}")

        handler = signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        try:
            print(f"[v8] {name}", flush=True)
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
            self.timings[name] = round(time.monotonic() - phase_started, 3)


@dataclass
class Tensors:
    feats: dict
    astro: np.ndarray

    def take(self, indices: np.ndarray) -> Tensors:
        return Tensors(take_features(self.feats, indices), self.astro[indices])


@dataclass
class Study:
    scorer: object
    adjustments: Adjustments

    def scores(self, variant: str, data: Tensors, baseline: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        weight = {"ftd_025": 0.25, "ftd_075": 0.75}.get(variant)
        preds, _ = self.scorer.predict_closed(data.feats, ftd_w=weight)
        if baseline is None:
            baseline = self.scorer.blocks(data.feats, data.astro)[FUSION]
        return preds, self.adjustments.apply(variant, data.astro, preds, baseline)

    def export(self, variant: str, tau: float) -> dict[str, np.ndarray]:
        weights = {"ftd_025": 0.25, "ftd_075": 0.75}
        tensors = {
            "tau": np.array(tau), "ftd_weight": np.array(weights.get(variant, self.scorer.ftd_logit_w)),
            "temp_T": np.array(self.scorer.temps["T"]), "temp_ftd": np.array(self.scorer.temps["ftd"]),
        }
        for name, calibrator in self.scorer.calibrators.items():
            prefix = f"cal__{name}__"
            tensors[prefix + "x"] = calibrator.grid_x
            tensors[prefix + "z"] = calibrator.grid_z
            tensors[prefix + "meta"] = np.array([
                calibrator.q_lo, calibrator.q_hi, calibrator.z_lo, calibrator.z_hi,
                calibrator.slope_lo, calibrator.slope_hi,
            ])
        for key, value in self.adjustments.tensors.items():
            if key.startswith(f"{variant}_") or (variant == "morphology" and key in ("quality_center", "quality_scale")):
                tensors[key] = value
        return {key: np.array(value, order="C") for key, value in tensors.items()}

    @classmethod
    def restore(cls, original, tensors: dict[str, np.ndarray]) -> Study:
        shadow = copy(original)
        shadow.temps = {name: float(tensors[f"temp_{name}"]) for name in ("T", "ftd")}
        shadow.ftd_logit_w = float(tensors["ftd_weight"])
        shadow.calibrators = {}
        for key in tensors:
            if key.startswith("cal__") and key.endswith("__x"):
                name = key[5:-3]
                prefix = f"cal__{name}__"
                shadow.calibrators[name] = RankProbitCalibrator.from_tensors(
                    tensors[prefix + "x"], tensors[prefix + "z"], tensors[prefix + "meta"],
                )
        return cls(shadow, Adjustments(tensors))


def load_incumbent(artifacts: Path):
    model = artifacts / "model.safetensors"
    bank = artifacts / "train_bank.safetensors"
    csv = artifacts / PARITY_CSV
    missing = [path.name for path in (model, bank, csv) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Mount the exact v6 winner files in --artifacts-dir. Missing {', '.join(missing)}.")
    count = model_elements(model)
    if count != EXPECTED_ELEMENTS or count >= MAX_INFERENCE_PARAMS:
        raise ValueError(f"Unexpected v6 model element count: {count:,}")
    scorer, meta = load_bank_v6(bank)
    if (meta["run_name"] != RUN or meta["model_filename"] != model.name
            or meta["views"] != ["ftd", "fdv"] or FUSION not in meta["cal_fusions"]
            or scorer.ftd_logit_w != 0.5):
        raise ValueError("Bank does not match the v6 dual winner")
    return model, bank, csv, count, scorer, meta


def fit_study(original, bank: Path, data: Tensors, y: np.ndarray, labels: np.ndarray, astro: np.ndarray) -> Study:
    shadow = copy(original)
    shadow.fit_calibrators(shadow.raw_scores(data.feats, data.astro), data.feats, y)
    with safe_open(bank, framework="numpy") as src:
        train_astro = src.get_tensor("train_astro")
        if not np.array_equal(labels, src.get_tensor("train_labels")) or not np.allclose(
            astro, train_astro, rtol=1e-4, atol=1e-5,
        ):
            raise ValueError("Mounted v6 bank training rows do not match this dataset and split")
        tr = {
            b: {k: src.get_tensor(f"train__{b}__{k}") for k in keys}
            for b, keys in (("T", T_KEYS), ("ftd", ("emb_final", "emb_ctr")), ("fdv", ("emb_final", "emb_ctr")))
        }
    train_scores = shadow.blocks(tr, train_astro)[FUSION]
    return Study(shadow, Adjustments.fit(train_astro, labels, train_scores))


def cache_identity(model_hash: str, csv_hash: str, source: str, group: str) -> str:
    return hashlib.sha256(f"{model_hash}:{csv_hash}:{source}:{group}".encode()).hexdigest()


def feature_batch(args, model: Path, images: np.ndarray, ids: np.ndarray, identity: str, name: str) -> dict:
    identity = hashlib.sha256(identity.encode() + hashlib.sha256(memoryview(images)).digest()).hexdigest()
    cache = args.cache_dir / f"{name}_{identity[:16]}.npz"
    supplied = args.artifacts_dir / "feature_cache" / cache.name
    if name not in ("shuffled", "half"):
        hit = read_cache(supplied, ids, identity)
        if hit is not None:
            print(f"[v8] Mounted feature cache verified: {supplied.name}", flush=True)
            return hit
    with TemporaryDirectory(prefix=f"{name}_", dir=args.cache_dir) as work:
        if name in ("shuffled", "half"):
            cache = Path(work) / "audit_features.npz"
        return extract(
            model, images, ids, identity, cache, Path(work), args.out_dir / "workers.log", args.devices,
        )


def probe_sources(y: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    return np.concatenate([
        rng.choice(available, size=min(100, len(available)), replace=False)
        for c in SPIRALS if len(available := np.flatnonzero(y == c))
    ])


def split_batch(args, model, images, astro, ids, labels, indices, identity, name):
    y = labels[indices]
    sources = probe_sources(y)
    rows = indices[sources]
    probes = [make_probes(images[row], str(ids[row])) for row in rows]
    probe_imgs = np.stack([entry[kind] for kind in PROBE_ORDER for entry in probes])
    images_batch = np.concatenate((images[indices], probe_imgs))
    tagged = np.concatenate((ids[indices], *[
        np.char.add(ids[rows], f":{kind}") for kind in PROBE_ORDER
    ]))
    combined = Tensors(feature_batch(args, model, images_batch, tagged, identity, name),
                       np.concatenate((astro[indices], audit.descriptors(probe_imgs))))
    clean = np.arange(len(indices))
    probes_data = {
        kind: combined.take(np.arange(len(indices) + i * len(sources), len(indices) + (i + 1) * len(sources)))
        for i, kind in enumerate(PROBE_ORDER)
    }
    probes_data["phase_sham"] = probes_data["attenuation_sham"]
    return combined.take(clean), probes_data, sources


def assess(study: Study, variants, clean, probes, y, thresholds, split, bins, out) -> tuple[dict, list]:
    base_clean = study.scorer.blocks(clean.feats, clean.astro)[FUSION]
    base_probe = {k: study.scorer.blocks(d.feats, d.astro)[FUSION] for k, d in probes.items() if k != "phase_sham"}
    base_probe["phase_sham"] = base_probe["attenuation_sham"]
    results, rows = {}, []
    for variant in variants:
        cls, score = study.scores(variant, clean, base_clean)
        tau = thresholds.setdefault(variant, threshold(score))
        result = Predictions(predict_labels(cls, score, tau), {
            k: predict_labels(*study.scores(variant, probes[k], base_probe[k]), tau) for k in PROBE_KINDS
        })
        results[variant] = result
        audit.tables(out, split, variant, y, result.clean, clean.astro, bins)
        for prior in PRIORS:
            for family in FAMILIES:
                rows.append({
                    "split": split, "variant": variant, "prior": prior, "family": family, "threshold": tau,
                    **proxy_metrics(y, result.clean, result.probes[f"{family}_edit"], prior),
                })
    return results, rows


def predicted_csv(path: Path, ids: np.ndarray, predictions: np.ndarray):
    labels = np.asarray(audit.LABELS)[predictions]
    temp = path.with_suffix(".partial")
    pd.DataFrame({"id": ids, "label": labels}).to_csv(temp, index=False)
    temp.replace(path)


def compare_csv(path: Path, ids: np.ndarray, pred: np.ndarray) -> dict:
    ref = pd.read_csv(path, dtype=str)
    if list(ref.columns) != ["id", "label"] or ref.id.duplicated().any() or set(ref.id) != set(ids):
        raise ValueError("Reference CSV schema or IDs do not match competition test IDs")
    expected = ref.set_index("id").loc[ids, "label"].to_numpy()
    mismatch = np.flatnonzero(expected != np.asarray(audit.LABELS)[pred])
    return {"passed": len(mismatch) == 0, "rows": len(ids), "mismatches": len(mismatch)}


def test_predictions(
    args, model, reference_csv, original_scorer, meta, study, challenger, thresholds, clean_dev, clean_audit,
    y_dev, y_audit,
    provenance, report, candidate_passed,
):
    df = load_test_df(args.data_dir)
    ids = df.id.to_numpy(dtype=str)
    sample = pd.read_csv(args.data_dir / "sample_submission.csv", dtype=str)
    if (list(sample.columns) != ["id", "label"] or len(set(ids)) != len(ids)
            or sample.id.duplicated().any() or set(sample.id) != set(ids)):
        raise ValueError("Competition test IDs do not match sample_submission.csv")
    images, astro = audit.load_images_and_descriptors(args.data_dir, "test", ids, args.decoded_cache)
    dataset = sha256(args.data_dir / "test.csv")
    identity = cache_identity(provenance["model_sha256"], dataset, provenance["source_commit"], "test")
    report["test_csv_sha256"] = dataset
    test = Tensors(feature_batch(args, model, images, ids, identity, "test"), astro)
    v6_test_pred, _ = original_scorer.predict_closed(test.feats)
    v6_test_scores = original_scorer.blocks(test.feats, astro)[FUSION]
    v6_labels = predict_labels(v6_test_pred, v6_test_scores, tau_for_v6(meta, FUSION, 0.92))
    parity = compare_csv(reference_csv, ids, v6_labels)
    write_json(args.out_dir / "parity.json", parity)
    if not parity["passed"]:
        return "parity_failed", f"{parity['mismatches']} labels differed from the measured v6 submission."

    v6_dev_pred, _ = original_scorer.predict_closed(clean_dev.feats)
    v6_dev_scores = original_scorer.blocks(clean_dev.feats, clean_dev.astro)[FUSION]
    v6_audit_pred, _ = original_scorer.predict_closed(clean_audit.feats)
    v6_audit_scores = original_scorer.blocks(clean_audit.feats, clean_audit.astro)[FUSION]
    exact = (RUN, np.concatenate((y_dev, y_audit)), np.concatenate((v6_dev_pred, v6_audit_pred)),
             np.concatenate((v6_dev_scores, v6_audit_scores)), v6_test_pred, v6_test_scores)
    # Restore the shadow incumbent's 0.50 classifier weight for the comparison.
    shadow_dev_pred, _ = study.scorer.predict_closed(clean_dev.feats, ftd_w=0.5)
    shadow_dev_scores = study.scorer.blocks(clean_dev.feats, clean_dev.astro)[FUSION]
    shadow_test_pred, _ = study.scorer.predict_closed(test.feats, ftd_w=0.5)
    shadow_test_scores = study.scorer.blocks(test.feats, astro)[FUSION]
    sim_rows = [exact, ("v6_dev_calibration", y_dev, shadow_dev_pred, shadow_dev_scores,
                        shadow_test_pred, shadow_test_scores)]
    # A rejected challenger remains on the labeled training-derived benchmarks only.
    if candidate_passed:
        full_cls, full_scores = study.scores(challenger, test)
        dev_cls, dev_scores = study.scores(challenger, clean_dev)
        sim_rows.append((challenger, y_dev, dev_cls, dev_scores, full_cls, full_scores))
    write_json(args.out_dir / "simulator.json", {
        "method": "simulated, with the original v6 calibration and a development-calibrated comparison",
        "results": [
            {"variant": name, "prior": prior, **simulate_per_class_uk(y, pc, sc, pt, st, 0.92, prior)}
            for name, y, pc, sc, pt, st in sim_rows for prior in PRIORS
        ],
    })
    if not candidate_passed:
        return "kept_v6", "No challenger cleared the locked audit."

    tau = thresholds[challenger]
    full_labels = predict_labels(full_cls, full_scores, tau)
    shuffle = np.random.default_rng(123).permutation(len(ids))
    checks = {}
    for name, order in (("shuffled", shuffle), ("half", shuffle[: len(ids) // 2])):
        # Always re-extract this audit independently from the full prediction.
        check = Tensors(feature_batch(args, model, images[order], ids[order], f"{identity}:{name}", name), astro[order])
        pred, score = study.scores(challenger, check)
        mismatches = int(np.sum(predict_labels(pred, score, tau) != full_labels[order]))
        checks[name] = {"rows": len(order), "mismatches": mismatches,
                        "max_score_diff": float(np.max(np.abs(score - full_scores[order])))}
    passed = all(item["mismatches"] == 0 for item in checks.values())
    write_json(args.out_dir / "invariance.json", {"passed": passed, **checks})
    if not passed:
        return "invariance_failed", "Candidate labels changed when test rows were shuffled or subset."

    positions = pd.Index(ids).get_indexer(sample.id)
    predicted_csv(args.out_dir / "candidate_submission.csv", ids[positions], full_labels[positions])
    return "candidate_ready", "Locked audit, incumbent parity, and full-label invariance passed."


def run(args, budget: Budget, manifest: dict) -> tuple[str, str]:
    out = args.out_dir
    with budget.phase("training data audit", 8):
        df, images, astro, tr, held = audit.data_audit(args.data_dir, out, args.decoded_cache)
        audit.plot_profiles(out)
        profile = json.loads((out / "data_profile.json").read_text())
        if profile["duplicate_groups_across_v6_split"]:
            return "data_audit_failed", "Identical decoded images cross the v6 fit/holdout boundary."
        train_hash = sha256(args.data_dir / "train.csv")
        manifest["train_csv_sha256"] = train_hash
    with budget.phase("incumbent and feature extraction", 30):
        model, bank, reference_csv, elements, original, meta = load_incumbent(args.artifacts_dir)
        hashes = {"model_sha256": sha256(model), "bank_sha256": sha256(bank), "reference_csv_sha256": sha256(reference_csv)}
        manifest.update(hashes, incumbent_elements=elements)
        old_report = args.artifacts_dir / "eval_v6_report.json"
        if old_report.is_file():
            saved = json.loads(old_report.read_text()).get("gate_reports", {}).get(f"{FUSION}_q92")
            if saved is not None:
                write_json(out / "historical_v6_q92.json", {"reported_kaggle_score": 0.78426, "evaluation": saved})
        y = df.label.map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        ids = df.id.to_numpy(dtype=str)
        dev, held_audit = (np.sort(idx) for idx in train_test_split(
            held, test_size=0.5, stratify=y[held], random_state=42,
        ))
        split_ids = pd.DataFrame({"id": ids, "split": "fit"})
        split_ids.loc[dev, "split"] = "development"
        split_ids.loc[held_audit, "split"] = "audit"
        split_ids.to_csv(out / "split_ids.csv", index=False)

        def load_split(indices, name):
            identity = cache_identity(hashes["model_sha256"], train_hash, manifest["cache_source"], name)
            return split_batch(args, model, images, astro, ids, y, indices, identity, name)

        clean_dev, dev_probes, _ = load_split(dev, "development")
        clean_audit, audit_probes, pairs = load_split(held_audit, "audit")
        if args.train_probe_head:
            rng = np.random.default_rng(43)
            fit_ids = np.concatenate([rng.choice(tr[y[tr] == c], size=360, replace=False) for c in SPIRALS])
            print(f"[v8] Generating training-only probes from {len(fit_ids)} spirals", flush=True)
            fit_probes = [make_probes(images[row], str(ids[row])) for row in fit_ids]
            fit_astro = [
                audit.descriptors(np.stack([probe[k] for probe in fit_probes]))
                for k in ("attenuation_sham", "attenuation_edit")
            ]
        del images

    with budget.phase("scoring and locked audit", 43):
        bins = {k: np.quantile(astro[tr, col], (0.25, 0.50, 0.75)) for k, col in QUALITY.items()}
        write_json(out / "quality_bins.json", {k: v.tolist() for k, v in bins.items()})
        study = fit_study(original, bank, clean_dev, y[dev], y[tr], astro[tr])
        variants = VARIANTS
        if args.train_probe_head:
            study.adjustments.fit_probe_head(astro[fit_ids], *fit_astro)
            variants += (PROBE_VARIANT,)
        thresholds = {}
        development, rows = assess(study, variants, clean_dev, dev_probes, y[dev], thresholds, "dev", bins, out)
        payloads = {v: study.export(v, thresholds[v]) for v in variants[1:]}
        totals = {v: elements + sum(int(a.size) for a in p.values()) for v, p in payloads.items()}
        chosen = choose_challenger(y[dev], development, totals)
        lock = {"challenger": chosen, "thresholds": thresholds, "inference_elements": totals}
        write_json(out / "locked_candidate.json", lock)
        audit_results, audit_rows = assess(
            study, ("v6", chosen), clean_audit, audit_probes, y[held_audit], thresholds, "audit", bins, out,
        )
        report = promotion_gate(y[held_audit], pairs, audit_results["v6"], audit_results[chosen])
        report["checks"]["strict_element_limit"] = totals[chosen] < MAX_INFERENCE_PARAMS
        report["passed"] = all(report["checks"].values())
        write_json(out / "promotion.json", {**lock, **report})
        pd.DataFrame(rows + audit_rows).to_csv(out / "metrics.csv", index=False)
        manifest.update(challenger=chosen, challenger_elements=totals[chosen])

    with budget.phase("test prediction and invariance", 55):
        exported_study = study
        candidate = out / ".postprocess.partial"
        if report["passed"]:
            # Round-trip the exact tensors used for scoring before checking exported predictions.
            save_file(payloads[chosen], candidate, metadata={
                "variant": chosen, "model_sha256": hashes["model_sha256"], "bank_sha256": hashes["bank_sha256"],
            })
            exported_study = Study.restore(original, load_file(candidate))
            old_labels = predict_labels(*study.scores(chosen, clean_audit), thresholds[chosen])
            new_labels = predict_labels(*exported_study.scores(chosen, clean_audit), thresholds[chosen])
            if not np.array_equal(old_labels, new_labels):
                raise ValueError("Fitted scoring artifact did not reproduce audit labels")
        status, message = test_predictions(
            args, model, reference_csv, original, meta, exported_study, chosen, thresholds, clean_dev, clean_audit,
            y[dev], y[held_audit],
            hashes | {"source_commit": manifest["cache_source"]}, manifest, report["passed"],
        )
        if status == "candidate_ready":
            candidate.replace(out / "postprocess.safetensors")
        else:
            candidate.unlink(missing_ok=True)
        return status, message


def predict(args) -> None:
    import torch

    from v6.predict_v6 import load_run_v6

    artifact = args.artifacts_dir
    model = artifact / "model.safetensors"
    bank = artifact / "train_bank.safetensors"
    with safe_open(args.fitted, framework="numpy") as src:
        metadata = dict(src.metadata() or {})
    if metadata.get("model_sha256") != sha256(model) or metadata.get("bank_sha256") != sha256(bank):
        raise ValueError("Fitted scoring artifact was built for a different v6 winner")
    variant = metadata.get("variant")
    if variant not in (*VARIANTS[1:], PROBE_VARIANT):
        raise ValueError("Invalid fitted scoring variant")
    tensors = load_file(args.fitted)
    if model_elements(model) + sum(v.size for v in tensors.values()) >= MAX_INFERENCE_PARAMS:
        raise ValueError("Candidate is at or above the 5M inference element limit")

    # The v6 loader expects a weights parent; load the mounted input regardless of its directory name.
    with TemporaryDirectory(prefix="v8_predict_") as root:
        weights = Path(root)
        (weights / RUN).symlink_to(artifact.resolve(), target_is_directory=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net, original, meta, _ = load_run_v6(RUN, weights, device)
    ids = load_test_df(args.data_dir).id.to_numpy(dtype=str)
    images = audit.images_for(args.data_dir / "test", ids)
    astro = audit.descriptors(images)
    from v6.common import extract_multibranch_alb

    feats = extract_multibranch_alb(net, images, np.arange(len(ids)), [None, *meta["views"]], device, num_workers=0)
    study = Study.restore(original, tensors)
    labels = predict_labels(*study.scores(variant, Tensors(feats, astro)), float(tensors["tau"]))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    predicted_csv(args.out_csv, ids, labels)


def main() -> None:
    entered = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("v8_results"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache/v8"))
    parser.add_argument("--decoded-cache", type=Path, help="Optional local, ID-aligned decoded images and astro features")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--train-probe-head", action="store_true", help="Fit and evaluate an additional compact scoring head")
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--elapsed-seconds", type=float, default=0)
    parser.add_argument("--fitted", type=Path, help="Predict with previously exported v8 scoring tensors")
    parser.add_argument("--out-csv", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.fitted is not None:
        with threadpool_limits(limits=2):
            predict(args)
        return
    if args.max_seconds <= 0 or args.max_seconds > 3600 or args.elapsed_seconds < 0:
        parser.error("The one-hour budget requires 0 < --max-seconds <= 3600 and nonnegative elapsed time.")
    args.devices = tuple(d.strip() for d in args.devices.split(",") if d.strip())
    if args.devices != ("cpu",):
        import torch
        valid_devices = args.devices == ("0",) or (len(args.devices) == 2 and set(args.devices) == {"0", "1"})
        if not valid_devices or torch.cuda.device_count() < len(args.devices):
            parser.error("Choose --devices 0 for one GPU, --devices 0,1 for two, or --devices cpu.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if any(args.out_dir.iterdir()):
        parser.error("--out-dir must be empty")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    budget = Budget(entered - args.elapsed_seconds, args.max_seconds, timings)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    runtime_files = ("__init__.py", "audit.py", "extraction.py", "run_sandbox.py", "scoring.py")
    runtime = Path(__file__).resolve().parent
    runtime_hash = hashlib.sha256("".join(sha256(runtime / name) for name in runtime_files).encode()).hexdigest()
    manifest = {"status": "running", "source_commit": source, "devices": list(args.devices),
                "v8_runtime_sha256": runtime_hash, "cache_source": f"{source}:{runtime_hash}",
                "timings_seconds": timings, "budget_seconds": args.max_seconds, "reference_kaggle_score": 0.78426}
    write_json(args.out_dir / "manifest.json", manifest)
    try:
        with threadpool_limits(limits=2):
            status, message = run(args, budget, manifest)
    except TimeBudgetExceeded as exc:
        status, message = "timeout", str(exc)
    except FileNotFoundError as exc:
        status, message = "missing_inputs", str(exc)
    except Exception as exc:
        (args.out_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        status, message = "failed", str(exc)
    if status != "candidate_ready":
        for name in ("candidate_submission.csv", "postprocess.safetensors", ".postprocess.partial"):
            (args.out_dir / name).unlink(missing_ok=True)
    manifest.update(status=status, detail=message, elapsed_seconds=round(time.monotonic() - budget.started, 3))
    write_json(args.out_dir / "manifest.json", manifest)
    audit.package(args.out_dir)
    print(f"[v8] {status}. {message}\n[v8] Results: {args.out_dir}", flush=True)
    if status in {"failed", "parity_failed", "invariance_failed", "data_audit_failed"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
