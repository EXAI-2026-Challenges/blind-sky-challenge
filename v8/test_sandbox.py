"""Regression checks for the v8 audit, artifact parity, and fail-closed exports."""
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
from safetensors.numpy import load_file, save_file

from ood_scoring import RankProbitCalibrator
from v8.audit import package
from v8.extraction import KEYS, read_cache, save_cache, write_json
from v8.run_sandbox import Budget, Study, Tensors, TimeBudgetExceeded, compare_csv, predicted_csv
from v8.run_sandbox import test_predictions as evaluate_predictions
from v8.scoring import (
    Adjustments, PROBE_KINDS, PROBE_VARIANT, Predictions, make_probes, promotion_gate, proxy_metrics,
)


class SandboxTests(unittest.TestCase):
    def test_cache_requires_digest_and_exact_order(self):
        ids = np.asarray(["one", "two"])
        data = {branch: {key: np.ones((2, 3), dtype=np.float32) for key in keys} for branch, keys in KEYS.items()}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cache.npz"
            save_cache(path, data, ids, "model-version")
            self.assertIsNotNone(read_cache(path, ids, "model-version"))
            self.assertIsNone(read_cache(path, ids[::-1], "model-version"))
            self.assertIsNone(read_cache(path, ids, "another-version"))
            path.write_bytes(b"truncated archive")
            self.assertIsNone(read_cache(path, ids, "model-version"))

    def test_parity_compares_all_labels_by_id(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "reference.csv"
            predicted_csv(path, np.asarray(["002", "001"]), np.asarray([5, 0]))
            self.assertTrue(compare_csv(path, np.asarray(["001", "002"]), np.asarray([0, 5]))["passed"])
            self.assertEqual(compare_csv(path, np.asarray(["001", "002"]), np.asarray([1, 5]))["mismatches"], 1)
            pd.DataFrame({"id": ["001", "001"], "label": ["naos", "vega"]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                compare_csv(path, np.asarray(["001", "002"]), np.asarray([0, 5]))

    def test_proxy_gate_requires_positive_gain_and_protects_real_spirals(self):
        y = np.repeat(np.arange(5), 100)
        sources = np.flatnonzero(y >= 3)
        base = Predictions(y.copy(), {k: y[sources].copy() for k in PROBE_KINDS})
        edits = {k: (np.full(len(sources), 5) if k.endswith("edit") else y[sources].copy()) for k in PROBE_KINDS}
        passing = Predictions(y.copy(), edits)
        self.assertTrue(promotion_gate(y, sources, base, passing, repeats=30)["passed"])
        self.assertFalse(promotion_gate(y, sources, base, base, repeats=30)["passed"])
        passing.clean[sources[:5]] = 5
        result = promotion_gate(y, sources, base, passing, repeats=30)
        self.assertFalse(result["checks"]["spiral_recall"])
        self.assertFalse(result["passed"])
        self.assertEqual(proxy_metrics(y, y, np.full(len(sources), 5), 0.297)["proxy_uk"], 1.0)

    def test_round_trip_preserves_adjustment_and_rank_calibration(self):
        class Scorer:
            ftd_logit_w = 0.5
            temps = {"T": 0.4, "ftd": 0.6}
            calibrators = {"test_signal": RankProbitCalibrator.fit(np.arange(100))}

        rng = np.random.default_rng(42)
        astro = rng.uniform(0.1, 4, size=(100, 88))
        y = np.repeat(np.arange(5), 20)
        scores = rng.normal(size=len(y))
        study = Study(Scorer(), Adjustments.fit(astro, y, scores))
        for variant in ("quality", "morphology"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "fitted.safetensors"
                save_file(study.export(variant, 0.5), path)
                restored = Study.restore(Scorer(), load_file(path))
            np.testing.assert_array_equal(
                study.adjustments.apply(variant, astro, y, scores),
                restored.adjustments.apply(variant, astro, y, scores),
            )
            np.testing.assert_array_equal(
                study.scorer.calibrators["test_signal"].transform(scores),
                restored.scorer.calibrators["test_signal"].transform(scores),
            )

    def test_probes_are_deterministic_and_preserve_core_and_sky(self):
        image = np.random.default_rng(42).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        probes = make_probes(image, "two")
        for kind, generated in make_probes(image, "two").items():
            np.testing.assert_array_equal(generated, probes[kind])
            np.testing.assert_array_equal(image[120:135, 120:135], generated[120:135, 120:135])
            np.testing.assert_array_equal(image[:20], generated[:20])
        self.assertFalse(np.array_equal(probes["phase_edit"], probes["phase_sham"]))

    def test_trained_probe_head_exports_and_leaves_nonspiral_rows_unchanged(self):
        rng = np.random.default_rng(42)
        astro = rng.uniform(0.1, 4, size=(100, 88))
        y = np.repeat(np.arange(5), 20)
        edited = astro.copy()
        edited[:, 47] -= 2
        baseline = np.zeros(len(y))
        adjustments = Adjustments.fit(astro, y, baseline)
        adjustments.fit_probe_head(astro, astro, edited)
        tensors = {k: np.asarray(v) for k, v in adjustments.tensors.items() if k.startswith(PROBE_VARIANT)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.safetensors"
            save_file(tensors, path)
            restored = Adjustments(load_file(path))
            predicted = restored.apply(PROBE_VARIANT, edited, y, baseline)
        np.testing.assert_array_equal(predicted[y < 3], baseline[y < 3])
        self.assertGreater(predicted[y >= 3].mean(), restored.apply(PROBE_VARIANT, astro, y, baseline)[y >= 3].mean())

    def test_timeout_can_still_package_completed_diagnostics(self):
        budget = Budget(time.monotonic() - 60, 60, {})
        with self.assertRaises(TimeBudgetExceeded):
            with budget.phase("analysis", 8):
                self.fail("A timed-out stage must not start")
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            write_json(path / "manifest.json", {"status": "timeout", "detail": "analysis expired"})
            write_json(path / "data_profile.json", {"rows": 50})
            package(path)
            with zipfile.ZipFile(path / "diagnostics.zip") as arc:
                self.assertEqual(set(arc.namelist()), {"manifest.json", "data_profile.json", "report.md"})
                self.assertIn(b"analysis expired", arc.read("report.md"))

    def test_candidate_requires_invariance_and_follows_submission_order(self):
        ids = np.array(["a", "b", "c", "d", "e"])
        clean = Tensors({"pred": np.arange(5)}, np.zeros((5, 88)))

        class Scorer:
            def predict_closed(self, feats, ftd_w=None):
                return feats["pred"], None

            def blocks(self, feats, astro):
                return {"S_dual_lite": np.zeros(len(astro))}

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            pd.DataFrame({"id": ids}).to_csv(path / "test.csv", index=False)
            predicted_csv(path / "sample_submission.csv", ids[::-1], np.arange(5)[::-1])
            predicted_csv(path / "reference.csv", ids, np.arange(5))
            args = SimpleNamespace(data_dir=path, out_dir=path, decoded_cache=None)
            scorer = Scorer()
            study = Study(scorer, Adjustments({}))
            meta = {"cal_fusions": {"S_dual_lite": np.zeros(5)}}
            provenance = {"model_sha256": "x", "source_commit": "y"}

            for glitch in (True, False):
                def features(args, model, images, order, identity, name):
                    pred = np.searchsorted(ids, order)
                    if glitch and name == "half":
                        pred[0] = (pred[0] + 1) % 5
                    return {"pred": pred}

                with (
                    patch("v8.run_sandbox.audit.images_for", return_value=np.zeros((5, 2), dtype=np.uint8)),
                    patch("v8.run_sandbox.audit.descriptors", side_effect=lambda images: np.zeros((len(images), 88))),
                    patch("v8.run_sandbox.feature_batch", side_effect=features),
                ):
                    status, _ = evaluate_predictions(
                        args, path / "fake_model", path / "reference.csv", scorer, meta, study,
                        "ftd_025", {"ftd_025": 0.0}, clean, clean, np.arange(5), np.arange(5), provenance, {}, True,
                    )
                self.assertEqual(status, "invariance_failed" if glitch else "candidate_ready")
                exported = path / "candidate_submission.csv"
                self.assertEqual(exported.is_file(), not glitch)
                if not glitch:
                    np.testing.assert_array_equal(pd.read_csv(exported).id.to_numpy(), ids[::-1])


if __name__ == "__main__":
    unittest.main()
