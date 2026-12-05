"""Pre-declared gate + cue stacking + final bank build + exports for the teacher-free final submission.

  select mode (notebook, uses the unlabeled test score distribution through the Sim simulator, like every prior selection):
      python -m v5.select_final --runs ft_s42,ssv_r12,dpa_r12 --floor ft_s42
  build mode (train.sh: strictly test-free; rebuilds weights/final from the trained run(s) + the frozen spec):
      python -m v5.select_final --build --spec final_spec.json

Gate (fixed in advance, nothing is tuned on the LB):
  * a candidate (run, fusion) must beat floor S_v4 (ft_s42) by >= GATE_DELTA on the pi-averaged mean Sim over q90..94
    and its closed-set val acc must be >= MIN_VAL_ACC;
  * greedy cue stacking (max 2 of hygiene / physics / nuisance): a cue is kept only if it adds >= CUE_DELTA at two adjacent q's.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.torch import load_file

from config import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, DEFAULT_OUTPUTS_DIR, DEFAULT_WEIGHTS_DIR, MAX_INFERENCE_PARAMS
from ood_scoring import RankProbitCalibrator, simulate_per_class_uk, smoothed_val_quantile
from v5 import cues
from v5.common import load_feats, load_test_bundle, load_train_bundle, write_json
from v5.ood_v5 import fit_v5, load_bank, save_bank
from v5.predict_v5 import load_run, predict_arrays, to_labels, tau_for
from v5.common import get_device

PIS = (0.288, 0.297, 0.302)
QS = (0.90, 0.91, 0.92, 0.93, 0.94)
GATE_DELTA = 0.004
MIN_VAL_ACC = 0.965
CUE_DELTA = 0.002
MAX_CUES = 2
HYG_FRACS = (0.01, 0.02)
PHYS_WS = (0.05, 0.10, 0.15)
NUIS_LAMS = (0.5, 1.0)
FINAL_RUN = "final"


# ---------------------------------------------------------------------------
# Simulator helpers
# ---------------------------------------------------------------------------

def sim_by_q(y_va: np.ndarray, va_pred: np.ndarray, te_pred: np.ndarray, va_s: np.ndarray, te_s: np.ndarray) -> np.ndarray:
    """pi-averaged Sim302-style U*K for q in QS."""
    return np.array([np.mean([simulate_per_class_uk(y_va, va_pred, va_s, te_pred, te_s, q, pi)["score"] for pi in PIS]) for q in QS])


def adjacent_gain(new: np.ndarray, old: np.ndarray, delta: float) -> bool:
    d = new - old
    return bool(np.any((d[:-1] >= delta) & (d[1:] >= delta)))


# ---------------------------------------------------------------------------
# Per-run artifacts (CPU only: reads the bank + cached features)
# ---------------------------------------------------------------------------

class Art:
    def __init__(self, run: str, weights_dir: Path, outputs_dir: Path, T: dict | None) -> None:
        self.run = run
        self.scorer, self.meta = load_bank(weights_dir / run / "train_bank.safetensors")
        fe, ex = load_feats(outputs_dir / run / "feats_trva.npz")
        self.tr = {k[3:]: v for k, v in fe.items() if k.startswith("tr_")}
        self.va = {k[3:]: v for k, v in fe.items() if k.startswith("va_")}
        self.ex = ex
        self.y_va = ex["y_va"]
        self.va_pred = self.va["T"]["logits"].argmax(-1)
        self.val_acc = float(np.mean(self.va_pred == self.y_va))
        self.views = list(self.meta["views"])
        self.va_blocks = self.scorer.blocks(self.va, ex["va_astro"])
        self.te = self.te_blocks = self.te_pred = None
        if T is not None:
            te_p = outputs_dir / run / "feats_test.npz"
            fe_t, _ = load_feats(te_p)
            self.te = {k[3:]: v for k, v in fe_t.items()}
            self.te_blocks = self.scorer.blocks(self.te, T["astro"])
            self.te_pred = self.te["T"]["logits"].argmax(-1)
        self._hyg: dict[float, dict] = {}

    def fusions(self) -> list[str]:
        return [n for n in self.va_blocks if n.startswith("S_")]

    def hyg(self, frac: float, T: dict | None) -> dict:
        """Bank (detectors + calibrators) refit on train without the `frac` most suspicious labels per class (network untouched)."""
        if frac in self._hyg:
            return self._hyg[frac]
        if frac == 0.0:
            h = {"scorer": self.scorer, "va_blocks": self.va_blocks, "te_blocks": self.te_blocks, "tr": self.tr,
                 "a_tr": self.ex["tr_astro"], "y_tr": self.ex["y_tr"]}
        else:
            margin = cues.label_margin_oof(self.tr["T"]["emb_final"], self.ex["y_tr"])
            keep = cues.keep_mask(margin, self.ex["y_tr"], frac)
            tr_k = {v: {k: a[keep] for k, a in d.items()} for v, d in self.tr.items()}
            a_k, y_k = self.ex["tr_astro"][keep], self.ex["y_tr"][keep]
            sc, va_b = fit_v5(tr_k, self.va, a_k, self.ex["va_astro"], y_k, self.y_va, self.views)
            h = {"scorer": sc, "va_blocks": va_b, "te_blocks": sc.blocks(self.te, T["astro"]) if T is not None else None,
                 "tr": tr_k, "a_tr": a_k, "y_tr": y_k}
        self._hyg[frac] = h
        return h


def compose_scores(art: Art, fusion: str, hyg: float, phys_w: float, nuis_lam: float, nu_va: np.ndarray | None,
                   nu_te: np.ndarray | None, T: dict | None) -> dict:
    """Builds val/test final scores + every tensor the bank needs. Used identically by select and build modes."""
    h = art.hyg(hyg, T)
    sc = h["scorer"]
    post = {"base_fusion": fusion, "phys_w": phys_w, "nuis_lam": nuis_lam, "hyg": hyg}
    a_tr_s = sc.astro_scaler.transform(h["a_tr"])
    a_va_s = sc.astro_scaler.transform(art.ex["va_astro"])
    tensors: dict[str, np.ndarray] = {}
    phys_cal = None
    if phys_w > 0.0:
        tensors.update(cues.fit_phys(a_tr_s, h["y_tr"]))
        phys_cal = RankProbitCalibrator.fit(cues.score_phys(tensors, a_va_s, art.va_pred))
        tensors.update({"physcal__gx": phys_cal.grid_x, "physcal__gz": phys_cal.grid_z, "physcal__meta": phys_cal.to_meta_vec()})
    post_s1 = {**post, "nuis_lam": 0.0}
    va1 = cues.compose(post_s1, tensors, h["va_blocks"], art.va_pred, a_va_s, None, phys_cal)
    te1 = None
    if h["te_blocks"] is not None and T is not None:
        te1 = cues.compose(post_s1, tensors, h["te_blocks"], art.te_pred, sc.astro_scaler.transform(T["astro"]), None, phys_cal)
    va, te = va1, te1
    if nuis_lam > 0.0:
        st, g_va = cues.fit_nuis(nu_va, va1)
        tensors.update(st)
        va = va1 - nuis_lam * g_va
        if te1 is not None:
            te = te1 - nuis_lam * cues.g_nuis(st, nu_te)
    return {"post": post, "tensors": tensors, "va": va, "te": te, "scorer": sc, "h": h, "phys_cal": phys_cal}


def write_final_bank(art: Art, comp: dict, q: float, weights_dir: Path, run_name: str = FINAL_RUN) -> Path:
    out = weights_dir / run_name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(weights_dir / art.run / "model.safetensors", out / "model.safetensors")
    h = comp["h"]
    va_blocks = dict(h["va_blocks"])
    va_blocks["S_final"] = comp["va"]
    save_bank(out / "train_bank.safetensors", comp["scorer"], h["tr"], h["a_tr"], h["y_tr"], va_blocks,
              art.va["T"]["logits"], art.y_va, model_filename="model.safetensors", run_name=run_name,
              active_fusion="S_final", q=q, extra=comp["tensors"], extra_meta={"post": json.dumps(comp["post"])})
    return out


# ---------------------------------------------------------------------------
# Training recipe lookup (for the bundle's train.sh)
# ---------------------------------------------------------------------------

def train_cmds(run: str) -> list[list[str]]:
    from v5.run_suite import SUITES
    jobs = {j.name: j for j in SUITES["final"]}
    seen: list[str] = []

    def visit(n: str) -> None:
        for d in jobs[n].deps:
            visit(d)
        if n not in seen:
            seen.append(n)
    visit(run)
    return [list(jobs[n].steps[0]) for n in seen]  # each = ["-m", "v5.train_v5", sub, "--run", ...]


# ---------------------------------------------------------------------------
# Select mode
# ---------------------------------------------------------------------------

def select(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    T = load_test_bundle(a.data_dir, a.cache_dir)
    B = load_train_bundle(a.data_dir, a.cache_dir)
    runs = [r for r in a.runs.split(",") if (a.weights_dir / r / "train_bank.safetensors").is_file()
            and (a.outputs_dir / r / "feats_test.npz").is_file()]
    assert a.floor in runs, f"floor run {a.floor} missing/unfinished; have {runs}"
    arts = {r: Art(r, a.weights_dir, a.outputs_dir, T) for r in runs}

    # ---- 1) score every (run, fusion)
    table = []
    for r, art in arts.items():
        for f in art.fusions():
            s = sim_by_q(art.y_va, art.va_pred, art.te_pred, art.va_blocks[f], art.te_blocks[f])
            table.append({"run": r, "fusion": f, "val_acc": art.val_acc, "mean": float(s.mean()), "by_q": s.tolist(),
                          "best_q": QS[int(np.argmax(s))], "peak": float(s.max())})
    df = pd.DataFrame(table).sort_values("mean", ascending=False)
    print(df[["run", "fusion", "val_acc", "mean", "peak", "best_q"]].to_string(index=False))
    floor_row = df[(df.run == a.floor) & (df.fusion == "S_v4")].iloc[0]
    floor_mean = float(floor_row["mean"])

    # ---- 2) gate
    cand = df[(df.run != a.floor) | (df.fusion != "S_v4")]
    cand = cand[(cand["val_acc"] >= MIN_VAL_ACC) & (cand["mean"] >= floor_mean + GATE_DELTA)]
    if len(cand):
        w = cand.iloc[0]
        win_run, win_f = str(w["run"]), str(w["fusion"])
    else:
        win_run, win_f = a.floor, "S_v4"
    print(f"\n[select] floor {a.floor}/S_v4 mean={floor_mean:.4f} | gate +{GATE_DELTA} | winner {win_run}/{win_f}")
    art = arts[win_run]
    base_by_q = sim_by_q(art.y_va, art.va_pred, art.te_pred, art.va_blocks[win_f], art.te_blocks[win_f])

    # ---- 3) greedy cue stacking
    imgs_va = B["images"][B["va_idx"]]
    nu_va = cues.nuisance_array(imgs_va)
    nu_te = cues.nuisance_array(T["images"])
    state = {"hyg": 0.0, "phys_w": 0.0, "nuis_lam": 0.0}
    cur_by_q = base_by_q
    accepted: list[str] = []
    cue_log = []
    for _ in range(MAX_CUES):
        best = None
        for name, key, opts in (("hyg", "hyg", HYG_FRACS), ("phys", "phys_w", PHYS_WS), ("nuis", "nuis_lam", NUIS_LAMS)):
            if name in accepted:
                continue
            for o in opts:
                trial = {**state, key: o}
                comp = compose_scores(art, win_f, trial["hyg"], trial["phys_w"], trial["nuis_lam"], nu_va, nu_te, T)
                s = sim_by_q(art.y_va, art.va_pred, art.te_pred, comp["va"], comp["te"])
                ok = adjacent_gain(s, cur_by_q, CUE_DELTA)
                cue_log.append({"cue": name, "value": o, "state": trial, "mean": float(s.mean()), "d_mean": float(s.mean() - cur_by_q.mean()),
                                "by_q": s.tolist(), "pass": ok})
                print(f"  cue {name}={o}: mean={s.mean():.4f} (d={s.mean()-cur_by_q.mean():+.4f}) {'PASS' if ok else 'fail'}")
                if ok and (best is None or s.mean() > best[0]):
                    best = (float(s.mean()), name, trial, s)
        if best is None:
            break
        _, name, state, cur_by_q = best
        accepted.append(name)
        print(f"[select] accepted cue {name} -> state {state}")

    comp = compose_scores(art, win_f, state["hyg"], state["phys_w"], state["nuis_lam"], nu_va, nu_te, T)
    q_star = QS[int(np.argmax(cur_by_q))]
    print(f"[select] final state {state} | mean Sim {cur_by_q.mean():.4f} | q*={q_star:.2f} (peak {cur_by_q.max():.4f})")

    # ---- 4) build final bank (+ spec)
    out = write_final_bank(art, comp, q_star, a.weights_dir)
    spec = {"winner_run": win_run, "base_fusion": win_f, "q": q_star, **state, "train_cmds": train_cmds(win_run),
            "floor": {"run": a.floor, "fusion": "S_v4", "mean": floor_mean},
            "final_mean_sim": float(cur_by_q.mean()), "gate": {"delta": GATE_DELTA, "min_val_acc": MIN_VAL_ACC, "cue_delta": CUE_DELTA}}
    write_json(Path(a.spec), spec)

    # ---- 5) verify: end-to-end predict path must reproduce the cached-feature decisions
    verify = {}
    if a.verify:
        dev = get_device()
        net, scorer, meta, total = load_run(FINAL_RUN, a.weights_dir, dev)
        assert total <= MAX_INFERENCE_PARAMS
        _, blocks, preds = predict_arrays(net, scorer, meta, T["images"], T["astro"], dev)
        tau = tau_for(meta, "S_final", q_star)
        lab_pred = np.array(to_labels(preds, blocks["S_final"], tau))
        tau_c = smoothed_val_quantile(comp["va"], q_star)
        lab_cache = np.array(to_labels(art.te_pred, comp["te"], tau_c))
        agree = float(np.mean(lab_pred == lab_cache))
        verify = {"elements": total, "label_agreement_with_cached": agree, "max_abs_score_diff": float(np.max(np.abs(blocks["S_final"] - comp["te"])))}
        print(f"[select] verify: elements={total:,} agreement={agree:.5f} max|dS|={verify['max_abs_score_diff']:.2e}")
        assert agree > 0.999, "predict path does not reproduce the selection path"

    # ---- 6) exports
    sub_dir = a.submissions_dir
    sub_dir.mkdir(parents=True, exist_ok=True)

    def labels(pred, score, va_score, q):
        return to_labels(pred, score, smoothed_val_quantile(va_score, q))

    def dump(name: str, pred, score, va_score, q) -> None:
        pd.DataFrame({"id": T["ids"], "label": labels(pred, score, va_score, q)}).to_csv(sub_dir / name, index=False)

    dump("submission.csv", art.te_pred, comp["te"], comp["va"], q_star)
    for dq in (-0.01, 0.01):
        qq = round(q_star + dq, 2)
        if 0.88 <= qq <= 0.96:
            dump(f"alt_final_q{int(round(qq*100))}.csv", art.te_pred, comp["te"], comp["va"], qq)
    dump(f"alt_nocues_{win_run}_{win_f}_q{int(round(q_star*100))}.csv", art.te_pred, art.te_blocks[win_f], art.va_blocks[win_f], q_star)
    fa = arts[a.floor]
    dump("alt_floor_S_v4_q92.csv", fa.te_pred, fa.te_blocks["S_v4"], fa.va_blocks["S_v4"], 0.92)
    others = df[(df.run != win_run)]
    if len(others):
        o = others.iloc[0]
        oa = arts[str(o["run"])]
        dump(f"alt_runnerup_{o['run']}_{o['fusion']}_q{int(round(float(o['best_q'])*100))}.csv", oa.te_pred,
             oa.te_blocks[str(o["fusion"])], oa.va_blocks[str(o["fusion"])], float(o["best_q"]))
    sub = pd.read_csv(sub_dir / "submission.csv")
    print(f"[select] submission.csv: {len(sub)} rows | {sub['label'].value_counts().to_dict()}")

    report = {"table": table, "floor_mean": floor_mean, "winner": {"run": win_run, "fusion": win_f}, "accepted_cues": accepted,
              "cue_trials": cue_log, "final": {"state": state, "mean": float(cur_by_q.mean()), "by_q": cur_by_q.tolist(), "q": q_star},
              "verify": verify, "elapsed_min": (time.perf_counter() - t0) / 60}
    write_json(a.outputs_dir / "final_report.json", report)
    md = ["# Final selection report", "", f"floor `{a.floor}/S_v4` mean Sim = {floor_mean:.4f}; gate +{GATE_DELTA}",
          f"winner `{win_run}/{win_f}`; cues {accepted or 'none'}; final mean Sim {cur_by_q.mean():.4f}; q*={q_star:.2f}", "",
          "```", df[["run", "fusion", "val_acc", "mean", "peak", "best_q"]].to_string(index=False), "```"]
    (a.outputs_dir / "final_report.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Build mode (test-free; used by the bundle's train.sh)
# ---------------------------------------------------------------------------

def build(a: argparse.Namespace) -> None:
    spec = json.loads(Path(a.spec).read_text())
    art = Art(spec["winner_run"], a.weights_dir, a.outputs_dir, None)
    B = load_train_bundle(a.data_dir, a.cache_dir)
    nu_va = cues.nuisance_array(B["images"][B["va_idx"]]) if spec["nuis_lam"] > 0 else None
    comp = compose_scores(art, spec["base_fusion"], spec["hyg"], spec["phys_w"], spec["nuis_lam"], nu_va, None, None)
    out = write_final_bank(art, comp, spec["q"], a.weights_dir)
    print(f"[build] {out} <- {spec['winner_run']}/{spec['base_fusion']} hyg={spec['hyg']} phys_w={spec['phys_w']} nuis={spec['nuis_lam']} q={spec['q']}")


# ---------------------------------------------------------------------------
# Competition bundle
# ---------------------------------------------------------------------------

def make_bundle(spec_path: Path, weights_dir: Path, out_zip: Path, repo: Path = Path(".")) -> None:
    spec = json.loads(spec_path.read_text())
    n_el = 0
    for p in (weights_dir / FINAL_RUN).glob("*.safetensors"):
        if "bank" not in p.name:
            with safe_open(str(p), framework="pt") as f:
                n_el += sum(int(np.prod(f.get_slice(k).get_shape())) for k in f.keys())
    assert n_el <= MAX_INFERENCE_PARAMS, n_el
    hdr = ('#!/usr/bin/env bash\nset -euo pipefail\nexport HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1\n'
           'PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3\n'
           'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n')
    body = ('# Competition interface: DATA_DIR (train.csv + train/), OUT_DIR, SEED (env vars; positional fallback).\n'
            'DATA_DIR="${DATA_DIR:-${1:-data}}"; OUT_DIR="${OUT_DIR:-${2:-weights}}"; SEED="${SEED:-${3:-42}}"\n'
            'DATA_DIR="$(realpath -m "$DATA_DIR")"; OUT_DIR="$(realpath -m "$OUT_DIR")"; cd "$HERE"\n'
            'WORK="$(mktemp -d)"; trap \'rm -rf "$WORK"\' EXIT   # fresh caches + intermediate runs never reach OUT_DIR\n'
            'A="--data-dir $DATA_DIR --cache-dir $WORK/cache --weights-dir $WORK/w --outputs-dir $WORK/o"\n')
    for cmd in spec["train_cmds"]:
        body += '"$PYTHON" ' + " ".join(cmd) + ' --seed "$SEED" $A\n'
    body += ('"$PYTHON" -m v5.select_final --build --spec final_spec.json $A\n'
             'mkdir -p "$OUT_DIR"\n'
             'cp "$WORK/w/final/model.safetensors" "$WORK/w/final/train_bank.safetensors" "$OUT_DIR/"   # only the shipped run\n')
    train_sh = hdr + "# Strictly test-free, offline, teacher-free (no distillation / parent model).\n" + body
    predict_sh = hdr + ('# Competition interface: DATA_DIR (test/), TEST_CSV (ids, any order or subset), WEIGHTS_DIR, OUT_CSV.\n'
                        '# Strictly per-sample deterministic fp32 8xD4 inference (<= 5,000,000 elements asserted on load).\n'
                        'DATA_DIR="${DATA_DIR:-${1:-data}}"; TEST_CSV="${TEST_CSV:-${2:-data/test.csv}}"\n'
                        'WEIGHTS_DIR="${WEIGHTS_DIR:-${3:-weights}}"; OUT_CSV="${OUT_CSV:-${4:-submission.csv}}"\n'
                        'DATA_DIR="$(realpath -m "$DATA_DIR")"; TEST_CSV="$(realpath -m "$TEST_CSV")"; '
                        'WEIGHTS_DIR="$(realpath -m "$WEIGHTS_DIR")"; OUT_CSV="$(realpath -m "$OUT_CSV")"; cd "$HERE"\n'
                        '"$PYTHON" -m v5.predict_v5 --run . --data-dir "$DATA_DIR" --test-csv "$TEST_CSV" '
                        '--weights-dir "$WEIGHTS_DIR" --out "$OUT_CSV"\n')
    files: list[tuple[Path, str]] = []
    for n in ("config.py", "data.py", "models.py", "ood_scoring.py", "astro_features.py", "requirements.txt",
              "pyproject.toml", ".python-version"):
        if (repo / n).is_file():
            files.append((repo / n, n))
    for f in (repo / "v5").glob("*.py"):
        if f.name not in ("teachers.py", "prepare.py"):  # the final bundle is teacher-free
            files.append((f, f"v5/{f.name}"))
    for n in ("zoobot_efficientnet_b0.safetensors", "config.json", "SOURCE.txt"):
        if (repo / "base" / n).is_file():
            files.append((repo / "base" / n, f"base/{n}"))
    for f in (weights_dir / FINAL_RUN).glob("*.safetensors"):   # flat weights/: model + bank, .safetensors only
        files.append((f, f"weights/{f.name}"))
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in files:
            z.write(src, arc)
        z.writestr("train.sh", train_sh)
        z.writestr("predict.sh", predict_sh)
        z.write(spec_path, "final_spec.json")
        for info in z.infolist():
            if info.filename.endswith(".sh"):
                info.external_attr = 0o755 << 16
    print(f"[bundle] {out_zip}: {len(files)+3} files, inference elements {n_el:,} <= {MAX_INFERENCE_PARAMS:,}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="ft_s42,ssv_r12,dpa_r12")
    p.add_argument("--floor", default="ft_s42")
    p.add_argument("--build", action="store_true")
    p.add_argument("--bundle", default="", help="write the competition bundle zip to this path (needs --spec and weights/final)")
    p.add_argument("--spec", default="final_spec.json")
    p.add_argument("--no-verify", dest="verify", action="store_false")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    p.add_argument("--submissions-dir", type=Path, default=Path("submissions"))
    a = p.parse_args()
    if a.bundle:
        make_bundle(Path(a.spec), a.weights_dir, Path(a.bundle))
    elif a.build:
        build(a)
    else:
        select(a)


if __name__ == "__main__":
    main()
