"""v7 2xT4 Dependency-Aware Experimental Sandbox Runner & Deliverable Packager.

Usage:
  # Local 1-epoch end-to-end verification (~4 min):
  python -m v7.run_sandbox --suite smoke --max-minutes 10 --data-dir ../blind-sky/data --cache-dir ../blind-sky/cache

  # Kaggle 2xT4 1-hour full sandbox (52 min compute + ~4 min packaging):
  python -m v7.run_sandbox --suite full --max-minutes 52 --data-dir auto --scratch-dir /tmp/v7_scratch --out-dir /kaggle/working/v7_results
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import pandas as pd

PY = sys.executable


@dataclass
class Job:
    name: str
    steps: list[list[str]]
    deps: list[str] = field(default_factory=list)
    est_min: float = 10.0
    is_model: bool = True


def _build_jobs(suite: str, a: argparse.Namespace) -> list[Job]:
    common = ["--data-dir", str(a.data_dir), "--cache-dir", str(a.cache_dir)]
    sc = ["--scratch-dir", str(a.scratch_dir)] if a.scratch_dir else []
    td = ["--teacher-dir", str(a.teacher_dir)]
    out_w = ["--weights-dir", str(a.weights_dir), "--outputs-dir", str(a.outputs_dir)]
    ev_common = [*common, *out_w, *sc, *td, "--submissions-dir", str(a.submissions_dir)]

    def _ev(run: str, ref: str, inv: bool = True) -> list[str]:
        cmd = ["-m", "v7.evaluate_v7", "--run", run, "--ref-run", ref, "--export-csvs", *ev_common]
        if inv:
            cmd.append("--invariance")
        return cmd

    base_init = ["--init-base-weights", str(a.init_base_weights)] if a.init_base_weights else []

    if suite == "smoke":
        return [
            Job("v7_smoke_base", [
                ["-m", "v7.train_v7", "base_soup", "--run", "v7_smoke_base", "--seeds", "42",
                 "--lp-epochs", "1", "--ft-epochs", "1", *base_init, *common, *out_w, *sc],
                _ev("v7_smoke_base", "v7_smoke_base", inv=False),
            ], est_min=2.0, is_model=True),
            Job("teacher_ft_nano", [
                ["-m", "v7.teachers_v7", "--teacher", "nano", "--lp-epochs", "1", "--ft-epochs", "1",
                 "--bs", "64", "--grad-accum", "1", "--oracle-views", "2", *common, "--scratch-dir", str(a.teacher_dir)],
            ], est_min=2.0, is_model=False),
            Job("v7_smoke_dual", [
                ["-m", "v7.train_v7", "dual", "--run", "v7_smoke_dual", "--from-run", "v7_smoke_base",
                 "--ft-teachers", "nano", "--frz-teachers", "nano", "--rank", "8",
                 "--epochs", "1", "--fdv-epochs", "1", *common, *out_w, *sc, *td],
                _ev("v7_smoke_dual", "v7_smoke_base", inv=True),
            ], deps=["v7_smoke_base", "teacher_ft_nano"], est_min=3.0, is_model=True),
            Job("v7_smoke_fold3", [
                ["-m", "v7.train_v7", "fold3", "--run", "v7_smoke_fold3", "--rank", "4", "--epochs", "1",
                 *common, *out_w, *sc],
                _ev("v7_smoke_fold3", "v7_smoke_base", inv=True),
            ], deps=["v7_smoke_base"], est_min=3.0, is_model=True),
        ]

    # FULL 1-HOUR 2xT4 SANDBOX SUITE
    return [
        # Phase 1: Base soup + 3 mega-teachers (scheduled in parallel on GPU-0 & GPU-1!)
        Job("v7_base_soup", [
            ["-m", "v7.train_v7", "base_soup", "--run", "v7_base_soup", "--seeds", "42,7,1234",
             "--lp-epochs", "10", "--ft-epochs", "10", *base_init, *common, *out_w, *sc],
            _ev("v7_base_soup", "v7_base_soup", inv=False),
        ], est_min=10.0, is_model=True),
        Job("teacher_ft_base", [
            ["-m", "v7.teachers_v7", "--teacher", "base", "--lp-epochs", "5", "--ft-epochs", "8",
             "--bs", "32", "--grad-accum", "2", "--grad-ckpt", "--oracle-views", "4",
             *common, "--scratch-dir", str(a.teacher_dir)],
        ], est_min=8.0, is_model=False),
        Job("teacher_ft_maxvit", [
            ["-m", "v7.teachers_v7", "--teacher", "maxvit", "--lp-epochs", "5", "--ft-epochs", "8",
             "--bs", "32", "--grad-accum", "2", "--grad-ckpt", "--oracle-views", "4",
             *common, "--scratch-dir", str(a.teacher_dir)],
        ], est_min=8.0, is_model=False),
        Job("teacher_ft_nano", [
            ["-m", "v7.teachers_v7", "--teacher", "nano", "--lp-epochs", "8", "--ft-epochs", "10",
             "--bs", "64", "--grad-accum", "1", "--oracle-views", "4",
             *common, "--scratch-dir", str(a.teacher_dir)],
        ], est_min=4.0, is_model=False),

        # Phase 2: 6 parallel <=5M sandbox experiments ordered by ROI
        Job("v7_dual_r8_base", [
            ["-m", "v7.train_v7", "dual", "--run", "v7_dual_r8_base", "--from-run", "v7_base_soup",
             "--ft-teachers", "base", "--frz-teachers", "base", "--rank", "8",
             "--epochs", "14", "--fdv-epochs", "14", *common, *out_w, *sc, *td],
            _ev("v7_dual_r8_base", "v7_base_soup", inv=True),
        ], deps=["v7_base_soup", "teacher_ft_base"], est_min=9.0, is_model=True),

        Job("v7_dual_r8_ens3t", [
            ["-m", "v7.train_v7", "dual", "--run", "v7_dual_r8_ens3t", "--from-run", "v7_base_soup",
             "--ft-teachers", "nano,base,maxvit", "--frz-teachers", "base,maxvit", "--rank", "8",
             "--epochs", "14", "--fdv-epochs", "14", *common, *out_w, *sc, *td],
            _ev("v7_dual_r8_ens3t", "v7_base_soup", inv=True),
        ], deps=["v7_base_soup", "teacher_ft_nano", "teacher_ft_base", "teacher_ft_maxvit"], est_min=11.0, is_model=True),

        Job("v7_ftd_r16_ens3t", [
            ["-m", "v7.train_v7", "ftd", "--run", "v7_ftd_r16_ens3t", "--from-run", "v7_base_soup",
             "--ft-teachers", "nano,base,maxvit", "--rank", "16", "--dw-delta",
             "--epochs", "16", *common, *out_w, *sc, *td],
            _ev("v7_ftd_r16_ens3t", "v7_base_soup", inv=True),
        ], deps=["v7_base_soup", "teacher_ft_nano", "teacher_ft_base", "teacher_ft_maxvit"], est_min=8.0, is_model=True),

        Job("v7_dual_r8_maxvit", [
            ["-m", "v7.train_v7", "dual", "--run", "v7_dual_r8_maxvit", "--from-run", "v7_base_soup",
             "--ft-teachers", "maxvit", "--frz-teachers", "maxvit", "--rank", "8",
             "--epochs", "14", "--fdv-epochs", "14", *common, *out_w, *sc, *td],
            _ev("v7_dual_r8_maxvit", "v7_base_soup", inv=True),
        ], deps=["v7_base_soup", "teacher_ft_maxvit"], est_min=9.0, is_model=True),

        Job("v7_3fold_full", [
            ["-m", "v7.train_v7", "fold3", "--run", "v7_3fold_full", "--rank", "4", "--epochs", "12",
             *common, *out_w, *sc],
            _ev("v7_3fold_full", "v7_base_soup", inv=True),
        ], deps=["v7_base_soup"], est_min=11.0, is_model=True),

        Job("v7_dual_r8_nano", [
            ["-m", "v7.train_v7", "dual", "--run", "v7_dual_r8_nano", "--from-run", "v7_base_soup",
             "--ft-teachers", "nano", "--frz-teachers", "nano", "--rank", "8",
             "--epochs", "14", "--fdv-epochs", "14", *common, *out_w, *sc, *td],
            _ev("v7_dual_r8_nano", "v7_base_soup", inv=True),
        ], deps=["v7_base_soup", "teacher_ft_nano"], est_min=7.0, is_model=True),
    ]


def _n_gpus() -> int:
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def package_results(a: argparse.Namespace) -> None:
    out_dir = a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    reports = []
    for rp in sorted(a.outputs_dir.glob("*/eval_v7_report.json")):
        r = json.loads(rp.read_text(encoding="utf-8"))
        reports.append(r)
        bk = r["best_candidate"]
        gr = r["gate_reports"][bk]
        bd = gr.get("boot_band")
        rows.append({
            "run": r["run"],
            "mode": r["mode"],
            "elements": r["elements"],
            "cal_acc": round(r["cal_acc"], 4),
            "best_candidate": bk,
            "sim297": round(gr["sim297"], 4),
            "m90_94": round(gr["m90_94"], 4),
            "nested_q92": round(gr["nested_q92"], 4) if gr.get("nested_q92") is not None else "",
            "boot_band_diff": round(bd["mean_diff"], 4) if bd else "",
            "boot_band_win": f"{bd['win_prob']*100:.1f}%" if bd else "",
            "unk_pct": round(gr["unk_pct"], 2),
            "naos": gr["counts"]["naos"],
            "vega": gr["counts"]["vega"],
            "flips_id2u": gr["flips_id2u"],
            "oracle_id2u": round(gr["oracle_med_id2u"], 1),
            "flips_u2id": gr["flips_u2id"],
            "oracle_u2id": round(gr["oracle_med_u2id"], 1),
            "gates": "".join(str(int(gr["gates"][g])) for g in ("G1", "G2", "G3", "G4", "G5")),
            "ALL_PASS": gr["ALL_PASS"],
            "invariance": (r.get("invariance") or {}).get("pass", ""),
        })

    if not rows:
        print("[sandbox] No eval_v7_report.json found to package.", flush=True)
        return

    df = pd.DataFrame(rows).sort_values(["ALL_PASS", "m90_94", "sim297"], ascending=[False, False, False])
    df.to_csv(out_dir / "v7_leaderboard.csv", index=False)

    winner = df.iloc[0].to_dict()
    w_run = winner["run"]
    w_cand = winner["best_candidate"]  # e.g. S_dual_lite_q92
    w_fusion, w_qtag = w_cand.rsplit("_q", 1)
    w_q = float(w_qtag) / 100.0

    # Write concise markdown report
    md_lines = [
        "# v7 2×T4 Experimental Sandbox Report",
        "",
        f"- **Top Run:** `{w_run}` (`{w_cand}`, `{winner['elements']:,} <= 5,000,000` elems, `ALL_PASS = {winner['ALL_PASS']}`)",
        f"- **Metrics:** `Sim297 = {winner['sim297']:.4f}`, `m90-94 = {winner['m90_94']:.4f}`, `cal_acc = {winner['cal_acc']:.4f}`, `unk = {winner['unk_pct']:.2f}%` (`naos={winner['naos']}`, `vega={winner['vega']}`)",
        "",
        "## Ranked Leaderboard",
        "",
        df.to_markdown(index=False) if hasattr(df, "to_markdown") else "```\n" + df.to_string(index=False) + "\n```",
        "",
    ]
    (out_dir / "v7_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 1. Package v7_submissions.zip + top-level BEST_SUBMISSION.csv
    best_csv_src = a.submissions_dir / w_run / f"{w_run}_{w_fusion}_q{w_qtag}.csv"
    if best_csv_src.is_file():
        shutil.copy2(best_csv_src, out_dir / "BEST_SUBMISSION.csv")
    with zipfile.ZipFile(out_dir / "v7_submissions.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if best_csv_src.is_file():
            zf.write(best_csv_src, "BEST_SUBMISSION.csv")
        for p in sorted(a.submissions_dir.glob("*/*.csv")):
            zf.write(p, f"{p.parent.name}/{p.name}")

    # 2. Package v7_diagnostics.zip (lightweight JSONs + logs + leaderboard)
    with zipfile.ZipFile(out_dir / "v7_diagnostics.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("v7_leaderboard.csv", "v7_report.md"):
            zf.write(out_dir / fn, fn)
        for p in sorted(a.outputs_dir.glob("*/*.json")):
            zf.write(p, f"outputs/{p.parent.name}/{p.name}")
        log_dir = a.outputs_dir / "logs"
        if log_dir.is_dir():
            for p in sorted(log_dir.glob("*.log")):
                zf.write(p, f"logs/{p.name}")

    # 3. Package v7_winner_bundle.zip (compliant <=5M weights + code + offline base/)
    predict_v7_sh = (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1\n"
        'PYTHON="${PYTHON:-.venv/bin/python}"; [ -x "$PYTHON" ] || PYTHON=python3\n'
        'DATA_DIR="${1:-data}"; OUT_CSV="${2:-submissions/submission.csv}"; WEIGHTS_DIR="${3:-weights}"\n'
        f'"$PYTHON" -m v7.predict_v7 --run {w_run} --fusion {w_fusion} --q {w_q:.2f} --data-dir "$DATA_DIR" --weights-dir "$WEIGHTS_DIR" --out "$OUT_CSV"\n'
    )
    (out_dir / "predict_v7_winner.sh").write_text(predict_v7_sh, encoding="utf-8")

    repo_root = Path(".").resolve()
    bundle_pats = [
        "astro_features.py", "config.py", "data.py", "models.py", "ood_scoring.py",
        "requirements.txt", "pyproject.toml",
        "v5/__init__.py", "v5/branch_net.py", "v5/gpu_data.py", "v5/teachers.py",
        "v7/*.py",
        "base/SOURCE.txt", "base/config.json", "base/zoobot_efficientnet_b0.safetensors",
        "base/teachers/SOURCE.txt",
    ]
    with zipfile.ZipFile(out_dir / "v7_winner_bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predict.sh", predict_v7_sh)
        for pat in bundle_pats:
            for p in sorted(repo_root.glob(pat)):
                if p.is_file():
                    zf.write(p, str(p.relative_to(repo_root)))
        for wf in ("model.safetensors", "train_bank.safetensors"):
            wp = a.weights_dir / w_run / wf
            if wp.is_file():
                zf.write(wp, f"weights/{w_run}/{wf}")

    with pd.option_context("display.width", 260, "display.max_columns", 25):
        print("\n=== v7 SANDBOX LEADERBOARD ===")
        print(df.to_string(index=False))
    print(f"\n[sandbox] Deliverables written to {out_dir}:")
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            print(f"  - {p.name:28s} ({p.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="full", choices=["smoke", "full"])
    p.add_argument("--only", default="", help="comma list of job names to keep")
    p.add_argument("--max-minutes", type=float, default=52.0)
    p.add_argument("--gpus", type=int, default=0)
    p.add_argument("--data-dir", default="auto")
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs_v7"))
    p.add_argument("--submissions-dir", type=Path, default=Path("submissions_v7"))
    p.add_argument("--scratch-dir", type=Path, default=Path("/tmp/v7_scratch"))
    p.add_argument("--teacher-dir", type=Path, default=Path("/tmp/v7_scratch/teachers"))
    p.add_argument("--out-dir", type=Path, default=Path("v7_results"))
    p.add_argument("--init-base-weights", type=Path, default=None)
    a = p.parse_args()

    jobs = _build_jobs(a.suite, a)
    if a.only:
        keep = {s.strip() for s in a.only.split(",") if s.strip()}
        jobs = [j for j in jobs if j.name in keep]

    gpus = list(range(a.gpus or _n_gpus()))
    log_dir = a.outputs_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    a.scratch_dir.mkdir(parents=True, exist_ok=True)
    a.teacher_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    pending = list(jobs)
    done: dict[str, bool] = {}
    running: dict[int, tuple[Job, int, subprocess.Popen, object, float]] = {}
    print(f"[sandbox] suite={a.suite} jobs={[j.name for j in jobs]} | GPUs={gpus} | budget={a.max_minutes:.0f}m", flush=True)

    def elapsed() -> float:
        return (time.time() - t_start) / 60.0

    def start_step(g: int, job: Job, k: int) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
        fh = open(log_dir / f"{job.name}.log", "a", encoding="utf-8")
        fh.write(f"\n$ {' '.join(job.steps[k])}\n")
        fh.flush()
        proc = subprocess.Popen([PY, *job.steps[k]], stdout=fh, stderr=subprocess.STDOUT, env=env)
        running[g] = (job, k, proc, fh, time.time())

    last_beat = 0.0
    while pending or running:
        for g, (job, k, proc, fh, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                if elapsed() > a.max_minutes + 5.0:
                    proc.kill()
                    fh.close()
                    del running[g]
                    done[job.name] = False
                    print(f"[sandbox] KILLED {job.name} (hard budget cap)", flush=True)
                continue
            fh.close()
            del running[g]
            if rc == 0 and k + 1 < len(job.steps):
                start_step(g, job, k + 1)
                continue
            done[job.name] = (rc == 0)
            print(f"[sandbox] {'OK  ' if rc == 0 else 'FAIL'} {job.name} on GPU{g} ({(time.time()-t0)/60:.1f}m) | elapsed {elapsed():.1f}m", flush=True)
            if rc != 0:
                tail = (log_dir / f"{job.name}.log").read_text(encoding="utf-8").splitlines()[-20:]
                print("    " + "\n    ".join(tail), flush=True)

        for j in list(pending):
            if any(d in done and not done[d] for d in j.deps):
                pending.remove(j)
                done[j.name] = False
                print(f"[sandbox] SKIP {j.name}: dependency failed", flush=True)

        free = [g for g in gpus if g not in running]
        for g in free:
            ready = [j for j in pending if all(done.get(d) for d in j.deps)]
            if not ready:
                break
            j = ready[0]
            if elapsed() + j.est_min > a.max_minutes and any(done.get(x.name) for x in jobs if x.is_model and x.name != "v7_base_soup"):
                pending.remove(j)
                print(f"[sandbox] SKIP {j.name}: ~{j.est_min:.0f}m would exceed {a.max_minutes:.0f}m budget", flush=True)
                continue
            pending.remove(j)
            print(f"[sandbox] START {j.name} on GPU{g} (elapsed {elapsed():.1f}m)", flush=True)
            start_step(g, j, 0)

        if not running and pending and not any(all(done.get(d) for d in j.deps) for j in pending):
            for j in pending:
                print(f"[sandbox] SKIP {j.name}: unmet deps {j.deps}", flush=True)
            break

        if time.time() - last_beat > 90 and running:
            last_beat = time.time()
            for g, (job, _, _, _, _) in running.items():
                lines = (log_dir / f"{job.name}.log").read_text(encoding="utf-8").splitlines()
                print(f"  [GPU{g}] {job.name}: {lines[-1][:150] if lines else ''}", flush=True)
        time.sleep(3)

    print(f"[sandbox] Compute finished in {elapsed():.1f} min -> packaging results...", flush=True)
    package_results(a)


if __name__ == "__main__":
    main()
