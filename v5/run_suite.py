"""Multi-GPU experiment launcher: one independent job per GPU (EfficientNet-B0 is too small for DDP to pay off),
dependency-aware queue, hard wall-clock budget, per-job logs, and a final leaderboard.

  python -m v5.run_suite --suite core --max-minutes 115
  python -m v5.run_suite --list
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PY = sys.executable


@dataclass
class Job:
    name: str
    steps: list[list[str]]
    deps: list[str] = field(default_factory=list)
    est_min: float = 20.0


def _ft(run: str, *extra: str, oracle: str = "", inv: bool = False, est: float = 25.0) -> Job:
    ev = ["-m", "v5.evaluate_v5", "--run", run, "--export-csvs"]
    if oracle:
        ev += ["--oracle", oracle]
    if inv:
        ev += ["--invariance"]
    return Job(run, [["-m", "v5.train_v5", "ft", "--run", run, *extra], ev], est_min=est)


def _fdv(run: str, base: str, *extra: str, est: float = 30.0) -> Job:
    return Job(run, [["-m", "v5.train_v5", "fdv", "--run", run, "--from-run", base, *extra],
                     ["-m", "v5.evaluate_v5", "--run", run, "--export-csvs", "--invariance"]], deps=[base], est_min=est)


def _ev(run: str) -> list[str]:
    return ["-m", "v5.evaluate_v5", "--run", run]


def _ssv(run: str, base: str, *extra: str, est: float = 15.0) -> Job:
    return Job(run, [["-m", "v5.train_v5", "ssv", "--run", run, "--from-run", base, *extra], _ev(run)], deps=[base], est_min=est)


def _dpa(run: str, *extra: str, est: float = 20.0) -> Job:
    return Job(run, [["-m", "v5.train_v5", "dpa", "--run", run, *extra], _ev(run)], est_min=est)


def _ft_plain(run: str, *extra: str, est: float = 15.0) -> Job:
    return Job(run, [["-m", "v5.train_v5", "ft", "--run", run, *extra], _ev(run)], est_min=est)


def _oracle_only(base: str, teachers: str, tag: str, views: int = 8, est: float = 25.0) -> Job:
    return Job(f"{base}__{tag}", [["-m", "v5.evaluate_v5", "--run", base, "--oracle", teachers, "--oracle-views", str(views),
                                   "--tag", tag]], deps=[base], est_min=est)


SUITES: dict[str, list[Job]] = {
    # ---- FINAL (teacher-free: no distillation, no parent model). Gated against ft_s42 S_v4 by v5.select_final ----
    # GPU-a: ft_s42 (floor) -> ssv_r12 (VICReg second view on it);  GPU-b: dpa_r12 (frozen-pretrained + adapter dual pass)
    "final_smoke": [
        _ft_plain("ft_s42", "--lp-epochs", "1", "--ft-epochs", "1", est=6),
        _ssv("ssv_r12", "ft_s42", "--epochs", "1", est=5),
        _dpa("dpa_r12", "--lp-epochs", "1", "--epochs", "1", est=6),
    ],
    "final": [
        _ft_plain("ft_s42", est=15),
        _ssv("ssv_r12", "ft_s42", est=15),
        _dpa("dpa_r12", est=20),
    ],
    # ~10 min end-to-end pipeline check (tiny epochs) - run this first on a fresh Kaggle session.
    "smoke": [
        _ft("smoke_ft", "--lp-epochs", "1", "--ft-epochs", "1", oracle="nano", inv=True, est=8),
        _fdv("smoke_fdv", "smoke_ft", "--epochs", "1", est=8),
    ],
    # Phase A+B (~80-100 min on 2x T4):
    #   GPU-a: champion repro (+ oracle-nano diagnosis) -> FDV r12 on it
    #   GPU-b: FT with frozen-Nano anchoring          -> FDV r16 heavy-mixup on the repro
    "core": [
        _ft("ft_s42", oracle="nano", inv=True, est=25),
        _ft("ft_anchor_nano", "--anchor-teacher", "nano", "--anchor-w", "1.0", est=30),
        _fdv("fdv_nano_r12", "ft_s42", "--teacher", "nano", "--rank", "12", est=30),
        _fdv("fdv_nano_r16_mix75", "ft_s42", "--teacher", "nano", "--rank", "16", "--mix-p", "0.75", est=30),
    ],
    # Phase C (run in a second session after reading `core` results; needs ft_s42 / ft_anchor_nano weights present):
    "extended": [
        _oracle_only("ft_s42", "nano,base", "oracle_base", views=2, est=30),
        _fdv("fdv_base_r12", "ft_s42", "--teacher", "base", "--rank", "12", "--bs", "64", est=45),
        _fdv("fdv_nano_r12_on_anchor", "ft_anchor_nano", "--teacher", "nano", "--rank", "12", est=30),
        _fdv("fdv_nano_r12_ep35", "ft_s42", "--teacher", "nano", "--rank", "12", "--epochs", "35", est=45),
    ],
    # Seed variance of the baseline itself (how big is noise vs. any claimed gain?)
    "seeds": [
        _ft("ft_s7", "--seed", "7", est=25),
        _ft("ft_s1234", "--seed", "1234", est=25),
    ],
}


def n_gpus() -> int:
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def leaderboard(outputs_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(outputs_dir.glob("*/results*.json")):
        r = json.loads(p.read_text())
        orc = r.get("oracle") or {}
        o_best = max(orc.items(), key=lambda kv: kv[1]["mean_q90_94"]) if orc else None
        rows.append({
            "run": r["run"] + ("" if p.name == "results.json" else f" [{p.stem[8:]}]"),
            "elements": r["elements"],
            "val_acc": round(r["val_acc_8xd4"], 4),
            "S_v4_mean90_94": round(r["S_v4_mean_q90_94"], 4),
            "S_v4_peak": round(r["S_v4_peak"], 4),
            "best_fusion": r["best_fusion"],
            "best_mean90_94": round(r["best_fusion_mean_q90_94"], 4),
            "best_peak": f"{r['best_fusion_peak']:.4f}@{r['best_fusion_peak_q']}",
            "oracle_best": f"{o_best[0]}={o_best[1]['mean_q90_94']:.4f}" if o_best else "",
            "invariance": (r.get("invariance") or {}).get("pass", ""),
        })
    return rows


def print_leaderboard(outputs_dir: Path) -> None:
    rows = leaderboard(outputs_dir)
    if not rows:
        print("[suite] no results yet")
        return
    import pandas as pd
    df = pd.DataFrame(rows).sort_values("best_mean90_94", ascending=False)
    df.to_csv(outputs_dir / "leaderboard_v5.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print("\n=== v5 LEADERBOARD (Sim302 mean over q90..q94; champion reference S_v4 peak 0.7562) ===")
        print(df.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="core")
    p.add_argument("--only", default="", help="comma list of job names to keep from the suite")
    p.add_argument("--max-minutes", type=float, default=115.0)
    p.add_argument("--gpus", type=int, default=0, help="0 = autodetect")
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        for s, jobs in SUITES.items():
            print(f"{s}: " + ", ".join(f"{j.name}(~{j.est_min:.0f}m{' after ' + '+'.join(j.deps) if j.deps else ''})" for j in jobs))
        return

    jobs = list(SUITES[a.suite])
    if a.only:
        keep = {s.strip() for s in a.only.split(",")}
        jobs = [j for j in jobs if j.name in keep]
    names = {j.name for j in jobs}
    done: dict[str, bool] = {}
    for j in jobs:  # deps outside this suite must already have finished in an earlier session
        for d in j.deps:
            if d not in names:
                done[d] = (Path("weights") / d / "model.safetensors").is_file()
    gpus = list(range(a.gpus or n_gpus()))
    log_dir = a.outputs_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    pending = list(jobs)
    running: dict[int, tuple[Job, int, subprocess.Popen, object, float]] = {}
    print(f"[suite] {a.suite}: {[j.name for j in jobs]} on GPUs {gpus} | budget {a.max_minutes:.0f} min", flush=True)

    def elapsed() -> float:
        return (time.time() - t_start) / 60.0

    def start_step(g: int, job: Job, k: int) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
        fh = open(log_dir / f"{job.name}.log", "a")
        fh.write(f"\n$ {' '.join(job.steps[k])}\n")
        fh.flush()
        proc = subprocess.Popen([PY, *job.steps[k]], stdout=fh, stderr=subprocess.STDOUT, env=env)
        running[g] = (job, k, proc, fh, time.time())

    last_beat = 0.0
    while pending or running:
        for g, (job, k, proc, fh, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                if elapsed() > a.max_minutes + 10:
                    proc.kill()
                    print(f"[suite] KILLED {job.name} (budget exceeded)", flush=True)
                continue
            fh.close()
            del running[g]
            if rc == 0 and k + 1 < len(job.steps):
                start_step(g, job, k + 1)
                continue
            done[job.name] = rc == 0
            print(f"[suite] {'OK  ' if rc == 0 else 'FAIL'} {job.name} on GPU{g} ({(time.time()-t0)/60:.1f} min step) "
                  f"| elapsed {elapsed():.0f} min | log {log_dir / (job.name + '.log')}", flush=True)
            if rc != 0:
                tail = (log_dir / f"{job.name}.log").read_text().splitlines()[-25:]
                print("    " + "\n    ".join(tail), flush=True)
        for j in list(pending):
            if any(d in done and not done[d] for d in j.deps):
                pending.remove(j)
                done[j.name] = False
                print(f"[suite] SKIP {j.name}: dependency failed", flush=True)
        free = [g for g in gpus if g not in running]
        for g in free:
            ready = [j for j in pending if all(done.get(d) for d in j.deps)]
            if not ready:
                break
            j = ready[0]
            if elapsed() + j.est_min > a.max_minutes:
                pending.remove(j)
                print(f"[suite] SKIP {j.name}: ~{j.est_min:.0f} min would exceed budget", flush=True)
                continue
            pending.remove(j)
            print(f"[suite] START {j.name} on GPU{g} (elapsed {elapsed():.0f} min)", flush=True)
            start_step(g, j, 0)
        if not running and pending and not any(all(done.get(d) for d in j.deps) for j in pending):
            for j in pending:
                print(f"[suite] SKIP {j.name}: unmet deps {j.deps}", flush=True)
            break
        if time.time() - last_beat > 120 and running:
            last_beat = time.time()
            for g, (job, _, _, _, _) in running.items():
                lines = (log_dir / f"{job.name}.log").read_text().splitlines()
                print(f"  [GPU{g}] {job.name}: {lines[-1][:160] if lines else ''}", flush=True)
        time.sleep(5)
    print(f"[suite] finished in {elapsed():.0f} min", flush=True)
    print_leaderboard(a.outputs_dir)


if __name__ == "__main__":
    main()
