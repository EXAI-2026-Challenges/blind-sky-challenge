# PLAN_FINAL.md: teacher-free final submission (branch `v7-final`)

> **Rule (from the task owner):** no distillation and no parent/teacher model of any size, at any stage. Only the <= 5M Zoobot-E0 checkpoint
> (`base/zoobot_efficientnet_b0.safetensors`, the pretrained init) may be used, and the shipped weights must stay <= 5,000,000 elements.
> This retires FDV (`fdv`), `ft_anchor_nano`, the Nano/Base oracle and the old KD runs from the final path. The code is kept for the record
> but never imported by the final path (lazy imports; `teachers.py` and `prepare`'s teacher download are excluded from the bundle).

## Candidates (all trained by `python -m v5.run_suite --suite final`, one job per GPU)

| Run | What | Elements | Role |
|---|---|---:|---|
| `ft_s42` | Champion recipe: 15-ep LP + 10-ep gentle LLRD clean-CE FT, EMA, inductive BN refresh, S_v4 | 4,056,018 | Floor |
| `ssv_r12` | VICReg (no labels, no teacher) second view `ssv` on frozen `ft_s42`; T pass stays bit-exact | 4,820,547 | Candidate |
| `dpa_r12` | Dual-Pass Adapter: frozen pretrained E0 = view `frz`; rank-12 LoRA + dw/stem deltas + own BN + own head = T | 4,826,952 | Candidate |

Budgets are asserted on save and on load. The element counts above were checked locally by building the nets.

## Gate (pre-declared, `v5/select_final.py`)

1. Score = mean U*K simulator over q in {0.90..0.94} and pi in {0.288, 0.297, 0.302}.
2. Candidate replaces the floor (`ft_s42` / `S_v4`) only if score >= floor + 0.004 and closed-set val acc >= 0.965.
3. Cues (at most 2 of: C_hyg bank refit without the worst 1-2% label margins, C_phys one-sided class-consistency physics, C_nuis nuisance
   conditional calibration) are stacked greedily; a cue stays only if it adds >= 0.002 at two adjacent q's.
4. q = argmax of the pi-averaged score within q90..94.
5. The winner is written to `weights/final/` (model + bank with the cue state), verified end-to-end against the predict path, and exported with
   alternates for LB probing: `submission.csv`, `alt_final_q{q+-1}`, `alt_nocues_*`, `alt_floor_S_v4_q92`, `alt_runnerup_*`.

Caveat (inherited): the simulator uses the unlabelled test score distribution; gate constants and grids are fixed in advance, not tuned.

## Reproducibility / bundle

`final_spec.json` freezes the choice (winner, fusion, cue settings, q, training commands). The bundle's `train.sh` re-trains the needed run(s)
test-free and calls `python -m v5.select_final --build --spec final_spec.json`; `predict.sh` runs `v5.predict_v5 --run final --fusion S_final`.

## Notebook

`notebooks/blind_sky_final.ipynb`: clone -> data link -> rclone (Kaggle secret `RCLONE_CONFIG`) cache restore -> `final` suite -> select -> audit ->
zips -> Drive upload. Validate with `SUITE="final_smoke"` first and read the real per-epoch timings before the full run.
