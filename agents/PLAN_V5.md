# PLAN_V5.md: Foundation-Distilled Second View (FDV)

> **Written:** 2026-12-05 · **Branch:** `v5-fdv` · **Code:** `v5/` · **Runner:** `notebooks/blind_sky_v5_kaggle.ipynb` (Kaggle 2×T4)
> **Champion to beat:** `zoobot_v1_v4master` S_v4, Sim302 **0.7562 @ q92** (single 1,500 val split; peak, not mean)

---

## 1. What the ledger says (inputs to this plan)

| Evidence | Source | Implication |
|---|---|---|
| Galaxy-Zoo pretraining was the one big jump (+0.065 LB) | ledger | Stay on `zoobot-encoder-efficientnet_b0` (the only ≤5M Zoobot CNN; see §6) |
| Gentle 10-ep LLRD Clean-CE FT + full BN adaptation is the best adapted backbone; anything that collapses geometry (long FT, VICReg, OE into backbone, KD from a *fine-tuned* teacher) loses 0.03–0.07 | ledger, 9-model audit | Keep the FT recipe **exactly**. Never backprop OE / CE-trained-teacher signals into it |
| Zero-retrain scoring (ReAct + Spatial4 + XMod88 + Student-t) gave +0.015–0.03 | `S_v4` | Keep S_v4 as the dominant term of every fusion |
| Frozen Zoobot-E0 as a second pass adds ~nothing on top of S_v4 (0.7571 → 0.7357 when blended) | RESEARCH_CONTEXT §5.6 | A frozen E0 view is too weak. **The second view must be stronger than E0** |
| DUAL ConvNeXt-Nano (FT + frozen Nano + unnormalised reverse drift) = **0.789**, +xmod88 = **0.794** nested-OOF | EXPERT_RESEARCH §5.1 | The frozen *Nano* geometry is where the missing OOD signal lives |
| Phase-2 LoRA (frozen BN, frozen blocks 0..3, late r=4) capped the adapted view at 0.60 | `zoobot_5fold_lora` | Adapters must own their BN and touch every layer |
| `train.py` on `main` cannot rebuild the champion: it reloads `weights/zoobot_v1_norm5` (not in git). The FT trainer only exists on old branches | code audit | v5 re-implements the champion recipe from scratch (`v5 ft`), which `train.sh` compliance needs anyway |

## 2. The approach

**Keep the champion bit-exact as pass T, and add a ≤944K-element adapter branch M that is trained, with zero labels, to reproduce the
geometry of a frozen Zoobot ConvNeXt teacher.** At inference two passes share the 4.05M weights:

```
image ─► E0 (champion FT weights, frozen BN) ───────────────► T: logits + S_v4 (unchanged champion signals)
     └─► E0 + branch "fdv" (LoRA all 64 1x1 convs, dw/stem deltas, own BN) ─► M: "Nano-like" embedding
OOD = 0.55·S_v4 + 0.20·B_fdv (Norm5 on M) + 0.25·B_fdv_rev (unnormalised drift  CL2N(M) − W·CL2N(T))   [S_fdv_core]
```

* **Why it can't make things worse by construction:** pass T is the champion, and S_v4 is still computed and exported. If M is useless, S_v4 is unchanged.
* **Why it should help:** the reverse-drift residual fires when the task-tuned T collapses an unknown onto a known class while the foundation geometry disagrees. That is exactly the SB0→naos and S0→vega absorption (36% of unknowns, the hardest clusters). The Nano version of this signal was the +0.04 upper bound.
* **Why distillation instead of the CE loss:** M is trained with **no class labels** (relational CL2N-Gram MSE + projector cosine against frozen-teacher features), so no 5-class neural collapse, which is the failure mode behind every regression in the ledger. Label-free mixup of two train galaxies (p=0.5) widens the support the student sees (merger-like composites) without being synthetic OE.
* **Budget:** base+head 4,056,018 · branch r=12: +764,529 → **4,820,547** · r=16: +930,385 → **4,986,403** (hard-asserted on save and load). Teachers are training-only (`base/teachers/`, never in `weights/`).

### Secondary idea tested in parallel: foundation **anchoring** during FT (`ft_anchor_nano`)
Same FT recipe plus `anchor_w·(relational + projector-cos)` to the frozen Nano teacher. The projector is discarded, so inference cost is 0. It tests whether keeping T's own geometry closer to the foundation helps S_v4 directly. (L2-SP in *weight* space was neutral. This is *feature*-space anchoring to a *stronger, frozen* teacher, which is different from the failed KD-from-a-fine-tuned-teacher.)

## 3. Decision gate built into the first run: the ORACLE

`evaluate_v5 --oracle nano` scores the **real** frozen ConvNeXt-Nano (15M, non-compliant) as view M on top of the reproduced champion.
That is the ceiling a perfect distillation could reach. Read it before investing more:

| Oracle `S_ornano_core` − `S_v4` (mean Sim302 over q90..94) | Action |
|---|---|
| ≥ +0.015 | FDV is worth it. Push distillation fidelity (ranks, epochs, teacher=base, nano+base) |
| +0.005 … +0.015 | Run `extended` once; ship FDV only if student ≥ +0.005 over S_v4 |
| < +0.005 | Stop FDV. Fall back to the S_v4 champion (+ seeds/anchoring results) |

The FDV student's fidelity is logged per epoch (`EMA val rel/cos`). Compare the student's fusion lift with the oracle's: student/oracle ≈ the fraction of teacher geometry transferred.

## 4. Experiment schedule (each Kaggle session ≤ ~110 min, one job per T4)

| Session | Suite | GPU-0 | GPU-1 | ~Time |
|---|---|---|---|---|
| 0 | `smoke` | 1-epoch FT → 1-epoch FDV (pipeline check, incl. invariance audit) | – | 10 min |
| 1 | `core` | `ft_s42` (champion repro + **oracle nano**) → `fdv_nano_r12` | `ft_anchor_nano` → `fdv_nano_r16_mix75` | 80–100 min |
| 2 | `extended` (attach session-1 output, `RESTORE_FROM`, `TEACHERS="nano,base"`) | oracle nano+base on ft_s42 → `fdv_nano_r12_on_anchor` | `fdv_base_r12` → `fdv_nano_r12_ep35` | ≤ 110 min |
| opt | `seeds` | `ft_s7` | `ft_s1234` | 30 min |

**Why one job per GPU instead of DDP:** EfficientNet-B0 at batch 64 is too small for DDP to pay off. Two independent experiments double throughput and stay simple. All augmentation runs on the GPU (`v5/gpu_data.py`) because Kaggle gives only 4 CPU cores, and the whole uint8 train set (2 GB) lives in GPU memory.

**Reading results:** `outputs/leaderboard_v5.csv` ranks by **mean Sim302 over q90..q94** (robust to the ±0.004 single-split τ jitter), and also shows the peak. Treat < +0.004 differences as noise unless they repeat across seeds.

## 5. Sanity checks to watch

1. `ft_s42` should land near the champion: val_acc ≈ 0.972 ± 0.003, S_v4 peak ≈ 0.75 ± 0.01. GPU augmentation uses torch reflection padding rather than cv2 REFLECT_101, with bicubic in both, and is otherwise identical. A big miss means the repro itself must be fixed before reading anything else.
2. FDV `init (M == T)` line: rel/cos at epoch 0 = T vs teacher. They must fall substantially during training.
3. Invariance audit (`shuffled_256_bs32`, `subset_128_bs16`): decision match = True, med |diff| < 1e-4.
4. Elements ≤ 5,000,000 printed by train and re-checked by predict.

## 6. Considered and rejected

* **`mwalmsley/zoobot-encoder-v3-vit-nano-p8-b32-partial`** (~1.7M params): E0 (4.05M) + it exceeds 5M, it is a "partial" checkpoint, and its architecture `zoobot_vit_nano_patch8_128` is not in timm.
* **Frozen-E0 + full-capacity task adapter** (repairing Phase 2): it fixes the BN cap but its second view is the weak frozen E0. Superseded by FDV, whose base pass *is* the full-FT champion.
* **Per-class thresholds, synthetic OE into the backbone, longer FT, KD from fine-tuned teachers, LOCO weight tuning:** already falsified in the ledger.

## 7. Compliance notes

* `v5/train_v5.py` never touches test data. `v5/evaluate_v5.py` / `v5/predict_v5.py` are the only test readers.
* Inference: strictly per-sample, deterministic fp32 8×D4, `model.eval()`, base BN stats never updated, and the bank holds only train features, scalers, Ridge maps and Rank-Probit LUTs (exempt).
* Teachers: pinned SHA download into `base/teachers/` + `SOURCE.txt` (training only). For the offline `train.sh` bundle, ship `base/teachers/zoobot_convnext_nano.safetensors`.
* **Caveat (inherited):** Sim302 uses the unlabeled *test* score distribution. Fusion weights here are pre-declared (`lite/core/xmod`), not tuned. Pick among the three with the q90..94 mean, and confirm on the LB.

## 8. Commands

```bash
python -m v5.prepare --teachers nano
python -m v5.run_suite --suite core --max-minutes 110        # or --list
python -m v5.train_v5 fdv --run fdv_nano_r12 --from-run ft_s42 --teacher nano --rank 12
python -m v5.evaluate_v5 --run fdv_nano_r12 --export-csvs --invariance
python -m v5.predict_v5 --run fdv_nano_r12 --fusion S_fdv_core --q 0.92 --out submissions/submission.csv
```
