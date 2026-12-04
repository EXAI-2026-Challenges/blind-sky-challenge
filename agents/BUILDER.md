# BUILDER.md — Engineering Context & Experimental Ledger (`blind-sky`)

> **Last updated:** 2026-12-04  
> **Active git branch:** `zoobot-v4-lora`  
> **Hardware / Env:** Linux, NVIDIA RTX 2000 Ada (8 GB VRAM), `.venv/bin/python` (PyTorch + `timm` + `safetensors` + `albumentations` + `scipy` + `scikit-learn`; zero `transformers` dependency)

---

## 1. Competition Task, Metric & Hard Compliance Invariants

- **Dataset (`data/`):**
  - `data/train.csv`: `10,000` RGB `.jpg` images (`256×256`), perfectly balanced across 5 known classes (`2,000` each): `altair`, `deneb`, `hadar`, `naos`, `vega`. **Zero `unknown` images in training.**
  - `data/test.csv`: `5,358` RGB `.jpg` images (`256×256`) containing the 5 known classes + unseen morphologies (`unknown`). Verified true test unknown prevalence: **$\pi \approx 0.302$** (~1,618 unknowns, ~748 IDs per known class).
- **Metric:** `Score = U × K`, where `U = F1(unknown)` and `K = macro-F1` across the 5 known classes.
- **Exact Per-Class Simulator (`simulate_per_class_uk` in `ood_scoring.py` at $\pi = 0.302$):**
  - Calibrated to real Kaggle LB to within `~0.001`: predicted `Sim302 = 0.7421` (`0.7410` pooled) on `zoobot_v1_norm5` (`q90`) vs actual Kaggle LB `0.74083` (`0.74803` peak).
- **Non-Negotiable Compliance Rules:**
  1. **<= 5,000,000 Inference Parameter Cap:** Total tensor elements (`sum(t.numel() for t in sd.values())`, **including all BatchNorm running buffers**) across ALL non-bank `weights/<run>/*.safetensors` loaded at inference MUST be `<= 5,000,000` (hard-asserted on both save and load).
  2. **Exempt Training Feature Bank (Rule 2):** Training embeddings, classical astro descriptors, Yeo-Johnson scaler, Ridge projections, PCA bases, covariance stats, Rank-Probit knots, and thresholds live strictly in `weights/<run>/train_bank.safetensors`.
  3. **Offline Base Provenance (`base/`):** `train.py` / `train.sh` MUST load pretrained weights offline from `base/` with zero internet (`HF_HUB_OFFLINE=1`). Currently `base/` holds ONLY:
     - `base/zoobot_efficientnet_b0.safetensors` (`mwalmsley/zoobot-encoder-efficientnet_b0`, SHA `48c010653c7670155ad8685d06d2dea0088a4a02`, `4,007,548` params / `4,049,613` total elements incl. BN buffers).
     - `base/SOURCE.txt` (exact provenance record).
  4. **Strictly Test-Free Training:** `train.py` NEVER touches `test.csv`, `test_images`, or `test_ids`. Standard split across single-split ablations: `StratifiedShuffleSplit` `85/15`, `seed=42` (`N_train = 8,500`, `N_val = 1,500`).
  5. **Strictly Per-Sample Inductive Deterministic fp32 Inference:**
     - `model.eval()` ALWAYS.
     - `torch.set_float32_matmul_precision("highest")`, `allow_tf32 = False`, `cudnn.deterministic = True`, `cudnn.benchmark = False`.
     - Must pass **100% label match & median `|diff| < 1e-4`** on shuffled test (`N = 256`, `bs = 32`) AND 50% subset (`N = 128`, `bs = 16`). Our Zoobot fp32 runs consistently achieve **`med |diff| = 0.00e+00`, `max |diff| <= 1.55e-15`**.

---

## 2. Git Branches & Recovery Checkpoints

- **Branches:**
  - `main`: early compact ImageNet OSR baselines.
  - `zoobot-pretrained`: initial Zoobot E0 WiSE-FT (`0.73980` LB), `zoobot_v1_norm5` (`0.74803` LB), `zoobot_v2_solo/hybrid`, and ConvNeXt-Nano KD ablation.
  - `gal10-femto-planb`: archived Plan B (`matthieulel/convnextv2-femto-1k-224-galaxy10-decals-full-v2`, falsified at `0.623`).
  - `zoobot-final`: `v3_spatial_norm` (`B_norm7`) + 4-seed gentle `ctr_blend` Model Soup + `train.sh`/`predict.sh`.
  - **`zoobot-v4-lora` (ACTIVE):** Phase 1 (`zoobot_v1_v4master`, **current best `Sim302 = 0.7562`**) + Phase 2 (`zoobot_5fold_lora`, `4,745,958` elems).
- **Tags:** `archive-v1-v2-noncompliant`, `checkpoint-v4-imagenet-compact`, `checkpoint-zoobot-0748`.

---

## 3. Current Champion & Best Artifacts

### Undisputed `<= 5M` Champion: **`zoobot_v1_v4master` (`S_v4`, `4,056,018 / 5,000,000` elems)**
- **Backbone weights:** Gentle 10-epoch Clean-CE LLRD `global`-readout `zoobot-encoder-efficientnet_b0` (`224×224`, `[0, 1]` unit pixels, `mean=(0,0,0), std=(1,1,1)`), `4,056,018` elements (`943,982` headroom).
- **OOD Engine (`v4_master`, exempt `weights/zoobot_v1_v4master/train_bank.safetensors`):**
  - `S_v4 = 0.50 * B_react5 + 0.15 * B_spatial4 + 0.15 * B_xmod88 + 0.20 * B_studt`
    - `B_react5`: ReAct upper-clip (`q98` per channel fitted on `train`) on `emb_final` & `emb_ctr` → equal Rank-Probit mean of `cl2n_sh010`, `l2_sh010`, `cl2n_pca256`, `ctr_cl2n_pca256`, `vim_cl2n_k256` (`Sim92 = 0.7447`; diagnostic two-sided `[q03, q97]` `B_react5_2side = 0.7481`).
    - `B_spatial4`: Single-pass `blocks[5]` (`192×7×7`) + `conv_head` (`1280×7×7`) radial ring stats → equal Rank-Probit mean of `cl2n_sh010` on `hd_r1_std`, `hd_a180_ch`, `b5_r1`, `b5_r2_std` (`Sim90 = 0.6135`).
    - `B_xmod88`: Ridge `CL2N(emb_final) (1280) -> scaled_astro_88d (88)` (`alpha=10.0`) → **unnormalized** shrinkage Mahalanobis (`lam=0.05`) on residual (`Sim90 = 0.3835`).
    - `B_studt`: Heteroscedastic Student-t ($\nu = 10$) PCA-128 NLL on `ReAct-CL2N(emb_final)` with `0.50 * Sigma_c + 0.50 * Sigma_pool + 1e-4 * lam_bar * I` (`Sim94 = 0.6980`).
- **Audited Metrics (`N_val = 1,500`, `val_acc = 0.9727`, `val_f1 = 0.9728`, `T = 0.595`):**
  - `q=0.91`: `unk=32.49% [1741]`, `Sim302 = 0.7529` (`U=0.8362, K=0.9004`), `771 / 710 / 739 / 682 / 715`
  - **`q=0.92` (PEAK):** `unk=31.26% [1675]`, **`Sim302 = 0.7562`** (`U=0.8371, K=0.9033`), **`776 / 713 / 745 / 716 / 733`**, `val_FPR% = 4.0 / 6.0 / 4.0 / 15.0 / 10.7`
  - `q=0.93`: `unk=29.86% [1600]`, `Sim302 = 0.7478` (`U=0.8286, K=0.9025`), `786 / 717 / 752 / 750 / 753`
  - `q=0.94`: `unk=28.01% [1501]`, `Sim302 = 0.7420` (`U=0.8218, K=0.9029`), `791 / 725 / 761 / 791 / 789`
- **Invariance Audit:** Shuffled (`N=256`, `bs=32`) & 50% subset (`N=128`, `bs=16`) — **100% label match, `med |diff| = 0.00e+00`, `max |diff| = 3.33e-16` (PASS)**.
- **Exported Winner CSVs (held pending Research Agent sign-off):**
  - `submissions/zoobot_v1_v4master_S_v4_q90.csv` through `submissions/zoobot_v1_v4master_S_v4_q94.csv` (highest confidence: **`q92`**).
  - Weights & cache: `weights/zoobot_v1_v4master/`, `outputs/zoobot_v1_v4master/analysis_cache_fp32.npz`.

---

## 4. Complete Experimental Ledger (Chronological)

| Run / Experiment | Branch | Elems (`<=5M`) | Val / OOF Acc | Best Implied `U×K` ($\pi=0.302$) | Kaggle LB | Key Takeaway |
|---|---|---:|---:|---:|---:|---|
| Legacy v2 200M ensemble | archived | >200M (NC) | — | — | `0.64719` | Non-compliant baseline |
| `femto_max` (ConvNeXtV2-Femto 6-ch) | `main` | 4,855,957 | 0.9827 | ~0.675 | `0.67501` | ImageNet CNN lacks galaxy OOD manifold |
| `zoobot_wiseft` (10-ep E0, old 3-block) | `zoobot-pretrained` | 4,056,018 | 0.9727 | 0.737 (p30) | `0.73980` | `+0.065` LB jump from astronomy foundation pretraining + `224_unit` |
| `zoobot_v1_norm5` (10-ep E0 + `v2_norm5`) | `zoobot-pretrained` | 4,056,018 | 0.9727 | `0.7421` (`q90`), `0.7388` (`q94`) | `0.74083` / `0.74803` | Dropping unnorm Maha/ViM & `maha_mid` lifted tail; exact Sim302 anchor |
| `zoobot_v2_solo` (24-ep + Phys/VICReg/OE) | `zoobot-pretrained` | 4,056,018 | 0.9773 | `0.6817` (p30) | not sub | Over-training + VICReg + synthetic OE caused foundation forgetting (`-0.063`) |
| `zoobot_v2_hybrid` (+ `mobilenetv2_050` 6-ch) | `zoobot-pretrained` | 4,769,131 | 0.9773 | `0.6821` (p30) | not sub | ImageNet micro-CNN weak OOD (`UK90=0.475`, `ens_jsd=0.287`) |
| `teacher_cnx_nano` (10-ep L2-SP, diag >5M) | `zoobot-pretrained` | 14,955,765 | 0.9800 | `0.7509` (p30) | N/A (>5M) | Modern Zoobot teacher ceiling; `zoobot_v1` already achieves ~99% of its tail |
| `zoobot_e0_l2sp` (12-ep Clean CE + L2-SP) | `zoobot-pretrained` | 4,056,018 | 0.9713 | `0.7348` (p30) | not sub | Smooth EMA after BN-buffer `lerp_` fix; slightly below `v1_norm5` |
| `zoobot_e0_kd` (16-ep Relational KD) | `zoobot-pretrained` | 4,056,018 | 0.9747 | `0.7163` (p30) | not sub | 16-ep ID-only KD slightly eroded off-support OOD directions |
| `femto_kd` (22-ep Relational KD) | `zoobot-pretrained` | 4,850,165 | **0.9840** | `0.6673` (p30) | not sub | Beat teacher on ID (`0.9840`, `cos=0.980`), but ImageNet init has no off-support OOD |
| `gal10_femto_frozen` / `gal10_femto_ft` | `gal10-femto-planb` | 4,854,015 | 0.936 / 0.963 | `0.513 / 0.623` | not sub | Falsified: known classes span multiple Galaxy10 channels (`base_log_odds pi@90=7.1%`) |
| `zoobot_v1_norm7` (v1 + `B_norm7` `emb_diff`) | `zoobot-final` | 4,056,018 | 0.9727 | `0.7351` (`q94`), `0.7272` (`q92`) | not sub | `diff_cl2n_pca256` strong at `q95`; slightly trails `v1_norm5` at `q90/q94` |
| `zoobot_soup` (4-seed `ctr_blend` soup) | `zoobot-final` | 4,056,018 | 0.9700 | `0.7232` (`q94`) | not sub | Soup beat best member (`+0.008`), but `ctr_blend` readout hurt outer-disk OOD (`-0.025`) |
| **`zoobot_v1_v4master` (Phase 1 `S_v4`)** | **`zoobot-v4-lora`** | **4,056,018** | **0.9727** | **`0.7562` (`q92`)** | **pending** | **NEW BEST (`+0.014` peak, `+0.032` at `q92`, zero retraining, bit-exact)** |
| `zoobot_5fold_lora` (Phase 2, fold-matched) | `zoobot-v4-lora` | 4,745,958 | 0.9747 (10k OOF) | `0.6341` (`S_dual_core`) | not sub | Frozen BN + frozen `blocks.0..3` capped `B_react5` at `0.600`, though `S_dual_core` added `+0.034` |

---

## 5. Critical Engineering & Scientific Rules (DO NOT VIOLATE)

1. **Zoobot Preprocessing:** `mwalmsley/zoobot-encoder-efficientnet_b0` MUST use **`224×224`, `[0, 1]` pixels (`mean=(0,0,0), std=(1,1,1)`)** — NEVER ImageNet normalization (`-7.7%` LP acc, `2×` worse OOD).
2. **Border Padding:** Always use `cv2.BORDER_REFLECT_101` in `A.Affine` — NEVER `BORDER_CONSTANT`/zero-fill (crashes Zoobot accuracy by `-33%`).
3. **Readout During Training:** Always train with **`global` avg-pool readout** `head(emb_final)` — NEVER `ctr_blend` (`0.5*emb_final + 0.5*emb_ctr` collapses outer-disk/spiral OOD features). Use `emb_ctr` / `emb_diff` / `blocks[5]` strictly at **OOD scoring time**.
4. **Full Gentle Adaptation + BN Adaptation Matters Massively:** Freezing `blocks.0..3` and keeping all BatchNorm layers permanently at pretrained Galaxy Zoo stats capped LoRA's `B_react5` at `0.56–0.60` vs `0.745` for full gentle 10-ep LLRD + `_inductive_update_bn(tr_ev_loader)`.
5. **Never Average Unaligned Per-Fold Embeddings Across Independently Adapted LoRA Folds:** `mean cosine(fold0, fold1) = 0.891` shrinks Mahalanobis norms if embeddings are averaged before scoring. Always score each fold in its own coordinate frame and average calibrated OOD scores!
6. **EMA + BatchNorm:** In `ModelEMA`, always `lerp_` floating-point BN buffers (`running_mean`, `running_var`) instead of `.copy_(b)` so EMA weights and EMA BN stats stay synchronized, and always run `_inductive_update_bn(tr_ev_loader)` on real ID train images post-training.
7. **Unnormalized Residuals:** For `B_xmod88` and `B_rev_drift`, NEVER L2-normalize the regression residual before Mahalanobis scoring (magnitude IS the anomaly signal!).
8. **Proven Dead Ends (NEVER Re-Introduce):** LOCO loops, k-NN banks, RMDS, `PerClassCalibrator`, `LogitNorm+Energy`, raw Z-scoring, un-normalized Maha/ViM on raw embeddings, 1280-d per-class OAS, `VICReg`, `SupCon`, `NPOS`, synthetic Pixel OE, `TelescopeArtifactAug`, color jitter, Galaxy10-DECaLS fine-tuned checkpoints, ImageNet-only micro-CNNs (`mobilenetv2_050`), `bf16` at inference.
9. **Known Open Diagnosis & Next High-ROI Hypothesis:**
   - **Per-class FPR skew:** Even on `zoobot_v1_v4master` (`q92`, `Sim302 = 0.7562`), `val_FPR%` is `altair=4.0%, deneb=6.0%, hadar=4.0%, naos=15.0%, vega=10.7%`.
   - **Unlocking Dual-Pass Reverse Drift (`+0.034`) on a full-adapted base:** Unfreezing BN (1-pass survey BN adaptation) + rank-4 LoRA across ALL `blocks.0..6` (still `<= 5M`), OR exploring zero-retrain calibration/fusion refinements on `outputs/zoobot_v1_v4master/analysis_cache_fp32.npz`.

---

## 6. Current Codebase Map (`zoobot-v4-lora`) & Cached Assets

### Source Files
- `config.py`: `LORA_CFG`, `OODConfig`, paths, constants (`MAX_INFERENCE_PARAMS = 5_000_000`).
- `astro_features.py`: Deterministic **88-D** SDSS per-image descriptor extractor (`ASTRO_DIM = 88`; dims `0..39` exact-matched to legacy 40-D, dims `40..87` log-spiral Fourier/chirality, radial `m=2` phase twist, azimuthal roughness + blue/red high-pass texture, bar/mid/outer photometry, dust-lane reddening, `a4` diskiness, S-warp, secondary nucleus) + pure-NumPy Yeo-Johnson `AstroFeatureScaler`.
- `data.py`: `load_or_build_image_cache`, `build_holdout_split` (`85/15`, `seed=42`), `OuterStarAug` (`p=0.15`, `r ∈ [78, 120]px`), `make_train_transform` (`BORDER_REFLECT_101`), `make_eval_transform`, `get_d4_views`.
- `models.py`: `ZoobotMultiStageNet` (Phase 1, `4,056,018` elems, `blocks[5]` + `conv_head` multi-stage spatial extraction) and `Zoobot5FoldLoRANet` (Phase 2, `4,745,958` elems, shared frozen base + 33 late `1×1` r=4 LoRA + shared prefix optimization) + `FoldLoRAEMA`.
- `ood_scoring.py`: `V4MasterDetector` (`B_react5`, `B_react5_2side`, `B_spatial4`, `B_xmod88`, `B_studt`), `DualFrozenDriftDetector` (`B_frozen`, unnormalized `B_rev_drift`), `RankProbitCalibrator`, `V4InferenceEngine`, `simulate_per_class_uk` (exact per-class $\pi=0.302$ simulator), `run_ood_sign_assertions`.
- `train.py`: Strictly test-free trainer (`--run zoobot_v1_v4master` and `--run zoobot_5fold_lora`).
- `predict.py`: Strictly per-sample inductive deterministic fp32 `8×D4` predictor (hard-asserts `<= 5,000,000` on load).
- `evaluate.py`: Unified Phase 1 & Phase 2 evaluator with exact per-class `Sim302`, component ablation, per-class FPR/test balance, `--export-csvs`, and shuffle (`N=256`) + 50% subset (`N=128`) invariance audit.
- `train.sh` / `predict.sh`: Offline-reproducible shell entrypoints (note: currently point to `zoobot_final` / `zoobot_v1_norm7` from `zoobot-final` branch — update to point to the final locked winner once Research Agent signs off!).

### Precomputed Caches (DO NOT DELETE)
- `cache/_decoded_images/train_images.npy`, `test_images.npy`, `train_ids.npy`, `test_ids.npy`
- `cache/_decoded_images/train_astro_40d.npy`, `test_astro_40d.npy`
- `cache/_decoded_images/train_astro_88d.npy`, `test_astro_88d.npy`
- `base/zoobot_efficientnet_b0.safetensors` + `base/SOURCE.txt`

### Quick Reproduction Commands
```bash
# Phase 1 zero-retrain build + full audit + CSV export (4,056,018 elems, ~3 min)
.venv/bin/python train.py --run zoobot_v1_v4master
.venv/bin/python evaluate.py --run zoobot_v1_v4master --export-csvs

# Phase 2 5-fold Shared-Base LoRA build + eval (4,745,958 elems)
.venv/bin/python train.py --run zoobot_5fold_lora
.venv/bin/python evaluate.py --run zoobot_5fold_lora
```
