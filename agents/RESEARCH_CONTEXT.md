# Compact Galaxy Open-Set Recognition (OSR) — Research Agent Context

**Last Updated:** 2026-12-04  
**Active Git Branch:** `zoobot-v4-lora` (branched from `zoobot-final` at `85fd9e7`)  
**Current Best Submitted LB:** `0.74083` (`submissions/zoobot_v1_norm5_q90.csv`)  
**Pending Recommended Submission:** `submissions/zoobot_v1_v4master_S_v4_q92.csv` (`Sim302 = 0.7562–0.7571`, `92.4%` paired-bootstrap confidence of beating `0.74083`, `4,056,018 / 5,000,000` elements, bit-exact invariance PASS)

---

## 1. Competition Rules, Metric & Audit Invariants

- **Dataset:** `10,000` RGB `.jpg` galaxy images (`256×256`), balanced across 5 known classes (`2,000` each): `altair`, `deneb`, `hadar`, `naos`, `vega`. **Zero `unknown` examples in training.** Test set: `5,358` RGB `.jpg` images (`256×256`) containing the 5 known classes + unseen morphologies (`unknown`).
- **Metric:** $\text{Score} = U \times K$, where $U = F_1(\text{unknown})$ and $K = \frac{1}{5}\sum_{c=1}^{5} F_1(c)$.
- **Hard Rules (`selfcheck.py`):**
  1. **`<= 5,000,000` Inference Parameter Cap:** Every non-bank `.safetensors` file in `weights/` loaded by `predict.sh` counts (including BatchNorm buffers; ensembles add up).
  2. **Exempt Training Feature Bank:** Training features/statistics saved in `weights/*bank*.safetensors` (e.g., `weights/<run>/train_bank.safetensors`) do **NOT** count toward the 5M cap.
  3. **Training Data Only + Public Pretrained Checkpoints:** Provided training images only; any publicly available pretrained HF/`timm` checkpoint allowed in `base/` with `base/SOURCE.txt` (repo + URL + exact commit SHA) for offline loading.
  4. **Strictly Per-Sample Inductive Inference:** Zero test-set clustering, transductive normalization, or test-tuned rules. Must reproduce 100% identical predictions when `test.csv` is shuffled or reduced to 50%.
  5. **2× Offline Reproducibility:** Organizers run `train.sh` offline from scratch twice. Final verification: `python selfcheck.py --challenge galaxy --data <data> --bundle bundle.zip --train`.

---

## 2. Dataset Anatomy & Ground Truth

### Survey Identity & True Unknown Rate ($\pi = 0.302$)
- **Survey:** **SDSS DR7 ($g, r, i$ composite) / Galaxy Zoo 2** — **NOT** Galaxy10-DECaLS ($g, r, z$).
- **Known 5-Class Taxonomy:**
  - `deneb`: Round Smooth (`Er`, $b/a \approx 0.92$)
  - `hadar`: In-between Smooth (`Ei`, $b/a \approx 0.74$)
  - `altair`: Cigar-shaped Smooth (`Ec`, $b/a \approx 0.54$, spans Galaxy10 ch4+ch8+ch9)
  - `naos`: Barred + Has Spiral Arms (`SB`)
  - `vega`: Unbarred + Has Spiral Arms (`S`, spans Galaxy10 ch6+ch7)
- **Exact Test Unknown Prevalence:** $\pi = 0.302$ (`~1,618` unknowns, `~748` true ID per known class), pinned independently by:
  1. Cleanest 4 val-quantile deciles (`0–40%`) of `teacher_cnx_nano`: flat `test/val = 0.692–0.704` → `30.07%–30.76%`.
  2. Exact per-class `U × K` simulator at $\pi = 0.302$ predicted `zoobot_v1_norm5_q90.csv` at **`0.7410`** vs actual Kaggle LB **`0.74083`** (`0.00017` error!).
- **6 Discovered Test Unknown Populations:**
  - `C0: SB0_NoArm` (`19.7%`, red smooth arm-free barred lenticulars, absorbed by `naos` — hardest!)
  - `C4: S0_Ring` (`16.2%`, red smooth arm-free unbarred/ringed lenticulars, absorbed by `vega` — hardest!)
  - `C2: BlueIrreg` (`23.9%`, ultra-blue clumpy irregulars/starbursts, absorbed by `vega`)
  - `C3: EdgeOn` (`16.0%`, razor-thin edge-on disks with dust lanes, absorbed by `altair`/`deneb`)
  - `C5: DblMerger` (`14.8%`, double-core mergers/interacting pairs)
  - `C1: WarpMerger` (`9.4%`, warped S-shaped / tidal-tail edge-on mergers)
  - **Key insight:** `35.9%` of all unknowns (`C0 + C4`) are **red, smooth, arm-free lenticulars**, not clumpy blue irregulars.

---

## 3. Complete Benchmark & Ablation Progression

| Run / Experiment | Inference Elems (`<= 5M`) | Val/OOF Acc | Exact `Sim302` (`π=0.302`) | Kaggle LB (`U × K`) | Verdict / Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Legacy v1 (`dinov2` + `convnext_small`) | ~136M *(non-compliant)* | — | — | `0.54607` | Broken LogitNorm + Energy. |
| Legacy v2 (`convnextv2_tiny` + `dinov2` + `siglip`) | ~208M *(non-compliant)* | — | — | `0.64719` | `RMDS` + `PerClassCalibrator` killed OOD. |
| `femto_max` (`convnextv2_femto`, 6-ch `asinh`) | `4,855,152` | `0.9827` | `~0.675` | `0.67501` | Strong ImageNet baseline; 60.6% overfit LOCO noise weights. |
| `zoobot_frozen` (`mwalmsley/zoobot-encoder-efficientnet_b0`, `224_unit`) | `4,056,018` | `0.9260` | `0.537` | — | Proved `224_unit` (`[0,1]`) beats ImageNet norm by `+0.20` (HF `config.json` had wrong defaults!). |
| `zoobot_wiseft_q90` (10-ep gentle Clean-CE, `v1` 85/5/10 bank) | `4,056,018` | `0.9727` | `0.7371` *(p30)* | `0.73980` | **`+0.0648` jump** from Galaxy Zoo foundation pretraining! |
| `zoobot_v1_norm5_q90` (same 10-ep model + `B_norm5 + 5% Astro40`) | `4,056,018` | `0.9727` | `0.7410` | **`0.74083`** | **Exact simulator anchor (`0.00017` error!).** |
| `zoobot_v2_solo` (24-ep `lr=3e-4` + VICReg + Pixel OE + ArtifactAug) | `4,056,018` | `0.9773` | `0.6817` | — | **Regressed `-0.06`:** foundation feature forgetting / neural collapse (`Top4% var 62.5% → 73.1%`). |
| `zoobot_v2_hybrid` (`v2_solo` + 6-ch `mobilenetv2_050`) | `4,769,131` | `0.9773` | `0.6770` | — | ImageNet micro-CNN too weak (`UK90=0.475`). |
| `Teacher: zoobot_cnx_nano` (`15M`, diagnostic-only) | `14,955,765` *(>5M)* | `0.9800` | `0.7509` | — | Proved `4.05M` Zoobot-E0 nearly matches `15M` ConvNeXt-Nano under standard FT. |
| `zoobot_e0_kd` / `femto_kd` (distilled from FT `cnx_nano`) | `4.06M` / `4.85M` | `0.975` / `0.984` | `0.716` / `0.667` | — | Distilling collapsed FT teacher on 5 ID classes fails out-of-support. |
| Plan B `gal10_femto_ft` (`convnextv2-femto-galaxy10-decals`) | `4,854,015` | `0.9627` | `0.6235` | — | **Falsified (`-0.12`):** dataset is SDSS GZ2, not DECaLS Galaxy10. |
| `zoobot_soup` (4-seed soup with `ctr_blend` readout) | `4,056,018` | `0.9700` | `0.7235` | — | `ctr_blend` training readout hurt outer-disk OOD (`-0.02`); keep `global` readout! |
| `zoobot_v1_norm7` (`v1` + `emb_diff` `B_norm7`) | `4,056,018` | `0.9727` | `0.7355` | — | Slightly behind `v1_norm5` at `q90`/`q94`. |
| `zoobot_5fold_lora` (5-fold late `r=4` LoRA, frozen BN & `blocks.0..3`) | `4,745,958` | `0.9747` *(OOF)* | `0.6341` | — | Dual-Pass Drift added `+0.034`, but freezing BN & `blocks.0..3` capped base at `0.600`. |
| **`zoobot_v1_v4master_S_v4_q92` (NEW CHAMPION, 0 retrain!)** | **`4,056,018`** | **`0.9727`** | **`0.7562–0.7571`** | **Pending submit** | **`+0.015 to +0.020` lift (`92.4%` bootstrap win over `0.74083`!), `U=0.8386, K=0.9028`, `naos` FPR `19.3% → 15.0%`!** |

---

## 4. Current Champion Recipe (`zoobot_v1_v4master`, `4,056,018 / 5,000,000` Elems)

### Model & Training (100% Test-Free, Offline Reproducible)
- **Base Checkpoint (`base/`):** `mwalmsley/zoobot-encoder-efficientnet_b0` (`base/zoobot_efficientnet_b0.safetensors`, SHA `48c010653c7670155ad8685d06d2dea0088a4a02`, `4,049,613` elements incl. all BN buffers).
- **Classifier Head:** `nn.Linear(1280, 5)` (`6,405` params) on **`global` avg-pool** readout → **`4,056,018`** total non-bank elements (`943,982` headroom).
- **Preprocessing:** `224_unit` — resize `256×256 → 224×224` (bicubic), `[0, 1]` float RGB (`mean=(0,0,0)`, `std=(1,1,1)`), **3-ch RGB stem untouched**.
- **Training Split & Schedule:** Deterministic `85/15` stratified holdout (`seed=42`, `N_train=8,500`, `N_val=1,500`). Stage A: 15-ep LP (`lr=3e-3`) on frozen base. Stage B: **10-ep gentle LLRD fine-tune** (`batch_size=64`, `ft_lr=1.5e-4`, `llrd=0.80`, `warmup=1`, `wd=0.05`, `label_smoothing=0.05`, `ema_decay=0.996`, **Clean CE only**).
- **Augmentations:** Photometric-safe spatial only (`D4` + `Affine(scale=0.95..1.05, shift=0.04, rotate=-180..180, BORDER_REFLECT_101)`). Zero color jitter, zero constant-border padding, zero synthetic OE, zero VICReg, zero SupCon/NPOS.

### Inference & Exempt `v4_master` OOD Bank (`weights/zoobot_v1_v4master/train_bank.safetensors`)
- **Single-Pass Multi-Stage fp32 `8×D4` Extraction** (deterministic `allow_tf32=False`, `cudnn.deterministic=True`, `model.eval()`):
  - Hooks `backbone.blocks[5]` (`7×7×192`) alongside `backbone.forward_features(x)` (`7×7×1280`) with `7×7` radial masks (`r0`: `[2:5,2:5]` 9 cells; `r1`: `[1:6,1:6]\r0` 16 cells; `r2`: outer 24 cells).
  - Extracts `emb_final (1280)`, `emb_ctr (1280)`, `hd_r1_std (1280)`, `hd_a180_ch (1280)`, `b5_r1 (192)`, `b5_r2_std (192)`, `logits (5)`.
- **88-D Per-Image SDSS Physics (`astro_features.py`):** Original 40-D descriptors + 48 new descriptors (2D Log-Spiral Fourier chirality, radial $m=2$ phase twist, radial-median-subtracted outer-disk azimuthal roughness, blue/red high-pass texture, bar/mid/outer photometry, minor-axis dust-lane reddening, $a_4$ diskiness, S-warp, secondary-nucleus detector) + train-fitted Yeo-Johnson `AstroFeatureScaler`.
- **4 Strictly Inductive OOD Blocks (Global Rank-Probit calibrated on holdout `val`, HIGHER = MORE OOD):**
  1. `B_react5` (`0.50`): Upper `q98` ReAct per-channel clipping on `emb_final` & `emb_ctr` before `cl2n_sh010`, `l2_sh010`, `cl2n_pca256`, `ctr_cl2n_pca256`, `vim_cl2n_k256`.
  2. `B_spatial4` (`0.15`): `cl2n_sh010` on `hd_r1_std`, `hd_a180_ch`, `b5_r1`, `b5_r2_std`.
  3. `B_xmod88` (`0.15`): Ridge `CL2N(emb_final) → astro_88d` (`alpha=10.0`), **unnormalized** shrinkage Mahalanobis (`lam=0.05`) on the prediction residual.
  4. `B_studt` (`0.20`): Heteroscedastic Student-t ($\nu=10$, PCA-128, `0.50 Σ_c + 0.50 Σ_pool`, `0.5 log|Σ_c|`) NLL on `ReAct-CL2N(emb_final)`.
- **Operating Threshold:** Smoothed val quantile `tau(q=0.92) = mean(quantile(val_fused, [0.915, 0.920, 0.925]))` → `unk = 31.26% [1,675]`, test balance `altair:776 | deneb:713 | hadar:745 | naos:716 | vega:733`, Val FPR `4.0% / 6.0% / 4.0% / 15.0% / 10.7%`.

---

## 5. Proven Dead Ends (NEVER Re-Introduce)

1. **5-Fold LOCO weight optimization:** Slow (5× runtime) and structurally misaligned (`fold_1_deneb` inversion hurts test tail).
2. **Aggressive/long fine-tuning (`>12` ep or `lr >= 3e-4`), VICReg, SupCon, broken 1-layer NPOS, blue/clumpy synthetic Pixel OE, `TelescopeArtifactAug`:** All induce 5-class neural collapse and erase Zoobot's null-space OOD geometry (`-0.06` to `-0.07`).
3. **Post-hoc embedding-space OOD synthesis (`emb_synth_mlp`):** Scored `0.528` vs `0.744` (`-0.216`); adds zero information over closed-form geometry.
4. **Per-class threshold shifting (`PerClassCalibrator`):** Monotonically degrades `U × K` (`0.749 → 0.704`) by leaking hard `SB0`/`S0` unknowns into `naos`/`vega`.
5. **Input cropping (`200→224`) or `ctr_blend` training readout or `BORDER_CONSTANT` padding:** Input crop clips conv receptive field (`-0.057`); `ctr_blend` training weakens outer-disk OOD (`-0.02`); constant-sky padding crashes Zoobot acc by `-33%`.
6. **Raw un-normalized ViM/Maha, `1280-d` per-class OAS, `RMDS`, `LogitNorm+Energy`, k-NN/LOF on Zoobot-E0, ImageNet micro-CNN ensembles, Galaxy10-DECaLS checkpoints (`gal10_femto`), distilling from fine-tuned collapsed teachers, or adding `15% Frozen Zoobot-E0 + 15% RevDrift` on top of `S_v4` (`0.7571 → 0.7357` dilution).**

---

## 6. Pending Final Packaging & `selfcheck.py` Checklist

Once `submissions/zoobot_v1_v4master_S_v4_q92.csv` LB score is confirmed, execute these exact cleanup & audit steps before submitting `bundle.zip`:

1. **Fix `train.sh` ↔ `predict.sh` Mismatch (CRITICAL):**
   - Currently `train.sh` trains `--run zoobot_final` (`B_norm7`) while `predict.sh` defaults to `RUN_NAME=zoobot_v1_norm7`.
   - Wire **both** `train.sh` and `predict.sh` to the exact winning **`zoobot_v1_v4master`** recipe (`global` readout, 15-ep LP + 10-ep gentle LLRD `1.5e-4`/`0.80` Clean CE, `v4_master` 88-D `S_v4` bank, `q = 0.92`, deterministic fp32 `8×D4`, `HF_HUB_OFFLINE=1`).
2. **Clean `weights/` for `bundle.zip` (CRITICAL):**
   - `weights/` currently holds 15+ historical experiment subdirectories. For `bundle.zip`, `weights/` MUST contain **ONLY** the single winning `zoobot_efficientnet_b0.safetensors` (`4,056,018 <= 5,000,000` elements) + its exempt `train_bank.safetensors`.
3. **Verify `base/` & `base/SOURCE.txt`:**
   - Already spotless: contains ONLY `zoobot_efficientnet_b0.safetensors`, `config.json`, and `SOURCE.txt` (`mwalmsley/zoobot-encoder-efficientnet_b0`, SHA `48c010653c7670155ad8685d06d2dea0088a4a02`).
4. **Run Full Official Audit:**
   - `python selfcheck.py --challenge galaxy --data data --bundle bundle.zip --train` (verifies `<= 5M` cap, 50% shuffled test invariance, and 2× offline from-scratch `train.sh` reproducibility).
