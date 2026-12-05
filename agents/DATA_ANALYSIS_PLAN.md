# DATA_ANALYSIS_PLAN.md: finding general cues on top of the v6 architecture

> **Written:** 2026-12-05 · **Starting point:** Kaggle notebook version 6 scored **0.78** (LB U×K). Fill in run / fusion / q below.
> **Goal:** don't change the architecture. Find **simple, general, per-sample patterns** ("cues") that separate unknowns
> from knowns where the current model is unsure, and add each as a small extra signal in the bank.

| v6 reference | value |
|---|---|
| run / fusion / q | `TODO` (e.g. `fdv_nano_r12 / S_fdv_core / q92`) |
| LB U×K | 0.78 |
| Sim302 (mean q90..94) | `TODO` |

---

## 0. Ground rules

1. **A cue must be per-sample and fitted on train only.** Test is used for *diagnosis only* (looking, clustering, counting), never to fit a rule.
2. **"General" means it survives leave-one-cluster-out (§2).** A cue that only catches one unknown family is overfitting the test set.
3. **Every cue enters the same way:** raw score → Rank-Probit on val → block `B_x` → `S_new = (1-w)·S_best + w·B_x` with w ∈ {0.05, 0.10, 0.15}. Nothing else changes.
4. **Budget:** most analyses run on cached features (`outputs/<run>/feats_trva.npz`, test feats, 88-D astro, images). No retraining is needed until Phase 4.

---

## 1. Phase 1: where are the remaining points lost? (error anatomy, ~1 session, CPU-friendly)

Everything else depends on knowing which errors cost the most.

| # | Analysis | How | Output |
|---|---|---|---|
| 1.1 | **Loss decomposition** | Use the Sim302 simulator at the v6 τ to split the gap to 1.0 into: unknown recall loss (FN), known false alarms (FP), known↔known confusion | One bar chart: which of the three dominates |
| 1.2 | **Per-class absorption** | Test images predicted known but with score in the top band below τ: count by predicted class | Which class "sink" swallows unknowns (expected: naos, vega) |
| 1.3 | **Borderline band** | Test images with fused z ∈ [τ−0.5, τ+0.5] (≈ the decisions most likely to be wrong) | The working set for Phases 2–3 (expect ~600–900 images) |
| 1.4 | **Val false alarms** | Val ID images above τ (the ~8% FPR). Contact sheet + nuisance values (§3) | What makes a *real* known look unknown |
| 1.5 | **Re-cluster the unknowns** | K-means / HDBSCAN on high-confidence test unknowns (z > τ+1) in [T ⊕ M ⊕ astro-88] space, K=4..10, plus contact sheets | Updated unknown families for v6 (the old 6: SB0, S0/ring, blue irregular, edge-on, double-core merger, warped merger) |
| 1.6 | **Cluster recall** | For each family: % above τ. Also map borderline images to their nearest family | Which family is still leaking, and how much it costs |

**Decision:** the 1–2 families/sinks with the largest (leak × size) drive Phase 3.

---

## 2. Validation protocol for "general" cues (build once, reuse)

We have no labeled unknowns, so build a **pseudo-OOD audit set** and use it only to *rank* cues, never to fit them:

* **Pseudo-unknowns:** test images with z > τ+1 that are assigned to a family in 1.5 (high-confidence unknowns).
* **Knowns:** the 1,500 val images (real labels).
* **Hard set:** the borderline band from 1.3. AUC on it is reported separately, since this is where gains come from.

For each candidate cue report:
1. AUROC(pseudo-unknown vs val-known) **per family** and **leave-one-family-out mean**.
2. Partial correlation with the current fused score. Below ~0.5 means the cue is new information. Above 0.8 means it's redundant.
3. ΔSim302 (mean q90..94) after adding it at w = 0.10.

**A cue passes** if it has AUROC > 0.65 on ≥ 3 families (or on the hard set), partial-r < 0.6, and ΔSim ≥ +0.003 at two adjacent q's.
Bias warning: pseudo-unknowns are the *easy* ones (already above τ), so the hard-set AUC matters most.

---

## 3. Phase 2: nuisance factors, i.e. cues that should NOT matter (high ROI, cheap)

**Pattern:** OOD scores often depend on things unrelated to morphology. When they do, faint, small, crowded or off-centre knowns get flagged, and confident-looking unknowns pass.
**Fix pattern:** *conditional calibration*: regress the score on nuisance variables using train/val ID only, then use the residual.

| Nuisance variable (per image, from pixels) | Why suspect |
|---|---|
| Galaxy apparent size (half-light radius from the radial profile) | Small galaxies = less morphology visible, so Mahalanobis distance rises |
| Total flux / surface brightness | Faint objects are noisier |
| Centroid offset from centre | Off-centre breaks the 3×3 centre embedding and the radial rings |
| Sky level + sky noise (corner MAD) | SDSS fields vary; the noise floor was already shown to matter (−33% acc trap) |
| # foreground stars / bright point sources (r > 78 px) | Already known to cause naos/vega FPs |
| Neighbour objects / blending (# segments) | Looks merger-like |
| Edge truncation (flux on the border) | Large galaxies clipped by the frame |
| Colour (g−r proxy) of the whole frame | Redshift / extinction shifts |

Steps:
1. Compute these ~10 numbers for train, val and test. Many already exist inside the 88-D astro vector.
2. **Score dependence:** Spearman(score, nuisance) on *val knowns*. Anything with |ρ| > 0.15 is a leak.
3. **Covariate shift:** compare nuisance distributions train vs test. If test knowns are fainter or smaller, a val-calibrated τ under-flags or over-flags.
4. **Fix:** a monotone (isotonic) or 2-D binned fit of the ID score quantile vs nuisance on **val**, then `z_adj = z − f(nuisance)`. This stays per-sample and inductive, and it is *not* the falsified per-class threshold: it conditions on image properties, not on the predicted class.
5. Check that it lowers val FPR at fixed recall on the pseudo-OOD set (§2).

---

## 4. Phase 3: physics consistency cues ("a naos must have arms")

**Pattern:** each known class implies physical properties. Unknowns get absorbed into a class while violating them, e.g. an SB0 (bar, no arms) absorbed into naos (bar + arms).
**Cue form:** *class-conditional consistency test*. For the predicted class c, how atypical is the image on the few properties that define c?

| Predicted class | Defining property (train-measurable) | Unknown it should catch |
|---|---|---|
| naos (barred spiral) | arm strength: m=2 log-spiral Fourier amplitude at mid radius, chirality, azimuthal roughness | SB0 (bar, smooth disk) |
| vega (unbarred spiral) | arm strength + blue outer disk (outer g−r bluer than bulge) | S0 / ring (red, smooth); blue irregular (no ordered arms, high clumpiness) |
| altair (cigar smooth) | smoothness (low high-pass residual), no dust lane, symmetric | edge-on disk with dust lane, warped merger |
| deneb / hadar (round/in-between smooth) | single nucleus, low asymmetry, smooth profile (Sérsic-like) | double-core merger, compact irregular |

Steps:
1. For each class c, pick 3–6 defining features from the 88-D astro (or add 2–3 new ones: arm-strength index, outer-disk colour gradient, secondary-peak flux ratio).
2. Fit, **on train only**, each class's distribution of those features (robust z per feature, or a small 1-class density, e.g. a Gaussian on Yeo-Johnson-scaled features).
3. Cue = one-sided atypicality under the **predicted** class (e.g. "too few arms for naos"). Two-sided tests just re-flag normal variation.
4. Report per §2, especially on the family that the class absorbs.

This generalises the old `B_xmod88` (a global residual) into a *targeted, interpretable, class-aware* check. It should help on exactly the hardest families (SB0, S0).

---

## 5. Phase 4: consistency / stability cues (per-sample, need extra forward passes)

**Pattern:** knowns look the same however you view them. Unknowns, which sit off the training manifold, are less stable.

| Cue | Compute | Cost |
|---|---|---|
| D4 disagreement | variance of the embedding / argmax changes across the 8 views (already averaged away today) | free (re-use the passes) |
| Scale stability | prediction + embedding at zoom 0.85× / 1.15× vs 1× | +2 passes |
| T vs M disagreement | argmax(T) vs nearest-class(M); cosine of class-mean-relative directions | free |
| Margin vs distance mismatch | high softmax margin **and** high feature distance → "confidently wrong" | free |
| Centre vs global | already in emb_ctr; test the *difference* signal again under the new model | free |

D4 dispersion was weak on the old model (UK90 0.11–0.30). Re-test it once on v6, but give priority to scale stability and T/M disagreement, which are untested.

---

## 6. Phase 5: training-set hygiene (feeds the bank; cheap)

**Pattern:** GZ2 labels are vote-based. Some training "naos/vega" are really lenticular or ambiguous, which widens class covariances and hides SB0/S0.

1. Out-of-fold losses / OOD scores on the 10k train (5-fold, features only).
2. Inspect the top 1–2% per class. Are they mislabeled, ambiguous, or near-unknown morphologies?
3. Experiment: fit the **bank** (means/covariances only; the network is unchanged) without the worst 1–2% per class. This should give tighter class regions and more SB0/S0 caught.
4. Accept only if val FPR doesn't rise and the §2 metrics improve.

---

## 7. Phase 6: fusion structure

1. Spearman matrix of all blocks on val + borderline: drop redundant blocks and keep complementary ones.
2. Check whether the gain is **local**: does a cue help only within certain predicted classes or nuisance ranges? If yes, apply it there only (still per-sample, train-fitted).
3. Keep fusion weights **pre-declared** (0.05/0.10/0.15 grid, choose by the q90..94 mean). No free optimisation on test.

---

## 8. Execution order & time

| Order | Phase | Needs | ~Time | Expected value |
|---|---|---|---|---|
| 1 | §1 error anatomy | cached feats + images | 2–3 h | Tells us *where* to look |
| 2 | §2 audit set | §1 clusters | 1 h | Makes every later step measurable |
| 3 | §3 nuisance | pixels | 2–3 h | Most likely quick win (FP cuts) |
| 4 | §4 physics consistency | astro-88 (+2–3 new features) | 3–4 h | Targets the SB0/S0 leak |
| 5 | §6 hygiene | 5-fold features | 2 h | Small, safe |
| 6 | §5 stability | GPU, extra passes | 1–2 h | Uncertain |
| 7 | §7 fusion | all of the above | 1 h | Packaging |

**Submission policy:** at most 1–2 LB probes per phase, only for cues that pass §2. Keep the 0.78 version as the fallback.

## 9. Deliverables

* `notebooks/analysis_v6.ipynb`: one section per phase, with contact sheets (PNG grids of borderline / FP / family examples).
* `v5/cues.py`: each accepted cue as `fit(train) / score(sample)` and plugged into `V5Scorer` as an optional block.
* A table per cue: AUROC per family, leave-one-family-out, partial-r, ΔSim, LB (if probed).
