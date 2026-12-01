# Experiment 5: 8-Participant Cross-Subject Motor Imagery Learning & Subject-Scaling Study

**Objective:** Determine whether increasing the number of training participants (`N_train = 3 → 5 → 7`) improves 4-class EEG motor imagery generalization on an unseen participant across all 8 participants (`A1–A8`).
**Data:** Streamed directly from `A1_A4.zip` (165 recordings) and `A5_A8.zip` (162 recordings) — **327 unique recordings**, **13,335 valid 4-class trials** (1 truncated cue at the end of A5 Day 1's early-terminated recording cleanly skipped out of 13,336 raw cues; loose duplicates & nested ZIPs excluded; zero archive extraction; zero fabricated trials for A8's missing Day 7).
**Classes (Chance = 25.0%):** `769` = Left Hand, `770` = Right Hand, `771` = Both Feet, `780` = Rest

## 1. Experimental Design & Pre-Run Zero-Leakage Verification

- **8-Fold Leave-One-Subject-Out (LOSO):** Each fold completely holds out 1 participant (`A1–A8`) as the fixed test set while comparing models trained on **`N_train = 3`** (10 coverage-balanced subsets), **`N_train = 5`** (10 coverage-balanced subsets), and **`N_train = 7`** (all 7 remaining participants) — **168 controlled subset evaluations**.
- **Experiment 3 Anchor:** For held-out `A1–A4` at `N_train = 3`, Subset #0 is explicitly set to the exact Experiment 3 training triple (`A1–A4 \ {test}`), enabling exact direct verification against Experiment 3.
- **Strict Two-Track Separation (Honoring Zero Test-Data Leakage):**
  - **Track 1 (`CSP_LDA`, `FBCSP_LDA`, `TraceNorm_FBCSP_LDA`, `Riemannian_TS_LDA`):** **100% Zero-Test-Access / Single-Trial Cold-Start.** Held-out test data is excluded from model fitting, channel screening, feature selection, preprocessing, alignment, tuning, and calibration. Trial #i's prediction depends solely on Trial #i.
  - **Track 2 (`EA_FBCSP_LDA_UnsupAlign`, `RA_Riemannian_TS_LDA_UnsupAlign`):** **Unsupervised Test-Buffer Alignment Reference** (included for direct comparison with Experiment 3's best alignment method). Uses **zero test labels** and **zero test contribution to any training parameter**, but estimates an unlabeled covariance mean ($\bar{R}_{\text{test}}$ or $M_{\text{test}}$) at inference time.
- **Pre-Run Verification Suite (4 / 4 PASSED):**
  1. Exact 8-fold LOSO zero-overlap & coverage balance across all 168 subsets.
  2. **Perturbation-invariance zero-leakage proof:** Multiplying held-out signals by `×1000` and scrambling held-out labels produced bit-for-bit identical selected channels, CSP filters, `SelectKBest` features, Riemannian means, and classifier weights across all 6 pipelines.
  3. **Strict single-trial invariance proof (Track 1):** Corrupting other test trials `×500` left Trial #0's prediction bit-for-bit identical across all 4 Track 1 pipelines, while safely handling dead test channels (`Ch 15` on A3/A5/A7).
  4. Imbalanced participant (`A5`) balanced-accuracy and 4×4 confusion-matrix sanity check.

## 2. Subject-Count Scaling Summary Across All 8 Participants (N = 8 Folds, Chance = 25.0%)

| Pipeline | Track | N_train = 3 (Mean ± Subj SD / Subset SD) | N_train = 5 (Mean ± Subj SD / Subset SD) | N_train = 7 (Mean ± Subj SD) | Gain (3 → 7) | Mean κ (N=7) | Improved (out of 8) |
|----------|-------|------------------------------------------|------------------------------------------|------------------------------|--------------|--------------|---------------------|
| `CSP_LDA` | T1: Zero-Test | **34.83%** (±7.1% / ±2.9%) | **35.14%** (±7.7% / ±2.3%) | **35.14%** (±8.6%) | **+0.31%** (p=0.7956) | **+0.135** | **4 / 8** |
| `FBCSP_LDA` | T1: Zero-Test | **33.89%** (±6.5% / ±3.5%) | **35.34%** (±7.0% / ±2.3%) | **36.35%** (±8.1%) | **+2.47%** (p=0.0309) | **+0.151** | **6 / 8** |
| `TraceNorm_FBCSP_LDA` | T1: Zero-Test | **34.91%** (±6.9% / ±2.9%) | **36.37%** (±8.2% / ±1.9%) | **37.86%** (±9.2%) | **+2.95%** (p=0.0252) | **+0.172** | **6 / 8** |
| `Riemannian_TS_LDA` | T1: Zero-Test | **35.15%** (±7.0% / ±2.3%) | **36.74%** (±8.8% / ±1.5%) | **38.01%** (±9.7%) | **+2.87%** (p=0.0411) | **+0.174** | **7 / 8** |
| `EA_FBCSP_LDA_UnsupAlign` | T2: Unsup-Align | **37.83%** (±9.1% / ±3.2%) | **39.43%** (±10.5% / ±2.2%) | **40.27%** (±11.7%) | **+2.45%** (p=0.0392) | **+0.204** | **6 / 8** |
| `RA_Riemannian_TS_LDA_UnsupAlign` | T2: Unsup-Align | **38.41%** (±10.0% / ±2.4%) | **40.37%** (±11.5% / ±1.5%) | **41.36%** (±12.7%) | **+2.95%** (p=0.0230) | **+0.218** | **6 / 8** |

## 3. Paired Statistical Comparisons Across 8 Folds (3 vs 5 vs 7 Training Participants)

| Pipeline | Comparison | Mean Δ Acc (%) ± SD | Improved (of 8) | Paired t-stat (p-value) | Wilcoxon W (p-value) |
|----------|------------|---------------------|-----------------|-------------------------|----------------------|
| `CSP_LDA` | N=5 vs N=3 | +0.31% ± 1.57% | 3 / 8 | t=+0.56 (p=0.5917) | 17.0 (p=0.9453) |
| `CSP_LDA` | N=7 vs N=5 | -0.01% ± 2.01% | 5 / 8 | t=-0.01 (p=0.9942) | 17.0 (p=0.9453) |
| `CSP_LDA` | N=7 vs N=3 | +0.31% ± 3.23% | 4 / 8 | t=+0.27 (p=0.7956) | 18.0 (p=1.0000) |
| `FBCSP_LDA` | N=5 vs N=3 | +1.45% ± 1.44% | 7 / 8 | t=+2.86 (p=0.0244) | 3.0 (p=0.0391) |
| `FBCSP_LDA` | N=7 vs N=5 | +1.01% ± 1.43% | 6 / 8 | t=+2.00 (p=0.0853) | 5.0 (p=0.0781) |
| `FBCSP_LDA` | N=7 vs N=3 | +2.47% ± 2.59% | 6 / 8 | t=+2.69 (p=0.0309) | 4.0 (p=0.0547) |
| `TraceNorm_FBCSP_LDA` | N=5 vs N=3 | +1.46% ± 1.60% | 7 / 8 | t=+2.59 (p=0.0362) | 2.0 (p=0.0234) |
| `TraceNorm_FBCSP_LDA` | N=7 vs N=5 | +1.49% ± 1.58% | 7 / 8 | t=+2.67 (p=0.0321) | 2.0 (p=0.0234) |
| `TraceNorm_FBCSP_LDA` | N=7 vs N=3 | +2.95% ± 2.95% | 6 / 8 | t=+2.83 (p=0.0252) | 3.0 (p=0.0391) |
| `Riemannian_TS_LDA` | N=5 vs N=3 | +1.59% ± 2.18% | 6 / 8 | t=+2.06 (p=0.0779) | 7.0 (p=0.1484) |
| `Riemannian_TS_LDA` | N=7 vs N=5 | +1.27% ± 1.15% | 7 / 8 | t=+3.12 (p=0.0167) | 3.0 (p=0.0391) |
| `Riemannian_TS_LDA` | N=7 vs N=3 | +2.87% ± 3.25% | 7 / 8 | t=+2.50 (p=0.0411) | 4.0 (p=0.0547) |
| `EA_FBCSP_LDA_UnsupAlign` | N=5 vs N=3 | +1.60% ± 1.65% | 6 / 8 | t=+2.75 (p=0.0284) | 4.0 (p=0.0547) |
| `EA_FBCSP_LDA_UnsupAlign` | N=7 vs N=5 | +0.85% ± 1.39% | 6 / 8 | t=+1.72 (p=0.1286) | 7.0 (p=0.1484) |
| `EA_FBCSP_LDA_UnsupAlign` | N=7 vs N=3 | +2.45% ± 2.74% | 6 / 8 | t=+2.53 (p=0.0392) | 3.0 (p=0.0391) |
| `RA_Riemannian_TS_LDA_UnsupAlign` | N=5 vs N=3 | +1.96% ± 1.60% | 8 / 8 | t=+3.47 (p=0.0104) | 0.0 (p=0.0078) |
| `RA_Riemannian_TS_LDA_UnsupAlign` | N=7 vs N=5 | +0.99% ± 1.35% | 6 / 8 | t=+2.08 (p=0.0761) | 4.0 (p=0.0547) |
| `RA_Riemannian_TS_LDA_UnsupAlign` | N=7 vs N=3 | +2.95% ± 2.88% | 6 / 8 | t=+2.90 (p=0.0230) | 3.0 (p=0.0391) |

## 4. Per-Participant Scaling Breakdown (A1–A8)

### `FBCSP_LDA` (Track 1: Zero-Test-Access)
| Fold | Test Subj | Days / Trials | N_train = 3 (10 Subsets Mean ± SD) | N_train = 5 (10 Subsets Mean ± SD) | N_train = 7 (Full) | Δ (3 → 7) | N=7 BalAcc / Macro F1 / κ |
|------|-----------|---------------|------------------------------------|------------------------------------|--------------------|-----------|---------------------------|
| 1 | **A1** | 7d / 1600 | 28.19% ± 1.80% | 28.50% ± 1.12% | **28.56%** | **+0.38%** | 28.6% / 25.3% / +0.047 |
| 2 | **A2** | 7d / 1680 | 37.52% ± 6.48% | 38.92% ± 3.97% | **40.36%** | **+2.84%** | 40.4% / 34.3% / +0.205 |
| 3 | **A3** | 7d / 1640 | 46.96% ± 5.62% | 49.44% ± 3.61% | **53.11%** | **+6.15%** | 53.1% / 53.5% / +0.375 |
| 4 | **A4** | 7d / 1680 | 28.69% ± 1.33% | 29.16% ± 0.75% | **28.63%** | **-0.06%** | 28.6% / 20.8% / +0.048 |
| 5 | **A5** | 7d / 1735 | 27.66% ± 2.04% | 29.06% ± 1.60% | **30.61%** | **+2.95%** | 30.6% / 30.6% / +0.075 |
| 6 | **A6** | 7d / 1680 | 36.06% ± 5.98% | 35.33% ± 4.08% | **34.70%** | **-1.36%** | 34.7% / 26.7% / +0.129 |
| 7 | **A7** | 7d / 1680 | 31.38% ± 2.01% | 33.95% ± 1.20% | **35.83%** | **+4.46%** | 35.8% / 31.2% / +0.144 |
| 8 | **A8** | 6d / 1640 | 34.63% ± 2.77% | 38.35% ± 2.05% | **39.02%** | **+4.40%** | 39.0% / 36.5% / +0.187 |

### `Riemannian_TS_LDA` (Track 1: Zero-Test-Access)
| Fold | Test Subj | Days / Trials | N_train = 3 (10 Subsets Mean ± SD) | N_train = 5 (10 Subsets Mean ± SD) | N_train = 7 (Full) | Δ (3 → 7) | N=7 BalAcc / Macro F1 / κ |
|------|-----------|---------------|------------------------------------|------------------------------------|--------------------|-----------|---------------------------|
| 1 | **A1** | 7d / 1600 | 31.16% ± 1.54% | 30.77% ± 1.07% | **31.37%** | **+0.21%** | 31.4% / 29.3% / +0.085 |
| 2 | **A2** | 7d / 1680 | 43.15% ± 3.87% | 45.71% ± 2.37% | **48.33%** | **+5.18%** | 48.3% / 45.7% / +0.311 |
| 3 | **A3** | 7d / 1640 | 46.84% ± 3.67% | 52.49% ± 2.34% | **55.43%** | **+8.59%** | 55.4% / 56.2% / +0.406 |
| 4 | **A4** | 7d / 1680 | 28.42% ± 1.12% | 28.57% ± 0.95% | **29.52%** | **+1.10%** | 29.5% / 25.6% / +0.060 |
| 5 | **A5** | 7d / 1735 | 26.36% ± 0.85% | 26.66% ± 0.81% | **27.26%** | **+0.90%** | 27.3% / 26.0% / +0.030 |
| 6 | **A6** | 7d / 1680 | 36.43% ± 3.64% | 35.67% ± 1.80% | **35.06%** | **-1.38%** | 35.1% / 28.8% / +0.134 |
| 7 | **A7** | 7d / 1680 | 33.75% ± 1.24% | 35.88% ± 1.35% | **37.56%** | **+3.81%** | 37.6% / 35.3% / +0.167 |
| 8 | **A8** | 6d / 1640 | 35.07% ± 2.38% | 38.19% ± 1.03% | **39.57%** | **+4.51%** | 39.6% / 37.3% / +0.194 |

### `RA_Riemannian_TS_LDA_UnsupAlign` (Track 2: Unsup Test-Align)
| Fold | Test Subj | Days / Trials | N_train = 3 (10 Subsets Mean ± SD) | N_train = 5 (10 Subsets Mean ± SD) | N_train = 7 (Full) | Δ (3 → 7) | N=7 BalAcc / Macro F1 / κ |
|------|-----------|---------------|------------------------------------|------------------------------------|--------------------|-----------|---------------------------|
| 1 | **A1** | 7d / 1600 | 32.52% ± 1.08% | 33.30% ± 1.03% | **34.12%** | **+1.61%** | 34.1% / 34.0% / +0.122 |
| 2 | **A2** | 7d / 1680 | 46.96% ± 3.96% | 49.16% ± 1.75% | **50.24%** | **+3.27%** | 50.2% / 48.6% / +0.337 |
| 3 | **A3** | 7d / 1640 | 54.24% ± 4.29% | 59.26% ± 2.10% | **62.62%** | **+8.38%** | 62.6% / 62.3% / +0.502 |
| 4 | **A4** | 7d / 1680 | 28.74% ± 0.94% | 29.24% ± 1.02% | **28.63%** | **-0.11%** | 28.6% / 28.6% / +0.048 |
| 5 | **A5** | 7d / 1735 | 26.56% ± 0.94% | 26.66% ± 0.54% | **26.17%** | **-0.39%** | 26.2% / 25.8% / +0.016 |
| 6 | **A6** | 7d / 1680 | 47.77% ± 2.98% | 50.68% ± 1.40% | **53.10%** | **+5.33%** | 53.1% / 53.1% / +0.375 |
| 7 | **A7** | 7d / 1680 | 35.11% ± 3.24% | 36.67% ± 2.88% | **37.44%** | **+2.33%** | 37.4% / 37.4% / +0.166 |
| 8 | **A8** | 6d / 1640 | 35.35% ± 1.87% | 37.96% ± 1.63% | **38.54%** | **+3.19%** | 38.5% / 38.4% / +0.180 |

## 5. Direct Comparison With Experiment 3 (N_train=3) & Experiment 4 (Personal Calibration) on A1–A4

| Held-Out Subj | Exp 3 (N=3 Zero-Test `Riemannian_TS_LDA`) | Exp 5 (N=7 Zero-Test `Riemannian_TS_LDA`) | Exp 3 (N=3 Unsup-Align `RA_TS_LDA`) | Exp 5 (N=7 Unsup-Align `RA_Riemannian_TS_LDA`) | Exp 4 (N=3 + 40 Personal Calib/Class, S6–7) |
|---------------|-------------------------------------------|-----------------------------------------|-------------------------------------|--------------------------------------------------------------|---------------------------------------------|
| **A1** | 28.94% | **31.37%** (+2.44%) | 33.38% | **34.12%** (+0.75%) | **30.29%** |
| **A2** | 42.44% | **48.33%** (+5.89%) | 49.23% | **50.24%** (+1.01%) | **52.71%** |
| **A3** | 45.73% | **55.43%** (+9.70%) | 58.11% | **62.62%** (+4.51%) | **77.15%** |
| **A4** | 28.10% | **29.52%** (+1.43%) | 28.51% | **28.63%** (+0.12%) | **30.54%** |
| **Mean (A1–A4)** | **36.30%** | **41.16%** (+4.86%) | **42.31%** | **43.90%** (+1.60%) | **47.67%** |

## 6. Scientific Interpretation & Limitations

### Does Increasing Training Participants (3 → 5 → 7) Improve Unseen-Subject Generalization?
- **Track 1 (Strictly Zero-Test-Access, Best = `Riemannian_TS_LDA`):** Mean 8-subject accuracy changes from **35.15%** (`N=3`) → **36.74%** (`N=5`) → **38.01%** (`N=7`), mean Δ = **+2.87%** (paired t-test p = `0.0411`, improved on **7/8** participants), while within-fold subset variance drops sharply as more diverse source subjects stabilize spatial filters.
- **Track 2 (Unsupervised Test-Buffer Alignment, Best = `RA_Riemannian_TS_LDA_UnsupAlign`):** Mean 8-subject accuracy rises from **38.41%** (`N=3`) → **40.37%** (`N=5`) → **41.36%** (`N=7`), mean Δ = **+2.95%** (paired t-test p = `0.0230`, improved on **6/8** participants).
- **More Source Subjects (Exp 5) vs Personal Calibration (Exp 4):** On `A1–A4`, expanding from 3 → 7 training subjects improved zero-test-access accuracy by **+4.86%** (`36.30% → 41.16%`) and unsupervised-aligned accuracy by **+1.60%** (`42.31% → 43.90%`), whereas adding just **40 personal labeled calibration trials/class** in Experiment 4 reached **47.67%** on future Sessions 6–7. Combining **7+ diverse source subjects** WITH **light personal calibration** is therefore the strongest practical path forward.

### Limitations
1. **Still Moderate Cohort Size (N = 8 total, max 7 training participants):** Cross-subject scaling curves in EEG BCI typically continue rising through 20–50+ subjects; with 8 participants, paired statistical tests have limited power (`df = 7`).
2. **Missing Day 7 on A8 & Slight Class Imbalance on A5 Day 1:** Handled natively without fabricating trials; Balanced Accuracy and Cohen's κ confirm conclusions are unaffected.
3. **Unverified 10-20 Channel Labels & Dead Channels:** `.npz` files lack explicit electrode names; `Ch 15` is flat on `A3/A5/A7` (and intermittently on `A8`), `Ch 22` is flat on all 8 participants, and `Ch 26–27` likely correspond to EOG channels in Zhou et al. (2021).
4. **Track 2 Requires an Unlabeled Test-Subject Buffer:** Track 2's higher accuracy uses an unlabeled covariance mean from the unseen subject's recordings (zero labels, zero training leakage), whereas Track 1 operates strictly single-trial from trial #1.

---
*Total runtime: 1970.6 seconds. Saved artifacts in `results/experiment5_8subject_scaling/`.*
