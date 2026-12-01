# Experiment 3: Cross-Subject EEG Motor Imagery Generalization (4-Class LOSO)

**Objective:** Evaluate whether a 4-class EEG motor imagery model trained on 3 subjects can generalize to a completely unseen 4th subject.
**Dataset:** `EEG_Motor_Imagery_Model/data/A1_A4.zip` (165 recordings, 6,600 trials, 500 Hz, streamed directly in memory without extraction)
**Classes (4-Class Chance = 25.0%):** `769` = Left Hand (`0`), `770` = Right Hand (`1`), `771` = Both Feet (`2`), `780` = Rest (`3`)

## 1. Leave-One-Subject-Out (LOSO) Protocol & Leakage Verification

- **4 Folds:** Fold 1 (`A2+A3+A4 → A1`), Fold 2 (`A1+A3+A4 → A2`), Fold 3 (`A1+A2+A4 → A3`), Fold 4 (`A1+A2+A3 → A4`).
- **Structural Zero-Leakage Guarantee:** `fit_loso_fold_models()` accepts ONLY the 3 training subjects — the held-out subject is never passed to channel screening, OvR-CSP, `SelectKBest`, `StandardScaler`, Riemannian training mean, or classifier fitting. Likewise, `predict_loso_heldout_subject()` receives ONLY unlabeled test covariances (never `y_test`).
- **Pre-Run Perturbation-Invariance Verification:** Prior to running on real EEG data, the evaluation suite passed a bit-for-bit invariance test confirming that corrupting the held-out subject's signals (`×1000`) and scrambling its labels produces identical training parameters across all 10 pipelines, and handles dead test channels (e.g., Ch 15 on A3) without NaN/Inf.
- **Zero-Calibration vs Unsupervised Alignment:**
  - *Zero-Calibration (`CSP_LDA`, `FBCSP_LDA`, `FBCSP_LogReg`, `Riemannian_TS_LDA`):* Classify single trials immediately without seeing any test-subject calibration buffer.
  - *Unsupervised Alignment (`SubjZ_FBCSP_LDA`, `EA_*`, `RA_Riemannian_TS_LDA`):* Use **zero class labels** from the held-out subject and never touch training parameters, but require an unlabeled batch of the test subject's recordings to compute its subject-specific covariance mean ($ar{R}_{	ext{test}}$ or $M_{	ext{test}}$) or feature statistics.

## 2. Cross-Subject EEG Channel Correspondence Audit

| Check | Status / Finding |
|-------|------------------|
| 10-20 electrode labels in `.npz` files | **Absent (Unverified)** — Channels are stored only as anonymous integer indices `0..28`. |
| Montage documentation in `A1_A4.zip` | **Absent (Unverified)** — No README, montage, or channel-map file exists in the archive. |
| Shared hardware signature (Ch 28 aux) | **Consistent across all 4 subjects** — Constant `1953.1 µV` on A1, A2, A3, A4. |
| Per-subject bad channels detected | A1: `[22, 27, 28]`, A2: `[22, 28]`, A3: `[15, 22, 27, 28]`, A4: `[22, 28]` (`Ch 22` is flat on ALL 4 subjects; `Ch 15` is flat ONLY on A3). |
| Spatial covariance structure similarity (25 common healthy ch) | Mean pairwise Pearson $r$ of inter-channel correlation matrices = **`0.9307`** (A1_vs_A2: 0.913, A1_vs_A3: 0.975, A1_vs_A4: 0.949, A2_vs_A3: 0.886, A2_vs_A4: 0.940, A3_vs_A4: 0.921). |

> **Important Caveat:** While identical hardware indices (`Ch 28` aux, `Ch 22` dead, `Ch 27` drift) and positive inter-channel correlation structure (mean $r = 0.931$) strongly suggest the same Mitsar amplifier/cap connector ordering across subjects, **exact 10-20 anatomical correspondence cannot be formally proven without dataset documentation**. Furthermore, in **Fold 3 (Train A1+A2+A4 → Test A3)**, `Ch 15` is healthy in training but dead on held-out A3, introducing an unavoidable real-world hardware mismatch.

## 3. Cross-Subject Performance Across All 10 Pipelines (Chance = 25.0%)

| Pipeline | Mode | Test A1 | Test A2 | Test A3 | Test A4 | Mean ± SD (N=4) | Mean BalAcc | Mean Macro F1 | Mean κ |
|----------|------|---------|---------|---------|---------|-----------------|-------------|---------------|--------|
| `CSP_LDA` | Zero-Calibration | 27.94% | 40.30% | 48.29% | 27.62% | **36.04% ± 10.08%** | 36.04% | 29.20% | 0.147 |
| `FBCSP_LDA` | Zero-Calibration | 30.00% | 39.29% | 44.33% | 28.69% | **35.58% ± 7.50%** | 35.58% | 30.78% | 0.141 |
| `FBCSP_LogReg` | Zero-Calibration | 30.81% | 40.18% | 43.96% | 28.10% | **35.76% ± 7.53%** | 35.76% | 31.16% | 0.143 |
| `Riemannian_TS_LDA` | Zero-Calibration | 28.94% | 42.44% | 45.73% | 28.10% | **36.30% ± 9.10%** | 36.30% | 31.05% | 0.151 |
| `SubjZ_FBCSP_LDA` | Unsupervised Alignment | 32.56% | 47.26% | 61.04% | 28.04% | **42.22% ± 14.99%** | 42.22% | 41.62% | 0.230 |
| `EA_CSP_LDA` | Unsupervised Alignment | 32.88% | 47.74% | 55.43% | 28.57% | **41.15% ± 12.57%** | 41.15% | 39.76% | 0.215 |
| `EA_FBCSP_LDA` | Unsupervised Alignment | 33.94% | 48.93% | 54.45% | 27.32% | **41.16% ± 12.66%** | 41.16% | 40.01% | 0.215 |
| `EA_FBCSP_LogReg` | Unsupervised Alignment | 34.19% | 48.04% | 55.30% | 27.32% | **41.21% ± 12.75%** | 41.21% | 40.19% | 0.216 |
| `EA_FBCSP_SVM` | Unsupervised Alignment | 34.75% | 48.21% | 55.91% | 26.19% | **41.27% ± 13.32%** | 41.27% | 40.22% | 0.217 |
| `RA_Riemannian_TS_LDA` | Unsupervised Alignment | 33.38% | 49.23% | 58.11% | 28.51% | **42.31% ± 13.76%** | 42.31% | 41.86% | 0.231 |

## 4. Comparison: Experiment 3 (Cross-Subject) vs Experiment 2 (Within-Subject)

| Subject | Exp 2: Within-Subject 5-Fold CV (`FBCSP_LDA`) | Exp 2: Within-Subject LOSO Session (`FBCSP_LDA`) | Exp 2: Cross-Session S6–7 (`FBCSP_LDA`) | Exp 3: Cross-Subject Unaligned (`Riemannian_TS_LDA`) | Exp 3: Cross-Subject Aligned (`RA_Riemannian_TS_LDA`) | Generalization Gap (Exp 2 CS − Exp 3 Best) |
|---------|-----------------------------------------------|--------------------------------------------------|-----------------------------------------|-----------------------------------------------------------|-------------------------------------------------------|--------------------------------------------|
| **A1** | 39.31% | 37.19% | 32.29% | 28.94% | **33.38%** | -1.08% |
| **A2** | 57.86% | 55.89% | 55.21% | 42.44% | **49.23%** | +5.98% |
| **A3** | 78.48% | 67.26% | 77.08% | 45.73% | **58.11%** | +18.97% |
| **A4** | 45.65% | 41.43% | 39.17% | 28.10% | **28.51%** | +10.65% |
| **Mean (N=4)** | **55.33%** | **50.44%** | **50.94%** | **36.30%** | **42.31%** | **+8.63%** |

## 5. Per-Fold Detailed Metrics & Confusion Matrices (Best Overall: `RA_Riemannian_TS_LDA`)

### Fold 1: Train `A2+A3+A4` (5000 trials) → Test `A1` (1600 trials)
- **Training-Derived Channels Used:** `25/28` (Excluded from training subjects: `[15, 22, 27, 28]`)
- **Best Overall (`RA_Riemannian_TS_LDA`):** Acc = `33.38%`, BalAcc = `33.38%`, Macro P/R/F1 = `33.5% / 33.4% / 33.4%`, κ = `0.112`
- **Best Unaligned (`Riemannian_TS_LDA`):** Acc = `28.94%`, Macro F1 = `20.4%`, κ = `0.052`
- **4×4 Confusion Matrix (`RA_Riemannian_TS_LDA`):** `[[121, 104, 101, 74], [76, 136, 113, 75], [72, 100, 129, 99], [81, 76, 95, 148]]`
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Left Hand | 34.6% | 30.2% | 32.3% | 400 |
| Right Hand | 32.7% | 34.0% | 33.3% | 400 |
| Both Feet | 29.5% | 32.2% | 30.8% | 400 |
| Rest | 37.4% | 37.0% | 37.2% | 400 |

### Fold 2: Train `A1+A3+A4` (4920 trials) → Test `A2` (1680 trials)
- **Training-Derived Channels Used:** `25/28` (Excluded from training subjects: `[15, 22, 27, 28]`)
- **Best Overall (`RA_Riemannian_TS_LDA`):** Acc = `49.23%`, BalAcc = `49.23%`, Macro P/R/F1 = `48.5% / 49.2% / 47.8%`, κ = `0.323`
- **Best Unaligned (`Riemannian_TS_LDA`):** Acc = `42.44%`, Macro F1 = `37.9%`, κ = `0.233`
- **4×4 Confusion Matrix (`RA_Riemannian_TS_LDA`):** `[[332, 43, 29, 16], [192, 190, 18, 20], [41, 94, 170, 115], [60, 64, 161, 135]]`
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Left Hand | 53.1% | 79.0% | 63.5% | 420 |
| Right Hand | 48.6% | 45.2% | 46.9% | 420 |
| Both Feet | 45.0% | 40.5% | 42.6% | 420 |
| Rest | 47.2% | 32.1% | 38.2% | 420 |

### Fold 3: Train `A1+A2+A4` (4960 trials) → Test `A3` (1640 trials)
- **Training-Derived Channels Used:** `26/28` (Excluded from training subjects: `[22, 27, 28]`)
- **Best Overall (`RA_Riemannian_TS_LDA`):** Acc = `58.11%`, BalAcc = `58.11%`, Macro P/R/F1 = `57.6% / 58.1% / 57.8%`, κ = `0.441`
- **Best Unaligned (`Riemannian_TS_LDA`):** Acc = `45.73%`, Macro F1 = `42.5%`, κ = `0.276`
- **4×4 Confusion Matrix (`RA_Riemannian_TS_LDA`):** `[[283, 84, 9, 34], [54, 256, 52, 48], [76, 59, 166, 109], [22, 16, 124, 248]]`
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Left Hand | 65.1% | 69.0% | 67.0% | 410 |
| Right Hand | 61.7% | 62.4% | 62.1% | 410 |
| Both Feet | 47.3% | 40.5% | 43.6% | 410 |
| Rest | 56.5% | 60.5% | 58.4% | 410 |

### Fold 4: Train `A1+A2+A3` (4920 trials) → Test `A4` (1680 trials)
- **Training-Derived Channels Used:** `25/28` (Excluded from training subjects: `[15, 22, 27, 28]`)
- **Best Overall (`RA_Riemannian_TS_LDA`):** Acc = `28.51%`, BalAcc = `28.51%`, Macro P/R/F1 = `28.8% / 28.5% / 28.5%`, κ = `0.047`
- **Best Unaligned (`Riemannian_TS_LDA`):** Acc = `28.10%`, Macro F1 = `23.3%`, κ = `0.041`
- **4×4 Confusion Matrix (`RA_Riemannian_TS_LDA`):** `[[126, 91, 128, 75], [97, 117, 134, 72], [110, 84, 133, 93], [108, 90, 119, 103]]`
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Left Hand | 28.6% | 30.0% | 29.3% | 420 |
| Right Hand | 30.6% | 27.9% | 29.2% | 420 |
| Both Feet | 25.9% | 31.7% | 28.5% | 420 |
| Rest | 30.0% | 24.5% | 27.0% | 420 |

## 6. Feasibility Assessment, Failed Approaches & Limitations

### What Worked vs What Failed
- **Best Approach:** `RA_Riemannian_TS_LDA` (Unsupervised Alignment) achieved **42.31% ± 13.76%** (mean κ = **0.231**), compared to the 25.0% 4-class chance level.
- **Impact of Unsupervised Subject Alignment:** Comparing best aligned (`RA_Riemannian_TS_LDA`: **42.31%**) vs best unaligned (`Riemannian_TS_LDA`: **36.30%**) changed mean accuracy by **+6.00 percentage points**.
- **Weakest / Failed Approaches:** `FBCSP_LDA` scored only **35.58%** (κ = 0.141), demonstrating that raw unaligned covariance distributions and/or non-aligned spatial filters suffer severe covariate shift across individuals.

### Is Cross-Subject 4-Class EEG Classification Feasible on This Dataset?
**Marginally above chance — NOT practically feasible for reliable 4-class zero-training BCI with only 3 training subjects.** Even the strongest method (`RA_Riemannian_TS_LDA` at **42.31%**, κ=0.231) shows only modest transfer above 25% chance and drops steeply relative to Experiment 2's within-subject cross-session accuracy (50.94%).

### Root Causes & Limitations
1. **Only 3 Training Subjects per Fold (N_train = 3):** Cross-subject BCI generalization typically requires 20–100+ training subjects to marginalize out individual head geometry, cortical folding, and cap-shift variability. Moreover, two of the four subjects (A1 and A4) already exhibit low within-subject discriminability (Experiment 2), meaning folds testing A2 or A3 are trained predominantly on weak-signal subjects.
2. **Unverified Electrode Montage:** Without 10-20 channel labels in `.npz`, anatomical alignment of motor electrodes (C3/Cz/C4) across subjects cannot be verified, nor can spatial interpolation repair dead channels (such as `Ch 15` on A3 in Fold 3).
3. **High Inter-Subject Physiological Non-Stationarity:** Individual alpha/mu peak frequencies, Beta rebound bands, and spatial patterns shift markedly across subjects.
4. **Unsupervised Alignment Requires a Test Recording Buffer:** Euclidean Alignment and Riemannian Recentering use zero labels, but assume access to an unlabeled batch of trials from the new user rather than strict single-trial cold start.

---
*Total runtime: 667.0 seconds. Saved LOSO models in `results/experiment3_cross_subject/models/`.*
