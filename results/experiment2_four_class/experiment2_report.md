# Experiment 2: Four-Class EEG Motor Imagery Classification

**Dataset:** `EEG_Motor_Imagery_Model/data/A1_A4.zip` (streamed directly in memory — zero extraction)
**Subjects:** A1, A2, A3, A4 (165 recordings total, **6,600** 4-class trials)
**Classes (4-Class Chance = 25.0%):** `769` = Left Hand (`0`), `770` = Right Hand (`1`), `771` = Both Feet (`2`), `780` = Rest (`3`)

## 1. Pre-Training Audit of Experiment 1 Validation Code

Before implementing Experiment 2, `code/experiment1_left_vs_right.py` was audited line-by-line (without modifying Experiment 1):

| Validation Check | Status | Audit Finding |
|------------------|--------|---------------|
| **Session-Level CV (LOSO)** | **PASS — Zero Leakage** | `LeaveOneGroupOut` grouped strictly by `session_ids` (recording date). All runs/trials from the held-out session remained exclusively in the test fold; per-run `filtfilt` never crosses session boundaries; bad-channel detection, CSP, scaler, and classifier were fit strictly on `tr_idx`. |
| **Chronological Cross-Session** | **PASS — Zero Leakage** | `discover_subject_sessions()` sorted `A*_YYYYMMDD` folders chronologically and split strictly `Sessions 1–5` (train) vs `Sessions 6–7` (test). All channel selection, CSP, scaling, and classifiers fit strictly on Sessions 1–5. |
| **Trial-Level 5-Fold Stratified CV** | **PASS (Model Fit) / Methodological Caveat** | Bad-channel selection, CSP, scaler, and classifier were fit strictly inside each fold (`tr_idx`). Inherent to trial-level `StratifiedKFold(shuffle=True)`, trials from the same recording/session appear in both train and test folds (and per-run `filtfilt` spans the continuous run, though consecutive epochs are ~5 s apart vs ~0.4 s filter settling). Thus 5-fold CV is an optimistic within-session bound compared to LOSO (e.g., A3: 90.61% CV vs 83.17% LOSO). |
| **Minor Reporting Discrepancy Noted** | **Documented (Fixed in Exp 2)** | Because sessions have 5 or 6 runs (100 vs 120 trials), Experiment 1's report table printed *pooled* LOSO accuracy (`83.17%` for A3) while its bar chart plotted *unweighted mean session* accuracy (`82.9%`). In Experiment 2, all tables and charts consistently report pooled accuracy, with unweighted fold/session mean ± SD explicitly listed alongside in CSV/JSON. |

## 2. Experiment 2 Methods & Leakage Prevention

- **Direct ZIP Streaming:** All 165 `.npz` files loaded in a single pass via `zipfile` + `io.BytesIO`.
- **Frequency Bands:** Zero-phase 4th-order Butterworth bandpass applied independently per continuous recording:
  - **Broadband SMR (`8–30 Hz`)** for OvR-CSP classifiers and Riemannian Tangent Space.
  - **6-Band Filter Bank (`4–8`, `8–12`, `12–16`, `16–20`, `20–26`, `26–32 Hz`)** for FBCSP, capturing Theta/Alpha idling (Rest), Mu ERD (Left/Right Hand), and Low/Mid/High Beta ERD/ERS rebound (Both Feet & Hands).
- **Epoch Window:** `[0.5 s, 3.5 s]` post-cue (`1500` samples @ `500 Hz`).
- **Exact Per-Trial Covariances:** Mean-centered sample covariance $S_i = (X_i X_i^T) / T$ computed solely from each individual trial (zero cross-trial dependence).
- **Leakage-Free Channel Screening:** Auxiliary Ch `28` (constant `1953.1 µV`) always excluded; flat/dead or persistently noisy EEG channels detected strictly on training trials inside each fold/split.
- **Pipelines Compared (All Fit Strictly on Training Splits):**
  - `CSP_LDA`: OvR-CSP (8–30 Hz) + LDA (Shrinkage)
  - `CSP_Ridge`: OvR-CSP (8–30 Hz) + Ridge (L2)
  - `CSP_LogReg`: OvR-CSP (8–30 Hz) + Logistic Regression
  - `CSP_SVM`: OvR-CSP (8–30 Hz) + Linear SVM
  - `FBCSP_LDA`: FBCSP (6 Bands 4–32 Hz, Top-32) + LDA (Shrinkage)
  - `FBCSP_LogReg`: FBCSP (6 Bands 4–32 Hz, Top-32) + Logistic Regression
  - `Riemannian_TS_LDA`: Riemannian Tangent Space (8–30 Hz SPD) + LDA (Shrinkage)
- **Feature Selection (FBCSP):** `SelectKBest(f_classif, k=32)` out of 96 band×OvR-CSP features, fit strictly inside each training fold.
- **Validation Protocols:** (1) Stratified 5-Fold CV, (2) Session-Grouped Leave-One-Session-Out (LOSO, 7 folds with runtime assertion verifying zero session overlap), (3) Chronological Cross-Session (train Sessions 1–5 → test Sessions 6–7, with runtime assertion verifying strict chronological ordering).

## 3. Subject Data & Channel Quality Summary

| Subject | Sessions | Runs | Total Trials (L / R / Feet / Rest) | Usable EEG Ch | Excluded Channels | Slow-Drift Ch Cleaned by Bandpass |
|---------|----------|------|------------------------------------|---------------|-------------------|-----------------------------------|
| **A1** | 7 | 40 | **1600** (400/400/400/400) | 26 / 28 | `22, 27, 28` | `None` |
| **A2** | 7 | 42 | **1680** (420/420/420/420) | 27 / 28 | `22, 28` | `27` |
| **A3** | 7 | 41 | **1640** (410/410/410/410) | 25 / 28 | `15, 22, 27, 28` | `None` |
| **A4** | 7 | 42 | **1680** (420/420/420/420) | 27 / 28 | `22, 28` | `27` |

## 4. Classifier & Subject Performance Comparison (4-Class Chance = 25.0%)

### 4.1 Stratified 5-Fold Cross-Validation — Pooled Accuracy (%)
| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) | Mean Macro F1 | Mean κ |
|----------|----|----|----|----|-----------------|---------------|--------|
| `CSP_LDA` | 33.38% | 56.07% | 74.33% | 31.19% | **48.74% ± 20.43%** | 48.66% | 0.317 |
| `CSP_Ridge` | 33.00% | 55.83% | 72.68% | 32.14% | **48.41% ± 19.55%** | 48.10% | 0.312 |
| `CSP_LogReg` | 33.69% | 57.14% | 74.88% | 32.38% | **49.52% ± 20.38%** | 49.42% | 0.327 |
| `CSP_SVM` | 34.00% | 56.61% | 74.94% | 32.62% | **49.54% ± 20.19%** | 49.34% | 0.327 |
| `FBCSP_LDA` | 39.31% | 57.86% | 78.48% | 45.65% | **55.33% ± 17.25%** | 55.23% | 0.404 |
| `FBCSP_LogReg` | 39.81% | 57.80% | 78.17% | 45.54% | **55.33% ± 16.98%** | 55.22% | 0.404 |
| `Riemannian_TS_LDA` | 33.25% | 58.63% | 78.11% | 35.12% | **51.28% ± 21.29%** | 51.28% | 0.350 |

### 4.2 Session-Grouped Leave-One-Session-Out (LOSO) CV — Pooled Accuracy (%)
| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) | Mean Macro F1 | Mean κ |
|----------|----|----|----|----|-----------------|---------------|--------|
| `CSP_LDA` | 34.56% | 51.85% | 67.32% | 32.68% | **46.60% ± 16.28%** | 46.15% | 0.288 |
| `CSP_Ridge` | 34.19% | 52.38% | 65.00% | 32.56% | **46.03% ± 15.51%** | 45.35% | 0.280 |
| `CSP_LogReg` | 33.56% | 52.44% | 65.98% | 32.68% | **46.16% ± 16.05%** | 45.73% | 0.282 |
| `CSP_SVM` | 34.00% | 52.20% | 67.38% | 33.33% | **46.73% ± 16.31%** | 46.28% | 0.290 |
| `FBCSP_LDA` | 37.19% | 55.89% | 67.26% | 41.43% | **50.44% ± 13.78%** | 50.35% | 0.339 |
| `FBCSP_LogReg` | 37.62% | 55.24% | 64.76% | 41.19% | **49.70% ± 12.59%** | 49.64% | 0.329 |
| `Riemannian_TS_LDA` | 31.19% | 48.45% | 60.43% | 32.74% | **43.20% ± 13.88%** | 42.54% | 0.243 |

### 4.3 Chronological Cross-Session (Train Sessions 1–5 → Test Sessions 6–7) — Accuracy (%)
| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) | Mean Macro F1 | Mean κ |
|----------|----|----|----|----|-----------------|---------------|--------|
| `CSP_LDA` | 28.33% | 52.71% | 74.79% | 32.08% | **46.98% ± 21.42%** | 42.76% | 0.293 |
| `CSP_Ridge` | 27.71% | 53.12% | 69.79% | 28.75% | **44.84% ± 20.36%** | 39.51% | 0.265 |
| `CSP_LogReg` | 29.58% | 54.17% | 74.17% | 30.00% | **46.98% ± 21.46%** | 42.91% | 0.293 |
| `CSP_SVM` | 29.79% | 54.37% | 75.62% | 32.92% | **48.18% ± 21.31%** | 44.55% | 0.309 |
| `FBCSP_LDA` | 32.29% | 55.21% | 77.08% | 39.17% | **50.94% ± 19.90%** | 49.41% | 0.346 |
| `FBCSP_LogReg` | 33.54% | 54.79% | 76.25% | 41.67% | **51.56% ± 18.64%** | 50.33% | 0.354 |
| `Riemannian_TS_LDA` | 28.96% | 49.79% | 62.08% | 26.88% | **41.93% ± 16.96%** | 36.77% | 0.226 |

## 5. Detailed Per-Subject & Per-Class Metrics

### Subject A1 (Best 5-Fold: `FBCSP_LogReg` | Best Cross-Session: `FBCSP_LogReg`)

| Pipeline | 5-Fold CV Acc / Macro F1 / κ | LOSO Acc / Macro F1 / κ | Cross-Session Acc / Macro F1 / κ |
|----------|------------------------------|-------------------------|----------------------------------|
| `CSP_LDA` | 33.38% / 33.3% / 0.112 | 34.56% / 33.8% / 0.127 | 28.33% / 18.8% / 0.044 |
| `FBCSP_LDA` | 39.31% / 39.2% / 0.191 | 37.19% / 37.1% / 0.162 | 32.29% / 28.6% / 0.097 |
| `Riemannian_TS_LDA` | 33.25% / 33.2% / 0.110 | 31.19% / 29.5% / 0.083 | 28.96% / 20.2% / 0.053 |

**Per-Class Breakdown for `FBCSP_LogReg` (5-Fold CV vs Cross-Session):**
| Class | 5-Fold P / R / F1 | Cross-Session P / R / F1 |
|-------|-------------------|--------------------------|
| Left Hand | 43.8% / 47.0% / 45.4% | 46.9% / 19.2% / 27.2% |
| Right Hand | 37.1% / 35.0% / 36.0% | 41.7% / 25.0% / 31.2% |
| Both Feet | 32.9% / 31.5% / 32.2% | 31.0% / 25.8% / 28.2% |
| Rest | 44.5% / 45.8% / 45.1% | 29.7% / 64.2% / 40.6% |
- Cross-Session Confusion Matrix (`FBCSP_LogReg`): `[[23, 11, 26, 60], [9, 30, 21, 60], [8, 19, 31, 62], [9, 12, 22, 77]]`

### Subject A2 (Best 5-Fold: `Riemannian_TS_LDA` | Best Cross-Session: `FBCSP_LDA`)

| Pipeline | 5-Fold CV Acc / Macro F1 / κ | LOSO Acc / Macro F1 / κ | Cross-Session Acc / Macro F1 / κ |
|----------|------------------------------|-------------------------|----------------------------------|
| `CSP_LDA` | 56.07% / 55.7% / 0.414 | 51.85% / 51.5% / 0.358 | 52.71% / 52.5% / 0.369 |
| `FBCSP_LDA` | 57.86% / 57.6% / 0.438 | 55.89% / 55.8% / 0.412 | 55.21% / 55.0% / 0.403 |
| `Riemannian_TS_LDA` | 58.63% / 58.6% / 0.448 | 48.45% / 48.2% / 0.313 | 49.79% / 43.6% / 0.331 |

**Per-Class Breakdown for `FBCSP_LDA` (5-Fold CV vs Cross-Session):**
| Class | 5-Fold P / R / F1 | Cross-Session P / R / F1 |
|-------|-------------------|--------------------------|
| Left Hand | 60.1% / 71.0% / 65.1% | 74.3% / 43.3% / 54.7% |
| Right Hand | 54.4% / 57.6% / 56.0% | 51.2% / 69.2% / 58.9% |
| Both Feet | 58.6% / 49.5% / 53.7% | 50.9% / 48.3% / 49.6% |
| Rest | 58.3% / 53.3% / 55.7% | 53.7% / 60.0% / 56.7% |
- Cross-Session Confusion Matrix (`FBCSP_LDA`): `[[52, 60, 4, 4], [12, 83, 17, 8], [2, 10, 58, 50], [4, 9, 35, 72]]`

### Subject A3 (Best 5-Fold: `FBCSP_LDA` | Best Cross-Session: `FBCSP_LDA`)

| Pipeline | 5-Fold CV Acc / Macro F1 / κ | LOSO Acc / Macro F1 / κ | Cross-Session Acc / Macro F1 / κ |
|----------|------------------------------|-------------------------|----------------------------------|
| `CSP_LDA` | 74.33% / 74.6% / 0.658 | 67.32% / 66.9% / 0.564 | 74.79% / 72.8% / 0.664 |
| `FBCSP_LDA` | 78.48% / 78.5% / 0.713 | 67.26% / 67.3% / 0.563 | 77.08% / 75.9% / 0.694 |
| `Riemannian_TS_LDA` | 78.11% / 78.2% / 0.708 | 60.43% / 59.9% / 0.472 | 62.08% / 58.9% / 0.494 |

**Per-Class Breakdown for `FBCSP_LDA` (5-Fold CV vs Cross-Session):**
| Class | 5-Fold P / R / F1 | Cross-Session P / R / F1 |
|-------|-------------------|--------------------------|
| Left Hand | 85.4% / 84.4% / 84.9% | 91.2% / 69.2% / 78.7% |
| Right Hand | 83.2% / 81.0% / 82.1% | 68.2% / 96.7% / 80.0% |
| Both Feet | 70.0% / 69.3% / 69.6% | 91.9% / 47.5% / 62.6% |
| Rest | 75.6% / 79.3% / 77.4% | 72.6% / 95.0% / 82.3% |
- Cross-Session Confusion Matrix (`FBCSP_LDA`): `[[83, 36, 0, 1], [1, 116, 1, 2], [7, 16, 57, 40], [0, 2, 4, 114]]`

### Subject A4 (Best 5-Fold: `FBCSP_LDA` | Best Cross-Session: `FBCSP_LogReg`)

| Pipeline | 5-Fold CV Acc / Macro F1 / κ | LOSO Acc / Macro F1 / κ | Cross-Session Acc / Macro F1 / κ |
|----------|------------------------------|-------------------------|----------------------------------|
| `CSP_LDA` | 31.19% / 31.1% / 0.083 | 32.68% / 32.4% / 0.102 | 32.08% / 27.0% / 0.094 |
| `FBCSP_LDA` | 45.65% / 45.6% / 0.275 | 41.43% / 41.2% / 0.219 | 39.17% / 38.2% / 0.189 |
| `Riemannian_TS_LDA` | 35.12% / 35.1% / 0.135 | 32.74% / 32.6% / 0.103 | 26.88% / 24.5% / 0.025 |

**Per-Class Breakdown for `FBCSP_LogReg` (5-Fold CV vs Cross-Session):**
| Class | 5-Fold P / R / F1 | Cross-Session P / R / F1 |
|-------|-------------------|--------------------------|
| Left Hand | 45.3% / 41.4% / 43.3% | 48.1% / 30.8% / 37.6% |
| Right Hand | 43.7% / 46.7% / 45.1% | 40.9% / 45.0% / 42.9% |
| Both Feet | 43.2% / 41.9% / 42.6% | 41.7% / 25.0% / 31.2% |
| Rest | 49.8% / 52.1% / 50.9% | 39.7% / 65.8% / 49.5% |
- Cross-Session Confusion Matrix (`FBCSP_LogReg`): `[[37, 38, 12, 33], [15, 54, 16, 35], [12, 26, 30, 52], [13, 14, 14, 79]]`

## 6. Best Subject & Best Pipeline Summary

- **Best Pipeline (5-Fold CV):** `FBCSP_LogReg` — **55.33% ± 16.98%** across A1–A4 (κ = 0.404).
- **Best Pipeline (LOSO Session-Grouped CV):** `FBCSP_LDA` — **50.44% ± 13.78%** (κ = 0.339).
- **Best Pipeline (Chronological Cross-Session):** `FBCSP_LogReg` — **51.56% ± 18.64%** (κ = 0.354).
- **Best-Performing Subject:** **A3** achieved the highest 4-class accuracy across all validation schemes (`FBCSP_LogReg`: **78.17%** 5-Fold CV, **64.76%** LOSO, **76.25%** Cross-Session).

## 7. Documented Assumptions & Limitations

### Verified Metadata vs Assumptions
- **Verified:** `SampleRate == 500 Hz`, `29` channels (`0..27` EEG + `28` constant `1953.1 µV` aux), GDF event codes `769/770/771/780` with exactly 40 balanced MI trials per run (10 per class, 6,600 total).
- **Assumed from Archive Hierarchy:** Subject IDs (`A1`–`A4`) and session dates (`YYYYMMDD`) are inferred from ZIP folder paths because `.npz` files do not embed subject-ID strings.
- **Unverified Electrode Montage:** 10-20 channel label strings (e.g., C3, Cz, C4) are not stored inside `.npz` files; channels are processed anonymously by index `0..27`.

### Limitations
1. **Non-Stationary Cross-Session Covariance Shift:** Dropping from 5-Fold CV to LOSO reflects genuine day-to-day cap placement, impedance, and brain-state drift; unsupervised session alignment (e.g., Euclidean/Riemannian Alignment) was not applied.
2. **No Explicit EOG/EMG Artifact Rejection:** Ocular blinks and jaw/neck EMG artifacts were not removed via ICA or trial rejection beyond bandpass filtering and bad-channel exclusion.
3. **Fixed Epoch Window (`[0.5 s, 3.5 s]`):** Optimal post-cue latency may differ between Hand, Both Feet, and Rest classes and across subjects.
4. **Small Cohort (`N = 4`):** High inter-subject variance produces wide cross-subject standard deviations.

---
*Total runtime: 1505.1 seconds. Saved models in `results/experiment2_four_class/models/`.*
