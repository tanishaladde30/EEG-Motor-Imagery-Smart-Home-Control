# Experiment 1: Left-Hand vs Right-Hand Motor Imagery Classification

**Dataset:** `EEG_Motor_Imagery_Model/data/A1_A4.zip` (read directly in memory — zero archive extraction)
**Subjects:** A1, A2, A3, A4 (165 recordings total, 3,300 Left/Right MI trials extracted from 6,600 4-class trials)
**Task:** Binary classification — Left Hand (`769`, label `0`) vs Right Hand (`770`, label `1`)

## 1. Methods & Leakage Prevention

- **Direct ZIP Streaming:** All 165 `.npz` recordings were loaded sequentially in memory via Python's `zipfile` + `io.BytesIO`, avoiding disk extraction (~9.1 GB uncompressed).
- **Event-Based Epoching:** Verified GDF triggers `769` (Left Hand) and `770` (Right Hand). Epochs extracted over **[0.5 s, 3.5 s] post-cue** (`1500` samples at `500 Hz`), matching the sustained motor imagery window validated in the prior pipeline.
- **Bandpass Filtering:** Zero-phase 4th-order Butterworth bandpass filter applied independently per continuous recording before epoching (zero cross-trial or cross-session filter leakage) in **Mu (8–14 Hz)** and **Beta (14–30 Hz)** bands.
- **Auxiliary & Bad Channel Exclusion (Zero Leakage):** Channel `28` (constant ~1953.1 µV sync line) is always excluded. Unusable EEG channels (flatline: median trial raw std `< 1.0 µV` or Mu std `< 0.3 µV` or `>25%` flat trials; extreme persistent noise: median raw std `> 100 µV`, Mu std `> 25 µV`, or Beta std `> 40 µV`) are detected **strictly on the training split** inside every fold and cross-session split. Channels exhibiting only slow DC baseline wander (`< 1 Hz`) that is cleanly removed by bandpass filtering are retained.
- **Pipelines Compared:**
  - `CSP_LDA`: CSP (Mu 8-14 Hz) + LDA (Shrinkage)
  - `CSP_Ridge`: CSP (Mu 8-14 Hz) + Ridge (L2)
  - `CSP_LogReg`: CSP (Mu 8-14 Hz) + Logistic Regression
  - `CSP_SVM`: CSP (Mu 8-14 Hz) + Linear SVM
  - `FBCSP_LDA`: FBCSP (Mu+Beta 8-30 Hz) + LDA (Shrinkage)
- **CSP Configuration:** `n_components=4`, `reg='ledoit_wolf'`, `log=True`, `norm_trace=False` (for FBCSP: 4 Mu + 4 Beta = 8 log-variance features). All spatial filters, scalers, and classifiers are fit strictly on training data.
- **Validation Protocols:**
  1. **5-Fold Stratified Cross-Validation:** Within-subject stratified splits (`shuffle=True, random_state=42`).
  2. **Session-Grouped Leave-One-Session-Out (LOSO) CV:** 7-fold `LeaveOneGroupOut` grouped by recording date/session so all trials belonging to the same recording/session remain strictly together.
  3. **Chronological Cross-Session Testing:** Train on earlier recording days (**Sessions 1–5**), test on unseen later recording days (**Sessions 6–7**).

## 2. Verified Metadata & Documented Assumptions

| Item | Verification Status | Details |
|------|---------------------|---------|
| Sampling rate | **Verified** | `SampleRate == 500 Hz` across all 165 recordings |
| Channel count | **Verified** | `29` columns per recording (`0..27` EEG + `28` constant auxiliary channel ~1953.1 µV) |
| Event trigger codes | **Verified (GDF standard)** | `769` = Left Hand, `770` = Right Hand, `771` = Both Feet, `780` = Rest, `786` = Fixation (-1 s), `800` = Trial End (+5 s) |
| Subject & session IDs | **Assumed from archive hierarchy** | Inferred from ZIP folder structure (`A1/A1_YYYYMMDD/...`) because `.npz` files do not contain an internal subject-ID string |
| Channel names (10-20 labels) | **Not stored in `.npz` (Documented Assumption)** | Explicit electrode labels (e.g., C3, Cz, C4) are absent from `.npz` metadata; channels are treated as anonymous EEG indices `0..27` without assuming specific scalp locations |

## 3. Per-Subject Data & Channel Quality Summary

| Subject | Sessions | Runs | Left / Right Trials | Usable EEG Ch | Excluded Channels (Full-Data Audit) | Slow-Drift Ch Cleaned by Bandpass |
|---------|----------|------|---------------------|---------------|-------------------------------------|-----------------------------------|
| **A1** | 7 | 40 | 400 / 400 (800) | 27 / 28 | `22, 28` | `27` |
| **A2** | 7 | 42 | 420 / 420 (840) | 27 / 28 | `22, 28` | `27` |
| **A3** | 7 | 41 | 410 / 410 (820) | 25 / 28 | `15, 22, 27, 28` | `None` |
| **A4** | 7 | 42 | 420 / 420 (840) | 27 / 28 | `22, 28` | `27` |

## 4. Primary Pipeline Results: CSP (Mu 8–14 Hz) + LDA (Shrinkage)

| Subject | 5-Fold Stratified CV (Acc ± Fold SD) | Precision / Recall / F1 (5-Fold) | LOSO Session-Grouped CV (Acc ± Sess SD) | Chronological Cross-Session (S1–5 → S6–7) | Cross-Session P / R / F1 |
|---------|--------------------------------------|----------------------------------|-----------------------------------------|-------------------------------------------|--------------------------|
| **A1** | **55.25%** ± 5.41% | 55.3% / 55.2% / 55.2% | **55.38%** ± 5.34% | **53.75%** (240 test trials) | 56.9% / 53.8% / 47.8% |
| **A2** | **71.90%** ± 4.36% | 72.0% / 71.9% / 71.9% | **70.71%** ± 12.92% | **75.83%** (240 test trials) | 75.8% / 75.8% / 75.8% |
| **A3** | **90.61%** ± 2.61% | 90.7% / 90.6% / 90.6% | **83.17%** ± 13.00% | **93.75%** (240 test trials) | 93.8% / 93.8% / 93.7% |
| **A4** | **50.71%** ± 4.24% | 50.7% / 50.7% / 50.6% | **48.81%** ± 1.92% | **49.58%** (240 test trials) | 47.1% / 49.6% / 35.9% |
| **Mean ± SD (N=4)** | **67.12% ± 18.12%** | 67.1% / 67.1% / 67.1% | **64.52% ± 15.46%** | **68.23% ± 20.55%** | 68.4% / 68.2% / 63.3% |

*(Cross-subject SD reported as sample standard deviation `ddof=1`; population SD `ddof=0` is also recorded in `experiment1_metrics.json`.)*

## 5. Classifier & Feature Comparison Across Subjects

### 5-Fold Stratified CV Accuracy (%)
| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) |
|----------|----|----|----|----|-----------------|
| `CSP_LDA` | 55.25% | 71.90% | 90.61% | 50.71% | **67.12% ± 18.12%** |
| `CSP_Ridge` | 55.00% | 71.79% | 90.73% | 50.60% | **67.03% ± 18.25%** |
| `CSP_LogReg` | 54.87% | 72.38% | 90.98% | 50.60% | **67.21% ± 18.44%** |
| `CSP_SVM` | 54.75% | 72.14% | 90.49% | 50.36% | **66.93% ± 18.30%** |
| `FBCSP_LDA` | 55.25% | 71.19% | 90.85% | 50.71% | **67.00% ± 18.16%** |

### Session-Grouped LOSO CV Accuracy (%)
| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) |
|----------|----|----|----|----|-----------------|
| `CSP_LDA` | 55.38% | 70.71% | 83.17% | 48.81% | **64.52% ± 15.46%** |
| `CSP_Ridge` | 56.75% | 70.48% | 83.05% | 49.52% | **64.95% ± 14.87%** |
| `CSP_LogReg` | 56.50% | 70.95% | 82.56% | 48.93% | **64.74% ± 14.99%** |
| `CSP_SVM` | 55.88% | 71.43% | 82.07% | 49.17% | **64.64% ± 14.90%** |
| `FBCSP_LDA` | 55.88% | 68.93% | 81.71% | 52.02% | **64.63% ± 13.49%** |

### Chronological Cross-Session Accuracy (Train Sessions 1–5 → Test Sessions 6–7)
| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) |
|----------|----|----|----|----|-----------------|
| `CSP_LDA` | 53.75% | 75.83% | 93.75% | 49.58% | **68.23% ± 20.55%** |
| `CSP_Ridge` | 53.75% | 75.83% | 93.75% | 49.58% | **68.23% ± 20.55%** |
| `CSP_LogReg` | 53.33% | 76.67% | 93.75% | 49.58% | **68.33% ± 20.75%** |
| `CSP_SVM` | 54.58% | 77.08% | 93.75% | 50.00% | **68.85% ± 20.39%** |
| `FBCSP_LDA` | 53.33% | 72.92% | 92.92% | 50.42% | **67.40% ± 19.73%** |

## 6. Per-Subject Confusion Matrices & Class-Level Metrics (CSP + LDA)

### Subject A1
- **Sessions:** A1_20190613, A1_20190615, A1_20190616, A1_20190617, A1_20190618, A1_20190619, A1_20190620
- **5-Fold CV:** Acc = `55.25%`, Macro F1 = `55.22%`, CM = `[[231, 169], [189, 211]]`
  - Left Hand: P=55.0%, R=57.8%, F1=56.3% | Right Hand: P=55.5%, R=52.8%, F1=54.1%
- **LOSO Session-Grouped CV:** Acc = `55.38%`, Macro F1 = `54.84%`, CM = `[[265, 135], [222, 178]]`
- **Chronological Cross-Session (Train 560 → Test 240):** Acc = `53.75%`, Macro F1 = `47.80%`, CM = `[[24, 96], [15, 105]]`
- **FBCSP (Mu+Beta) + LDA:** 5-Fold CV = `55.25%`, Cross-Session = `53.33%`

### Subject A2
- **Sessions:** A2_20190610, A2_20190614, A2_20190615, A2_20190616, A2_20190621, A2_20190624, A2_20190625
- **5-Fold CV:** Acc = `71.90%`, Macro F1 = `71.89%`, CM = `[[313, 107], [129, 291]]`
  - Left Hand: P=70.8%, R=74.5%, F1=72.6% | Right Hand: P=73.1%, R=69.3%, F1=71.1%
- **LOSO Session-Grouped CV:** Acc = `70.71%`, Macro F1 = `70.71%`, CM = `[[290, 130], [116, 304]]`
- **Chronological Cross-Session (Train 600 → Test 240):** Acc = `75.83%`, Macro F1 = `75.83%`, CM = `[[90, 30], [28, 92]]`
- **FBCSP (Mu+Beta) + LDA:** 5-Fold CV = `71.19%`, Cross-Session = `72.92%`

### Subject A3
- **Sessions:** A3_20190614, A3_20190615, A3_20190616, A3_20190617, A3_20190619, A3_20190620, A3_20190621
- **5-Fold CV:** Acc = `90.61%`, Macro F1 = `90.61%`, CM = `[[365, 45], [32, 378]]`
  - Left Hand: P=91.9%, R=89.0%, F1=90.5% | Right Hand: P=89.4%, R=92.2%, F1=90.8%
- **LOSO Session-Grouped CV:** Acc = `83.17%`, Macro F1 = `83.15%`, CM = `[[355, 55], [83, 327]]`
- **Chronological Cross-Session (Train 580 → Test 240):** Acc = `93.75%`, Macro F1 = `93.75%`, CM = `[[111, 9], [6, 114]]`
- **FBCSP (Mu+Beta) + LDA:** 5-Fold CV = `90.85%`, Cross-Session = `92.92%`

### Subject A4
- **Sessions:** A4_20190605, A4_20190606, A4_20190610, A4_20190611, A4_20190612, A4_20190613, A4_20190614
- **5-Fold CV:** Acc = `50.71%`, Macro F1 = `50.64%`, CM = `[[229, 191], [223, 197]]`
  - Left Hand: P=50.7%, R=54.5%, F1=52.5% | Right Hand: P=50.8%, R=46.9%, F1=48.8%
- **LOSO Session-Grouped CV:** Acc = `48.81%`, Macro F1 = `48.81%`, CM = `[[202, 218], [212, 208]]`
- **Chronological Cross-Session (Train 600 → Test 240):** Acc = `49.58%`, Macro F1 = `35.86%`, CM = `[[4, 116], [5, 115]]`
- **FBCSP (Mu+Beta) + LDA:** 5-Fold CV = `50.71%`, Cross-Session = `50.42%`

## 7. Best-Performing Subject & Cross-Subject Analysis

- **Best Subject:** **A3** achieved the highest performance across every validation protocol and classifier: **90.61%** (5-Fold CV, CSP+LDA), **83.17%** (LOSO Session-Grouped CV), and **93.75%** (Chronological Cross-Session), with FBCSP+LDA reaching **90.85%** CV and **92.92%** Cross-Session.
- **Second Best:** **A2** demonstrated solid, reliable motor imagery control (71.90% 5-Fold CV, 75.83% Cross-Session with CSP+LDA; 71.19% CV / 72.92% Cross-Session with FBCSP+LDA).
- **Challenging Subjects (A1 & A4):** Both **A1** (55.25% CSP+LDA / 55.25% FBCSP+LDA CV) and **A4** (50.71% CSP+LDA / 50.71% FBCSP+LDA CV) performed close to the 50% binary chance level under linear spatial filtering. This reflects the well-documented **BCI illiteracy / BCI inefficiency** phenomenon in EEG motor imagery literature (~20–30% of healthy users show weak contralateral Mu/Beta ERD/ERS modulation).
- **Cross-Session Generalization:** Notably, for the responsive subjects (**A2** and **A3**), chronological cross-session accuracy matched or exceeded within-subject 5-fold CV accuracy — confirming that spatial patterns learned from Sessions 1–5 transfer reliably to later recording days (Sessions 6–7) and may reflect user learning/stabilization across sessions.

## 8. Limitations

1. **Missing Electrode Labels:** `.npz` files do not contain 10-20 channel name strings, preventing anatomical verification of CSP spatial topography over C3/C4.
2. **No Explicit EOG/EMG Artifact Removal:** Beyond bandpass filtering and bad-channel exclusion, ocular (blink) and muscle (EMG) artifacts were not removed via ICA or trial rejection.
3. **Fixed Time-Frequency Window:** The `[0.5 s, 3.5 s]` epoch window and fixed Mu (`8–14 Hz`) / Beta (`14–30 Hz`) sub-bands were not subject-individually tuned.
4. **Small Subject Cohort (N = 4):** Cross-subject standard deviation is large (~15–18%) because two subjects perform strongly (A2, A3) while two are near chance (A1, A4).
5. **Linear Covariance Features Only:** Classical CSP + linear classifiers assume stationary Gaussian band-power covariance; non-stationary session drift (especially on A1/A4) may benefit from Riemannian geometry / Euclidean alignment or adaptive classifiers in future experiments.

---
*Total runtime: 1737.2 seconds. Saved models located in `results/experiment1_left_vs_right/models/`.*
