# Experiment 6: 7-Day Temporal Stability & Longitudinal Generalization Study (A1–A8)

**Objective:** Determine whether an individual's 4-class motor imagery EEG patterns remain consistent across recording days under strictly chronological expanding-window evaluation (`Day 1 → Day 2`, `Days 1–2 → Day 3`, ..., `Days 1–6 → Day 7`).
**Data:** Streamed directly from `A1_A4.zip` and `A5_A8.zip` (zero extraction, 327 unique recordings, 13,335 valid trials; `A1–A7`: 7 days / 6 transitions each; `A8`: 6 days / 5 transitions, Day 7 missing and not fabricated; 1 truncated cue on A5 Day 1 cleanly skipped).
**Classes (Chance = 25.0%):** `769` = Left Hand, `770` = Right Hand, `771` = Both Feet, `780` = Rest

## 1. Methodology, Trial Reconciliation (13,336 vs 13,335) & Zero-Leakage Verification

- **Strict Chronological Causality:** At every transition `Days 1..(t-1) → Day t`, future-day recordings (`>= t`) are completely excluded from channel screening, CSP fitting, `SelectKBest` feature selection, Riemannian Fréchet mean estimation, and classifier fitting.
- **Pre-Run Verification (`5 / 5 PASSED`):** Verified exact chronological transitions (6 for `A1–A7`, 5 for `A8`), bit-for-bit future-day perturbation invariance (`×1000` corruption + label scrambling on Days 4–7 produced zero change in training parameters), strict single-trial causal invariance for `FBCSP_LDA`, `TraceNorm_FBCSP_LDA`, and `Riemannian_TS_LDA`, dead-channel (`Ch 15`) resilience, and atomic checkpoint/resume round-trip integrity.
- **Trial Count Reconciliation (`13,336` audited cues vs `13,335` valid trials used):**
  - Our dataset audit counted **13,336** raw MI trigger markers (`769/770/771/780`) across the 327 unique `.npz` recordings.
  - Exactly **1** cue(s) were cleanly excluded during `[+0.5 s, +3.5 s]` epoch extraction because the recording terminated early before 3.5 s of post-cue EEG elapsed (no padding or fabrication):
    - `A5/A5_20190604/NSsignal_2019_06_04_20_49_28.npz` (Participant `A5`, Day 1): trigger `769` (Left Hand) at sample `220940` had only **0.560 s** remaining before end-of-file (`221220` samples < required `222690`).

## 2. Overall Longitudinal Performance Summary (Across All 8 Participants)

### 2A. Strictly Causal Pipelines (Zero Future-Day Access — Primary Results)
| Pipeline | Expanding Mean Acc ± Subj SD (Day SD) | Mean BalAcc | Mean Macro F1 | Mean κ | Expanding Slope (%/day) | Fixed Day-1 Mean Acc | Expanding vs Fixed Day-1 Gain | Drift Corr (Spearman r) |
|----------|----------------------------------------|-------------|---------------|--------|-------------------------|----------------------|-------------------------------|-------------------------|
| `FBCSP_LDA` | **48.17%** (±12.0% / ±7.6%) | 48.17% | 45.57% | **+0.309** | +2.42%/d | 39.91% | **+8.26%** | r=-0.160 (p=0.2840) |
| `TraceNorm_FBCSP_LDA` | **45.73%** (±11.6% / ±8.2%) | 45.73% | 42.92% | **+0.276** | +2.45%/d | 39.39% | **+6.34%** | r=-0.244 (p=0.0978) |
| `Riemannian_TS_LDA` | **40.39%** (±10.8% / ±7.1%) | 40.39% | 36.23% | **+0.205** | +1.86%/d | 34.94% | **+5.46%** | r=-0.203 (p=0.1707) |

### 2B. Unsupervised Test-Day Alignment Diagnostic (Reported Separately — Uses Unlabeled Test-Day Mean M_t at Inference, Zero Labels, Zero Training Leakage)
| Diagnostic Pipeline | Expanding Mean Acc ± Subj SD (Day SD) | Mean BalAcc | Mean Macro F1 | Mean κ | Expanding Slope (%/day) | Fixed Day-1 Mean Acc | Expanding vs Fixed Day-1 Gain | Drift Corr (Spearman r) |
|---------------------|----------------------------------------|-------------|---------------|--------|-------------------------|----------------------|-------------------------------|-------------------------|
| `RA_Riemannian_TS_LDA_DayRecentered` | **46.61%** (±14.7% / ±7.5%) | 46.61% | 46.40% | **+0.288** | +2.23%/d | 41.68% | **+4.92%** | r=-0.102 (p=0.4973) |

## 3. Performance Across Recording-Day Transitions (Averaged Across Available Participants)

### 3A. Strictly Causal Models Across Transitions
| Transition | N Part. | Mean Geodesic Drift δ_R | `FBCSP_LDA` | `TraceNorm_FBCSP_LDA` | `Riemannian_TS_LDA` | Fixed Day-1 `FBCSP_LDA` | Fixed Day-1 `Riemannian_TS_LDA` |
|------------|---------|-------------------------|-------------|-----------------------|---------------------|-------------------------|---------------------------------|
| **Day 1 → Day 2** | 8 | 4.712 | 42.03% ± 15.1% | 39.27% ± 12.1% | 37.08% ± 13.1% | 42.03% | 37.08% |
| **Days 1–2 → Day 3** | 8 | 3.678 | 45.54% ± 9.7% | 43.36% ± 9.1% | 37.79% ± 7.3% | 38.67% | 31.37% |
| **Days 1–3 → Day 4** | 8 | 5.259 | 45.00% ± 10.6% | 42.14% ± 11.6% | 36.88% ± 10.7% | 36.46% | 32.86% |
| **Days 1–4 → Day 5** | 8 | 3.216 | 52.23% ± 13.7% | 50.35% ± 14.7% | 41.22% ± 13.1% | 41.76% | 36.76% |
| **Days 1–5 → Day 6** | 8 | 3.065 | 49.44% ± 14.5% | 47.36% ± 14.7% | 45.07% ± 13.7% | 37.81% | 35.27% |
| **Days 1–6 → Day 7** | 7 (excl. A8) | 3.419 | 56.37% ± 19.2% | 53.21% ± 21.0% | 46.01% ± 18.1% | 43.87% | 37.14% |

### 3B. Unsupervised Test-Day Recentering Diagnostic Across Transitions (Separate Reference)
| Transition | N Part. | Mean Geodesic Drift δ_R | `RA_Riemannian_TS_LDA_DayRecentered` | Gain Over Causal `Riemannian_TS_LDA` |
|------------|---------|-------------------------|--------------------------------------|--------------------------------------|
| **Day 1 → Day 2** | 8 | 4.712 | **40.83% ± 13.9%** | +3.75% |
| **Days 1–2 → Day 3** | 8 | 3.678 | **45.20% ± 14.1%** | +7.41% |
| **Days 1–3 → Day 4** | 8 | 5.259 | **42.29% ± 11.9%** | +5.42% |
| **Days 1–4 → Day 5** | 8 | 3.216 | **49.26% ± 18.6%** | +8.05% |
| **Days 1–5 → Day 6** | 8 | 3.065 | **50.59% ± 17.7%** | +5.52% |
| **Days 1–6 → Day 7** | 7 (excl. A8) | 3.419 | **52.98% ± 22.3%** | +6.96% |

## 4. Per-Participant Longitudinal Summary & Measured Runtime (A1–A8)

| Part. | Days / Trans. | Causal `FBCSP_LDA` (Slope) | Causal `TraceNorm_FBCSP` | Causal `Riemannian_TS` (Slope) | Fixed Day-1 `FBCSP_LDA` | Unsup. Diag `RA_RiemannTS` | Measured Runtime (Stream / Eval) |
|-------|---------------|----------------------------|--------------------------|--------------------------------|-------------------------|----------------------------|----------------------------------|
| **A1** | 7d / 6 | **35.53% ± 6.8%** (+0.69%/d) | 33.04% ± 6.5% | **32.35% ± 4.1%** (-0.78%/d) | 29.96% | *33.11% ± 2.7%* | 102.3s / 20.3s |
| **A2** | 7d / 6 | **53.19% ± 4.3%** (+1.83%/d) | 50.90% ± 7.1% | **46.39% ± 7.2%** (+3.38%/d) | 47.64% | *54.72% ± 7.9%* | 98.9s / 23.4s |
| **A3** | 7d / 6 | **65.11% ± 17.6%** (+7.35%/d) | 58.94% ± 20.1% | **53.60% ± 15.8%** (+5.65%/d) | 48.64% | *68.14% ± 18.5%* | 179.9s / 48.6s |
| **A4** | 7d / 6 | **38.33% ± 4.6%** (+1.45%/d) | 36.81% ± 4.8% | **29.31% ± 2.4%** (-0.02%/d) | 33.40% | *33.61% ± 6.7%* | 203.2s / 60.9s |
| **A5** | 7d / 6 | **34.31% ± 6.4%** (+2.52%/d) | 32.64% ± 2.8% | **28.47% ± 2.9%** (+0.41%/d) | 24.03% | *28.68% ± 4.0%* | 121.2s / 25.7s |
| **A6** | 7d / 6 | **62.71% ± 8.4%** (+1.37%/d) | 63.68% ± 9.7% | **53.26% ± 9.5%** (+0.11%/d) | 58.89% | *62.64% ± 3.8%* | 117.2s / 47.1s |
| **A7** | 7d / 6 | **52.57% ± 9.9%** (+3.01%/d) | 47.22% ± 8.6% | **47.15% ± 9.7%** (+4.75%/d) | 41.88% | *51.11% ± 11.4%* | 184.2s / 13.5s |
| **A8** | 6d / 5 | **43.60% ± 2.7%** (+1.15%/d) | 42.58% ± 6.0% | **32.63% ± 5.0%** (+1.37%/d) | 34.86% | *40.83% ± 4.9%* | 52.1s / 9.0s |

## 5. Scientific Interpretation & Limitations

1. **Expanding Multi-Day History Improves Stability:** Accumulating prior days (`Days 1..t-1`) outperformed a static Day-1 decoder on both `FBCSP_LDA` (**+8.26%**, mean slope `+2.42%/day`) and `Riemannian_TS_LDA` (**+5.46%**, mean slope `+1.86%/day`).
2. **FBCSP-LDA vs Riemannian Approaches Under Temporal Shift:** Strictly causal `FBCSP_LDA` achieved **48.17%** (κ=+0.309) vs strictly causal `Riemannian_TS_LDA` at **40.39%** (κ=+0.205), while unsupervised test-day recentering (`RA_Riemannian_TS_LDA_DayRecentered`) reached **46.61%** (κ=+0.288) — directly quantifying the accuracy lost purely to day-to-day cap/impedance covariance drift.
3. **Limitations:** Missing Day 7 on A8 (`N=7` at Day 7 transition); non-consecutive calendar gaps across all 8 participants (1–5 days); unverified 10-20 channel names in `.npz`; intermittent flat `Ch 15`/`Ch 8` on A5/A8; no explicit EOG/EMG artifact rejection beyond bandpass filtering and bad-channel exclusion.

---
*Measured total execution time: 1351.0 seconds. Checkpoints and models stored in `results/experiment6_7day_temporal_stability/`.*
