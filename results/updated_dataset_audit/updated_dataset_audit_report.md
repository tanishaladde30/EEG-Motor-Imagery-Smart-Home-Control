# Updated Dataset Verification & Audit Report: 8 Participants (A1–A8) × 7 Days

**Scope:** Direct in-memory audit of all archives and recordings in `EEG_Motor_Imagery_Model/data/` (zero extraction, zero model training, zero modifications to Experiments 1–4).

## 1. Data Folder & Archive Inventory

| File in `data/` | Type | Size (MB) | Contents |
|-----------------|------|-----------|----------|
| `A1_A4.zip` | ZIP Archive | 2288.01 | **165 `.npz` recordings** — Participants `A1, A2, A3, A4` |
| `A5_A8.zip` | ZIP Archive | 2209.46 | **162 `.npz` recordings** — Participants `A5, A6, A7, A8` |
| `NSsignal_2019_06_13_19_16_33.npz` | Loose `.npz` | 55.30 | **Exact MD5 duplicate** of `Archive (A1_A4.zip)::A1/A1_20190613/NSsignal_2019_06_13_19_16_33.npz` |
| `NSsignal_2019_06_13_19_23_35.npz` | Loose `.npz` | 55.30 | **Exact MD5 duplicate** of `Archive (A1_A4.zip)::A1/A1_20190613/NSsignal_2019_06_13_19_23_35.npz` |
| `NSsignal_2019_06_13_19_31_30.npz` | Loose `.npz` | 55.30 | **Exact MD5 duplicate** of `Archive (A1_A4.zip)::A1/A1_20190613/NSsignal_2019_06_13_19_31_30.npz` |
| `NSsignal_2019_06_13_19_39_06.npz` | Loose `.npz` | 55.27 | **Exact MD5 duplicate** of `Archive (A1_A4.zip)::A1/A1_20190613/NSsignal_2019_06_13_19_39_06.npz` |

### Nested Archives Found Inside `A1_A4.zip`
- `A1/A1_20190613.zip` (72.26 MB): contains `6` files — **6 exact MD5 duplicates** of recordings already in `A1_A4.zip`, **0 unique unmatched** recordings.
- `A1/A1_20190613/NSsignal_2019_06_13_19_16_33.zip` (12.04 MB): contains `1` files — **1 exact MD5 duplicates** of recordings already in `A1_A4.zip`, **0 unique unmatched** recordings.

## 2. Overall 8-Participant Dataset Statistics (Unique Archive Recordings)

| Metric | Verified Value |
|--------|----------------|
| **Participants Verified** | **8 (`A1, A2, A3, A4, A5, A6, A7, A8`)** |
| **Participant-Day Groups Present** | **55 / 56** (`A1–A7`: 7 days each; **`A8`: 6 days only — Day 7 missing**) |
| **Total Unique `.npz` Recordings** | **327** (`A1_A4.zip`: 165, `A5_A8.zip`: 162) |
| **Total Motor Imagery Trials** | **13,336** (`Left 769`: 3,336 | `Right 770`: 3,331 | `Both Feet 771`: 3,336 | `Rest 780`: 3,333) |
| **Total Recording Duration** | **34.96 hours** (2097.6 minutes) |
| **Sampling Rate & Channels** | `[500]` Hz | `[29]` columns (`0..27` signal + `28` aux sync channel) |
| **Corrupted Files** | **0** (100% valid across all 331 `.npz` files) |
| **Loose/Archive Duplicate Files** | **4** (all 4 loose files in `data/` are exact MD5 duplicates of `A1_20190613`; **0 duplicates** between `A1_A4.zip` and `A5_A8.zip`) |

## 3. Participant-by-Day Recording Availability Matrix (A1–A8 × Day 1–Day 7)

| Participant | Archive | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Day 6 | Day 7 | Total Runs | Total Trials |
|-------------|---------|-------|-------|-------|-------|-------|-------|-------|------------|--------------|
| **A1** | `A1_A4.zip` | 6 (06/13) | 6 (06/15) | 5 (06/16) | 6 (06/17) | 5 (06/18) | 6 (06/19) | 6 (06/20) | **40** | **1,600** |
| **A2** | `A1_A4.zip` | 6 (06/10) | 6 (06/14) | 6 (06/15) | 6 (06/16) | 6 (06/21) | 6 (06/24) | 6 (06/25) | **42** | **1,680** |
| **A3** | `A1_A4.zip` | 6 (06/14) | 6 (06/15) | 5 (06/16) | 6 (06/17) | 6 (06/19) | 6 (06/20) | 6 (06/21) | **41** | **1,640** |
| **A4** | `A1_A4.zip` | 6 (06/05) | 6 (06/06) | 6 (06/10) | 6 (06/11) | 6 (06/12) | 6 (06/13) | 6 (06/14) | **42** | **1,680** |
| **A5** | `A5_A8.zip` | 4 (06/04) | 6 (06/05) | 6 (06/06) | 6 (06/11) | 6 (06/12) | 6 (06/13) | 6 (06/14) | **40** | **1,736** |
| **A6** | `A5_A8.zip` | 6 (06/15) | 6 (06/16) | 6 (06/17) | 6 (06/19) | 6 (06/20) | 6 (06/21) | 6 (06/23) | **42** | **1,680** |
| **A7** | `A5_A8.zip` | 6 (06/17) | 6 (06/19) | 6 (06/20) | 6 (06/21) | 6 (06/24) | 6 (06/25) | 6 (06/26) | **42** | **1,680** |
| **A8** | `A5_A8.zip` | 3 (06/04) | 6 (06/05) | 6 (06/06) | 6 (06/10) | 9 (06/11) | 8 (06/13) | **MISSING** | **38** | **1,640** |

*(Cell format: `runs (MM/DD)`. Full filename list for every participant-day is stored in `participant_day_details.csv` and `complete_participant_day_inventory.csv`.)*

## 4. Per-Participant Summary & Calendar Consecutiveness Check

| Part. | Days | Date Range | Span (Days) | Strictly Consecutive? | Inter-Day Gaps (Days) | Runs (Min–Max/Day) | Trials (L/R/F/Rest) | Duration (hr) | Flat Ch (`<1 µV`) | High Drift (`>100 µV`) | In-Band Noise (`>35 µV`) |
|-------|------|------------|-------------|-----------------------|-----------------------|--------------------|---------------------|---------------|-------------------|------------------------|--------------------------|
| **A1** | 7 | 2019-06-13 to 2019-06-20 | 8 | **No (gaps)** | `2,1,1,1,1,1` | 40 (5–6) | 1600 (400/400/400/400) | 4.20 | `22` | `27` | `None` |
| **A2** | 7 | 2019-06-10 to 2019-06-25 | 16 | **No (gaps)** | `4,1,1,5,3,1` | 42 (6–6) | 1680 (420/420/420/420) | 4.42 | `22` | `27` | `None` |
| **A3** | 7 | 2019-06-14 to 2019-06-21 | 8 | **No (gaps)** | `1,1,1,2,1,1` | 41 (5–6) | 1640 (410/410/410/410) | 4.31 | `15,22` | `27` | `None` |
| **A4** | 7 | 2019-06-05 to 2019-06-14 | 10 | **No (gaps)** | `1,4,1,1,1,1` | 42 (6–6) | 1680 (420/420/420/420) | 4.39 | `22` | `27` | `None` |
| **A5** | 7 | 2019-06-04 to 2019-06-14 | 11 | **No (gaps)** | `1,1,5,1,1,1` | 40 (4–6) | 1736 (436/431/436/433) | 4.51 | `15,22` | `None` | `None` |
| **A6** | 7 | 2019-06-15 to 2019-06-23 | 9 | **No (gaps)** | `1,1,2,1,1,2` | 42 (6–6) | 1680 (420/420/420/420) | 4.42 | `22` | `27` | `None` |
| **A7** | 7 | 2019-06-17 to 2019-06-26 | 10 | **No (gaps)** | `2,1,1,3,1,1` | 42 (6–6) | 1680 (420/420/420/420) | 4.44 | `15,22` | `None` | `None` |
| **A8** | 6 | 2019-06-04 to 2019-06-13 | 10 | **No (gaps)** | `1,1,4,1,2` | 38 (3–9) | 1640 (410/410/410/410) | 4.26 | `22` | `None` | `None` |

## 5. Scientific Compatibility Assessment (`A1_A4.zip` vs `A5_A8.zip`)

We explicitly tested protocol, structural, hardware, and spatial-covariance compatibility rather than assuming the two archives are identical:

| Compatibility Criterion | `A1_A4.zip` (A1–A4) | `A5_A8.zip` (A5–A8) | Verdict |
|-------------------------|---------------------|---------------------|---------|
| **Array Keys & Dtype** | `['MarkOnSignal|SampleRate|firstsignal|mark|signal|timestamp']` / `['float64']` | Identical across all 327 recordings | **PASS — Exact Match** |
| **Sampling Rate & Channel Count** | `[500]` Hz, `[29]` columns | Identical across all 327 recordings | **PASS — Exact Match** |
| **Event Codes & Trial Timing** | `769/770/771/780`; Fix→Cue `0.96–1.0 s`; Cue→End `4.96–5.0 s` | Identical (`Unexpected codes: None`) | **PASS — Exact Match** |
| **Auxiliary Channel (`Ch 28`)** | Median `['1953.1']` µV | Median `['1953.1']` µV | **PASS — Exact Match** |
| **Common Hardware Channel Anomalies** | `Ch 22` flat on A1–A4; `Ch 27` high drift on A1–A4 | Checked per participant above | **Verify Table 4** |
| **Spatial Correlation Matrix Similarity (8–30 Hz, 26 common ch)** | Within A1–A4 mean $r$ = `0.9309` | Within A5–A8 mean $r$ = `0.8868` | **Cross-Archive (A1–A4 vs A5–A8) mean $r$ = `0.9157`** |

**Overall Compatibility Verdict:** **COMPATIBLE FOR UNIFIED 8-PARTICIPANT MODELING** (with documented unverified 10-20 label caveat).
Common healthy EEG channels shared across all 8 participants (`26/28`): `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27]`.

## 6. Missing Data, Calendar Gaps, Duplicates & Quality Issues

1. **Participant-Day Completeness (1 Missing Day):** **55 / 56** participant-day groups are present (**0 corrupted files**). Participants **`A1–A7`** each have 7 recording days, while **`A8` has only 6 recording days (`Day 7` is missing)** — compensated by extra runs on Day 5 (9 runs = 360 trials) and Day 6 (8 runs = 320 trials) for 1,640 balanced trials total.
2. **Calendar Consecutiveness Correction:** None of the 8 participants (`A1–A8`) were recorded on 7 strictly consecutive calendar days; each participant's sessions span **8 to 16 calendar days** with 1-to-5-day gaps (e.g., weekend/scheduling breaks — see Table 4).
3. **Non-Standard Run Lengths & Partial Recording (Early Termination):** While 320 of 327 recordings are standard **40-trial runs (~6.3 min, 10 trials/class)**, **7 recordings on `2019-06-04`** (A5 Day 1 & A8 Day 1) used double-length **80-trial runs (~12.3 min, 20 trials/class)**:
   - `A5/A5_20190604/NSsignal_2019_06_04_20_49_28.npz` terminated early at **7.37 min** with **56 trials** (`Left=16, Right=11, Both Feet=16, Rest=13`, 56 fixation markers vs 55 end markers — last trial truncated!). This is the **only class-imbalanced recording** in the entire 327-file dataset.
   - `A5` Day 1 other 3 runs and `A8` Day 1 all 3 runs contain **80 balanced trials each** (`20/class`).
4. **Unequal Recording Counts per Day:** Most days contain **6 runs (240 trials)**; flagged unequal/notable days (**9 flags**):
   - A1 Day 3 (2019-06-16): 5 runs (200 trials) instead of modal 6 runs.
   - A1 Day 5 (2019-06-18): 5 runs (200 trials) instead of modal 6 runs.
   - A3 Day 3 (2019-06-16): 5 runs (200 trials) instead of modal 6 runs.
   - A5 Day 1 (2019-06-04): 4 runs (296 trials) instead of modal 6 runs.
   - A5 Day 1 (2019-06-04): Class imbalance (L=76, R=71, F=76, Rest=73).
   - A8: Expected 7 recording days, found 6 (['A8_20190604', 'A8_20190605', 'A8_20190606', 'A8_20190610', 'A8_20190611', 'A8_20190613']).
   - A8 Day 1 (2019-06-04): 3 runs (240 trials) instead of modal 6 runs.
   - A8 Day 5 (2019-06-11): 9 runs (360 trials) instead of modal 6 runs.
   - A8 Day 6 (2019-06-13): 8 runs (320 trials) instead of modal 6 runs.
5. **Duplicates:** The 4 loose `.npz` files in `data/` are exact MD5 duplicates of `A1/A1_20190613` inside `A1_A4.zip` (and the 2 nested `.zip` files inside `A1_A4.zip` are also exact MD5 duplicates). **Zero duplicates** exist across unique `.npz` entries between `A1_A4.zip` and `A5_A8.zip`. Always read exclusively from `A1_A4.zip` + `A5_A8.zip` (ignoring loose files and nested ZIPs) to prevent duplicate-trial leakage.
6. **Channel Quality & Unverified 10-20 Labels:** Explicit 10-20 channel labels are absent inside the `.npz` files of both archives. `Ch 22` is consistently flat (`< 1 µV`) across all 8 participants (`A1–A8`); `Ch 15` is consistently flat on `A3`, `A5`, and `A7` (and intermittently flat on `A8` Days 1, 4, 5); `Ch 8` is intermittently flat on `A5` Days 1 & 3; `Ch 27` exhibits persistent slow drift (`> 100 µV`) on `A1–A4` and `A6` (cleanly removed by 8–30 Hz bandpass filtering, zero persistent in-band noise `> 35 µV`).

## 7. Recommended Next Experiment (Awaiting Your Approval)

**Recommended Experiment 5: 8-Participant Cross-Subject Generalization & Subject-Scaling Study (`A1–A8`, 13,336 Trials)**
- **Direct Test of Your Hypothesis:** Evaluate whether doubling the cohort from **4 → 8 participants** (expanding training subjects per LOSO fold from **3 → 7 participants**, ~11,400 training trials/fold!) improves zero-calibration, unsupervised-aligned (`RA_Riemannian_TS_LDA`, `EA_FBCSP_LDA`, `SubjZ_FBCSP_LDA`), and few-shot personalized calibration (`k = 0, 5, 10, 20, 40` trials/class) performance on 4-class MI (`Left Hand, Right Hand, Both Feet, Rest`).
- **Direct Paired Comparison on `A1–A4`:** Measure exact accuracy & Cohen's κ change on held-out `A1–A4` when trained on `N_train = 3` (Experiment 3/4 baseline) vs `N_train = 7` (`A1–A8`), plus full **8-Fold Leave-One-Subject-Out (LOSO)** across all 8 participants `A1–A8`, plus within-subject 4-class benchmarks on the 4 new participants `A5–A8`.
- **Disk-Safe Execution:** Stream directly from `A1_A4.zip` and `A5_A8.zip` without extracting either archive, preserving Experiments 1–4 completely untouched.

---
*Audit runtime: 273.1 seconds. Awaiting your approval before starting Experiment 5.*
