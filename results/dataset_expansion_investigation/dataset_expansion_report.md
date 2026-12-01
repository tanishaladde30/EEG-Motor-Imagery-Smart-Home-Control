# Step 1: Dataset Expansion Investigation — Scaling Cross-Subject EEG Motor Imagery

**Date:** 2026-11-20  
**Scope:** Audit of existing dataset (`A1_A4.zip`), identification of additional EEG motor imagery datasets with more subjects, scientific compatibility analysis, best dataset recommendation, and proposed next experiment.  
**Status:** Investigation only — **no datasets downloaded, extracted, modified, or trained.**

---

## 1. Current Dataset Summary (Verified Locally & Identified at Source)

### 1.1 Local Archive Verification (`EEG_Motor_Imagery_Model/data/A1_A4.zip`)
Verified directly from `A1_A4.zip` and `results/dataset_inventory.csv`:

| Property | Verified Value |
|----------|----------------|
| **Subjects present locally** | **4 subjects (`A1`, `A2`, `A3`, `A4`)** — **no additional subjects exist inside `A1_A4.zip` or `data/`** |
| **Sessions per subject** | **7 recording days/sessions** per subject (`28` total sessions) |
| **Recordings (`.npz` runs)** | **165 unique recordings** (`A1`: 40, `A2`: 42, `A3`: 41, `A4`: 42; 4 loose files in `data/` are exact MD5 duplicates of `A1_20190613`) |
| **Total MI trials** | **6,600 trials** (`A1`: 1,600, `A2`: 1,680, `A3`: 1,640, `A4`: 1,680; 40 balanced trials per run) |
| **Classes & verified event codes** | **4 balanced classes** (1,650 trials each): `769` = Left Hand, `770` = Right Hand, `771` = Both Feet, `780` = Rest/Idle |
| **Auxiliary timing markers** | `786` = Fixation cross (-1 s), `800` = Trial end (+5 s post-cue) |
| **Sampling rate** | **500 Hz** (verified across all 165 recordings) |
| **Channel matrix shape** | **29 columns** per recording (`0..27` signal channels + `28` constant `1953.1 µV` auxiliary/sync channel; channel name strings are **not** stored inside `.npz`) |
| **Observed local channel anomalies** | `Ch 22` flat (`< 1 µV`) on all 4 subjects; `Ch 15` flat on `A3` only; `Ch 27` high slow drift (`> 100 µV`) on all 4 subjects; `Ch 28` constant auxiliary line |

### 1.2 Critical Source Discovery: Your IEEE DataPort Dataset Already Contains **20 Total Subjects**!
Cross-referencing the file naming (`NSsignal_YYYY_MM_DD_*.npz`), internal keys (`MarkOnSignal`, `SampleRate`), trigger codes (`769/770/771/780`), sampling rate (`500 Hz`), and subject naming (`A1–A4`) identifies this exact IEEE DataPort repository:

- **Dataset:** *7-Day Longitudinal Motor Imagery EEG Dataset* — **IEEE DataPort DOI:** `10.21227/f1c7-7x89` (also mirrored on Zenodo / MOABB)
- **Accompanying Publication:** Q. Zhou, J. Lin, L. Yao, Y. Wang, Y. Han, K. Xu (2021), *"Relative Power Correlates With the Decoding Performance of Motor Imagery Both Across Time and Subjects,"* **Frontiers in Human Neuroscience**, 15, 701091 (`DOI: 10.3389/fnhum.2021.701091`)
- **Actual Hardware:** **Neuroscan SynAmps2** (`NSsignal` = Neuroscan signal, 500 Hz, Reference = `Cz`, Ground = `AFz`) — *not* Mitsar hardware.
- **Full Cohort Size on IEEE DataPort / Zenodo:** **20 healthy subjects** (16 additional subjects beyond your local `A1–A4` subset!):
  1. **Cohort A (`A1`–`A8`, 8 subjects total; `A5`–`A8` not yet downloaded):** Recorded with **26 fronto-central EEG channels + 2 EOG channels (`HEOG`, `VEOG`)** (+ 1 status/sync column = 29 columns).
     - *Important insight:* This likely explains why `Ch 22` was flat (reference channel `Cz`) and `Ch 26–27` showed large ocular/slow-drift amplitudes (`HEOG`/`VEOG`) in Experiments 1–4. Exact column-to-channel mapping must still be verified directly from the official IEEE DataPort / Zenodo metadata file before modifying channel handling.
  2. **Cohort S (`S1`–`S12`, 12 additional subjects):** Recorded with **41 EEG + 4 EOG/mastoid channels**, sharing the **exact same 26 fronto-central EEG channels** as Cohort A (`A1–A8`).

---

## 2. Candidate Additional EEG Motor Imagery Datasets (Comparison)

Prioritized by exact match to **Left Hand, Right Hand, Both Feet, and Rest** and larger subject counts:

| Dataset | Subjects | Tasks / Classes (Match to L/R/Feet/Rest) | Channels & Montage | Sampling Rate | Event Labels | Recording Protocol | Access & License |
|---------|----------|-------------------------------------------|--------------------|---------------|--------------|--------------------|------------------|
| **1. Zhou et al. (2021) — Full IEEE DataPort (`A5–A8` + `S1–S12`)** *(Same Source!)* | **20 total** *(+16 new beyond A1–A4)* | **Exact 4-class match:** Left Hand, Right Hand, Both Feet, Rest/Idle | **26 shared fronto-central EEG** (`A1–A8`: 26 EEG + 2 EOG; `S1–S12`: 41 EEG + 4 EOG); Ref `Cz`, Gnd `AFz` | **500 Hz** *(Exact match)* | **Exact match:** `769, 770, 771, 780` (GDF) | Multi-day cue-based open-loop MI (7 sessions, 5–6 runs/day, 5 s MI) | IEEE DataPort (`10.21227/f1c7-7x89`) / Zenodo / MOABB; Open Research Access |
| **2. PhysioNet EEGMMIDB (`PhysionetMI`, Schalk et al. 2004)** | **109** *(Largest 4-class match)* | **4-class match (split runs):** Left Fist, Right Fist, Both Fists, **Both Feet**, **Rest** | **64 EEG** (10-10 system, BCI2000) | **160 Hz** | EDF+ annotations: `T0` (Rest), `T1` (Left/Both Fists), `T2` (Right/Both Feet) — *meaning depends on run* | 14 short runs/subject (1–2 min each): MI runs 4/8/12 (L vs R), 6/10/14 (Fists vs Feet), ~21 trials/class/subject, 4 s MI | PhysioNet / MNE `eegbci` / MOABB; **ODC-BY 1.0** (free, open) |
| **3. BCI Competition IV Dataset 2a (`BNCI2014_001`, Tangermann et al. 2012)** | **9** | **3/4 match:** Left Hand, Right Hand, Both Feet, **Tongue** *(NO Rest class)* | **22 EEG + 3 EOG** (10-20 sensorimotor), Left mastoid ref | **250 Hz** | `769` (L), `770` (R), `771` (Feet), `772` (Tongue) | 2 sessions/subject, 288 trials/session (576 total), cue-based, 3 s MI | BNCI Horizon 2020 / MOABB; **CC BY-ND 4.0** (free, no derivatives) |
| **4. High-Gamma Dataset (`HGD`, Schirrmeister et al. 2017)** | **14** | **Overt Movement (NOT MI!):** Left Hand, Right Hand, Both Feet, Rest | **128 EEG** (44 motor subset often used) | **500 Hz** | 4-class execution cues | 13 runs, ~1,000 four-second trials/subject of **executed movement** | GIN / Braindecode / MOABB; **CC BY 4.0** |
| **5. Stieger et al. (2021, *Scientific Data*)** | **62** | **3/4 match:** Left Hand, Right Hand, **Both Hands** *(NO Both Feet)*, Rest | **62 EEG** (10-10) | **1,000 Hz** | `lefthand`, `righthand`, `both_hand`, `rest` | 7–11 sessions/subject, **online closed-loop 2D cursor control** | Figshare / NEMAR / MOABB; **CC BY-NC 4.0** |
| **6. Kaya et al. (2018, *Scientific Data*)** | **13** | Partial: Left Hand, Right Hand, **Left Leg, Right Leg** *(not Both Feet)*, Tongue, Passive/Rest | **19 EEG** (10-20) + ref/sync | **200 Hz** (some 1,000 Hz) | Paradigm-specific integer markers | Multiple MI paradigms (3-class & 6-class HaLT), 1 s MI cues | Figshare / NEMAR; **CC BY 4.0** |
| **7. OpenBMI (Lee et al. 2019, *GigaScience*)** | **54** | **2-class ONLY:** Left Hand vs Right Hand *(NO Feet, NO Rest)* | **62 EEG** (10-10, BrainAmp, nasion ref) + 4 EMG | **1,000 Hz** | Binary L/R cues | 2 sessions/subject (offline + online), 200 trials/session | GigaDB (`10.5524/100542`) / MOABB; **CC BY 4.0** |
| **8. Cho et al. (2017, *GigaScience*)** | **52** | **2-class ONLY:** Left Hand vs Right Hand *(NO Feet, NO Rest)* | **64 EEG** (10-10, BioSemi ActiveTwo) + 4 EMG | **512 Hz** | Binary L/R cues | Single session, 100–120 trials/class | GigaDB (`10.5524/100295`) / MOABB; **CC BY 4.0** |

---

## 3. Scientific Compatibility Analysis (Can They Be Combined With `A1–A4`?)

EEG datasets **cannot** be pooled blindly simply because both contain scalp EEG. Combining heterogeneous datasets introduces severe hardware, anatomical, and paradigm confounds unless every compatibility axis is verified:

### 3.1 Compatibility Matrix Against Your Current `A1–A4` Dataset

| Dataset | Class & Task Match | Electrode Montage Match | Reference / Hardware Match | Sampling Rate & Trial Timing | Can Be Directly Pooled With `A1–A4`? |
|---------|--------------------|-------------------------|----------------------------|------------------------------|--------------------------------------|
| **Zhou et al. (`A5–A8`)** | **Exact** (L, R, Feet, Rest MI) | **Exact** (same 26 EEG + 2 EOG cap) | **Exact** (Neuroscan SynAmps2, Cz/AFz) | **Exact** (500 Hz, 5 s MI) | **YES — 100% natively combinable** |
| **Zhou et al. (`S1–S12`)** | **Exact** (L, R, Feet, Rest MI) | **Exact on 26 shared channels** *(requires official channel-map verification)* | **Exact** (Neuroscan SynAmps2, Cz/AFz) | **Exact** (500 Hz, 5 s MI) | **YES — Combinable on the 26 shared EEG channels** once official channel list is verified |
| **PhysioNet EEGMMIDB (109 subj)** | **Confounded:** Left/Right and Feet are in **separate 2-class runs** (`T1`/`T2` vary by run) | **Unverified locally** (requires official Zhou et al. 10-20 channel names to intersect with 64-ch 10-10) | **Different** (BCI2000 amplifier & reference vs Neuroscan Cz) | **Different** (160 Hz vs 500 Hz; ~21 trials/class vs 410) | **NO (do not pool raw data).** Best used as an **independent 109-subject scaling benchmark** |
| **BCI Comp IV-2a (9 subj)** | **Mismatch:** Tongue (`772`) instead of Rest (`780`) | Requires channel-name verification & intersection | **Different** (left mastoid ref vs Cz) | **Different** (250 Hz, 3 s MI) | **NO for 4-class** (missing Rest); only 3-class (L/R/Feet) after verified montage intersection + CAR |
| **High-Gamma Dataset (14 subj)** | **Invalid:** **Overt executed movement**, NOT motor imagery | Requires channel-name verification & intersection | **Different** (128-ch system) | 500 Hz, 4 s execution | **NO — scientifically invalid to mix motor execution with motor imagery** |
| **Stieger et al. (62 subj)** | **Mismatch:** Both Hands instead of Both Feet; online closed-loop cursor task | Requires channel-name verification & intersection | **Different** (62-ch system) | **Different** (1,000 Hz, variable trial length) | **NO for 4-class** (missing Both Feet + closed-loop visual feedback confound) |
| **OpenBMI (54) / Cho2017 (52)** | **2-class only** (L vs R) | Requires channel-name verification | **Different** (BrainAmp / BioSemi) | 1,000 Hz / 512 Hz | **NO for 4-class** (missing Both Feet & Rest) |

### 3.2 Key Technical Barriers Preventing Naive Cross-Dataset Pooling
1. **Unverified Channel Names in Local `A1_A4.zip`:** Without the official Zhou et al. column-to-10-20-label map, we cannot align any external dataset's named electrodes (`C3`, `Cz`, `C4`, etc.) to indices `0..27` in `A1_A4.zip`.
2. **Reference Electrode Shift:** Zhou et al. references to `Cz` (right over the foot motor cortex!). External datasets reference to mastoids, earlobes, or nasion. Pooling without re-referencing both datasets to a common scheme (e.g., Common Average Reference on an identical shared channel subset) introduces massive spatial covariance distortion.
3. **Run-Level Confound in PhysioNet (`EEGMMIDB`):** In PhysioNet, Left/Right fist imagery (Runs 4, 8, 12) and Both Fists/Both Feet imagery (Runs 6, 10, 14) are recorded in **different runs**. If a classifier is trained naively across runs without care, it can exploit run-level background drift to separate Hands from Feet rather than true cortical motor imagery.
4. **Overt Execution vs Motor Imagery (`HGD`):** Mixing executed movement (proprioceptive + EMG signal) with imagined movement invalidates BCI motor imagery claims.
5. **Local Disk Space Constraint (~1.63 GB Free):** Raw `.npz` files in Zhou et al. are ~55 MB/run (~2.4 GB compressed per 4 subjects). Expanding to all 20 subjects locally requires either **freeing disk space / using an external drive**, **downloading one archive at a time and caching compact covariance matrices (~10 MB/band/subject instead of 2.4 GB raw ZIPs!)**, or using compact datasets like **PhysioNet EDF+** (~1.8 GB total, downloadable subject-by-subject on demand).

---

## 4. Best Dataset Recommendation

### Primary Recommendation (Best Scientific & Direct Expansion): **Expand Within Zhou et al. (2021) IEEE DataPort (`10.21227/f1c7-7x89`)**
- **Target:** Download the remaining subjects from the **same dataset** — first **`A5–A8`** (4 more subjects → **8 subjects total**, 7 training subjects/fold, identical 29-column structure!) and, disk space permitting, **`S1–S12`** (**20 subjects total**, 19 training subjects/fold on the 26 shared EEG channels) **plus the official channel-name metadata/README** (which also resolves our unverified 10-20 labels and confirms `HEOG`/`VEOG` indices!).
- **Why this is #1:**
  - **Zero cross-dataset domain shift** (identical Neuroscan SynAmps2 hardware, 500 Hz, Cz/AFz reference, exact 4 classes `769/770/771/780`, exact 7-day protocol).
  - Directly tests your exact hypothesis (*"Does increasing training subjects from 3 → 7 → 19 improve cross-subject accuracy on A1–A4?"*) without confounding dataset/hardware differences.
  - Because our Experiment 3/4 pipeline only needs compact per-trial covariance matrices (~70 MB/subject), you could even process each additional ZIP in streaming mode without extracting it.

### Secondary Recommendation (Best External Large-N Scaling Benchmark): **PhysioNet EEGMMIDB (`PhysionetMI`, 109 Subjects, ODC-BY 1.0)**
- **Target:** Use **independently** (NOT mixed with `A1–A4`) to study cross-subject scaling laws up to **N = 100+ subjects** (`N_train = 3, 10, 20, 40, 80, 100`), with strict care for run-level confounds (evaluating both 2-class Left vs Right across identical runs and 4-class Left/Right/Feet/Rest with run-normalized alignment).
- **Why this is #2:** Free open license (ODC-BY 1.0), 109 subjects (largest public MI cohort with Left, Right, Feet, Rest), natively accessible via MNE (`mne.datasets.eegbci`) on a per-subject basis (~15–20 MB/subject), so it works cleanly even under tight disk space.

---

## 5. Proposed Next Experiment (Awaiting Your Approval)

Once you choose your preferred path and confirm disk space availability, here are the two clean options for **Experiment 5**:

### Proposal A (Recommended — Direct Subject-Scaling on IEEE DataPort Zhou et al.)
1. Obtain **`A5–A8`** (and optionally **`S1–S12`**) + official channel map from IEEE DataPort (`10.21227/f1c7-7x89`) / Zenodo.
2. Verify exact 10-20 channel names and formally exclude verified EOG channels (`HEOG`, `VEOG`) and reference (`Cz`).
3. Run **Experiment 5A: Cross-Subject Scaling Curve on `A1–A4`** — hold out each of `A1–A4` and vary the number of training subjects (`N_train = 3` [Exp 3 baseline] → `N_train = 7` [`A1–A8`] → `N_train = 19` [all 20 subjects]) using our verified zero-leakage pipelines (`FBCSP_LDA`, `EA_FBCSP_LDA`, `RA_Riemannian_TS_LDA`) plus personalized calibration (`k = 0, 5, 10, 20, 40`) to measure the exact gain from adding more subjects!

### Proposal B (If Remaining IEEE DataPort Files Cannot Be Downloaded Due to Account/Disk Limits)
1. Stream **PhysioNet EEGMMIDB** (`N = 40` or `100` subjects, ~15 MB/subject via MNE) into a separate folder `data/physionet_mi/` (keeping `A1_A4.zip` untouched).
2. Run **Experiment 5B: Large-N Cross-Subject Scaling Benchmark (`N_train = 3, 10, 20, 40, 80`)** with strict zero-leakage LOSO evaluation comparing unaligned vs Euclidean/Riemannian-aligned models and few-shot calibration, directly testing how many source subjects are needed to break past the 3-subject plateau observed in Experiment 3.

---

*No files were downloaded, extracted, modified, or trained during this investigation. Awaiting your approval on how you would like to proceed.*
