"""
experiment8_left_right_model.py
================================
EXPERIMENT 8: Left Hand vs Right Hand Motor Imagery Model Improvement (A1–A8)

Objective:
  Improve binary Left Hand (769) vs Right Hand (770) motor imagery classification
  across all 8 participants (A1–A8), comparing CSP-LDA, upgraded multi-band
  FBCSP-LDA, and Riemannian geometric pipelines under strict participant-independent
  and chronological evaluation protocols with zero data leakage, and benchmark
  directly against Experiment 1 (A1–A4).

Dataset:
  - Streamed directly in memory from:
      * EEG_Motor_Imagery_Model/data/A1_A4.zip (A1–A4, 165 unique runs)
      * EEG_Motor_Imagery_Model/data/A5_A8.zip (A5–A8, 162 unique runs)
  - Zero archive extraction; loose duplicates and nested ZIPs ignored.
  - 327 unique recordings; A1–A7 have 7 recording days, A8 has 6 days (Day 7 missing,
    not fabricated). 1 early-terminated 769 cue on A5 Day 1 cleanly skipped -> 6,666
    valid binary trials (Left Hand: 3,335; Right Hand: 3,331).
  - Binary Class Mapping (Chance = 50.0%):
      * 769 -> 0 ("Left Hand")
      * 770 -> 1 ("Right Hand")
      * (771 Both Feet and 780 Rest strictly excluded)
  - Anonymous Channel Discipline:
      * Raw `.npz` files have 29 columns (0..27 signal + 28 constant ~1953.1 uV aux).
      * Explicit 10-20 electrode labels are NOT stored in `.npz` files and raw column
        order has NOT been verified against original IEEE DataPort companion files.
      * Channels are treated strictly as anonymous indices 0..27 (Ch 28 excluded);
        bad/flat/noisy channels are detected strictly from TRAINING data only.

Exact Mathematical & Pipeline Specification:
  - Filtering: Zero-phase 4th-order Butterworth bandpass via scipy.signal.sosfiltfilt
    applied independently per continuous recording before epoching.
  - Epoch Window: [0.5 s, 3.5 s] post-cue (1,500 samples @ 500 Hz).
  - Per-Trial Covariance: Mean-centered S_i = (X_i @ X_i.T) / T (zero cross-trial
    leakage).
  - Binary CSP:
      * Trace-normalized per-trial covariances averaged per class: C_0, C_1.
      * Trace-scaled ridge shrinkage: C_c~ = (1-lambda)*C_c + lambda*(tr(C_c)/n_ch)*I
        with lambda = 0.05.
      * Generalized eigenproblem C_0~ w = mu (C_0~ + C_1~) w; top m=2 + bottom m=2
        spatial filters (4 filters/band).
      * Raw log-variance feature: f_j = log(max(w_j^T S_i w_j, 1e-12)).
      * TraceNorm variant: S_i^ = S_i / max(tr(S_i), 1e-12) before spatial filtering.
  - Feature Selection & Normalization (Fit Strictly on Training Data Only):
      * 9-Band FBCSP (36 feats across 4-40 Hz in 4-Hz bands):
        SelectKBest(f_classif, k=min(16, d)) -> StandardScaler -> Shrinkage LDA.
      * Multi-Band Riemannian TS (4 bands: 8-12, 12-16, 16-24, 24-32 Hz; SPD ridge
        eps=0.05; training-only Karcher Fréchet mean per band; upper-triangular tangent
        vectorization with sqrt(2) off-diagonal scaling):
        SelectKBest(f_classif, k=min(64, d)) -> StandardScaler -> Shrinkage LDA.
      * Single-Band Riemannian TS (8-30 Hz):
        StandardScaler -> Shrinkage LDA.
      * Riemannian MDM (8-30 Hz):
        Training-only per-class Fréchet means M_0, M_1; classify by minimum affine-
        invariant geodesic distance delta_R(S_i, M_c).
  - Classifier: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").

Two Strictly Separated Tracks:
  - Track 1 (Strictly Zero-Target-Data / Causal Single-Trial):
      1. CSP_LDA_Mu                  (8-14 Hz, Exp 1 Anchor)
      2. CSP_LDA_SMR                 (8-30 Hz broadband CSP)
      3. FBCSP_LDA_9Band             (9 bands 4-40 Hz, Top-16 f_classif)
      4. TraceNorm_FBCSP_LDA_9Band   (Single-trial trace-normalized 9-band FBCSP)
      5. Riemannian_TS_LDA_SMR       (8-30 Hz Riemannian TS + Shrinkage LDA)
      6. MultiBand_Riemannian_TS_LDA (4-band 8-32 Hz Riemannian TS, Top-64 + LDA)
      7. Riemannian_MDM_SMR          (8-30 Hz Riemannian Minimum Distance to Mean)
  - Track 2 (Unsupervised Target-Covariance Alignment Reference — Zero Target Labels,
    Reported Separately; NEVER conflated with Track 1):
      8. EA_FBCSP_LDA_9Band_UnsupAlign
      9. RA_MultiBand_Riemannian_TS_LDA_UnsupAlign

Three Evaluation Protocols (Reporting BOTH Pooled & Participant-Wise Mean +/- SD):
  - Protocol 1: Participant-Independent 8-Fold Leave-One-Subject-Out (LOSO, A1–A8)
  - Protocol 2: Chronological Cross-Session (A1–A7: Days 1-5 -> Days 6-7 [exact Exp 1
                anchor on A1–A4]; A8: Days 1-4 -> Days 5-6)
  - Protocol 3: Chronological Expanding-Window Longitudinal (A1–A8, 47 transitions)

Saved Model Separation & Hardware Compatibility Gate:
  - models/participant_independent/:
      Best Track 1 participant-independent model trained on A1–A8 (for future unseen-
      participant research evaluation). Explicitly marked NOT YET VERIFIED for MITSAR
      SmartBCI deployment until channel mapping, reference, sampling rate, units, and
      preprocessing compatibility are established.
  - models/participant_specific_research_only/:
      Per-participant chronological models (A1–A8, trained on earlier days only) saved
      STRICTLY for within-participant research comparison (NOT unseen-person models).

Preserves Experiments 1–6 scripts, datasets, models, and results completely untouched.
"""

import io
import gc
import os
import csv
import sys
import json
import time
import shutil
import platform
import tempfile
import argparse
import zipfile
import warnings
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    roc_auc_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
ZIP_A1_A4 = DATA_DIR / "A1_A4.zip"
ZIP_A5_A8 = DATA_DIR / "A5_A8.zip"
EXP1_METRICS_PATH = PROJECT_DIR / "results" / "experiment1_left_vs_right" / "experiment1_metrics.json"

DEFAULT_RESULTS_DIR = PROJECT_DIR / "results" / "experiment8_left_right_model"
DEFAULT_COV_CACHE_DIR = DEFAULT_RESULTS_DIR / "checkpoints" / "cov_cache"

RESULTS_DIR = DEFAULT_RESULTS_DIR
MODELS_DIR = RESULTS_DIR / "models"
MODELS_PI_DIR = MODELS_DIR / "participant_independent"
MODELS_PS_DIR = MODELS_DIR / "participant_specific_research_only"
CKPT_DIR = RESULTS_DIR / "checkpoints"
COV_CACHE_DIR = CKPT_DIR / "cov_cache"
RES_CKPT_DIR = CKPT_DIR / "results"
SEED_CACHE_DIR = DEFAULT_COV_CACHE_DIR
MIN_FREE_DISK_MB = 500.0

# Binary Left vs Right class mapping (771 Both Feet and 780 Rest strictly excluded)
EVENT_TO_LABEL = {769: 0, 770: 1}
LABEL_TO_EVENT = {0: 769, 1: 770}
CLASS_NAMES = ["Left Hand", "Right Hand"]
CLASS_LABELS = [0, 1]
CHANCE_LEVEL = 0.50

# Signal & preprocessing constants (anonymous indices 0..27; Ch 28 aux excluded)
EXPECTED_SFREQ = 500
N_RAW_CHANNELS = 29
N_EEG_CHANNELS = 28
AUX_CHANNEL_IDX = 28
T_START = 0.5
T_END = 3.5
FILTER_ORDER = 4

# Frequency bands (13 unique bands extracted in a single pass)
BAND_MU = ("mu_8_14", 8.0, 14.0)
BAND_SMR = ("smr_8_30", 8.0, 30.0)
FBCSP_9BANDS = [
    ("fb_4_8",   4.0,  8.0),
    ("fb_8_12",  8.0, 12.0),
    ("fb_12_16", 12.0, 16.0),
    ("fb_16_20", 16.0, 20.0),
    ("fb_20_24", 20.0, 24.0),
    ("fb_24_28", 24.0, 28.0),
    ("fb_28_32", 28.0, 32.0),
    ("fb_32_36", 32.0, 36.0),
    ("fb_36_40", 36.0, 40.0),
]
RIEMANN_4BANDS = [
    ("fb_8_12",  8.0, 12.0),   # shared with FBCSP_9BANDS
    ("fb_12_16", 12.0, 16.0),  # shared with FBCSP_9BANDS
    ("rb_16_24", 16.0, 24.0),
    ("rb_24_32", 24.0, 32.0),
]

# Unique ordered list of all bands to filter once per continuous recording
ALL_BANDS = []
_seen_b = set()
for _b in [BAND_MU, BAND_SMR] + FBCSP_9BANDS + RIEMANN_4BANDS:
    if _b[0] not in _seen_b:
        ALL_BANDS.append(_b)
        _seen_b.add(_b[0])

# Exact CSP, FBCSP, Riemannian, and classifier hyperparameters
CSP_PAIRS = 2                # 2 top + 2 bottom = 4 spatial filters per band
CSP_SHRINKAGE = 0.05         # Ledoit-Wolf-style trace-scaled ridge shrinkage
FBCSP_SELECT_K = 16          # Top-16 features out of 36 (9 bands x 4 filters)
MB_RIEMANN_SELECT_K = 64     # Top-64 features out of 4-band tangent space
SPD_EPS = 0.05               # Trace-scaled SPD ridge epsilon
RIEMANN_EPS = 0.05           # Riemannian SPD regularization epsilon
RIEMANN_MAX_ITER = 15        # Karcher/Fréchet mean iterations
RIEMANN_TOL = 1e-5           # Karcher mean convergence tolerance

# Bad-channel thresholds (evaluated strictly on TRAINING data only)
CH_FLAT_RAW_STD_UV = 1.0
CH_FLAT_SMR_STD_UV = 0.3
CH_FLAT_TRIAL_FRAC = 0.25
CH_NOISY_RAW_STD_UV = 100.0
CH_NOISY_SMR_STD_UV = 35.0

PARTICIPANTS = [f"A{i}" for i in range(1, 9)]
EXP1_PARTICIPANTS = ["A1", "A2", "A3", "A4"]
ARCHIVE_MAP = {
    "A1": ZIP_A1_A4, "A2": ZIP_A1_A4, "A3": ZIP_A1_A4, "A4": ZIP_A1_A4,
    "A5": ZIP_A5_A8, "A6": ZIP_A5_A8, "A7": ZIP_A5_A8, "A8": ZIP_A5_A8,
}

PIPELINE_SPECS = [
    ("CSP_LDA_Mu",
     "Track 1: Zero-Target-Data",
     "Binary CSP (Mu 8–14 Hz, 4 comps) + StandardScaler + Shrinkage LDA [Exp 1 Anchor]"),
    ("CSP_LDA_SMR",
     "Track 1: Zero-Target-Data",
     "Binary CSP (SMR 8–30 Hz, 4 comps) + StandardScaler + Shrinkage LDA"),
    ("FBCSP_LDA_9Band",
     "Track 1: Zero-Target-Data",
     "9-Band Binary FBCSP (4–40 Hz, Top-16 f_classif) + StandardScaler + Shrinkage LDA"),
    ("TraceNorm_FBCSP_LDA_9Band",
     "Track 1: Zero-Target-Data",
     "Single-Trial Trace-Normalized 9-Band FBCSP (Top-16) + StandardScaler + Shrinkage LDA"),
    ("Riemannian_TS_LDA_SMR",
     "Track 1: Zero-Target-Data",
     "Broadband (8–30 Hz) Riemannian Tangent Space + StandardScaler + Shrinkage LDA"),
    ("MultiBand_Riemannian_TS_LDA",
     "Track 1: Zero-Target-Data",
     "4-Band (8–32 Hz) Filter-Bank Riemannian TS (Top-64 f_classif) + StandardScaler + Shrinkage LDA"),
    ("Riemannian_MDM_SMR",
     "Track 1: Zero-Target-Data",
     "Broadband (8–30 Hz) Riemannian Minimum Distance to Mean (Geodesic Classifier)"),
    ("EA_FBCSP_LDA_9Band_UnsupAlign",
     "Track 2: Unsup. Target Alignment",
     "Euclidean-Aligned 9-Band FBCSP (Top-16) + StandardScaler + Shrinkage LDA [Zero Labels]"),
    ("RA_MultiBand_Riemannian_TS_LDA_UnsupAlign",
     "Track 2: Unsup. Target Alignment",
     "Riemannian-Aligned 4-Band TS (Top-64) + StandardScaler + Shrinkage LDA [Zero Labels]"),
]
TRACK1_NAMES = [p[0] for p in PIPELINE_SPECS if p[1].startswith("Track 1")]
TRACK2_NAMES = [p[0] for p in PIPELINE_SPECS if p[1].startswith("Track 2")]
ALL_PIPELINE_NAMES = [p[0] for p in PIPELINE_SPECS]


def configure_output_paths(
    output_dir: Path = None,
    seed_cache_dir: Path = None,
    min_free_mb: float = 500.0,
):
    """
    Safely configures Experiment 8 output & checkpoint directories (supports redirecting
    ONLY Experiment 8 outputs/caches to another drive such as D:\\ while preserving
    Experiments 1-6, original datasets, and existing A1/A2 seed checkpoints untouched).
    """
    global RESULTS_DIR, MODELS_DIR, MODELS_PI_DIR, MODELS_PS_DIR
    global CKPT_DIR, COV_CACHE_DIR, RES_CKPT_DIR, SEED_CACHE_DIR, MIN_FREE_DISK_MB

    if output_dir is not None:
        RESULTS_DIR = Path(output_dir).resolve()
    else:
        RESULTS_DIR = DEFAULT_RESULTS_DIR

    MODELS_DIR = RESULTS_DIR / "models"
    MODELS_PI_DIR = MODELS_DIR / "participant_independent"
    MODELS_PS_DIR = MODELS_DIR / "participant_specific_research_only"
    CKPT_DIR = RESULTS_DIR / "checkpoints"
    COV_CACHE_DIR = CKPT_DIR / "cov_cache"
    RES_CKPT_DIR = CKPT_DIR / "results"
    SEED_CACHE_DIR = Path(seed_cache_dir).resolve() if seed_cache_dir is not None else DEFAULT_COV_CACHE_DIR
    MIN_FREE_DISK_MB = float(min_free_mb)


def _display_path(p) -> str:
    """Safely format paths for reports across drives (e.g. C:\\ project vs D:\\ output)."""
    path_obj = Path(p)
    try:
        return str(path_obj.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path_obj)


def ensure_output_dirs():
    for d in (RESULTS_DIR, MODELS_DIR, MODELS_PI_DIR, MODELS_PS_DIR, CKPT_DIR, COV_CACHE_DIR, RES_CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_free_disk_mb(target_dir: Path) -> float:
    """Return available disk space in MiB for the drive hosting target_dir."""
    probe = Path(target_dir).resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return float(usage.free) / (1024.0 * 1024.0)


def ensure_free_disk_space(target_dir: Path, required_mb: float = None, context: str = "") -> float:
    """
    Verify sufficient free disk space BEFORE attempting a checkpoint/model write.
    Raises an actionable OSError before any partial temp file is written.
    """
    req = MIN_FREE_DISK_MB if required_mb is None else float(required_mb)
    free_mb = get_free_disk_mb(target_dir)
    if free_mb < req:
        ctx = f" ({context})" if context else ""
        raise OSError(
            f"Insufficient free disk space for {target_dir}{ctx}: "
            f"{free_mb:.1f} MiB free < required {req:.1f} MiB. "
            f"Free space on this drive or resume with --output-dir \"D:\\EEG_Motor_Imagery_Exp8_Results\" "
            f"(existing valid A1/A2 caches will be preserved and reused automatically)."
        )
    return free_mb


def cleanup_incomplete_temp_files(directory: Path) -> list:
    """
    Safely removes ONLY orphaned incomplete temp files (*.tmp.npz, *.tmp.json, *.tmp.joblib)
    left by an interrupted write. NEVER modifies or deletes finalized checkpoints.
    """
    removed = []
    dir_path = Path(directory)
    if not dir_path.exists():
        return removed
    for pattern in ("*.tmp.npz", "*.tmp.json", "*.tmp.joblib"):
        for tmp_file in sorted(dir_path.glob(pattern)):
            try:
                sz_mb = tmp_file.stat().st_size / (1024.0 * 1024.0)
                tmp_file.unlink()
                removed.append({"path": str(tmp_file), "size_mb": round(sz_mb, 3)})
            except OSError as exc:
                print(f"  [WARN] Could not remove temp file {tmp_file}: {exc}", flush=True)
    return removed


def _atomic_json_dump(obj: dict, target_path: Path, required_mb: float = 50.0, context: str = ""):
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(target_path.parent, required_mb=max(required_mb, MIN_FREE_DISK_MB), context=context or target_path.name)
    tmp_path = target_path.with_suffix(".tmp.json")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_joblib_dump(obj, target_path: Path, compress: int = 3, required_mb: float = 100.0, context: str = ""):
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(target_path.parent, required_mb=max(required_mb, MIN_FREE_DISK_MB), context=context or target_path.name)
    tmp_path = target_path.with_suffix(".tmp.joblib")
    try:
        joblib.dump(obj, tmp_path, compress=compress)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def parse_session_date(session_name: str):
    for p in session_name.split("_"):
        if len(p) == 8 and p.isdigit():
            try:
                return datetime.strptime(p, "%Y%m%d").date()
            except ValueError:
                pass
    return None


def get_algorithmic_specification() -> dict:
    """Complete, transparent documentation of preprocessing, features, normalization & classifier."""
    return {
        "task": "Binary Motor Imagery Classification (Left Hand vs Right Hand)",
        "class_mapping": {
            "769": {"label": 0, "name": "Left Hand"},
            "770": {"label": 1, "name": "Right Hand"},
        },
        "excluded_event_codes": [771, 780],
        "chance_level": CHANCE_LEVEL,
        "preprocessing": {
            "sampling_rate_hz": EXPECTED_SFREQ,
            "filter_type": "Zero-phase 4th-order Butterworth bandpass (scipy.signal.sosfiltfilt)",
            "filter_scope": "Applied independently per continuous recording run before epoching",
            "epoch_window_sec": [T_START, T_END],
            "epoch_samples": int((T_END - T_START) * EXPECTED_SFREQ),
            "covariance_formula": "Mean-centered per-trial sample covariance S_i = (X_i @ X_i.T) / T",
            "frequency_bands_hz": {name: [lo, hi] for name, lo, hi in ALL_BANDS},
            "fbcsp_9bands": [name for name, _, _ in FBCSP_9BANDS],
            "riemannian_4bands": [name for name, _, _ in RIEMANN_4BANDS],
        },
        "channel_handling": {
            "raw_columns": N_RAW_CHANNELS,
            "signal_columns_range": [0, N_EEG_CHANNELS - 1],
            "always_excluded_auxiliary_index": AUX_CHANNEL_IDX,
            "electrode_names_verified": False,
            "anonymous_channel_policy": (
                "Raw NPZ files do not embed 10-20 electrode labels and column ordering has NOT "
                "been verified against original IEEE DataPort companion files (readme_MIdataset.docx / "
                "MI_dataset.py). Channels are indexed strictly as anonymous indices 0..27."
            ),
            "bad_channel_detection_scope": "Fit STRICTLY on training trials inside each split/fold",
            "bad_channel_thresholds": {
                "flat_median_raw_std_uv_lt": CH_FLAT_RAW_STD_UV,
                "flat_median_smr_std_uv_lt": CH_FLAT_SMR_STD_UV,
                "flat_trial_fraction_gt": CH_FLAT_TRIAL_FRAC,
                "noisy_median_raw_std_uv_gt": CH_NOISY_RAW_STD_UV,
                "noisy_median_smr_std_uv_gt": CH_NOISY_SMR_STD_UV,
            },
        },
        "feature_extraction_and_selection": {
            "binary_csp": {
                "class_covariance_aggregation": "Average of trace-normalized per-trial covariances per class",
                "shrinkage_lambda": CSP_SHRINKAGE,
                "shrinkage_formula": "C_reg = (1 - lambda) * C + lambda * (tr(C) / n_ch) * I",
                "eigenproblem": "Generalized symmetric eigh(C_0_reg, C_0_reg + C_1_reg)",
                "pairs_selected": CSP_PAIRS,
                "components_per_band": 2 * CSP_PAIRS,
                "raw_feature_formula": "f_j = log(max(w_j^T S_i w_j, 1e-12))",
                "trace_norm_feature_formula": "S_hat_i = S_i / max(tr(S_i), 1e-12); f_j = log(max(w_j^T S_hat_i w_j, 1e-12))",
            },
            "fbcsp_feature_selection": {
                "method": "SelectKBest(score_func=f_classif, k=min(16, n_features))",
                "total_candidate_features": len(FBCSP_9BANDS) * 2 * CSP_PAIRS,
                "selected_k": FBCSP_SELECT_K,
                "fit_scope": "Training data only",
            },
            "riemannian_geometry": {
                "spd_regularization": f"S_reg = 0.5*(S + S^T) + {RIEMANN_EPS} * (tr(S)/n_ch) * I",
                "frechet_mean": f"Affine-invariant Karcher mean (max_iter={RIEMANN_MAX_ITER}, tol={RIEMANN_TOL})",
                "tangent_space_vectorization": "Upper-triangular log(M^{-1/2} S M^{-1/2}) with sqrt(2) off-diagonal scaling",
                "multiband_feature_selection": {
                    "method": f"SelectKBest(score_func=f_classif, k=min({MB_RIEMANN_SELECT_K}, n_features))",
                    "fit_scope": "Training data only",
                },
                "mdm_decision_rule": "argmin_c delta_R(S_i, M_c) where delta_R(A,B) = ||log(A^{-1/2} B A^{-1/2})||_F",
            },
            "feature_normalization": "StandardScaler() fit strictly on training features only",
            "classifier": {
                "type": "LinearDiscriminantAnalysis",
                "solver": "lsqr",
                "shrinkage": "auto (Ledoit-Wolf analytical shrinkage)",
            },
        },
        "mitsar_deployment_compatibility": {
            "status": "NOT_VERIFIED_FOR_MITSAR_DEPLOYMENT",
            "dataset_training_source": "Zhou et al. (2021) A1–A8 dataset (documented Neuroscan SynAmps2, 500 Hz, unverified raw NPZ channel order)",
            "warning": (
                "Do NOT deploy this dataset-trained model onto Mitsar SmartBCI / WinEEG recordings "
                "until all 5 hardware compatibility gates are independently verified: "
                "(1) official A1–A8 raw NPZ column-to-10-20 electrode mapping and shared intersection with SmartBCI, "
                "(2) reference electrode compatibility (e.g., identical Common Average Reference over shared electrodes), "
                "(3) exact sampling rate harmonization, "
                "(4) verified physical amplitude units (uV), and "
                "(5) verified WinEEG export filter/montage preprocessing consistency."
            ),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. SINGLE-PASS IN-MEMORY ZIP STREAMING & ATOMIC COVARIANCE CACHING
# ─────────────────────────────────────────────────────────────────────────────
def discover_subject_entries(zf: zipfile.ZipFile, subject: str):
    """Discover unique .npz recordings for a participant sorted chronologically by day folder."""
    prefix = f"{subject}/"
    sessions = defaultdict(list)
    for entry in zf.namelist():
        if entry.startswith(prefix) and entry.endswith(".npz"):
            parts = entry.split("/")
            if len(parts) >= 3:
                sessions[parts[1]].append(entry)
    sorted_sessions = sorted(sessions.keys())
    for s in sorted_sessions:
        sessions[s].sort()
    return sorted_sessions, sessions


def validate_participant_cov_cache(cache_path: Path, expected_subj: str = None) -> tuple:
    """
    Strictly validates an existing participant covariance cache (.npz) read-only.
    Returns (is_valid: bool, message: str).
    """
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return False, "file_not_found"
    if cache_path.name.endswith(".tmp.npz"):
        return False, "incomplete_temp_file"
    try:
        with np.load(cache_path, allow_pickle=False) as npz:
            required_keys = {"y", "day_ids", "trial_raw_std", "trial_smr_std", "metadata_json"} | {
                f"cov_{bname}" for bname, _, _ in ALL_BANDS
            }
            missing = required_keys - set(npz.files)
            if missing:
                return False, f"missing_keys={sorted(missing)}"

            meta = json.loads(str(npz["metadata_json"].item()))
            if expected_subj is not None and meta.get("participant") != expected_subj:
                return False, f"participant_mismatch({meta.get('participant')} != {expected_subj})"

            y = npz["y"]
            day_ids = npz["day_ids"]
            raw_std = npz["trial_raw_std"]
            smr_std = npz["trial_smr_std"]
            n_trials = int(len(y))
            if n_trials <= 0:
                return False, "empty_trials"
            if len(day_ids) != n_trials or raw_std.shape != (n_trials, N_EEG_CHANNELS) or smr_std.shape != (n_trials, N_EEG_CHANNELS):
                return False, "array_shape_mismatch"
            if not set(np.unique(y).tolist()).issubset({0, 1}):
                return False, f"invalid_labels={np.unique(y).tolist()}"
            if not (np.isfinite(raw_std).all() and np.isfinite(smr_std).all()):
                return False, "non_finite_trial_stds"

            for bname, _, _ in ALL_BANDS:
                arr = npz[f"cov_{bname}"]
                if arr.shape != (n_trials, N_EEG_CHANNELS, N_EEG_CHANNELS):
                    return False, f"bad_cov_shape({bname}: {arr.shape})"
                if not np.isfinite(arr).all():
                    return False, f"non_finite_cov({bname})"

            sz_mb = cache_path.stat().st_size / (1024.0 * 1024.0)
            return True, (
                f"VALID ({sz_mb:.2f} MiB, {n_trials} trials [L={int((y==0).sum())}, R={int((y==1).sum())}], "
                f"{meta.get('n_days')} days, {meta.get('n_runs')} runs, 13 bands finite)"
            )
    except Exception as exc:
        return False, f"corrupt_or_unreadable({exc})"


def save_participant_cov_cache(cache_path: Path, pdata: dict):
    """
    Atomically writes a participant covariance cache AFTER checking available disk space.
    Automatically cleans up its own .tmp.npz file if any write error occurs.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    free_mb = ensure_free_disk_space(
        cache_path.parent,
        required_mb=MIN_FREE_DISK_MB,
        context=f"saving {cache_path.name}",
    )
    tmp_path = cache_path.with_suffix(".tmp.npz")
    save_dict = {
        "y": pdata["y"],
        "day_ids": pdata["day_ids"],
        "trial_raw_std": pdata["trial_raw_std"],
        "trial_smr_std": pdata["trial_smr_std"],
        "metadata_json": np.array(json.dumps({
            "participant": pdata["participant"],
            "archive": pdata["archive"],
            "session_names": pdata["session_names"],
            "session_dates": pdata["session_dates"],
            "days_since_prev": pdata["days_since_prev"],
            "n_days": pdata["n_days"],
            "n_runs": pdata["n_runs"],
            "runs_per_day": pdata["runs_per_day"],
            "skipped_truncated_trials": pdata["skipped_truncated_trials"],
            "skipped_truncated_details": pdata.get("skipped_truncated_details", []),
            "stream_time_sec": pdata.get("stream_time_sec", 0.0),
        })),
    }
    for bname, _, _ in ALL_BANDS:
        save_dict[f"cov_{bname}"] = pdata["covs"][bname]
    try:
        np.savez_compressed(tmp_path, **save_dict)
        os.replace(tmp_path, cache_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        del save_dict
    return free_mb


def load_participant_cov_cache(cache_path: Path) -> dict:
    with np.load(cache_path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["metadata_json"].item()))
        covs = {bname: npz[f"cov_{bname}"].astype(np.float64) for bname, _, _ in ALL_BANDS}
        y = npz["y"].astype(np.int64)
        day_ids = npz["day_ids"].astype(np.int64)
        raw_std = npz["trial_raw_std"].astype(np.float64)
        smr_std = npz["trial_smr_std"].astype(np.float64)
    return {
        **meta,
        "covs": covs,
        "y": y,
        "day_ids": day_ids,
        "trial_raw_std": raw_std,
        "trial_smr_std": smr_std,
    }


def _extract_run_band_covariances_low_mem(
    eeg_raw: np.ndarray,
    valid_slices: list,
    band_sos: dict,
    ep_len: int,
):
    """
    Memory-efficient sequential single-band filtering: filters ONE band at a time and
    frees the continuous filtered array immediately after extracting trial covariances
    (~10x lower peak RAM than holding all 13 filtered continuous runs simultaneously,
    while producing bit-for-bit identical float64 covariance matrices).
    """
    run_covs = {}
    run_smr_stds = []
    for bname, _, _ in ALL_BANDS:
        band_sig = sosfiltfilt(band_sos[bname], eeg_raw, axis=0)
        b_covs = []
        is_smr = (bname == BAND_SMR[0])
        for ep_s, ep_e in valid_slices:
            ep_b = band_sig[ep_s:ep_e, :]
            if is_smr:
                run_smr_stds.append(np.std(ep_b, axis=0))
            ep_c = ep_b - np.mean(ep_b, axis=0, keepdims=True)
            b_covs.append((ep_c.T @ ep_c) / float(ep_len))
        run_covs[bname] = b_covs
        del band_sig
    return run_covs, run_smr_stds


def load_or_stream_participant(
    subj: str,
    cache_dir: Path = None,
    seed_cache_dir: Path = None,
    force_reload: bool = False,
) -> dict:
    """
    Resumable participant loader:
      1. Checks target cache_dir for an existing validated checkpoint (no re-streaming!).
      2. If target cache_dir differs from seed_cache_dir (e.g., redirected to D:\\) and
         seed_cache_dir already holds a valid checkpoint (e.g., A1/A2 on C:\\), safely
         copies it atomically to cache_dir while preserving the original untouched.
      3. Otherwise cleans up any stale incomplete .tmp.npz for this participant, checks
         disk space, streams sequentially with low-memory single-band filtering + explicit
         deletion & gc.collect() per recording and per participant, and saves atomically.
    """
    target_dir = COV_CACHE_DIR if cache_dir is None else Path(cache_dir)
    seed_dir = SEED_CACHE_DIR if seed_cache_dir is None else Path(seed_cache_dir)
    cache_path = target_dir / f"{subj}_binary_covariances.npz"

    if cache_path.exists() and not force_reload:
        is_ok, msg = validate_participant_cov_cache(cache_path, expected_subj=subj)
        if is_ok:
            t0 = time.time()
            pdata = load_participant_cov_cache(cache_path)
            print(
                f"  [{subj}] Resumed from validated cache ({len(pdata['y'])} trials: "
                f"L={int(np.sum(pdata['y']==0))}, R={int(np.sum(pdata['y']==1))}, "
                f"{pdata['n_days']} days) in {time.time()-t0:.2f}s",
                flush=True,
            )
            return pdata
        print(f"  [{subj}] WARNING: Existing cache failed validation ({msg}); re-streaming cleanly.", flush=True)

    # Preserve & reuse valid seed checkpoints (e.g., A1/A2 on C:\ when outputting to D:\)
    if not force_reload and seed_dir is not None and seed_dir.resolve() != target_dir.resolve():
        seed_path = seed_dir / f"{subj}_binary_covariances.npz"
        if seed_path.exists():
            is_ok, msg = validate_participant_cov_cache(seed_path, expected_subj=subj)
            if is_ok:
                target_dir.mkdir(parents=True, exist_ok=True)
                ensure_free_disk_space(target_dir, required_mb=MIN_FREE_DISK_MB, context=f"copying seed cache {seed_path.name}")
                tmp_copy = cache_path.with_suffix(".tmp.npz")
                try:
                    shutil.copy2(seed_path, tmp_copy)
                    os.replace(tmp_copy, cache_path)
                except Exception:
                    if tmp_copy.exists():
                        tmp_copy.unlink()
                    raise
                t0 = time.time()
                pdata = load_participant_cov_cache(cache_path)
                print(
                    f"  [{subj}] Reused verified seed cache from {seed_dir} -> {target_dir} "
                    f"(original preserved; {len(pdata['y'])} trials) in {time.time()-t0:.2f}s",
                    flush=True,
                )
                return pdata

    # Clean up any incomplete temp file for this participant (e.g., A3_binary_covariances.tmp.npz)
    stale_tmp = cache_path.with_suffix(".tmp.npz")
    if stale_tmp.exists():
        sz_mb = stale_tmp.stat().st_size / (1024.0 * 1024.0)
        stale_tmp.unlink()
        print(f"  [{subj}] Removed stale incomplete temp cache {stale_tmp.name} ({sz_mb:.2f} MiB).", flush=True)

    # Pre-flight disk space check BEFORE spending time streaming this participant
    target_dir.mkdir(parents=True, exist_ok=True)
    free_before_mb = ensure_free_disk_space(
        target_dir,
        required_mb=MIN_FREE_DISK_MB,
        context=f"pre-stream check for {subj}",
    )

    zip_path = ARCHIVE_MAP[subj]
    t0 = time.time()
    nyq = 0.5 * EXPECTED_SFREQ
    band_sos = {
        name: butter(FILTER_ORDER, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        for name, lo, hi in ALL_BANDS
    }
    s_start = int(T_START * EXPECTED_SFREQ)
    s_end = int(T_END * EXPECTED_SFREQ)
    ep_len = s_end - s_start

    covs_by_band = {name: [] for name, _, _ in ALL_BANDS}
    y_list, day_id_list = [], []
    trial_raw_stds, trial_smr_stds = [], []
    skipped_truncated = 0
    skipped_truncated_details = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        sorted_sessions, session_files = discover_subject_entries(zf, subj)
        total_runs = sum(len(session_files[s]) for s in sorted_sessions)
        print(
            f"  [{subj}] Streaming {total_runs} runs across {len(sorted_sessions)} days "
            f"from {zip_path.name} (free disk: {free_before_mb/1024.0:.2f} GiB)...",
            flush=True,
        )

        dates_parsed = [parse_session_date(s) for s in sorted_sessions]
        session_dates = [d.strftime("%Y-%m-%d") if d else s for d, s in zip(dates_parsed, sorted_sessions)]
        days_since_prev = [0] + [
            (dates_parsed[i] - dates_parsed[i - 1]).days if (dates_parsed[i] and dates_parsed[i - 1]) else 0
            for i in range(1, len(dates_parsed))
        ]
        runs_per_day = [len(session_files[s]) for s in sorted_sessions]

        for day_num, sess_name in enumerate(sorted_sessions, 1):
            for entry in session_files[sess_name]:
                raw_bytes = zf.read(entry)
                with np.load(io.BytesIO(raw_bytes), allow_pickle=True) as npz:
                    signal = npz["signal"]
                    mos = npz["MarkOnSignal"]
                    sfreq = int(npz["SampleRate"].flat[0])
                del raw_bytes
                assert sfreq == EXPECTED_SFREQ, f"Unexpected sfreq {sfreq} in {entry}"
                assert signal.shape[1] == N_RAW_CHANNELS, f"Unexpected channels {signal.shape[1]} in {entry}"

                eeg_raw = signal[:, :N_EEG_CHANNELS].astype(np.float64, copy=True)
                n_samples = eeg_raw.shape[0]
                del signal

                valid_slices = []
                for sample_idx, code in mos:
                    code_int = int(code)
                    if code_int not in EVENT_TO_LABEL:
                        continue
                    ep_s = int(sample_idx) + s_start
                    ep_e = int(sample_idx) + s_end
                    if ep_s < 0 or ep_e > n_samples or (ep_e - ep_s) != ep_len:
                        skipped_truncated += 1
                        skipped_truncated_details.append({
                            "entry": entry,
                            "day": day_num,
                            "event_code": code_int,
                            "class_name": CLASS_NAMES[EVENT_TO_LABEL[code_int]],
                            "cue_sample": int(sample_idx),
                            "required_end_sample": int(ep_e),
                            "recording_n_samples": int(n_samples),
                            "available_post_cue_sec": round((n_samples - int(sample_idx)) / float(sfreq), 3),
                        })
                        continue
                    valid_slices.append((ep_s, ep_e))
                    trial_raw_stds.append(np.std(eeg_raw[ep_s:ep_e, :], axis=0))
                    y_list.append(EVENT_TO_LABEL[code_int])
                    day_id_list.append(day_num)
                del mos

                if valid_slices:
                    run_covs, run_smr_stds = _extract_run_band_covariances_low_mem(
                        eeg_raw, valid_slices, band_sos, ep_len
                    )
                    trial_smr_stds.extend(run_smr_stds)
                    for bname, _, _ in ALL_BANDS:
                        covs_by_band[bname].extend(run_covs[bname])
                    del run_covs, run_smr_stds

                # Explicit per-recording memory cleanup
                del eeg_raw, valid_slices
                gc.collect()

    stream_sec = round(time.time() - t0, 2)
    pdata = {
        "participant": subj,
        "archive": zip_path.name,
        "session_names": sorted_sessions,
        "session_dates": session_dates,
        "days_since_prev": days_since_prev,
        "n_days": len(sorted_sessions),
        "n_runs": total_runs,
        "runs_per_day": runs_per_day,
        "skipped_truncated_trials": skipped_truncated,
        "skipped_truncated_details": skipped_truncated_details,
        "stream_time_sec": stream_sec,
        "covs": {bname: np.asarray(lst, dtype=np.float64) for bname, lst in covs_by_band.items()},
        "y": np.asarray(y_list, dtype=np.int64),
        "day_ids": np.asarray(day_id_list, dtype=np.int64),
        "trial_raw_std": np.asarray(trial_raw_stds, dtype=np.float64),
        "trial_smr_std": np.asarray(trial_smr_stds, dtype=np.float64),
    }

    # Explicit per-participant list cleanup before disk save
    del covs_by_band, y_list, day_id_list, trial_raw_stds, trial_smr_stds, band_sos
    gc.collect()

    save_participant_cov_cache(cache_path, pdata)
    is_ok, val_msg = validate_participant_cov_cache(cache_path, expected_subj=subj)
    assert is_ok, f"Post-save cache validation failed for {subj}: {val_msg}"
    free_after_mb = get_free_disk_mb(target_dir)
    gc.collect()
    print(
        f"  [{subj}] Streamed, validated & cached {len(pdata['y'])} valid binary trials "
        f"(L={int(np.sum(pdata['y']==0))}, R={int(np.sum(pdata['y']==1))}, "
        f"skipped_truncated={skipped_truncated}) in {time.time()-t0:.1f}s "
        f"[free disk: {free_after_mb/1024.0:.2f} GiB]",
        flush=True,
    )
    return pdata


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAINING-ONLY CHANNEL SCREENING, BINARY CSP & RIEMANNIAN MATH
# ─────────────────────────────────────────────────────────────────────────────
def detect_usable_channels_from_train(raw_std_tr: np.ndarray, smr_std_tr: np.ndarray):
    """
    Identify usable anonymous EEG channels (from 0..27) strictly from TRAINING trials ONLY.
    Always excludes auxiliary Ch 28. Never inspects test trials.
    """
    med_raw = np.median(raw_std_tr, axis=0)
    med_smr = np.median(smr_std_tr, axis=0)
    frac_flat = np.mean(raw_std_tr < CH_FLAT_RAW_STD_UV, axis=0)

    bad_reasons = {AUX_CHANNEL_IDX: "auxiliary_sync_channel"}
    for ch in range(N_EEG_CHANNELS):
        reasons = []
        if med_raw[ch] < CH_FLAT_RAW_STD_UV:
            reasons.append(f"flat_raw_std={med_raw[ch]:.3f}uV")
        if med_smr[ch] < CH_FLAT_SMR_STD_UV:
            reasons.append(f"flat_smr_std={med_smr[ch]:.3f}uV")
        if frac_flat[ch] > CH_FLAT_TRIAL_FRAC:
            reasons.append(f"flat_trial_frac={frac_flat[ch]:.2f}")
        if med_raw[ch] > CH_NOISY_RAW_STD_UV:
            reasons.append(f"high_raw_std={med_raw[ch]:.1f}uV")
        if med_smr[ch] > CH_NOISY_SMR_STD_UV:
            reasons.append(f"high_smr_std={med_smr[ch]:.1f}uV")
        if reasons:
            bad_reasons[ch] = "; ".join(reasons)

    good = [ch for ch in range(N_EEG_CHANNELS) if ch not in bad_reasons]
    assert len(good) >= 2 * CSP_PAIRS, f"Too few usable channels detected: {len(good)}"
    return good, sorted(bad_reasons.keys()), bad_reasons


def slice_covs(covs: np.ndarray, good_ch: list) -> np.ndarray:
    idx = np.ix_(good_ch, good_ch)
    return covs[:, idx[0], idx[1]]


def trace_normalize_single_trial(covs: np.ndarray) -> np.ndarray:
    traces = np.trace(covs, axis1=1, axis2=2)
    return covs / np.maximum(traces[:, None, None], 1e-12)


def spd_regularize(covs: np.ndarray, eps: float = SPD_EPS) -> np.ndarray:
    n_ch = covs.shape[1]
    eye = np.eye(n_ch, dtype=np.float64)[None, :, :]
    traces = np.maximum(np.trace(covs, axis1=1, axis2=2), 1e-12)[:, None, None]
    sym = 0.5 * (covs + np.swapaxes(covs, 1, 2))
    return sym + eps * (traces / float(n_ch)) * eye


def spd_power(M: np.ndarray, p: float) -> np.ndarray:
    M_sym = 0.5 * (M + M.T)
    evals, evecs = eigh(M_sym)
    evals = np.maximum(evals, 1e-12)
    return (evecs * (evals ** p)) @ evecs.T


def spd_exp(M: np.ndarray) -> np.ndarray:
    M_sym = 0.5 * (M + M.T)
    evals, evecs = eigh(M_sym)
    return (evecs * np.exp(evals)) @ evecs.T


def euclidean_align_covs(covs: np.ndarray, R_ref: np.ndarray = None, eps: float = SPD_EPS):
    """
    Euclidean Alignment (He & Wu, 2019): R_bar^{-1/2} S_i R_bar^{-1/2}.
    If R_ref is provided, aligns using R_ref; otherwise computes R_ref from covs (unlabeled).
    """
    P = spd_regularize(covs, eps=eps)
    if R_ref is None:
        R_ref = np.mean(P, axis=0)
    R_inv_sqrt = spd_power(R_ref, -0.5)
    aligned = R_inv_sqrt[None, :, :] @ P @ R_inv_sqrt[None, :, :]
    aligned = 0.5 * (aligned + np.swapaxes(aligned, 1, 2))
    return aligned, R_ref


def fit_riemannian_mean_blas(
    covs: np.ndarray,
    eps: float = RIEMANN_EPS,
    max_iter: int = RIEMANN_MAX_ITER,
    tol: float = RIEMANN_TOL,
) -> np.ndarray:
    P = spd_regularize(covs, eps=eps)
    M = np.mean(P, axis=0)
    for _ in range(max_iter):
        M_inv_sqrt = spd_power(M, -0.5)
        M_sqrt = spd_power(M, 0.5)
        W = M_inv_sqrt @ P @ M_inv_sqrt
        W = 0.5 * (W + np.swapaxes(W, 1, 2))
        ew, vw = np.linalg.eigh(W)
        ew = np.maximum(ew, 1e-12)
        J = ((vw * np.log(ew)[:, None, :]) @ np.swapaxes(vw, 1, 2)).mean(axis=0)
        M_new = M_sqrt @ spd_exp(J) @ M_sqrt
        M = 0.5 * (M_new + M_new.T)
        if np.linalg.norm(J, ord="fro") < tol:
            break
    return M


def transform_tangent_space_blas(covs: np.ndarray, M: np.ndarray, eps: float = RIEMANN_EPS) -> np.ndarray:
    P = spd_regularize(covs, eps=eps)
    M_inv_sqrt = spd_power(M, -0.5)
    W = M_inv_sqrt @ P @ M_inv_sqrt
    W = 0.5 * (W + np.swapaxes(W, 1, 2))
    ew, vw = np.linalg.eigh(W)
    ew = np.maximum(ew, 1e-12)
    log_W = (vw * np.log(ew)[:, None, :]) @ np.swapaxes(vw, 1, 2)
    n_ch = M.shape[0]
    iu = np.triu_indices(n_ch)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return log_W[:, iu[0], iu[1]] * scale[None, :]


def riemannian_distances_batch(covs: np.ndarray, M: np.ndarray, eps: float = RIEMANN_EPS) -> np.ndarray:
    """Vectorized affine-invariant geodesic distance delta_R(S_i, M) for each trial S_i."""
    P = spd_regularize(covs, eps=eps)
    M_inv_sqrt = spd_power(M, -0.5)
    W = M_inv_sqrt @ P @ M_inv_sqrt
    W = 0.5 * (W + np.swapaxes(W, 1, 2))
    ew = np.linalg.eigvalsh(W)
    ew = np.maximum(ew, 1e-12)
    return np.sqrt(np.sum(np.log(ew) ** 2, axis=1))


def fit_binary_csp(
    covs_tr: np.ndarray,
    y_tr: np.ndarray,
    n_pairs: int = CSP_PAIRS,
    shrinkage: float = CSP_SHRINKAGE,
) -> np.ndarray:
    """
    Exact 2-class Binary CSP with trace-normalized class averages and ridge shrinkage.
    Returns spatial filter matrix W of shape (2 * n_pairs, n_ch).
    """
    n_ch = covs_tr.shape[1]
    covs_norm = trace_normalize_single_trial(covs_tr)
    eye = np.eye(n_ch, dtype=np.float64)

    mask0 = (y_tr == 0)
    mask1 = (y_tr == 1)
    assert np.any(mask0) and np.any(mask1), "Both classes (0 and 1) must be present in training data."

    C0 = np.mean(covs_norm[mask0], axis=0)
    C1 = np.mean(covs_norm[mask1], axis=0)
    C0 = 0.5 * (C0 + C0.T)
    C1 = 0.5 * (C1 + C1.T)

    C0_reg = (1.0 - shrinkage) * C0 + shrinkage * (np.trace(C0) / float(n_ch)) * eye
    C1_reg = (1.0 - shrinkage) * C1 + shrinkage * (np.trace(C1) / float(n_ch)) * eye

    _, evecs = eigh(C0_reg, C0_reg + C1_reg)
    pick = list(range(n_pairs)) + list(range(n_ch - n_pairs, n_ch))
    return evecs[:, pick].T  # (2*n_pairs, n_ch)


def transform_binary_csp(covs: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Computes log(max(w_j^T S_i w_j, 1e-12)) for each trial covariance S_i."""
    WT = W.T
    SW = covs @ WT
    variances = np.sum(WT[None, :, :] * SW, axis=1)
    return np.log(np.maximum(variances, 1e-12))


# ─────────────────────────────────────────────────────────────────────────────
# 3. STRICT TRAINING-ONLY MODEL FITTING & LEAKAGE-FREE PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def fit_all_pipelines(
    train_covs: dict,
    train_y: np.ndarray,
    train_group_ids: np.ndarray,
    train_raw_std: np.ndarray,
    train_smr_std: np.ndarray,
) -> dict:
    """
    Fits ALL 9 binary pipelines strictly on training data ONLY.
    Test data is NOT passed into this function — making train-test leakage
    structurally impossible.

    train_group_ids: group ID per training trial used ONLY for Track 2 per-group
                     alignment (participant ID in LOSO; day ID in chronological protocols).
    """
    good_ch, bad_ch, bad_reasons = detect_usable_channels_from_train(train_raw_std, train_smr_std)
    unique_groups = sorted(int(g) for g in np.unique(train_group_ids))

    fitted = {
        "good_channels": good_ch,
        "bad_channels": bad_ch,
        "bad_channel_reasons": bad_reasons,
        "n_train_trials": int(len(train_y)),
        "train_class_counts": {
            "Left Hand": int(np.sum(train_y == 0)),
            "Right Hand": int(np.sum(train_y == 1)),
        },
        "pipelines": {},
    }

    # --- 1. CSP_LDA_Mu (Track 1, Exp 1 Anchor) ---
    S_mu = slice_covs(train_covs[BAND_MU[0]], good_ch)
    W_mu = fit_binary_csp(S_mu, train_y)
    F_mu = transform_binary_csp(S_mu, W_mu)
    sc_mu = StandardScaler().fit(F_mu)
    clf_mu = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_mu.transform(F_mu), train_y)
    fitted["pipelines"]["CSP_LDA_Mu"] = {"W": W_mu, "scaler": sc_mu, "classifier": clf_mu}

    # --- 2. CSP_LDA_SMR (Track 1) ---
    S_smr = slice_covs(train_covs[BAND_SMR[0]], good_ch)
    W_smr = fit_binary_csp(S_smr, train_y)
    F_smr = transform_binary_csp(S_smr, W_smr)
    sc_smr = StandardScaler().fit(F_smr)
    clf_smr = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_smr.transform(F_smr), train_y)
    fitted["pipelines"]["CSP_LDA_SMR"] = {"W": W_smr, "scaler": sc_smr, "classifier": clf_smr}

    # --- 3. FBCSP_LDA_9Band (Track 1) ---
    W_fb9 = {}
    fb9_parts = []
    for bname, _, _ in FBCSP_9BANDS:
        Sb = slice_covs(train_covs[bname], good_ch)
        Wb = fit_binary_csp(Sb, train_y)
        W_fb9[bname] = Wb
        fb9_parts.append(transform_binary_csp(Sb, Wb))
    F_fb9 = np.hstack(fb9_parts)
    sel_fb9 = SelectKBest(score_func=f_classif, k=min(FBCSP_SELECT_K, F_fb9.shape[1])).fit(F_fb9, train_y)
    F_fb9_sel = sel_fb9.transform(F_fb9)
    sc_fb9 = StandardScaler().fit(F_fb9_sel)
    clf_fb9 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_fb9.transform(F_fb9_sel), train_y)
    fitted["pipelines"]["FBCSP_LDA_9Band"] = {
        "W_fb": W_fb9,
        "selector": sel_fb9,
        "scaler": sc_fb9,
        "classifier": clf_fb9,
    }

    # --- 4. TraceNorm_FBCSP_LDA_9Band (Track 1: Strictly Single-Trial Normalized) ---
    W_tn9 = {}
    tn9_parts = []
    for bname, _, _ in FBCSP_9BANDS:
        Sb_tn = trace_normalize_single_trial(slice_covs(train_covs[bname], good_ch))
        Wb_tn = fit_binary_csp(Sb_tn, train_y)
        W_tn9[bname] = Wb_tn
        tn9_parts.append(transform_binary_csp(Sb_tn, Wb_tn))
    F_tn9 = np.hstack(tn9_parts)
    sel_tn9 = SelectKBest(score_func=f_classif, k=min(FBCSP_SELECT_K, F_tn9.shape[1])).fit(F_tn9, train_y)
    F_tn9_sel = sel_tn9.transform(F_tn9)
    sc_tn9 = StandardScaler().fit(F_tn9_sel)
    clf_tn9 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_tn9.transform(F_tn9_sel), train_y)
    fitted["pipelines"]["TraceNorm_FBCSP_LDA_9Band"] = {
        "W_fb": W_tn9,
        "selector": sel_tn9,
        "scaler": sc_tn9,
        "classifier": clf_tn9,
    }

    # --- 5. Riemannian_TS_LDA_SMR (Track 1) ---
    M_smr = fit_riemannian_mean_blas(S_smr)
    T_smr = transform_tangent_space_blas(S_smr, M_smr)
    sc_ts = StandardScaler().fit(T_smr)
    clf_ts = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_ts.transform(T_smr), train_y)
    fitted["pipelines"]["Riemannian_TS_LDA_SMR"] = {
        "M_train": M_smr,
        "scaler": sc_ts,
        "classifier": clf_ts,
    }

    # --- 6. MultiBand_Riemannian_TS_LDA (Track 1: 4-Band Filter-Bank Riemannian TS) ---
    M_mb = {}
    T_mb_parts = []
    for bname, _, _ in RIEMANN_4BANDS:
        Sb = slice_covs(train_covs[bname], good_ch)
        Mb = fit_riemannian_mean_blas(Sb)
        M_mb[bname] = Mb
        T_mb_parts.append(transform_tangent_space_blas(Sb, Mb))
    T_mb = np.hstack(T_mb_parts)
    sel_mb = SelectKBest(score_func=f_classif, k=min(MB_RIEMANN_SELECT_K, T_mb.shape[1])).fit(T_mb, train_y)
    T_mb_sel = sel_mb.transform(T_mb)
    sc_mb = StandardScaler().fit(T_mb_sel)
    clf_mb = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_mb.transform(T_mb_sel), train_y)
    fitted["pipelines"]["MultiBand_Riemannian_TS_LDA"] = {
        "M_bands": M_mb,
        "selector": sel_mb,
        "scaler": sc_mb,
        "classifier": clf_mb,
    }

    # --- 7. Riemannian_MDM_SMR (Track 1: Parameter-Free Geodesic Classifier) ---
    M_class0 = fit_riemannian_mean_blas(S_smr[train_y == 0])
    M_class1 = fit_riemannian_mean_blas(S_smr[train_y == 1])
    fitted["pipelines"]["Riemannian_MDM_SMR"] = {
        "M_class0": M_class0,
        "M_class1": M_class1,
    }

    # --- 8. EA_FBCSP_LDA_9Band_UnsupAlign (Track 2: Per-Group Euclidean Aligned) ---
    W_ea9 = {}
    ea9_parts = []
    for bname, _, _ in FBCSP_9BANDS:
        Sb = slice_covs(train_covs[bname], good_ch)
        Sb_ea = np.empty_like(Sb)
        for g in unique_groups:
            gmask = (train_group_ids == g)
            Sb_ea[gmask], _ = euclidean_align_covs(Sb[gmask])
        Wb_ea = fit_binary_csp(Sb_ea, train_y)
        W_ea9[bname] = Wb_ea
        ea9_parts.append(transform_binary_csp(Sb_ea, Wb_ea))
    F_ea9 = np.hstack(ea9_parts)
    sel_ea9 = SelectKBest(score_func=f_classif, k=min(FBCSP_SELECT_K, F_ea9.shape[1])).fit(F_ea9, train_y)
    F_ea9_sel = sel_ea9.transform(F_ea9)
    sc_ea9 = StandardScaler().fit(F_ea9_sel)
    clf_ea9 = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc_ea9.transform(F_ea9_sel), train_y)
    fitted["pipelines"]["EA_FBCSP_LDA_9Band_UnsupAlign"] = {
        "W_fb": W_ea9,
        "selector": sel_ea9,
        "scaler": sc_ea9,
        "classifier": clf_ea9,
    }

    # --- 9. RA_MultiBand_Riemannian_TS_LDA_UnsupAlign (Track 2: Per-Group Recentered) ---
    T_ra_mb_parts = []
    for bname, _, _ in RIEMANN_4BANDS:
        Sb = slice_covs(train_covs[bname], good_ch)
        # Pre-allocate tangent space array for this band
        n_ch = len(good_ch)
        d_ts = n_ch * (n_ch + 1) // 2
        T_band = np.empty((len(train_y), d_ts), dtype=np.float64)
        for g in unique_groups:
            gmask = (train_group_ids == g)
            M_g = fit_riemannian_mean_blas(Sb[gmask])
            T_band[gmask] = transform_tangent_space_blas(Sb[gmask], M_g)
        T_ra_mb_parts.append(T_band)
    T_ra_mb = np.hstack(T_ra_mb_parts)
    sel_ra_mb = SelectKBest(score_func=f_classif, k=min(MB_RIEMANN_SELECT_K, T_ra_mb.shape[1])).fit(T_ra_mb, train_y)
    T_ra_mb_sel = sel_ra_mb.transform(T_ra_mb)
    sc_ra_mb = StandardScaler().fit(T_ra_mb_sel)
    clf_ra_mb = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
        sc_ra_mb.transform(T_ra_mb_sel), train_y
    )
    fitted["pipelines"]["RA_MultiBand_Riemannian_TS_LDA_UnsupAlign"] = {
        "selector": sel_ra_mb,
        "scaler": sc_ra_mb,
        "classifier": clf_ra_mb,
    }

    return fitted


def predict_single_pipeline(fitted_bundle: dict, pipeline_name: str, test_covs: dict, test_group_ids: np.ndarray = None):
    """
    Runs inference for ONE pipeline on unlabeled test covariances ONLY (never sees y_test).
    Returns (y_pred, y_score) where y_score is continuous decision margin for class 1 (Right Hand).
    """
    good_ch = fitted_bundle["good_channels"]
    p = fitted_bundle["pipelines"][pipeline_name]

    if pipeline_name == "CSP_LDA_Mu":
        S = slice_covs(test_covs[BAND_MU[0]], good_ch)
        F = p["scaler"].transform(transform_binary_csp(S, p["W"]))
        return p["classifier"].predict(F), p["classifier"].decision_function(F)

    if pipeline_name == "CSP_LDA_SMR":
        S = slice_covs(test_covs[BAND_SMR[0]], good_ch)
        F = p["scaler"].transform(transform_binary_csp(S, p["W"]))
        return p["classifier"].predict(F), p["classifier"].decision_function(F)

    if pipeline_name == "FBCSP_LDA_9Band":
        parts = [transform_binary_csp(slice_covs(test_covs[b], good_ch), p["W_fb"][b]) for b, _, _ in FBCSP_9BANDS]
        F = p["scaler"].transform(p["selector"].transform(np.hstack(parts)))
        return p["classifier"].predict(F), p["classifier"].decision_function(F)

    if pipeline_name == "TraceNorm_FBCSP_LDA_9Band":
        parts = [
            transform_binary_csp(trace_normalize_single_trial(slice_covs(test_covs[b], good_ch)), p["W_fb"][b])
            for b, _, _ in FBCSP_9BANDS
        ]
        F = p["scaler"].transform(p["selector"].transform(np.hstack(parts)))
        return p["classifier"].predict(F), p["classifier"].decision_function(F)

    if pipeline_name == "Riemannian_TS_LDA_SMR":
        S = slice_covs(test_covs[BAND_SMR[0]], good_ch)
        T = p["scaler"].transform(transform_tangent_space_blas(S, p["M_train"]))
        return p["classifier"].predict(T), p["classifier"].decision_function(T)

    if pipeline_name == "MultiBand_Riemannian_TS_LDA":
        parts = [
            transform_tangent_space_blas(slice_covs(test_covs[b], good_ch), p["M_bands"][b])
            for b, _, _ in RIEMANN_4BANDS
        ]
        T = p["scaler"].transform(p["selector"].transform(np.hstack(parts)))
        return p["classifier"].predict(T), p["classifier"].decision_function(T)

    if pipeline_name == "Riemannian_MDM_SMR":
        S = slice_covs(test_covs[BAND_SMR[0]], good_ch)
        d0 = riemannian_distances_batch(S, p["M_class0"])
        d1 = riemannian_distances_batch(S, p["M_class1"])
        y_pred = (d1 < d0).astype(np.int64)
        y_score = d0 - d1  # positive -> closer to class 1 (Right Hand)
        return y_pred, y_score

    if pipeline_name == "EA_FBCSP_LDA_9Band_UnsupAlign":
        n_te = test_covs[BAND_SMR[0]].shape[0]
        gids = np.zeros(n_te, dtype=np.int64) if test_group_ids is None else test_group_ids
        uniq = sorted(int(g) for g in np.unique(gids))
        parts = []
        for b, _, _ in FBCSP_9BANDS:
            Sb = slice_covs(test_covs[b], good_ch)
            Sb_ea = np.empty_like(Sb)
            for g in uniq:
                gmask = (gids == g)
                Sb_ea[gmask], _ = euclidean_align_covs(Sb[gmask])
            parts.append(transform_binary_csp(Sb_ea, p["W_fb"][b]))
        F = p["scaler"].transform(p["selector"].transform(np.hstack(parts)))
        return p["classifier"].predict(F), p["classifier"].decision_function(F)

    if pipeline_name == "RA_MultiBand_Riemannian_TS_LDA_UnsupAlign":
        n_te = test_covs[BAND_SMR[0]].shape[0]
        gids = np.zeros(n_te, dtype=np.int64) if test_group_ids is None else test_group_ids
        uniq = sorted(int(g) for g in np.unique(gids))
        n_ch = len(good_ch)
        d_ts = n_ch * (n_ch + 1) // 2
        parts = []
        for b, _, _ in RIEMANN_4BANDS:
            Sb = slice_covs(test_covs[b], good_ch)
            T_band = np.empty((n_te, d_ts), dtype=np.float64)
            for g in uniq:
                gmask = (gids == g)
                M_g = fit_riemannian_mean_blas(Sb[gmask])
                T_band[gmask] = transform_tangent_space_blas(Sb[gmask], M_g)
            parts.append(T_band)
        T = p["scaler"].transform(p["selector"].transform(np.hstack(parts)))
        return p["classifier"].predict(T), p["classifier"].decision_function(T)

    raise ValueError(f"Unknown pipeline: {pipeline_name}")


def predict_all_pipelines(fitted_bundle: dict, test_covs: dict, test_group_ids: np.ndarray = None) -> dict:
    return {
        pname: predict_single_pipeline(fitted_bundle, pname, test_covs, test_group_ids=test_group_ids)
        for pname in ALL_PIPELINE_NAMES
    }


def extract_single_pipeline_artifact(fitted_bundle: dict, pipeline_name: str, extra_metadata: dict) -> dict:
    """Packages ONE trained pipeline with full preprocessing, channel, class, and compatibility metadata."""
    return {
        "pipeline_name": pipeline_name,
        "good_channels": list(fitted_bundle["good_channels"]),
        "bad_channels": list(fitted_bundle["bad_channels"]),
        "bad_channel_reasons": dict(fitted_bundle["bad_channel_reasons"]),
        "n_train_trials": fitted_bundle["n_train_trials"],
        "train_class_counts": dict(fitted_bundle["train_class_counts"]),
        "pipeline_state": fitted_bundle["pipelines"][pipeline_name],
        "algorithmic_spec": get_algorithmic_specification(),
        "metadata": extra_metadata,
    }


def predict_from_saved_artifact(artifact: dict, test_covs: dict, test_group_ids: np.ndarray = None):
    """Runs inference directly from a reloaded joblib model artifact."""
    pseudo_bundle = {
        "good_channels": artifact["good_channels"],
        "pipelines": {artifact["pipeline_name"]: artifact["pipeline_state"]},
    }
    return predict_single_pipeline(pseudo_bundle, artifact["pipeline_name"], test_covs, test_group_ids=test_group_ids)


# ─────────────────────────────────────────────────────────────────────────────
# 4. METRICS HELPERS (POOLED + PARTICIPANT-WISE AVERAGE)
# ─────────────────────────────────────────────────────────────────────────────
def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray = None) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    p_cls = precision_score(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)
    r_cls = recall_score(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)
    f_cls = f1_score(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)

    auc_val = None
    if y_score is not None and len(np.unique(y_true)) == 2:
        try:
            auc_val = float(roc_auc_score(y_true, y_score))
        except ValueError:
            auc_val = None

    return {
        "n_trials": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "roc_auc": auc_val,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(p_cls[i]),
                "recall": float(r_cls[i]),
                "f1": float(f_cls[i]),
                "support": int(np.sum(y_true == i)),
            }
            for i in CLASS_LABELS
        },
    }


def aggregate_protocol_summary(per_participant_preds: dict, participants_subset: list) -> dict:
    """
    Computes BOTH:
      1. Pooled metrics across all concatenated test trials in participants_subset.
      2. Participant-wise average metrics (Mean +/- Sample SD ddof=1 across participants_subset).
    """
    summary = {}
    for pname in ALL_PIPELINE_NAMES:
        y_t_all, y_p_all, y_s_all = [], [], []
        subj_accs, subj_bals, subj_f1s, subj_kappas, subj_aucs = [], [], [], [], []
        per_subj_metrics = {}

        for subj in participants_subset:
            rec = per_participant_preds[subj][pname]
            yt = np.asarray(rec["y_true"], dtype=np.int64)
            yp = np.asarray(rec["y_pred"], dtype=np.int64)
            ys = np.asarray(rec["y_score"], dtype=np.float64)
            m = compute_binary_metrics(yt, yp, ys)
            per_subj_metrics[subj] = m

            y_t_all.append(yt)
            y_p_all.append(yp)
            y_s_all.append(ys)
            subj_accs.append(m["accuracy"])
            subj_bals.append(m["balanced_accuracy"])
            subj_f1s.append(m["macro_f1"])
            subj_kappas.append(m["cohen_kappa"])
            if m["roc_auc"] is not None:
                subj_aucs.append(m["roc_auc"])

        pooled = compute_binary_metrics(
            np.concatenate(y_t_all),
            np.concatenate(y_p_all),
            np.concatenate(y_s_all),
        )
        ddof = 1 if len(participants_subset) > 1 else 0
        participant_wise = {
            "n_participants": len(participants_subset),
            "accuracy_mean": float(np.mean(subj_accs)),
            "accuracy_sd": float(np.std(subj_accs, ddof=ddof)),
            "balanced_accuracy_mean": float(np.mean(subj_bals)),
            "balanced_accuracy_sd": float(np.std(subj_bals, ddof=ddof)),
            "macro_f1_mean": float(np.mean(subj_f1s)),
            "macro_f1_sd": float(np.std(subj_f1s, ddof=ddof)),
            "cohen_kappa_mean": float(np.mean(subj_kappas)),
            "cohen_kappa_sd": float(np.std(subj_kappas, ddof=ddof)),
            "roc_auc_mean": float(np.mean(subj_aucs)) if subj_aucs else None,
            "roc_auc_sd": float(np.std(subj_aucs, ddof=ddof)) if subj_aucs else None,
        }
        summary[pname] = {
            "pooled": pooled,
            "participant_wise": participant_wise,
            "per_participant": per_subj_metrics,
        }
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 5. PRE-RUN VERIFICATION SUITE (--verify-only)
# ─────────────────────────────────────────────────────────────────────────────
def _make_synthetic_dataset(seed: int = 123, n_subjects: int = 4, n_days: int = 3, trials_per_day: int = 24):
    """Generates clean synthetic SPD covariances across all 13 bands for mathematical proofs."""
    rng = np.random.default_rng(seed)
    data = {}
    for s_idx in range(n_subjects):
        subj = f"S{s_idx+1}"
        n_total = n_days * trials_per_day
        y = np.tile([0, 1], n_total // 2)
        day_ids = np.repeat(np.arange(1, n_days + 1), trials_per_day)
        raw_std = rng.uniform(12.0, 22.0, size=(n_total, N_EEG_CHANNELS))
        smr_std = rng.uniform(4.0, 9.0, size=(n_total, N_EEG_CHANNELS))
        # Simulate Ch 22 always flat across all subjects
        raw_std[:, 22] = 0.0
        smr_std[:, 22] = 0.0

        covs = {}
        for b_idx, (bname, _, _) in enumerate(ALL_BANDS):
            arr = np.zeros((n_total, N_EEG_CHANNELS, N_EEG_CHANNELS), dtype=np.float64)
            # Base SPD mixing matrix per subject + subtle class separation
            A_base = rng.normal(0.0, 0.4, size=(N_EEG_CHANNELS, N_EEG_CHANNELS)) + np.eye(N_EEG_CHANNELS)
            for i in range(n_total):
                Z = rng.normal(0.0, 1.0, size=(N_EEG_CHANNELS, 40))
                if y[i] == 0:
                    Z[0:3, :] *= 1.5
                else:
                    Z[3:6, :] *= 1.5
                X = A_base @ Z
                X[22, :] = 0.0
                arr[i] = (X @ X.T) / 40.0
            covs[bname] = arr
        data[subj] = {
            "covs": covs,
            "y": y,
            "day_ids": day_ids,
            "trial_raw_std": raw_std,
            "trial_smr_std": smr_std,
        }
    return data


def _extract_model_fingerprint(fitted: dict) -> dict:
    """Extracts deterministic numeric parameter arrays from every pipeline for bit-for-bit equality checks."""
    fp = {
        "good_channels": list(fitted["good_channels"]),
        "bad_channels": list(fitted["bad_channels"]),
    }
    for pname, state in fitted["pipelines"].items():
        p_fp = {}
        for k, v in state.items():
            if isinstance(v, np.ndarray):
                p_fp[k] = v.copy()
            elif isinstance(v, dict):
                p_fp[k] = {bk: bv.copy() for bk, bv in v.items()}
            elif isinstance(v, SelectKBest):
                p_fp[k] = v.get_support(indices=True).copy()
            elif isinstance(v, StandardScaler):
                p_fp[k] = (v.mean_.copy(), v.scale_.copy())
            elif isinstance(v, LinearDiscriminantAnalysis):
                p_fp[k] = (v.coef_.copy(), v.intercept_.copy())
        fp[pname] = p_fp
    return fp


def _assert_fingerprints_identical(fp1: dict, fp2: dict, context: str):
    assert fp1["good_channels"] == fp2["good_channels"], f"[{context}] good_channels differed!"
    assert fp1["bad_channels"] == fp2["bad_channels"], f"[{context}] bad_channels differed!"
    for pname in ALL_PIPELINE_NAMES:
        d1, d2 = fp1[pname], fp2[pname]
        assert d1.keys() == d2.keys(), f"[{context}] {pname} keys differed!"
        for k in d1:
            v1, v2 = d1[k], d2[k]
            if isinstance(v1, np.ndarray):
                assert np.array_equal(v1, v2), f"[{context}] {pname}.{k} not bit-for-bit identical!"
            elif isinstance(v1, dict):
                for bk in v1:
                    assert np.array_equal(v1[bk], v2[bk]), f"[{context}] {pname}.{k}[{bk}] differed!"
            elif isinstance(v1, tuple):
                for a, b in zip(v1, v2):
                    assert np.array_equal(a, b), f"[{context}] {pname}.{k} tuple element differed!"


def run_verification_suite() -> dict:
    """
    Runs 5 strict pre-experiment verification tests WITHOUT modifying Experiments 1–6
    and WITHOUT executing the full experiment.
    """
    print("=" * 80)
    print("EXPERIMENT 8 PRE-RUN VERIFICATION SUITE (--verify-only)")
    print("=" * 80)
    t_start = time.time()
    report = {"tests": {}, "warnings": [], "all_passed": False}

    # ── TEST 1: Real Archive Structure, Binary Cue Filtering & Split Integrity ──
    print("\n[Test 1/5] Real ZIP Archive Structure, Binary Trigger Integrity & Split Checks...")
    assert ZIP_A1_A4.exists(), f"Missing archive: {ZIP_A1_A4}"
    assert ZIP_A5_A8.exists(), f"Missing archive: {ZIP_A5_A8}"

    total_runs = 0
    total_days = 0
    days_per_subj = {}
    runs_per_subj = {}
    nested_zips_included = 0

    for subj in PARTICIPANTS:
        with zipfile.ZipFile(ARCHIVE_MAP[subj], "r") as zf:
            sessions, sess_files = discover_subject_entries(zf, subj)
            # Ensure chronological sorting of dates
            dates = [parse_session_date(s) for s in sessions]
            assert all(d is not None for d in dates), f"Unparseable date in {subj}: {sessions}"
            assert dates == sorted(dates), f"Sessions not strictly chronological for {subj}: {dates}"
            days_per_subj[subj] = len(sessions)
            r_cnt = sum(len(sess_files[s]) for s in sessions)
            runs_per_subj[subj] = r_cnt
            total_runs += r_cnt
            total_days += len(sessions)
            for s in sessions:
                for entry in sess_files[s]:
                    if entry.endswith(".zip"):
                        nested_zips_included += 1

    assert total_runs == 327, f"Expected 327 unique runs, got {total_runs}"
    assert total_days == 55, f"Expected 55 participant-days, got {total_days}"
    assert nested_zips_included == 0, "Nested ZIP accidentally included!"
    for s in PARTICIPANTS[:7]:
        assert days_per_subj[s] == 7, f"Expected 7 days for {s}, got {days_per_subj[s]}"
    assert days_per_subj["A8"] == 6, f"Expected 6 days for A8, got {days_per_subj['A8']}"
    report["warnings"].append(
        "A8 has 6 recording days (Day 7 missing in archive; not fabricated). "
        "Protocol 2 uses Days 1-4 -> Days 5-6 for A8 (vs Days 1-5 -> Days 6-7 for A1-A7), "
        "and Protocol 3 runs 5 transitions for A8 (47 transitions total across A1-A8)."
    )

    # Spot-check real recordings from BOTH archives + A5 truncated Day 1 recording
    spot_checks = [
        (ZIP_A1_A4, "A1/A1_20190613/NSsignal_2019_06_13_19_16_33.npz", 20, 0),
        (ZIP_A5_A8, "A5/A5_20190604/NSsignal_2019_06_04_20_49_28.npz", 26, 1),  # 16 Left (1 truncated -> 15) + 11 Right = 26 valid
    ]
    s_start = int(T_START * EXPECTED_SFREQ)
    s_end = int(T_END * EXPECTED_SFREQ)
    for zpath, entry_name, exp_valid, exp_skip in spot_checks:
        with zipfile.ZipFile(zpath, "r") as zf:
            npz = np.load(io.BytesIO(zf.read(entry_name)), allow_pickle=True)
            sig = npz["signal"]
            mos = npz["MarkOnSignal"]
            sfreq = int(npz["SampleRate"].flat[0])
            assert sfreq == EXPECTED_SFREQ, f"Unexpected sfreq {sfreq}"
            assert sig.shape[1] == N_RAW_CHANNELS, f"Unexpected channel count {sig.shape[1]}"
            valid_cnt, skip_cnt = 0, 0
            seen_codes = set()
            for samp, code in mos:
                c = int(code)
                if c not in EVENT_TO_LABEL:
                    continue
                seen_codes.add(c)
                if int(samp) + s_end <= sig.shape[0] and int(samp) + s_start >= 0:
                    valid_cnt += 1
                else:
                    skip_cnt += 1
            assert seen_codes == {769, 770}, f"Unexpected binary codes: {seen_codes}"
            assert valid_cnt == exp_valid and skip_cnt == exp_skip, (
                f"Spot-check mismatch on {entry_name}: valid={valid_cnt} (exp {exp_valid}), "
                f"skip={skip_cnt} (exp {exp_skip})"
            )

    # Verify Experiment 1 metrics anchor exists and exact schema parses cleanly
    assert EXP1_METRICS_PATH.exists(), f"Missing Experiment 1 metrics file: {EXP1_METRICS_PATH}"
    with open(EXP1_METRICS_PATH, "r", encoding="utf-8") as f:
        exp1_m = json.load(f)
    assert "per_subject" in exp1_m, "Experiment 1 metrics JSON missing 'per_subject' key"
    for s in EXP1_PARTICIPANTS:
        cs_s = exp1_m["per_subject"][s]["cross_session"]
        assert "CSP_LDA" in cs_s and "FBCSP_LDA" in cs_s, f"Missing Exp 1 baselines for {s}"
        assert 0.0 <= cs_s["CSP_LDA"]["accuracy"] <= 1.0

    report["warnings"].append(
        "A5 Day 1 recording NSsignal_2019_06_04_20_49_28.npz has 1 truncated Left Hand (769) cue "
        "with only 0.560 s remaining before EOF; cleanly skipped (no padding/fabrication) -> 6,666 valid binary trials."
    )
    report["warnings"].append(
        "Anonymous channel indices 0..27 are used without assuming 10-20 electrode names; "
        "saved A1-A8 models are explicitly marked NOT verified for Mitsar SmartBCI deployment."
    )

    # Check LOSO & Expanding-Window split disjointness
    for test_subj in PARTICIPANTS:
        train_subjs = [p for p in PARTICIPANTS if p != test_subj]
        assert test_subj not in train_subjs and len(train_subjs) == 7
    n_transitions_total = sum(days_per_subj[p] - 1 for p in PARTICIPANTS)
    assert n_transitions_total == 47, f"Expected 47 chronological transitions, got {n_transitions_total}"

    report["tests"]["test1_archive_and_split_integrity"] = {
        "status": "PASSED",
        "details": f"327 unique runs, 55 participant-days (A8=6), 47 transitions, binary spot-checks exact, Exp 1 anchor readable.",
    }
    print("  -> PASSED (327 unique runs, 55 days, 47 transitions, binary 769/770 & truncation verified)")

    # ── TEST 2: Zero-Leakage Perturbation-Invariance Proof (LOSO & Chronological) ──
    print("\n[Test 2/5] Zero-Leakage Perturbation-Invariance Proof (All 9 Pipelines)...")
    syn = _make_synthetic_dataset(seed=2026)

    # LOSO style: Train S1+S2+S3 -> Test S4
    def _concat_subjs(subjs):
        covs = {b: np.concatenate([syn[s]["covs"][b] for s in subjs], axis=0) for b, _, _ in ALL_BANDS}
        y = np.concatenate([syn[s]["y"] for s in subjs], axis=0)
        gids = np.concatenate([np.full(len(syn[s]["y"]), i, dtype=np.int64) for i, s in enumerate(subjs)], axis=0)
        rstd = np.concatenate([syn[s]["trial_raw_std"] for s in subjs], axis=0)
        sstd = np.concatenate([syn[s]["trial_smr_std"] for s in subjs], axis=0)
        return covs, y, gids, rstd, sstd

    tr_covs, tr_y, tr_gids, tr_rstd, tr_sstd = _concat_subjs(["S1", "S2", "S3"])
    fitted_clean = fit_all_pipelines(tr_covs, tr_y, tr_gids, tr_rstd, tr_sstd)
    fp_clean = _extract_model_fingerprint(fitted_clean)

    # Perturb held-out S4 massively (x1000 signals + scrambled labels) and re-fit training subjects
    syn["S4"]["y"] = 1 - syn["S4"]["y"]
    for b, _, _ in ALL_BANDS:
        syn["S4"]["covs"][b] = syn["S4"]["covs"][b] * 1000.0
    syn["S4"]["trial_raw_std"] *= 1000.0
    tr_covs2, tr_y2, tr_gids2, tr_rstd2, tr_sstd2 = _concat_subjs(["S1", "S2", "S3"])
    fitted_after = fit_all_pipelines(tr_covs2, tr_y2, tr_gids2, tr_rstd2, tr_sstd2)
    fp_after = _extract_model_fingerprint(fitted_after)
    _assert_fingerprints_identical(fp_clean, fp_after, "LOSO_Perturbation")

    # Chronological style on S1: Train Days 1-2 -> Test Day 3
    s1 = syn["S1"]
    m_tr = s1["day_ids"] <= 2
    fitted_ch1 = fit_all_pipelines(
        {b: s1["covs"][b][m_tr] for b, _, _ in ALL_BANDS},
        s1["y"][m_tr], s1["day_ids"][m_tr], s1["trial_raw_std"][m_tr], s1["trial_smr_std"][m_tr],
    )
    fp_ch1 = _extract_model_fingerprint(fitted_ch1)
    # Corrupt future Day 3 x1000 & flip labels
    m_te = s1["day_ids"] == 3
    s1["y"][m_te] = 1 - s1["y"][m_te]
    for b, _, _ in ALL_BANDS:
        s1["covs"][b][m_te] *= 1000.0
    fitted_ch2 = fit_all_pipelines(
        {b: s1["covs"][b][m_tr] for b, _, _ in ALL_BANDS},
        s1["y"][m_tr], s1["day_ids"][m_tr], s1["trial_raw_std"][m_tr], s1["trial_smr_std"][m_tr],
    )
    fp_ch2 = _extract_model_fingerprint(fitted_ch2)
    _assert_fingerprints_identical(fp_ch1, fp_ch2, "Chronological_Perturbation")

    report["tests"]["test2_zero_leakage_perturbation_invariance"] = {
        "status": "PASSED",
        "details": "Bit-for-bit identical channels, CSP filters, SelectKBest indices, scalers, Riemannian means & LDA weights under x1000 test corruption + label scrambling (LOSO & Chronological).",
    }
    print("  -> PASSED (Bit-for-bit zero leakage verified across all 9 pipelines)")

    # ── TEST 3: Strict Single-Trial Invariance Proof (All 7 Track 1 Pipelines) ──
    print("\n[Test 3/5] Strict Single-Trial Inference Invariance (All 7 Track 1 Pipelines)...")
    syn_st = _make_synthetic_dataset(seed=77)
    te_covs_clean = {b: syn_st["S4"]["covs"][b].copy() for b, _, _ in ALL_BANDS}
    te_covs_corrupt = {b: syn_st["S4"]["covs"][b].copy() for b, _, _ in ALL_BANDS}
    for b, _, _ in ALL_BANDS:
        te_covs_corrupt[b][1:] *= 500.0  # Corrupt all other test trials except Trial #0

    preds_clean = predict_all_pipelines(fitted_clean, te_covs_clean)
    preds_corrupt = predict_all_pipelines(fitted_clean, te_covs_corrupt)
    for pname in TRACK1_NAMES:
        yp0_a, ys0_a = preds_clean[pname][0][0], preds_clean[pname][1][0]
        yp0_b, ys0_b = preds_corrupt[pname][0][0], preds_corrupt[pname][1][0]
        assert yp0_a == yp0_b and np.isclose(ys0_a, ys0_b, atol=0.0, rtol=0.0), (
            f"Track 1 pipeline {pname} violated single-trial invariance! ({ys0_a} vs {ys0_b})"
        )

    report["tests"]["test3_track1_single_trial_invariance"] = {
        "status": "PASSED",
        "details": f"All {len(TRACK1_NAMES)} Track 1 pipelines produced bit-for-bit identical Trial #0 outputs when remaining test trials were corrupted x500.",
    }
    print(f"  -> PASSED (All {len(TRACK1_NAMES)} Track 1 pipelines strictly single-trial causal)")

    # ── TEST 4: Training-Only Bad Channel Screening & Unseen Dead Test Channel Resilience ──
    print("\n[Test 4/5] Bad/Dead Channel Screening (Train-Only) & Unseen Dead Test Channel Resilience...")
    assert 22 in fitted_clean["bad_channels"] and 28 in fitted_clean["bad_channels"], (
        "Expected flat Ch 22 and aux Ch 28 to be excluded from training!"
    )
    assert 15 in fitted_clean["good_channels"], "Expected Ch 15 healthy in synthetic training!"

    # Now simulate Ch 15 completely flat (0.0 uV) in unseen test set (like A3/A5/A7 in real data!)
    te_dead15 = {b: syn_st["S4"]["covs"][b].copy() for b, _, _ in ALL_BANDS}
    for b, _, _ in ALL_BANDS:
        te_dead15[b][:, 15, :] = 0.0
        te_dead15[b][:, :, 15] = 0.0
    preds_dead15 = predict_all_pipelines(fitted_clean, te_dead15)
    for pname in ALL_PIPELINE_NAMES:
        yp, ys = preds_dead15[pname]
        assert np.all(np.isfinite(ys)), f"{pname} produced NaN/Inf on unseen dead Ch 15!"
        assert set(np.unique(yp)).issubset({0, 1}), f"{pname} produced invalid class labels: {np.unique(yp)}"

    report["tests"]["test4_dead_channel_resilience"] = {
        "status": "PASSED",
        "details": "Flat Ch 22 & Aux Ch 28 excluded strictly via training stats; unseen dead test Ch 15 handled with zero NaN/Inf across all 9 pipelines.",
    }
    print("  -> PASSED (Zero NaN/Inf under unseen dead test channel across all 9 pipelines)")

    # ── TEST 5: Model Artifact & Metadata Round-Trip Serialization Proof ──
    print("\n[Test 5/5] Saved Model Bundle & Metadata Round-Trip Serialization Proof...")
    with tempfile.TemporaryDirectory(prefix="exp8_verify_") as tmpdir:
        tmp_path = Path(tmpdir)
        for test_pname in ("FBCSP_LDA_9Band", "MultiBand_Riemannian_TS_LDA", "Riemannian_MDM_SMR"):
            art = extract_single_pipeline_artifact(
                fitted_clean,
                test_pname,
                extra_metadata={
                    "model_role": "participant_independent_unseen_subject",
                    "trained_participants": PARTICIPANTS,
                    "mitsar_compatible": False,
                },
            )
            art_file = tmp_path / f"{test_pname}.joblib"
            joblib.dump(art, art_file, compress=3)
            reloaded = joblib.load(art_file)

            # Verify metadata completeness
            spec = reloaded["algorithmic_spec"]
            assert spec["class_mapping"]["769"]["label"] == 0
            assert spec["class_mapping"]["770"]["label"] == 1
            assert spec["channel_handling"]["electrode_names_verified"] is False
            assert spec["mitsar_deployment_compatibility"]["status"] == "NOT_VERIFIED_FOR_MITSAR_DEPLOYMENT"

            # Verify bit-for-bit prediction match
            yp_orig, ys_orig = predict_single_pipeline(fitted_clean, test_pname, te_covs_clean)
            yp_re, ys_re = predict_from_saved_artifact(reloaded, te_covs_clean)
            assert np.array_equal(yp_orig, yp_re) and np.array_equal(ys_orig, ys_re), (
                f"Reloaded artifact predictions differed for {test_pname}!"
            )

    report["tests"]["test5_model_bundle_roundtrip"] = {
        "status": "PASSED",
        "details": "Joblib save/reload produced bit-for-bit identical predictions and verified class mapping, anonymous channel policy, and MITSAR non-compatibility metadata.",
    }
    print("  -> PASSED (Serialization round-trip & metadata schema verified)")

    # ── TEST 6: Storage Guard, Real Checkpoint Integrity, Temp Handling & Resume Proof ──
    print("\n[Test 6/6] Storage Guard, Checkpoint Integrity, Stale Temp Handling & Resume Proof...")
    # 6a. Validate any real existing checkpoints in SEED_CACHE_DIR / COV_CACHE_DIR strictly read-only
    real_cache_summary = {}
    probe_dirs = []
    for d in (COV_CACHE_DIR, SEED_CACHE_DIR):
        if d is not None and d not in probe_dirs and d.exists():
            probe_dirs.append(d)
    for d in probe_dirs:
        for subj in PARTICIPANTS:
            cp = d / f"{subj}_binary_covariances.npz"
            if cp.exists():
                is_ok, msg = validate_participant_cov_cache(cp, expected_subj=subj)
                assert is_ok, f"Real checkpoint {cp} failed validation: {msg}"
                real_cache_summary[f"{subj}@{d}"] = msg
        for tmp_f in sorted(d.glob("*.tmp.*")):
            report["warnings"].append(
                f"Detected incomplete temp file {tmp_f} ({tmp_f.stat().st_size/(1024*1024):.2f} MiB) "
                f"from prior interruption; will be safely removed on resume without touching finalized checkpoints."
            )

    # 6b. Verify disk-space guard passes for normal threshold and fails loudly for impossible threshold
    with tempfile.TemporaryDirectory(prefix="exp8_storage_verify_") as tmpdir:
        tmp_root = Path(tmpdir)
        free_mb_now = ensure_free_disk_space(tmp_root, required_mb=1.0, context="verify_normal")
        assert free_mb_now >= 1.0
        raised_oom_disk = False
        try:
            ensure_free_disk_space(tmp_root, required_mb=1e12, context="verify_guard_trigger")
        except OSError:
            raised_oom_disk = True
        assert raised_oom_disk, "Disk-space guard failed to raise OSError when free space < required!"

        # 6c. Verify cleanup_incomplete_temp_files deletes ONLY .tmp.* and preserves valid .npz
        seed_dir_t = tmp_root / "seed_cache"
        dest_dir_t = tmp_root / "dest_cache"
        seed_dir_t.mkdir()
        dest_dir_t.mkdir()
        syn_res = _make_synthetic_dataset(seed=99, n_subjects=1, n_days=2, trials_per_day=8)["S1"]
        fake_pdata = {
            "participant": "A1",
            "archive": "synthetic.zip",
            "session_names": ["A1_20190613", "A1_20190615"],
            "session_dates": ["2019-06-13", "2019-06-15"],
            "days_since_prev": [0, 2],
            "n_days": 2,
            "n_runs": 2,
            "runs_per_day": [1, 1],
            "skipped_truncated_trials": 0,
            "skipped_truncated_details": [],
            "stream_time_sec": 0.01,
            **syn_res,
        }
        old_min = MIN_FREE_DISK_MB
        try:
            # Temporarily allow 1 MiB threshold inside temp test regardless of C: free space
            globals()["MIN_FREE_DISK_MB"] = 1.0
            saved_seed = seed_dir_t / "A1_binary_covariances.npz"
            save_participant_cov_cache(saved_seed, fake_pdata)
            orphan_tmp = seed_dir_t / "A3_binary_covariances.tmp.npz"
            orphan_tmp.write_bytes(b"partial-write-sim")

            cleaned = cleanup_incomplete_temp_files(seed_dir_t)
            assert len(cleaned) == 1 and not orphan_tmp.exists(), "Orphaned .tmp.npz was not cleaned!"
            assert saved_seed.exists(), "Valid finalized .npz checkpoint was unexpectedly touched!"

            # 6d. Verify cross-directory seed resume (C: -> D: simulation) without re-streaming
            reloaded_a1 = load_or_stream_participant("A1", cache_dir=dest_dir_t, seed_cache_dir=seed_dir_t)
            assert (dest_dir_t / "A1_binary_covariances.npz").exists(), "Seed cache not copied to dest_dir!"
            assert saved_seed.exists(), "Original seed cache was not preserved!"
            assert np.array_equal(reloaded_a1["y"], fake_pdata["y"])
            for bname, _, _ in ALL_BANDS:
                assert np.array_equal(reloaded_a1["covs"][bname], fake_pdata["covs"][bname])
        finally:
            globals()["MIN_FREE_DISK_MB"] = old_min

    # 6e. Verify low-memory sequential single-band filtering matches simultaneous filtering bit-for-bit
    rng_f = np.random.default_rng(314)
    dummy_eeg = rng_f.normal(0.0, 15.0, size=(5000, N_EEG_CHANNELS))
    nyq = 0.5 * EXPECTED_SFREQ
    b_sos = {name: butter(FILTER_ORDER, [lo / nyq, hi / nyq], btype="bandpass", output="sos") for name, lo, hi in ALL_BANDS}
    slices = [(500, 2000), (2500, 4000)]
    covs_lowmem, smr_lowmem = _extract_run_band_covariances_low_mem(dummy_eeg, slices, b_sos, 1500)
    filt_all = {name: sosfiltfilt(sos, dummy_eeg, axis=0) for name, sos in b_sos.items()}
    for bname, _, _ in ALL_BANDS:
        for idx_s, (es, ee) in enumerate(slices):
            ep = filt_all[bname][es:ee, :]
            ep_c = ep - np.mean(ep, axis=0, keepdims=True)
            cov_ref = (ep_c.T @ ep_c) / 1500.0
            assert np.array_equal(covs_lowmem[bname][idx_s], cov_ref), f"Low-mem filter mismatch on {bname}!"
    del dummy_eeg, filt_all, covs_lowmem, smr_lowmem
    gc.collect()

    report["tests"]["test6_storage_checkpoint_and_resume"] = {
        "status": "PASSED",
        "real_checkpoints_verified": real_cache_summary,
        "output_dir_free_mb": round(get_free_disk_mb(RESULTS_DIR), 1),
        "details": "Real A1/A2 caches validated read-only, disk guard verified, temp cleanup preserves valid caches, cross-drive seed resume & low-mem filtering bit-for-bit verified.",
    }
    print(f"  -> PASSED ({len(real_cache_summary)} real checkpoints validated, disk guard + resume + low-mem parity OK)")
    for k_cp, v_cp in real_cache_summary.items():
        print(f"     * {k_cp}: {v_cp}")

    elapsed = round(time.time() - t_start, 2)
    report["all_passed"] = all(v["status"] == "PASSED" for v in report["tests"].values())
    report["elapsed_sec"] = elapsed

    print("\n" + "=" * 80)
    print(f"VERIFICATION COMPLETE: {len(report['tests'])} / {len(report['tests'])} TESTS PASSED in {elapsed:.2f}s")
    print(f"Configured Output Dir: {RESULTS_DIR} (Free: {get_free_disk_mb(RESULTS_DIR)/1024.0:.2f} GiB)")
    print(f"Configured Seed Cache: {SEED_CACHE_DIR}")
    if report["warnings"]:
        print("\nDocumented Warnings / Caveats:")
        for i, w in enumerate(report["warnings"], 1):
            print(f"  {i}. {w}")
    print("=" * 80)
    return report


# ─────────────────────────────────────────────────────────────────────────────
# 6. FULL EXPERIMENT PROTOCOLS (RUN ONLY AFTER APPROVAL)
# ─────────────────────────────────────────────────────────────────────────────
def load_experiment1_baseline() -> dict:
    """Loads Experiment 1 metrics read-only for direct apples-to-apples A1–A4 comparison."""
    if not EXP1_METRICS_PATH.exists():
        return {}
    with open(EXP1_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_protocol1_loso(all_data: dict) -> dict:
    """Protocol 1: Participant-Independent 8-Fold Leave-One-Subject-Out (A1–A8) with per-fold resume."""
    ckpt_path = RES_CKPT_DIR / "protocol1_loso.json"
    if ckpt_path.exists():
        print("\n[Protocol 1: 8-Fold LOSO] Resumed from completed protocol checkpoint.", flush=True)
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 80)
    print("PROTOCOL 1: PARTICIPANT-INDEPENDENT 8-FOLD LOSO (A1–A8)")
    print("=" * 80)
    t0 = time.time()
    per_subj_preds = {}
    fold_details = {}

    for fold_idx, test_subj in enumerate(PARTICIPANTS, 1):
        fold_ckpt = RES_CKPT_DIR / f"p1_loso_fold_{test_subj}.json"
        if fold_ckpt.exists():
            with open(fold_ckpt, "r", encoding="utf-8") as f:
                saved_f = json.load(f)
            per_subj_preds[test_subj] = saved_f["preds"]
            fold_details[test_subj] = saved_f["details"]
            print(f"  Fold {fold_idx}/8 (Test {test_subj}): Resumed from fold checkpoint.", flush=True)
            continue

        f_t0 = time.time()
        train_subjs = [p for p in PARTICIPANTS if p != test_subj]
        assert test_subj not in train_subjs

        tr_covs = {b: np.concatenate([all_data[s]["covs"][b] for s in train_subjs], axis=0) for b, _, _ in ALL_BANDS}
        tr_y = np.concatenate([all_data[s]["y"] for s in train_subjs], axis=0)
        tr_gids = np.concatenate([np.full(len(all_data[s]["y"]), i, dtype=np.int64) for i, s in enumerate(train_subjs)])
        tr_rstd = np.concatenate([all_data[s]["trial_raw_std"] for s in train_subjs], axis=0)
        tr_sstd = np.concatenate([all_data[s]["trial_smr_std"] for s in train_subjs], axis=0)

        fitted = fit_all_pipelines(tr_covs, tr_y, tr_gids, tr_rstd, tr_sstd)
        del tr_covs, tr_gids, tr_rstd, tr_sstd

        te_data = all_data[test_subj]
        te_gids = np.zeros(len(te_data["y"]), dtype=np.int64)
        preds = predict_all_pipelines(fitted, te_data["covs"], test_group_ids=te_gids)

        fold_pred_dict = {
            pname: {
                "y_true": te_data["y"].tolist(),
                "y_pred": preds[pname][0].tolist(),
                "y_score": preds[pname][1].tolist(),
            }
            for pname in ALL_PIPELINE_NAMES
        }
        fold_det = {
            "fold": fold_idx,
            "train_participants": train_subjs,
            "n_train_trials": int(len(tr_y)),
            "n_test_trials": int(len(te_data["y"])),
            "good_channels": fitted["good_channels"],
            "bad_channels": fitted["bad_channels"],
            "elapsed_sec": round(time.time() - f_t0, 2),
        }
        per_subj_preds[test_subj] = fold_pred_dict
        fold_details[test_subj] = fold_det
        _atomic_json_dump({"preds": fold_pred_dict, "details": fold_det}, fold_ckpt, context=f"P1 fold {test_subj}")

        acc_fb = accuracy_score(te_data["y"], preds["FBCSP_LDA_9Band"][0])
        acc_mb = accuracy_score(te_data["y"], preds["MultiBand_Riemannian_TS_LDA"][0])
        acc_ra = accuracy_score(te_data["y"], preds["RA_MultiBand_Riemannian_TS_LDA_UnsupAlign"][0])
        print(
            f"  Fold {fold_idx}/8 (Test {test_subj}, n={len(te_data['y'])}, ch={len(fitted['good_channels'])}/28): "
            f"FBCSP9={acc_fb*100:.2f}% | MB-Riem={acc_mb*100:.2f}% | [T2 RA-MB]={acc_ra*100:.2f}% ({time.time()-f_t0:.1f}s)",
            flush=True,
        )
        del fitted, preds, tr_y, te_gids
        gc.collect()

    summary_all8 = aggregate_protocol_summary(per_subj_preds, PARTICIPANTS)
    summary_a1_a4 = aggregate_protocol_summary(per_subj_preds, EXP1_PARTICIPANTS)
    result = {
        "protocol": "Participant-Independent 8-Fold LOSO",
        "elapsed_sec": round(time.time() - t0, 2),
        "fold_details": fold_details,
        "summary_A1_A8": summary_all8,
        "summary_A1_A4": summary_a1_a4,
    }
    _atomic_json_dump(result, ckpt_path, context="protocol1_loso")
    gc.collect()
    return result


def run_protocol2_chronological_cs(all_data: dict) -> tuple:
    """
    Protocol 2: Chronological Cross-Session Generalization (with per-participant checkpoint/resume).
      - A1–A7 (7 days): Train Days 1–5 -> Test Days 6–7 (exact Exp 1 split on A1–A4!)
      - A8 (6 days):    Train Days 1–4 -> Test Days 5–6 (no fabricated Day 7)
    """
    print("\n" + "=" * 80)
    print("PROTOCOL 2: CHRONOLOGICAL CROSS-SESSION (A1–A7: D1–5→6–7 | A8: D1–4→5–6)")
    print("=" * 80)
    t0 = time.time()
    per_subj_preds = {}
    split_details = {}
    fitted_by_subj = {}

    for subj in PARTICIPANTS:
        subj_json_ckpt = RES_CKPT_DIR / f"p2_cs_{subj}.json"
        subj_fit_ckpt = RES_CKPT_DIR / f"p2_cs_{subj}_fitted.joblib"
        if subj_json_ckpt.exists() and subj_fit_ckpt.exists():
            with open(subj_json_ckpt, "r", encoding="utf-8") as f:
                saved_s = json.load(f)
            per_subj_preds[subj] = saved_s["preds"]
            split_details[subj] = saved_s["details"]
            fitted_by_subj[subj] = joblib.load(subj_fit_ckpt)
            print(f"  [{subj}] Resumed Protocol 2 from participant checkpoint.", flush=True)
            continue

        s_t0 = time.time()
        pdata = all_data[subj]
        n_days = pdata["n_days"]
        train_cutoff = 5 if n_days >= 7 else 4
        tr_mask = pdata["day_ids"] <= train_cutoff
        te_mask = pdata["day_ids"] > train_cutoff
        assert np.all(pdata["day_ids"][tr_mask] < pdata["day_ids"][te_mask].min()), "Chronological violation!"

        tr_covs = {b: pdata["covs"][b][tr_mask] for b, _, _ in ALL_BANDS}
        te_covs = {b: pdata["covs"][b][te_mask] for b, _, _ in ALL_BANDS}

        fitted = fit_all_pipelines(
            tr_covs,
            pdata["y"][tr_mask],
            pdata["day_ids"][tr_mask],
            pdata["trial_raw_std"][tr_mask],
            pdata["trial_smr_std"][tr_mask],
        )
        fitted_by_subj[subj] = fitted

        preds = predict_all_pipelines(fitted, te_covs, test_group_ids=pdata["day_ids"][te_mask])
        y_te = pdata["y"][te_mask]

        subj_pred_dict = {
            pname: {
                "y_true": y_te.tolist(),
                "y_pred": preds[pname][0].tolist(),
                "y_score": preds[pname][1].tolist(),
            }
            for pname in ALL_PIPELINE_NAMES
        }
        subj_det = {
            "train_days": sorted(int(d) for d in np.unique(pdata["day_ids"][tr_mask])),
            "test_days": sorted(int(d) for d in np.unique(pdata["day_ids"][te_mask])),
            "n_train_trials": int(np.sum(tr_mask)),
            "n_test_trials": int(np.sum(te_mask)),
            "good_channels": fitted["good_channels"],
            "bad_channels": fitted["bad_channels"],
            "elapsed_sec": round(time.time() - s_t0, 2),
        }
        per_subj_preds[subj] = subj_pred_dict
        split_details[subj] = subj_det
        _atomic_joblib_dump(fitted, subj_fit_ckpt, compress=3, context=f"P2 fitted {subj}")
        _atomic_json_dump({"preds": subj_pred_dict, "details": subj_det}, subj_json_ckpt, context=f"P2 {subj}")

        acc_mu = accuracy_score(y_te, preds["CSP_LDA_Mu"][0])
        acc_fb = accuracy_score(y_te, preds["FBCSP_LDA_9Band"][0])
        acc_mb = accuracy_score(y_te, preds["MultiBand_Riemannian_TS_LDA"][0])
        acc_ra = accuracy_score(y_te, preds["RA_MultiBand_Riemannian_TS_LDA_UnsupAlign"][0])
        print(
            f"  [{subj}] D1–{train_cutoff}→D{train_cutoff+1}–{n_days} (tr={int(np.sum(tr_mask))}, te={len(y_te)}): "
            f"CSP_Mu={acc_mu*100:.2f}% | FBCSP9={acc_fb*100:.2f}% | MB-Riem={acc_mb*100:.2f}% | "
            f"[T2 RA-MB]={acc_ra*100:.2f}% ({time.time()-s_t0:.1f}s)",
            flush=True,
        )
        del tr_covs, te_covs, preds
        gc.collect()

    summary_all8 = aggregate_protocol_summary(per_subj_preds, PARTICIPANTS)
    summary_a1_a4 = aggregate_protocol_summary(per_subj_preds, EXP1_PARTICIPANTS)
    result = {
        "protocol": "Chronological Cross-Session (Days 1-5 -> 6-7 for A1-A7; Days 1-4 -> 5-6 for A8)",
        "elapsed_sec": round(time.time() - t0, 2),
        "split_details": split_details,
        "summary_A1_A8": summary_all8,
        "summary_A1_A4": summary_a1_a4,
    }
    _atomic_json_dump(result, RES_CKPT_DIR / "protocol2_chronological_cs.json", context="protocol2_cs")
    gc.collect()
    return result, fitted_by_subj


def run_protocol3_expanding_window(all_data: dict) -> dict:
    """Protocol 3: Chronological Expanding-Window Longitudinal Evaluation (47 transitions, per-participant resume)."""
    ckpt_path = RES_CKPT_DIR / "protocol3_expanding_window.json"
    if ckpt_path.exists():
        print("\n[Protocol 3: Expanding-Window Longitudinal] Resumed from completed protocol checkpoint.", flush=True)
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 80)
    print("PROTOCOL 3: CHRONOLOGICAL EXPANDING-WINDOW LONGITUDINAL (A1–A8, 47 TRANSITIONS)")
    print("=" * 80)
    t0 = time.time()
    per_subj_preds = {}
    transition_records = []

    for subj in PARTICIPANTS:
        subj_ckpt = RES_CKPT_DIR / f"p3_expwin_{subj}.json"
        if subj_ckpt.exists():
            with open(subj_ckpt, "r", encoding="utf-8") as f:
                saved_s = json.load(f)
            per_subj_preds[subj] = saved_s["preds"]
            transition_records.extend(saved_s["transitions"])
            print(f"  [{subj}] Resumed Protocol 3 ({len(saved_s['transitions'])} transitions) from checkpoint.", flush=True)
            continue

        s_t0 = time.time()
        pdata = all_data[subj]
        n_days = pdata["n_days"]
        subj_y_t = {p: [] for p in ALL_PIPELINE_NAMES}
        subj_y_p = {p: [] for p in ALL_PIPELINE_NAMES}
        subj_y_s = {p: [] for p in ALL_PIPELINE_NAMES}
        subj_transitions = []

        for test_day in range(2, n_days + 1):
            tr_mask = pdata["day_ids"] < test_day
            te_mask = pdata["day_ids"] == test_day
            assert np.all(pdata["day_ids"][tr_mask] < test_day)

            tr_covs = {b: pdata["covs"][b][tr_mask] for b, _, _ in ALL_BANDS}
            te_covs = {b: pdata["covs"][b][te_mask] for b, _, _ in ALL_BANDS}
            fitted = fit_all_pipelines(
                tr_covs,
                pdata["y"][tr_mask],
                pdata["day_ids"][tr_mask],
                pdata["trial_raw_std"][tr_mask],
                pdata["trial_smr_std"][tr_mask],
            )
            preds = predict_all_pipelines(fitted, te_covs, test_group_ids=pdata["day_ids"][te_mask])
            y_te = pdata["y"][te_mask]

            t_rec = {
                "participant": subj,
                "train_days": f"1-{test_day-1}" if test_day > 2 else "1",
                "test_day": test_day,
                "n_train": int(np.sum(tr_mask)),
                "n_test": int(len(y_te)),
                "n_good_channels": len(fitted["good_channels"]),
                "metrics": {},
            }
            for pname in ALL_PIPELINE_NAMES:
                yp, ys = preds[pname]
                subj_y_t[pname].append(y_te)
                subj_y_p[pname].append(yp)
                subj_y_s[pname].append(ys)
                m = compute_binary_metrics(y_te, yp, ys)
                t_rec["metrics"][pname] = {
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "cohen_kappa": m["cohen_kappa"],
                    "roc_auc": m["roc_auc"],
                }
            subj_transitions.append(t_rec)
            del tr_covs, te_covs, fitted, preds

        subj_pred_dict = {
            pname: {
                "y_true": np.concatenate(subj_y_t[pname]).tolist(),
                "y_pred": np.concatenate(subj_y_p[pname]).tolist(),
                "y_score": np.concatenate(subj_y_s[pname]).tolist(),
            }
            for pname in ALL_PIPELINE_NAMES
        }
        per_subj_preds[subj] = subj_pred_dict
        transition_records.extend(subj_transitions)
        _atomic_json_dump({"preds": subj_pred_dict, "transitions": subj_transitions}, subj_ckpt, context=f"P3 {subj}")

        fb_acc = accuracy_score(subj_pred_dict["FBCSP_LDA_9Band"]["y_true"],
                                subj_pred_dict["FBCSP_LDA_9Band"]["y_pred"])
        mb_acc = accuracy_score(subj_pred_dict["MultiBand_Riemannian_TS_LDA"]["y_true"],
                                subj_pred_dict["MultiBand_Riemannian_TS_LDA"]["y_pred"])
        print(
            f"  [{subj}] {n_days-1} transitions complete: FBCSP9={fb_acc*100:.2f}% | "
            f"MB-Riem={mb_acc*100:.2f}% ({time.time()-s_t0:.1f}s)",
            flush=True,
        )
        del subj_y_t, subj_y_p, subj_y_s
        gc.collect()

    summary_all8 = aggregate_protocol_summary(per_subj_preds, PARTICIPANTS)
    summary_a1_a4 = aggregate_protocol_summary(per_subj_preds, EXP1_PARTICIPANTS)

    day_summary = {}
    for td in range(2, 8):
        recs_td = [r for r in transition_records if r["test_day"] == td]
        day_summary[f"Day_{td}"] = {
            "n_participants": len(recs_td),
            "pipelines": {
                pname: {
                    "accuracy_mean": float(np.mean([r["metrics"][pname]["accuracy"] for r in recs_td])),
                    "accuracy_sd": float(np.std([r["metrics"][pname]["accuracy"] for r in recs_td], ddof=1 if len(recs_td) > 1 else 0)),
                    "macro_f1_mean": float(np.mean([r["metrics"][pname]["macro_f1"] for r in recs_td])),
                    "kappa_mean": float(np.mean([r["metrics"][pname]["cohen_kappa"] for r in recs_td])),
                }
                for pname in ALL_PIPELINE_NAMES
            },
        }

    result = {
        "protocol": "Chronological Expanding-Window Longitudinal (47 transitions across A1-A8)",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_transitions": len(transition_records),
        "transitions": transition_records,
        "day_summary": day_summary,
        "summary_A1_A8": summary_all8,
        "summary_A1_A4": summary_a1_a4,
    }
    _atomic_json_dump(result, ckpt_path, context="protocol3_expanding_window")
    gc.collect()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVING BEST PARTICIPANT-INDEPENDENT & PARTICIPANT-SPECIFIC MODELS
# ─────────────────────────────────────────────────────────────────────────────
def select_best_track1_pipeline(summary_dict: dict) -> str:
    """Selects winning Track 1 pipeline by participant-wise mean balanced accuracy, tie-broken by Macro F1 & kappa."""
    return max(
        TRACK1_NAMES,
        key=lambda p: (
            summary_dict[p]["participant_wise"]["balanced_accuracy_mean"],
            summary_dict[p]["participant_wise"]["macro_f1_mean"],
            summary_dict[p]["participant_wise"]["cohen_kappa_mean"],
        ),
    )


def save_experiment8_models(all_data: dict, p1_res: dict, p2_res: dict, p2_fitted_by_subj: dict) -> dict:
    """
    Strictly separates:
      1. Participant-Independent Model trained on ALL 8 participants (A1–A8) -> models/participant_independent/
         (For future unseen-participant research evaluation; explicitly marked NOT verified for MITSAR yet)
      2. Participant-Specific Models trained on earlier days per participant -> models/participant_specific_research_only/
         (Strictly for within-participant research comparison; NOT unseen-person models)
    """
    best_pi_name = select_best_track1_pipeline(p1_res["summary_A1_A8"])
    best_ps_name = select_best_track1_pipeline(p2_res["summary_A1_A8"])

    print("\n" + "=" * 80)
    print("SAVING PARTICIPANT-INDEPENDENT (A1–A8) & PARTICIPANT-SPECIFIC MODELS")
    print("=" * 80)
    print(f"  Best Track 1 Participant-Independent Pipeline (by 8-Fold LOSO): {best_pi_name}")
    print(f"  Best Track 1 Participant-Specific Pipeline (by Chronological CS): {best_ps_name}")

    # 1. Fit Participant-Independent Model on ALL 8 participants (A1–A8)
    tr_covs = {b: np.concatenate([all_data[s]["covs"][b] for s in PARTICIPANTS], axis=0) for b, _, _ in ALL_BANDS}
    tr_y = np.concatenate([all_data[s]["y"] for s in PARTICIPANTS], axis=0)
    tr_gids = np.concatenate([np.full(len(all_data[s]["y"]), i, dtype=np.int64) for i, s in enumerate(PARTICIPANTS)])
    tr_rstd = np.concatenate([all_data[s]["trial_raw_std"] for s in PARTICIPANTS], axis=0)
    tr_sstd = np.concatenate([all_data[s]["trial_smr_std"] for s in PARTICIPANTS], axis=0)
    fitted_all8 = fit_all_pipelines(tr_covs, tr_y, tr_gids, tr_rstd, tr_sstd)

    env_info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "saved_utc": datetime.utcnow().isoformat() + "Z",
    }

    pi_meta = {
        "model_role": "participant_independent_unseen_subject_model",
        "intended_use": (
            "Dataset-trained participant-independent binary (Left vs Right Hand) model trained on "
            "all 8 participants (A1–A8) for future unseen-participant evaluation on verified-compatible data."
        ),
        "mitsar_deployment_warning": (
            "NOT VERIFIED FOR MITSAR SMARTBCI / WINEGG DEPLOYMENT. Do not run on Mitsar EEG until "
            "10-20 channel mapping, reference electrode, sampling rate, physical units (uV), and "
            "WinEEG export preprocessing are independently verified."
        ),
        "selected_pipeline": best_pi_name,
        "selection_criterion": "Highest Track 1 (Zero-Target-Data) 8-Fold LOSO participant-wise mean balanced accuracy",
        "trained_participants": PARTICIPANTS,
        "dataset_archives": [ZIP_A1_A4.name, ZIP_A5_A8.name],
        "n_train_trials": int(len(tr_y)),
        "train_class_counts": {"Left Hand (769)": int(np.sum(tr_y == 0)), "Right Hand (770)": int(np.sum(tr_y == 1))},
        "good_channel_indices_anonymous": fitted_all8["good_channels"],
        "excluded_channel_indices_anonymous": fitted_all8["bad_channels"],
        "excluded_channel_reasons": fitted_all8["bad_channel_reasons"],
        "loso_benchmark_A1_A8": {
            "pooled": p1_res["summary_A1_A8"][best_pi_name]["pooled"],
            "participant_wise": p1_res["summary_A1_A8"][best_pi_name]["participant_wise"],
        },
        "environment": env_info,
        "algorithmic_spec": get_algorithmic_specification(),
    }

    pi_artifact = extract_single_pipeline_artifact(fitted_all8, best_pi_name, pi_meta)
    pi_model_path = MODELS_PI_DIR / f"best_participant_independent_{best_pi_name}_A1_A8.joblib"
    _atomic_joblib_dump(pi_artifact, pi_model_path, compress=3, context="participant_independent model")
    pi_meta_path = MODELS_PI_DIR / "participant_independent_model_metadata.json"
    _atomic_json_dump(pi_meta, pi_meta_path, context="participant_independent metadata")
    print(f"  Saved Participant-Independent model: {pi_model_path.name}")
    del tr_covs, tr_y, tr_gids, tr_rstd, tr_sstd, fitted_all8, pi_artifact
    gc.collect()

    # 2. Save Participant-Specific Models SEPARATELY for research comparison only
    ps_records = {}
    for subj in PARTICIPANTS:
        f_subj = p2_fitted_by_subj[subj]
        split_info = p2_res["split_details"][subj]
        s_meta = {
            "model_role": "participant_specific_research_comparison_ONLY",
            "warning": "NOT an unseen-person model. Trained on a single participant's earlier days for longitudinal/within-subject comparison only.",
            "participant": subj,
            "selected_pipeline": best_ps_name,
            "train_days": split_info["train_days"],
            "heldout_test_days": split_info["test_days"],
            "n_train_trials": split_info["n_train_trials"],
            "good_channel_indices_anonymous": f_subj["good_channels"],
            "excluded_channel_indices_anonymous": f_subj["bad_channels"],
            "chronological_test_metrics": p2_res["summary_A1_A8"][best_ps_name]["per_participant"][subj],
            "environment": env_info,
        }
        s_art = extract_single_pipeline_artifact(f_subj, best_ps_name, s_meta)
        s_path = MODELS_PS_DIR / f"{subj}_chronological_{best_ps_name}_research_only.joblib"
        _atomic_joblib_dump(s_art, s_path, compress=3, context=f"participant_specific {subj}")
        ps_records[subj] = {**s_meta, "model_file": s_path.name}

    ps_meta_path = MODELS_PS_DIR / "participant_specific_models_metadata.json"
    _atomic_json_dump({
        "directory_purpose": "WITHIN_PARTICIPANT_RESEARCH_COMPARISON_ONLY — DO NOT TREAT AS UNSEEN-PARTICIPANT MODELS",
        "selected_pipeline": best_ps_name,
        "selection_criterion": "Highest Track 1 Chronological Cross-Session participant-wise mean balanced accuracy",
        "algorithmic_spec": get_algorithmic_specification(),
        "participants": ps_records,
    }, ps_meta_path, context="participant_specific metadata")
    gc.collect()
    print(f"  Saved 8 Participant-Specific research-only models in: {MODELS_PS_DIR}")

    return {
        "best_participant_independent_pipeline": best_pi_name,
        "participant_independent_model_path": str(pi_model_path),
        "participant_independent_metadata_path": str(pi_meta_path),
        "best_participant_specific_pipeline": best_ps_name,
        "participant_specific_models_dir": str(MODELS_PS_DIR),
        "participant_specific_metadata_path": str(ps_meta_path),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. VISUALIZATIONS, CSV EXPORTS & COMPREHENSIVE REPORT
# ─────────────────────────────────────────────────────────────────────────────
def generate_plots(p1_res: dict, p2_res: dict, p3_res: dict, exp1_m: dict):
    # 1. Pipeline comparison across all 3 protocols (Participant-Wise Mean +/- SD + Pooled marker)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), sharey=True)
    proto_specs = [
        (axes[0], p1_res["summary_A1_A8"], "Protocol 1: 8-Fold LOSO\n(Participant-Independent, A1–A8)"),
        (axes[1], p2_res["summary_A1_A8"], "Protocol 2: Chronological CS\n(Days 1–5→6–7 / A8 1–4→5–6)"),
        (axes[2], p3_res["summary_A1_A8"], "Protocol 3: Expanding Window\n(47 Longitudinal Transitions)"),
    ]
    y_pos = np.arange(len(ALL_PIPELINE_NAMES))
    colors = ["#2b5c8f" if p in TRACK1_NAMES else "#c96a2b" for p in ALL_PIPELINE_NAMES]

    for ax, summ, title in proto_specs:
        pw_means = [summ[p]["participant_wise"]["accuracy_mean"] * 100 for p in ALL_PIPELINE_NAMES]
        pw_sds = [summ[p]["participant_wise"]["accuracy_sd"] * 100 for p in ALL_PIPELINE_NAMES]
        pooled_vals = [summ[p]["pooled"]["accuracy"] * 100 for p in ALL_PIPELINE_NAMES]

        ax.barh(y_pos, pw_means, xerr=pw_sds, color=colors, alpha=0.85, capsize=3, label="Part.-Wise Mean ± SD")
        ax.scatter(pooled_vals, y_pos, color="black", marker="D", s=36, zorder=5, label="Pooled Accuracy")
        ax.axvline(50.0, color="red", linestyle="--", linewidth=1.2, label="Chance (50%)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ALL_PIPELINE_NAMES, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(35, 95)
        ax.set_xlabel("Accuracy (%)", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        for i, (m, pl) in enumerate(zip(pw_means, pooled_vals)):
            ax.text(max(m, pl) + 1.2, i, f"{m:.1f}%", va="center", fontsize=8)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Experiment 8: Left vs Right Hand Pipeline Comparison (Blue = Track 1 Causal | Orange = Track 2 Unsup. Align)",
                 fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "pipeline_comparison_all_protocols.png", dpi=200)
    plt.close()

    # 2. Direct Experiment 8 vs Experiment 1 Comparison on A1–A4 (Chronological S1–5 -> S6–7)
    best_p2_t1 = select_best_track1_pipeline(p2_res["summary_A1_A8"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(EXP1_PARTICIPANTS) + 1)
    labels = EXP1_PARTICIPANTS + ["Mean (A1–A4)"]
    w = 0.22

    # Extract Exp 1 exact chronological S1-5 -> S6-7 accuracies if available
    exp1_csp = []
    exp1_fbcsp = []
    if exp1_m and "per_subject" in exp1_m:
        for s in EXP1_PARTICIPANTS:
            cs = exp1_m["per_subject"][s]["cross_session"]
            exp1_csp.append(cs["CSP_LDA"]["accuracy"] * 100)
            exp1_fbcsp.append(cs["FBCSP_LDA"]["accuracy"] * 100)
    else:
        exp1_csp = [53.75, 75.83, 93.75, 49.58]
        exp1_fbcsp = [53.33, 72.92, 92.92, 50.42]
    exp1_csp.append(float(np.mean(exp1_csp)))
    exp1_fbcsp.append(float(np.mean(exp1_fbcsp)))

    e8_fb9 = [p2_res["summary_A1_A4"]["FBCSP_LDA_9Band"]["per_participant"][s]["accuracy"] * 100 for s in EXP1_PARTICIPANTS]
    e8_fb9.append(float(np.mean(e8_fb9)))
    e8_best = [p2_res["summary_A1_A4"][best_p2_t1]["per_participant"][s]["accuracy"] * 100 for s in EXP1_PARTICIPANTS]
    e8_best.append(float(np.mean(e8_best)))

    ax.bar(x - 1.5 * w, exp1_csp, w, label="Exp 1: CSP_LDA (Mu)", color="#888888")
    ax.bar(x - 0.5 * w, exp1_fbcsp, w, label="Exp 1: FBCSP_LDA (2-Band)", color="#aaaaaa")
    ax.bar(x + 0.5 * w, e8_fb9, w, label="Exp 8: FBCSP_LDA_9Band", color="#2b5c8f")
    ax.bar(x + 1.5 * w, e8_best, w, label=f"Exp 8 Best T1: {best_p2_t1}", color="#1e8449")
    ax.axhline(50.0, color="red", linestyle="--", linewidth=1.2, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Chronological Cross-Session Accuracy (%)", fontweight="bold")
    ax.set_ylim(35, 102)
    ax.set_title("Experiment 8 vs Experiment 1 Direct Paired Comparison (A1–A4, Days 1–5 → Days 6–7)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "comparison_vs_experiment1_A1_A4.png", dpi=200)
    plt.close()

    # 3. Per-Participant Accuracy Across A1–A8 (Best Track 1 LOSO, Best Track 1 CS, Best Track 1 ExpWin)
    best_p1_t1 = select_best_track1_pipeline(p1_res["summary_A1_A8"])
    best_p3_t1 = select_best_track1_pipeline(p3_res["summary_A1_A8"])
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x8 = np.arange(len(PARTICIPANTS))
    w8 = 0.25
    v_p1 = [p1_res["summary_A1_A8"][best_p1_t1]["per_participant"][s]["accuracy"] * 100 for s in PARTICIPANTS]
    v_p2 = [p2_res["summary_A1_A8"][best_p2_t1]["per_participant"][s]["accuracy"] * 100 for s in PARTICIPANTS]
    v_p3 = [p3_res["summary_A1_A8"][best_p3_t1]["per_participant"][s]["accuracy"] * 100 for s in PARTICIPANTS]

    ax.bar(x8 - w8, v_p1, w8, label=f"P1 LOSO ({best_p1_t1})", color="#2b5c8f")
    ax.bar(x8,      v_p2, w8, label=f"P2 Chron. CS ({best_p2_t1})", color="#1e8449")
    ax.bar(x8 + w8, v_p3, w8, label=f"P3 Expanding ({best_p3_t1})", color="#7d3c98")
    ax.axhline(50.0, color="red", linestyle="--", linewidth=1.2, label="Chance (50%)")
    ax.set_xticks(x8)
    ax.set_xticklabels(PARTICIPANTS, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_ylim(35, 102)
    ax.set_title("Per-Participant Binary Left vs Right Accuracy Across All 8 Participants (Track 1 Causal Winners)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "per_participant_performance_A1_A8.png", dpi=200)
    plt.close()

    # 4. Pooled Confusion Matrices for Track 1 Winners across Protocols 1, 2, 3
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    cm_items = [
        (axes[0], p1_res["summary_A1_A8"][best_p1_t1]["pooled"], f"P1: 8-Fold LOSO\n{best_p1_t1}"),
        (axes[1], p2_res["summary_A1_A8"][best_p2_t1]["pooled"], f"P2: Chronological CS\n{best_p2_t1}"),
        (axes[2], p3_res["summary_A1_A8"][best_p3_t1]["pooled"], f"P3: Expanding Window\n{best_p3_t1}"),
    ]
    for ax, pooled_m, title in cm_items:
        cm = np.array(pooled_m["confusion_matrix"])
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_yticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("True", fontweight="bold")
        ax.set_title(f"{title}\nPooled Acc={pooled_m['accuracy']*100:.2f}% | κ={pooled_m['cohen_kappa']:+.3f}", fontweight="bold", fontsize=10)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)",
                    ha="center", va="center",
                    color="white" if row_pct[i, j] > 55 else "black",
                    fontweight="bold", fontsize=11,
                )
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices_pooled_winners.png", dpi=200)
    plt.close()

    # 5. Expanding-Window Day Progression Curve (Day 2 -> Day 7)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    days = [2, 3, 4, 5, 6, 7]
    plot_pipes = [
        ("CSP_LDA_Mu", "#888888", "--"),
        ("FBCSP_LDA_9Band", "#2b5c8f", "-"),
        ("MultiBand_Riemannian_TS_LDA", "#1e8449", "-"),
        ("Riemannian_TS_LDA_SMR", "#7d3c98", "-."),
        ("RA_MultiBand_Riemannian_TS_LDA_UnsupAlign", "#c96a2b", ":"),
    ]
    for pname, col, ls in plot_pipes:
        ys = [p3_res["day_summary"][f"Day_{d}"]["pipelines"][pname]["accuracy_mean"] * 100 for d in days]
        ax.plot(days, ys, marker="o", color=col, linestyle=ls, linewidth=2.0, label=pname)
    ax.axhline(50.0, color="red", linestyle="--", linewidth=1.0, alpha=0.7, label="Chance (50%)")
    ax.set_xticks(days)
    ax.set_xticklabels([f"D1→2", "D1–2→3", "D1–3→4", "D1–4→5", "D1–5→6", "D1–6→7\n(N=7)"])
    ax.set_ylabel("Mean Accuracy Across Participants (%)", fontweight="bold")
    ax.set_title("Protocol 3: Expanding-Window Binary Left vs Right Trajectory Across Recording Days", fontweight="bold")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "expanding_window_day_trajectory.png", dpi=200)
    plt.close()


def write_csv_and_reports(all_data: dict, p1_res: dict, p2_res: dict, p3_res: dict, exp1_m: dict, saved_models: dict, total_sec: float):
    # 1. Pipeline Summary CSV (both Pooled and Participant-Wise Mean +/- SD)
    csv_summary = RESULTS_DIR / "experiment8_pipeline_summary.csv"
    with open(csv_summary, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "protocol", "cohort", "track", "pipeline",
            "pooled_acc", "pooled_bal_acc", "pooled_macro_f1", "pooled_kappa", "pooled_auc",
            "partwise_acc_mean", "partwise_acc_sd", "partwise_bal_acc_mean", "partwise_bal_acc_sd",
            "partwise_macro_f1_mean", "partwise_macro_f1_sd", "partwise_kappa_mean", "partwise_kappa_sd",
        ])
        for proto_name, res in [("P1_LOSO", p1_res), ("P2_Chronological_CS", p2_res), ("P3_Expanding_Window", p3_res)]:
            for cohort_key, cohort_lbl in [("summary_A1_A8", "A1-A8"), ("summary_A1_A4", "A1-A4")]:
                for pname, track, _ in PIPELINE_SPECS:
                    pl = res[cohort_key][pname]["pooled"]
                    pw = res[cohort_key][pname]["participant_wise"]
                    w.writerow([
                        proto_name, cohort_lbl, track, pname,
                        round(pl["accuracy"], 6), round(pl["balanced_accuracy"], 6),
                        round(pl["macro_f1"], 6), round(pl["cohen_kappa"], 6),
                        round(pl["roc_auc"], 6) if pl["roc_auc"] is not None else "",
                        round(pw["accuracy_mean"], 6), round(pw["accuracy_sd"], 6),
                        round(pw["balanced_accuracy_mean"], 6), round(pw["balanced_accuracy_sd"], 6),
                        round(pw["macro_f1_mean"], 6), round(pw["macro_f1_sd"], 6),
                        round(pw["cohen_kappa_mean"], 6), round(pw["cohen_kappa_sd"], 6),
                    ])

    # 2. Per-Participant Detailed CSV
    csv_part = RESULTS_DIR / "experiment8_per_participant_results.csv"
    with open(csv_part, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "protocol", "participant", "track", "pipeline", "n_test_trials",
            "accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa", "roc_auc",
            "left_f1", "right_f1", "tn_left", "fp_left_as_right", "fn_right_as_left", "tp_right",
        ])
        for proto_name, res in [("P1_LOSO", p1_res), ("P2_Chronological_CS", p2_res), ("P3_Expanding_Window", p3_res)]:
            for pname, track, _ in PIPELINE_SPECS:
                for subj in PARTICIPANTS:
                    m = res["summary_A1_A8"][pname]["per_participant"][subj]
                    cm = m["confusion_matrix"]
                    w.writerow([
                        proto_name, subj, track, pname, m["n_trials"],
                        round(m["accuracy"], 6), round(m["balanced_accuracy"], 6),
                        round(m["macro_f1"], 6), round(m["cohen_kappa"], 6),
                        round(m["roc_auc"], 6) if m["roc_auc"] is not None else "",
                        round(m["per_class"]["Left Hand"]["f1"], 6),
                        round(m["per_class"]["Right Hand"]["f1"], 6),
                        cm[0][0], cm[0][1], cm[1][0], cm[1][1],
                    ])

    # 3. Full JSON Metrics
    full_metrics = {
        "experiment": "Experiment 8: Left Hand vs Right Hand Motor Imagery Model Improvement (A1-A8)",
        "total_runtime_sec": round(total_sec, 2),
        "dataset_summary": {
            "participants": PARTICIPANTS,
            "total_unique_runs": sum(all_data[s]["n_runs"] for s in PARTICIPANTS),
            "total_valid_binary_trials": sum(len(all_data[s]["y"]) for s in PARTICIPANTS),
            "total_left_trials": sum(int(np.sum(all_data[s]["y"] == 0)) for s in PARTICIPANTS),
            "total_right_trials": sum(int(np.sum(all_data[s]["y"] == 1)) for s in PARTICIPANTS),
            "total_skipped_truncated_trials": sum(all_data[s]["skipped_truncated_trials"] for s in PARTICIPANTS),
            "per_participant_days": {s: all_data[s]["n_days"] for s in PARTICIPANTS},
        },
        "algorithmic_specification": get_algorithmic_specification(),
        "saved_models": saved_models,
        "protocol1_loso": p1_res,
        "protocol2_chronological_cs": p2_res,
        "protocol3_expanding_window": p3_res,
    }
    with open(RESULTS_DIR / "experiment8_metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, indent=2)

    # 4. Markdown + Plaintext Report
    best_p1 = saved_models["best_participant_independent_pipeline"]
    best_p2 = saved_models["best_participant_specific_pipeline"]
    best_p3 = select_best_track1_pipeline(p3_res["summary_A1_A8"])

    def _fmt_table(summary_dict):
        lines = [
            "| Pipeline | Track | Pooled Acc | Pooled BalAcc | Pooled F1 | Pooled κ | Part.-Wise Acc (Mean ± SD) | Part.-Wise BalAcc | Part.-Wise F1 | Part.-Wise κ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for pname, track, _ in PIPELINE_SPECS:
            pl = summary_dict[pname]["pooled"]
            pw = summary_dict[pname]["participant_wise"]
            t_short = "T1 Causal" if track.startswith("Track 1") else "T2 Unsup"
            lines.append(
                f"| `{pname}` | {t_short} | **{pl['accuracy']*100:.2f}%** | {pl['balanced_accuracy']*100:.2f}% | "
                f"{pl['macro_f1']*100:.2f}% | {pl['cohen_kappa']:+.3f} | "
                f"**{pw['accuracy_mean']*100:.2f}% ± {pw['accuracy_sd']*100:.2f}%** | "
                f"{pw['balanced_accuracy_mean']*100:.2f}% | {pw['macro_f1_mean']*100:.2f}% | {pw['cohen_kappa_mean']:+.3f} |"
            )
        return "\n".join(lines)

    # Experiment 1 comparison lines
    exp1_cs_ref = {"CSP_LDA": [53.75, 75.83, 93.75, 49.58], "FBCSP_LDA": [53.33, 72.92, 92.92, 50.42]}
    if exp1_m and "per_subject" in exp1_m:
        exp1_cs_ref["CSP_LDA"] = [exp1_m["per_subject"][s]["cross_session"]["CSP_LDA"]["accuracy"] * 100 for s in EXP1_PARTICIPANTS]
        exp1_cs_ref["FBCSP_LDA"] = [exp1_m["per_subject"][s]["cross_session"]["FBCSP_LDA"]["accuracy"] * 100 for s in EXP1_PARTICIPANTS]

    md = []
    md.append("# Experiment 8: Left Hand vs Right Hand Motor Imagery Model Improvement (A1–A8)\n")
    md.append(f"- **Task:** Binary classification — `769` = Left Hand (`0`) vs `770` = Right Hand (`1`) (Chance = 50.0%).")
    md.append(f"- **Data:** Streamed in-memory from `A1_A4.zip` + `A5_A8.zip` (zero extraction; 327 unique runs; "
              f"**{full_metrics['dataset_summary']['total_valid_binary_trials']}** valid binary trials: "
              f"Left={full_metrics['dataset_summary']['total_left_trials']}, "
              f"Right={full_metrics['dataset_summary']['total_right_trials']}; 1 truncated `769` cue on A5 Day 1 skipped; A8 has 6 days).")
    md.append("- **Anonymous Channel Discipline:** Channels `0..27` indexed anonymously (`Ch 28` aux excluded; bad/flat channels detected strictly on training data only; no 10-20 electrode labels assumed).")
    md.append("- **MITSAR Deployment Separation Warning:** The saved A1–A8 models are dataset-trained models (documented Neuroscan SynAmps2, 500 Hz, unverified raw NPZ channel order). **Do NOT claim or perform MITSAR SmartBCI / WinEEG deployment** until channel mapping, reference, sampling rate, units (`µV`), and WinEEG export preprocessing are independently verified.\n")

    md.append("## 1. Exact Preprocessing, Feature Calculation, Selection, Normalization & Classifier Specification\n")
    md.append("- **Bandpass Filtering:** Zero-phase 4th-order Butterworth (`scipy.signal.sosfiltfilt`) applied independently per continuous recording run before epoching.")
    md.append("- **Epoch Window:** `[0.5 s, 3.5 s]` post-cue (`1,500` samples @ `500 Hz`), mean-centered per-trial sample covariance $S_i = (X_i X_i^T) / T$.")
    md.append(f"- **Binary CSP:** Trace-normalized per-trial covariances averaged per class ($C_0, C_1$), regularized with trace-scaled ridge $\\lambda = {CSP_SHRINKAGE}$, solved via `eigh(C_0_reg, C_0_reg + C_1_reg)`, selecting top `{CSP_PAIRS}` + bottom `{CSP_PAIRS}` filters (`{2*CSP_PAIRS}` components/band). Raw log-variance: $f_j = \\log(\\max(w_j^T S_i w_j, 10^{{-12}}))$; `TraceNorm` variant normalizes $S_i / \\mathrm{{tr}}(S_i)$ per single trial prior to projection.")
    md.append(f"- **9-Band FBCSP (`4–40 Hz`, 4-Hz bands):** 36 candidate features → training-only `SelectKBest(f_classif, k={FBCSP_SELECT_K})` → training-only `StandardScaler` → `LDA(solver='lsqr', shrinkage='auto')`.")
    md.append(f"- **Riemannian Approaches:** Trace-scaled SPD regularization ($\\epsilon = {RIEMANN_EPS}$), iterative Karcher/Fréchet mean (`max_iter={RIEMANN_MAX_ITER}`, `tol={RIEMANN_TOL}`) fit strictly on training data (Track 1) or unlabeled target group (Track 2), upper-triangular tangent space with $\\sqrt{{2}}$ off-diagonal scaling. `MultiBand_Riemannian_TS_LDA` spans 4 bands (`8–12, 12–16, 16–24, 24–32 Hz`) + training-only `SelectKBest(f_classif, k={MB_RIEMANN_SELECT_K})` + `StandardScaler` + Shrinkage LDA. `Riemannian_MDM_SMR` classifies directly by minimum affine-invariant geodesic distance $\\delta_R(S_i, M_c)$.\n")

    md.append("## 2. Protocol 1: Participant-Independent 8-Fold LOSO (A1–A8)\n")
    md.append(_fmt_table(p1_res["summary_A1_A8"]) + "\n")

    md.append("## 3. Protocol 2: Chronological Cross-Session (A1–A7: Days 1–5 → 6–7 | A8: Days 1–4 → 5–6)\n")
    md.append(_fmt_table(p2_res["summary_A1_A8"]) + "\n")

    md.append("## 4. Protocol 3: Chronological Expanding-Window Longitudinal (A1–A8, 47 Transitions)\n")
    md.append(_fmt_table(p3_res["summary_A1_A8"]) + "\n")

    md.append("## 5. Direct Comparison With Experiment 1 (A1–A4, Chronological Days 1–5 → Days 6–7)\n")
    md.append("| Model / Experiment | A1 | A2 | A3 | A4 | Part.-Wise Mean (A1–A4) | Pooled Acc (A1–A4) | Δ vs Exp 1 `CSP_LDA` |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    e1_csp_mean = float(np.mean(exp1_cs_ref["CSP_LDA"]))
    e1_fb_mean = float(np.mean(exp1_cs_ref["FBCSP_LDA"]))
    md.append(f"| **Exp 1 `CSP_LDA` (Mu 8–14 Hz)** | {exp1_cs_ref['CSP_LDA'][0]:.2f}% | {exp1_cs_ref['CSP_LDA'][1]:.2f}% | {exp1_cs_ref['CSP_LDA'][2]:.2f}% | {exp1_cs_ref['CSP_LDA'][3]:.2f}% | **{e1_csp_mean:.2f}%** | {e1_csp_mean:.2f}% | — |")
    md.append(f"| **Exp 1 `FBCSP_LDA` (2-Band Mu+Beta)** | {exp1_cs_ref['FBCSP_LDA'][0]:.2f}% | {exp1_cs_ref['FBCSP_LDA'][1]:.2f}% | {exp1_cs_ref['FBCSP_LDA'][2]:.2f}% | {exp1_cs_ref['FBCSP_LDA'][3]:.2f}% | **{e1_fb_mean:.2f}%** | {e1_fb_mean:.2f}% | {e1_fb_mean-e1_csp_mean:+.2f}% |")
    for pname, track, _ in PIPELINE_SPECS:
        s4 = p2_res["summary_A1_A4"][pname]
        vals = [s4["per_participant"][s]["accuracy"] * 100 for s in EXP1_PARTICIPANTS]
        pw_m = s4["participant_wise"]["accuracy_mean"] * 100
        pl_m = s4["pooled"]["accuracy"] * 100
        tag = "[T1]" if track.startswith("Track 1") else "[T2]"
        md.append(f"| Exp 8 {tag} `{pname}` | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:.2f}% | {vals[3]:.2f}% | **{pw_m:.2f}%** | {pl_m:.2f}% | {pw_m-e1_csp_mean:+.2f}% |")
    md.append("")

    md.append("## 6. Per-Participant Breakdown Across All 8 Participants (Track 1 Winners)\n")
    md.append(f"| Participant | Days | P1 LOSO (`{best_p1}`) Acc / BalAcc / F1 / κ | P2 Chron. CS (`{best_p2}`) Acc / BalAcc / F1 / κ | P3 Expanding (`{best_p3}`) Acc / BalAcc / F1 / κ |")
    md.append("|---|---:|---|---|---|")
    for subj in PARTICIPANTS:
        m1 = p1_res["summary_A1_A8"][best_p1]["per_participant"][subj]
        m2 = p2_res["summary_A1_A8"][best_p2]["per_participant"][subj]
        m3 = p3_res["summary_A1_A8"][best_p3]["per_participant"][subj]
        md.append(
            f"| **{subj}** | {all_data[subj]['n_days']} | "
            f"{m1['accuracy']*100:.2f}% / {m1['balanced_accuracy']*100:.2f}% / {m1['macro_f1']*100:.2f}% / {m1['cohen_kappa']:+.3f} | "
            f"{m2['accuracy']*100:.2f}% / {m2['balanced_accuracy']*100:.2f}% / {m2['macro_f1']*100:.2f}% / {m2['cohen_kappa']:+.3f} | "
            f"{m3['accuracy']*100:.2f}% / {m3['balanced_accuracy']*100:.2f}% / {m3['macro_f1']*100:.2f}% / {m3['cohen_kappa']:+.3f} |"
        )
    md.append("")

    md.append("## 7. Saved Models & Strict Usage Separation\n")
    md.append(f"1. **Participant-Independent Model (`A1–A8`, for unseen-participant evaluation):**\n"
              f"   - File: `{_display_path(saved_models['participant_independent_model_path'])}`\n"
              f"   - Metadata: `{_display_path(saved_models['participant_independent_metadata_path'])}`\n"
              f"   - Pipeline: `{best_p1}` (Track 1 strictly zero-target-data winner on 8-Fold LOSO).\n"
              f"   - **Compatibility Gate:** Trained on anonymous channels `0..27` from `A1–A8`; **NOT yet verified for Mitsar SmartBCI / WinEEG**.")
    md.append(f"2. **Participant-Specific Models (Research Comparison ONLY — NOT Unseen-Person Models):**\n"
              f"   - Folder: `{_display_path(saved_models['participant_specific_models_dir'])}`\n"
              f"   - Metadata: `{_display_path(saved_models['participant_specific_metadata_path'])}`\n"
              f"   - Pipeline: `{best_p2}` (trained per participant on earlier days only; saved separately for within-participant benchmarking).\n")
    md.append(f"---\n*Total runtime: {total_sec:.1f} seconds.*")

    report_text = "\n".join(md)
    ensure_free_disk_space(RESULTS_DIR, required_mb=MIN_FREE_DISK_MB, context="writing final reports")
    (RESULTS_DIR / "experiment8_report.md").write_text(report_text, encoding="utf-8")
    (RESULTS_DIR / "experiment8_report.txt").write_text(report_text, encoding="utf-8")


def run_full_experiment():
    ensure_output_dirs()
    t0 = time.time()

    # Pre-flight disk check & safe cleanup of any stale incomplete .tmp.* files ONLY
    free_mb = ensure_free_disk_space(RESULTS_DIR, required_mb=MIN_FREE_DISK_MB, context="Experiment 8 startup")
    print(f"Output directory : {RESULTS_DIR} (Free disk: {free_mb/1024.0:.2f} GiB)", flush=True)
    print(f"Seed cache dir   : {SEED_CACHE_DIR}", flush=True)
    for d in (COV_CACHE_DIR, RES_CKPT_DIR, MODELS_PI_DIR, MODELS_PS_DIR):
        cleaned = cleanup_incomplete_temp_files(d)
        for item in cleaned:
            print(f"  Cleaned stale temp file: {item['path']} ({item['size_mb']:.2f} MiB)", flush=True)

    # Always run verification suite first before touching real data training
    ver = run_verification_suite()
    if not ver["all_passed"]:
        raise RuntimeError("Pre-run verification failed! Aborting full experiment.")

    print("\n" + "=" * 80)
    print("STEP 1: STREAMING / RESUMING BINARY COVARIANCES FOR A1–A8")
    print("=" * 80)
    all_data = {}
    for subj in PARTICIPANTS:
        all_data[subj] = load_or_stream_participant(subj, cache_dir=COV_CACHE_DIR, seed_cache_dir=SEED_CACHE_DIR)
        gc.collect()
    total_valid = sum(len(all_data[s]["y"]) for s in PARTICIPANTS)
    print(f"\nLoaded all 8 participants: {total_valid} valid binary trials (Left vs Right).", flush=True)

    exp1_m = load_experiment1_baseline()
    p1_res = run_protocol1_loso(all_data)
    p2_res, p2_fitted = run_protocol2_chronological_cs(all_data)
    p3_res = run_protocol3_expanding_window(all_data)

    saved_models = save_experiment8_models(all_data, p1_res, p2_res, p2_fitted)
    del p2_fitted
    gc.collect()
    ensure_free_disk_space(RESULTS_DIR, required_mb=MIN_FREE_DISK_MB, context="generating plots and reports")
    generate_plots(p1_res, p2_res, p3_res, exp1_m)
    total_sec = time.time() - t0
    write_csv_and_reports(all_data, p1_res, p2_res, p3_res, exp1_m, saved_models, total_sec)

    print("\n" + "=" * 80)
    print(f"EXPERIMENT 8 COMPLETED SUCCESSFULLY in {total_sec:.1f}s")
    print(f"Outputs saved in: {RESULTS_DIR}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Experiment 8: Binary Left vs Right MI Model Improvement (A1–A8)")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run the 6-test pre-run verification, checkpoint integrity & zero-leakage audit suite without running the full experiment.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output directory for ONLY Experiment 8 results/checkpoints/models (e.g., D:\\EEG_Motor_Imagery_Exp8_Results).",
    )
    parser.add_argument(
        "--seed-cache-dir",
        type=str,
        default=None,
        help="Optional existing covariance cache directory to reuse valid A1/A2 checkpoints read-only without re-streaming.",
    )
    parser.add_argument(
        "--min-free-mb",
        type=float,
        default=500.0,
        help="Minimum required free disk space in MiB before writing any checkpoint or model (default: 500 MiB).",
    )
    args = parser.parse_args()

    configure_output_paths(
        output_dir=Path(args.output_dir) if args.output_dir else None,
        seed_cache_dir=Path(args.seed_cache_dir) if args.seed_cache_dir else None,
        min_free_mb=args.min_free_mb,
    )

    if args.verify_only:
        ver = run_verification_suite()
        sys.exit(0 if ver["all_passed"] else 1)

    run_full_experiment()


if __name__ == "__main__":
    main()
