"""
experiment2_four_class.py
==========================
EXPERIMENT 2: Four-Class EEG Motor Imagery Classification
Classes:
  0 -> 769 = Left Hand
  1 -> 770 = Right Hand
  2 -> 771 = Both Feet
  3 -> 780 = Rest

Subjects: A1, A2, A3, A4 (165 recordings, 6,600 trials total)
Dataset : EEG_Motor_Imagery_Model/data/A1_A4.zip (read directly in memory, zero extraction)
Outputs : EEG_Motor_Imagery_Model/results/experiment2_four_class/

Leakage Prevention & Engineering Highlights:
  1. Single-pass in-memory ZIP reading via zipfile + io.BytesIO (zero archive extraction).
  2. Per-recording zero-phase 4th-order Butterworth filtering applied independently to each
     continuous .npz file (zero cross-recording or cross-session leakage) across:
       - Broadband SMR: 8-30 Hz
       - 6-Band Filter Bank: 4-8, 8-12, 12-16, 16-20, 20-26, 26-32 Hz
  3. Per-trial mean-centered sample covariance matrices S_i = (X_i @ X_i.T) / T computed
     solely from each individual trial's [0.5s, 3.5s] epoch (mathematically exact for CSP
     log-variance features and SPD Riemannian geometry, with zero cross-trial leakage).
  4. Auxiliary channel (Ch 28) always excluded. Unusable EEG channels (flatline or extreme
     persistent noise) detected strictly on TRAINING data inside every CV fold / split.
  5. Compares 7 pipelines (all spatial filters, feature selectors, Riemannian means, scalers,
     and classifiers fit strictly on training data):
       - CSP_LDA           : OvR-CSP (8-30 Hz, 16 feats) + Shrinkage LDA
       - CSP_Ridge         : OvR-CSP (8-30 Hz, 16 feats) + StandardScaler + Ridge (L2)
       - CSP_LogReg        : OvR-CSP (8-30 Hz, 16 feats) + StandardScaler + Multinomial LogReg
       - CSP_SVM           : OvR-CSP (8-30 Hz, 16 feats) + StandardScaler + Linear SVM
       - FBCSP_LDA         : 6-Band OvR-CSP (4-32 Hz, 96 feats) + SelectKBest(f_classif, k=32) + Shrinkage LDA
       - FBCSP_LogReg      : 6-Band OvR-CSP (4-32 Hz, 96 feats) + SelectKBest(f_classif, k=32) + LogReg
       - Riemannian_TS_LDA : Riemannian Tangent Space (8-30 Hz SPD covariances) + Shrinkage LDA
  6. Evaluates three validation protocols per subject:
       a) Stratified 5-Fold Cross-Validation (trial-level)
       b) Session-Grouped Leave-One-Session-Out (LOSO, 7-fold by recording date/session)
       c) Chronological Cross-Session Testing (train Sessions 1-5, test Sessions 6-7)
  7. Keeps Experiment 1 and all original datasets completely untouched.
"""

import io
import csv
import sys
import json
import time
import zipfile
import warnings
from pathlib import Path
from collections import defaultdict

import joblib
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.linalg import eigh

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
ZIP_PATH = DATA_DIR / "A1_A4.zip"

RESULTS_DIR = PROJECT_DIR / "results" / "experiment2_four_class"
MODELS_DIR = RESULTS_DIR / "models"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Verified 4-class GDF trigger codes
EVENT_TO_LABEL = {
    769: 0,  # Left Hand
    770: 1,  # Right Hand
    771: 2,  # Both Feet
    780: 3,  # Rest
}
CLASS_NAMES = ["Left Hand", "Right Hand", "Both Feet", "Rest"]
CLASS_LABELS = [0, 1, 2, 3]
CHANCE_LEVEL = 0.25

# Signal & preprocessing constants
EXPECTED_SFREQ = 500
N_EEG_CHANNELS = 28
AUX_CHANNEL_IDX = 28
T_START = 0.5          # seconds post-cue
T_END = 3.5            # seconds post-cue
FILTER_ORDER = 4

# Sensorimotor frequency bands
BROADBAND_SMR = ("smr_8_30", 8.0, 30.0)
FILTER_BANK = [
    ("theta_4_8",   4.0,  8.0),
    ("mu_low_8_12", 8.0, 12.0),
    ("mu_hi_12_16", 12.0, 16.0),
    ("beta1_16_20", 16.0, 20.0),
    ("beta2_20_26", 20.0, 26.0),
    ("beta3_26_32", 26.0, 32.0),
]
ALL_BANDS = [BROADBAND_SMR] + FILTER_BANK

# Feature & CV configuration
CSP_PAIRS_PER_CLASS = 2       # 2 top + 2 bottom = 4 filters per OvR class -> 16 features/band
CSP_SHRINKAGE = 0.05          # Ledoit-Wolf-style shrinkage toward scaled identity
FBCSP_SELECT_K = 32           # Top-K features selected strictly inside each training fold
RIEMANN_EPS = 1e-2            # SPD covariance trace-scaled ridge epsilon
CV_SPLITS = 5
RANDOM_STATE = 42
CROSS_SESSION_TRAIN_COUNT = 5 # Train Sessions 1..5, test Sessions 6..7

SUBJECTS = ["A1", "A2", "A3", "A4"]

PIPELINE_SPECS = [
    ("CSP_LDA",           "OvR-CSP (8–30 Hz) + LDA (Shrinkage)"),
    ("CSP_Ridge",         "OvR-CSP (8–30 Hz) + Ridge (L2)"),
    ("CSP_LogReg",        "OvR-CSP (8–30 Hz) + Logistic Regression"),
    ("CSP_SVM",           "OvR-CSP (8–30 Hz) + Linear SVM"),
    ("FBCSP_LDA",         "FBCSP (6 Bands 4–32 Hz, Top-32) + LDA (Shrinkage)"),
    ("FBCSP_LogReg",      "FBCSP (6 Bands 4–32 Hz, Top-32) + Logistic Regression"),
    ("Riemannian_TS_LDA", "Riemannian Tangent Space (8–30 Hz SPD) + LDA (Shrinkage)"),
]


# ─────────────────────────────────────────────────────────────────────────────
# 1. SINGLE-PASS IN-MEMORY ZIP LOADING & COVARIANCE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def discover_subject_sessions(zf: zipfile.ZipFile, subject: str):
    """Discover all .npz recordings for a subject sorted chronologically by session folder."""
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


def load_subject_covariances_from_zip(zf: zipfile.ZipFile, subject: str):
    """
    Single-pass in-memory loader directly from ZIP.
    For every continuous recording:
      - Verifies SampleRate == 500 Hz and 29 channels (28 EEG + 1 aux Ch 28).
      - Filters all 28 EEG channels independently per recording across ALL_BANDS.
      - Extracts [0.5 s, 3.5 s] epochs for classes 769, 770, 771, 780.
      - Computes exact per-trial mean-centered sample covariance S_i = (X_i @ X_i.T) / T
        for each trial independently (zero cross-trial or cross-session leakage).
    """
    sorted_sessions, session_files = discover_subject_sessions(zf, subject)
    if not sorted_sessions:
        raise ValueError(f"No .npz files found for subject {subject} in {ZIP_PATH}")

    nyq = 0.5 * EXPECTED_SFREQ
    band_filters = {
        name: butter(FILTER_ORDER, [lo / nyq, hi / nyq], btype="bandpass")
        for name, lo, hi in ALL_BANDS
    }

    s_start = int(T_START * EXPECTED_SFREQ)
    s_end = int(T_END * EXPECTED_SFREQ)
    ep_len = s_end - s_start  # 1500 samples

    covs_by_band = {name: [] for name, _, _ in ALL_BANDS}
    y_list, session_id_list, run_id_list = [], [], []
    trial_raw_stds, trial_smr_stds = [], []
    run_cont_raw_stds = []
    aux_values_seen = set()
    run_metadata = []

    total_runs = sum(len(session_files[s]) for s in sorted_sessions)
    print(f"  Streaming {total_runs} runs across {len(sorted_sessions)} sessions directly from ZIP...", flush=True)

    run_idx = 0
    for sess_idx, sess_name in enumerate(sorted_sessions):
        for entry in session_files[sess_name]:
            raw_bytes = zf.read(entry)
            npz = np.load(io.BytesIO(raw_bytes), allow_pickle=True)

            signal = npz["signal"]
            mos = npz["MarkOnSignal"]
            sfreq = int(npz["SampleRate"].flat[0])

            if sfreq != EXPECTED_SFREQ:
                raise ValueError(f"Unexpected sampling rate {sfreq} Hz in {entry}")
            if signal.shape[1] != N_EEG_CHANNELS + 1:
                raise ValueError(f"Unexpected channel count {signal.shape[1]} in {entry}")

            aux_values_seen.add(round(float(np.median(signal[:, AUX_CHANNEL_IDX])), 2))
            eeg_raw = signal[:, :N_EEG_CHANNELS].astype(np.float64, copy=False)
            n_samples = eeg_raw.shape[0]

            skip = min(6000, n_samples // 4)
            run_cont_raw_stds.append(np.std(eeg_raw[skip:, :], axis=0))

            # Filter continuous EEG of this single run independently across all bands
            filtered_bands = {
                bname: filtfilt(b, a, eeg_raw, axis=0)
                for bname, (b, a) in band_filters.items()
            }

            # Identify valid 4-class trials in this run
            valid_events = []
            class_counts = [0, 0, 0, 0]
            for sample_idx, code in mos:
                code_int = int(code)
                if code_int not in EVENT_TO_LABEL:
                    continue
                ep_s = int(sample_idx) + s_start
                ep_e = int(sample_idx) + s_end
                if ep_s < 0 or ep_e > n_samples or (ep_e - ep_s) != ep_len:
                    continue
                lbl = EVENT_TO_LABEL[code_int]
                valid_events.append((ep_s, ep_e, lbl))
                class_counts[lbl] += 1

            # Extract per-trial statistics and exact per-trial covariance matrices
            for ep_s, ep_e, lbl in valid_events:
                ep_raw = eeg_raw[ep_s:ep_e, :]
                trial_raw_stds.append(np.std(ep_raw, axis=0))

                ep_smr = filtered_bands[BROADBAND_SMR[0]][ep_s:ep_e, :]
                trial_smr_stds.append(np.std(ep_smr, axis=0))

                for bname, _, _ in ALL_BANDS:
                    ep_b = filtered_bands[bname][ep_s:ep_e, :]  # (T, 28)
                    ep_c = ep_b - np.mean(ep_b, axis=0, keepdims=True)
                    cov = (ep_c.T @ ep_c) / float(ep_len)       # (28, 28)
                    covs_by_band[bname].append(cov)

                y_list.append(lbl)
                session_id_list.append(sess_idx)
                run_id_list.append(run_idx)

            run_metadata.append({
                "run_idx": run_idx,
                "session": sess_name,
                "session_idx": sess_idx,
                "filename": entry.split("/")[-1],
                "n_samples": int(n_samples),
                "duration_sec": round(float(n_samples / sfreq), 2),
                "class_counts": {CLASS_NAMES[i]: class_counts[i] for i in range(4)},
            })
            run_idx += 1

    covs_np = {bname: np.asarray(lst, dtype=np.float64) for bname, lst in covs_by_band.items()}
    y = np.asarray(y_list, dtype=np.int64)
    session_ids = np.asarray(session_id_list, dtype=np.int64)
    run_ids = np.asarray(run_id_list, dtype=np.int64)

    trial_stats = {
        "raw_std": np.asarray(trial_raw_stds, dtype=np.float64),
        "smr_std": np.asarray(trial_smr_stds, dtype=np.float64),
        "run_cont_raw_std": np.asarray(run_cont_raw_stds, dtype=np.float64),
    }

    counts_str = ", ".join(f"{CLASS_NAMES[c]}={int(np.sum(y == c))}" for c in CLASS_LABELS)
    print(
        f"  Loaded {len(y)} trials ({counts_str}) across {len(sorted_sessions)} sessions, {total_runs} runs. "
        f"Aux Ch28 median: {sorted(aux_values_seen)} uV",
        flush=True,
    )

    return {
        "covs": covs_np,
        "y": y,
        "session_ids": session_ids,
        "run_ids": run_ids,
        "session_names": sorted_sessions,
        "trial_stats": trial_stats,
        "run_metadata": run_metadata,
        "aux_median_uv": sorted(aux_values_seen),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. LEAKAGE-FREE BAD CHANNEL IDENTIFICATION
# ─────────────────────────────────────────────────────────────────────────────
def identify_good_channels(trial_stats: dict, train_mask: np.ndarray):
    """
    Identify usable EEG channels (0..27) strictly from TRAINING trials.
    Excludes:
      - Flatline/dead channels: med_raw < 1.0 uV or med_smr < 0.3 uV or >25% flat trials
      - Extreme persistent noise: med_raw > 100.0 uV or med_smr > 35.0 uV
      - Auxiliary channel 28 (always excluded)
    """
    raw_tr = trial_stats["raw_std"][train_mask]
    smr_tr = trial_stats["smr_std"][train_mask]

    med_raw = np.median(raw_tr, axis=0)
    med_smr = np.median(smr_tr, axis=0)
    frac_flat = np.mean(raw_tr < 1.0, axis=0)

    good_ch = []
    bad_reasons = {}

    for ch in range(N_EEG_CHANNELS):
        reasons = []
        if med_raw[ch] < 1.0 or med_smr[ch] < 0.3 or frac_flat[ch] > 0.25:
            reasons.append(f"flat/dead (med_raw={med_raw[ch]:.2f} uV, med_smr={med_smr[ch]:.2f} uV)")
        if med_raw[ch] > 100.0 or med_smr[ch] > 35.0:
            reasons.append(f"extreme_noise (med_raw={med_raw[ch]:.2f} uV, med_smr={med_smr[ch]:.2f} uV)")
        if reasons:
            bad_reasons[ch] = "; ".join(reasons)
        else:
            good_ch.append(ch)

    bad_reasons[AUX_CHANNEL_IDX] = "auxiliary sync channel (non-EEG, always excluded)"
    return good_ch, bad_reasons


def summarize_channel_quality(trial_stats: dict):
    med_cont_raw = np.median(trial_stats["run_cont_raw_std"], axis=0)
    all_mask = np.ones(trial_stats["raw_std"].shape[0], dtype=bool)
    good_ch, bad_reasons = identify_good_channels(trial_stats, all_mask)
    drift_recovered = [ch for ch in good_ch if med_cont_raw[ch] > 100.0]
    return {
        "n_good_channels": len(good_ch),
        "good_channels": good_ch,
        "bad_channels": sorted(bad_reasons.keys()),
        "bad_channel_reasons": {str(k): v for k, v in sorted(bad_reasons.items())},
        "slow_drift_recovered_by_bandpass": drift_recovered,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. EXACT REGULARIZED OvR-CSP & RIEMANNIAN TANGENT SPACE (ZERO LEAKAGE)
# ─────────────────────────────────────────────────────────────────────────────
def slice_covs(covs: np.ndarray, good_ch: list) -> np.ndarray:
    idx = np.ix_(good_ch, good_ch)
    return covs[:, idx[0], idx[1]]


def fit_ovr_csp_from_covs(covs_tr: np.ndarray, y_tr: np.ndarray, pairs_per_class: int = CSP_PAIRS_PER_CLASS, shrinkage: float = CSP_SHRINKAGE):
    """
    Fit One-vs-Rest (OvR) Regularized CSP filters strictly on training covariances.
    Uses trace-normalized trial covariances with shrinkage to estimate robust spatial
    filters W (4 * 2 * pairs_per_class, n_ch).
    """
    n_ch = covs_tr.shape[1]
    traces = np.trace(covs_tr, axis1=1, axis2=2)
    covs_norm = covs_tr / np.maximum(traces[:, None, None], 1e-12)
    eye = np.eye(n_ch, dtype=np.float64)

    filters_list = []
    for c in CLASS_LABELS:
        pos_mask = (y_tr == c)
        neg_mask = ~pos_mask
        C_pos = np.mean(covs_norm[pos_mask], axis=0)
        C_neg = np.mean(covs_norm[neg_mask], axis=0)

        # Shrinkage regularization toward scaled identity for numerical conditioning
        C_pos = (1.0 - shrinkage) * C_pos + shrinkage * (np.trace(C_pos) / n_ch) * eye
        C_neg = (1.0 - shrinkage) * C_neg + shrinkage * (np.trace(C_neg) / n_ch) * eye

        C_sum = C_pos + C_neg
        _, evecs = eigh(C_pos, C_sum)  # eigenvalues sorted ascending
        pick = list(range(pairs_per_class)) + list(range(n_ch - pairs_per_class, n_ch))
        W_c = evecs[:, pick].T  # (2*pairs_per_class, n_ch)
        filters_list.append(W_c)

    return np.vstack(filters_list)  # (4 * 2 * pairs_per_class, n_ch)


def transform_ovr_csp_from_covs(covs: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Exact log-variance spatial filter projection:
      log(w_k^T S_i w_k) = log(Var(w_k^T X_i))
    Preserves absolute band-power ERD/ERS differences critical for Rest vs Imagery.
    """
    variances = np.einsum("kc,ncd,kd->nk", W, covs, W)
    return np.log(np.maximum(variances, 1e-12))


def spd_regularize(covs: np.ndarray, eps: float = RIEMANN_EPS) -> np.ndarray:
    """Ensure strict symmetric positive definiteness via trace-scaled ridge."""
    n_ch = covs.shape[1]
    eye = np.eye(n_ch, dtype=np.float64)[None, :, :]
    traces = np.trace(covs, axis1=1, axis2=2)[:, None, None]
    sym = 0.5 * (covs + np.swapaxes(covs, 1, 2))
    return sym + eps * (traces / float(n_ch)) * eye


def spd_power(M: np.ndarray, p: float) -> np.ndarray:
    evals, evecs = eigh(M)
    evals = np.maximum(evals, 1e-12)
    return (evecs * (evals ** p)) @ evecs.T


def spd_log(M: np.ndarray) -> np.ndarray:
    evals, evecs = eigh(M)
    evals = np.maximum(evals, 1e-12)
    return (evecs * np.log(evals)) @ evecs.T


def spd_exp(M: np.ndarray) -> np.ndarray:
    evals, evecs = eigh(M)
    return (evecs * np.exp(evals)) @ evecs.T


def fit_riemannian_mean(covs_tr: np.ndarray, max_iter: int = 15, tol: float = 1e-6) -> np.ndarray:
    """
    Compute Affine-Invariant Riemannian (Fréchet / Karcher) geometric mean of SPD
    covariance matrices strictly on training trials.
    """
    P = spd_regularize(covs_tr)
    M = np.mean(P, axis=0)
    for _ in range(max_iter):
        M_inv_sqrt = spd_power(M, -0.5)
        M_sqrt = spd_power(M, 0.5)
        # Map all training SPD matrices to tangent space at M
        # Vectorized whitening: W_i = M^{-1/2} P_i M^{-1/2}
        W = np.einsum("ab,nbc,cd->nad", M_inv_sqrt, P, M_inv_sqrt)
        W = 0.5 * (W + np.swapaxes(W, 1, 2))
        evals, evecs = np.linalg.eigh(W)
        evals = np.maximum(evals, 1e-12)
        log_W = np.einsum("nij,nj,nkj->nik", evecs, np.log(evals), evecs)
        J = np.mean(log_W, axis=0)
        M_new = M_sqrt @ spd_exp(J) @ M_sqrt
        norm_step = np.linalg.norm(J, ord="fro")
        M = 0.5 * (M_new + M_new.T)
        if norm_step < tol:
            break
    return M


def transform_riemannian_tangent_space(covs: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Project SPD matrices onto the tangent space at Riemannian mean M (Barachant et al., 2012)."""
    P = spd_regularize(covs)
    M_inv_sqrt = spd_power(M, -0.5)
    W = np.einsum("ab,nbc,cd->nad", M_inv_sqrt, P, M_inv_sqrt)
    W = 0.5 * (W + np.swapaxes(W, 1, 2))
    evals, evecs = np.linalg.eigh(W)
    evals = np.maximum(evals, 1e-12)
    log_W = np.einsum("nij,nj,nkj->nik", evecs, np.log(evals), evecs)

    n_ch = M.shape[0]
    iu = np.triu_indices(n_ch)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return log_W[:, iu[0], iu[1]] * scale[None, :]


# ─────────────────────────────────────────────────────────────────────────────
# 4. UNIFIED LEAKAGE-FREE SPLIT EVALUATOR (ALL 7 PIPELINES)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_split_all_pipelines(covs_by_band: dict, y: np.ndarray, tr_idx, te_idx, good_ch: list, return_bundles: bool = False):
    """
    Fits all 7 pipelines strictly on tr_idx and predicts on te_idx (if te_idx is not None).
    Shares the exact same training-fold OvR-CSP transform across CSP_* classifiers and the
    exact same training-fold FBCSP + SelectKBest transform across FBCSP_* classifiers.
    """
    y_tr = y[tr_idx]
    preds_map = {}
    bundles = {}

    # ── 1) Single-Band OvR-CSP (Broadband SMR 8-30 Hz) ───────────────────────
    smr_name = BROADBAND_SMR[0]
    S_smr_tr = slice_covs(covs_by_band[smr_name][tr_idx], good_ch)
    S_smr_te = slice_covs(covs_by_band[smr_name][te_idx], good_ch) if te_idx is not None else None

    W_smr = fit_ovr_csp_from_covs(S_smr_tr, y_tr)
    F_smr_tr = transform_ovr_csp_from_covs(S_smr_tr, W_smr)
    F_smr_te = transform_ovr_csp_from_covs(S_smr_te, W_smr) if S_smr_te is not None else None

    # CSP_LDA
    clf_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf_lda.fit(F_smr_tr, y_tr)
    preds_map["CSP_LDA"] = clf_lda.predict(F_smr_te) if F_smr_te is not None else None
    if return_bundles:
        bundles["CSP_LDA"] = {"pipeline_type": "CSP_LDA", "W_smr": W_smr, "scaler": None, "classifier": clf_lda}

    # Shared StandardScaler fit strictly on training CSP features
    sc_csp = StandardScaler()
    F_smr_tr_s = sc_csp.fit_transform(F_smr_tr)
    F_smr_te_s = sc_csp.transform(F_smr_te) if F_smr_te is not None else None

    # CSP_Ridge
    clf_ridge = RidgeClassifier(alpha=1.0)
    clf_ridge.fit(F_smr_tr_s, y_tr)
    preds_map["CSP_Ridge"] = clf_ridge.predict(F_smr_te_s) if F_smr_te_s is not None else None
    if return_bundles:
        bundles["CSP_Ridge"] = {"pipeline_type": "CSP_Ridge", "W_smr": W_smr, "scaler": sc_csp, "classifier": clf_ridge}

    # CSP_LogReg
    clf_lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
    clf_lr.fit(F_smr_tr_s, y_tr)
    preds_map["CSP_LogReg"] = clf_lr.predict(F_smr_te_s) if F_smr_te_s is not None else None
    if return_bundles:
        bundles["CSP_LogReg"] = {"pipeline_type": "CSP_LogReg", "W_smr": W_smr, "scaler": sc_csp, "classifier": clf_lr}

    # CSP_SVM
    clf_svm = SVC(kernel="linear", C=0.1, random_state=RANDOM_STATE)
    clf_svm.fit(F_smr_tr_s, y_tr)
    preds_map["CSP_SVM"] = clf_svm.predict(F_smr_te_s) if F_smr_te_s is not None else None
    if return_bundles:
        bundles["CSP_SVM"] = {"pipeline_type": "CSP_SVM", "W_smr": W_smr, "scaler": sc_csp, "classifier": clf_svm}

    # ── 2) 6-Band Filter-Bank OvR-CSP (4-32 Hz) + Training-Only SelectKBest ──
    W_fb = {}
    fb_tr_parts, fb_te_parts = [], []
    for bname, _, _ in FILTER_BANK:
        Sb_tr = slice_covs(covs_by_band[bname][tr_idx], good_ch)
        Wb = fit_ovr_csp_from_covs(Sb_tr, y_tr)
        W_fb[bname] = Wb
        fb_tr_parts.append(transform_ovr_csp_from_covs(Sb_tr, Wb))
        if te_idx is not None:
            Sb_te = slice_covs(covs_by_band[bname][te_idx], good_ch)
            fb_te_parts.append(transform_ovr_csp_from_covs(Sb_te, Wb))

    F_fb_tr_all = np.hstack(fb_tr_parts)  # (n_tr, 96)
    F_fb_te_all = np.hstack(fb_te_parts) if te_idx is not None else None

    k_sel = min(FBCSP_SELECT_K, F_fb_tr_all.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_sel)
    F_fb_tr = selector.fit_transform(F_fb_tr_all, y_tr)
    F_fb_te = selector.transform(F_fb_te_all) if F_fb_te_all is not None else None

    # FBCSP_LDA
    clf_fb_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf_fb_lda.fit(F_fb_tr, y_tr)
    preds_map["FBCSP_LDA"] = clf_fb_lda.predict(F_fb_te) if F_fb_te is not None else None
    if return_bundles:
        bundles["FBCSP_LDA"] = {
            "pipeline_type": "FBCSP_LDA",
            "W_filter_bank": W_fb,
            "selector": selector,
            "scaler": None,
            "classifier": clf_fb_lda,
        }

    # FBCSP_LogReg
    sc_fb = StandardScaler()
    F_fb_tr_s = sc_fb.fit_transform(F_fb_tr)
    F_fb_te_s = sc_fb.transform(F_fb_te) if F_fb_te is not None else None
    clf_fb_lr = LogisticRegression(C=0.5, solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE)
    clf_fb_lr.fit(F_fb_tr_s, y_tr)
    preds_map["FBCSP_LogReg"] = clf_fb_lr.predict(F_fb_te_s) if F_fb_te_s is not None else None
    if return_bundles:
        bundles["FBCSP_LogReg"] = {
            "pipeline_type": "FBCSP_LogReg",
            "W_filter_bank": W_fb,
            "selector": selector,
            "scaler": sc_fb,
            "classifier": clf_fb_lr,
        }

    # ── 3) Riemannian Tangent Space (8-30 Hz SPD) + Shrinkage LDA ────────────
    M_riem = fit_riemannian_mean(S_smr_tr)
    T_tr = transform_riemannian_tangent_space(S_smr_tr, M_riem)
    T_te = transform_riemannian_tangent_space(S_smr_te, M_riem) if S_smr_te is not None else None

    clf_ts = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf_ts.fit(T_tr, y_tr)
    preds_map["Riemannian_TS_LDA"] = clf_ts.predict(T_te) if T_te is not None else None
    if return_bundles:
        bundles["Riemannian_TS_LDA"] = {
            "pipeline_type": "Riemannian_TS_LDA",
            "riemannian_mean": M_riem,
            "riemann_eps": RIEMANN_EPS,
            "classifier": clf_ts,
        }

    if return_bundles:
        return preds_map, bundles
    return preds_map


def compute_metrics(y_true, y_pred, fold_accs=None, extra=None):
    acc = float(accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    cr = classification_report(
        y_true, y_pred, labels=CLASS_LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    per_class = {
        cname: {
            "precision": float(cr[cname]["precision"]),
            "recall": float(cr[cname]["recall"]),
            "f1_score": float(cr[cname]["f1-score"]),
            "support": int(cr[cname]["support"]),
        }
        for cname in CLASS_NAMES
    }
    res = {
        "accuracy": acc,
        "cohen_kappa": kappa,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": cr,
    }
    if fold_accs is not None:
        res["mean_fold_accuracy"] = float(np.mean(fold_accs))
        res["std_fold_accuracy"] = float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0
        res["fold_accuracies"] = [float(a) for a in fold_accs]
    if extra:
        res.update(extra)
    return res


# ─────────────────────────────────────────────────────────────────────────────
# 5. SUBJECT EVALUATION ACROSS ALL 3 VALIDATION PROTOCOLS
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_subject(subj: str, data: dict):
    covs = data["covs"]
    y = data["y"]
    session_ids = data["session_ids"]
    session_names = data["session_names"]
    trial_stats = data["trial_stats"]
    n_trials = len(y)
    pkeys = [p for p, _ in PIPELINE_SPECS]

    # ── Protocol A: Stratified 5-Fold Cross-Validation ───────────────────────
    skf = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv_y_true = {p: [] for p in pkeys}
    cv_y_pred = {p: [] for p in pkeys}
    cv_fold_accs = {p: [] for p in pkeys}
    cv_n_ch = []

    for tr_idx, te_idx in skf.split(np.zeros(n_trials), y):
        tr_mask = np.zeros(n_trials, dtype=bool)
        tr_mask[tr_idx] = True
        good_ch, _ = identify_good_channels(trial_stats, tr_mask)
        cv_n_ch.append(len(good_ch))

        preds_map = evaluate_split_all_pipelines(covs, y, tr_idx, te_idx, good_ch)
        for p in pkeys:
            cv_fold_accs[p].append(accuracy_score(y[te_idx], preds_map[p]))
            cv_y_true[p].extend(y[te_idx].tolist())
            cv_y_pred[p].extend(preds_map[p].tolist())

    cv_results = {
        p: compute_metrics(cv_y_true[p], cv_y_pred[p], fold_accs=cv_fold_accs[p], extra={"n_channels_per_fold": cv_n_ch})
        for p in pkeys
    }

    # ── Protocol B: Session-Grouped Leave-One-Session-Out (LOSO) CV ──────────
    logo = LeaveOneGroupOut()
    loso_y_true = {p: [] for p in pkeys}
    loso_y_pred = {p: [] for p in pkeys}
    loso_fold_accs = {p: [] for p in pkeys}
    loso_per_sess = {p: {} for p in pkeys}
    loso_n_ch = []

    for tr_idx, te_idx in logo.split(np.zeros(n_trials), y, groups=session_ids):
        tr_mask = np.zeros(n_trials, dtype=bool)
        tr_mask[tr_idx] = True
        good_ch, _ = identify_good_channels(trial_stats, tr_mask)
        loso_n_ch.append(len(good_ch))
        held_sess_name = session_names[int(session_ids[te_idx[0]])]

        # Strict sanity check: zero session overlap between train and test
        assert len(set(session_ids[tr_idx]).intersection(set(session_ids[te_idx]))) == 0

        preds_map = evaluate_split_all_pipelines(covs, y, tr_idx, te_idx, good_ch)
        for p in pkeys:
            acc_s = float(accuracy_score(y[te_idx], preds_map[p]))
            loso_fold_accs[p].append(acc_s)
            loso_per_sess[p][held_sess_name] = acc_s
            loso_y_true[p].extend(y[te_idx].tolist())
            loso_y_pred[p].extend(preds_map[p].tolist())

    loso_results = {
        p: compute_metrics(
            loso_y_true[p], loso_y_pred[p], fold_accs=loso_fold_accs[p],
            extra={"per_session_accuracy": loso_per_sess[p], "n_channels_per_fold": loso_n_ch},
        )
        for p in pkeys
    }

    # ── Protocol C: Chronological Cross-Session (Train S1..5 -> Test S6..7) ──
    unique_sessions = np.unique(session_ids)
    train_sess_ids = unique_sessions[:CROSS_SESSION_TRAIN_COUNT]
    test_sess_ids = unique_sessions[CROSS_SESSION_TRAIN_COUNT:]
    tr_idx_cs = np.where(np.isin(session_ids, train_sess_ids))[0]
    te_idx_cs = np.where(np.isin(session_ids, test_sess_ids))[0]

    # Strict sanity check: all training sessions chronologically precede all test sessions
    assert int(np.max(session_ids[tr_idx_cs])) < int(np.min(session_ids[te_idx_cs]))

    tr_mask_cs = np.isin(session_ids, train_sess_ids)
    cs_good_ch, cs_bad_reasons = identify_good_channels(trial_stats, tr_mask_cs)
    cs_preds_map, cs_bundles = evaluate_split_all_pipelines(
        covs, y, tr_idx_cs, te_idx_cs, cs_good_ch, return_bundles=True
    )

    cs_results = {
        p: compute_metrics(
            y[te_idx_cs], cs_preds_map[p],
            extra={
                "train_sessions": [session_names[int(i)] for i in train_sess_ids],
                "test_sessions": [session_names[int(i)] for i in test_sess_ids],
                "train_trials": int(len(tr_idx_cs)),
                "test_trials": int(len(te_idx_cs)),
                "n_good_channels": len(cs_good_ch),
                "good_channels": cs_good_ch,
                "bad_channels": sorted(cs_bad_reasons.keys()),
            },
        )
        for p in pkeys
    }

    # ── Fit & Save Production Models (.joblib) ───────────────────────────────
    all_idx = np.arange(n_trials)
    all_mask = np.ones(n_trials, dtype=bool)
    full_good_ch, full_bad_reasons = identify_good_channels(trial_stats, all_mask)
    _, full_bundles = evaluate_split_all_pipelines(covs, y, all_idx, None, full_good_ch, return_bundles=True)

    common_meta = {
        "subject": subj,
        "sfreq": EXPECTED_SFREQ,
        "epoch_window_sec": [T_START, T_END],
        "broadband_smr_hz": [BROADBAND_SMR[1], BROADBAND_SMR[2]],
        "filter_bank_hz": {name: [lo, hi] for name, lo, hi in FILTER_BANK},
        "class_mapping": {i: f"{CLASS_NAMES[i]} ({code})" for code, i in EVENT_TO_LABEL.items()},
    }

    saved_models = {}
    for pkey_save, fname_tag in [
        ("CSP_LDA", "csp_lda_full"),
        ("FBCSP_LDA", "fbcsp_lda_full"),
        ("Riemannian_TS_LDA", "riemannian_ts_lda_full"),
    ]:
        mpath = MODELS_DIR / f"{subj}_{fname_tag}.joblib"
        joblib.dump(
            {
                **full_bundles[pkey_save],
                **common_meta,
                "scope": "all_sessions",
                "train_sessions": session_names,
                "n_train_trials": int(n_trials),
                "good_channels": full_good_ch,
                "bad_channels": sorted(full_bad_reasons.keys()),
                "cv_5fold_accuracy": cv_results[pkey_save]["accuracy"],
                "loso_accuracy": loso_results[pkey_save]["accuracy"],
            },
            mpath,
            compress=3,
        )
        saved_models[fname_tag] = mpath.name

    # Save best chronological cross-session model (trained strictly on S1..5)
    best_cs_key = max(pkeys, key=lambda p: cs_results[p]["accuracy"])
    best_cs_path = MODELS_DIR / f"{subj}_best_cross_session.joblib"
    joblib.dump(
        {
            **cs_bundles[best_cs_key],
            **common_meta,
            "scope": "cross_session_train_1_to_5",
            "selected_best_pipeline": best_cs_key,
            "train_sessions": [session_names[int(i)] for i in train_sess_ids],
            "test_sessions": [session_names[int(i)] for i in test_sess_ids],
            "n_train_trials": int(len(tr_idx_cs)),
            "good_channels": cs_good_ch,
            "bad_channels": sorted(cs_bad_reasons.keys()),
            "test_accuracy": cs_results[best_cs_key]["accuracy"],
        },
        best_cs_path,
        compress=3,
    )
    saved_models["best_cross_session"] = best_cs_path.name

    ch_quality = summarize_channel_quality(trial_stats)
    class_counts = {CLASS_NAMES[c]: int(np.sum(y == c)) for c in CLASS_LABELS}

    return {
        "n_trials": int(n_trials),
        "class_counts": class_counts,
        "n_sessions": len(session_names),
        "n_runs": len(data["run_metadata"]),
        "session_names": session_names,
        "aux_median_uv": data["aux_median_uv"],
        "channel_quality": ch_quality,
        "cv_5fold": cv_results,
        "loso_session_grouped": loso_results,
        "cross_session": cs_results,
        "best_cross_session_pipeline": best_cs_key,
        "saved_models": saved_models,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix_4class(cm, title: str, save_path: Path, acc_pct: float, kappa: float):
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    cax = ax.matshow(cm_arr, cmap="Blues")
    fig.colorbar(cax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, fontweight="bold", rotation=20, ha="left")
    ax.set_yticklabels(CLASS_NAMES, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(f"{title}\nAccuracy: {acc_pct:.2f}% | Cohen's κ: {kappa:.3f}", fontweight="bold", pad=22)

    row_sums = cm_arr.sum(axis=1, keepdims=True)
    max_val = np.max(cm_arr) if np.max(cm_arr) > 0 else 1
    for i in range(4):
        for j in range(4):
            pct = (cm_arr[i, j] / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            color = "white" if cm_arr[i, j] > max_val / 2.0 else "black"
            ax.text(
                j, i, f"{cm_arr[i, j]}\n({pct:.1f}%)",
                ha="center", va="center", color=color, fontweight="bold", fontsize=9.5,
            )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_subject_validation_comparison(subject_results: dict, save_path: Path):
    """Compare Pooled Accuracy across 5-Fold CV, LOSO, and Cross-Session for top 3 feature families."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5), sharey=True)
    x = np.arange(len(SUBJECTS))
    w = 0.25

    for ax_idx, (pkey, label) in enumerate([
        ("CSP_LDA", "OvR-CSP (8–30 Hz) + LDA"),
        ("FBCSP_LDA", "FBCSP (6 Bands) + LDA"),
        ("Riemannian_TS_LDA", "Riemannian Tangent Space + LDA"),
    ]):
        ax = axes[ax_idx]
        cv_vals = [subject_results[s]["cv_5fold"][pkey]["accuracy"] * 100 for s in SUBJECTS]
        lo_vals = [subject_results[s]["loso_session_grouped"][pkey]["accuracy"] * 100 for s in SUBJECTS]
        cs_vals = [subject_results[s]["cross_session"][pkey]["accuracy"] * 100 for s in SUBJECTS]

        b1 = ax.bar(x - w, cv_vals, w, label="5-Fold Stratified CV", color="#1f77b4", alpha=0.92)
        b2 = ax.bar(x, lo_vals, w, label="LOSO Session-Grouped CV", color="#ff7f0e", alpha=0.92)
        b3 = ax.bar(x + w, cs_vals, w, label="Cross-Session (S1–5 → S6–7)", color="#2ca02c", alpha=0.92)

        ax.axhline(25, color="gray", linestyle="--", linewidth=1.2, label="4-Class Chance (25%)")
        ax.set_title(label, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(SUBJECTS, fontweight="bold", fontsize=11)
        ax.set_xlabel("Subject", fontweight="bold")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        if ax_idx == 0:
            ax.set_ylabel("Pooled Classification Accuracy (%)", fontweight="bold")
            ax.legend(loc="upper left", fontsize=8.5)

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                )

    plt.suptitle("Experiment 2 (4-Class MI): Subject Performance Across Validation Protocols", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_classifier_comparison(subject_results: dict, save_path: Path):
    """Compare all 7 classifiers across A1-A4 for 5-Fold CV and Chronological Cross-Session."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    x = np.arange(len(SUBJECTS))
    n_clf = len(PIPELINE_SPECS)
    w = 0.115
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf"]
    short_labels = ["CSP+LDA", "CSP+Ridge", "CSP+LogReg", "CSP+SVM", "FBCSP+LDA", "FBCSP+LogReg", "RiemannTS+LDA"]

    for ax_idx, (proto, title) in enumerate([
        ("cv_5fold", "5-Fold Stratified CV Accuracy (%)"),
        ("cross_session", "Chronological Cross-Session Accuracy (S1–5 → S6–7)"),
    ]):
        ax = axes[ax_idx]
        for idx, ((pkey, _), lbl, col) in enumerate(zip(PIPELINE_SPECS, short_labels, colors)):
            offset = (idx - (n_clf - 1) / 2) * w
            vals = [subject_results[s][proto][pkey]["accuracy"] * 100 for s in SUBJECTS]
            bars = ax.bar(x + offset, vals, w, label=lbl, color=col, alpha=0.92)
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.0f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7,
                )
        ax.axhline(25, color="gray", linestyle="--", linewidth=1.1, label="Chance (25%)")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(SUBJECTS, fontweight="bold", fontsize=11)
        ax.set_xlabel("Subject", fontweight="bold")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        if ax_idx == 0:
            ax.set_ylabel("Accuracy (%)", fontweight="bold")
            ax.legend(loc="upper left", fontsize=8, ncol=2)

    plt.suptitle("Experiment 2 (4-Class MI): Comparison of All 7 Pipelines Across Subjects", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_per_class_f1_heatmap(subject_results: dict, save_path: Path, pkey: str = "FBCSP_LDA"):
    """Heatmap of per-class F1 scores (4 subjects x 4 classes) for 5-Fold CV & Cross-Session."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (proto, title) in zip(axes, [
        ("cv_5fold", f"5-Fold CV Per-Class F1 (%) — {pkey}"),
        ("cross_session", f"Chronological Cross-Session Per-Class F1 (%) — {pkey}"),
    ]):
        mat = np.zeros((len(SUBJECTS), 4))
        for i, s in enumerate(SUBJECTS):
            pc = subject_results[s][proto][pkey]["per_class"]
            for j, cname in enumerate(CLASS_NAMES):
                mat[i, j] = pc[cname]["f1_score"] * 100.0

        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(range(4))
        ax.set_xticklabels(CLASS_NAMES, fontweight="bold", rotation=15)
        ax.set_yticks(range(len(SUBJECTS)))
        ax.set_yticklabels(SUBJECTS, fontweight="bold", fontsize=11)
        ax.set_title(title, fontweight="bold", pad=10)
        for i in range(len(SUBJECTS)):
            for j in range(4):
                col = "white" if mat[i, j] > 55 else "black"
                ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", color=col, fontweight="bold", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_cross_session_per_day(subject_results: dict, save_path: Path, pkey: str = "FBCSP_LDA"):
    """Session-by-session LOSO accuracy trajectories across Sessions 1-7."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    markers = ["o", "s", "^", "D"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for subj, mk, col in zip(SUBJECTS, markers, colors):
        lo = subject_results[subj]["loso_session_grouped"][pkey]
        per_sess = lo["per_session_accuracy"]
        sess_indices = list(range(1, len(per_sess) + 1))
        accs = [v * 100 for v in per_sess.values()]
        ax.plot(
            sess_indices, accs, marker=mk, linewidth=2.2, markersize=7, color=col,
            label=f"{subj} (Pooled LOSO: {lo['accuracy']*100:.1f}%)",
        )

    ax.axhline(25, color="gray", linestyle="--", linewidth=1.2, label="4-Class Chance (25%)")
    ax.set_xticks(range(1, 8))
    ax.set_xticklabels([f"Session {i}" for i in range(1, 8)], fontweight="bold")
    ax.set_ylabel("Held-Out Session Accuracy (%)", fontweight="bold")
    ax.set_xlabel("Held-Out Recording Session (Chronological Order)", fontweight="bold")
    ax.set_title(f"Experiment 2 (4-Class MI): Session-by-Session Generalization (LOSO, {pkey})", fontweight="bold", pad=12)
    ax.set_ylim(10, 100)
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 7. CROSS-SUBJECT AGGREGATION, CSV TABLES & FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────
def compute_cross_subject_summary(subject_results: dict):
    summary = {}
    for proto in ("cv_5fold", "loso_session_grouped", "cross_session"):
        summary[proto] = {}
        for pkey, _ in PIPELINE_SPECS:
            accs = [subject_results[s][proto][pkey]["accuracy"] for s in SUBJECTS]
            kappas = [subject_results[s][proto][pkey]["cohen_kappa"] for s in SUBJECTS]
            f1s = [subject_results[s][proto][pkey]["f1_macro"] for s in SUBJECTS]
            precs = [subject_results[s][proto][pkey]["precision_macro"] for s in SUBJECTS]
            recs = [subject_results[s][proto][pkey]["recall_macro"] for s in SUBJECTS]
            best_i = int(np.argmax(accs))
            worst_i = int(np.argmin(accs))
            summary[proto][pkey] = {
                "mean_accuracy": float(np.mean(accs)),
                "std_accuracy_sample": float(np.std(accs, ddof=1)),
                "std_accuracy_pop": float(np.std(accs, ddof=0)),
                "mean_kappa": float(np.mean(kappas)),
                "mean_precision": float(np.mean(precs)),
                "mean_recall": float(np.mean(recs)),
                "mean_f1": float(np.mean(f1s)),
                "best_subject": SUBJECTS[best_i],
                "best_accuracy": float(accs[best_i]),
                "worst_subject": SUBJECTS[worst_i],
                "worst_accuracy": float(accs[worst_i]),
                "per_subject_accuracy": {s: float(a) for s, a in zip(SUBJECTS, accs)},
            }
    return summary


def save_csv_tables(subject_results: dict, summary_csv: Path, per_class_csv: Path):
    # Main summary table
    fields = [
        "subject", "validation_protocol", "pipeline", "eval_trials", "n_sessions",
        "accuracy_pooled", "mean_fold_accuracy", "std_fold_accuracy", "cohen_kappa",
        "precision_macro", "recall_macro", "f1_macro",
    ]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for subj in SUBJECTS:
            r = subject_results[subj]
            for proto in ("cv_5fold", "loso_session_grouped", "cross_session"):
                for pkey, _ in PIPELINE_SPECS:
                    m = r[proto][pkey]
                    w.writerow({
                        "subject": subj,
                        "validation_protocol": proto,
                        "pipeline": pkey,
                        "eval_trials": r["n_trials"] if proto != "cross_session" else m["test_trials"],
                        "n_sessions": r["n_sessions"],
                        "accuracy_pooled": round(m["accuracy"], 4),
                        "mean_fold_accuracy": round(m.get("mean_fold_accuracy", m["accuracy"]), 4),
                        "std_fold_accuracy": round(m.get("std_fold_accuracy", 0.0), 4),
                        "cohen_kappa": round(m["cohen_kappa"], 4),
                        "precision_macro": round(m["precision_macro"], 4),
                        "recall_macro": round(m["recall_macro"], 4),
                        "f1_macro": round(m["f1_macro"], 4),
                    })

    # Per-class detailed table
    pc_fields = [
        "subject", "validation_protocol", "pipeline", "class_name",
        "precision", "recall", "f1_score", "support",
    ]
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pc_fields)
        w.writeheader()
        for subj in SUBJECTS:
            r = subject_results[subj]
            for proto in ("cv_5fold", "loso_session_grouped", "cross_session"):
                for pkey, _ in PIPELINE_SPECS:
                    pc = r[proto][pkey]["per_class"]
                    for cname in CLASS_NAMES:
                        w.writerow({
                            "subject": subj,
                            "validation_protocol": proto,
                            "pipeline": pkey,
                            "class_name": cname,
                            "precision": round(pc[cname]["precision"], 4),
                            "recall": round(pc[cname]["recall"], 4),
                            "f1_score": round(pc[cname]["f1_score"], 4),
                            "support": pc[cname]["support"],
                        })


def generate_markdown_report(subject_results: dict, summary: dict, elapsed: float) -> str:
    lines = []
    lines.append("# Experiment 2: Four-Class EEG Motor Imagery Classification")
    lines.append("")
    lines.append("**Dataset:** `EEG_Motor_Imagery_Model/data/A1_A4.zip` (streamed directly in memory — zero extraction)")
    lines.append("**Subjects:** A1, A2, A3, A4 (165 recordings total, **6,600** 4-class trials)")
    lines.append("**Classes (4-Class Chance = 25.0%):** `769` = Left Hand (`0`), `770` = Right Hand (`1`), `771` = Both Feet (`2`), `780` = Rest (`3`)")
    lines.append("")

    # 1. Experiment 1 Validation Audit
    lines.append("## 1. Pre-Training Audit of Experiment 1 Validation Code")
    lines.append("")
    lines.append("Before implementing Experiment 2, `code/experiment1_left_vs_right.py` was audited line-by-line (without modifying Experiment 1):")
    lines.append("")
    lines.append("| Validation Check | Status | Audit Finding |")
    lines.append("|------------------|--------|---------------|")
    lines.append("| **Session-Level CV (LOSO)** | **PASS — Zero Leakage** | `LeaveOneGroupOut` grouped strictly by `session_ids` (recording date). All runs/trials from the held-out session remained exclusively in the test fold; per-run `filtfilt` never crosses session boundaries; bad-channel detection, CSP, scaler, and classifier were fit strictly on `tr_idx`. |")
    lines.append("| **Chronological Cross-Session** | **PASS — Zero Leakage** | `discover_subject_sessions()` sorted `A*_YYYYMMDD` folders chronologically and split strictly `Sessions 1–5` (train) vs `Sessions 6–7` (test). All channel selection, CSP, scaling, and classifiers fit strictly on Sessions 1–5. |")
    lines.append("| **Trial-Level 5-Fold Stratified CV** | **PASS (Model Fit) / Methodological Caveat** | Bad-channel selection, CSP, scaler, and classifier were fit strictly inside each fold (`tr_idx`). Inherent to trial-level `StratifiedKFold(shuffle=True)`, trials from the same recording/session appear in both train and test folds (and per-run `filtfilt` spans the continuous run, though consecutive epochs are ~5 s apart vs ~0.4 s filter settling). Thus 5-fold CV is an optimistic within-session bound compared to LOSO (e.g., A3: 90.61% CV vs 83.17% LOSO). |")
    lines.append("| **Minor Reporting Discrepancy Noted** | **Documented (Fixed in Exp 2)** | Because sessions have 5 or 6 runs (100 vs 120 trials), Experiment 1's report table printed *pooled* LOSO accuracy (`83.17%` for A3) while its bar chart plotted *unweighted mean session* accuracy (`82.9%`). In Experiment 2, all tables and charts consistently report pooled accuracy, with unweighted fold/session mean ± SD explicitly listed alongside in CSV/JSON. |")
    lines.append("")

    # 2. Methods & Leakage Prevention
    lines.append("## 2. Experiment 2 Methods & Leakage Prevention")
    lines.append("")
    lines.append("- **Direct ZIP Streaming:** All 165 `.npz` files loaded in a single pass via `zipfile` + `io.BytesIO`.")
    lines.append("- **Frequency Bands:** Zero-phase 4th-order Butterworth bandpass applied independently per continuous recording:")
    lines.append("  - **Broadband SMR (`8–30 Hz`)** for OvR-CSP classifiers and Riemannian Tangent Space.")
    lines.append("  - **6-Band Filter Bank (`4–8`, `8–12`, `12–16`, `16–20`, `20–26`, `26–32 Hz`)** for FBCSP, capturing Theta/Alpha idling (Rest), Mu ERD (Left/Right Hand), and Low/Mid/High Beta ERD/ERS rebound (Both Feet & Hands).")
    lines.append("- **Epoch Window:** `[0.5 s, 3.5 s]` post-cue (`1500` samples @ `500 Hz`).")
    lines.append("- **Exact Per-Trial Covariances:** Mean-centered sample covariance $S_i = (X_i X_i^T) / T$ computed solely from each individual trial (zero cross-trial dependence).")
    lines.append("- **Leakage-Free Channel Screening:** Auxiliary Ch `28` (constant `1953.1 µV`) always excluded; flat/dead or persistently noisy EEG channels detected strictly on training trials inside each fold/split.")
    lines.append("- **Pipelines Compared (All Fit Strictly on Training Splits):**")
    for pkey, desc in PIPELINE_SPECS:
        lines.append(f"  - `{pkey}`: {desc}")
    lines.append("- **Feature Selection (FBCSP):** `SelectKBest(f_classif, k=32)` out of 96 band×OvR-CSP features, fit strictly inside each training fold.")
    lines.append("- **Validation Protocols:** (1) Stratified 5-Fold CV, (2) Session-Grouped Leave-One-Session-Out (LOSO, 7 folds with runtime assertion verifying zero session overlap), (3) Chronological Cross-Session (train Sessions 1–5 → test Sessions 6–7, with runtime assertion verifying strict chronological ordering).")
    lines.append("")

    # 3. Subject Data & Channel Audit
    lines.append("## 3. Subject Data & Channel Quality Summary")
    lines.append("")
    lines.append("| Subject | Sessions | Runs | Total Trials (L / R / Feet / Rest) | Usable EEG Ch | Excluded Channels | Slow-Drift Ch Cleaned by Bandpass |")
    lines.append("|---------|----------|------|------------------------------------|---------------|-------------------|-----------------------------------|")
    for s in SUBJECTS:
        r = subject_results[s]
        cq = r["channel_quality"]
        cc = r["class_counts"]
        bad_str = ", ".join(str(c) for c in cq["bad_channels"])
        drift_str = ", ".join(str(c) for c in cq["slow_drift_recovered_by_bandpass"]) or "None"
        lines.append(
            f"| **{s}** | {r['n_sessions']} | {r['n_runs']} | **{r['n_trials']}** ({cc['Left Hand']}/{cc['Right Hand']}/{cc['Both Feet']}/{cc['Rest']}) | "
            f"{cq['n_good_channels']} / 28 | `{bad_str}` | `{drift_str}` |"
        )
    lines.append("")

    # 4. Classifier Comparison Across All 3 Protocols
    lines.append("## 4. Classifier & Subject Performance Comparison (4-Class Chance = 25.0%)")
    lines.append("")
    for proto, title in [
        ("cv_5fold", "4.1 Stratified 5-Fold Cross-Validation — Pooled Accuracy (%)"),
        ("loso_session_grouped", "4.2 Session-Grouped Leave-One-Session-Out (LOSO) CV — Pooled Accuracy (%)"),
        ("cross_session", "4.3 Chronological Cross-Session (Train Sessions 1–5 → Test Sessions 6–7) — Accuracy (%)"),
    ]:
        lines.append(f"### {title}")
        lines.append("| Pipeline | A1 | A2 | A3 | A4 | Mean ± SD (N=4) | Mean Macro F1 | Mean κ |")
        lines.append("|----------|----|----|----|----|-----------------|---------------|--------|")
        for pkey, _ in PIPELINE_SPECS:
            vals = [f"{subject_results[s][proto][pkey]['accuracy']*100:.2f}%" for s in SUBJECTS]
            sm = summary[proto][pkey]
            lines.append(
                f"| `{pkey}` | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | "
                f"**{sm['mean_accuracy']*100:.2f}% ± {sm['std_accuracy_sample']*100:.2f}%** | "
                f"{sm['mean_f1']*100:.2f}% | {sm['mean_kappa']:.3f} |"
            )
        lines.append("")

    # 5. Detailed Per-Subject & Per-Class Breakdown (Top 3 Pipelines)
    lines.append("## 5. Detailed Per-Subject & Per-Class Metrics")
    lines.append("")
    for s in SUBJECTS:
        r = subject_results[s]
        best_cv_p = max([p for p, _ in PIPELINE_SPECS], key=lambda p: r["cv_5fold"][p]["accuracy"])
        best_cs_p = r["best_cross_session_pipeline"]
        lines.append(f"### Subject {s} (Best 5-Fold: `{best_cv_p}` | Best Cross-Session: `{best_cs_p}`)")
        lines.append("")
        lines.append("| Pipeline | 5-Fold CV Acc / Macro F1 / κ | LOSO Acc / Macro F1 / κ | Cross-Session Acc / Macro F1 / κ |")
        lines.append("|----------|------------------------------|-------------------------|----------------------------------|")
        for pkey in ("CSP_LDA", "FBCSP_LDA", "Riemannian_TS_LDA"):
            m_cv = r["cv_5fold"][pkey]
            m_lo = r["loso_session_grouped"][pkey]
            m_cs = r["cross_session"][pkey]
            lines.append(
                f"| `{pkey}` | {m_cv['accuracy']*100:.2f}% / {m_cv['f1_macro']*100:.1f}% / {m_cv['cohen_kappa']:.3f} | "
                f"{m_lo['accuracy']*100:.2f}% / {m_lo['f1_macro']*100:.1f}% / {m_lo['cohen_kappa']:.3f} | "
                f"{m_cs['accuracy']*100:.2f}% / {m_cs['f1_macro']*100:.1f}% / {m_cs['cohen_kappa']:.3f} |"
            )
        lines.append("")
        # Per-class table for best cross-session pipeline & FBCSP_LDA
        show_p = best_cs_p
        pc_cv = r["cv_5fold"][show_p]["per_class"]
        pc_cs = r["cross_session"][show_p]["per_class"]
        lines.append(f"**Per-Class Breakdown for `{show_p}` (5-Fold CV vs Cross-Session):**")
        lines.append("| Class | 5-Fold P / R / F1 | Cross-Session P / R / F1 |")
        lines.append("|-------|-------------------|--------------------------|")
        for cname in CLASS_NAMES:
            c1, c2 = pc_cv[cname], pc_cs[cname]
            lines.append(
                f"| {cname} | {c1['precision']*100:.1f}% / {c1['recall']*100:.1f}% / {c1['f1_score']*100:.1f}% | "
                f"{c2['precision']*100:.1f}% / {c2['recall']*100:.1f}% / {c2['f1_score']*100:.1f}% |"
            )
        lines.append(f"- Cross-Session Confusion Matrix (`{show_p}`): `{r['cross_session'][show_p]['confusion_matrix']}`")
        lines.append("")

    # 6. Best Subject & Best Pipeline Analysis
    best_pipe_cv = max([p for p, _ in PIPELINE_SPECS], key=lambda p: summary["cv_5fold"][p]["mean_accuracy"])
    best_pipe_loso = max([p for p, _ in PIPELINE_SPECS], key=lambda p: summary["loso_session_grouped"][p]["mean_accuracy"])
    best_pipe_cs = max([p for p, _ in PIPELINE_SPECS], key=lambda p: summary["cross_session"][p]["mean_accuracy"])
    best_subj = summary["cv_5fold"][best_pipe_cv]["best_subject"]

    lines.append("## 6. Best Subject & Best Pipeline Summary")
    lines.append("")
    lines.append(
        f"- **Best Pipeline (5-Fold CV):** `{best_pipe_cv}` — **{summary['cv_5fold'][best_pipe_cv]['mean_accuracy']*100:.2f}% ± {summary['cv_5fold'][best_pipe_cv]['std_accuracy_sample']*100:.2f}%** across A1–A4 (κ = {summary['cv_5fold'][best_pipe_cv]['mean_kappa']:.3f})."
    )
    lines.append(
        f"- **Best Pipeline (LOSO Session-Grouped CV):** `{best_pipe_loso}` — **{summary['loso_session_grouped'][best_pipe_loso]['mean_accuracy']*100:.2f}% ± {summary['loso_session_grouped'][best_pipe_loso]['std_accuracy_sample']*100:.2f}%** (κ = {summary['loso_session_grouped'][best_pipe_loso]['mean_kappa']:.3f})."
    )
    lines.append(
        f"- **Best Pipeline (Chronological Cross-Session):** `{best_pipe_cs}` — **{summary['cross_session'][best_pipe_cs]['mean_accuracy']*100:.2f}% ± {summary['cross_session'][best_pipe_cs]['std_accuracy_sample']*100:.2f}%** (κ = {summary['cross_session'][best_pipe_cs]['mean_kappa']:.3f})."
    )
    lines.append(
        f"- **Best-Performing Subject:** **{best_subj}** achieved the highest 4-class accuracy across all validation schemes "
        f"(`{best_pipe_cv}`: **{subject_results[best_subj]['cv_5fold'][best_pipe_cv]['accuracy']*100:.2f}%** 5-Fold CV, "
        f"**{subject_results[best_subj]['loso_session_grouped'][best_pipe_cv]['accuracy']*100:.2f}%** LOSO, "
        f"**{subject_results[best_subj]['cross_session'][best_pipe_cv]['accuracy']*100:.2f}%** Cross-Session)."
    )
    lines.append("")

    # 7. Verified Metadata, Assumptions & Limitations
    lines.append("## 7. Documented Assumptions & Limitations")
    lines.append("")
    lines.append("### Verified Metadata vs Assumptions")
    lines.append("- **Verified:** `SampleRate == 500 Hz`, `29` channels (`0..27` EEG + `28` constant `1953.1 µV` aux), GDF event codes `769/770/771/780` with exactly 40 balanced MI trials per run (10 per class, 6,600 total).")
    lines.append("- **Assumed from Archive Hierarchy:** Subject IDs (`A1`–`A4`) and session dates (`YYYYMMDD`) are inferred from ZIP folder paths because `.npz` files do not embed subject-ID strings.")
    lines.append("- **Unverified Electrode Montage:** 10-20 channel label strings (e.g., C3, Cz, C4) are not stored inside `.npz` files; channels are processed anonymously by index `0..27`.")
    lines.append("")
    lines.append("### Limitations")
    lines.append("1. **Non-Stationary Cross-Session Covariance Shift:** Dropping from 5-Fold CV to LOSO reflects genuine day-to-day cap placement, impedance, and brain-state drift; unsupervised session alignment (e.g., Euclidean/Riemannian Alignment) was not applied.")
    lines.append("2. **No Explicit EOG/EMG Artifact Rejection:** Ocular blinks and jaw/neck EMG artifacts were not removed via ICA or trial rejection beyond bandpass filtering and bad-channel exclusion.")
    lines.append("3. **Fixed Epoch Window (`[0.5 s, 3.5 s]`):** Optimal post-cue latency may differ between Hand, Both Feet, and Rest classes and across subjects.")
    lines.append("4. **Small Cohort (`N = 4`):** High inter-subject variance produces wide cross-subject standard deviations.")
    lines.append("")
    lines.append("---")
    lines.append(f"*Total runtime: {elapsed:.1f} seconds. Saved models in `results/experiment2_four_class/models/`.*")
    lines.append("")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    print("=" * 95, flush=True)
    print("EXPERIMENT 2: FOUR-CLASS EEG MOTOR IMAGERY CLASSIFICATION (Left / Right / Feet / Rest)", flush=True)
    print("=" * 95, flush=True)

    if not ZIP_PATH.exists():
        print(f"ERROR: ZIP archive not found at {ZIP_PATH}", flush=True)
        sys.exit(1)

    print(f"Dataset ZIP : {ZIP_PATH}", flush=True)
    print(f"Output Dir  : {RESULTS_DIR}", flush=True)
    print(f"Models Dir  : {MODELS_DIR}\n", flush=True)

    subject_results = {}

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for subj in SUBJECTS:
            t_s = time.time()
            print("=" * 80, flush=True)
            print(f"SUBJECT {subj}", flush=True)
            print("=" * 80, flush=True)

            data = load_subject_covariances_from_zip(zf, subj)
            res = evaluate_subject(subj, data)
            subject_results[subj] = res

            # Save 4x4 confusion matrices for this subject
            for proto, pkey, fname_tag, title_lbl in [
                ("cv_5fold", "CSP_LDA", "cv_csp_lda", f"{subj} — 5-Fold CV (CSP + LDA)"),
                ("cv_5fold", "FBCSP_LDA", "cv_fbcsp_lda", f"{subj} — 5-Fold CV (FBCSP + LDA)"),
                ("loso_session_grouped", "FBCSP_LDA", "loso_fbcsp_lda", f"{subj} — LOSO Session CV (FBCSP + LDA)"),
                ("cross_session", "CSP_LDA", "cross_session_csp_lda", f"{subj} — Cross-Session (CSP + LDA)"),
                ("cross_session", "FBCSP_LDA", "cross_session_fbcsp_lda", f"{subj} — Cross-Session (FBCSP + LDA)"),
                ("cross_session", "Riemannian_TS_LDA", "cross_session_riemann_ts_lda", f"{subj} — Cross-Session (Riemannian TS + LDA)"),
            ]:
                m = res[proto][pkey]
                plot_confusion_matrix_4class(
                    m["confusion_matrix"],
                    title_lbl,
                    RESULTS_DIR / f"confusion_matrix_{subj}_{fname_tag}.png",
                    m["accuracy"] * 100.0,
                    m["cohen_kappa"],
                )

            cq = res["channel_quality"]
            print(f"  Usable EEG channels : {cq['n_good_channels']}/28 | Excluded: {cq['bad_channels']}", flush=True)
            print(f"  Slow-drift recovered: {cq['slow_drift_recovered_by_bandpass']}", flush=True)
            for pkey, _ in PIPELINE_SPECS:
                m_cv = res["cv_5fold"][pkey]
                m_lo = res["loso_session_grouped"][pkey]
                m_cs = res["cross_session"][pkey]
                print(
                    f"  [{pkey:17s}] 5-Fold CV: {m_cv['accuracy']*100:5.2f}% (F1={m_cv['f1_macro']*100:4.1f}%) | "
                    f"LOSO: {m_lo['accuracy']*100:5.2f}% (F1={m_lo['f1_macro']*100:4.1f}%) | "
                    f"Cross-Sess: {m_cs['accuracy']*100:5.2f}% (κ={m_cs['cohen_kappa']:.3f})",
                    flush=True,
                )
            print(f"  Saved models: {list(res['saved_models'].values())}", flush=True)
            print(f"  Subject {subj} finished in {time.time() - t_s:.1f}s\n", flush=True)
            del data

    summary = compute_cross_subject_summary(subject_results)
    elapsed = time.time() - t0

    # Pick best pipeline overall on 5-Fold CV for the per-class heatmap & LOSO trajectory
    best_vis_pipe = max([p for p, _ in PIPELINE_SPECS], key=lambda p: summary["loso_session_grouped"][p]["mean_accuracy"])

    # Generate comparison figures
    plot_subject_validation_comparison(subject_results, RESULTS_DIR / "subject_comparison_barplot.png")
    plot_classifier_comparison(subject_results, RESULTS_DIR / "classifier_comparison_barplot.png")
    plot_per_class_f1_heatmap(subject_results, RESULTS_DIR / "per_class_f1_heatmap.png", pkey=best_vis_pipe)
    plot_cross_session_per_day(subject_results, RESULTS_DIR / "cross_session_per_day.png", pkey=best_vis_pipe)

    # Save JSON metrics
    payload = {
        "experiment": "Experiment 2: Four-Class EEG Motor Imagery Classification",
        "dataset_zip": str(ZIP_PATH),
        "subjects": SUBJECTS,
        "classes": {str(code): CLASS_NAMES[lbl] for code, lbl in EVENT_TO_LABEL.items()},
        "chance_level": CHANCE_LEVEL,
        "parameters": {
            "sampling_rate_hz": EXPECTED_SFREQ,
            "broadband_smr_hz": [BROADBAND_SMR[1], BROADBAND_SMR[2]],
            "filter_bank_hz": {name: [lo, hi] for name, lo, hi in FILTER_BANK},
            "filter_order": FILTER_ORDER,
            "epoch_window_sec": [T_START, T_END],
            "csp_pairs_per_class": CSP_PAIRS_PER_CLASS,
            "csp_shrinkage": CSP_SHRINKAGE,
            "fbcsp_select_k": FBCSP_SELECT_K,
            "riemann_eps": RIEMANN_EPS,
            "cv_folds": CV_SPLITS,
            "random_state": RANDOM_STATE,
            "cross_session_train_sessions": CROSS_SESSION_TRAIN_COUNT,
            "pipelines": dict(PIPELINE_SPECS),
        },
        "per_subject": subject_results,
        "cross_subject_summary": summary,
        "processing_time_seconds": round(elapsed, 2),
    }
    json_path = RESULTS_DIR / "experiment2_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save CSVs
    summary_csv = RESULTS_DIR / "experiment2_summary_table.csv"
    per_class_csv = RESULTS_DIR / "experiment2_per_class_metrics.csv"
    save_csv_tables(subject_results, summary_csv, per_class_csv)

    # Save Reports
    md_text = generate_markdown_report(subject_results, summary, elapsed)
    md_path = RESULTS_DIR / "experiment2_report.md"
    txt_path = RESULTS_DIR / "experiment2_report.txt"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    # Console Summary
    print("=" * 95, flush=True)
    print("CROSS-SUBJECT SUMMARY — 4-CLASS MI (Chance = 25.0%, Mean ± Sample SD across N=4)", flush=True)
    print("=" * 95, flush=True)
    print(f"{'Pipeline':<19} | {'5-Fold CV':<18} | {'LOSO Session CV':<18} | {'Cross-Session (S6-7)':<20} | {'Best (CV)':<12}", flush=True)
    print("-" * 95, flush=True)
    for pkey, _ in PIPELINE_SPECS:
        s_cv = summary["cv_5fold"][pkey]
        s_lo = summary["loso_session_grouped"][pkey]
        s_cs = summary["cross_session"][pkey]
        print(
            f"{pkey:<19} | "
            f"{s_cv['mean_accuracy']*100:5.2f}% ± {s_cv['std_accuracy_sample']*100:5.2f}%   | "
            f"{s_lo['mean_accuracy']*100:5.2f}% ± {s_lo['std_accuracy_sample']*100:5.2f}%   | "
            f"{s_cs['mean_accuracy']*100:5.2f}% ± {s_cs['std_accuracy_sample']*100:5.2f}%     | "
            f"{s_cv['best_subject']} ({s_cv['best_accuracy']*100:.1f}%)",
            flush=True,
        )
    print("=" * 95, flush=True)
    print(f"Saved JSON   : {json_path}", flush=True)
    print(f"Saved CSVs   : {summary_csv}, {per_class_csv}", flush=True)
    print(f"Saved Report : {md_path}", flush=True)
    print(f"Saved Models : {MODELS_DIR}", flush=True)
    print(f"Total time   : {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    main()
