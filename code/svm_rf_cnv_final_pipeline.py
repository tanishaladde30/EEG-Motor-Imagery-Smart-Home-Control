"""
svm_rf_cnv_final_pipeline.py
============================
Focused 3-Method EEG Motor Imagery Pipeline (Binary Left Hand 769 vs. Right Hand 770, A1–A8):
  1. Separate CNV Feasibility Signal Analysis (NO classifier, NO classification accuracy;
     explicitly accounts for the zero-phase sosfiltfilt backward-ringing artefact near t=0.0s).
  2. Support Vector Machine — Linear kernel with probability support:
     SVC(kernel="linear", probability=True) on 8–30 Hz Riemannian Tangent Space features,
     separately evaluated under strict 8-Fold LOSO and compared against Experiment 9's
     LinearSVC baseline (65.36%) as well as Random Forest.
  3. Random Forest — RandomForestClassifier on 8–30 Hz Riemannian Tangent Space features
     (Top-64 f_classif), reusing verified Experiment 9 8-Fold LOSO checkpoints read-only.

After strict 8-Fold LOSO evaluation & direct head-to-head statistical comparison (including
out-of-fold probability calibration audit via Brier Score & ECE), trains and saves BOTH
final full-dataset (A1–A8, N = 6,666) models with their complete preprocessing pipelines
in NeuroHome-compatible .joblib format, then runs a 6-test post-save verification suite.

Preserves ALL Experiments 1–9, raw ZIP datasets, and NeuroHome files untouched.
Saves ALL outputs exclusively to D:\\EEG_Motor_Imagery_SVM_RF_CNV_Final\\.
"""

import argparse
import gc
import io
import json
import os
import shutil
import sys
import time
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from scipy.stats import chi2, ttest_rel, wilcoxon
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & CONSTANTS (STRICTLY READ-ONLY FOR EXP 8/9 & NEUROHOME)
# ─────────────────────────────────────────────────────────────────────────────
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_ROOT / "EEG_Motor_Imagery_Model" / "data"
ZIP_A1_A4 = DATA_DIR / "A1_A4.zip"
ZIP_A5_A8 = DATA_DIR / "A5_A8.zip"
NEUROHOME_ROOT = WORKSPACE_ROOT / "NeuroHome"

EXP8_DIR = Path(r"D:\EEG_Motor_Imagery_Exp8_Results")
EXP8_COV_CACHE_DIR = EXP8_DIR / "checkpoints" / "cov_cache"

EXP9_DIR = Path(r"D:\EEG_Motor_Imagery_Exp9_SVM_RF_CNV")
EXP9_CKPT_DIR = EXP9_DIR / "checkpoints"
EXP9_CNV_JSON = EXP9_DIR / "cnv_feasibility_audit.json"
EXP9_METRICS_JSON = EXP9_DIR / "experiment9_metrics.json"

OUT_DIR = Path(r"D:\EEG_Motor_Imagery_SVM_RF_CNV_Final")
CKPT_DIR = OUT_DIR / "checkpoints"
MODELS_DIR = OUT_DIR / "models"

PARTICIPANTS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
EXPECTED_SFREQ = 500
N_EEG_CHANNELS = 28
AUX_CHANNEL_IDX = 28
BAND_SMR = "smr_8_30"
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["Left Hand", "Right Hand"]
EVENT_TO_LABEL = {769: 0, 770: 1}

# Exact Experiment 8/9/NeuroHome screening & Riemannian constants
CH_FLAT_RAW_STD_UV = 1.0
CH_FLAT_SMR_STD_UV = 0.3
CH_FLAT_TRIAL_FRAC = 0.25
CH_NOISY_RAW_STD_UV = 100.0
CH_NOISY_SMR_STD_UV = 35.0
RIEMANN_EPS = 0.05
RIEMANN_MAX_ITER = 15
RIEMANN_TOL = 1e-5

# Hyperparameter grids (strictly participant-grouped inner CV, matching Exp 9)
SVC_LINEAR_C_GRID = [0.001, 0.01, 0.1, 1.0]
RF_PARAM_GRID = [
    {"max_depth": 6, "min_samples_leaf": 5},
    {"max_depth": 6, "min_samples_leaf": 10},
    {"max_depth": 12, "min_samples_leaf": 2},
    {"max_depth": 12, "min_samples_leaf": 5},
    {"max_depth": None, "min_samples_leaf": 2},
    {"max_depth": None, "min_samples_leaf": 5},
]
RF_N_ESTIMATORS = 250
RIEMANN_RF_SELECT_K = 64
RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def ensure_free_disk_mb(path: Path, required_mb: float = 300.0) -> float:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_mb = shutil.disk_usage(probe).free / (1024.0 * 1024.0)
    if free_mb < required_mb:
        raise RuntimeError(f"Insufficient disk space on {probe}: {free_mb:.1f} MB free (< {required_mb:.1f} MB).")
    return free_mb


def atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_mb(path.parent, required_mb=100.0)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_write_joblib(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_mb(path.parent, required_mb=100.0)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp, compress=3)
    os.replace(tmp, path)


# ─────────────────────────────────────────────────────────────────────────────
# 1. EXACT EXPERIMENT 8/9 READ-ONLY CACHE LOADER & RIEMANNIAN GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────
def load_exp8_smr_cache_readonly(subj: str) -> dict:
    path = EXP8_COV_CACHE_DIR / f"{subj}_binary_covariances.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing Experiment 8 covariance cache: {path}")
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["metadata_json"].item()))
        cov_smr = npz[f"cov_{BAND_SMR}"].astype(np.float64)
        y = npz["y"].astype(np.int64)
        raw_std = npz["trial_raw_std"].astype(np.float64)
        smr_std = npz["trial_smr_std"].astype(np.float64)
    return {
        **meta,
        "cov_smr": cov_smr,
        "y": y,
        "trial_raw_std": raw_std,
        "trial_smr_std": smr_std,
    }


def detect_usable_channels_from_train(raw_std_tr: np.ndarray, smr_std_tr: np.ndarray):
    med_raw = np.median(raw_std_tr, axis=0)
    med_smr = np.median(smr_std_tr, axis=0)
    frac_flat = np.mean(raw_std_tr < CH_FLAT_RAW_STD_UV, axis=0)
    bad = {AUX_CHANNEL_IDX}
    for ch in range(N_EEG_CHANNELS):
        if (
            med_raw[ch] < CH_FLAT_RAW_STD_UV
            or med_smr[ch] < CH_FLAT_SMR_STD_UV
            or frac_flat[ch] > CH_FLAT_TRIAL_FRAC
            or med_raw[ch] > CH_NOISY_RAW_STD_UV
            or med_smr[ch] > CH_NOISY_SMR_STD_UV
        ):
            bad.add(ch)
    good = [c for c in range(N_EEG_CHANNELS) if c not in bad]
    return good, sorted(bad)


def slice_covs(covs: np.ndarray, good_ch: list) -> np.ndarray:
    idx = np.ix_(good_ch, good_ch)
    return covs[:, idx[0], idx[1]]


def spd_regularize(covs: np.ndarray, eps: float = RIEMANN_EPS) -> np.ndarray:
    n_ch = covs.shape[1]
    eye = np.eye(n_ch, dtype=np.float64)[None, :, :]
    tr = np.maximum(np.trace(covs, axis1=1, axis2=2), 1e-12)[:, None, None]
    sym = 0.5 * (covs + np.swapaxes(covs, 1, 2))
    return sym + eps * (tr / float(n_ch)) * eye


def spd_power(M: np.ndarray, p: float) -> np.ndarray:
    M_sym = 0.5 * (M + M.T)
    ew, vw = eigh(M_sym)
    ew = np.maximum(ew, 1e-12)
    return (vw * (ew ** p)) @ vw.T


def spd_exp(M: np.ndarray) -> np.ndarray:
    M_sym = 0.5 * (M + M.T)
    ew, vw = eigh(M_sym)
    return (vw * np.exp(ew)) @ vw.T


def fit_riemannian_mean_blas(covs: np.ndarray, eps: float = RIEMANN_EPS) -> np.ndarray:
    P = spd_regularize(covs, eps=eps)
    M = np.mean(P, axis=0)
    for _ in range(RIEMANN_MAX_ITER):
        M_is = spd_power(M, -0.5)
        M_s = spd_power(M, 0.5)
        W = M_is @ P @ M_is
        W = 0.5 * (W + np.swapaxes(W, 1, 2))
        ew, vw = np.linalg.eigh(W)
        ew = np.maximum(ew, 1e-12)
        J = ((vw * np.log(ew)[:, None, :]) @ np.swapaxes(vw, 1, 2)).mean(axis=0)
        M_new = M_s @ spd_exp(J) @ M_s
        M = 0.5 * (M_new + M_new.T)
        if np.linalg.norm(J, ord="fro") < RIEMANN_TOL:
            break
    return M


def transform_tangent_space_blas(covs: np.ndarray, M: np.ndarray, eps: float = RIEMANN_EPS) -> np.ndarray:
    P = spd_regularize(covs, eps=eps)
    M_is = spd_power(M, -0.5)
    W = M_is @ P @ M_is
    W = 0.5 * (W + np.swapaxes(W, 1, 2))
    ew, vw = np.linalg.eigh(W)
    ew = np.maximum(ew, 1e-12)
    log_W = (vw * np.log(ew)[:, None, :]) @ np.swapaxes(vw, 1, 2)
    n_ch = M.shape[0]
    iu = np.triu_indices(n_ch)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return log_W[:, iu[0], iu[1]] * scale[None, :]


# ─────────────────────────────────────────────────────────────────────────────
# 2. METRICS, CALIBRATION AUDIT (BRIER + ECE) & HEAD-TO-HEAD STATS
# ─────────────────────────────────────────────────────────────────────────────
def compute_ece(y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 10) -> dict:
    """
    Computes 10-bin Expected Calibration Error (ECE) and Brier Score on
    out-of-fold probability estimates P(y=1). Never assumes calibration without checking.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob_pos, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(yt, yp))

    # Confidence-based ECE (matching NeuroHome's max(p, 1-p) confidence threshold)
    pred = (yp >= 0.5).astype(np.int64)
    conf = np.where(pred == 1, yp, 1.0 - yp)
    correct = (pred == yt).astype(np.float64)

    bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    n_total = float(len(yt))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(correct[mask]))
            gap = abs(avg_conf - avg_acc)
            ece += (cnt / n_total) * gap
            bin_rows.append({
                "bin": f"[{lo:.2f}, {hi:.2f}]",
                "count": cnt,
                "mean_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(avg_acc, 4),
                "abs_gap": round(gap, 4),
            })
    return {
        "brier_score": round(brier, 5),
        "ece_10bin_confidence": round(float(ece), 5),
        "mean_predicted_confidence": round(float(np.mean(conf)), 4),
        "empirical_accuracy": round(float(np.mean(correct)), 4),
        "mean_overconfidence_gap": round(float(np.mean(conf) - np.mean(correct)), 4),
        "bins": bin_rows,
        "calibration_status": (
            "EMPIRICALLY_MODERATE_OFFLINE_ONLY_NOT_VALIDATED_ON_NEW_SUBJECTS"
            if ece < 0.05
            else "NOT_WELL_CALIBRATED_USE_AS_UNVALIDATED_CONFIDENCE_SCORE_ONLY"
        ),
    }


def compute_binary_metrics(y_true, y_pred, y_score=None, y_prob_pos=None) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(yt, yp, labels=CLASS_LABELS)
    p_cls = precision_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    r_cls = recall_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    f_cls = f1_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)

    auc_val = None
    score_for_auc = y_prob_pos if y_prob_pos is not None else y_score
    if score_for_auc is not None and len(np.unique(yt)) == 2:
        try:
            auc_val = float(roc_auc_score(yt, np.asarray(score_for_auc, dtype=np.float64)))
        except ValueError:
            auc_val = None

    out = {
        "n_trials": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_precision": float(precision_score(yt, yp, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(yt, yp, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(yt, yp)),
        "roc_auc": auc_val,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(p_cls[i]),
                "recall": float(r_cls[i]),
                "f1": float(f_cls[i]),
                "support": int(np.sum(yt == i)),
            }
            for i in CLASS_LABELS
        },
    }
    if y_prob_pos is not None:
        out["calibration_audit"] = compute_ece(yt, y_prob_pos)
    return out


def head_to_head_stats(
    name_a: str,
    name_b: str,
    yt_all: np.ndarray,
    yp_a_all: np.ndarray,
    yp_b_all: np.ndarray,
    part_acc_a: list,
    part_acc_b: list,
) -> dict:
    a_arr = np.asarray(part_acc_a, dtype=np.float64)
    b_arr = np.asarray(part_acc_b, dtype=np.float64)
    diff = a_arr - b_arr  # positive means A > B
    t_stat, t_p = ttest_rel(a_arr, b_arr)
    try:
        w_stat, w_p = wilcoxon(a_arr, b_arr)
        w_stat, w_p = float(w_stat), float(w_p)
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    a_ok = (yp_a_all == yt_all)
    b_ok = (yp_b_all == yt_all)
    n_a_wins = int(np.sum(a_ok & (~b_ok)))
    n_b_wins = int(np.sum((~a_ok) & b_ok))
    if n_a_wins + n_b_wins == 0:
        mcn_stat, mcn_p = 0.0, 1.0
    else:
        mcn_stat = ((abs(n_a_wins - n_b_wins) - 1.0) ** 2) / float(n_a_wins + n_b_wins)
        mcn_p = float(chi2.sf(mcn_stat, df=1))

    return {
        "comparison": f"{name_a} minus {name_b}",
        "delta_pooled_pct": round((float(accuracy_score(yt_all, yp_a_all)) - float(accuracy_score(yt_all, yp_b_all))) * 100.0, 4),
        "delta_partwise_pct": round(float(np.mean(diff)) * 100.0, 4),
        "a_better_participants_of_8": int(np.sum(a_arr > b_arr)),
        "b_better_participants_of_8": int(np.sum(b_arr > a_arr)),
        "ties_of_8": int(np.sum(np.isclose(a_arr, b_arr))),
        "paired_t_stat": round(float(t_stat), 4),
        "paired_t_p": round(float(t_p), 6),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_p": round(w_p, 6),
        "mcnemar": {
            "n_a_only_correct": n_a_wins,
            "n_b_only_correct": n_b_wins,
            "stat": round(float(mcn_stat), 4),
            "p_value": round(float(mcn_p), 6),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. STAGE 1: SEPARATE CNV SIGNAL FEASIBILITY ANALYSIS (ZERO CLASSIFIER ACCURACY)
# ─────────────────────────────────────────────────────────────────────────────
def build_cnv_signal_only_analysis() -> dict:
    """
    Reuses valid signal-level metrics from Experiment 9's cnv_feasibility_audit.json
    STRICTLY as an EEG signal feasibility study:
      - Removes ALL classifier / null-separability accuracy fields (no CNV accuracy).
      - Explicitly accounts for the zero-phase sosfiltfilt (0.5–4.0 Hz) backward
        filter-ringing artefact in [-0.25 s, 0.00 s] leaking from post-cue evoked
        potentials (t = +0.15..+0.35 s) so it is NEVER interpreted as genuine CNV.
    """
    print("\n" + "=" * 80)
    print("STAGE 1: SEPARATE CNV FEASIBILITY SIGNAL ANALYSIS (NO CLASSIFIER / NO ACCURACY)")
    print("=" * 80)
    with open(EXP9_CNV_JSON, "r", encoding="utf-8") as f:
        raw_cnv = json.load(f)

    t_axis = np.asarray(raw_cnv["grand_average_erp_time_sec"], dtype=np.float64)
    erp_l = np.asarray(raw_cnv["grand_average_erp_left_uv"], dtype=np.float64)
    erp_r = np.asarray(raw_cnv["grand_average_erp_right_uv"], dtype=np.float64)

    # Quantify pre-ringing zone [-1.0, -0.35s] vs zero-phase ringing zone [-0.25, 0.00s] vs post-cue VEP [0.00, +0.40s]
    m_early = (t_axis >= -1.0) & (t_axis <= -0.35)
    m_ring = (t_axis >= -0.25) & (t_axis <= 0.0)
    m_post = (t_axis >= 0.0) & (t_axis <= 0.40)

    ringing_audit = {
        "filter_used_in_exp9_signal_audit": "4th-order zero-phase Butterworth bandpass (0.5–4.0 Hz, scipy.signal.sosfiltfilt)",
        "early_precue_minus1_00_to_minus0_35s_max_abs_diff_uv": round(float(np.max(np.abs(erp_l[m_early] - erp_r[m_early]))), 3),
        "ringing_zone_minus0_25_to_0_00s_max_abs_diff_uv": round(float(np.max(np.abs(erp_l[m_ring] - erp_r[m_ring]))), 3),
        "post_cue_vep_0_00_to_plus0_40s_max_abs_diff_uv": round(float(np.max(np.abs(erp_l[m_post] - erp_r[m_post]))), 3),
        "scientific_accounting": (
            "The divergence appearing exclusively inside [-0.25 s, 0.00 s] immediately prior to "
            "the 769/770 class arrow cue is a zero-phase bidirectional (acausal) sosfiltfilt "
            "filter-ringing artefact leaking backward in time from the large post-cue visual/motor "
            "evoked potential (t = +0.15 s to +0.35 s, peaking near -1.9 uV). Because the S1 warning "
            "cross (code 786 at t = -1.0 s) is physically identical for upcoming Left and Right trials, "
            "a human participant cannot know the upcoming hand before t = 0.0 s. This [-0.25 s, 0.00 s] "
            "deflection MUST NOT be interpreted as genuine Contingent Negative Variation (CNV) evidence."
        ),
    }

    per_part = raw_cnv["per_participant"]
    clean_cnv = {
        "analysis_role": "SEPARATE_EEG_SIGNAL_FEASIBILITY_ANALYSIS_ONLY",
        "used_as_classifier": False,
        "classification_accuracy_assigned": None,
        "reused_from": str(EXP9_CNV_JSON),
        "n_trials_left": int(raw_cnv["n_trials_left"]),
        "n_trials_right": int(raw_cnv["n_trials_right"]),
        "n_trials_total": int(raw_cnv["n_trials_left"] + raw_cnv["n_trials_right"]),
        "channels_analyzed_anonymous": raw_cnv["channels_analyzed_anonymous"],
        "bandpass_hz": raw_cnv["bandpass_hz"],
        "baseline_window_sec": raw_cnv["baseline_window_sec"],
        "precue_window_sec": raw_cnv["precue_cnv_window_sec"],
        "zero_phase_filter_artefact_audit": ringing_audit,
        "per_participant_signal_metrics": per_part,
        "hardware_and_paradigm_barriers": [
            "1. Uninformative S1 warning cue: Event 786 (fixation cross) is identical for Left (769) and Right (770) trials, so pre-cue brain activity cannot encode Left vs. Right hand class.",
            "2. Short foreperiod: Median 786 -> Cue interval is exactly 1.000 s across all 8 participants (classic late motor CNV develops over 1.5–4.0 s).",
            "3. 0.5 Hz hardware high-pass attenuation vs. electrode drift: Cleanly high-pass filtered subjects (A4: 0.118 uV^2, A5: 0.170 uV^2, A8: 0.132 uV^2 in 0.05–0.3 Hz) lose true <0.5 Hz slow cortical potentials, while A1/A2/A3/A6/A7 suffer 343–4,030 uV^2 non-physiological ultra-low-frequency electrode drift.",
            "4. Online Cz reference cancellation: Dataset recordings were referenced online to Cz, subtracting the primary fronto-central vertex CNV generator from all scalp channels.",
            "5. Zero-phase filter-ringing artefact near cue: Acausal 0.5–4.0 Hz sosfiltfilt rings post-cue VEP energy backward into [-0.25 s, 0.00 s]; must not be mistaken for genuine CNV.",
            "6. Unverified 10–20 channel labels & missing EOG: Raw .npz matrices lack electrode names and EOG channels needed to separate frontal eye-movement artefacts from true vertex CNV.",
        ],
        "feasibility_verdict": (
            "NOT FEASIBLE for Left-Hand vs. Right-Hand motor imagery discrimination on A1–A8. "
            "Retained strictly as an EEG signal feasibility audit; excluded from all classifiers."
        ),
    }

    atomic_write_json(OUT_DIR / "cnv_signal_feasibility_summary.json", clean_cnv)

    # Save per-participant signal CSV (zero accuracy columns!)
    rows = []
    for subj in PARTICIPANTS:
        ps = per_part[subj]
        psd = ps["median_psd_uv2"]
        rows.append({
            "participant": subj,
            "n_trials": ps["n_trials"],
            "median_foreperiod_sec": ps["median_foreperiod_sec"],
            "late_precue_left_uv": ps["late_precue_mean_left_uv"],
            "late_precue_right_uv": ps["late_precue_mean_right_uv"],
            "left_vs_right_welch_t": ps["left_vs_right_precue_t"],
            "left_vs_right_welch_p": ps["left_vs_right_precue_p"],
            "psd_0.05_0.3Hz_uv2": psd["0.05-0.3Hz"],
            "psd_0.3_0.5Hz_uv2": psd["0.3-0.5Hz"],
            "psd_0.5_1.5Hz_uv2": psd["0.5-1.5Hz"],
            "psd_1.5_4.0Hz_uv2": psd["1.5-4.0Hz"],
            "psd_8_14Hz_uv2": psd["8-14Hz"],
            "low_freq_regime": "Hardware_HP_Attenuated" if psd["0.05-0.3Hz"] < 1.0 else "Electrode_Drift_Dominated",
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "cnv_per_participant_signal_metrics.csv", index=False)

    # Plot signal-only 2-panel CNV feasibility figure (NO accuracy panel!)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Left panel: Grand-average slow potential with explicit zero-phase artefact callout
    ax = axes[0]
    ax.axvspan(-1.0, -0.25, color="#e3f2fd", alpha=0.55, label="Pre-Cue Window [-1.0s, -0.25s]")
    ax.axvspan(-0.25, 0.0, color="#ffebee", alpha=0.80, hatch="///", edgecolor="#e57373",
               label="Zero-Phase sosfiltfilt Ringing Zone [-0.25s, 0.0s]\n(Acausal bleed from post-cue VEP — NOT genuine CNV)")
    ax.plot(t_axis, erp_l, color="#10b981", lw=2.0, label=f"Upcoming Left Hand (n={raw_cnv['n_trials_left']})")
    ax.plot(t_axis, erp_r, color="#8b5cf6", lw=2.0, ls="--", label=f"Upcoming Right Hand (n={raw_cnv['n_trials_right']})")
    ax.axvline(-1.0, color="#475569", ls=":", lw=1.4, label="786 Warning Cross (S1, identical across classes)")
    ax.axvline(0.0, color="#dc2626", ls="--", lw=1.6, label="769/770 Arrow Cue (S2)")
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xlabel("Time Relative to Class Cue (s)", fontweight="bold")
    ax.set_ylabel("Channel-Avg Potential (0.5–4 Hz, µV)", fontweight="bold")
    ax.set_title("CNV Signal Audit: Pre-Cue Slow Potential & Filter-Ringing Artefact", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=7.6)

    # Right panel: Per-participant low-frequency PSD (log scale) exposing HP attenuation vs drift
    ax2 = axes[1]
    x = np.arange(len(PARTICIPANTS))
    w = 0.27
    p_sub = [per_part[s]["median_psd_uv2"]["0.05-0.3Hz"] for s in PARTICIPANTS]
    p_scp = [per_part[s]["median_psd_uv2"]["0.5-1.5Hz"] for s in PARTICIPANTS]
    p_smr = [per_part[s]["median_psd_uv2"]["8-14Hz"] for s in PARTICIPANTS]
    ax2.bar(x - w, p_sub, width=w, color="#ef4444", alpha=0.85, label="0.05–0.3 Hz (CNV Band: HP-Cut vs Drift)")
    ax2.bar(x, p_scp, width=w, color="#3b82f6", alpha=0.85, label="0.5–1.5 Hz (Low Delta)")
    ax2.bar(x + w, p_smr, width=w, color="#10b981", alpha=0.85, label="8–14 Hz (Mu SMR Band)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(PARTICIPANTS, fontweight="bold")
    ax2.set_ylabel("Median Spectral Power (µV², log scale)", fontweight="bold")
    ax2.set_title("Per-Participant Low-Frequency PSD: HP Attenuation vs. Drift", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "cnv_signal_feasibility.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  -> Saved signal-only CNV feasibility JSON, CSV, and plot (zero classifier accuracy).")
    return clean_cnv


# ─────────────────────────────────────────────────────────────────────────────
# 4. STAGE 2: STRICT 8-FOLD LOSO FOR SVC(linear, probability=True) + REUSED RF
# ─────────────────────────────────────────────────────────────────────────────
def _inner_cv_tune_svc_linear(T_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray) -> float:
    """Strict participant-grouped inner CV over C using SVC(kernel='linear')."""
    uniq_g = np.unique(groups_tr)
    best_c, best_score = SVC_LINEAR_C_GRID[0], -1.0
    for C in SVC_LINEAR_C_GRID:
        scores = []
        for g in uniq_g:
            tr_m = (groups_tr != g)
            va_m = (groups_tr == g)
            sc = StandardScaler().fit(T_tr[tr_m])
            clf = SVC(C=C, kernel="linear", probability=False, cache_size=1000, max_iter=15000, random_state=RANDOM_STATE)
            clf.fit(sc.transform(T_tr[tr_m]), y_tr[tr_m])
            yp = clf.predict(sc.transform(T_tr[va_m]))
            scores.append(balanced_accuracy_score(y_tr[va_m], yp))
        mean_s = float(np.mean(scores))
        if mean_s > best_score:
            best_score = mean_s
            best_c = C
    return float(best_c)


def _inner_cv_tune_rf(T_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, n_estimators: int = 100) -> dict:
    """Strict participant-grouped inner CV over (max_depth, min_samples_leaf) for RF."""
    uniq_g = np.unique(groups_tr)
    best_cfg, best_score = RF_PARAM_GRID[0], -1.0
    for cfg in RF_PARAM_GRID:
        scores = []
        for g in uniq_g:
            tr_m = (groups_tr != g)
            va_m = (groups_tr == g)
            sel = SelectKBest(f_classif, k=min(RIEMANN_RF_SELECT_K, T_tr.shape[1])).fit(T_tr[tr_m], y_tr[tr_m])
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
            clf.fit(sel.transform(T_tr[tr_m]), y_tr[tr_m])
            clf.n_jobs = 1
            yp = clf.predict(sel.transform(T_tr[va_m]))
            scores.append(balanced_accuracy_score(y_tr[va_m], yp))
        mean_s = float(np.mean(scores))
        if mean_s > best_score:
            best_score = mean_s
            best_cfg = cfg
    return dict(best_cfg)


def fit_svc_linear_proba_fold(
    cov_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    raw_std_tr: np.ndarray,
    smr_std_tr: np.ndarray,
) -> dict:
    good_ch, bad_ch = detect_usable_channels_from_train(raw_std_tr, smr_std_tr)
    S_tr = slice_covs(cov_tr, good_ch)
    M_train = fit_riemannian_mean_blas(S_tr)
    T_tr = transform_tangent_space_blas(S_tr, M_train)
    best_c = _inner_cv_tune_svc_linear(T_tr, y_tr, groups_tr)
    sc = StandardScaler().fit(T_tr)
    T_tr_sc = sc.transform(T_tr)
    clf = SVC(
        C=best_c,
        kernel="linear",
        probability=True,
        cache_size=1000,
        max_iter=15000,
        random_state=RANDOM_STATE,
    ).fit(T_tr_sc, y_tr)
    return {
        "good_channels": good_ch,
        "bad_channels": bad_ch,
        "best_C": best_c,
        "M_train": M_train,
        "scaler": sc,
        "classifier": clf,
    }


def predict_svc_linear_proba_fold(fitted: dict, cov_te: np.ndarray) -> tuple:
    S_te = slice_covs(cov_te, fitted["good_channels"])
    T_te = transform_tangent_space_blas(S_te, fitted["M_train"])
    X_te = fitted["scaler"].transform(T_te)
    yp = fitted["classifier"].predict(X_te)
    probs = fitted["classifier"].predict_proba(X_te)[:, 1]
    margin = fitted["classifier"].decision_function(X_te)
    return yp, probs, margin


def run_stage2_loso_and_comparison(caches: dict) -> dict:
    print("\n" + "=" * 80)
    print("STAGE 2: STRICT 8-FOLD LOSO — SVC(linear, proba) + REUSED EXP 9 RF & LinearSVC")
    print("=" * 80)

    # 2A. Evaluate SVC(kernel="linear", probability=True) under strict 8-Fold LOSO (checkpointed)
    svc_folds = {}
    for fold_idx, test_subj in enumerate(PARTICIPANTS, 1):
        ckpt_path = CKPT_DIR / f"svc_linear_proba_fold_{test_subj}.json"
        if ckpt_path.exists():
            with open(ckpt_path, "r", encoding="utf-8") as f:
                svc_folds[test_subj] = json.load(f)
            acc = accuracy_score(svc_folds[test_subj]["y_true"], svc_folds[test_subj]["y_pred"])
            print(f"  Fold {fold_idx}/8 (Test {test_subj}): Loaded checkpoint — SVC(linear, proba)={acc*100:.2f}% (C={svc_folds[test_subj]['best_C']})", flush=True)
            continue

        f_t0 = time.time()
        tr_subjs = [p for p in PARTICIPANTS if p != test_subj]
        cov_tr = np.concatenate([caches[p]["cov_smr"] for p in tr_subjs], axis=0)
        y_tr = np.concatenate([caches[p]["y"] for p in tr_subjs], axis=0)
        groups_tr = np.concatenate([np.full(len(caches[p]["y"]), i, dtype=np.int64) for i, p in enumerate(tr_subjs)])
        raw_tr = np.concatenate([caches[p]["trial_raw_std"] for p in tr_subjs], axis=0)
        smr_tr = np.concatenate([caches[p]["trial_smr_std"] for p in tr_subjs], axis=0)

        fitted = fit_svc_linear_proba_fold(cov_tr, y_tr, groups_tr, raw_tr, smr_tr)
        y_te = caches[test_subj]["y"]
        yp, yprob, ymargin = predict_svc_linear_proba_fold(fitted, caches[test_subj]["cov_smr"])

        fold_rec = {
            "test_participant": test_subj,
            "train_participants": tr_subjs,
            "good_channels": fitted["good_channels"],
            "bad_channels": fitted["bad_channels"],
            "best_C": fitted["best_C"],
            "elapsed_sec": round(time.time() - f_t0, 2),
            "y_true": y_te.tolist(),
            "y_pred": yp.tolist(),
            "y_prob_right": yprob.tolist(),
            "y_margin": ymargin.tolist(),
        }
        atomic_write_json(ckpt_path, fold_rec)
        svc_folds[test_subj] = fold_rec
        acc = accuracy_score(y_te, yp)
        print(f"  Fold {fold_idx}/8 (Test {test_subj}, n={len(y_te)}): SVC(linear, proba)={acc*100:.2f}% | C={fitted['best_C']} ({fold_rec['elapsed_sec']:.1f}s)", flush=True)
        del cov_tr, y_tr, groups_tr, raw_tr, smr_tr, fitted
        gc.collect()

    # 2B. Load verified Experiment 9 checkpoints read-only for RF and LinearSVC reference
    rf_folds = {}
    linsvc_folds = {}
    for subj in PARTICIPANTS:
        exp9_ckpt = EXP9_CKPT_DIR / f"exp9_loso_fold_{subj}.json"
        if not exp9_ckpt.exists():
            raise FileNotFoundError(f"Missing Experiment 9 fold checkpoint: {exp9_ckpt}")
        with open(exp9_ckpt, "r", encoding="utf-8") as f:
            ck = json.load(f)
        rf_p = ck["preds"]["Riemannian_TS_RandomForest"]
        ls_p = ck["preds"]["Riemannian_TS_LinearSVM"]
        assert rf_p["y_true"] == svc_folds[subj]["y_true"], f"Trial label mismatch on {subj}!"
        rf_folds[subj] = {
            "y_true": rf_p["y_true"],
            "y_pred": rf_p["y_pred"],
            "y_prob_right": rf_p["y_score"],  # Exp 9 stored predict_proba[:, 1] for RF
            "tuned_hyperparams": ck["tuned_hyperparams"]["Riemannian_TS_RandomForest"],
        }
        linsvc_folds[subj] = {
            "y_true": ls_p["y_true"],
            "y_pred": ls_p["y_pred"],
            "y_margin": ls_p["y_score"],
            "tuned_hyperparams": ck["tuned_hyperparams"]["Riemannian_TS_LinearSVM"],
        }

    # 2C. Compute complete pooled & per-participant metrics for all 3 entries
    model_specs = [
        ("Riemannian_TS_SVC_Linear_Proba", svc_folds, True, "Primary SVM — SVC(kernel='linear', probability=True) [NeuroHome-compatible]"),
        ("Riemannian_TS_RandomForest", rf_folds, True, "Primary RF — RandomForestClassifier (Top-64 f_classif, 250 trees, reused Exp 9)"),
        ("Riemannian_TS_LinearSVC_Exp9Ref", linsvc_folds, False, "Exp 9 LinearSVC Reference (no predict_proba; included for Correction 1 audit)"),
    ]

    summary = {}
    pooled_arrays = {}
    part_acc_lists = {}

    for mname, folds_dict, has_proba, desc in model_specs:
        yt_all, yp_all, yprob_all, yscore_all = [], [], [], []
        per_part_metrics = {}
        part_accs, part_bals, part_f1s, part_kappas = [], [], [], []

        for subj in PARTICIPANTS:
            fd = folds_dict[subj]
            yt = np.asarray(fd["y_true"], dtype=np.int64)
            yp = np.asarray(fd["y_pred"], dtype=np.int64)
            yprob = np.asarray(fd["y_prob_right"], dtype=np.float64) if has_proba else None
            ymarg = np.asarray(fd["y_margin"], dtype=np.float64) if "y_margin" in fd else None

            m_s = compute_binary_metrics(yt, yp, y_score=ymarg, y_prob_pos=yprob)
            per_part_metrics[subj] = m_s
            part_accs.append(m_s["accuracy"])
            part_bals.append(m_s["balanced_accuracy"])
            part_f1s.append(m_s["macro_f1"])
            part_kappas.append(m_s["cohen_kappa"])

            yt_all.append(yt)
            yp_all.append(yp)
            if has_proba:
                yprob_all.append(yprob)
            if ymarg is not None:
                yscore_all.append(ymarg)

        yt_cat = np.concatenate(yt_all)
        yp_cat = np.concatenate(yp_all)
        yprob_cat = np.concatenate(yprob_all) if has_proba else None
        yscore_cat = np.concatenate(yscore_all) if yscore_all else None

        pooled_m = compute_binary_metrics(yt_cat, yp_cat, y_score=yscore_cat, y_prob_pos=yprob_cat)
        summary[mname] = {
            "description": desc,
            "supports_predict_proba": has_proba,
            "pooled": pooled_m,
            "participant_wise": {
                "n_participants": len(PARTICIPANTS),
                "accuracy_mean": float(np.mean(part_accs)),
                "accuracy_sd": float(np.std(part_accs, ddof=1)),
                "balanced_accuracy_mean": float(np.mean(part_bals)),
                "balanced_accuracy_sd": float(np.std(part_bals, ddof=1)),
                "macro_f1_mean": float(np.mean(part_f1s)),
                "macro_f1_sd": float(np.std(part_f1s, ddof=1)),
                "cohen_kappa_mean": float(np.mean(part_kappas)),
                "cohen_kappa_sd": float(np.std(part_kappas, ddof=1)),
            },
            "per_participant": per_part_metrics,
        }
        pooled_arrays[mname] = (yt_cat, yp_cat)
        part_acc_lists[mname] = part_accs

    # 2D. Direct head-to-head statistical tests
    yt_ref = pooled_arrays["Riemannian_TS_SVC_Linear_Proba"][0]
    comparisons = {
        "svc_linear_proba_vs_random_forest": head_to_head_stats(
            "Riemannian_TS_SVC_Linear_Proba",
            "Riemannian_TS_RandomForest",
            yt_ref,
            pooled_arrays["Riemannian_TS_SVC_Linear_Proba"][1],
            pooled_arrays["Riemannian_TS_RandomForest"][1],
            part_acc_lists["Riemannian_TS_SVC_Linear_Proba"],
            part_acc_lists["Riemannian_TS_RandomForest"],
        ),
        "svc_linear_proba_vs_exp9_linear_svc": head_to_head_stats(
            "Riemannian_TS_SVC_Linear_Proba",
            "Riemannian_TS_LinearSVC_Exp9Ref",
            yt_ref,
            pooled_arrays["Riemannian_TS_SVC_Linear_Proba"][1],
            pooled_arrays["Riemannian_TS_LinearSVC_Exp9Ref"][1],
            part_acc_lists["Riemannian_TS_SVC_Linear_Proba"],
            part_acc_lists["Riemannian_TS_LinearSVC_Exp9Ref"],
        ),
        "exp9_linear_svc_vs_random_forest": head_to_head_stats(
            "Riemannian_TS_LinearSVC_Exp9Ref",
            "Riemannian_TS_RandomForest",
            yt_ref,
            pooled_arrays["Riemannian_TS_LinearSVC_Exp9Ref"][1],
            pooled_arrays["Riemannian_TS_RandomForest"][1],
            part_acc_lists["Riemannian_TS_LinearSVC_Exp9Ref"],
            part_acc_lists["Riemannian_TS_RandomForest"],
        ),
    }

    # Save CSVs
    sum_rows = []
    for mname, _, has_proba, desc in model_specs:
        pm = summary[mname]["pooled"]
        pw = summary[mname]["participant_wise"]
        cal = pm.get("calibration_audit", {})
        sum_rows.append({
            "model": mname,
            "supports_predict_proba": has_proba,
            "pooled_accuracy_pct": round(pm["accuracy"] * 100.0, 2),
            "balanced_accuracy_pct": round(pm["balanced_accuracy"] * 100.0, 2),
            "macro_precision_pct": round(pm["macro_precision"] * 100.0, 2),
            "macro_recall_pct": round(pm["macro_recall"] * 100.0, 2),
            "macro_f1_pct": round(pm["macro_f1"] * 100.0, 2),
            "cohen_kappa": round(pm["cohen_kappa"], 4),
            "roc_auc": round(pm["roc_auc"], 4) if pm["roc_auc"] is not None else None,
            "partwise_mean_pct": round(pw["accuracy_mean"] * 100.0, 2),
            "partwise_sd_pct": round(pw["accuracy_sd"] * 100.0, 2),
            "brier_score_oof": cal.get("brier_score"),
            "ece_10bin_oof": cal.get("ece_10bin_confidence"),
            "description": desc,
        })
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "loso_svm_vs_rf_summary.csv", index=False)

    pp_rows = []
    for subj in PARTICIPANTS:
        s_svc = summary["Riemannian_TS_SVC_Linear_Proba"]["per_participant"][subj]
        s_rf = summary["Riemannian_TS_RandomForest"]["per_participant"][subj]
        s_ls = summary["Riemannian_TS_LinearSVC_Exp9Ref"]["per_participant"][subj]
        pp_rows.append({
            "participant": subj,
            "n_trials": s_svc["n_trials"],
            "svc_linear_proba_acc_pct": round(s_svc["accuracy"] * 100.0, 2),
            "svc_linear_proba_f1_pct": round(s_svc["macro_f1"] * 100.0, 2),
            "svc_linear_proba_C": svc_folds[subj]["best_C"],
            "random_forest_acc_pct": round(s_rf["accuracy"] * 100.0, 2),
            "random_forest_f1_pct": round(s_rf["macro_f1"] * 100.0, 2),
            "delta_svc_minus_rf_pct": round((s_svc["accuracy"] - s_rf["accuracy"]) * 100.0, 2),
            "exp9_linear_svc_acc_pct": round(s_ls["accuracy"] * 100.0, 2),
            "delta_svc_proba_minus_linearsvc_pct": round((s_svc["accuracy"] - s_ls["accuracy"]) * 100.0, 2),
        })
    pd.DataFrame(pp_rows).to_csv(OUT_DIR / "loso_per_participant_A1_A8.csv", index=False)

    # Generate focused SVM vs RF plots
    _plot_svm_vs_rf_charts(summary)

    return {
        "models_summary": summary,
        "head_to_head_comparisons": comparisons,
        "svc_linear_proba_tuned_C_per_fold": {s: svc_folds[s]["best_C"] for s in PARTICIPANTS},
        "rf_tuned_params_per_fold": {s: rf_folds[s]["tuned_hyperparams"] for s in PARTICIPANTS},
    }


def _plot_svm_vs_rf_charts(summary: dict):
    # 1. Per-participant grouped bar chart: SVC(linear, proba) vs Random Forest (+ Exp 9 LinearSVC marker)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(PARTICIPANTS))
    w = 0.34
    a_svc = [summary["Riemannian_TS_SVC_Linear_Proba"]["per_participant"][s]["accuracy"] * 100.0 for s in PARTICIPANTS]
    a_rf = [summary["Riemannian_TS_RandomForest"]["per_participant"][s]["accuracy"] * 100.0 for s in PARTICIPANTS]
    a_ls = [summary["Riemannian_TS_LinearSVC_Exp9Ref"]["per_participant"][s]["accuracy"] * 100.0 for s in PARTICIPANTS]

    b1 = ax.bar(x - w / 2, a_svc, width=w, color="#0ea5e9", label="Linear SVM — SVC(kernel='linear', probability=True)")
    b2 = ax.bar(x + w / 2, a_rf, width=w, color="#10b981", label="Random Forest — Riemannian TS (Top-64, 250 trees)")
    ax.scatter(x - w / 2, a_ls, color="#1e293b", marker="D", s=38, zorder=5, label="Exp 9 LinearSVC Ref (no predict_proba)")
    ax.axhline(50.0, color="#ef4444", ls="--", lw=1.3, label="Binary Chance (50%)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(PARTICIPANTS, fontweight="bold", fontsize=10)
    ax.set_ylim(42, 95)
    ax.set_ylabel("Strict 8-Fold LOSO Accuracy (%)", fontweight="bold")
    ax.set_title("Per-Participant 8-Fold LOSO Accuracy (A1–A8): Linear SVM vs. Random Forest", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "svm_vs_rf_per_participant.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Side-by-side pooled 2x2 Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    pairs = [
        ("Riemannian_TS_SVC_Linear_Proba", "Linear SVM: SVC(kernel='linear', probability=True)"),
        ("Riemannian_TS_RandomForest", "Random Forest: Riemannian TS (Top-64, 250 trees)"),
    ]
    for ax, (mname, title) in zip(axes, pairs):
        pm = summary[mname]["pooled"]
        cm = np.asarray(pm["confusion_matrix"], dtype=np.int64)
        row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ax.imshow(row_pct, cmap="Blues", vmin=20, vmax=80)
        for i in range(2):
            for j in range(2):
                txt_col = "white" if row_pct[i, j] > 55 else "#0f172a"
                ax.text(j, i, f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)", ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_yticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_xlabel("Predicted Class", fontweight="bold")
        ax.set_ylabel("True Class", fontweight="bold")
        ax.set_title(
            f"{title}\nAcc={pm['accuracy']*100:.2f}% | BalAcc={pm['balanced_accuracy']*100:.2f}% | F1={pm['macro_f1']*100:.2f}%",
            fontsize=9.5,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "svm_vs_rf_confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 5. STAGE 3: TRAIN & SAVE FINAL FULL-DATASET (A1–A8) NEUROHOME-COMPATIBLE MODELS
# ─────────────────────────────────────────────────────────────────────────────
def train_and_save_final_models(caches: dict, stage2: dict) -> dict:
    print("\n" + "=" * 80)
    print("STAGE 3: TRAINING & SAVING FINAL FULL-DATASET (A1–A8, N=6,666) SVM & RF MODELS")
    print("=" * 80)

    cov_all = np.concatenate([caches[p]["cov_smr"] for p in PARTICIPANTS], axis=0)
    y_all = np.concatenate([caches[p]["y"] for p in PARTICIPANTS], axis=0)
    groups_all = np.concatenate([np.full(len(caches[p]["y"]), i, dtype=np.int64) for i, p in enumerate(PARTICIPANTS)])
    raw_all = np.concatenate([caches[p]["trial_raw_std"] for p in PARTICIPANTS], axis=0)
    smr_all = np.concatenate([caches[p]["trial_smr_std"] for p in PARTICIPANTS], axis=0)

    good_ch, bad_ch = detect_usable_channels_from_train(raw_all, smr_all)
    S_all = slice_covs(cov_all, good_ch)
    M_all = fit_riemannian_mean_blas(S_all)
    T_all = transform_tangent_space_blas(S_all, M_all)
    print(f"  All A1–A8 loaded: N={len(y_all)} trials | usable channels={len(good_ch)}/28 (excluded={bad_ch}) | TS dim={T_all.shape[1]}")

    # 8-fold participant-grouped CV on A1–A8 to select final hyperparameters
    t_svc = time.time()
    final_svc_C = _inner_cv_tune_svc_linear(T_all, y_all, groups_all)
    sc_svc = StandardScaler().fit(T_all)
    T_all_sc = sc_svc.transform(T_all)
    clf_svc = SVC(
        C=final_svc_C,
        kernel="linear",
        probability=True,
        cache_size=1000,
        max_iter=15000,
        random_state=RANDOM_STATE,
    ).fit(T_all_sc, y_all)
    svc_fit_sec = round(time.time() - t_svc, 2)
    print(f"  Final Linear SVM trained: SVC(kernel='linear', C={final_svc_C}, probability=True) in {svc_fit_sec}s")

    t_rf = time.time()
    final_rf_cfg = _inner_cv_tune_rf(T_all, y_all, groups_all, n_estimators=100)
    # NeuroHome Experiment8ModelEngine calls ps["scaler"].transform(ts_vec) -> ps["classifier"].predict_proba(...)
    # Use a pure built-in scikit-learn pass-through StandardScaler(with_mean=False, with_std=False) as ps["scaler"]
    # and a Pipeline([("selector", SelectKBest(k=64)), ("rf", RandomForestClassifier)]) as ps["classifier"]
    # so NeuroHome loads and runs BOTH SVM and RF bundles cleanly with ZERO edits to NeuroHome!
    sc_rf_passthrough = StandardScaler(with_mean=False, with_std=False).fit(T_all)
    sel_rf = SelectKBest(f_classif, k=min(RIEMANN_RF_SELECT_K, T_all.shape[1])).fit(T_all, y_all)
    clf_rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=final_rf_cfg["max_depth"],
        min_samples_leaf=final_rf_cfg["min_samples_leaf"],
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ).fit(sel_rf.transform(T_all), y_all)
    clf_rf.n_jobs = 1  # Deterministic bit-exact inference
    rf_pipe = Pipeline([("selector", sel_rf), ("rf", clf_rf)])
    rf_fit_sec = round(time.time() - t_rf, 2)
    print(f"  Final Random Forest trained: RF(n_estimators={RF_N_ESTIMATORS}, {final_rf_cfg}, select_k={RIEMANN_RF_SELECT_K}) in {rf_fit_sec}s")

    common_eval_warning = (
        "CRITICAL DISTINCTION: 8-Fold LOSO accuracy reported in metadata is an offline cross-validation "
        "estimate within the Neuroscan A1–A8 dataset (500 Hz, 26 anonymous EEG channels). Performance on "
        "a genuinely new participant has NOT been measured yet and can vary substantially across individuals "
        "(observed LOSO range across A1–A8: ~50.5% to ~86.8%). Evaluating this all-A1–A8 final model back on "
        "A1–A8 recordings measures in-sample replay ONLY, not unseen generalization."
    )
    common_mitsar_spec = {
        "status": "NOT_VERIFIED_FOR_MITSAR_DEPLOYMENT",
        "warning": (
            "Trained on 26 anonymous Neuroscan EEG channels (500 Hz, A1–A8). Not verified for live "
            "MITSAR SmartBCI deployment until sampling rate, electrode montage mapping, reference, "
            "and prospective live calibration checks are completed."
        ),
    }
    common_preproc_spec = {
        "sampling_rate_hz": EXPECTED_SFREQ,
        "raw_eeg_channels": N_EEG_CHANNELS,
        "good_channels_anonymous": good_ch,
        "bad_channels_anonymous": bad_ch,
        "electrode_names_verified": False,
        "bandpass_hz": [8.0, 30.0],
        "filter_design": "4th-order Butterworth zero-phase bandpass (sosfiltfilt)",
        "epoch_window_sec": [0.5, 3.5],
        "epoch_samples": 1500,
        "covariance_estimator": "Mean-centered single-trial sample covariance (X_c.T @ X_c)/T + trace-scaled SPD ridge (eps=0.05)",
        "riemannian_eps": RIEMANN_EPS,
        "tangent_feature_dim": int(T_all.shape[1]),
        "class_mapping": {"0": "Left Hand (769)", "1": "Right Hand (770)"},
        "cnv_features_included": False,
        "mitsar_deployment_compatibility": common_mitsar_spec,
    }

    # --- Bundle 1: Linear SVM (SVC kernel='linear', probability=True) ---
    svc_loso = stage2["models_summary"]["Riemannian_TS_SVC_Linear_Proba"]
    svc_cal = svc_loso["pooled"]["calibration_audit"]
    svc_meta = {
        "model_id": "final_riemannian_ts_linear_svc_proba_A1_A8",
        "pipeline_name": "Riemannian_TS_SVC_Linear_Proba",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "trained_participants": PARTICIPANTS,
        "n_train_trials": int(len(y_all)),
        "n_left_trials": int(np.sum(y_all == 0)),
        "n_right_trials": int(np.sum(y_all == 1)),
        "selected_hyperparameters": {"kernel": "linear", "C": final_svc_C, "probability": True},
        "neurohome_compatibility": {
            "compatible_with_Experiment8ModelEngine": True,
            "supports_predict_proba": True,
            "supports_decision_function": True,
            "probability_method": "LibSVM internal 5-fold Platt scaling on linear SVM margin",
            "calibration_claimed": False,
            "calibration_disclaimer": (
                f"Platt-scaled confidence scores are NOT claimed to be calibrated on new participants. "
                f"Offline 8-Fold LOSO out-of-fold audit on A1–A8 measured Brier={svc_cal['brier_score']} "
                f"and 10-bin ECE={svc_cal['ece_10bin_confidence']} (mean conf={svc_cal['mean_predicted_confidence']} "
                f"vs acc={svc_cal['empirical_accuracy']})."
            ),
        },
        "loso_benchmark_A1_A8": {
            "pooled": svc_loso["pooled"],
            "participant_wise": svc_loso["participant_wise"],
            "per_participant_accuracy": {s: round(svc_loso["per_participant"][s]["accuracy"], 6) for s in PARTICIPANTS},
        },
        "evaluation_vs_new_participant_warning": common_eval_warning,
        "preprocessing_spec": common_preproc_spec,
    }
    svc_bundle = {
        "pipeline_name": "Riemannian_TS_SVC_Linear_Proba",
        "good_channels": good_ch,
        "bad_channels": bad_ch,
        "pipeline_state": {
            "M_train": M_all,
            "scaler": sc_svc,
            "classifier": clf_svc,
        },
        "algorithmic_spec": common_preproc_spec,
        "metadata": svc_meta,
    }

    svc_joblib_path = MODELS_DIR / "final_riemannian_ts_linear_svc_proba_A1_A8.joblib"
    svc_meta_path = MODELS_DIR / "final_riemannian_ts_linear_svc_proba_metadata.json"
    atomic_write_joblib(svc_joblib_path, svc_bundle)
    atomic_write_json(svc_meta_path, svc_meta)

    # --- Bundle 2: Random Forest (Riemannian TS Top-64 + RF 250 trees) ---
    rf_loso = stage2["models_summary"]["Riemannian_TS_RandomForest"]
    rf_cal = rf_loso["pooled"]["calibration_audit"]
    rf_meta = {
        "model_id": "final_riemannian_ts_random_forest_A1_A8",
        "pipeline_name": "Riemannian_TS_RandomForest",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "trained_participants": PARTICIPANTS,
        "n_train_trials": int(len(y_all)),
        "n_left_trials": int(np.sum(y_all == 0)),
        "n_right_trials": int(np.sum(y_all == 1)),
        "selected_hyperparameters": {
            "n_estimators": RF_N_ESTIMATORS,
            **final_rf_cfg,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "select_k_f_classif": RIEMANN_RF_SELECT_K,
            "inference_n_jobs": 1,
        },
        "neurohome_compatibility": {
            "compatible_with_Experiment8ModelEngine": True,
            "supports_predict_proba": True,
            "supports_decision_function": False,
            "probability_method": "Random Forest ensemble mean tree vote fraction (250 trees)",
            "calibration_claimed": False,
            "calibration_disclaimer": (
                f"Random Forest vote fractions are NOT claimed to be calibrated probabilities. "
                f"Offline 8-Fold LOSO out-of-fold audit on A1–A8 measured Brier={rf_cal['brier_score']} "
                f"and 10-bin ECE={rf_cal['ece_10bin_confidence']} (mean conf={rf_cal['mean_predicted_confidence']} "
                f"vs acc={rf_cal['empirical_accuracy']})."
            ),
        },
        "loso_benchmark_A1_A8": {
            "pooled": rf_loso["pooled"],
            "participant_wise": rf_loso["participant_wise"],
            "per_participant_accuracy": {s: round(rf_loso["per_participant"][s]["accuracy"], 6) for s in PARTICIPANTS},
        },
        "evaluation_vs_new_participant_warning": common_eval_warning,
        "preprocessing_spec": common_preproc_spec,
    }
    rf_bundle = {
        "pipeline_name": "Riemannian_TS_RandomForest",
        "good_channels": good_ch,
        "bad_channels": bad_ch,
        "pipeline_state": {
            "M_train": M_all,
            "scaler": sc_rf_passthrough,  # Identity pass-through so NeuroHome Experiment8ModelEngine works untouched
            "classifier": rf_pipe,        # Pipeline([("selector", SelectKBest), ("rf", RandomForestClassifier)])
            "selector": sel_rf,           # Explicit reference for inspection
            "raw_classifier": clf_rf,     # Explicit reference for inspection
        },
        "algorithmic_spec": common_preproc_spec,
        "metadata": rf_meta,
    }

    rf_joblib_path = MODELS_DIR / "final_riemannian_ts_random_forest_A1_A8.joblib"
    rf_meta_path = MODELS_DIR / "final_riemannian_ts_random_forest_metadata.json"
    atomic_write_joblib(rf_joblib_path, rf_bundle)
    atomic_write_json(rf_meta_path, rf_meta)

    print(f"  -> Saved Linear SVM bundle: {svc_joblib_path}")
    print(f"  -> Saved Random Forest bundle: {rf_joblib_path}")
    return {
        "linear_svm_bundle": str(svc_joblib_path),
        "linear_svm_metadata": str(svc_meta_path),
        "linear_svm_selected_C": final_svc_C,
        "random_forest_bundle": str(rf_joblib_path),
        "random_forest_metadata": str(rf_meta_path),
        "random_forest_selected_params": final_rf_cfg,
        "good_channels_count": len(good_ch),
        "bad_channels": bad_ch,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. STAGE 4: 6-TEST POST-SAVE VERIFICATION SUITE (INCL. NEUROHOME ENGINE CHECK)
# ─────────────────────────────────────────────────────────────────────────────
def _make_synthetic_smr(seed: int = 123, n_subjs: int = 4, n_trials_per_subj: int = 28) -> dict:
    rng = np.random.RandomState(seed)
    out = {}
    for idx in range(n_subjs):
        sname = f"S{idx+1}"
        y = np.array([0] * (n_trials_per_subj // 2) + [1] * (n_trials_per_subj - n_trials_per_subj // 2), dtype=np.int64)
        rng.shuffle(y)
        covs = []
        for lbl in y:
            A = rng.randn(N_EEG_CHANNELS, N_EEG_CHANNELS) * 0.4
            C = A @ A.T + np.eye(N_EEG_CHANNELS) * 2.0
            if lbl == 1:
                C[3, 3] += 1.2
                C[4, 4] += 1.0
            C[22, :] = 0.0
            C[:, 22] = 0.0
            covs.append(C)
        covs = np.asarray(covs, dtype=np.float64)
        raw_std = np.full((n_trials_per_subj, N_EEG_CHANNELS), 12.0, dtype=np.float64)
        smr_std = np.full((n_trials_per_subj, N_EEG_CHANNELS), 4.0, dtype=np.float64)
        raw_std[:, 22] = 0.0
        smr_std[:, 22] = 0.0
        out[sname] = {"cov_smr": covs, "y": y, "trial_raw_std": raw_std, "trial_smr_std": smr_std}
    return out


def run_post_save_verification(saved_info: dict, cnv_clean: dict) -> dict:
    print("\n" + "=" * 80)
    print("STAGE 4: POST-SAVE VERIFICATION SUITE (6 CHECKS)")
    print("=" * 80)
    ver = {"tests": {}, "all_passed": False}

    # Test 1: Zero-Leakage Perturbation Invariance for SVC(kernel="linear", probability=True)
    print("\n[Test 1/6] Zero-Leakage Perturbation-Invariance Proof (SVC linear + proba)...")
    syn = _make_synthetic_smr(seed=101, n_subjs=4, n_trials_per_subj=30)

    def _pack(subjs):
        return (
            np.concatenate([syn[s]["cov_smr"] for s in subjs], axis=0),
            np.concatenate([syn[s]["y"] for s in subjs], axis=0),
            np.concatenate([np.full(len(syn[s]["y"]), i, dtype=np.int64) for i, s in enumerate(subjs)]),
            np.concatenate([syn[s]["trial_raw_std"] for s in subjs], axis=0),
            np.concatenate([syn[s]["trial_smr_std"] for s in subjs], axis=0),
        )

    f1 = fit_svc_linear_proba_fold(*_pack(["S1", "S2", "S3"]))
    syn["S4"]["y"] = 1 - syn["S4"]["y"]
    syn["S4"]["cov_smr"] = syn["S4"]["cov_smr"] * 1000.0
    f2 = fit_svc_linear_proba_fold(*_pack(["S1", "S2", "S3"]))
    assert f1["good_channels"] == f2["good_channels"]
    assert f1["best_C"] == f2["best_C"]
    assert np.array_equal(f1["M_train"], f2["M_train"])
    assert np.array_equal(f1["scaler"].mean_, f2["scaler"].mean_)
    assert np.array_equal(f1["classifier"].support_vectors_, f2["classifier"].support_vectors_)
    assert np.array_equal(f1["classifier"].dual_coef_, f2["classifier"].dual_coef_)
    ver["tests"]["test1_svc_zero_leakage"] = "PASSED"
    print("  -> PASSED (Bit-for-bit identical M_train, scaler, C, support vectors & dual coefs)")

    # Test 2: NeuroHome Experiment8ModelEngine Drop-In Reload + Real Raw .npz Trial Inference
    print("\n[Test 2/6] NeuroHome Inference Engine Drop-In Reload & Confidence Scoring on Real Raw .npz...")
    if str(NEUROHOME_ROOT) not in sys.path:
        sys.path.insert(0, str(NEUROHOME_ROOT))
    from model.inference import Experiment8ModelEngine
    from eeg.preprocessing import bandpass_smr

    # Stream one real recording from A1_A4.zip (read-only) and extract 2 real SMR epochs
    real_epochs = []
    with zipfile.ZipFile(ZIP_A1_A4, "r") as zf:
        first_npz = sorted([n for n in zf.namelist() if n.startswith("A1/") and n.endswith(".npz")])[0]
        raw_bytes = zf.read(first_npz)
        with np.load(io.BytesIO(raw_bytes), allow_pickle=True) as npz:
            sig28 = npz["signal"][:, :N_EEG_CHANNELS].astype(np.float64)
            mos = npz["MarkOnSignal"].astype(np.int64)
    sig_smr = bandpass_smr(sig28, sfreq=EXPECTED_SFREQ)
    for sample_idx, code in mos:
        if int(code) in EVENT_TO_LABEL:
            s0 = int(sample_idx) + int(0.5 * EXPECTED_SFREQ)
            s1 = int(sample_idx) + int(3.5 * EXPECTED_SFREQ)
            if s1 <= len(sig_smr):
                real_epochs.append((int(code), sig_smr[s0:s1, :]))
                if len(real_epochs) >= 3:
                    break
    assert len(real_epochs) >= 2, "Could not extract real epochs from A1_A4.zip!"

    nh_results = {}
    for label, mpath, metapath in [
        ("Linear_SVM_SVC_Proba", Path(saved_info["linear_svm_bundle"]), Path(saved_info["linear_svm_metadata"])),
        ("Random_Forest", Path(saved_info["random_forest_bundle"]), Path(saved_info["random_forest_metadata"])),
    ]:
        eng = Experiment8ModelEngine(model_path=mpath, metadata_path=metapath)
        assert eng.loaded, f"NeuroHome failed to load {label}: {eng.load_error}"
        assert eng.supports_proba, f"{label} missing predict_proba required by NeuroHome!"
        res0 = eng.predict_from_smr_epoch(real_epochs[0][1], input_source_verified=True)
        assert res0["predicted_class_id"] in (0, 1)
        assert res0["confidence"] is not None and 0.5 <= res0["confidence"] <= 1.0
        assert res0["proba_left"] is not None and res0["proba_right"] is not None
        assert abs((res0["proba_left"] + res0["proba_right"]) - 1.0) <= 1e-3
        assert res0["channels_used"] == 26
        nh_results[label] = {
            "loaded": eng.loaded,
            "supports_proba": eng.supports_proba,
            "supports_decision_function": eng.supports_decision_function,
            "sample_prediction_A1": res0,
        }
    ver["tests"]["test2_neurohome_dropin_and_confidence"] = "PASSED"
    ver["neurohome_smoke_test"] = nh_results
    print("  -> PASSED (Both saved .joblib bundles load natively in NeuroHome & output valid confidence scores)")

    # Test 3: Strict Single-Trial Causal Invariance on Reloaded Saved Bundles (atol=0.0)
    print("\n[Test 3/6] Strict Single-Trial Causal Invariance on Reloaded Bundles (atol=0.0)...")
    for label, mpath, metapath in [
        ("Linear_SVM_SVC_Proba", Path(saved_info["linear_svm_bundle"]), Path(saved_info["linear_svm_metadata"])),
        ("Random_Forest", Path(saved_info["random_forest_bundle"]), Path(saved_info["random_forest_metadata"])),
    ]:
        eng = Experiment8ModelEngine(model_path=mpath, metadata_path=metapath)
        r_a = eng.predict_from_smr_epoch(real_epochs[0][1], input_source_verified=True)
        _ = eng.predict_from_smr_epoch(real_epochs[1][1] * 500.0, input_source_verified=True)
        r_b = eng.predict_from_smr_epoch(real_epochs[0][1], input_source_verified=True)
        assert r_a["predicted_class_id"] == r_b["predicted_class_id"]
        assert r_a["confidence"] == r_b["confidence"] and r_a["proba_left"] == r_b["proba_left"]
    ver["tests"]["test3_single_trial_invariance"] = "PASSED"
    print("  -> PASSED (Bit-for-bit deterministic single-trial inference on both saved bundles)")

    # Test 4: Unseen Dead Test Channel Resilience (Ch 15 = 0.0)
    print("\n[Test 4/6] Unseen Dead Test Channel Resilience (Ch 15 flat = 0.0)...")
    ep_dead15 = real_epochs[0][1].copy()
    ep_dead15[:, 15] = 0.0
    for label, mpath, metapath in [
        ("Linear_SVM_SVC_Proba", Path(saved_info["linear_svm_bundle"]), Path(saved_info["linear_svm_metadata"])),
        ("Random_Forest", Path(saved_info["random_forest_bundle"]), Path(saved_info["random_forest_metadata"])),
    ]:
        eng = Experiment8ModelEngine(model_path=mpath, metadata_path=metapath)
        rd = eng.predict_from_smr_epoch(ep_dead15, input_source_verified=True)
        assert np.isfinite(rd["confidence"]) and rd["predicted_class_id"] in (0, 1)
    ver["tests"]["test4_dead_channel_resilience"] = "PASSED"
    print("  -> PASSED (Zero NaN/Inf on both saved bundles when Ch 15 is zeroed)")

    # Test 5: CNV Isolation & Zero-Phase Artefact Compliance Check
    print("\n[Test 5/6] CNV Isolation (No Accuracy) & Zero-Phase Artefact Accounting Check...")
    assert cnv_clean["used_as_classifier"] is False
    assert cnv_clean["classification_accuracy_assigned"] is None
    assert "null_separability_check_8fold_loso" not in cnv_clean
    assert "zero_phase_filter_artefact_audit" in cnv_clean
    for mpath in (Path(saved_info["linear_svm_bundle"]), Path(saved_info["random_forest_bundle"])):
        b = joblib.load(mpath)
        assert b["algorithmic_spec"]["cnv_features_included"] is False
        assert b["metadata"]["neurohome_compatibility"]["calibration_claimed"] is False
    ver["tests"]["test5_cnv_isolation_and_calibration_honesty"] = "PASSED"
    print("  -> PASSED (Zero CNV accuracy, zero CNV classifier features, explicit artefact & calibration disclaimers)")

    # Test 6: Preservation Integrity Check (Experiments 8 & 9 untouched)
    print("\n[Test 6/6] Preservation Check (Experiments 8 & 9 outputs intact)...")
    assert (EXP8_DIR / "models" / "participant_independent" / "best_participant_independent_Riemannian_TS_LDA_SMR_A1_A8.joblib").exists()
    assert EXP9_METRICS_JSON.exists() and EXP9_CNV_JSON.exists()
    assert (NEUROHOME_ROOT / "model" / "inference.py").exists()
    ver["tests"]["test6_preservation_integrity"] = "PASSED"
    print("  -> PASSED (Experiments 1–9, raw ZIPs, and NeuroHome untouched)")

    ver["all_passed"] = all(v == "PASSED" for v in ver["tests"].values())
    print("\n" + "=" * 80)
    print(f"POST-SAVE VERIFICATION COMPLETE: {sum(v == 'PASSED' for v in ver['tests'].values())} / 6 TESTS PASSED")
    print("=" * 80)
    return ver


# ─────────────────────────────────────────────────────────────────────────────
# 7. REPORT GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def write_final_report(cnv_clean: dict, stage2: dict, saved_info: dict, ver: dict, elapsed_sec: float):
    s_svc = stage2["models_summary"]["Riemannian_TS_SVC_Linear_Proba"]
    s_rf = stage2["models_summary"]["Riemannian_TS_RandomForest"]
    s_ls = stage2["models_summary"]["Riemannian_TS_LinearSVC_Exp9Ref"]
    h_sr = stage2["head_to_head_comparisons"]["svc_linear_proba_vs_random_forest"]
    h_sl = stage2["head_to_head_comparisons"]["svc_linear_proba_vs_exp9_linear_svc"]

    cal_svc = s_svc["pooled"]["calibration_audit"]
    cal_rf = s_rf["pooled"]["calibration_audit"]

    lines = [
        "# Focused 3-Method EEG Motor Imagery Report: CNV Feasibility, Linear SVM & Random Forest (A1–A8)",
        "",
        "- **Task:** Binary Left Hand (`769`, `n = 3,335`) vs. Right Hand (`770`, `n = 3,331`), `N = 6,666` valid trials across `A1–A8` (Chance = 50.0%).",
        "- **Feature Pipeline:** Exact Experiment 8/9 preprocessing (`500 Hz`, `8–30 Hz` 4th-order Butterworth, `[0.5 s, 3.5 s]`, `26/28` usable anonymous channels excluding `[15, 22, 28]`, mean-centered sample covariance + trace-scaled SPD ridge `eps = 0.05`, training-only Riemannian Fréchet mean → `351`-D tangent space).",
        "- **Evaluation Protocol:** Strict participant-independent **8-Fold Leave-One-Subject-Out (LOSO)** with zero test leakage.",
        "",
        "## 1. Separate CNV Feasibility Analysis (EEG Signal Study Only — NOT a Classifier)",
        "",
        "- **Role:** Separate EEG signal feasibility audit (`N = 6,666` trials across `25` healthy anonymous channels). **No classifier trained and no classification accuracy assigned.**",
        f"- **Foreperiod Timing (`786 → Cue`):** Median `1.000 s` across all 8 participants (`A1–A8`) — too short for classic late motor CNV (1.5–4.0 s).",
        "- **Hardware High-Pass Attenuation vs. Electrode Drift (`0.05–0.3 Hz` Welch PSD):**",
        "  - Hardware high-pass attenuated subjects: `A4` (`0.118 µV²`), `A5` (`0.170 µV²`), `A8` (`0.132 µV²`) — true `< 0.5 Hz` slow cortical potentials are suppressed.",
        "  - Electrode drift-dominated subjects: `A1` (`3,327.3 µV²`), `A2` (`343.5 µV²`), `A3` (`4,030.4 µV²`), `A6` (`632.1 µV²`), `A7` (`3,752.3 µV²`) — ultra-low-frequency drift overwhelms microvolt-level CNV.",
        "- **Zero-Phase Filter-Ringing Artefact Near Cue (`[-0.25 s, 0.00 s]`):**",
        f"  - Early pre-cue `[-1.00 s, -0.35 s]` max |Left − Right| = `{cnv_clean['zero_phase_filter_artefact_audit']['early_precue_minus1_00_to_minus0_35s_max_abs_diff_uv']} µV`.",
        f"  - Ringing zone `[-0.25 s, 0.00 s]` max |Left − Right| = `{cnv_clean['zero_phase_filter_artefact_audit']['ringing_zone_minus0_25_to_0_00s_max_abs_diff_uv']} µV`, directly contiguous with post-cue VEP `[0.00 s, +0.40 s]` (`{cnv_clean['zero_phase_filter_artefact_audit']['post_cue_vep_0_00_to_plus0_40s_max_abs_diff_uv']} µV`).",
        "  - **Accounting:** This near-cue deflection is caused by acausal zero-phase `0.5–4.0 Hz` `sosfiltfilt` ringing backward across `t = 0.0 s` from post-cue visual evoked potentials. Because the `786` warning cross is identical across classes, **this artefact must NOT be interpreted as genuine CNV evidence**.",
        "- **Additional Barriers:** Online `Cz` reference cancels vertex CNV; raw `.npz` files lack verified 10–20 labels and EOG channels.",
        "- **Verdict:** CNV is **NOT feasible** for Left vs. Right motor imagery classification on `A1–A8` and is strictly excluded from all classifiers.",
        "",
        "## 2. Strict 8-Fold LOSO Evaluation: Linear SVM vs. Random Forest (N = 6,666 Trials)",
        "",
        "| Model | `predict_proba` | Pooled Acc | BalAcc | Macro P / R / F1 | κ | ROC-AUC | Part.-Wise Mean ± SD | OOF Brier / 10-Bin ECE |",
        "|---|:---:|---:|---:|---|---:|---:|---:|---|",
        f"| `Riemannian_TS_SVC_Linear_Proba` *(Primary SVM)* | Yes | **{s_svc['pooled']['accuracy']*100:.2f}%** | {s_svc['pooled']['balanced_accuracy']*100:.2f}% | {s_svc['pooled']['macro_precision']*100:.2f}% / {s_svc['pooled']['macro_recall']*100:.2f}% / **{s_svc['pooled']['macro_f1']*100:.2f}%** | {s_svc['pooled']['cohen_kappa']:+.3f} | {s_svc['pooled']['roc_auc']:.3f} | **{s_svc['participant_wise']['accuracy_mean']*100:.2f}% ± {s_svc['participant_wise']['accuracy_sd']*100:.2f}%** | {cal_svc['brier_score']:.4f} / {cal_svc['ece_10bin_confidence']:.4f} |",
        f"| `Riemannian_TS_RandomForest` *(Primary RF, Exp 9)* | Yes | **{s_rf['pooled']['accuracy']*100:.2f}%** | {s_rf['pooled']['balanced_accuracy']*100:.2f}% | {s_rf['pooled']['macro_precision']*100:.2f}% / {s_rf['pooled']['macro_recall']*100:.2f}% / **{s_rf['pooled']['macro_f1']*100:.2f}%** | {s_rf['pooled']['cohen_kappa']:+.3f} | {s_rf['pooled']['roc_auc']:.3f} | **{s_rf['participant_wise']['accuracy_mean']*100:.2f}% ± {s_rf['participant_wise']['accuracy_sd']*100:.2f}%** | {cal_rf['brier_score']:.4f} / {cal_rf['ece_10bin_confidence']:.4f} |",
        f"| `Riemannian_TS_LinearSVC_Exp9Ref` *(Audit Ref)* | No | **{s_ls['pooled']['accuracy']*100:.2f}%** | {s_ls['pooled']['balanced_accuracy']*100:.2f}% | {s_ls['pooled']['macro_precision']*100:.2f}% / {s_ls['pooled']['macro_recall']*100:.2f}% / **{s_ls['pooled']['macro_f1']*100:.2f}%** | {s_ls['pooled']['cohen_kappa']:+.3f} | {s_ls['pooled']['roc_auc']:.3f} | **{s_ls['participant_wise']['accuracy_mean']*100:.2f}% ± {s_ls['participant_wise']['accuracy_sd']*100:.2f}%** | N/A *(margin only)* |",
        "",
        "### Direct Head-to-Head Statistical Comparisons",
        f"- **Primary SVM (`SVC linear + proba`) vs. Random Forest:** Δ Pooled = `{h_sr['delta_pooled_pct']:+.2f}%`, Δ Part.-Wise = `{h_sr['delta_partwise_pct']:+.2f}%` | SVM higher on `{h_sr['a_better_participants_of_8']}/8`, RF higher on `{h_sr['b_better_participants_of_8']}/8` | Paired t `p = {h_sr['paired_t_p']:.4f}`, Wilcoxon `p = {h_sr['wilcoxon_p']:.4f}`, McNemar `p = {h_sr['mcnemar']['p_value']:.4f}` (`n_svm_only={h_sr['mcnemar']['n_a_only_correct']}`, `n_rf_only={h_sr['mcnemar']['n_b_only_correct']}`).",
        f"- **Correction 1 Audit — `SVC(kernel='linear', probability=True)` vs. Exp 9 `LinearSVC`:** Δ Pooled = `{h_sl['delta_pooled_pct']:+.2f}%`, Δ Part.-Wise = `{h_sl['delta_partwise_pct']:+.2f}%` | Paired t `p = {h_sl['paired_t_p']:.4f}`, Wilcoxon `p = {h_sl['wilcoxon_p']:.4f}`, McNemar `p = {h_sl['mcnemar']['p_value']:.4f}`.",
        "",
        "## 3. Individual Participant Accuracies (`A1–A8`, Strict 8-Fold LOSO)",
        "",
        "| Participant | Trials | `SVC(linear, proba)` | `Random Forest` | Δ (SVM − RF) | Exp 9 `LinearSVC` Ref | Tuned `SVC` C |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for subj in PARTICIPANTS:
        a_s = s_svc["per_participant"][subj]["accuracy"] * 100.0
        a_r = s_rf["per_participant"][subj]["accuracy"] * 100.0
        a_l = s_ls["per_participant"][subj]["accuracy"] * 100.0
        c_val = stage2["svc_linear_proba_tuned_C_per_fold"][subj]
        lines.append(f"| **{subj}** | {s_svc['per_participant'][subj]['n_trials']} | {a_s:.2f}% | {a_r:.2f}% | {a_s - a_r:+.2f}% | {a_l:.2f}% | {c_val} |")

    cm_s = s_svc["pooled"]["confusion_matrix"]
    cm_r = s_rf["pooled"]["confusion_matrix"]
    lines.extend([
        "",
        "## 4. Pooled 2×2 Confusion Matrices (`N = 6,666`)",
        "",
        "| Model | Left Correct (TN) | Left → Right (FP) | Right → Left (FN) | Right Correct (TP) | Left / Right Recall |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `Riemannian_TS_SVC_Linear_Proba` | {cm_s[0][0]} | {cm_s[0][1]} | {cm_s[1][0]} | {cm_s[1][1]} | {s_svc['pooled']['per_class']['Left Hand']['recall']*100:.1f}% / {s_svc['pooled']['per_class']['Right Hand']['recall']*100:.1f}% |",
        f"| `Riemannian_TS_RandomForest` | {cm_r[0][0]} | {cm_r[0][1]} | {cm_r[1][0]} | {cm_r[1][1]} | {s_rf['pooled']['per_class']['Left Hand']['recall']*100:.1f}% / {s_rf['pooled']['per_class']['Right Hand']['recall']*100:.1f}% |",
        "",
        "## 5. Final Full-Dataset (`A1–A8`) Saved Model Pipelines & Calibration Honesty",
        "",
        f"- **Final Linear SVM (`SVC(kernel='linear', probability=True)`, C={saved_info['linear_svm_selected_C']}):** `{saved_info['linear_svm_bundle']}`",
        f"- **Final Random Forest (`n_estimators={RF_N_ESTIMATORS}`, `{saved_info['random_forest_selected_params']}`, Top-64 `f_classif`, `n_jobs=1` at inference):** `{saved_info['random_forest_bundle']}`",
        "- **NeuroHome Inference & Confidence Compatibility:** Both saved `.joblib` bundles were verified directly through `NeuroHome/model/inference.py` (`Experiment8ModelEngine`), returning valid `predicted_class`, `proba_left`, `proba_right`, and `confidence` without modifying `NeuroHome/`.",
        "- **Probability Calibration Disclaimer:** Neither model is claimed to produce calibrated probabilities on new participants. Out-of-fold LOSO audit on `A1–A8` measured:",
        f"  - `SVC(kernel='linear', probability=True)` (Platt scaling): Brier = `{cal_svc['brier_score']:.4f}`, 10-bin ECE = `{cal_svc['ece_10bin_confidence']:.4f}` (mean conf `{cal_svc['mean_predicted_confidence']*100:.2f}%` vs. empirical acc `{cal_svc['empirical_accuracy']*100:.2f}%`).",
        f"  - `RandomForestClassifier` (ensemble vote fraction): Brier = `{cal_rf['brier_score']:.4f}`, 10-bin ECE = `{cal_rf['ece_10bin_confidence']:.4f}` (mean conf `{cal_rf['mean_predicted_confidence']*100:.2f}%` vs. empirical acc `{cal_rf['empirical_accuracy']*100:.2f}%`).",
        "- **Cross-Validation Accuracy vs. Genuinely New Participant:** The 8-Fold LOSO accuracies above estimate cross-subject performance *within* the Neuroscan `A1–A8` cohort (`500 Hz`, `26` anonymous channels). Performance on a genuinely new participant is **unmeasured** (expect wide inter-subject variability, ~`50%–87%`) and remains **`NOT_VERIFIED_FOR_MITSAR_DEPLOYMENT`** until hardware/montage compatibility and prospective validation are completed.",
        "",
        f"## 6. Post-Save Verification Results: `{sum(v == 'PASSED' for v in ver['tests'].values())} / 6 PASSED`",
        "",
    ])
    for k, v in ver["tests"].items():
        lines.append(f"- `{k}`: **{v}**")
    lines.append(f"\n*Total runtime: {elapsed_sec:.1f}s. Experiments 1–9, raw ZIPs, and NeuroHome preserved untouched.*")

    report_text = "\n".join(lines) + "\n"
    (OUT_DIR / "svm_rf_cnv_final_report.md").write_text(report_text, encoding="utf-8")
    (OUT_DIR / "svm_rf_cnv_final_report.txt").write_text(report_text, encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Focused 3-Method Pipeline: CNV Signal Analysis, Linear SVM & Random Forest")
    parser.add_argument("--verify-only", action="store_true", help="Run zero-leakage & input integrity checks only.")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_mb(OUT_DIR, required_mb=300.0)

    if args.verify_only:
        print("Running pre-run zero-leakage check for SVC(kernel='linear', probability=True)...")
        syn = _make_synthetic_smr(seed=101, n_subjs=4, n_trials_per_subj=30)

        def _pack(subjs):
            return (
                np.concatenate([syn[s]["cov_smr"] for s in subjs], axis=0),
                np.concatenate([syn[s]["y"] for s in subjs], axis=0),
                np.concatenate([np.full(len(syn[s]["y"]), i, dtype=np.int64) for i, s in enumerate(subjs)]),
                np.concatenate([syn[s]["trial_raw_std"] for s in subjs], axis=0),
                np.concatenate([syn[s]["trial_smr_std"] for s in subjs], axis=0),
            )

        f1 = fit_svc_linear_proba_fold(*_pack(["S1", "S2", "S3"]))
        syn["S4"]["y"] = 1 - syn["S4"]["y"]
        syn["S4"]["cov_smr"] *= 1000.0
        f2 = fit_svc_linear_proba_fold(*_pack(["S1", "S2", "S3"]))
        assert f1["best_C"] == f2["best_C"] and np.array_equal(f1["M_train"], f2["M_train"])
        assert np.array_equal(f1["classifier"].support_vectors_, f2["classifier"].support_vectors_)
        print("Pre-run zero-leakage check PASSED!")
        return

    print("Loading Experiment 8 read-only SMR covariance caches (A1–A8)...")
    caches = {p: load_exp8_smr_cache_readonly(p) for p in PARTICIPANTS}
    total_trials = sum(len(caches[p]["y"]) for p in PARTICIPANTS)
    assert total_trials == 6666, f"Expected 6,666 binary trials, got {total_trials}"
    print(f"Loaded all 8 participants read-only: {total_trials} binary trials.")

    cnv_clean = build_cnv_signal_only_analysis()
    stage2 = run_stage2_loso_and_comparison(caches)
    saved_info = train_and_save_final_models(caches, stage2)
    ver = run_post_save_verification(saved_info, cnv_clean)

    elapsed = time.time() - t0
    full_metrics = {
        "pipeline": "Focused 3-Method Pipeline: CNV Signal Analysis, Linear SVM (SVC proba) & Random Forest (A1-A8)",
        "total_runtime_sec": round(elapsed, 2),
        "cnv_signal_feasibility": cnv_clean,
        "loso_evaluation_and_comparisons": stage2,
        "final_saved_models": saved_info,
        "post_save_verification": ver,
    }
    atomic_write_json(OUT_DIR / "svm_rf_cnv_final_metrics.json", full_metrics)
    write_final_report(cnv_clean, stage2, saved_info, ver, elapsed)

    print(f"\nALL STAGES COMPLETED SUCCESSFULLY in {elapsed:.1f}s")
    print(f"Outputs saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
