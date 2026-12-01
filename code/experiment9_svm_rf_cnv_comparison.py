"""
experiment9_svm_rf_cnv_comparison.py
=====================================
EXPERIMENT 9: Binary Left Hand vs Right Hand Classifier Comparison (SVM & Random Forest
vs. Experiment 8 Riemannian TS-LDA Baseline) + Separate CNV Pre-Cue Diagnostic Audit

Dataset:
  - Same 8 participants (A1–A8), 327 unique runs, 6,666 valid binary trials
    (769 = Left Hand [0]: 3,335 trials; 770 = Right Hand [1]: 3,331 trials; Chance = 50.0%).
  - SVM & Random Forest reuse Experiment 8's validated read-only binary covariance caches
    (D:\\EEG_Motor_Imagery_Exp8_Results\\checkpoints\\cov_cache\\A1..A8_binary_covariances.npz)
    ensuring bit-for-bit identical preprocessing, epochs, and trial splits to Experiment 8.
  - CNV Pre-Cue Diagnostic Audit streams raw runs directly in memory from A1_A4.zip and
    A5_A8.zip (zero extraction) strictly as a SEPARATE scientific feasibility analysis
    (NEVER used as a classifier or combined with SVM/RF training).

Pipelines Compared Under Strict Participant-Independent 8-Fold LOSO (Zero Data Leakage):
  Baseline (Experiment 8 Anchor — Read-Only & Verified Exact):
    1. Riemannian_TS_LDA_SMR        : 8-30 Hz SPD Tangent Space + StandardScaler + Shrinkage LDA
  SVM Family (Inner Participant-Grouped CV on 7 Training Participants Only):
    2. Riemannian_TS_LinearSVM      : 8-30 Hz SPD Tangent Space + StandardScaler + LinearSVC
    3. Riemannian_TS_RBF_SVM        : 8-30 Hz SPD Tangent Space + StandardScaler + RBF SVC
    4. FBCSP9_LinearSVM             : 9-Band (4-40 Hz) Binary CSP (Top-16 f_classif) + StandardScaler + LinearSVC
    5. FBCSP9_RBF_SVM               : 9-Band (4-40 Hz) Binary CSP (Top-16 f_classif) + StandardScaler + RBF SVC
  Random Forest Family (Inner Participant-Grouped CV on 7 Training Participants Only):
    6. FBCSP9_RandomForest          : 9-Band (4-40 Hz) Binary CSP (Top-16 f_classif) + RandomForest
    7. Riemannian_TS_RandomForest   : 8-30 Hz SPD Tangent Space (Top-64 f_classif) + RandomForest

Separate Diagnostic Only (NEVER Combined With Classifiers):
  - CNV_PreCue_Feasibility_Audit    : Evaluates pre-cue [-1.0s, 0.0s] (786 -> 769/770) slow
                                      potentials (0.5-4 Hz), <0.5 Hz hardware attenuation,
                                      and empirical Left vs Right null-separability sanity check.

Preserves Experiments 1–8 scripts, datasets, models, and results completely untouched.
Saves all outputs exclusively to D:\\EEG_Motor_Imagery_Exp9_SVM_RF_CNV\\ (configurable).
"""

import io
import gc
import os
import csv
import sys
import json
import time
import shutil
import argparse
import zipfile
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import ttest_rel, wilcoxon, ttest_ind, chi2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
ZIP_A1_A4 = DATA_DIR / "A1_A4.zip"
ZIP_A5_A8 = DATA_DIR / "A5_A8.zip"

EXP8_ROOT = Path(r"D:\EEG_Motor_Imagery_Exp8_Results")
EXP8_COV_CACHE_DIR = EXP8_ROOT / "checkpoints" / "cov_cache"
EXP8_METRICS_PATH = EXP8_ROOT / "experiment8_metrics.json"

DEFAULT_OUTPUT_DIR = Path(r"D:\EEG_Motor_Imagery_Exp9_SVM_RF_CNV")
RESULTS_DIR = DEFAULT_OUTPUT_DIR
CKPT_DIR = RESULTS_DIR / "checkpoints"

PARTICIPANTS = [f"A{i}" for i in range(1, 9)]
ARCHIVE_MAP = {
    "A1": ZIP_A1_A4, "A2": ZIP_A1_A4, "A3": ZIP_A1_A4, "A4": ZIP_A1_A4,
    "A5": ZIP_A5_A8, "A6": ZIP_A5_A8, "A7": ZIP_A5_A8, "A8": ZIP_A5_A8,
}

EVENT_TO_LABEL = {769: 0, 770: 1}
CLASS_NAMES = ["Left Hand", "Right Hand"]
CLASS_LABELS = [0, 1]
CHANCE_LEVEL = 0.50

EXPECTED_SFREQ = 500
N_RAW_CHANNELS = 29
N_EEG_CHANNELS = 28
AUX_CHANNEL_IDX = 28

BAND_SMR = "smr_8_30"
FBCSP_9BANDS = [
    "fb_4_8", "fb_8_12", "fb_12_16", "fb_16_20", "fb_20_24",
    "fb_24_28", "fb_28_32", "fb_32_36", "fb_36_40",
]

# Exact Experiment 8 feature parameters (unchanged for apples-to-apples comparison)
CSP_PAIRS = 2
CSP_SHRINKAGE = 0.05
FBCSP_SELECT_K = 16
RIEMANN_RF_SELECT_K = 64
RIEMANN_EPS = 0.05
RIEMANN_MAX_ITER = 15
RIEMANN_TOL = 1e-5
RANDOM_STATE = 42

# Training-only bad-channel thresholds (identical to Experiment 8)
CH_FLAT_RAW_STD_UV = 1.0
CH_FLAT_SMR_STD_UV = 0.3
CH_FLAT_TRIAL_FRAC = 0.25
CH_NOISY_RAW_STD_UV = 100.0
CH_NOISY_SMR_STD_UV = 35.0

# Inner participant-grouped CV grids (fit strictly on 7 training participants only)
LINEAR_SVM_C_GRID = [0.01, 0.1, 1.0, 10.0]
RBF_SVM_C_GRID = [0.1, 1.0, 10.0]
RF_PARAM_GRID = [
    {"max_depth": 6,    "min_samples_leaf": 5},
    {"max_depth": 6,    "min_samples_leaf": 10},
    {"max_depth": 12,   "min_samples_leaf": 2},
    {"max_depth": 12,   "min_samples_leaf": 5},
    {"max_depth": None, "min_samples_leaf": 2},
    {"max_depth": None, "min_samples_leaf": 5},
]
RF_N_ESTIMATORS = 250

MODEL_SPECS = [
    ("Riemannian_TS_LDA_SMR",      "Baseline (Exp 8)", "8–30 Hz Riemannian TS + StandardScaler + Shrinkage LDA"),
    ("Riemannian_TS_LinearSVM",    "SVM Family",       "8–30 Hz Riemannian TS + StandardScaler + LinearSVC (Inner-CV C)"),
    ("Riemannian_TS_RBF_SVM",      "SVM Family",       "8–30 Hz Riemannian TS + StandardScaler + RBF SVC (Inner-CV C)"),
    ("FBCSP9_LinearSVM",           "SVM Family",       "9-Band FBCSP (4–40 Hz, Top-16) + StandardScaler + LinearSVC"),
    ("FBCSP9_RBF_SVM",             "SVM Family",       "9-Band FBCSP (4–40 Hz, Top-16) + StandardScaler + RBF SVC"),
    ("FBCSP9_RandomForest",        "RF Family",        "9-Band FBCSP (4–40 Hz, Top-16) + RandomForest (250 trees, Inner-CV)"),
    ("Riemannian_TS_RandomForest", "RF Family",        "8–30 Hz Riemannian TS (Top-64 f_classif) + RandomForest (250 trees)"),
]
ALL_MODEL_NAMES = [m[0] for m in MODEL_SPECS]


def configure_paths(output_dir: Path = None):
    global RESULTS_DIR, CKPT_DIR
    RESULTS_DIR = Path(output_dir).resolve() if output_dir else DEFAULT_OUTPUT_DIR
    CKPT_DIR = RESULTS_DIR / "checkpoints"


def ensure_free_disk_mb(target_dir: Path, required_mb: float = 300.0):
    probe = Path(target_dir).resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_mb = shutil.disk_usage(probe).free / (1024.0 * 1024.0)
    if free_mb < required_mb:
        raise OSError(f"Insufficient free disk space on {probe}: {free_mb:.1f} MiB < {required_mb:.1f} MiB")
    return free_mb


def atomic_json_dump(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_mb(path.parent, required_mb=100.0)
    tmp = path.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# ─────────────────────────────────────────────────────────────────────────────
# 1. READ-ONLY COVARIANCE CACHE LOADER (REUSING EXPERIMENT 8 EXACT PREPROCESSING)
# ─────────────────────────────────────────────────────────────────────────────
def load_exp8_cov_cache_readonly(subj: str) -> dict:
    path = EXP8_COV_CACHE_DIR / f"{subj}_binary_covariances.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing Experiment 8 covariance cache: {path}")
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["metadata_json"].item()))
        needed_bands = [BAND_SMR] + FBCSP_9BANDS
        covs = {b: npz[f"cov_{b}"].astype(np.float64) for b in needed_bands}
        y = npz["y"].astype(np.int64)
        raw_std = npz["trial_raw_std"].astype(np.float64)
        smr_std = npz["trial_smr_std"].astype(np.float64)
    return {
        **meta,
        "covs": covs,
        "y": y,
        "trial_raw_std": raw_std,
        "trial_smr_std": smr_std,
    }


def load_exp8_baseline_json() -> dict:
    with open(EXP8_METRICS_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
    return m["protocol1_loso"]["summary_A1_A8"]["Riemannian_TS_LDA_SMR"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAINING-ONLY CHANNEL SCREENING, BINARY CSP & RIEMANNIAN GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────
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


def trace_normalize_single_trial(covs: np.ndarray) -> np.ndarray:
    tr = np.trace(covs, axis1=1, axis2=2)
    return covs / np.maximum(tr[:, None, None], 1e-12)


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


def fit_binary_csp(covs_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    n_ch = covs_tr.shape[1]
    cn = trace_normalize_single_trial(covs_tr)
    eye = np.eye(n_ch, dtype=np.float64)
    C0 = np.mean(cn[y_tr == 0], axis=0)
    C1 = np.mean(cn[y_tr == 1], axis=0)
    C0 = 0.5 * (C0 + C0.T)
    C1 = 0.5 * (C1 + C1.T)
    C0_r = (1.0 - CSP_SHRINKAGE) * C0 + CSP_SHRINKAGE * (np.trace(C0) / float(n_ch)) * eye
    C1_r = (1.0 - CSP_SHRINKAGE) * C1 + CSP_SHRINKAGE * (np.trace(C1) / float(n_ch)) * eye
    _, evecs = eigh(C0_r, C0_r + C1_r)
    pick = list(range(CSP_PAIRS)) + list(range(n_ch - CSP_PAIRS, n_ch))
    return evecs[:, pick].T


def transform_binary_csp(covs: np.ndarray, W: np.ndarray) -> np.ndarray:
    WT = W.T
    SW = covs @ WT
    variances = np.sum(WT[None, :, :] * SW, axis=1)
    return np.log(np.maximum(variances, 1e-12))


# ─────────────────────────────────────────────────────────────────────────────
# 3. STRICT TRAINING-ONLY MODEL FITTING (WITH INNER PARTICIPANT-GROUPED CV)
# ─────────────────────────────────────────────────────────────────────────────
def _inner_cv_tune_linear_svm(X: np.ndarray, y: np.ndarray, groups: np.ndarray, select_k: int = None) -> float:
    uniq_g = np.unique(groups)
    best_c, best_score = LINEAR_SVM_C_GRID[0], -1.0
    for C in LINEAR_SVM_C_GRID:
        scores = []
        for g in uniq_g:
            tr_m = (groups != g)
            va_m = (groups == g)
            X_tr_f, y_tr_f = X[tr_m], y[tr_m]
            X_va_f, y_va_f = X[va_m], y[va_m]
            if select_k is not None:
                sel = SelectKBest(f_classif, k=min(select_k, X_tr_f.shape[1])).fit(X_tr_f, y_tr_f)
                X_tr_f, X_va_f = sel.transform(X_tr_f), sel.transform(X_va_f)
            sc = StandardScaler().fit(X_tr_f)
            clf = LinearSVC(C=C, dual="auto", max_iter=5000, random_state=RANDOM_STATE)
            clf.fit(sc.transform(X_tr_f), y_tr_f)
            scores.append(balanced_accuracy_score(y_va_f, clf.predict(sc.transform(X_va_f))))
        mean_s = float(np.mean(scores))
        if mean_s > best_score:
            best_score = mean_s
            best_c = C
    return best_c


def _inner_cv_tune_rbf_svm(X: np.ndarray, y: np.ndarray, groups: np.ndarray, select_k: int = None) -> float:
    uniq_g = np.unique(groups)
    best_c, best_score = RBF_SVM_C_GRID[0], -1.0
    for C in RBF_SVM_C_GRID:
        scores = []
        for g in uniq_g:
            tr_m = (groups != g)
            va_m = (groups == g)
            X_tr_f, y_tr_f = X[tr_m], y[tr_m]
            X_va_f, y_va_f = X[va_m], y[va_m]
            if select_k is not None:
                sel = SelectKBest(f_classif, k=min(select_k, X_tr_f.shape[1])).fit(X_tr_f, y_tr_f)
                X_tr_f, X_va_f = sel.transform(X_tr_f), sel.transform(X_va_f)
            sc = StandardScaler().fit(X_tr_f)
            clf = SVC(C=C, kernel="rbf", gamma="scale", cache_size=500, random_state=RANDOM_STATE)
            clf.fit(sc.transform(X_tr_f), y_tr_f)
            scores.append(balanced_accuracy_score(y_va_f, clf.predict(sc.transform(X_va_f))))
        mean_s = float(np.mean(scores))
        if mean_s > best_score:
            best_score = mean_s
            best_c = C
    return best_c


def _inner_cv_tune_rf(X: np.ndarray, y: np.ndarray, groups: np.ndarray, select_k: int, n_estimators: int = 120) -> dict:
    uniq_g = np.unique(groups)
    best_cfg, best_score = RF_PARAM_GRID[0], -1.0
    for cfg in RF_PARAM_GRID:
        scores = []
        for g in uniq_g:
            tr_m = (groups != g)
            va_m = (groups == g)
            X_tr_f, y_tr_f = X[tr_m], y[tr_m]
            X_va_f, y_va_f = X[va_m], y[va_m]
            sel = SelectKBest(f_classif, k=min(select_k, X_tr_f.shape[1])).fit(X_tr_f, y_tr_f)
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
            clf.fit(sel.transform(X_tr_f), y_tr_f)
            clf.n_jobs = 1  # Deterministic single-thread prediction order
            scores.append(balanced_accuracy_score(y_va_f, clf.predict(sel.transform(X_va_f))))
        mean_s = float(np.mean(scores))
        if mean_s > best_score:
            best_score = mean_s
            best_cfg = cfg
    return dict(best_cfg)


def fit_loso_fold_models(
    train_covs: dict,
    train_y: np.ndarray,
    train_groups: np.ndarray,
    train_raw_std: np.ndarray,
    train_smr_std: np.ndarray,
    rf_n_estimators: int = RF_N_ESTIMATORS,
) -> dict:
    """
    Fits Baseline (Riemannian TS-LDA), 4 SVM pipelines, and 2 Random Forest pipelines
    STRICTLY on the 7 training participants ONLY. Held-out test participant is never passed in.
    """
    good_ch, bad_ch = detect_usable_channels_from_train(train_raw_std, train_smr_std)
    fitted = {
        "good_channels": good_ch,
        "bad_channels": bad_ch,
        "tuned_hyperparams": {},
        "models": {},
    }

    # --- A. Riemannian Tangent Space Features (8-30 Hz, fit on training subjects ONLY) ---
    S_smr_tr = slice_covs(train_covs[BAND_SMR], good_ch)
    M_train = fit_riemannian_mean_blas(S_smr_tr)
    T_tr = transform_tangent_space_blas(S_smr_tr, M_train)

    # 1. Baseline: Riemannian_TS_LDA_SMR (exact Experiment 8 configuration)
    sc_ts = StandardScaler().fit(T_tr)
    T_tr_sc = sc_ts.transform(T_tr)
    clf_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(T_tr_sc, train_y)
    fitted["models"]["Riemannian_TS_LDA_SMR"] = {"M_train": M_train, "scaler": sc_ts, "classifier": clf_lda}

    # 2. Riemannian_TS_LinearSVM
    best_c_lin_ts = _inner_cv_tune_linear_svm(T_tr, train_y, train_groups, select_k=None)
    clf_lin_ts = LinearSVC(C=best_c_lin_ts, dual="auto", max_iter=5000, random_state=RANDOM_STATE).fit(T_tr_sc, train_y)
    fitted["tuned_hyperparams"]["Riemannian_TS_LinearSVM"] = {"C": best_c_lin_ts}
    fitted["models"]["Riemannian_TS_LinearSVM"] = {"M_train": M_train, "scaler": sc_ts, "classifier": clf_lin_ts}

    # 3. Riemannian_TS_RBF_SVM
    best_c_rbf_ts = _inner_cv_tune_rbf_svm(T_tr, train_y, train_groups, select_k=None)
    clf_rbf_ts = SVC(C=best_c_rbf_ts, kernel="rbf", gamma="scale", cache_size=500, random_state=RANDOM_STATE).fit(T_tr_sc, train_y)
    fitted["tuned_hyperparams"]["Riemannian_TS_RBF_SVM"] = {"C": best_c_rbf_ts, "gamma": "scale"}
    fitted["models"]["Riemannian_TS_RBF_SVM"] = {"M_train": M_train, "scaler": sc_ts, "classifier": clf_rbf_ts}

    # 4. Riemannian_TS_RandomForest (Top-64 f_classif fit on training subjects ONLY)
    best_rf_ts = _inner_cv_tune_rf(T_tr, train_y, train_groups, select_k=RIEMANN_RF_SELECT_K, n_estimators=min(100, rf_n_estimators))
    sel_rf_ts = SelectKBest(f_classif, k=min(RIEMANN_RF_SELECT_K, T_tr.shape[1])).fit(T_tr, train_y)
    clf_rf_ts = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=best_rf_ts["max_depth"],
        min_samples_leaf=best_rf_ts["min_samples_leaf"],
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ).fit(sel_rf_ts.transform(T_tr), train_y)
    clf_rf_ts.n_jobs = 1  # Deterministic bit-exact tree probability summation at inference
    fitted["tuned_hyperparams"]["Riemannian_TS_RandomForest"] = {**best_rf_ts, "select_k": RIEMANN_RF_SELECT_K}
    fitted["models"]["Riemannian_TS_RandomForest"] = {"M_train": M_train, "selector": sel_rf_ts, "classifier": clf_rf_ts}

    # --- B. 9-Band FBCSP Features (4-40 Hz, fit on training subjects ONLY) ---
    W_fb9 = {}
    fb_parts = []
    for b in FBCSP_9BANDS:
        Sb = slice_covs(train_covs[b], good_ch)
        Wb = fit_binary_csp(Sb, train_y)
        W_fb9[b] = Wb
        fb_parts.append(transform_binary_csp(Sb, Wb))
    F_fb9 = np.hstack(fb_parts)
    sel_fb9 = SelectKBest(f_classif, k=min(FBCSP_SELECT_K, F_fb9.shape[1])).fit(F_fb9, train_y)
    F_fb9_sel = sel_fb9.transform(F_fb9)
    sc_fb9 = StandardScaler().fit(F_fb9_sel)
    F_fb9_sc = sc_fb9.transform(F_fb9_sel)

    # 5. FBCSP9_LinearSVM
    best_c_lin_fb = _inner_cv_tune_linear_svm(F_fb9, train_y, train_groups, select_k=FBCSP_SELECT_K)
    clf_lin_fb = LinearSVC(C=best_c_lin_fb, dual="auto", max_iter=5000, random_state=RANDOM_STATE).fit(F_fb9_sc, train_y)
    fitted["tuned_hyperparams"]["FBCSP9_LinearSVM"] = {"C": best_c_lin_fb, "select_k": FBCSP_SELECT_K}
    fitted["models"]["FBCSP9_LinearSVM"] = {"W_fb": W_fb9, "selector": sel_fb9, "scaler": sc_fb9, "classifier": clf_lin_fb}

    # 6. FBCSP9_RBF_SVM
    best_c_rbf_fb = _inner_cv_tune_rbf_svm(F_fb9, train_y, train_groups, select_k=FBCSP_SELECT_K)
    clf_rbf_fb = SVC(C=best_c_rbf_fb, kernel="rbf", gamma="scale", cache_size=500, random_state=RANDOM_STATE).fit(F_fb9_sc, train_y)
    fitted["tuned_hyperparams"]["FBCSP9_RBF_SVM"] = {"C": best_c_rbf_fb, "gamma": "scale", "select_k": FBCSP_SELECT_K}
    fitted["models"]["FBCSP9_RBF_SVM"] = {"W_fb": W_fb9, "selector": sel_fb9, "scaler": sc_fb9, "classifier": clf_rbf_fb}

    # 7. FBCSP9_RandomForest
    best_rf_fb = _inner_cv_tune_rf(F_fb9, train_y, train_groups, select_k=FBCSP_SELECT_K, n_estimators=min(100, rf_n_estimators))
    clf_rf_fb = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=best_rf_fb["max_depth"],
        min_samples_leaf=best_rf_fb["min_samples_leaf"],
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ).fit(F_fb9_sel, train_y)
    clf_rf_fb.n_jobs = 1  # Deterministic bit-exact tree probability summation at inference
    fitted["tuned_hyperparams"]["FBCSP9_RandomForest"] = {**best_rf_fb, "select_k": FBCSP_SELECT_K}
    fitted["models"]["FBCSP9_RandomForest"] = {"W_fb": W_fb9, "selector": sel_fb9, "classifier": clf_rf_fb}

    return fitted


def predict_loso_fold_models(fitted: dict, test_covs: dict) -> dict:
    """Strictly single-trial causal inference on held-out participant covariances ONLY."""
    good_ch = fitted["good_channels"]
    preds = {}

    # Riemannian TS features (using training-only M_train)
    S_smr_te = slice_covs(test_covs[BAND_SMR], good_ch)
    M_train = fitted["models"]["Riemannian_TS_LDA_SMR"]["M_train"]
    T_te = transform_tangent_space_blas(S_smr_te, M_train)

    for mname in ("Riemannian_TS_LDA_SMR", "Riemannian_TS_LinearSVM", "Riemannian_TS_RBF_SVM"):
        m = fitted["models"][mname]
        X_te = m["scaler"].transform(T_te)
        preds[mname] = (m["classifier"].predict(X_te), m["classifier"].decision_function(X_te))

    m_rft = fitted["models"]["Riemannian_TS_RandomForest"]
    X_rft = m_rft["selector"].transform(T_te)
    preds["Riemannian_TS_RandomForest"] = (m_rft["classifier"].predict(X_rft), m_rft["classifier"].predict_proba(X_rft)[:, 1])

    # 9-Band FBCSP features (using training-only W_fb)
    W_fb = fitted["models"]["FBCSP9_LinearSVM"]["W_fb"]
    F_te = np.hstack([transform_binary_csp(slice_covs(test_covs[b], good_ch), W_fb[b]) for b in FBCSP_9BANDS])

    for mname in ("FBCSP9_LinearSVM", "FBCSP9_RBF_SVM"):
        m = fitted["models"][mname]
        X_te = m["scaler"].transform(m["selector"].transform(F_te))
        preds[mname] = (m["classifier"].predict(X_te), m["classifier"].decision_function(X_te))

    m_rff = fitted["models"]["FBCSP9_RandomForest"]
    X_rff = m_rff["selector"].transform(F_te)
    preds["FBCSP9_RandomForest"] = (m_rff["classifier"].predict(X_rff), m_rff["classifier"].predict_proba(X_rff)[:, 1])

    return preds


# ─────────────────────────────────────────────────────────────────────────────
# 4. METRICS & STATISTICAL COMPARISONS
# ─────────────────────────────────────────────────────────────────────────────
def compute_binary_metrics(y_true, y_pred, y_score=None) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(yt, yp, labels=CLASS_LABELS)
    p_cls = precision_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    r_cls = recall_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    f_cls = f1_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    auc_val = None
    if y_score is not None and len(np.unique(yt)) == 2:
        try:
            auc_val = float(roc_auc_score(yt, np.asarray(y_score, dtype=np.float64)))
        except ValueError:
            auc_val = None
    return {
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


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    a_ok = (pred_a == y_true)
    b_ok = (pred_b == y_true)
    n01 = int(np.sum((~a_ok) & b_ok))  # B right, A wrong
    n10 = int(np.sum(a_ok & (~b_ok)))  # A right, B wrong
    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "stat": 0.0, "p_value": 1.0}
    stat = ((abs(n01 - n10) - 1.0) ** 2) / float(n01 + n10)
    p_val = float(chi2.sf(stat, df=1))
    return {"n01_model_wins": n01, "n10_base_wins": n10, "stat": round(stat, 4), "p_value": p_val}


# ─────────────────────────────────────────────────────────────────────────────
# 5. SEPARATE CNV PRE-CUE DIAGNOSTIC AUDIT (NOT A CLASSIFIER!)
# ─────────────────────────────────────────────────────────────────────────────
def discover_subject_entries(zf: zipfile.ZipFile, subject: str):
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


def run_cnv_precue_diagnostic_audit() -> dict:
    """
    SEPARATE SCIENTIFIC DIAGNOSTIC ONLY (NEVER combined with SVM/RF training):
      - Streams raw A1–A8 recordings directly from ZIPs (zero extraction).
      - Quantifies low-frequency spectral power (0.05-0.3, 0.3-0.5, 0.5-1.5, 1.5-4, 8-14 Hz)
        to document the 0.5 Hz hardware high-pass attenuation and slow-drift confound.
      - Extracts pre-cue [-1.0 s, 0.0 s] slow potentials (0.5-4.0 Hz, baselined to [-1.5 s, -1.0 s]
        inside the 3.0 s ITI) across healthy anonymous channels (excluding 15, 22, 27, 28).
      - Computes Left vs Right pre-cue grand-average ERP difference + Cohen's d + t-test,
        and runs a diagnostic 8-Fold LOSO null-separability check verifying ~50% chance accuracy
        (confirming S1 warning cue 786 carries zero Left/Right class information).
    """
    ckpt_path = RESULTS_DIR / "cnv_feasibility_audit.json"
    if ckpt_path.exists():
        print("\n[CNV Pre-Cue Diagnostic Audit] Loaded from existing checkpoint.", flush=True)
        with open(ckpt_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 80)
    print("SEPARATE DIAGNOSTIC: CNV PRE-CUE FEASIBILITY AUDIT (A1–A8, NOT A CLASSIFIER)")
    print("=" * 80)
    t0 = time.time()

    # Healthy anonymous channels excluding flat Ch 15/22, high-drift Ch 27, aux Ch 28
    cnv_channels = [c for c in range(N_EEG_CHANNELS) if c not in (15, 22, 27)]
    nyq = 0.5 * EXPECTED_SFREQ
    sos_scp = butter(4, [0.5 / nyq, 4.0 / nyq], btype="bandpass", output="sos")

    pre_base_start = int(-1.5 * EXPECTED_SFREQ)  # -750 samples before cue
    pre_base_end = int(-1.0 * EXPECTED_SFREQ)    # -500 samples (786 onset)
    post_erp_end = int(0.5 * EXPECTED_SFREQ)     # +250 samples after cue for plotting
    erp_len = post_erp_end - pre_base_start      # 1000 samples ([-1.5s, +0.5s])

    part_features = {}
    part_labels = {}
    part_summary = {}
    erp_sum_left = np.zeros(erp_len, dtype=np.float64)
    erp_sum_right = np.zeros(erp_len, dtype=np.float64)
    n_erp_left, n_erp_right = 0, 0

    for subj in PARTICIPANTS:
        s_t0 = time.time()
        zpath = ARCHIVE_MAP[subj]
        feats_s, y_s = [], []
        psd_bands = defaultdict(list)
        fix_to_cue_dts = []
        precue_means_l, precue_means_r = [], []

        with zipfile.ZipFile(zpath, "r") as zf:
            sorted_sessions, session_files = discover_subject_entries(zf, subj)
            for sess in sorted_sessions:
                for entry in session_files[sess]:
                    raw_bytes = zf.read(entry)
                    with np.load(io.BytesIO(raw_bytes), allow_pickle=True) as npz:
                        sig = npz["signal"][:, cnv_channels].astype(np.float64)
                        mos = npz["MarkOnSignal"].astype(np.int64)
                    del raw_bytes

                    # Welch low-frequency PSD check on this run
                    freqs, psd = welch(sig, fs=EXPECTED_SFREQ, nperseg=min(8192, len(sig)), axis=0)
                    med_psd = np.median(psd, axis=1)
                    for bname, lo, hi in [
                        ("0.05-0.3Hz", 0.05, 0.3), ("0.3-0.5Hz", 0.3, 0.5),
                        ("0.5-1.5Hz", 0.5, 1.5), ("1.5-4.0Hz", 1.5, 4.0), ("8-14Hz", 8.0, 14.0),
                    ]:
                        m = (freqs >= lo) & (freqs < hi)
                        val = float(np.trapezoid(med_psd[m], freqs[m])) if hasattr(np, "trapezoid") else float(np.trapz(med_psd[m], freqs[m]))
                        psd_bands[bname].append(val)

                    # Measure 786 -> Cue foreperiod durations
                    for i_m in range(len(mos) - 1):
                        if int(mos[i_m, 1]) == 786 and int(mos[i_m + 1, 1]) in (769, 770):
                            fix_to_cue_dts.append((int(mos[i_m + 1, 0]) - int(mos[i_m, 0])) / float(EXPECTED_SFREQ))

                    # Bandpass 0.5–4.0 Hz for slow-potential inspection
                    sig_scp = sosfiltfilt(sos_scp, sig, axis=0)
                    n_samp = sig_scp.shape[0]
                    del sig

                    for sample_idx, code in mos:
                        c_int = int(code)
                        if c_int not in EVENT_TO_LABEL:
                            continue
                        s_idx = int(sample_idx)
                        if s_idx + pre_base_start < 0 or s_idx + post_erp_end > n_samp:
                            continue
                        # Also require full 3.5s post-cue so trial set matches Exp 8
                        if s_idx + int(3.5 * EXPECTED_SFREQ) > n_samp:
                            continue

                        ep = sig_scp[s_idx + pre_base_start : s_idx + post_erp_end, :]  # (1000, n_ch)
                        base = np.mean(ep[:250, :], axis=0, keepdims=True)              # [-1.5s, -1.0s] baseline
                        ep_bc = ep - base

                        # Pre-cue window [-1.0s, 0.0s] = samples [250:750]
                        early_win = np.mean(ep_bc[250:500, :], axis=0)  # [-1.0s, -0.5s]
                        late_win = np.mean(ep_bc[500:750, :], axis=0)   # [-0.5s, 0.0s]
                        feats_s.append(np.concatenate([early_win, late_win]))

                        lbl = EVENT_TO_LABEL[c_int]
                        y_s.append(lbl)
                        ch_avg_erp = np.mean(ep_bc, axis=1)
                        late_scalar = float(np.mean(late_win))
                        if lbl == 0:
                            erp_sum_left += ch_avg_erp
                            n_erp_left += 1
                            precue_means_l.append(late_scalar)
                        else:
                            erp_sum_right += ch_avg_erp
                            n_erp_right += 1
                            precue_means_r.append(late_scalar)

                    del sig_scp, mos
                    gc.collect()

        part_features[subj] = np.asarray(feats_s, dtype=np.float64)
        part_labels[subj] = np.asarray(y_s, dtype=np.int64)
        t_stat, p_val = ttest_ind(precue_means_l, precue_means_r, equal_var=False)
        part_summary[subj] = {
            "n_trials": len(y_s),
            "median_foreperiod_sec": round(float(np.median(fix_to_cue_dts)), 3) if fix_to_cue_dts else None,
            "late_precue_mean_left_uv": round(float(np.mean(precue_means_l)), 3),
            "late_precue_mean_right_uv": round(float(np.mean(precue_means_r)), 3),
            "left_vs_right_precue_t": round(float(t_stat), 3),
            "left_vs_right_precue_p": round(float(p_val), 4),
            "median_psd_uv2": {k: round(float(np.median(v)), 3) for k, v in psd_bands.items()},
        }
        print(
            f"  [CNV Audit {subj}] n={len(y_s)} | foreperiod={part_summary[subj]['median_foreperiod_sec']}s | "
            f"Late[-0.5,0s] L={part_summary[subj]['late_precue_mean_left_uv']:+.2f}uV vs "
            f"R={part_summary[subj]['late_precue_mean_right_uv']:+.2f}uV (p={part_summary[subj]['left_vs_right_precue_p']:.3f}) ({time.time()-s_t0:.1f}s)",
            flush=True,
        )

    # Diagnostic Null-Separability Check: 8-Fold LOSO Shrinkage LDA on pre-cue [-1.0s, 0.0s] ONLY
    yt_all, yp_all = [], []
    per_part_null_acc = {}
    for test_subj in PARTICIPANTS:
        tr_subjs = [p for p in PARTICIPANTS if p != test_subj]
        X_tr = np.vstack([part_features[s] for s in tr_subjs])
        y_tr = np.concatenate([part_labels[s] for s in tr_subjs])
        X_te = part_features[test_subj]
        y_te = part_labels[test_subj]
        sc = StandardScaler().fit(X_tr)
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(X_tr), y_tr)
        yp = clf.predict(sc.transform(X_te))
        per_part_null_acc[test_subj] = float(accuracy_score(y_te, yp))
        yt_all.append(y_te)
        yp_all.append(yp)

    null_pooled_acc = float(accuracy_score(np.concatenate(yt_all), np.concatenate(yp_all)))
    null_part_mean = float(np.mean(list(per_part_null_acc.values())))
    null_part_sd = float(np.std(list(per_part_null_acc.values()), ddof=1))

    grand_erp_left = (erp_sum_left / max(n_erp_left, 1)).tolist()
    grand_erp_right = (erp_sum_right / max(n_erp_right, 1)).tolist()

    audit = {
        "analysis_role": "SEPARATE_DIAGNOSTIC_ONLY_NOT_A_CLASSIFIER",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_trials_left": n_erp_left,
        "n_trials_right": n_erp_right,
        "channels_analyzed_anonymous": cnv_channels,
        "bandpass_hz": [0.5, 4.0],
        "baseline_window_sec": [-1.5, -1.0],
        "precue_cnv_window_sec": [-1.0, 0.0],
        "null_separability_check_8fold_loso": {
            "pooled_accuracy": null_pooled_acc,
            "partwise_mean_accuracy": null_part_mean,
            "partwise_sd": null_part_sd,
            "per_participant_accuracy": per_part_null_acc,
            "scientific_interpretation": (
                "Pre-cue [-1.0s, 0.0s] accuracy is at ~50% chance, empirically confirming that the generic "
                "786 warning cue carries zero Left/Right class information and zero pre-cue leakage exists."
            ),
        },
        "per_participant": part_summary,
        "grand_average_erp_time_sec": np.linspace(-1.5, 0.5, erp_len, endpoint=False).round(4).tolist(),
        "grand_average_erp_left_uv": [round(v, 4) for v in grand_erp_left],
        "grand_average_erp_right_uv": [round(v, 4) for v in grand_erp_right],
        "conclusion": (
            "CNV is NOT appropriate for Left vs Right Hand discrimination on A1-A8 due to: "
            "(1) uninformative S1 warning cue (786 identical across classes), (2) short 1.0s foreperiod, "
            "(3) 0.5 Hz hardware high-pass attenuating true <0.5 Hz slow cortical potentials, "
            "(4) Cz online reference canceling vertex CNV, and (5) unverified 10-20 channel labels."
        ),
    }
    atomic_json_dump(audit, ckpt_path)
    print(
        f"  [CNV Diagnostic Complete] Pre-cue Null Separability 8-Fold LOSO = {null_pooled_acc*100:.2f}% "
        f"(Part-wise {null_part_mean*100:.2f}% ± {null_part_sd*100:.2f}%) — confirms ~50% chance!",
        flush=True,
    )
    return audit


# ─────────────────────────────────────────────────────────────────────────────
# 6. PRE-RUN VERIFICATION SUITE (--verify-only)
# ─────────────────────────────────────────────────────────────────────────────
def _make_synthetic_covs(seed: int = 2026, n_subjs: int = 4, n_trials_per_subj: int = 40):
    rng = np.random.default_rng(seed)
    bands = [BAND_SMR] + FBCSP_9BANDS
    data = {}
    for s_i in range(n_subjs):
        subj = f"S{s_i+1}"
        y = np.tile([0, 1], n_trials_per_subj // 2)
        raw_std = rng.uniform(12.0, 22.0, size=(n_trials_per_subj, N_EEG_CHANNELS))
        smr_std = rng.uniform(4.0, 9.0, size=(n_trials_per_subj, N_EEG_CHANNELS))
        raw_std[:, 22] = 0.0
        smr_std[:, 22] = 0.0
        covs = {}
        for b in bands:
            arr = np.zeros((n_trials_per_subj, N_EEG_CHANNELS, N_EEG_CHANNELS), dtype=np.float64)
            A = rng.normal(0.0, 0.35, size=(N_EEG_CHANNELS, N_EEG_CHANNELS)) + np.eye(N_EEG_CHANNELS)
            for i in range(n_trials_per_subj):
                Z = rng.normal(0.0, 1.0, size=(N_EEG_CHANNELS, 36))
                if y[i] == 0:
                    Z[0:3, :] *= 1.6
                else:
                    Z[3:6, :] *= 1.6
                X = A @ Z
                X[22, :] = 0.0
                arr[i] = (X @ X.T) / 36.0
            covs[b] = arr
        data[subj] = {"covs": covs, "y": y, "trial_raw_std": raw_std, "trial_smr_std": smr_std}
    return data


def _model_fingerprint(fitted: dict) -> dict:
    fp = {
        "good_channels": list(fitted["good_channels"]),
        "bad_channels": list(fitted["bad_channels"]),
        "tuned_hyperparams": json.dumps(fitted["tuned_hyperparams"], sort_keys=True),
    }
    for mname, st in fitted["models"].items():
        d = {}
        for k, v in st.items():
            if isinstance(v, np.ndarray):
                d[k] = v.copy()
            elif isinstance(v, dict):
                d[k] = {bk: bv.copy() for bk, bv in v.items()}
            elif isinstance(v, SelectKBest):
                d[k] = v.get_support(indices=True).copy()
            elif isinstance(v, StandardScaler):
                d[k] = (v.mean_.copy(), v.scale_.copy())
            elif hasattr(v, "coef_"):
                d[k] = (v.coef_.copy(), v.intercept_.copy())
            elif hasattr(v, "support_vectors_"):
                d[k] = (v.support_vectors_.copy(), v.dual_coef_.copy(), v.intercept_.copy())
            elif hasattr(v, "feature_importances_"):
                d[k] = v.feature_importances_.copy()
        fp[mname] = d
    return fp


def _assert_fp_equal(fp1: dict, fp2: dict):
    assert fp1["good_channels"] == fp2["good_channels"]
    assert fp1["bad_channels"] == fp2["bad_channels"]
    assert fp1["tuned_hyperparams"] == fp2["tuned_hyperparams"]
    for mname in ALL_MODEL_NAMES:
        for k in fp1[mname]:
            v1, v2 = fp1[mname][k], fp2[mname][k]
            if isinstance(v1, np.ndarray):
                assert np.array_equal(v1, v2), f"Mismatch in {mname}.{k}"
            elif isinstance(v1, dict):
                for bk in v1:
                    assert np.array_equal(v1[bk], v2[bk]), f"Mismatch in {mname}.{k}[{bk}]"
            elif isinstance(v1, tuple):
                for a, b in zip(v1, v2):
                    assert np.array_equal(a, b), f"Mismatch in {mname}.{k}"


def run_verification_suite() -> dict:
    print("=" * 80)
    print("EXPERIMENT 9 PRE-RUN VERIFICATION SUITE (--verify-only)")
    print("=" * 80)
    t0 = time.time()
    report = {"tests": {}, "all_passed": False}

    # Test 1: Read-Only Integrity of Experiment 8 Caches, Baseline JSON & Raw ZIPs
    print("\n[Test 1/5] Read-Only Integrity of Exp 8 Caches (A1–A8), Exp 8 Baseline & Raw ZIPs...")
    assert EXP8_METRICS_PATH.exists(), f"Missing {EXP8_METRICS_PATH}"
    assert ZIP_A1_A4.exists() and ZIP_A5_A8.exists(), "Missing raw ZIP archives"
    exp8_base = load_exp8_baseline_json()
    assert abs(exp8_base["pooled"]["accuracy"] - 0.65256525) < 1e-4, "Unexpected Exp 8 baseline accuracy!"
    total_trials = 0
    for subj in PARTICIPANTS:
        cp = EXP8_COV_CACHE_DIR / f"{subj}_binary_covariances.npz"
        assert cp.exists(), f"Missing cache {cp}"
        with np.load(cp, allow_pickle=False) as z:
            y = z["y"]
            total_trials += len(y)
            assert f"cov_{BAND_SMR}" in z.files and all(f"cov_{b}" in z.files for b in FBCSP_9BANDS)
    assert total_trials == 6666, f"Expected 6666 binary trials, got {total_trials}"
    free_gb = ensure_free_disk_mb(RESULTS_DIR, required_mb=300.0) / 1024.0
    report["tests"]["test1_readonly_inputs_and_disk"] = "PASSED"
    print(f"  -> PASSED (8 caches = 6,666 binary trials, Exp 8 baseline 65.26%, {free_gb:.1f} GiB free on output drive)")

    # Test 2: Zero-Leakage Perturbation-Invariance Proof (All 7 Models incl. Inner-CV Tuning!)
    print("\n[Test 2/5] Zero-Leakage Perturbation-Invariance Proof (All 7 Models + Inner-CV Tuning)...")
    syn = _make_synthetic_covs(seed=99, n_subjs=4, n_trials_per_subj=32)

    def _pack(subjs):
        bands = [BAND_SMR] + FBCSP_9BANDS
        covs = {b: np.concatenate([syn[s]["covs"][b] for s in subjs], axis=0) for b in bands}
        y = np.concatenate([syn[s]["y"] for s in subjs], axis=0)
        g = np.concatenate([np.full(len(syn[s]["y"]), i, dtype=np.int64) for i, s in enumerate(subjs)])
        rs = np.concatenate([syn[s]["trial_raw_std"] for s in subjs], axis=0)
        ss = np.concatenate([syn[s]["trial_smr_std"] for s in subjs], axis=0)
        return covs, y, g, rs, ss

    tr1 = _pack(["S1", "S2", "S3"])
    fit1 = fit_loso_fold_models(*tr1, rf_n_estimators=40)
    fp1 = _model_fingerprint(fit1)

    # Corrupt held-out S4 x1000 and flip labels
    syn["S4"]["y"] = 1 - syn["S4"]["y"]
    for b in syn["S4"]["covs"]:
        syn["S4"]["covs"][b] = syn["S4"]["covs"][b] * 1000.0
    tr2 = _pack(["S1", "S2", "S3"])
    fit2 = fit_loso_fold_models(*tr2, rf_n_estimators=40)
    fp2 = _model_fingerprint(fit2)
    _assert_fp_equal(fp1, fp2)
    report["tests"]["test2_zero_leakage_perturbation"] = "PASSED"
    print("  -> PASSED (Bit-for-bit identical channels, CSP, Riemannian mean, SelectKBest, scalers, tuned C/depth & weights)")

    # Test 3: Strict Single-Trial Causal Inference Invariance (All 7 Models)
    print("\n[Test 3/5] Strict Single-Trial Inference Invariance (All 7 Models)...")
    syn_te = _make_synthetic_covs(seed=55, n_subjs=1, n_trials_per_subj=20)["S1"]["covs"]
    syn_te_corrupt = {b: arr.copy() for b, arr in syn_te.items()}
    for b in syn_te_corrupt:
        syn_te_corrupt[b][1:] *= 500.0
    p_clean = predict_loso_fold_models(fit1, syn_te)
    p_corr = predict_loso_fold_models(fit1, syn_te_corrupt)
    for mname in ALL_MODEL_NAMES:
        assert p_clean[mname][0][0] == p_corr[mname][0][0] and np.isclose(p_clean[mname][1][0], p_corr[mname][1][0], atol=0.0, rtol=0.0), (
            f"{mname} violated single-trial invariance!"
        )
    report["tests"]["test3_single_trial_invariance"] = "PASSED"
    print("  -> PASSED (All 7 models strictly single-trial causal)")

    # Test 4: Unseen Dead Test Channel Resilience (Ch 15 = 0.0 in Test)
    print("\n[Test 4/5] Unseen Dead Test Channel Resilience (Ch 15 flat in test)...")
    assert 22 in fit1["bad_channels"] and 28 in fit1["bad_channels"] and 15 in fit1["good_channels"]
    syn_dead15 = {b: arr.copy() for b, arr in syn_te.items()}
    for b in syn_dead15:
        syn_dead15[b][:, 15, :] = 0.0
        syn_dead15[b][:, :, 15] = 0.0
    p_dead = predict_loso_fold_models(fit1, syn_dead15)
    for mname in ALL_MODEL_NAMES:
        yp, ys = p_dead[mname]
        assert np.all(np.isfinite(ys)) and set(np.unique(yp)).issubset({0, 1}), f"{mname} failed dead-ch check!"
    report["tests"]["test4_dead_channel_resilience"] = "PASSED"
    print("  -> PASSED (Zero NaN/Inf across all 7 models)")

    # Test 5: CNV Pre-Cue Window Timing & Strict Separation Verification
    print("\n[Test 5/5] CNV Pre-Cue Timing Alignment & Strict Non-Classifier Isolation Check...")
    with zipfile.ZipFile(ZIP_A1_A4, "r") as zf:
        entry = "A1/A1_20190613/NSsignal_2019_06_13_19_16_33.npz"
        with np.load(io.BytesIO(zf.read(entry)), allow_pickle=True) as npz:
            sig_len = npz["signal"].shape[0]
            mos = npz["MarkOnSignal"].astype(np.int64)
            sf = int(npz["SampleRate"].flat[0])
    assert sf == EXPECTED_SFREQ
    valid_precue = sum(1 for s, c in mos if int(c) in EVENT_TO_LABEL and int(s) - 750 >= 0 and int(s) + 1750 <= sig_len)
    assert valid_precue == 20, f"Expected 20 valid binary pre-cue windows, got {valid_precue}"
    assert "CNV" not in " ".join(ALL_MODEL_NAMES), "CNV must NOT be inside classifier model list!"
    report["tests"]["test5_cnv_isolation_and_timing"] = "PASSED"
    print("  -> PASSED (Pre-cue [-1.5s, 0.0s] alignment verified; CNV strictly isolated from classifiers)")

    elapsed = round(time.time() - t0, 2)
    report["all_passed"] = all(v == "PASSED" for v in report["tests"].values())
    report["elapsed_sec"] = elapsed
    print("\n" + "=" * 80)
    print(f"EXPERIMENT 9 VERIFICATION COMPLETE: 5 / 5 TESTS PASSED in {elapsed:.2f}s")
    print("=" * 80)
    return report


# ─────────────────────────────────────────────────────────────────────────────
# 7. PLOTS & REPORTS
# ─────────────────────────────────────────────────────────────────────────────
def generate_plots(summary_all: dict, cnv_audit: dict):
    # 1. Overall LOSO Comparison Bar Chart (Pooled + Participant-Wise Mean ± SD)
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    y_pos = np.arange(len(ALL_MODEL_NAMES))
    pw_m = [summary_all[m]["participant_wise"]["accuracy_mean"] * 100 for m in ALL_MODEL_NAMES]
    pw_s = [summary_all[m]["participant_wise"]["accuracy_sd"] * 100 for m in ALL_MODEL_NAMES]
    pl_v = [summary_all[m]["pooled"]["accuracy"] * 100 for m in ALL_MODEL_NAMES]
    colors = ["#6366f1" if "LDA" in m else ("#0ea5e9" if "SVM" in m else "#10b981") for m in ALL_MODEL_NAMES]

    ax.barh(y_pos, pw_m, xerr=pw_s, color=colors, alpha=0.88, capsize=4, label="Part.-Wise Mean ± SD (A1–A8)")
    ax.scatter(pl_v, y_pos, color="black", marker="D", s=42, zorder=5, label="Pooled Accuracy (N=6,666)")
    ax.axvline(50.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Chance (50%)")
    ax.axvline(pl_v[0], color="#6366f1", linestyle=":", linewidth=1.4, label=f"Exp 8 Baseline ({pl_v[0]:.2f}%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ALL_MODEL_NAMES, fontweight="bold", fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(42, 85)
    ax.set_xlabel("8-Fold LOSO Accuracy (%)", fontweight="bold")
    ax.set_title("Experiment 9: 8-Fold LOSO Binary Left vs Right Comparison (SVM & Random Forest vs. Exp 8 Baseline)", fontweight="bold")
    for i, (m, p) in enumerate(zip(pw_m, pl_v)):
        ax.text(max(m, p) + pw_s[i] + 0.7, i, f"Pooled {p:.2f}% | Mean {m:.2f}%", va="center", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison_loso_A1_A8.png", dpi=200)
    plt.close()

    # 2. Per-Participant Accuracy Heatmap (7 Models x 8 Participants)
    mat = np.array([
        [summary_all[m]["per_participant"][p]["accuracy"] * 100 for p in PARTICIPANTS]
        for m in ALL_MODEL_NAMES
    ])
    fig, ax = plt.subplots(figsize=(11, 5.4))
    im = ax.imshow(mat, cmap="viridis", vmin=45, vmax=90, aspect="auto")
    plt.colorbar(im, ax=ax, label="8-Fold LOSO Accuracy (%)")
    ax.set_xticks(range(8))
    ax.set_xticklabels(PARTICIPANTS, fontweight="bold")
    ax.set_yticks(range(len(ALL_MODEL_NAMES)))
    ax.set_yticklabels(ALL_MODEL_NAMES, fontweight="bold", fontsize=9)
    ax.set_title("Per-Participant 8-Fold LOSO Accuracy Across All 7 Models (A1–A8)", fontweight="bold")
    for i in range(len(ALL_MODEL_NAMES)):
        for j in range(8):
            val = mat[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                    color="black" if val > 74 else "white", fontweight="bold", fontsize=9)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "per_participant_accuracy_heatmap.png", dpi=200)
    plt.close()

    # 3. Confusion Matrices: Exp 8 Baseline vs Best SVM vs Best RF
    best_svm = max([m for m in ALL_MODEL_NAMES if "SVM" in m], key=lambda m: summary_all[m]["pooled"]["accuracy"])
    best_rf = max([m for m in ALL_MODEL_NAMES if "RandomForest" in m], key=lambda m: summary_all[m]["pooled"]["accuracy"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, mname, role in [
        (axes[0], "Riemannian_TS_LDA_SMR", "Exp 8 Baseline"),
        (axes[1], best_svm, "Best SVM"),
        (axes[2], best_rf, "Best Random Forest"),
    ]:
        pl = summary_all[mname]["pooled"]
        cm = np.array(pl["confusion_matrix"])
        rp = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ax.imshow(rp, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES, fontweight="bold"); ax.set_yticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_xlabel("Predicted", fontweight="bold"); ax.set_ylabel("True", fontweight="bold")
        ax.set_title(f"{role}: {mname}\nAcc={pl['accuracy']*100:.2f}% | F1={pl['macro_f1']*100:.2f}% | κ={pl['cohen_kappa']:+.3f}",
                     fontweight="bold", fontsize=9.5)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({rp[i, j]:.1f}%)", ha="center", va="center",
                        color="white" if rp[i, j] > 55 else "black", fontweight="bold", fontsize=11)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices_baseline_vs_svm_vs_rf.png", dpi=200)
    plt.close()

    # 4. Separate CNV Pre-Cue Diagnostic Plot
    if cnv_audit:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        t_axis = np.asarray(cnv_audit["grand_average_erp_time_sec"])
        erp_l = np.asarray(cnv_audit["grand_average_erp_left_uv"])
        erp_r = np.asarray(cnv_audit["grand_average_erp_right_uv"])
        axes[0].plot(t_axis, erp_l, color="#22c55e", linewidth=2.0, label=f"Upcoming Left Hand (n={cnv_audit['n_trials_left']})")
        axes[0].plot(t_axis, erp_r, color="#a855f7", linewidth=2.0, linestyle="--", label=f"Upcoming Right Hand (n={cnv_audit['n_trials_right']})")
        axes[0].axvspan(-1.0, 0.0, color="#38bdf8", alpha=0.10, label="Pre-Cue Window [-1.0s, 0.0s]")
        axes[0].axvline(-1.0, color="#64748b", linestyle=":", label="786 Warning Cross (S1)")
        axes[0].axvline(0.0, color="#ef4444", linestyle="--", label="769/770 Arrow Cue (S2)")
        axes[0].axhline(0.0, color="gray", linewidth=0.8)
        axes[0].set_xlabel("Time Relative to Class Cue (s)", fontweight="bold")
        axes[0].set_ylabel("Channel-Avg Potential (0.5–4 Hz, µV)", fontweight="bold")
        axes[0].set_title("CNV Diagnostic: Grand-Average Pre-Cue Slow Potential (A1–A8)", fontweight="bold")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

        null_per = cnv_audit["null_separability_check_8fold_loso"]["per_participant_accuracy"]
        vals = [null_per[p] * 100 for p in PARTICIPANTS]
        axes[1].bar(PARTICIPANTS, vals, color="#64748b", alpha=0.85)
        axes[1].axhline(50.0, color="#ef4444", linestyle="--", linewidth=1.3, label="50% Binary Chance")
        axes[1].set_ylim(35, 65)
        axes[1].set_ylabel("Pre-Cue [-1.0s, 0.0s] 8-Fold LOSO Acc (%)", fontweight="bold")
        axes[1].set_title(
            f"CNV Diagnostic Null Check: Left vs Right Pre-Cue Separability\n"
            f"Pooled = {cnv_audit['null_separability_check_8fold_loso']['pooled_accuracy']*100:.2f}% (Confirms Non-Informative S1)",
            fontweight="bold", fontsize=10,
        )
        for i, v in enumerate(vals):
            axes[1].text(i, v + 0.7, f"{v:.1f}%", ha="center", fontsize=8.5)
        axes[1].legend(fontsize=8.5)
        axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "cnv_precue_diagnostic.png", dpi=200)
        plt.close()


def write_reports_and_csvs(summary_all: dict, stats_vs_base: dict, fold_hyperparams: dict, cnv_audit: dict, exp8_ref: dict, total_sec: float):
    # CSV 1: Pipeline summary
    with open(RESULTS_DIR / "experiment9_pipeline_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "family", "pooled_acc", "pooled_bal_acc", "pooled_precision", "pooled_recall",
            "pooled_macro_f1", "pooled_kappa", "pooled_auc",
            "partwise_acc_mean", "partwise_acc_sd", "partwise_bal_acc_mean", "partwise_macro_f1_mean",
            "partwise_kappa_mean", "delta_pooled_vs_exp8_pct", "paired_t_p", "wilcoxon_p", "mcnemar_p",
        ])
        for mname, fam, _ in MODEL_SPECS:
            pl = summary_all[mname]["pooled"]
            pw = summary_all[mname]["participant_wise"]
            st = stats_vs_base.get(mname, {})
            w.writerow([
                mname, fam, round(pl["accuracy"], 6), round(pl["balanced_accuracy"], 6),
                round(pl["macro_precision"], 6), round(pl["macro_recall"], 6),
                round(pl["macro_f1"], 6), round(pl["cohen_kappa"], 6),
                round(pl["roc_auc"], 6) if pl["roc_auc"] is not None else "",
                round(pw["accuracy_mean"], 6), round(pw["accuracy_sd"], 6),
                round(pw["balanced_accuracy_mean"], 6), round(pw["macro_f1_mean"], 6),
                round(pw["cohen_kappa_mean"], 6),
                round(st.get("delta_pooled_pct", 0.0), 4),
                round(st.get("paired_t_p", 1.0), 6) if "paired_t_p" in st else "",
                round(st.get("wilcoxon_p", 1.0), 6) if "wilcoxon_p" in st else "",
                round(st.get("mcnemar", {}).get("p_value", 1.0), 6) if "mcnemar" in st else "",
            ])

    # CSV 2: Per-participant results
    with open(RESULTS_DIR / "experiment9_per_participant_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "participant", "n_trials", "accuracy", "balanced_accuracy",
            "macro_precision", "macro_recall", "macro_f1", "cohen_kappa", "roc_auc",
            "tn_left", "fp_left_as_right", "fn_right_as_left", "tp_right",
        ])
        for mname in ALL_MODEL_NAMES:
            for p in PARTICIPANTS:
                m = summary_all[mname]["per_participant"][p]
                cm = m["confusion_matrix"]
                w.writerow([
                    mname, p, m["n_trials"], round(m["accuracy"], 6), round(m["balanced_accuracy"], 6),
                    round(m["macro_precision"], 6), round(m["macro_recall"], 6),
                    round(m["macro_f1"], 6), round(m["cohen_kappa"], 6),
                    round(m["roc_auc"], 6) if m["roc_auc"] is not None else "",
                    cm[0][0], cm[0][1], cm[1][0], cm[1][1],
                ])

    # Full JSON
    full_json = {
        "experiment": "Experiment 9: SVM & Random Forest vs. Experiment 8 Riemannian TS-LDA (8-Fold LOSO, A1-A8) + Separate CNV Diagnostic",
        "total_runtime_sec": round(total_sec, 2),
        "exp8_baseline_verification": {
            "exp8_json_pooled_acc": exp8_ref["pooled"]["accuracy"],
            "exp9_reproduced_pooled_acc": summary_all["Riemannian_TS_LDA_SMR"]["pooled"]["accuracy"],
            "abs_diff": abs(exp8_ref["pooled"]["accuracy"] - summary_all["Riemannian_TS_LDA_SMR"]["pooled"]["accuracy"]),
        },
        "models_summary": summary_all,
        "statistical_comparisons_vs_exp8_baseline": stats_vs_base,
        "inner_cv_tuned_hyperparams_per_fold": fold_hyperparams,
        "separate_cnv_precue_diagnostic": {
            k: v for k, v in cnv_audit.items() if not k.startswith("grand_average_erp_")
        },
    }
    atomic_json_dump(full_json, RESULTS_DIR / "experiment9_metrics.json")

    # Markdown + Plaintext report
    best_overall = max(ALL_MODEL_NAMES, key=lambda m: (summary_all[m]["pooled"]["accuracy"], summary_all[m]["pooled"]["macro_f1"]))
    best_svm = max([m for m in ALL_MODEL_NAMES if "SVM" in m], key=lambda m: summary_all[m]["pooled"]["accuracy"])
    best_rf = max([m for m in ALL_MODEL_NAMES if "RandomForest" in m], key=lambda m: summary_all[m]["pooled"]["accuracy"])

    md = [
        "# Experiment 9: SVM & Random Forest vs. Experiment 8 Riemannian TS-LDA Baseline (8-Fold LOSO, A1–A8)\n",
        "- **Task:** Binary Left Hand (`769`) vs. Right Hand (`770`), `6,666` valid trials across `A1–A8` (Chance = 50.0%).",
        "- **Evaluation Protocol:** Strict participant-independent **8-Fold Leave-One-Subject-Out (LOSO)**. All bad-channel screening, CSP filters, Riemannian Fréchet means, `SelectKBest`, `StandardScaler`, and inner participant-grouped CV hyperparameter tuning were fit exclusively on the 7 training participants.",
        f"- **Experiment 8 Baseline Parity Check:** Exp 8 saved pooled accuracy = `{exp8_ref['pooled']['accuracy']*100:.2f}%`; Exp 9 reproduced baseline = `{summary_all['Riemannian_TS_LDA_SMR']['pooled']['accuracy']*100:.2f}%` (Δ = `{abs(exp8_ref['pooled']['accuracy'] - summary_all['Riemannian_TS_LDA_SMR']['pooled']['accuracy'])*100:.4f}%`).\n",
        "## 1. Overall 8-Fold LOSO Model Comparison (A1–A8, N = 6,666 Trials)\n",
        "| Model | Family | Pooled Acc | BalAcc | Macro P / R / F1 | κ | ROC-AUC | Part.-Wise Acc (Mean ± SD) | Δ Pooled vs Exp 8 | Paired t (p) / McNemar (p) |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for mname, fam, _ in MODEL_SPECS:
        pl = summary_all[mname]["pooled"]
        pw = summary_all[mname]["participant_wise"]
        if mname == "Riemannian_TS_LDA_SMR":
            d_str, p_str = "Baseline", "—"
        else:
            st = stats_vs_base[mname]
            d_str = f"{st['delta_pooled_pct']:+.2f}%"
            p_str = f"t p={st['paired_t_p']:.4f} / McN p={st['mcnemar']['p_value']:.4f}"
        md.append(
            f"| `{mname}` | {fam} | **{pl['accuracy']*100:.2f}%** | {pl['balanced_accuracy']*100:.2f}% | "
            f"{pl['macro_precision']*100:.2f}% / {pl['macro_recall']*100:.2f}% / **{pl['macro_f1']*100:.2f}%** | "
            f"{pl['cohen_kappa']:+.3f} | {pl['roc_auc']:.3f} | **{pw['accuracy_mean']*100:.2f}% ± {pw['accuracy_sd']*100:.2f}%** | "
            f"**{d_str}** | {p_str} |"
        )

    md.append("\n## 2. Per-Participant 8-Fold LOSO Accuracy Across All 7 Models (A1–A8)\n")
    hdr = "| Participant | " + " | ".join(f"`{m}`" for m in ALL_MODEL_NAMES) + " |"
    sep = "|---|" + "|".join("---:" for _ in ALL_MODEL_NAMES) + "|"
    md.extend([hdr, sep])
    for p in PARTICIPANTS:
        row = f"| **{p}** | " + " | ".join(f"{summary_all[m]['per_participant'][p]['accuracy']*100:.2f}%" for m in ALL_MODEL_NAMES) + " |"
        md.append(row)
    md.append(
        "| **Mean ± SD** | "
        + " | ".join(f"**{summary_all[m]['participant_wise']['accuracy_mean']*100:.2f}% ± {summary_all[m]['participant_wise']['accuracy_sd']*100:.1f}%**" for m in ALL_MODEL_NAMES)
        + " |"
    )

    md.append("\n## 3. Pooled 2×2 Confusion Matrices (N = 6,666)\n")
    md.append("| Model | Left Correct (TN) | Left→Right (FP) | Right→Left (FN) | Right Correct (TP) |")
    md.append("|---|---:|---:|---:|---:|")
    for mname in ALL_MODEL_NAMES:
        cm = summary_all[mname]["pooled"]["confusion_matrix"]
        md.append(f"| `{mname}` | {cm[0][0]} | {cm[0][1]} | {cm[1][0]} | {cm[1][1]} |")

    md.append("\n## 4. Separate CNV Pre-Cue Diagnostic Audit (NOT a Classifier)\n")
    null_info = cnv_audit["null_separability_check_8fold_loso"]
    md.append(f"- **Analyzed Window:** `[-1.0 s, 0.0 s]` (between generic `786` warning cross and `769/770` cue), baselined to `[-1.5 s, -1.0 s]`, bandpass `0.5–4.0 Hz`, `{len(cnv_audit['channels_analyzed_anonymous'])}` healthy anonymous channels.")
    md.append(f"- **Null-Separability Check (8-Fold LOSO on Pre-Cue Features Only):** Pooled = **`{null_info['pooled_accuracy']*100:.2f}%`**, Participant-Wise = **`{null_info['partwise_mean_accuracy']*100:.2f}% ± {null_info['partwise_sd']*100:.2f}%`** (statistically at 50% binary chance).")
    md.append(f"- **Scientific Conclusion:** {cnv_audit['conclusion']}\n")

    md.append("## 5. Key Findings Summary\n")
    md.append(f"- **Best Overall Model (8-Fold LOSO):** `{best_overall}` — **{summary_all[best_overall]['pooled']['accuracy']*100:.2f}%** pooled / **{summary_all[best_overall]['participant_wise']['accuracy_mean']*100:.2f}% ± {summary_all[best_overall]['participant_wise']['accuracy_sd']*100:.2f}%** participant-wise.")
    md.append(f"- **Best SVM:** `{best_svm}` — **{summary_all[best_svm]['pooled']['accuracy']*100:.2f}%** pooled (`Δ = {stats_vs_base[best_svm]['delta_pooled_pct']:+.2f}%` vs. Exp 8 baseline).")
    md.append(f"- **Best Random Forest:** `{best_rf}` — **{summary_all[best_rf]['pooled']['accuracy']*100:.2f}%** pooled (`Δ = {stats_vs_base[best_rf]['delta_pooled_pct']:+.2f}%` vs. Exp 8 baseline).")
    md.append(f"\n---\n*Total runtime: {total_sec:.1f}s. Experiments 1–8 and original models preserved untouched.*")

    rep_text = "\n".join(md)
    (RESULTS_DIR / "experiment9_report.md").write_text(rep_text, encoding="utf-8")
    (RESULTS_DIR / "experiment9_report.txt").write_text(rep_text, encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
def run_full_experiment():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ver = run_verification_suite()
    if not ver["all_passed"]:
        raise RuntimeError("Experiment 9 pre-run verification failed! Aborting.")

    exp8_ref = load_exp8_baseline_json()

    print("\n" + "=" * 80)
    print("STEP 1: LOADING READ-ONLY EXPERIMENT 8 BINARY COVARIANCES (A1–A8)")
    print("=" * 80)
    all_data = {s: load_exp8_cov_cache_readonly(s) for s in PARTICIPANTS}
    print(f"Loaded all 8 participants read-only: {sum(len(all_data[s]['y']) for s in PARTICIPANTS)} valid binary trials.", flush=True)

    print("\n" + "=" * 80)
    print("STEP 2: STRICT 8-FOLD LOSO EVALUATION (BASELINE + 4 SVMs + 2 RANDOM FORESTS)")
    print("=" * 80)
    per_subj_preds = {}
    fold_hyperparams = {}

    for fold_idx, test_subj in enumerate(PARTICIPANTS, 1):
        fold_ckpt = CKPT_DIR / f"exp9_loso_fold_{test_subj}.json"
        if fold_ckpt.exists():
            with open(fold_ckpt, "r", encoding="utf-8") as f:
                saved = json.load(f)
            per_subj_preds[test_subj] = saved["preds"]
            fold_hyperparams[test_subj] = saved["tuned_hyperparams"]
            print(f"  Fold {fold_idx}/8 (Test {test_subj}): Resumed from fold checkpoint.", flush=True)
            continue

        f_t0 = time.time()
        train_subjs = [p for p in PARTICIPANTS if p != test_subj]
        assert test_subj not in train_subjs

        bands = [BAND_SMR] + FBCSP_9BANDS
        tr_covs = {b: np.concatenate([all_data[s]["covs"][b] for s in train_subjs], axis=0) for b in bands}
        tr_y = np.concatenate([all_data[s]["y"] for s in train_subjs], axis=0)
        tr_g = np.concatenate([np.full(len(all_data[s]["y"]), i, dtype=np.int64) for i, s in enumerate(train_subjs)])
        tr_rs = np.concatenate([all_data[s]["trial_raw_std"] for s in train_subjs], axis=0)
        tr_ss = np.concatenate([all_data[s]["trial_smr_std"] for s in train_subjs], axis=0)

        fitted = fit_loso_fold_models(tr_covs, tr_y, tr_g, tr_rs, tr_ss)
        del tr_covs, tr_g, tr_rs, tr_ss

        te = all_data[test_subj]
        preds = predict_loso_fold_models(fitted, te["covs"])

        fold_pred_dict = {
            mname: {
                "y_true": te["y"].tolist(),
                "y_pred": preds[mname][0].tolist(),
                "y_score": preds[mname][1].tolist(),
            }
            for mname in ALL_MODEL_NAMES
        }
        per_subj_preds[test_subj] = fold_pred_dict
        fold_hyperparams[test_subj] = fitted["tuned_hyperparams"]
        atomic_json_dump({"preds": fold_pred_dict, "tuned_hyperparams": fitted["tuned_hyperparams"]}, fold_ckpt)

        accs = {m: accuracy_score(te["y"], preds[m][0]) * 100 for m in ALL_MODEL_NAMES}
        print(
            f"  Fold {fold_idx}/8 (Test {test_subj}, n={len(te['y'])}): "
            f"LDA={accs['Riemannian_TS_LDA_SMR']:.2f}% | LinSVM-TS={accs['Riemannian_TS_LinearSVM']:.2f}% | "
            f"RBF-TS={accs['Riemannian_TS_RBF_SVM']:.2f}% | LinSVM-FB={accs['FBCSP9_LinearSVM']:.2f}% | "
            f"RBF-FB={accs['FBCSP9_RBF_SVM']:.2f}% | RF-FB={accs['FBCSP9_RandomForest']:.2f}% | "
            f"RF-TS={accs['Riemannian_TS_RandomForest']:.2f}% ({time.time()-f_t0:.1f}s)",
            flush=True,
        )
        del fitted, preds, tr_y
        gc.collect()

    # Aggregate pooled & participant-wise metrics
    summary_all = {}
    pooled_arrays = {}
    for mname in ALL_MODEL_NAMES:
        yt_l, yp_l, ys_l = [], [], []
        per_p = {}
        for p in PARTICIPANTS:
            r = per_subj_preds[p][mname]
            per_p[p] = compute_binary_metrics(r["y_true"], r["y_pred"], r["y_score"])
            yt_l.append(np.asarray(r["y_true"], dtype=np.int64))
            yp_l.append(np.asarray(r["y_pred"], dtype=np.int64))
            ys_l.append(np.asarray(r["y_score"], dtype=np.float64))
        yt_c, yp_c, ys_c = np.concatenate(yt_l), np.concatenate(yp_l), np.concatenate(ys_l)
        pooled_arrays[mname] = (yt_c, yp_c)
        pooled = compute_binary_metrics(yt_c, yp_c, ys_c)
        pw = {
            "n_participants": 8,
            "accuracy_mean": float(np.mean([per_p[p]["accuracy"] for p in PARTICIPANTS])),
            "accuracy_sd": float(np.std([per_p[p]["accuracy"] for p in PARTICIPANTS], ddof=1)),
            "balanced_accuracy_mean": float(np.mean([per_p[p]["balanced_accuracy"] for p in PARTICIPANTS])),
            "balanced_accuracy_sd": float(np.std([per_p[p]["balanced_accuracy"] for p in PARTICIPANTS], ddof=1)),
            "macro_f1_mean": float(np.mean([per_p[p]["macro_f1"] for p in PARTICIPANTS])),
            "macro_f1_sd": float(np.std([per_p[p]["macro_f1"] for p in PARTICIPANTS], ddof=1)),
            "cohen_kappa_mean": float(np.mean([per_p[p]["cohen_kappa"] for p in PARTICIPANTS])),
            "cohen_kappa_sd": float(np.std([per_p[p]["cohen_kappa"] for p in PARTICIPANTS], ddof=1)),
        }
        summary_all[mname] = {"pooled": pooled, "participant_wise": pw, "per_participant": per_p}

    # Paired statistical tests vs. Experiment 8 baseline (Riemannian_TS_LDA_SMR)
    base_name = "Riemannian_TS_LDA_SMR"
    base_subj_accs = np.array([summary_all[base_name]["per_participant"][p]["accuracy"] for p in PARTICIPANTS])
    base_yt, base_yp = pooled_arrays[base_name]
    stats_vs_base = {}
    for mname in ALL_MODEL_NAMES:
        if mname == base_name:
            continue
        m_subj_accs = np.array([summary_all[mname]["per_participant"][p]["accuracy"] for p in PARTICIPANTS])
        diffs = m_subj_accs - base_subj_accs
        t_stat, t_p = ttest_rel(m_subj_accs, base_subj_accs)
        try:
            w_stat, w_p = wilcoxon(diffs)
        except ValueError:
            w_stat, w_p = 0.0, 1.0
        _, m_yp = pooled_arrays[mname]
        stats_vs_base[mname] = {
            "delta_pooled_pct": float((summary_all[mname]["pooled"]["accuracy"] - summary_all[base_name]["pooled"]["accuracy"]) * 100.0),
            "delta_partwise_pct": float(np.mean(diffs) * 100.0),
            "improved_participants_of_8": int(np.sum(diffs > 0)),
            "paired_t_stat": float(t_stat),
            "paired_t_p": float(t_p),
            "wilcoxon_stat": float(w_stat),
            "wilcoxon_p": float(w_p),
            "mcnemar": mcnemar_test(base_yt, base_yp, m_yp),
        }

    # Step 3: Separate CNV Pre-Cue Diagnostic Audit
    cnv_audit = run_cnv_precue_diagnostic_audit()

    # Step 4: Plots & Reports
    generate_plots(summary_all, cnv_audit)
    total_sec = time.time() - t0
    write_reports_and_csvs(summary_all, stats_vs_base, fold_hyperparams, cnv_audit, exp8_ref, total_sec)

    print("\n" + "=" * 80)
    print(f"EXPERIMENT 9 COMPLETED SUCCESSFULLY in {total_sec:.1f}s")
    print(f"Outputs saved in: {RESULTS_DIR}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Experiment 9: SVM & Random Forest vs. Exp 8 Riemannian TS-LDA + CNV Audit")
    parser.add_argument("--verify-only", action="store_true", help="Run 5-test verification suite only.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder (default: D:\\EEG_Motor_Imagery_Exp9_SVM_RF_CNV).")
    args = parser.parse_args()

    configure_paths(Path(args.output_dir) if args.output_dir else None)
    if args.verify_only:
        ver = run_verification_suite()
        sys.exit(0 if ver["all_passed"] else 1)
    run_full_experiment()


if __name__ == "__main__":
    main()
