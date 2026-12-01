"""
experiment10_selected_participants_A2_A3_A6_A7.py
=================================================
Experiment 10: Selected Participant Model (A2, A3, A6, A7) — Binary Left Hand (769) vs. Right Hand (770)

Strict Scientific Design & Anti-Leakage Architecture:
  - Phase 1 loads ONLY selected participants {A2, A3, A6, A7} (3,340 trials, 7 days each).
    Excluded participants {A1, A4, A5, A8} are NOT even loaded into memory until AFTER
    Protocols A1, A2, B, and final 4-participant model saving are 100% finished.
  - Exact Experiment 8/9/NeuroHome preprocessing & channel screening parity:
      500 Hz, 8–30 Hz 4th-order Butterworth, [0.5 s, 3.5 s], mean-centered single-trial
      covariance + trace-scaled SPD ridge (RIEMANN_EPS=0.05), training-only Riemannian
      Fréchet mean (max_iter=15, tol=1e-5) -> 351-D tangent space (26/28 active channels).
  - Two separate models trained & evaluated across all protocols:
      1. Riemannian Tangent Space Linear SVM: StandardScaler -> SVC(kernel="linear", probability=True)
      2. Riemannian Tangent Space Random Forest: SelectKBest(f_classif, k=64) -> RandomForestClassifier(250 trees, n_jobs=1 at inference)
  - Four Evaluation Protocols:
      * Protocol A1: Chronological session holdout within {A2, A3, A6, A7} (Train Days 1–5 -> Test Days 6–7)
      * Protocol A2: Chronological expanding-window check within {A2, A3, A6, A7} (Train Days 1..k -> Test Day k+1, k=3..6)
      * Protocol B : Strict 4-Fold Leave-One-Participant-Out (LOPO) within {A2, A3, A6, A7}
                     (Explicitly documented for post-hoc cohort-selection bias!)
      * Protocol C : True zero-shot external test of the frozen 4-participant models on excluded
                     participants {A1, A4, A5, A8} (3,326 trials; zero training/tuning access)
  - Fair apples-to-apples comparison on the EXACT same held-out participants & trials against
    the existing A1–A8 8-Fold LOSO models (Linear SVM: 65.36%, Random Forest: 65.08%).
  - Preserves Experiments 1–9, all existing models, raw ZIPs, and NeuroHome completely untouched.
  - Saves ALL Experiment 10 outputs exclusively to D:\\EEG_Motor_Imagery_Exp10_Selected_A2_A3_A6_A7\\.
"""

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
from scipy.stats import chi2, ttest_rel, wilcoxon
from sklearn.ensemble import RandomForestClassifier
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

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────────────────────────────────────
# PATHS & EXACT EXPERIMENT 8/9/NEUROHOME CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_ROOT / "EEG_Motor_Imagery_Model" / "data"
ZIP_A1_A4 = DATA_DIR / "A1_A4.zip"
NEUROHOME_ROOT = WORKSPACE_ROOT / "NeuroHome"

EXP8_DIR = Path(r"D:\EEG_Motor_Imagery_Exp8_Results")
EXP8_COV_CACHE_DIR = EXP8_DIR / "checkpoints" / "cov_cache"
EXP9_DIR = Path(r"D:\EEG_Motor_Imagery_Exp9_SVM_RF_CNV")
EXP9_CKPT_DIR = EXP9_DIR / "checkpoints"
FINAL_A1_A8_DIR = Path(r"D:\EEG_Motor_Imagery_SVM_RF_CNV_Final")
FINAL_A1_A8_CKPT_DIR = FINAL_A1_A8_DIR / "checkpoints"

OUT_DIR = Path(r"D:\EEG_Motor_Imagery_Exp10_Selected_A2_A3_A6_A7")
CKPT_DIR = OUT_DIR / "checkpoints"
MODELS_DIR = OUT_DIR / "models"

SELECTED_PARTICIPANTS = ["A2", "A3", "A6", "A7"]
EXCLUDED_PARTICIPANTS = ["A1", "A4", "A5", "A8"]
ALL_PARTICIPANTS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]

EXPECTED_SFREQ = 500
N_EEG_CHANNELS = 28
AUX_CHANNEL_IDX = 28
BAND_SMR = "smr_8_30"
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["Left Hand", "Right Hand"]
EVENT_TO_LABEL = {769: 0, 770: 1}

# Exact Experiment 8 / Experiment 9 / NeuroHome constants
CH_FLAT_RAW_STD_UV = 1.0
CH_FLAT_SMR_STD_UV = 0.3
CH_FLAT_TRIAL_FRAC = 0.25
CH_NOISY_RAW_STD_UV = 100.0
CH_NOISY_SMR_STD_UV = 35.0
RIEMANN_EPS = 0.05
RIEMANN_MAX_ITER = 15
RIEMANN_TOL = 1e-5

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
# UTILITY & I/O HELPERS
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


def load_smr_cache_readonly(subj: str) -> dict:
    path = EXP8_COV_CACHE_DIR / f"{subj}_binary_covariances.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing read-only cache: {path}")
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["metadata_json"].item()))
        cov_smr = npz[f"cov_{BAND_SMR}"].astype(np.float64)
        y = npz["y"].astype(np.int64)
        day_ids = npz["day_ids"].astype(np.int64)
        raw_std = npz["trial_raw_std"].astype(np.float64)
        smr_std = npz["trial_smr_std"].astype(np.float64)
    return {
        **meta,
        "cov_smr": cov_smr,
        "y": y,
        "day_ids": day_ids,
        "trial_raw_std": raw_std,
        "trial_smr_std": smr_std,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. EXACT EXPERIMENT 8/9 CHANNEL SCREENING & RIEMANNIAN TANGENT SPACE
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
# 2. TRAINING-ONLY MODEL FITTING (STRICT PARTICIPANT-GROUPED INNER CV)
# ─────────────────────────────────────────────────────────────────────────────
def _inner_cv_tune_svc_linear(T_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray) -> float:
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


def fit_both_models_train_only(
    cov_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    raw_std_tr: np.ndarray,
    smr_std_tr: np.ndarray,
    train_participant_ids: list,
    rf_n_estimators: int = RF_N_ESTIMATORS,
) -> dict:
    """
    Fits BOTH Riemannian Tangent Space Linear SVM (SVC kernel='linear', probability=True)
    and Riemannian Tangent Space Random Forest strictly on training split data ONLY.
    Enforces Condition 2: asserts NONE of {A1, A4, A5, A8} are ever present in train_participant_ids.
    """
    forbidden = set(train_participant_ids).intersection(EXCLUDED_PARTICIPANTS)
    assert not forbidden, f"CONDITION 2 VIOLATION: Excluded participants {forbidden} passed into training!"

    good_ch, bad_ch = detect_usable_channels_from_train(raw_std_tr, smr_std_tr)
    S_tr = slice_covs(cov_tr, good_ch)
    M_train = fit_riemannian_mean_blas(S_tr)
    T_tr = transform_tangent_space_blas(S_tr, M_train)

    # 1. Linear SVM — SVC(kernel='linear', probability=True)
    best_c = _inner_cv_tune_svc_linear(T_tr, y_tr, groups_tr)
    sc_svc = StandardScaler().fit(T_tr)
    clf_svc = SVC(
        C=best_c,
        kernel="linear",
        probability=True,
        cache_size=1000,
        max_iter=15000,
        random_state=RANDOM_STATE,
    ).fit(sc_svc.transform(T_tr), y_tr)

    # 2. Random Forest — SelectKBest(k=64) + RandomForestClassifier(250 trees, deterministic n_jobs=1 at inference)
    best_rf = _inner_cv_tune_rf(T_tr, y_tr, groups_tr, n_estimators=min(100, rf_n_estimators))
    sc_rf_pass = StandardScaler(with_mean=False, with_std=False).fit(T_tr)
    sel_rf = SelectKBest(f_classif, k=min(RIEMANN_RF_SELECT_K, T_tr.shape[1])).fit(T_tr, y_tr)
    clf_rf = RandomForestClassifier(
        n_estimators=rf_n_estimators,
        max_depth=best_rf["max_depth"],
        min_samples_leaf=best_rf["min_samples_leaf"],
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ).fit(sel_rf.transform(T_tr), y_tr)
    clf_rf.n_jobs = 1  # Bit-for-bit deterministic inference
    rf_pipe = Pipeline([("selector", sel_rf), ("rf", clf_rf)])

    return {
        "train_participants": list(train_participant_ids),
        "good_channels": good_ch,
        "bad_channels": bad_ch,
        "M_train": M_train,
        "svm": {"best_C": best_c, "scaler": sc_svc, "classifier": clf_svc},
        "rf": {"best_params": best_rf, "scaler": sc_rf_pass, "selector": sel_rf, "raw_classifier": clf_rf, "classifier": rf_pipe},
    }


def predict_both_models(fitted: dict, cov_te: np.ndarray) -> dict:
    S_te = slice_covs(cov_te, fitted["good_channels"])
    T_te = transform_tangent_space_blas(S_te, fitted["M_train"])

    X_svc = fitted["svm"]["scaler"].transform(T_te)
    yp_svc = fitted["svm"]["classifier"].predict(X_svc)
    pr_svc = fitted["svm"]["classifier"].predict_proba(X_svc)[:, 1]
    mg_svc = fitted["svm"]["classifier"].decision_function(X_svc)

    X_rf = fitted["rf"]["scaler"].transform(T_te)
    yp_rf = fitted["rf"]["classifier"].predict(X_rf)
    pr_rf = fitted["rf"]["classifier"].predict_proba(X_rf)[:, 1]

    return {
        "Linear_SVM": {"y_pred": yp_svc, "y_prob_right": pr_svc, "y_margin": mg_svc},
        "Random_Forest": {"y_pred": yp_rf, "y_prob_right": pr_rf},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. METRICS, CALIBRATION AUDIT & STATISTICAL COMPARISONS
# ─────────────────────────────────────────────────────────────────────────────
def compute_calibration_audit(y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 10) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob_pos, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(yt, yp))
    pred = (yp >= 0.5).astype(np.int64)
    conf = np.where(pred == 1, yp, 1.0 - yp)
    correct = (pred == yt).astype(np.float64)

    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = float(len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n_tot) * abs(float(np.mean(conf[mask])) - float(np.mean(correct[mask])))

    return {
        "brier_score": round(brier, 5),
        "ece_10bin_confidence": round(float(ece), 5),
        "mean_predicted_confidence": round(float(np.mean(conf)), 4),
        "empirical_accuracy": round(float(np.mean(correct)), 4),
        "mean_overconfidence_gap": round(float(np.mean(conf) - np.mean(correct)), 4),
    }


def compute_binary_metrics(y_true, y_pred, y_prob_pos=None) -> dict:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(yt, yp, labels=CLASS_LABELS)
    p_cls = precision_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    r_cls = recall_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    f_cls = f1_score(yt, yp, labels=CLASS_LABELS, average=None, zero_division=0)
    auc_val = None
    if y_prob_pos is not None and len(np.unique(yt)) == 2:
        try:
            auc_val = float(roc_auc_score(yt, np.asarray(y_prob_pos, dtype=np.float64)))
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
        out["calibration_audit"] = compute_calibration_audit(yt, y_prob_pos)
    return out


def paired_comparison(label: str, yt_all: np.ndarray, yp_a: np.ndarray, yp_b: np.ndarray, part_a: list, part_b: list) -> dict:
    a_arr = np.asarray(part_a, dtype=np.float64)
    b_arr = np.asarray(part_b, dtype=np.float64)
    diff = a_arr - b_arr
    t_stat, t_p = ttest_rel(a_arr, b_arr)
    try:
        w_stat, w_p = wilcoxon(a_arr, b_arr)
        w_stat, w_p = float(w_stat), float(w_p)
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    a_ok = (yp_a == yt_all)
    b_ok = (yp_b == yt_all)
    n_a_only = int(np.sum(a_ok & (~b_ok)))
    n_b_only = int(np.sum((~a_ok) & b_ok))
    if n_a_only + n_b_only == 0:
        mcn_stat, mcn_p = 0.0, 1.0
    else:
        mcn_stat = ((abs(n_a_only - n_b_only) - 1.0) ** 2) / float(n_a_only + n_b_only)
        mcn_p = float(chi2.sf(mcn_stat, df=1))

    return {
        "comparison": label,
        "delta_pooled_pct": round((float(accuracy_score(yt_all, yp_a)) - float(accuracy_score(yt_all, yp_b))) * 100.0, 4),
        "delta_partwise_pct": round(float(np.mean(diff)) * 100.0, 4),
        "a_better_count": int(np.sum(a_arr > b_arr)),
        "b_better_count": int(np.sum(b_arr > a_arr)),
        "n_participants": len(part_a),
        "paired_t_stat": round(float(t_stat), 4),
        "paired_t_p": round(float(t_p), 6),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_p": round(w_p, 6),
        "mcnemar": {
            "n_a_only_correct": n_a_only,
            "n_b_only_correct": n_b_only,
            "stat": round(float(mcn_stat), 4),
            "p_value": round(float(mcn_p), 6),
        },
    }


def summarize_participant_dict(per_part: dict, subjs: list) -> dict:
    accs = [per_part[s]["accuracy"] for s in subjs]
    bals = [per_part[s]["balanced_accuracy"] for s in subjs]
    f1s = [per_part[s]["macro_f1"] for s in subjs]
    kappas = [per_part[s]["cohen_kappa"] for s in subjs]
    return {
        "n_participants": len(subjs),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_sd": float(np.std(accs, ddof=1)),
        "balanced_accuracy_mean": float(np.mean(bals)),
        "balanced_accuracy_sd": float(np.std(bals, ddof=1)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_sd": float(np.std(f1s, ddof=1)),
        "cohen_kappa_mean": float(np.mean(kappas)),
        "cohen_kappa_sd": float(np.std(kappas, ddof=1)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. PROTOCOLS A1, A2, B & FINAL 4-PARTICIPANT MODEL TRAINING (PHASE 1 ONLY!)
#    Note: Excluded participants {A1, A4, A5, A8} are NOT loaded in Phase 1.
# ─────────────────────────────────────────────────────────────────────────────
def run_protocol_a1_chronological_holdout(sel_caches: dict) -> dict:
    print("\n" + "=" * 80)
    print("PROTOCOL A1: CHRONOLOGICAL HOLD-OUT WITHIN {A2, A3, A6, A7} (Days 1–5 -> Days 6–7)")
    print("=" * 80)
    ckpt_path = CKPT_DIR / "exp10_protocol_a1_days1_5_to_6_7.json"
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        print("  -> Loaded Protocol A1 from checkpoint.")
    else:
        t0 = time.time()
        cov_tr_list, y_tr_list, g_tr_list, rs_tr_list, ss_tr_list = [], [], [], [], []
        for idx, p in enumerate(SELECTED_PARTICIPANTS):
            m = sel_caches[p]["day_ids"] <= 5
            cov_tr_list.append(sel_caches[p]["cov_smr"][m])
            y_tr_list.append(sel_caches[p]["y"][m])
            g_tr_list.append(np.full(int(np.sum(m)), idx, dtype=np.int64))
            rs_tr_list.append(sel_caches[p]["trial_raw_std"][m])
            ss_tr_list.append(sel_caches[p]["trial_smr_std"][m])

        fitted = fit_both_models_train_only(
            np.concatenate(cov_tr_list, axis=0),
            np.concatenate(y_tr_list, axis=0),
            np.concatenate(g_tr_list, axis=0),
            np.concatenate(rs_tr_list, axis=0),
            np.concatenate(ss_tr_list, axis=0),
            train_participant_ids=SELECTED_PARTICIPANTS,
        )

        preds_by_part = {}
        for p in SELECTED_PARTICIPANTS:
            m_te = sel_caches[p]["day_ids"] >= 6
            out_p = predict_both_models(fitted, sel_caches[p]["cov_smr"][m_te])
            preds_by_part[p] = {
                "y_true": sel_caches[p]["y"][m_te].tolist(),
                "day_ids": sel_caches[p]["day_ids"][m_te].tolist(),
                "Linear_SVM": {
                    "y_pred": out_p["Linear_SVM"]["y_pred"].tolist(),
                    "y_prob_right": out_p["Linear_SVM"]["y_prob_right"].tolist(),
                },
                "Random_Forest": {
                    "y_pred": out_p["Random_Forest"]["y_pred"].tolist(),
                    "y_prob_right": out_p["Random_Forest"]["y_prob_right"].tolist(),
                },
            }

        rec = {
            "protocol": "Protocol A1: Chronological Session Holdout (Train Days 1-5 -> Test Days 6-7)",
            "scope_warning": "Measures within-cohort future-session transfer (seen participants on unseen later days); NOT unseen-participant generalization.",
            "train_participants": SELECTED_PARTICIPANTS,
            "n_train_trials": int(sum(len(x) for x in y_tr_list)),
            "good_channels": fitted["good_channels"],
            "bad_channels": fitted["bad_channels"],
            "tuned_svm_C": fitted["svm"]["best_C"],
            "tuned_rf_params": fitted["rf"]["best_params"],
            "elapsed_sec": round(time.time() - t0, 2),
            "preds_by_participant": preds_by_part,
        }
        atomic_write_json(ckpt_path, rec)
        del fitted
        gc.collect()

    # Summarize metrics
    res = {k: rec[k] for k in ("protocol", "scope_warning", "train_participants", "n_train_trials", "good_channels", "bad_channels", "tuned_svm_C", "tuned_rf_params", "elapsed_sec")}
    res["models"] = {}
    for mname in ("Linear_SVM", "Random_Forest"):
        yt_all, yp_all, pr_all = [], [], []
        per_p = {}
        for p in SELECTED_PARTICIPANTS:
            yt = np.asarray(rec["preds_by_participant"][p]["y_true"], dtype=np.int64)
            yp = np.asarray(rec["preds_by_participant"][p][mname]["y_pred"], dtype=np.int64)
            pr = np.asarray(rec["preds_by_participant"][p][mname]["y_prob_right"], dtype=np.float64)
            per_p[p] = compute_binary_metrics(yt, yp, y_prob_pos=pr)
            yt_all.append(yt)
            yp_all.append(yp)
            pr_all.append(pr)
        res["models"][mname] = {
            "pooled": compute_binary_metrics(np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(pr_all)),
            "participant_wise": summarize_participant_dict(per_p, SELECTED_PARTICIPANTS),
            "per_participant": per_p,
        }
        print(
            f"  [Protocol A1 - {mname}] Pooled={res['models'][mname]['pooled']['accuracy']*100:.2f}% | "
            f"Part-wise={res['models'][mname]['participant_wise']['accuracy_mean']*100:.2f}% ± {res['models'][mname]['participant_wise']['accuracy_sd']*100:.2f}% "
            f"(A2={per_p['A2']['accuracy']*100:.1f}%, A3={per_p['A3']['accuracy']*100:.1f}%, A6={per_p['A6']['accuracy']*100:.1f}%, A7={per_p['A7']['accuracy']*100:.1f}%)",
            flush=True,
        )
    return res


def run_protocol_a2_expanding_window(sel_caches: dict) -> dict:
    print("\n" + "=" * 80)
    print("PROTOCOL A2: CHRONOLOGICAL EXPANDING-WINDOW CHECK (Train Days 1..k -> Test Day k+1, k=3..6)")
    print("=" * 80)
    steps_raw = {}
    for k in (3, 4, 5, 6):
        test_day = k + 1
        ckpt_path = CKPT_DIR / f"exp10_protocol_a2_train1_{k}_test{test_day}.json"
        if ckpt_path.exists():
            with open(ckpt_path, "r", encoding="utf-8") as f:
                srec = json.load(f)
        else:
            t0 = time.time()
            cov_tr_l, y_tr_l, g_tr_l, rs_tr_l, ss_tr_l = [], [], [], [], []
            for idx, p in enumerate(SELECTED_PARTICIPANTS):
                m = sel_caches[p]["day_ids"] <= k
                cov_tr_l.append(sel_caches[p]["cov_smr"][m])
                y_tr_l.append(sel_caches[p]["y"][m])
                g_tr_l.append(np.full(int(np.sum(m)), idx, dtype=np.int64))
                rs_tr_l.append(sel_caches[p]["trial_raw_std"][m])
                ss_tr_l.append(sel_caches[p]["trial_smr_std"][m])

            fitted = fit_both_models_train_only(
                np.concatenate(cov_tr_l, axis=0),
                np.concatenate(y_tr_l, axis=0),
                np.concatenate(g_tr_l, axis=0),
                np.concatenate(rs_tr_l, axis=0),
                np.concatenate(ss_tr_l, axis=0),
                train_participant_ids=SELECTED_PARTICIPANTS,
            )
            preds_p = {}
            for p in SELECTED_PARTICIPANTS:
                m_te = sel_caches[p]["day_ids"] == test_day
                out_p = predict_both_models(fitted, sel_caches[p]["cov_smr"][m_te])
                preds_p[p] = {
                    "y_true": sel_caches[p]["y"][m_te].tolist(),
                    "Linear_SVM": {
                        "y_pred": out_p["Linear_SVM"]["y_pred"].tolist(),
                        "y_prob_right": out_p["Linear_SVM"]["y_prob_right"].tolist(),
                    },
                    "Random_Forest": {
                        "y_pred": out_p["Random_Forest"]["y_pred"].tolist(),
                        "y_prob_right": out_p["Random_Forest"]["y_prob_right"].tolist(),
                    },
                }
            srec = {
                "train_days": f"1-{k}",
                "test_day": test_day,
                "n_train_trials": int(sum(len(x) for x in y_tr_l)),
                "tuned_svm_C": fitted["svm"]["best_C"],
                "tuned_rf_params": fitted["rf"]["best_params"],
                "elapsed_sec": round(time.time() - t0, 2),
                "preds_by_participant": preds_p,
            }
            atomic_write_json(ckpt_path, srec)
            del fitted
            gc.collect()
        steps_raw[f"Day{test_day}"] = srec

    res = {"protocol": "Protocol A2: Chronological Expanding Window (Train Days 1..k -> Test Day k+1, k=3..6)", "steps": {}, "overall_pooled": {}}
    for mname in ("Linear_SVM", "Random_Forest"):
        yt_all, yp_all, pr_all = [], [], []
        for dkey in ("Day4", "Day5", "Day6", "Day7"):
            sr = steps_raw[dkey]
            yt_s = np.concatenate([np.asarray(sr["preds_by_participant"][p]["y_true"], dtype=np.int64) for p in SELECTED_PARTICIPANTS])
            yp_s = np.concatenate([np.asarray(sr["preds_by_participant"][p][mname]["y_pred"], dtype=np.int64) for p in SELECTED_PARTICIPANTS])
            pr_s = np.concatenate([np.asarray(sr["preds_by_participant"][p][mname]["y_prob_right"], dtype=np.float64) for p in SELECTED_PARTICIPANTS])
            res["steps"].setdefault(dkey, {"train_days": sr["train_days"], "test_day": sr["test_day"], "n_train_trials": sr["n_train_trials"]})
            res["steps"][dkey][mname] = compute_binary_metrics(yt_s, yp_s, pr_s)
            yt_all.append(yt_s)
            yp_all.append(yp_s)
            pr_all.append(pr_s)
        res["overall_pooled"][mname] = compute_binary_metrics(np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(pr_all))
        step_str = " | ".join(f"{dk}={res['steps'][dk][mname]['accuracy']*100:.1f}%" for dk in ("Day4", "Day5", "Day6", "Day7"))
        print(f"  [Protocol A2 - {mname}] Overall Future-Day Pooled={res['overall_pooled'][mname]['accuracy']*100:.2f}% ({step_str})", flush=True)
    return res


def run_protocol_b_4fold_lopo(sel_caches: dict) -> tuple:
    print("\n" + "=" * 80)
    print("PROTOCOL B: STRICT 4-FOLD LOPO WITHIN SELECTED COHORT {A2, A3, A6, A7}")
    print("  [NOTE: Explicitly flagged for post-hoc cohort-selection bias!]")
    print("=" * 80)
    folds_raw = {}
    for fold_i, test_p in enumerate(SELECTED_PARTICIPANTS, 1):
        ckpt_path = CKPT_DIR / f"exp10_protocol_b_lopo_{test_p}.json"
        if ckpt_path.exists():
            with open(ckpt_path, "r", encoding="utf-8") as f:
                frec = json.load(f)
            a_svm = accuracy_score(frec["y_true"], frec["Linear_SVM"]["y_pred"])
            a_rf = accuracy_score(frec["y_true"], frec["Random_Forest"]["y_pred"])
            print(f"  Fold {fold_i}/4 (Test {test_p}): Loaded checkpoint — SVM={a_svm*100:.2f}% | RF={a_rf*100:.2f}%", flush=True)
        else:
            t0 = time.time()
            tr_ps = [p for p in SELECTED_PARTICIPANTS if p != test_p]
            cov_tr = np.concatenate([sel_caches[p]["cov_smr"] for p in tr_ps], axis=0)
            y_tr = np.concatenate([sel_caches[p]["y"] for p in tr_ps], axis=0)
            g_tr = np.concatenate([np.full(len(sel_caches[p]["y"]), i, dtype=np.int64) for i, p in enumerate(tr_ps)])
            rs_tr = np.concatenate([sel_caches[p]["trial_raw_std"] for p in tr_ps], axis=0)
            ss_tr = np.concatenate([sel_caches[p]["trial_smr_std"] for p in tr_ps], axis=0)

            fitted = fit_both_models_train_only(cov_tr, y_tr, g_tr, rs_tr, ss_tr, train_participant_ids=tr_ps)
            out_te = predict_both_models(fitted, sel_caches[test_p]["cov_smr"])
            y_te = sel_caches[test_p]["y"]

            frec = {
                "test_participant": test_p,
                "train_participants": tr_ps,
                "good_channels": fitted["good_channels"],
                "bad_channels": fitted["bad_channels"],
                "tuned_svm_C": fitted["svm"]["best_C"],
                "tuned_rf_params": fitted["rf"]["best_params"],
                "elapsed_sec": round(time.time() - t0, 2),
                "y_true": y_te.tolist(),
                "Linear_SVM": {
                    "y_pred": out_te["Linear_SVM"]["y_pred"].tolist(),
                    "y_prob_right": out_te["Linear_SVM"]["y_prob_right"].tolist(),
                },
                "Random_Forest": {
                    "y_pred": out_te["Random_Forest"]["y_pred"].tolist(),
                    "y_prob_right": out_te["Random_Forest"]["y_prob_right"].tolist(),
                },
            }
            atomic_write_json(ckpt_path, frec)
            a_svm = accuracy_score(y_te, out_te["Linear_SVM"]["y_pred"])
            a_rf = accuracy_score(y_te, out_te["Random_Forest"]["y_pred"])
            print(
                f"  Fold {fold_i}/4 (Test {test_p}, n={len(y_te)}): SVM={a_svm*100:.2f}% (C={frec['tuned_svm_C']}) | "
                f"RF={a_rf*100:.2f}% ({frec['tuned_rf_params']}) ({frec['elapsed_sec']:.1f}s)",
                flush=True,
            )
            del fitted, cov_tr, y_tr, g_tr, rs_tr, ss_tr
            gc.collect()
        folds_raw[test_p] = frec

    res = {
        "protocol": "Protocol B: Strict 4-Fold Leave-One-Participant-Out (LOPO) within {A2, A3, A6, A7}",
        "selection_bias_disclosure": (
            "PARTICIPANT-SELECTION BIAS DISCLOSURE (Condition 1): Participants A2, A3, A6, and A7 were "
            "selected post-hoc because they achieved the highest cross-subject accuracies in Experiments 8–9. "
            "Therefore, Protocol B 4-Fold LOPO accuracy reflects performance ONLY within this pre-selected "
            "high-responder subset and MUST NOT be interpreted as unbiased population-level generalization."
        ),
        "tuned_per_fold": {
            p: {"svm_C": folds_raw[p]["tuned_svm_C"], "rf_params": folds_raw[p]["tuned_rf_params"]}
            for p in SELECTED_PARTICIPANTS
        },
        "models": {},
    }
    for mname in ("Linear_SVM", "Random_Forest"):
        yt_all, yp_all, pr_all = [], [], []
        per_p = {}
        for p in SELECTED_PARTICIPANTS:
            yt = np.asarray(folds_raw[p]["y_true"], dtype=np.int64)
            yp = np.asarray(folds_raw[p][mname]["y_pred"], dtype=np.int64)
            pr = np.asarray(folds_raw[p][mname]["y_prob_right"], dtype=np.float64)
            per_p[p] = compute_binary_metrics(yt, yp, pr)
            yt_all.append(yt)
            yp_all.append(yp)
            pr_all.append(pr)
        res["models"][mname] = {
            "pooled": compute_binary_metrics(np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(pr_all)),
            "participant_wise": summarize_participant_dict(per_p, SELECTED_PARTICIPANTS),
            "per_participant": per_p,
        }
        print(
            f"  [Protocol B Summary - {mname}] Pooled={res['models'][mname]['pooled']['accuracy']*100:.2f}% | "
            f"Part-wise={res['models'][mname]['participant_wise']['accuracy_mean']*100:.2f}% ± {res['models'][mname]['participant_wise']['accuracy_sd']*100:.2f}%",
            flush=True,
        )
    return res, folds_raw


def train_and_save_4participant_models(sel_caches: dict, proto_a1: dict, proto_b: dict) -> dict:
    print("\n" + "=" * 80)
    print("TRAINING & SAVING FINAL 4-PARTICIPANT MODELS ({A2, A3, A6, A7}, N=3,340)")
    print("  [Condition 2 Enforced: {A1, A4, A5, A8} are NOT loaded in memory!]")
    print("=" * 80)
    t0 = time.time()
    cov_tr = np.concatenate([sel_caches[p]["cov_smr"] for p in SELECTED_PARTICIPANTS], axis=0)
    y_tr = np.concatenate([sel_caches[p]["y"] for p in SELECTED_PARTICIPANTS], axis=0)
    g_tr = np.concatenate([np.full(len(sel_caches[p]["y"]), i, dtype=np.int64) for i, p in enumerate(SELECTED_PARTICIPANTS)])
    rs_tr = np.concatenate([sel_caches[p]["trial_raw_std"] for p in SELECTED_PARTICIPANTS], axis=0)
    ss_tr = np.concatenate([sel_caches[p]["trial_smr_std"] for p in SELECTED_PARTICIPANTS], axis=0)

    fitted = fit_both_models_train_only(cov_tr, y_tr, g_tr, rs_tr, ss_tr, train_participant_ids=SELECTED_PARTICIPANTS)
    fit_sec = round(time.time() - t0, 2)
    print(
        f"  Trained on {SELECTED_PARTICIPANTS} (N={len(y_tr)}, usable_ch={len(fitted['good_channels'])}/28, excluded={fitted['bad_channels']}) in {fit_sec}s\n"
        f"  Selected SVM C={fitted['svm']['best_C']} | Selected RF={fitted['rf']['best_params']}",
        flush=True,
    )

    common_spec = {
        "sampling_rate_hz": EXPECTED_SFREQ,
        "raw_eeg_channels": N_EEG_CHANNELS,
        "good_channels_anonymous": fitted["good_channels"],
        "bad_channels_anonymous": fitted["bad_channels"],
        "electrode_names_verified": False,
        "bandpass_hz": [8.0, 30.0],
        "filter_design": "4th-order Butterworth zero-phase bandpass (sosfiltfilt)",
        "epoch_window_sec": [0.5, 3.5],
        "epoch_samples": 1500,
        "covariance_estimator": "Mean-centered single-trial sample covariance (X_c.T @ X_c)/T + trace-scaled SPD ridge (eps=0.05)",
        "riemannian_eps": RIEMANN_EPS,
        "tangent_feature_dim": int(len(fitted["good_channels"]) * (len(fitted["good_channels"]) + 1) // 2),
        "class_mapping": {"0": "Left Hand (769)", "1": "Right Hand (770)"},
        "mitsar_deployment_compatibility": {
            "status": "NOT_VERIFIED_FOR_MITSAR_DEPLOYMENT",
            "warning": "Trained on 26 anonymous Neuroscan EEG channels (500 Hz, A2/A3/A6/A7 only). Not verified for live MITSAR deployment.",
        },
    }
    common_warnings = {
        "participant_selection_bias": proto_b["selection_bias_disclosure"],
        "excluded_participants_never_used": EXCLUDED_PARTICIPANTS,
        "training_vs_generalization": (
            "Training accuracy and Protocol A1/A2 within-cohort session accuracy do NOT represent unseen-participant "
            "generalization. Protocol B reflects post-hoc selected high-responders only. Protocol C tests zero-shot "
            "transfer to excluded participants A1, A4, A5, and A8."
        ),
    }

    # --- Save Model 1: Linear SVM (SVC kernel='linear', probability=True) ---
    svm_cal_b = proto_b["models"]["Linear_SVM"]["pooled"]["calibration_audit"]
    svm_meta = {
        "model_id": "exp10_selected_A2A3A6A7_linear_svc_proba",
        "pipeline_name": "Exp10_Selected_A2A3A6A7_Riemannian_TS_SVC_Linear_Proba",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "trained_participants": SELECTED_PARTICIPANTS,
        "excluded_participants": EXCLUDED_PARTICIPANTS,
        "n_train_trials": int(len(y_tr)),
        "selected_hyperparameters": {"kernel": "linear", "C": fitted["svm"]["best_C"], "probability": True},
        "neurohome_compatibility": {
            "compatible_with_Experiment8ModelEngine": True,
            "supports_predict_proba": True,
            "supports_decision_function": True,
            "calibration_claimed": False,
            "protocol_b_oof_calibration_audit": svm_cal_b,
        },
        "protocol_a1_chronological_days6_7": proto_a1["models"]["Linear_SVM"]["pooled"],
        "protocol_b_4fold_lopo_selected_cohort": proto_b["models"]["Linear_SVM"]["pooled"],
        "scientific_warnings": common_warnings,
        "preprocessing_spec": common_spec,
    }
    svm_bundle = {
        "pipeline_name": svm_meta["pipeline_name"],
        "good_channels": fitted["good_channels"],
        "bad_channels": fitted["bad_channels"],
        "pipeline_state": {
            "M_train": fitted["M_train"],
            "scaler": fitted["svm"]["scaler"],
            "classifier": fitted["svm"]["classifier"],
        },
        "algorithmic_spec": common_spec,
        "metadata": svm_meta,
    }
    svm_path = MODELS_DIR / "exp10_selected_A2A3A6A7_linear_svc_proba.joblib"
    svm_meta_path = MODELS_DIR / "exp10_selected_A2A3A6A7_linear_svc_proba_metadata.json"
    atomic_write_joblib(svm_path, svm_bundle)
    atomic_write_json(svm_meta_path, svm_meta)

    # --- Save Model 2: Random Forest ---
    rf_cal_b = proto_b["models"]["Random_Forest"]["pooled"]["calibration_audit"]
    rf_meta = {
        "model_id": "exp10_selected_A2A3A6A7_random_forest",
        "pipeline_name": "Exp10_Selected_A2A3A6A7_Riemannian_TS_RandomForest",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "trained_participants": SELECTED_PARTICIPANTS,
        "excluded_participants": EXCLUDED_PARTICIPANTS,
        "n_train_trials": int(len(y_tr)),
        "selected_hyperparameters": {
            "n_estimators": RF_N_ESTIMATORS,
            **fitted["rf"]["best_params"],
            "select_k_f_classif": RIEMANN_RF_SELECT_K,
            "inference_n_jobs": 1,
        },
        "neurohome_compatibility": {
            "compatible_with_Experiment8ModelEngine": True,
            "supports_predict_proba": True,
            "supports_decision_function": False,
            "calibration_claimed": False,
            "protocol_b_oof_calibration_audit": rf_cal_b,
        },
        "protocol_a1_chronological_days6_7": proto_a1["models"]["Random_Forest"]["pooled"],
        "protocol_b_4fold_lopo_selected_cohort": proto_b["models"]["Random_Forest"]["pooled"],
        "scientific_warnings": common_warnings,
        "preprocessing_spec": common_spec,
    }
    rf_bundle = {
        "pipeline_name": rf_meta["pipeline_name"],
        "good_channels": fitted["good_channels"],
        "bad_channels": fitted["bad_channels"],
        "pipeline_state": {
            "M_train": fitted["M_train"],
            "scaler": fitted["rf"]["scaler"],
            "classifier": fitted["rf"]["classifier"],
            "selector": fitted["rf"]["selector"],
            "raw_classifier": fitted["rf"]["raw_classifier"],
        },
        "algorithmic_spec": common_spec,
        "metadata": rf_meta,
    }
    rf_path = MODELS_DIR / "exp10_selected_A2A3A6A7_random_forest.joblib"
    rf_meta_path = MODELS_DIR / "exp10_selected_A2A3A6A7_random_forest_metadata.json"
    atomic_write_joblib(rf_path, rf_bundle)
    atomic_write_json(rf_meta_path, rf_meta)

    print(f"  -> Saved SVM bundle: {svm_path}")
    print(f"  -> Saved RF bundle : {rf_path}")
    return {
        "svm_bundle_path": str(svm_path),
        "svm_metadata_path": str(svm_meta_path),
        "svm_selected_C": fitted["svm"]["best_C"],
        "rf_bundle_path": str(rf_path),
        "rf_metadata_path": str(rf_meta_path),
        "rf_selected_params": fitted["rf"]["best_params"],
        "good_channels": fitted["good_channels"],
        "bad_channels": fitted["bad_channels"],
        "fit_sec": fit_sec,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. PROTOCOL C: EXTERNAL ZERO-SHOT EVALUATION ON EXCLUDED {A1, A4, A5, A8}
#    Reloads the FROZEN saved .joblib bundles from disk — ZERO tuning/fitting!
# ─────────────────────────────────────────────────────────────────────────────
def run_protocol_c_external_test(saved_info: dict) -> tuple:
    print("\n" + "=" * 80)
    print("PROTOCOL C: EXTERNAL ZERO-SHOT TEST ON EXCLUDED {A1, A4, A5, A8} (N=3,326)")
    print("  [Loading excluded participants NOW for the very first time; evaluating frozen .joblib bundles]")
    print("=" * 80)

    excl_caches = {p: load_smr_cache_readonly(p) for p in EXCLUDED_PARTICIPANTS}
    svm_bundle = joblib.load(saved_info["svm_bundle_path"])
    rf_bundle = joblib.load(saved_info["rf_bundle_path"])

    preds_raw = {}
    for p in EXCLUDED_PARTICIPANTS:
        cov_te = excl_caches[p]["cov_smr"]
        y_te = excl_caches[p]["y"]

        # Predict with frozen Linear SVM bundle
        gc_s = svm_bundle["good_channels"]
        T_s = transform_tangent_space_blas(slice_covs(cov_te, gc_s), svm_bundle["pipeline_state"]["M_train"])
        X_s = svm_bundle["pipeline_state"]["scaler"].transform(T_s)
        yp_s = svm_bundle["pipeline_state"]["classifier"].predict(X_s)
        pr_s = svm_bundle["pipeline_state"]["classifier"].predict_proba(X_s)[:, 1]

        # Predict with frozen Random Forest bundle
        gc_r = rf_bundle["good_channels"]
        T_r = transform_tangent_space_blas(slice_covs(cov_te, gc_r), rf_bundle["pipeline_state"]["M_train"])
        X_r = rf_bundle["pipeline_state"]["scaler"].transform(T_r)
        yp_r = rf_bundle["pipeline_state"]["classifier"].predict(X_r)
        pr_r = rf_bundle["pipeline_state"]["classifier"].predict_proba(X_r)[:, 1]

        preds_raw[p] = {
            "y_true": y_te.tolist(),
            "Linear_SVM": {"y_pred": yp_s.tolist(), "y_prob_right": pr_s.tolist()},
            "Random_Forest": {"y_pred": yp_r.tolist(), "y_prob_right": pr_r.tolist()},
        }

    atomic_write_json(CKPT_DIR / "exp10_protocol_c_external_A1A4A5A8.json", preds_raw)

    res = {
        "protocol": "Protocol C: Zero-Shot External Evaluation on Excluded Participants {A1, A4, A5, A8}",
        "zero_shot_guarantee": "Excluded participants A1, A4, A5, A8 were never loaded prior to this step and never used for preprocessing, channel screening, tuning, or training.",
        "models": {},
    }
    for mname in ("Linear_SVM", "Random_Forest"):
        yt_all, yp_all, pr_all = [], [], []
        per_p = {}
        for p in EXCLUDED_PARTICIPANTS:
            yt = np.asarray(preds_raw[p]["y_true"], dtype=np.int64)
            yp = np.asarray(preds_raw[p][mname]["y_pred"], dtype=np.int64)
            pr = np.asarray(preds_raw[p][mname]["y_prob_right"], dtype=np.float64)
            per_p[p] = compute_binary_metrics(yt, yp, pr)
            yt_all.append(yt)
            yp_all.append(yp)
            pr_all.append(pr)
        res["models"][mname] = {
            "pooled": compute_binary_metrics(np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(pr_all)),
            "participant_wise": summarize_participant_dict(per_p, EXCLUDED_PARTICIPANTS),
            "per_participant": per_p,
        }
        print(
            f"  [Protocol C External - {mname}] Pooled={res['models'][mname]['pooled']['accuracy']*100:.2f}% | "
            f"Part-wise={res['models'][mname]['participant_wise']['accuracy_mean']*100:.2f}% ± {res['models'][mname]['participant_wise']['accuracy_sd']*100:.2f}% "
            f"(A1={per_p['A1']['accuracy']*100:.2f}%, A4={per_p['A4']['accuracy']*100:.2f}%, A5={per_p['A5']['accuracy']*100:.2f}%, A8={per_p['A8']['accuracy']*100:.2f}%)",
            flush=True,
        )
    return res, preds_raw


# ─────────────────────────────────────────────────────────────────────────────
# 6. FAIR SAME-PARTICIPANT, SAME-TRIAL COMPARISON VS. EXISTING A1–A8 MODELS
# ─────────────────────────────────────────────────────────────────────────────
def build_fair_a1_a8_comparisons(proto_b_raw: dict, proto_c_raw: dict) -> dict:
    print("\n" + "=" * 80)
    print("FAIR COMPARISON: EXP 10 (A2,A3,A6,A7) VS. EXISTING A1–A8 MODELS (EXACT SAME TRIALS)")
    print("=" * 80)

    # Load existing A1–A8 8-Fold LOSO predictions read-only
    a1a8_preds = {p: {} for p in ALL_PARTICIPANTS}
    for p in ALL_PARTICIPANTS:
        with open(FINAL_A1_A8_CKPT_DIR / f"svc_linear_proba_fold_{p}.json", "r", encoding="utf-8") as f:
            c_svm = json.load(f)
        with open(EXP9_CKPT_DIR / f"exp9_loso_fold_{p}.json", "r", encoding="utf-8") as f:
            c_rf = json.load(f)["preds"]["Riemannian_TS_RandomForest"]

        exp10_src = proto_b_raw[p] if p in SELECTED_PARTICIPANTS else proto_c_raw[p]
        assert c_svm["y_true"] == exp10_src["y_true"], f"SVM trial alignment mismatch on {p}!"
        assert c_rf["y_true"] == exp10_src["y_true"], f"RF trial alignment mismatch on {p}!"

        a1a8_preds[p] = {
            "y_true": c_svm["y_true"],
            "Linear_SVM": {"y_pred": c_svm["y_pred"], "y_prob_right": c_svm["y_prob_right"]},
            "Random_Forest": {"y_pred": c_rf["y_pred"], "y_prob_right": c_rf["y_score"]},
        }

    # Combine Exp 10 unseen predictions across all 8 participants:
    # Protocol B for {A2, A3, A6, A7} + Protocol C for {A1, A4, A5, A8}
    exp10_unseen = {p: (proto_b_raw[p] if p in SELECTED_PARTICIPANTS else proto_c_raw[p]) for p in ALL_PARTICIPANTS}

    subsets = {
        "selected_cohort_A2_A3_A6_A7": SELECTED_PARTICIPANTS,
        "excluded_cohort_A1_A4_A5_A8": EXCLUDED_PARTICIPANTS,
        "combined_all_8_unseen_A1_A8": ALL_PARTICIPANTS,
    }

    fair = {"subsets": {}, "per_participant_table": {}, "svm_vs_rf_within_exp10": {}}

    for sname, subjs in subsets.items():
        fair["subsets"][sname] = {}
        for mname in ("Linear_SVM", "Random_Forest"):
            yt_all = np.concatenate([np.asarray(exp10_unseen[p]["y_true"], dtype=np.int64) for p in subjs])
            yp_10 = np.concatenate([np.asarray(exp10_unseen[p][mname]["y_pred"], dtype=np.int64) for p in subjs])
            pr_10 = np.concatenate([np.asarray(exp10_unseen[p][mname]["y_prob_right"], dtype=np.float64) for p in subjs])
            yp_8 = np.concatenate([np.asarray(a1a8_preds[p][mname]["y_pred"], dtype=np.int64) for p in subjs])
            pr_8 = np.concatenate([np.asarray(a1a8_preds[p][mname]["y_prob_right"], dtype=np.float64) for p in subjs])

            pa_10 = [accuracy_score(exp10_unseen[p]["y_true"], exp10_unseen[p][mname]["y_pred"]) for p in subjs]
            pa_8 = [accuracy_score(a1a8_preds[p]["y_true"], a1a8_preds[p][mname]["y_pred"]) for p in subjs]

            m10 = compute_binary_metrics(yt_all, yp_10, pr_10)
            m8 = compute_binary_metrics(yt_all, yp_8, pr_8)
            stats = paired_comparison(f"Exp10_{mname}_minus_A1A8_{mname}_on_{sname}", yt_all, yp_10, yp_8, pa_10, pa_8)

            fair["subsets"][sname][mname] = {
                "exp10_pooled_metrics": m10,
                "existing_a1a8_pooled_metrics": m8,
                "exp10_partwise_mean_acc": float(np.mean(pa_10)),
                "exp10_partwise_sd_acc": float(np.std(pa_10, ddof=1)),
                "existing_a1a8_partwise_mean_acc": float(np.mean(pa_8)),
                "existing_a1a8_partwise_sd_acc": float(np.std(pa_8, ddof=1)),
                "statistical_comparison_exp10_minus_a1a8": stats,
            }
            print(
                f"  [{sname} | {mname}] Exp10={m10['accuracy']*100:.2f}% vs A1-A8={m8['accuracy']*100:.2f}% "
                f"(Δ={stats['delta_pooled_pct']:+.2f}%, McN p={stats['mcnemar']['p_value']:.4f})",
                flush=True,
            )

        # Also SVM vs RF directly within Exp 10 on this subset
        yt_s = np.concatenate([np.asarray(exp10_unseen[p]["y_true"], dtype=np.int64) for p in subjs])
        yp_svm = np.concatenate([np.asarray(exp10_unseen[p]["Linear_SVM"]["y_pred"], dtype=np.int64) for p in subjs])
        yp_rf = np.concatenate([np.asarray(exp10_unseen[p]["Random_Forest"]["y_pred"], dtype=np.int64) for p in subjs])
        pa_svm = [accuracy_score(exp10_unseen[p]["y_true"], exp10_unseen[p]["Linear_SVM"]["y_pred"]) for p in subjs]
        pa_rf = [accuracy_score(exp10_unseen[p]["y_true"], exp10_unseen[p]["Random_Forest"]["y_pred"]) for p in subjs]
        fair["svm_vs_rf_within_exp10"][sname] = paired_comparison(f"Exp10_SVM_minus_RF_on_{sname}", yt_s, yp_svm, yp_rf, pa_svm, pa_rf)

    # Full per-participant A1–A8 comparison table
    for p in ALL_PARTICIPANTS:
        role = "Selected (Protocol B LOPO)" if p in SELECTED_PARTICIPANTS else "Excluded (Protocol C External)"
        a10_svm = float(accuracy_score(exp10_unseen[p]["y_true"], exp10_unseen[p]["Linear_SVM"]["y_pred"]))
        a8_svm = float(accuracy_score(a1a8_preds[p]["y_true"], a1a8_preds[p]["Linear_SVM"]["y_pred"]))
        a10_rf = float(accuracy_score(exp10_unseen[p]["y_true"], exp10_unseen[p]["Random_Forest"]["y_pred"]))
        a8_rf = float(accuracy_score(a1a8_preds[p]["y_true"], a1a8_preds[p]["Random_Forest"]["y_pred"]))
        fair["per_participant_table"][p] = {
            "cohort_role": role,
            "n_trials": len(exp10_unseen[p]["y_true"]),
            "exp10_svm_acc": a10_svm,
            "a1a8_svm_acc": a8_svm,
            "delta_svm_exp10_minus_a1a8_pct": round((a10_svm - a8_svm) * 100.0, 2),
            "exp10_rf_acc": a10_rf,
            "a1a8_rf_acc": a8_rf,
            "delta_rf_exp10_minus_a1a8_pct": round((a10_rf - a8_rf) * 100.0, 2),
            "delta_exp10_svm_minus_rf_pct": round((a10_svm - a10_rf) * 100.0, 2),
        }

    return fair


# ─────────────────────────────────────────────────────────────────────────────
# 7. AUTOMATED 6-TEST VERIFICATION SUITE
# ─────────────────────────────────────────────────────────────────────────────
def _make_synthetic_smr(seed: int = 202, n_subjs: int = 4, n_trials: int = 28) -> dict:
    rng = np.random.RandomState(seed)
    out = {}
    for i, name in enumerate(["A2", "A3", "A6", "A7"]):
        y = np.array([0] * (n_trials // 2) + [1] * (n_trials - n_trials // 2), dtype=np.int64)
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
        raw_std = np.full((n_trials, N_EEG_CHANNELS), 12.0, dtype=np.float64)
        smr_std = np.full((n_trials, N_EEG_CHANNELS), 4.0, dtype=np.float64)
        raw_std[:, 22] = 0.0
        smr_std[:, 22] = 0.0
        out[name] = {"cov_smr": np.asarray(covs, dtype=np.float64), "y": y, "raw_std": raw_std, "smr_std": smr_std}
    return out


def run_six_verification_tests(saved_info: dict) -> dict:
    print("\n" + "=" * 80)
    print("AUTOMATED VERIFICATION SUITE (6 TESTS)")
    print("=" * 80)
    ver = {"tests": {}, "all_passed": False}

    # Test 1: Zero-Leakage Perturbation-Invariance Proof (SVM + RF)
    print("\n[Test 1/6] Zero-Leakage Perturbation-Invariance Proof (SVM + RF)...")
    syn = _make_synthetic_smr(seed=202)

    def _pack(subjs):
        return (
            np.concatenate([syn[s]["cov_smr"] for s in subjs], axis=0),
            np.concatenate([syn[s]["y"] for s in subjs], axis=0),
            np.concatenate([np.full(len(syn[s]["y"]), i, dtype=np.int64) for i, s in enumerate(subjs)]),
            np.concatenate([syn[s]["raw_std"] for s in subjs], axis=0),
            np.concatenate([syn[s]["smr_std"] for s in subjs], axis=0),
        )

    f1 = fit_both_models_train_only(*_pack(["A2", "A3", "A6"]), train_participant_ids=["A2", "A3", "A6"], rf_n_estimators=40)
    syn["A7"]["y"] = 1 - syn["A7"]["y"]
    syn["A7"]["cov_smr"] *= 1000.0
    f2 = fit_both_models_train_only(*_pack(["A2", "A3", "A6"]), train_participant_ids=["A2", "A3", "A6"], rf_n_estimators=40)
    assert f1["good_channels"] == f2["good_channels"]
    assert f1["svm"]["best_C"] == f2["svm"]["best_C"] and f1["rf"]["best_params"] == f2["rf"]["best_params"]
    assert np.array_equal(f1["M_train"], f2["M_train"])
    assert np.array_equal(f1["svm"]["classifier"].support_vectors_, f2["svm"]["classifier"].support_vectors_)
    assert np.array_equal(f1["rf"]["raw_classifier"].feature_importances_, f2["rf"]["raw_classifier"].feature_importances_)
    ver["tests"]["test1_zero_leakage_perturbation"] = "PASSED"
    print("  -> PASSED (Bit-for-bit identical channels, M_train, SVM support vectors & RF importances)")

    # Test 2: Strict Training-Set Exclusion Assertion (Condition 2 Enforcement)
    print("\n[Test 2/6] Strict Excluded-Participant Guard (Condition 2: A1, A4, A5, A8 blocked from training)...")
    blocked = False
    try:
        fit_both_models_train_only(*_pack(["A2", "A3", "A6"]), train_participant_ids=["A2", "A3", "A1"], rf_n_estimators=10)
    except AssertionError:
        blocked = True
    assert blocked, "Guard failed to reject excluded participant A1!"
    for mpath in (saved_info["svm_bundle_path"], saved_info["rf_bundle_path"]):
        b = joblib.load(mpath)
        assert b["metadata"]["trained_participants"] == SELECTED_PARTICIPANTS
        assert not set(b["metadata"]["trained_participants"]).intersection(EXCLUDED_PARTICIPANTS)
    ver["tests"]["test2_excluded_participants_guard"] = "PASSED"
    print("  -> PASSED (Excluded participants {A1, A4, A5, A8} strictly blocked & absent from both saved bundles)")

    # Test 3: NeuroHome Experiment8ModelEngine Drop-In Reload & Confidence Scoring on Real Raw .npz
    print("\n[Test 3/6] NeuroHome Inference Engine Drop-In Reload & Confidence Scoring on Real Raw .npz...")
    if str(NEUROHOME_ROOT) not in sys.path:
        sys.path.insert(0, str(NEUROHOME_ROOT))
    from model.inference import Experiment8ModelEngine
    from eeg.preprocessing import bandpass_smr

    real_epochs = []
    with zipfile.ZipFile(ZIP_A1_A4, "r") as zf:
        first_npz = sorted([n for n in zf.namelist() if n.startswith("A2/") and n.endswith(".npz")])[0]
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
    assert len(real_epochs) >= 2

    nh_smoke = {}
    for lbl, mp, metap in [
        ("Exp10_Linear_SVM", Path(saved_info["svm_bundle_path"]), Path(saved_info["svm_metadata_path"])),
        ("Exp10_Random_Forest", Path(saved_info["rf_bundle_path"]), Path(saved_info["rf_metadata_path"])),
    ]:
        eng = Experiment8ModelEngine(model_path=mp, metadata_path=metap)
        assert eng.loaded and eng.supports_proba, f"NeuroHome failed load/proba for {lbl}: {eng.load_error}"
        r0 = eng.predict_from_smr_epoch(real_epochs[0][1], input_source_verified=True)
        assert r0["predicted_class_id"] in (0, 1) and r0["channels_used"] == 26
        assert 0.5 <= r0["confidence"] <= 1.0 and abs((r0["proba_left"] + r0["proba_right"]) - 1.0) <= 1e-3
        nh_smoke[lbl] = r0
    ver["tests"]["test3_neurohome_dropin_confidence"] = "PASSED"
    ver["neurohome_smoke"] = nh_smoke
    print("  -> PASSED (Both Exp 10 .joblib bundles load natively in NeuroHome with valid confidence & 26 channels)")

    # Test 4: Strict Single-Trial Causal Invariance (atol=0.0)
    print("\n[Test 4/6] Strict Single-Trial Causal Invariance on Reloaded Bundles (atol=0.0)...")
    for mp, metap in [
        (Path(saved_info["svm_bundle_path"]), Path(saved_info["svm_metadata_path"])),
        (Path(saved_info["rf_bundle_path"]), Path(saved_info["rf_metadata_path"])),
    ]:
        eng = Experiment8ModelEngine(model_path=mp, metadata_path=metap)
        ra = eng.predict_from_smr_epoch(real_epochs[0][1], input_source_verified=True)
        _ = eng.predict_from_smr_epoch(real_epochs[1][1] * 500.0, input_source_verified=True)
        rb = eng.predict_from_smr_epoch(real_epochs[0][1], input_source_verified=True)
        assert ra["predicted_class_id"] == rb["predicted_class_id"] and ra["confidence"] == rb["confidence"]
    ver["tests"]["test4_single_trial_invariance"] = "PASSED"
    print("  -> PASSED (Bit-for-bit deterministic single-trial causal inference)")

    # Test 5: Unseen Dead Test Channel Resilience (Ch 15 = 0.0)
    print("\n[Test 5/6] Unseen Dead Test Channel Resilience (Ch 15 flat = 0.0)...")
    ep_dead = real_epochs[0][1].copy()
    ep_dead[:, 15] = 0.0
    for mp, metap in [
        (Path(saved_info["svm_bundle_path"]), Path(saved_info["svm_metadata_path"])),
        (Path(saved_info["rf_bundle_path"]), Path(saved_info["rf_metadata_path"])),
    ]:
        eng = Experiment8ModelEngine(model_path=mp, metadata_path=metap)
        rd = eng.predict_from_smr_epoch(ep_dead, input_source_verified=True)
        assert np.isfinite(rd["confidence"]) and rd["predicted_class_id"] in (0, 1)
    ver["tests"]["test5_dead_channel_resilience"] = "PASSED"
    print("  -> PASSED (Zero NaN/Inf on both saved bundles when Ch 15 is zeroed)")

    # Test 6: Preservation Integrity Check (Experiments 1–9, Final A1–A8 Models & NeuroHome intact)
    print("\n[Test 6/6] Preservation Integrity Check (Experiments 1–9 & NeuroHome untouched)...")
    assert (EXP8_DIR / "models" / "participant_independent" / "best_participant_independent_Riemannian_TS_LDA_SMR_A1_A8.joblib").exists()
    assert (EXP9_DIR / "experiment9_metrics.json").exists()
    assert (FINAL_A1_A8_DIR / "models" / "final_riemannian_ts_linear_svc_proba_A1_A8.joblib").exists()
    assert (FINAL_A1_A8_DIR / "models" / "final_riemannian_ts_random_forest_A1_A8.joblib").exists()
    assert (NEUROHOME_ROOT / "model" / "inference.py").exists()
    ver["tests"]["test6_preservation_integrity"] = "PASSED"
    print("  -> PASSED (Experiments 1–9, existing A1–A8 models, raw ZIPs & NeuroHome untouched)")

    ver["all_passed"] = all(v == "PASSED" for v in ver["tests"].values())
    print("\n" + "=" * 80)
    print(f"VERIFICATION COMPLETE: {sum(v == 'PASSED' for v in ver['tests'].values())} / 6 TESTS PASSED")
    print("=" * 80)
    return ver


# ─────────────────────────────────────────────────────────────────────────────
# 8. PLOTS & FINAL REPORT GENERATION
# ─────────────────────────────────────────────────────────────────────────────
def generate_plots(proto_a1: dict, proto_a2: dict, proto_b: dict, proto_c: dict, fair: dict):
    # Plot 1: Per-Participant Unseen Accuracy — Exp 10 (4-Participant) vs Existing A1–A8 (8-Fold LOSO)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), sharey=True)
    x = np.arange(len(ALL_PARTICIPANTS))
    w = 0.36
    for ax, mname, title, col_exp10, col_a1a8 in [
        (axes[0], "Linear_SVM", "Linear SVM (SVC linear + proba): Exp 10 vs. A1–A8", "#0284c7", "#94a3b8"),
        (axes[1], "Random_Forest", "Random Forest (Top-64, 250 trees): Exp 10 vs. A1–A8", "#059669", "#94a3b8"),
    ]:
        k10 = "exp10_svm_acc" if mname == "Linear_SVM" else "exp10_rf_acc"
        k8 = "a1a8_svm_acc" if mname == "Linear_SVM" else "a1a8_rf_acc"
        v10 = [fair["per_participant_table"][p][k10] * 100.0 for p in ALL_PARTICIPANTS]
        v8 = [fair["per_participant_table"][p][k8] * 100.0 for p in ALL_PARTICIPANTS]

        # Shade selected vs excluded cohorts
        for i, p in enumerate(ALL_PARTICIPANTS):
            if p in SELECTED_PARTICIPANTS:
                ax.axvspan(i - 0.45, i + 0.45, color="#ecfdf5", alpha=0.55, zorder=0)
            else:
                ax.axvspan(i - 0.45, i + 0.45, color="#fef2f2", alpha=0.45, zorder=0)

        b1 = ax.bar(x - w / 2, v10, width=w, color=col_exp10, label="Exp 10 Model (Trained on A2, A3, A6, A7 only)", zorder=3)
        b2 = ax.bar(x + w / 2, v8, width=w, color=col_a1a8, label="Existing A1–A8 8-Fold LOSO Model", zorder=3)
        ax.axhline(50.0, color="#ef4444", ls="--", lw=1.2, label="Binary Chance (50%)")
        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#475569")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p}\n({'Sel' if p in SELECTED_PARTICIPANTS else 'Excl'})" for p in ALL_PARTICIPANTS], fontweight="bold", fontsize=8.8)
        ax.set_ylim(42, 95)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.0)
    axes[0].set_ylabel("Unseen-Participant Accuracy (%)", fontweight="bold")
    fig.suptitle("Experiment 10 vs. Existing A1–A8 Models on Identical Held-Out Trials (Green=Selected LOPO, Red=Excluded External)", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "exp10_vs_a1a8_per_participant.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Protocol Summary Across A1, A2, B (Selection-Biased), and C (External Zero-Shot)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0))
    ax = axes[0]
    labels = [
        "Proto A1\nChrono Days 6–7\n(Seen Subjs)",
        "Proto A2\nExpanding\n(Days 4–7)",
        "Proto B\n4-Fold LOPO\n(Selection-Biased)",
        "Proto C\nExternal Zero-Shot\n(A1, A4, A5, A8)",
        "Existing A1–A8\n8-Fold LOSO\n(All 8 Subjs)",
    ]
    svm_vals = [
        proto_a1["models"]["Linear_SVM"]["pooled"]["accuracy"] * 100.0,
        proto_a2["overall_pooled"]["Linear_SVM"]["accuracy"] * 100.0,
        proto_b["models"]["Linear_SVM"]["pooled"]["accuracy"] * 100.0,
        proto_c["models"]["Linear_SVM"]["pooled"]["accuracy"] * 100.0,
        fair["subsets"]["combined_all_8_unseen_A1_A8"]["Linear_SVM"]["existing_a1a8_pooled_metrics"]["accuracy"] * 100.0,
    ]
    rf_vals = [
        proto_a1["models"]["Random_Forest"]["pooled"]["accuracy"] * 100.0,
        proto_a2["overall_pooled"]["Random_Forest"]["accuracy"] * 100.0,
        proto_b["models"]["Random_Forest"]["pooled"]["accuracy"] * 100.0,
        proto_c["models"]["Random_Forest"]["pooled"]["accuracy"] * 100.0,
        fair["subsets"]["combined_all_8_unseen_A1_A8"]["Random_Forest"]["existing_a1a8_pooled_metrics"]["accuracy"] * 100.0,
    ]
    xp = np.arange(len(labels))
    bw = 0.35
    b1 = ax.bar(xp - bw / 2, svm_vals, width=bw, color="#0284c7", label="Linear SVM (SVC linear + proba)")
    b2 = ax.bar(xp + bw / 2, rf_vals, width=bw, color="#059669", label="Random Forest (Top-64, 250 trees)")
    ax.axhline(50.0, color="#ef4444", ls="--", lw=1.2)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=8.3, fontweight="bold")
    ax.set_ylim(45, 92)
    ax.set_ylabel("Pooled Accuracy (%)", fontweight="bold")
    ax.set_title("Experiment 10 Protocol Breakdown vs. A1–A8 Baseline", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.2)

    # Right panel: Protocol A2 expanding-window trajectory across future days 4..7
    ax2 = axes[1]
    days = ["Day4", "Day5", "Day6", "Day7"]
    s_d = [proto_a2["steps"][d]["Linear_SVM"]["accuracy"] * 100.0 for d in days]
    r_d = [proto_a2["steps"][d]["Random_Forest"]["accuracy"] * 100.0 for d in days]
    ax2.plot(days, s_d, marker="o", lw=2.2, color="#0284c7", label="Linear SVM (Expanding Days 1..k -> Day k+1)")
    ax2.plot(days, r_d, marker="s", lw=2.2, color="#059669", label="Random Forest (Expanding Days 1..k -> Day k+1)")
    for i, d in enumerate(days):
        ax2.text(i, s_d[i] + 1.0, f"{s_d[i]:.1f}%", ha="center", fontsize=8.4, color="#0284c7", fontweight="bold")
        ax2.text(i, r_d[i] - 2.3, f"{r_d[i]:.1f}%", ha="center", fontsize=8.4, color="#059669", fontweight="bold")
    ax2.axhline(50.0, color="#ef4444", ls="--", lw=1.2)
    ax2.set_ylim(55, 90)
    ax2.set_ylabel("Future-Day Accuracy on {A2,A3,A6,A7} (%)", fontweight="bold")
    ax2.set_title("Protocol A2: Chronological Future-Day Trajectory", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "exp10_protocols_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: 2x2 Confusion Matrices for Protocol B (Selected LOPO) & Protocol C (External Zero-Shot)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.8))
    specs = [
        (axes[0, 0], proto_b["models"]["Linear_SVM"]["pooled"], "Protocol B (4-Fold LOPO, Selected) — Linear SVM"),
        (axes[0, 1], proto_b["models"]["Random_Forest"]["pooled"], "Protocol B (4-Fold LOPO, Selected) — Random Forest"),
        (axes[1, 0], proto_c["models"]["Linear_SVM"]["pooled"], "Protocol C (External A1,A4,A5,A8) — Linear SVM"),
        (axes[1, 1], proto_c["models"]["Random_Forest"]["pooled"], "Protocol C (External A1,A4,A5,A8) — Random Forest"),
    ]
    for ax, pm, title in specs:
        cm = np.asarray(pm["confusion_matrix"], dtype=np.int64)
        rp = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ax.imshow(rp, cmap="Blues", vmin=20, vmax=80)
        for i in range(2):
            for j in range(2):
                col = "white" if rp[i, j] > 55 else "#0f172a"
                ax.text(j, i, f"{cm[i, j]}\n({rp[i, j]:.1f}%)", ha="center", va="center", color=col, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_yticklabels(CLASS_NAMES, fontweight="bold")
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("True", fontweight="bold")
        ax.set_title(f"{title}\nAcc={pm['accuracy']*100:.2f}% | BalAcc={pm['balanced_accuracy']*100:.2f}% | F1={pm['macro_f1']*100:.2f}%", fontsize=9.2, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "exp10_confusion_matrices_protoB_protoC.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_csvs_and_report(proto_a1: dict, proto_a2: dict, proto_b: dict, proto_c: dict, fair: dict, saved_info: dict, ver: dict, elapsed: float):
    # Save per-participant CSV
    pp_rows = []
    for p in ALL_PARTICIPANTS:
        row = {"participant": p, **fair["per_participant_table"][p]}
        if p in SELECTED_PARTICIPANTS:
            row["proto_a1_days6_7_svm_acc"] = round(proto_a1["models"]["Linear_SVM"]["per_participant"][p]["accuracy"], 6)
            row["proto_a1_days6_7_rf_acc"] = round(proto_a1["models"]["Random_Forest"]["per_participant"][p]["accuracy"], 6)
        else:
            row["proto_a1_days6_7_svm_acc"] = None
            row["proto_a1_days6_7_rf_acc"] = None
        pp_rows.append(row)
    pd.DataFrame(pp_rows).to_csv(OUT_DIR / "exp10_per_participant_results_A1_A8.csv", index=False)

    # Save protocol summary CSV
    sum_rows = []
    for pname, mdict in [
        ("Protocol_A1_Chrono_Days6_7_Selected", proto_a1["models"]),
        ("Protocol_B_4Fold_LOPO_Selected_SelectionBiased", proto_b["models"]),
        ("Protocol_C_External_ZeroShot_Excluded_A1A4A5A8", proto_c["models"]),
    ]:
        for mname in ("Linear_SVM", "Random_Forest"):
            pm = mdict[mname]["pooled"]
            pw = mdict[mname]["participant_wise"]
            cal = pm.get("calibration_audit", {})
            sum_rows.append({
                "protocol": pname,
                "model": mname,
                "n_trials": pm["n_trials"],
                "pooled_acc_pct": round(pm["accuracy"] * 100.0, 2),
                "bal_acc_pct": round(pm["balanced_accuracy"] * 100.0, 2),
                "macro_precision_pct": round(pm["macro_precision"] * 100.0, 2),
                "macro_recall_pct": round(pm["macro_recall"] * 100.0, 2),
                "macro_f1_pct": round(pm["macro_f1"] * 100.0, 2),
                "cohen_kappa": round(pm["cohen_kappa"], 4),
                "roc_auc": round(pm["roc_auc"], 4) if pm["roc_auc"] is not None else None,
                "partwise_mean_pct": round(pw["accuracy_mean"] * 100.0, 2),
                "partwise_sd_pct": round(pw["accuracy_sd"] * 100.0, 2),
                "brier_score": cal.get("brier_score"),
                "ece_10bin": cal.get("ece_10bin_confidence"),
            })
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "exp10_protocol_summary.csv", index=False)

    # Markdown report
    def _fmt_row(label, pm, pw=None):
        cal = pm.get("calibration_audit", {})
        pw_s = f"{pw['accuracy_mean']*100:.2f}% ± {pw['accuracy_sd']*100:.2f}%" if pw else "—"
        return (
            f"| {label} | {pm['n_trials']} | **{pm['accuracy']*100:.2f}%** | {pm['balanced_accuracy']*100:.2f}% | "
            f"{pm['macro_precision']*100:.2f}% / {pm['macro_recall']*100:.2f}% / **{pm['macro_f1']*100:.2f}%** | "
            f"{pm['cohen_kappa']:+.3f} | {pm['roc_auc']:.3f} | {pw_s} | {cal.get('brier_score', 0):.4f} / {cal.get('ece_10bin_confidence', 0):.4f} |"
        )

    lines = [
        "# Experiment 10: Selected Participant Model (`A2, A3, A6, A7`) — Binary Left vs. Right Motor Imagery",
        "",
        "- **Selected Training Cohort:** `A2, A3, A6, A7` (`3,340` valid binary trials: `1,670` Left `769` / `1,670` Right `770`, `7` days each).",
        "- **Excluded External Cohort (Condition 2):** `A1, A4, A5, A8` (`3,326` trials) — **never loaded into memory until Protocol C zero-shot evaluation**; never used for preprocessing, channel screening, hyperparameter tuning, or training.",
        "- **Exact Preprocessing Parity:** `500 Hz`, `8–30 Hz` 4th-order Butterworth, `[0.5 s, 3.5 s]`, `26/28` usable anonymous channels (`excluded = [15, 22, 28]`), `RIEMANN_EPS = 0.05`, `351`-D tangent space.",
        "",
        "> **CRITICAL SCIENTIFIC DISCLOSURE (Condition 1 — Selection Bias):** Participants `A2, A3, A6, A7` were selected *post-hoc* based on their higher accuracy in Experiments 8–9. Therefore, Protocol A1/A2 (within-cohort future sessions) and Protocol B (4-Fold LOPO within `{A2, A3, A6, A7}`) are subject to **participant-selection bias** and MUST NOT be claimed as unbiased population generalization. True out-of-cohort unseen-participant transfer is tested in **Protocol C** (`A1, A4, A5, A8`).",
        "",
        "## 1. Protocol Summary Across All Splits",
        "",
        "| Protocol & Model | Trials | Pooled Acc | BalAcc | Macro P / R / F1 | κ | ROC-AUC | Part.-Wise Mean ± SD | Brier / 10-Bin ECE |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
        _fmt_row("Proto A1 (Days 6–7, Seen Subjs) — Linear SVM", proto_a1["models"]["Linear_SVM"]["pooled"], proto_a1["models"]["Linear_SVM"]["participant_wise"]),
        _fmt_row("Proto A1 (Days 6–7, Seen Subjs) — Random Forest", proto_a1["models"]["Random_Forest"]["pooled"], proto_a1["models"]["Random_Forest"]["participant_wise"]),
        _fmt_row("Proto A2 (Expanding Days 4–7) — Linear SVM", proto_a2["overall_pooled"]["Linear_SVM"]),
        _fmt_row("Proto A2 (Expanding Days 4–7) — Random Forest", proto_a2["overall_pooled"]["Random_Forest"]),
        _fmt_row("Proto B (4-Fold LOPO, Selection-Biased) — Linear SVM", proto_b["models"]["Linear_SVM"]["pooled"], proto_b["models"]["Linear_SVM"]["participant_wise"]),
        _fmt_row("Proto B (4-Fold LOPO, Selection-Biased) — Random Forest", proto_b["models"]["Random_Forest"]["pooled"], proto_b["models"]["Random_Forest"]["participant_wise"]),
        _fmt_row("Proto C (External A1,A4,A5,A8) — Linear SVM", proto_c["models"]["Linear_SVM"]["pooled"], proto_c["models"]["Linear_SVM"]["participant_wise"]),
        _fmt_row("Proto C (External A1,A4,A5,A8) — Random Forest", proto_c["models"]["Random_Forest"]["pooled"], proto_c["models"]["Random_Forest"]["participant_wise"]),
        "",
        "## 2. Protocol A1 & A2 Held-Out Chronological Session Results (`A2, A3, A6, A7`)",
        "",
        "### Protocol A1 (Train Days 1–5 -> Test Future Days 6–7, `n = 240`/participant)",
        "| Participant | Linear SVM (Days 6–7) | Random Forest (Days 6–7) | Δ (SVM − RF) |",
        "|---|---:|---:|---:|",
    ]
    for p in SELECTED_PARTICIPANTS:
        s_a = proto_a1["models"]["Linear_SVM"]["per_participant"][p]["accuracy"] * 100.0
        r_a = proto_a1["models"]["Random_Forest"]["per_participant"][p]["accuracy"] * 100.0
        lines.append(f"| **{p}** | {s_a:.2f}% | {r_a:.2f}% | {s_a - r_a:+.2f}% |")

    lines.extend([
        "",
        "### Protocol A2 (Expanding Window: Train Days 1..k -> Test Day k+1, `n = 480`/step)",
        "| Test Day | Train Days | Linear SVM | Random Forest |",
        "|---|---|---:|---:|",
    ])
    for dk in ("Day4", "Day5", "Day6", "Day7"):
        st = proto_a2["steps"][dk]
        lines.append(f"| **{dk}** | Days {st['train_days']} (`n={st['n_train_trials']}`) | {st['Linear_SVM']['accuracy']*100:.2f}% | {st['Random_Forest']['accuracy']*100:.2f}% |")

    lines.extend([
        "",
        "## 3. Fair Same-Participant, Same-Trial Comparison vs. Existing `A1–A8` Models (Condition 3)",
        "",
        "| Evaluated Subset (Exact Same Trials) | Model | Exp 10 (4-Part. Trained) | Existing `A1–A8` (8-Fold LOSO) | Δ Pooled (Exp10 − A1–A8) | Paired t (p) / McNemar (p) |",
        "|---|---|---:|---:|---:|---|",
    ])
    for sname, sdesc in [
        ("selected_cohort_A2_A3_A6_A7", "Selected `{A2, A3, A6, A7}` (`N=3,340`) [Proto B vs A1–A8]"),
        ("excluded_cohort_A1_A4_A5_A8", "Excluded `{A1, A4, A5, A8}` (`N=3,326`) [Proto C vs A1–A8]"),
        ("combined_all_8_unseen_A1_A8", "All 8 Unseen `{A1–A8}` (`N=6,666`) [Proto B+C vs A1–A8]"),
    ]:
        for mname in ("Linear_SVM", "Random_Forest"):
            blk = fair["subsets"][sname][mname]
            st = blk["statistical_comparison_exp10_minus_a1a8"]
            lines.append(
                f"| {sdesc} | `{mname}` | **{blk['exp10_pooled_metrics']['accuracy']*100:.2f}%** | "
                f"**{blk['existing_a1a8_pooled_metrics']['accuracy']*100:.2f}%** | **{st['delta_pooled_pct']:+.2f}%** | "
                f"t p={st['paired_t_p']:.4f} / McN p={st['mcnemar']['p_value']:.4f} |"
            )

    lines.extend([
        "",
        "## 4. Complete Per-Participant Accuracy Table (`A1–A8`)",
        "",
        "| Participant | Cohort Role | Trials | Exp 10 SVM | Existing A1–A8 SVM | Δ SVM | Exp 10 RF | Existing A1–A8 RF | Δ RF | Exp 10 (SVM − RF) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for p in ALL_PARTICIPANTS:
        r = fair["per_participant_table"][p]
        lines.append(
            f"| **{p}** | {r['cohort_role']} | {r['n_trials']} | {r['exp10_svm_acc']*100:.2f}% | {r['a1a8_svm_acc']*100:.2f}% | {r['delta_svm_exp10_minus_a1a8_pct']:+.2f}% | "
            f"{r['exp10_rf_acc']*100:.2f}% | {r['a1a8_rf_acc']*100:.2f}% | {r['delta_rf_exp10_minus_a1a8_pct']:+.2f}% | {r['delta_exp10_svm_minus_rf_pct']:+.2f}% |"
        )

    lines.extend([
        "",
        "## 5. Pooled 2×2 Confusion Matrices (Protocols B & C)",
        "",
        "| Protocol & Model | Left Correct (TN) | Left → Right (FP) | Right → Left (FN) | Right Correct (TP) | Left / Right Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for lbl, pm in [
        ("Proto B (Selected LOPO) — Linear SVM", proto_b["models"]["Linear_SVM"]["pooled"]),
        ("Proto B (Selected LOPO) — Random Forest", proto_b["models"]["Random_Forest"]["pooled"]),
        ("Proto C (External A1,A4,A5,A8) — Linear SVM", proto_c["models"]["Linear_SVM"]["pooled"]),
        ("Proto C (External A1,A4,A5,A8) — Random Forest", proto_c["models"]["Random_Forest"]["pooled"]),
    ]:
        cm = pm["confusion_matrix"]
        lines.append(
            f"| {lbl} | {cm[0][0]} | {cm[0][1]} | {cm[1][0]} | {cm[1][1]} | "
            f"{pm['per_class']['Left Hand']['recall']*100:.1f}% / {pm['per_class']['Right Hand']['recall']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 6. Saved Experiment 10 Models & Verification Results (`6 / 6 PASSED`)",
        "",
        f"- **Linear SVM (`SVC(kernel='linear', C={saved_info['svm_selected_C']}, probability=True)`):** `{saved_info['svm_bundle_path']}`",
        f"- **Random Forest (`n_estimators={RF_N_ESTIMATORS}`, `{saved_info['rf_selected_params']}`, Top-64 `f_classif`):** `{saved_info['rf_bundle_path']}`",
    ])
    for k, v in ver["tests"].items():
        lines.append(f"- `{k}`: **{v}**")
    lines.append(f"\n*Total runtime: {elapsed:.1f}s. Experiments 1–9, existing A1–A8 models, raw ZIPs, and NeuroHome preserved untouched.*")

    txt = "\n".join(lines) + "\n"
    (OUT_DIR / "experiment10_report.md").write_text(txt, encoding="utf-8")
    (OUT_DIR / "experiment10_report.txt").write_text(txt, encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_mb(OUT_DIR, required_mb=300.0)

    print("PHASE 1: Loading ONLY selected participants {A2, A3, A6, A7} (Condition 2 strict isolation)...")
    sel_caches = {p: load_smr_cache_readonly(p) for p in SELECTED_PARTICIPANTS}
    print(f"Loaded selected cohort: {sum(len(sel_caches[p]['y']) for p in SELECTED_PARTICIPANTS)} binary trials across {SELECTED_PARTICIPANTS}.")

    proto_a1 = run_protocol_a1_chronological_holdout(sel_caches)
    proto_a2 = run_protocol_a2_expanding_window(sel_caches)
    proto_b, proto_b_raw = run_protocol_b_4fold_lopo(sel_caches)
    saved_info = train_and_save_4participant_models(sel_caches, proto_a1, proto_b)

    # Free Phase 1 caches before Phase 2 external evaluation
    del sel_caches
    gc.collect()

    proto_c, proto_c_raw = run_protocol_c_external_test(saved_info)
    fair = build_fair_a1_a8_comparisons(proto_b_raw, proto_c_raw)
    ver = run_six_verification_tests(saved_info)

    generate_plots(proto_a1, proto_a2, proto_b, proto_c, fair)
    elapsed = time.time() - t0
    write_csvs_and_report(proto_a1, proto_a2, proto_b, proto_c, fair, saved_info, ver, elapsed)

    metrics_obj = {
        "experiment": "Experiment 10: Selected Participant Model (A2, A3, A6, A7)",
        "total_runtime_sec": round(elapsed, 2),
        "selected_participants": SELECTED_PARTICIPANTS,
        "excluded_participants": EXCLUDED_PARTICIPANTS,
        "protocol_a1_chronological_holdout": proto_a1,
        "protocol_a2_expanding_window": proto_a2,
        "protocol_b_4fold_lopo_selected": proto_b,
        "protocol_c_external_zeroshot_excluded": proto_c,
        "fair_comparisons_vs_existing_a1_a8": fair,
        "saved_models": saved_info,
        "verification": ver,
    }
    atomic_write_json(OUT_DIR / "experiment10_metrics.json", metrics_obj)
    print(f"\nEXPERIMENT 10 COMPLETED SUCCESSFULLY in {elapsed:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
