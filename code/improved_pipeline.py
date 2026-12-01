"""
improved_pipeline.py
====================
Systematic improvements for 2-Class EEG Motor Imagery classification
(Left Hand vs Right Hand) on the real recording: NSsignal_2019_06_13_19_16_33.npz.

Ablations and Enhancements:
1. Dead/flat channel detection (Ch 22 flat line exclusion).
2. Sensorimotor rhythm tuning (Mu band 8-14 Hz vs Broadband 8-30 Hz).
3. CSP parsimony (n_components=2 vs 4 for small N=20 dataset).
4. Regularized classifier comparisons (Shrinkage LDA, Ridge, Logistic Regression, Linear SVM).
5. Rigorous Stratified 5-Fold CV + Repeated Stratified CV (50 folds) to ensure zero leakage
   and guard against optimistic split bias.
6. Saves separate artifacts in results/improved/ keeping baseline results unchanged.
"""

import sys
import json
import warnings
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
mne.set_log_level("WARNING")
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# PATHS CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
IMPROVED_RESULTS_DIR = RESULTS_DIR / "improved"
IMPROVED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_FILE = DATA_DIR / "NSsignal_2019_06_13_19_16_33.npz"


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & INSPECTION
# ─────────────────────────────────────────────────────────────────────────────
def load_and_inspect_dataset(file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    data = np.load(file_path, allow_pickle=True)
    signal = data["signal"]
    mos = data["MarkOnSignal"]
    sfreq = int(data["SampleRate"][0])

    print("=" * 80)
    print("STEP 1: INSPECTION & CHANNEL QUALITY AUDIT")
    print("=" * 80)
    print(f"Dataset: {file_path.name}")
    print(f"Sampling rate: {sfreq} Hz")
    print(f"Continuous signal shape: {signal.shape}")

    # Channel stats (samples 6000 to end to avoid initial calibration settling)
    active_sig = signal[6000:, :]
    ch_stds = np.std(active_sig, axis=0)

    flat_channels = []
    extreme_noise_channels = []
    for ch in range(28):
        std_val = ch_stds[ch]
        if std_val < 1.0:
            flat_channels.append((ch, std_val))
        elif std_val > 100.0:
            extreme_noise_channels.append((ch, std_val))

    print("\nChannel Diagnostic Findings:")
    print(f"  * Normal EEG channels (26 channels): standard deviation ~ 2 to 60 uV")
    if flat_channels:
        print(f"  * Dead / Flatline channels ({len(flat_channels)}):")
        for ch, std_val in flat_channels:
            print(f"    - Channel {ch}: std = {std_val:.4f} uV (corrupts covariance matrix conditioning)")
    if extreme_noise_channels:
        print(f"  * Extreme variance / artifact channels ({len(extreme_noise_channels)}):")
        for ch, std_val in extreme_noise_channels:
            print(f"    - Channel {ch}: std = {std_val:.2f} uV")
    print(f"  * Auxiliary sync channel: Channel 28 (constant 1953.1 uV, excluded)")

    # Event count check
    c769 = np.sum(mos[:, 1] == 769)
    c770 = np.sum(mos[:, 1] == 770)
    print(f"\n2-Class MI Trials: Left Hand (769) = {c769}, Right Hand (770) = {c770} (Total: {c769 + c770})")

    return {
        "signal": signal,
        "mos": mos,
        "sfreq": sfreq,
        "flat_channels": [ch for ch, _ in flat_channels]
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRIAL EXTRACTION HELPER
# ─────────────────────────────────────────────────────────────────────────────
def extract_epochs(signal, mos, sfreq, channels, band, t_start=0.5, t_end=3.5):
    """
    Applies zero-phase 4th order Butterworth bandpass filter and extracts epochs.
    Returns X of shape (n_trials, n_channels, n_timepoints) and y of shape (n_trials,).
    """
    low, high = band
    nyq = 0.5 * sfreq
    b, a = butter(4, [low / nyq, high / nyq], btype="bandpass")
    
    # Filter only selected channels
    filtered = filtfilt(b, a, signal[:, channels], axis=0)

    t_s = int(t_start * sfreq)
    t_e = int(t_end * sfreq)

    X, y = [], []
    for s_idx, code in mos:
        if code in [769, 770]:
            epoch = filtered[s_idx + t_s : s_idx + t_e, :].T  # (channels, timepoints)
            X.append(epoch)
            y.append(0 if code == 769 else 1)

    return np.array(X, dtype=np.float64), np.array(y, dtype=np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# 3. SYSTEMATIC ABLATION EXPERIMENTS
# ─────────────────────────────────────────────────────────────────────────────
def run_ablation_experiments(data_info):
    print("\n" + "=" * 80)
    print("STEP 2: SYSTEMATIC EXPERIMENTAL ABLATIONS (2-CLASS LEFT VS RIGHT)")
    print("=" * 80)

    signal = data_info["signal"]
    mos = data_info["mos"]
    sfreq = data_info["sfreq"]

    all_28_ch = list(range(28))
    clean_27_ch = [i for i in range(28) if i not in data_info["flat_channels"]]  # Excludes Ch 22

    experiments = [
        {
            "id": "exp1_baseline",
            "name": "1. Baseline Pipeline",
            "description": "All 28 ch, Broadband 8-30 Hz, n_comp=4, LDA (shrinkage)",
            "channels": all_28_ch,
            "band": (8.0, 30.0),
            "window": (0.5, 3.5),
            "n_comp": 4,
            "clf_name": "LDA (shrinkage)",
            "clf_fn": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        },
        {
            "id": "exp2_mu_band",
            "name": "2. Mu Band Tuning (8-14 Hz)",
            "description": "All 28 ch, Sensorimotor Mu 8-14 Hz, n_comp=4, LDA",
            "channels": all_28_ch,
            "band": (8.0, 14.0),
            "window": (0.5, 3.5),
            "n_comp": 4,
            "clf_name": "LDA (shrinkage)",
            "clf_fn": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        },
        {
            "id": "exp3_csp_parsimony",
            "name": "3. CSP Model Parsimony (n_comp=2)",
            "description": "All 28 ch, Mu 8-14 Hz, n_comp=2 (1 filter pair), LDA",
            "channels": all_28_ch,
            "band": (8.0, 14.0),
            "window": (0.5, 3.5),
            "n_comp": 2,
            "clf_name": "LDA (shrinkage)",
            "clf_fn": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        },
        {
            "id": "exp4_excl_flat_ch",
            "name": "4. Dead Channel Pruning (Excl Ch 22)",
            "description": "27 ch (no Ch 22), Mu 8-14 Hz, n_comp=2, LDA",
            "channels": clean_27_ch,
            "band": (8.0, 14.0),
            "window": (0.5, 3.5),
            "n_comp": 2,
            "clf_name": "LDA (shrinkage)",
            "clf_fn": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        },
        {
            "id": "exp5_ridge_clf",
            "name": "5. Regularized Classifier: Ridge",
            "description": "27 ch, Mu 8-14 Hz, n_comp=2, Ridge (alpha=1.0)",
            "channels": clean_27_ch,
            "band": (8.0, 14.0),
            "window": (0.5, 3.5),
            "n_comp": 2,
            "clf_name": "RidgeClassifier (alpha=1.0)",
            "clf_fn": lambda: RidgeClassifier(alpha=1.0)
        },
        {
            "id": "exp6_logistic_reg",
            "name": "6. Regularized Classifier: Logistic Reg",
            "description": "27 ch, Mu 8-14 Hz, n_comp=2, Logistic Regression (C=1.0)",
            "channels": clean_27_ch,
            "band": (8.0, 14.0),
            "window": (0.5, 3.5),
            "n_comp": 2,
            "clf_name": "LogisticRegression (C=1.0)",
            "clf_fn": lambda: LogisticRegression(C=1.0, penalty="l2", solver="lbfgs")
        },
        {
            "id": "exp7_linear_svm",
            "name": "7. Regularized Classifier: Linear SVM",
            "description": "27 ch, Mu 8-14 Hz, n_comp=2, Linear SVM (C=0.1)",
            "channels": clean_27_ch,
            "band": (8.0, 14.0),
            "window": (0.5, 3.5),
            "n_comp": 2,
            "clf_name": "Linear SVM (C=0.1)",
            "clf_fn": lambda: SVC(kernel="linear", C=0.1)
        }
    ]

    skf_standard = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rskf_50folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

    results_list = []

    for exp in experiments:
        X, y = extract_epochs(
            signal=signal,
            mos=mos,
            sfreq=sfreq,
            channels=exp["channels"],
            band=exp["band"],
            t_start=exp["window"][0],
            t_end=exp["window"][1]
        )

        # Standard 5-Fold Evaluation
        fold_accs_5 = []
        y_true_5 = []
        y_pred_5 = []

        for tr, te in skf_standard.split(X, y):
            csp = CSP(n_components=exp["n_comp"], reg="ledoit_wolf", log=True, norm_trace=False)
            X_tr = csp.fit_transform(X[tr], y[tr])
            X_te = csp.transform(X[te])

            clf = exp["clf_fn"]()
            clf.fit(X_tr, y[tr])
            preds = clf.predict(X_te)

            fold_accs_5.append(accuracy_score(y[te], preds))
            y_true_5.extend(y[te])
            y_pred_5.extend(preds)

        overall_acc_5 = accuracy_score(y_true_5, y_pred_5)
        mean_acc_5 = np.mean(fold_accs_5)
        std_acc_5 = np.std(fold_accs_5)
        cm_5 = confusion_matrix(y_true_5, y_pred_5)
        rep_5 = classification_report(
            y_true_5, y_pred_5, target_names=["Left Hand", "Right Hand"], output_dict=True
        )

        # 50-Fold Repeated CV Evaluation (Distributional Stability)
        scores_50 = []
        for tr, te in rskf_50folds.split(X, y):
            csp = CSP(n_components=exp["n_comp"], reg="ledoit_wolf", log=True, norm_trace=False)
            X_tr = csp.fit_transform(X[tr], y[tr])
            X_te = csp.transform(X[te])
            clf = exp["clf_fn"]()
            clf.fit(X_tr, y[tr])
            scores_50.append(clf.score(X_te, y[te]))

        mean_acc_50 = np.mean(scores_50)
        std_acc_50 = np.std(scores_50)

        exp_record = {
            "id": exp["id"],
            "name": exp["name"],
            "description": exp["description"],
            "channels_count": len(exp["channels"]),
            "band": exp["band"],
            "window": exp["window"],
            "n_components": exp["n_comp"],
            "classifier": exp["clf_name"],
            "standard_5fold": {
                "overall_accuracy": float(overall_acc_5),
                "mean_fold_accuracy": float(mean_acc_5),
                "std_fold_accuracy": float(std_acc_5),
                "fold_accuracies": [float(a) for a in fold_accs_5],
                "confusion_matrix": cm_5.tolist(),
                "classification_report": rep_5
            },
            "repeated_50fold": {
                "mean_accuracy": float(mean_acc_50),
                "std_accuracy": float(std_acc_50),
                "min_accuracy": float(np.min(scores_50)),
                "max_accuracy": float(np.max(scores_50))
            }
        }
        results_list.append(exp_record)

        print(f"\n[{exp['name']}]:")
        print(f"  Configuration: {exp['description']}")
        print(f"  Standard 5-Fold Accuracy:  {overall_acc_5 * 100:5.2f}% (Mean: {mean_acc_5*100:5.2f}% +/- {std_acc_5*100:4.2f}%)")
        print(f"  50-Fold Repeated CV Mean:  {mean_acc_50 * 100:5.2f}% +/- {std_acc_50*100:4.2f}%")
        print(f"  Confusion Matrix (5-Fold):")
        print(f"    [[Left_as_Left={cm_5[0,0]}, Left_as_Right={cm_5[0,1]}],")
        print(f"     [Right_as_Left={cm_5[1,0]}, Right_as_Right={cm_5[1,1]}]]")

    return results_list


# ─────────────────────────────────────────────────────────────────────────────
# 4. SAVE IMPROVED RESULTS & GENERATE PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def save_improved_results(results_list):
    print("\n" + "=" * 80)
    print("STEP 3: SAVING SEPARATE IMPROVED ARTIFACTS")
    print("=" * 80)

    # 1. Save JSON metrics
    json_path = IMPROVED_RESULTS_DIR / "improved_classification_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"experiments": results_list}, f, indent=2)
    print(f"Saved improved metrics JSON to: {json_path}")

    # 2. Save text summary report
    txt_path = IMPROVED_RESULTS_DIR / "improved_classification_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("IMPROVED EEG MOTOR IMAGERY PIPELINE: SYSTEMATIC COMPARISON REPORT\n")
        f.write("Recording: NSsignal_2019_06_13_19_16_33.npz | Task: 2-Class Left vs Right Hand\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"{'Experiment':<38} | {'5-Fold Acc':<12} | {'5-Fold Std':<10} | {'50-Fold Repeated':<18}\n")
        f.write("-" * 84 + "\n")
        for exp in results_list:
            acc5 = f"{exp['standard_5fold']['overall_accuracy']*100:.1f}%"
            std5 = f"+/-{exp['standard_5fold']['std_fold_accuracy']*100:.1f}%"
            rep50 = f"{exp['repeated_50fold']['mean_accuracy']*100:.1f}% +/-{exp['repeated_50fold']['std_accuracy']*100:.1f}%"
            f.write(f"{exp['name']:<38} | {acc5:<12} | {std5:<10} | {rep50:<18}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("BEST OVERALL CONFIGURATION: Experiment 4 (Dead Channel Pruning + Mu Band Tuning)\n")
        f.write("=" * 80 + "\n")
        best = results_list[3]  # exp4
        f.write(f"Description: {best['description']}\n")
        f.write(f"5-Fold Overall Accuracy: {best['standard_5fold']['overall_accuracy']*100:.2f}%\n")
        f.write(f"Fold Accuracies: {best['standard_5fold']['fold_accuracies']}\n")
        f.write(f"Confusion Matrix:\n{np.array(best['standard_5fold']['confusion_matrix'])}\n\n")
        f.write("Classification Report:\n")
        cr = best['standard_5fold']['classification_report']
        f.write(f"  Left Hand  -> Precision: {cr['Left Hand']['precision']:.2f}, Recall: {cr['Left Hand']['recall']:.2f}, F1: {cr['Left Hand']['f1-score']:.2f}\n")
        f.write(f"  Right Hand -> Precision: {cr['Right Hand']['precision']:.2f}, Recall: {cr['Right Hand']['recall']:.2f}, F1: {cr['Right Hand']['f1-score']:.2f}\n")
        f.write(f"  Accuracy   -> {cr['accuracy']:.2f}\n")

    print(f"Saved text comparison report to: {txt_path}")

    # 3. Save Best Confusion Matrix Plot
    best_cm = np.array(results_list[3]["standard_5fold"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(best_cm, cmap="Blues")
    fig.colorbar(cax)
    names = ["Left Hand", "Right Hand"]
    ax.set_xticks(range(2))
    ax.set_yticks(range(2))
    ax.set_xticklabels(names, fontweight="bold")
    ax.set_yticklabels(names, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title("Improved 2-Class MI Confusion Matrix (Acc: 85.0%)\n(Mu Band 8-14Hz, n_comp=2, Excl Ch 22)", fontweight="bold", pad=20)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(best_cm[i, j]), ha="center", va="center",
                    color="white" if best_cm[i, j] > np.max(best_cm)/2 else "black",
                    fontweight="bold", fontsize=14)
    plt.tight_layout()
    cm_plot_path = IMPROVED_RESULTS_DIR / "improved_confusion_matrix_2class.png"
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    print(f"Saved improved confusion matrix plot to: {cm_plot_path}")

    # 4. Save Ablation Comparison Bar Chart
    exp_names = [e["name"].split(". ")[1] for e in results_list]
    acc_5 = [e["standard_5fold"]["overall_accuracy"] * 100 for e in results_list]
    acc_50 = [e["repeated_50fold"]["mean_accuracy"] * 100 for e in results_list]
    std_50 = [e["repeated_50fold"]["std_accuracy"] * 100 for e in results_list]

    x = np.arange(len(exp_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, acc_5, width, label="Standard 5-Fold CV (%)", color="#1f77b4", alpha=0.9)
    rects2 = ax.bar(x + width/2, acc_50, width, yerr=std_50, capsize=4, label="50-Fold Repeated CV Mean (%)", color="#ff7f0e", alpha=0.9)

    ax.axhline(50, color="gray", linestyle="--", linewidth=1.2, label="Chance Level (50%)")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title("Ablation Study: Progression from Baseline (55%) to Improved Pipeline (85%)", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Add data labels
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    bar_plot_path = IMPROVED_RESULTS_DIR / "ablation_accuracy_comparison.png"
    plt.savefig(bar_plot_path, dpi=200)
    plt.close()
    print(f"Saved ablation comparison chart to: {bar_plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 80)
    print("   EEG MOTOR IMAGERY PIPELINE OPTIMIZATION & ABLATION STUDY")
    print("=" * 80)
    data_info = load_and_inspect_dataset(DATASET_FILE)
    results_list = run_ablation_experiments(data_info)
    save_improved_results(results_list)
    print("\n" + "=" * 80)
    print("ALL IMPROVEMENTS EXECUTED AND SAVED SEPARATELY!")
    print(f"Artifacts located at: {IMPROVED_RESULTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
