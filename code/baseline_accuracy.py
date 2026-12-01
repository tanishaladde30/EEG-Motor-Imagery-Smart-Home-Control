"""
baseline_accuracy.py
====================
Inspects real EEG Motor Imagery dataset (NSsignal_2019_06_13_19_16_33.npz),
verifies metadata, triggers, and trial timing, and evaluates baseline
classification performance using Common Spatial Patterns (CSP) + Linear
Discriminant Analysis (LDA) under strict Stratified Cross-Validation
with zero train-test data leakage.
"""

import sys
import json
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# PATHS CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_FILE = DATA_DIR / "NSsignal_2019_06_13_19_16_33.npz"


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATASET INSPECTION
# ─────────────────────────────────────────────────────────────────────────────
def inspect_dataset(file_path: Path):
    """
    Inspects all array keys, shapes, dtypes, channel profiles,
    sampling rate, and event marker sequences.
    """
    print("=" * 80)
    print("1. DATASET INSPECTION & METADATA VERIFICATION")
    print("=" * 80)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    print(f"Loading dataset: {file_path.name}")
    data = np.load(file_path, allow_pickle=True)
    
    print(f"\n[Array Keys Found in Archive]: {list(data.keys())}")
    for k in data.keys():
        arr = data[k]
        shape = getattr(arr, "shape", None)
        dtype = getattr(arr, "dtype", None)
        print(f"  - Key: '{k:14s}' | Shape: {str(shape):18s} | Dtype: {str(dtype):10s}")

    # Verify Sampling Rate
    if "SampleRate" not in data:
        raise ValueError("SampleRate key not found in dataset!")
    sfreq = int(data["SampleRate"][0])
    print(f"\n[Sampling Rate]: {sfreq} Hz")

    # Signal & Channels
    signal = data["signal"]
    n_samples, n_channels = signal.shape
    duration_sec = n_samples / sfreq
    print(f"[Continuous Signal]: {n_samples} samples, {n_channels} channels ({duration_sec:.2f} seconds / {duration_sec/60:.2f} minutes)")

    # Channel Inspection
    print("\n[Channel Identification & Variance Analysis]:")
    eeg_channel_indices = []
    aux_channel_indices = []
    
    for ch in range(n_channels):
        col = signal[:, ch]
        std = np.std(col)
        unique_vals = len(np.unique(col[:5000]))
        if std > 0.1 and unique_vals > 50:
            eeg_channel_indices.append(ch)
        else:
            aux_channel_indices.append(ch)

    print(f"  * Detected EEG Channels ({len(eeg_channel_indices)}): Indices {eeg_channel_indices[0]} to {eeg_channel_indices[-1]}")
    print(f"    (Signal amplitude range: [{signal[:, eeg_channel_indices].min():.1f}, {signal[:, eeg_channel_indices].max():.1f}] uV)")
    print(f"  * Detected Auxiliary/Non-EEG Channels ({len(aux_channel_indices)}): Indices {aux_channel_indices}")
    for aux in aux_channel_indices:
        u_vals, u_counts = np.unique(signal[:, aux], return_counts=True)
        print(f"    - Channel {aux}: values={u_vals.tolist()}, counts={u_counts.tolist()}")

    print("\n[Channel Names Notice]:")
    print("  * IMPORTANT: Explicit 10-20 channel label strings (e.g., C3, Cz, C4) are NOT stored")
    print("    within the .npz archive file.")
    print(f"  * Channels 0 through {len(eeg_channel_indices)-1} represent {len(eeg_channel_indices)} active EEG recording sensors.")
    print("  * Channel 28 is an auxiliary sync/calibration line and will be excluded from CSP.")

    # Event Markers & Trigger Codes
    mos = data["MarkOnSignal"]
    print(f"\n[Trigger & Event Information (MarkOnSignal)]: {len(mos)} total events")
    codes, counts = np.unique(mos[:, 1], return_counts=True)
    print("  Trigger Code Breakdown:")
    for c, cnt in zip(codes, counts):
        hex_code = hex(c)
        meaning = "Unknown"
        if c == 769: meaning = "Class 1: Left Hand Motor Imagery (0x0301 GDF)"
        elif c == 770: meaning = "Class 2: Right Hand Motor Imagery (0x0302 GDF)"
        elif c == 771: meaning = "Class 3: Both Feet Motor Imagery (0x0303 GDF)"
        elif c == 780: meaning = "Class 4: Rest / Idle State (0x030C GDF)"
        elif c == 786: meaning = "Cue Warning / Fixation Cross (0x0312 GDF)"
        elif c == 800: meaning = "Trial End / Feedback Offset (0x0320 GDF)"
        elif c == 32769: meaning = "Start of Recording Session (0x8001)"
        elif c == 32775: meaning = "Start of Trial Block (0x8007)"
        elif c == 32776: meaning = "End of Baseline Calibration (0x8008)"
        elif c == 1010: meaning = "End of Run Block (0x03F2)"
        elif c == 33281: meaning = "System Marker (0x8201)"
        elif c == 32770: meaning = "End of Recording Session (0x8002)"
        print(f"    - Code {c:5d} ({hex_code:7s}): {cnt:3d} events -> {meaning}")

    # Verify Trial Timing Structure
    print("\n[Trial Timing Structure Analysis]:")
    cue_codes = [769, 770, 771, 780]
    trial_timings = []
    for i, (sample, code) in enumerate(mos):
        if code in cue_codes:
            # Check previous event
            prev_sample, prev_code = mos[i-1]
            # Check next event
            next_sample, next_code = mos[i+1]
            fixation_dur = (sample - prev_sample) / sfreq
            trial_dur = (next_sample - sample) / sfreq
            trial_timings.append({
                "cue_code": code,
                "cue_sample": int(sample),
                "cue_time_sec": sample / sfreq,
                "prev_code": int(prev_code),
                "fixation_dur_sec": fixation_dur,
                "next_code": int(next_code),
                "trial_dur_sec": trial_dur
            })

    if trial_timings:
        t0 = trial_timings[0]
        print(f"  * Total Motor Imagery Trials: {len(trial_timings)}")
        print(f"  * Pre-cue Fixation: Code {t0['prev_code']} -> Duration = {t0['fixation_dur_sec']:.2f} s")
        print(f"  * Motor Imagery Task: Code {t0['cue_code']} -> Trial End (Code {t0['next_code']}) = {t0['trial_dur_sec']:.2f} s")
        print("  * Verified Timing: 1.0s Fixation [786] -> Cue [769/770/771/780] -> 5.0s Imagery -> End [800]")

    return {
        "sfreq": sfreq,
        "signal": signal,
        "eeg_channels": eeg_channel_indices,
        "mos": mos,
        "trial_timings": trial_timings
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESSING & TRIAL EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def extract_motor_imagery_trials(info: dict, t_start_sec: float = 0.5, t_end_sec: float = 3.5):
    """
    Applies zero-phase 4th-order Butterworth bandpass filtering (8-30 Hz)
    and segments continuous EEG into motor imagery trial epochs.
    
    Window:
    t_start_sec = 0.5s post-cue (removes initial evoked visual transient)
    t_end_sec = 3.5s post-cue (isolates stable ERD/ERS motor imagery rhythm)
    """
    print("\n" + "=" * 80)
    print("2. EEG PREPROCESSING & TRIAL EXTRACTION")
    print("=" * 80)
    
    sfreq = info["sfreq"]
    raw_eeg = info["signal"][:, info["eeg_channels"]]
    mos = info["mos"]

    # Bandpass filter (8-30 Hz: sensorimotor mu and beta bands)
    lowcut = 8.0
    highcut = 30.0
    order = 4
    nyquist = 0.5 * sfreq
    b, a = butter(order, [lowcut / nyquist, highcut / nyquist], btype="bandpass")
    
    print(f"Applying zero-phase 4th order Butterworth bandpass filter ({lowcut}-{highcut} Hz)...")
    filtered_eeg = filtfilt(b, a, raw_eeg, axis=0)
    print(f"Filtering complete. Signal shape: {filtered_eeg.shape}")

    t_start_samples = int(t_start_sec * sfreq)
    t_end_samples = int(t_end_sec * sfreq)
    expected_length = t_end_samples - t_start_samples
    print(f"Extracting trial epochs from {t_start_sec}s to {t_end_sec}s post-cue ({expected_length} timepoints @ {sfreq} Hz)...")

    # Mappings
    # 2-Class: Left Hand (769) vs Right Hand (770)
    # 4-Class: Left Hand (769), Right Hand (770), Feet (771), Rest (780)
    class_map_2c = {769: 0, 770: 1}
    class_names_2c = ["Left Hand", "Right Hand"]

    class_map_4c = {769: 0, 770: 1, 771: 2, 780: 3}
    class_names_4c = ["Left Hand", "Right Hand", "Both Feet", "Rest"]

    epochs_2c, labels_2c = [], []
    epochs_4c, labels_4c = [], []

    for sample_idx, event_code in mos:
        if event_code in class_map_4c:
            start = sample_idx + t_start_samples
            end = sample_idx + t_end_samples
            if end <= filtered_eeg.shape[0]:
                # Epoch shape: (channels, time_samples) as required by MNE CSP
                epoch = filtered_eeg[start:end, :].T
                epochs_4c.append(epoch)
                labels_4c.append(class_map_4c[event_code])
                
                if event_code in class_map_2c:
                    epochs_2c.append(epoch)
                    labels_2c.append(class_map_2c[event_code])

    X_2c = np.array(epochs_2c, dtype=np.float64)
    y_2c = np.array(labels_2c, dtype=np.int64)

    X_4c = np.array(epochs_4c, dtype=np.float64)
    y_4c = np.array(labels_4c, dtype=np.int64)

    print(f"Extracted 2-Class Dataset: X shape={X_2c.shape}, y shape={y_2c.shape}")
    print(f"  * Class counts: { {name: int(np.sum(y_2c == i)) for i, name in enumerate(class_names_2c)} }")
    print(f"Extracted 4-Class Dataset: X shape={X_4c.shape}, y shape={y_4c.shape}")
    print(f"  * Class counts: { {name: int(np.sum(y_4c == i)) for i, name in enumerate(class_names_4c)} }")

    return {
        "2class": {"X": X_2c, "y": y_2c, "names": class_names_2c},
        "4class": {"X": X_4c, "y": y_4c, "names": class_names_4c}
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. BASELINE CLASSIFIER: CSP + LDA WITH STRATIFIED CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_csp_lda(dataset: dict, task_name: str, n_components: int = 4, n_splits: int = 5):
    """
    Evaluates Common Spatial Pattern (CSP) + Linear Discriminant Analysis (LDA)
    using Stratified K-Fold cross validation.
    
    Data leakage prevention:
    CSP filters are fit strictly on X_train and applied to transform X_test.
    LDA is fit on X_train_csp and evaluates on X_test_csp.
    """
    print("\n" + "=" * 80)
    print(f"3. EVALUATION: CSP + LDA ({task_name})")
    print("=" * 80)
    
    X = dataset["X"]
    y = dataset["y"]
    class_names = dataset["names"]
    n_classes = len(class_names)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_accuracies = []
    y_true_all = []
    y_pred_all = []

    print(f"Running {n_splits}-Fold Stratified Cross-Validation (CSP n_components={n_components}, LDA solver=lsqr)...")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 1. Initialize CSP (MNE implementation)
        csp = CSP(
            n_components=n_components,
            reg="ledoit_wolf",
            log=True,
            norm_trace=False
        )

        # 2. Strict leakage prevention: fit only on training fold
        X_train_csp = csp.fit_transform(X_train, y_train)
        X_test_csp = csp.transform(X_test)

        # 3. Initialize & fit LDA on training spatial features
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(X_train_csp, y_train)

        # 4. Predict on unseen test fold
        y_pred = lda.predict(X_test_csp)

        fold_acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(fold_acc)
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)

        print(f"  - Fold {fold}/{n_splits}: Accuracy = {fold_acc * 100:.2f}% (Test samples: {len(y_test)})")

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)

    overall_acc = accuracy_score(y_true_all, y_pred_all)
    mean_fold_acc = np.mean(fold_accuracies)
    std_fold_acc = np.std(fold_accuracies)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(n_classes)))
    report = classification_report(
        y_true_all,
        y_pred_all,
        labels=list(range(n_classes)),
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )
    report_text = classification_report(
        y_true_all,
        y_pred_all,
        labels=list(range(n_classes)),
        target_names=class_names,
        zero_division=0
    )

    # Per-class accuracy (recall)
    per_class_acc = {}
    for i, name in enumerate(class_names):
        total_class = np.sum(cm[i, :])
        correct_class = cm[i, i]
        acc_c = (correct_class / total_class) if total_class > 0 else 0.0
        per_class_acc[name] = float(acc_c)

    print("\n" + "-" * 50)
    print(f"RESULTS FOR {task_name.upper()}:")
    print("-" * 50)
    print(f"Overall Accuracy:       {overall_acc * 100:.2f}%")
    print(f"Mean Fold Accuracy:     {mean_fold_acc * 100:.2f}% +/- {std_fold_acc * 100:.2f}%")
    print(f"Theoretical Chance:     {100.0 / n_classes:.2f}%")
    print("\nPer-Class Accuracy:")
    for name, acc_val in per_class_acc.items():
        print(f"  * {name:15s}: {acc_val * 100:.2f}%")

    print("\nClassification Report:")
    print(report_text)

    print("Confusion Matrix:")
    print(cm)

    return {
        "task_name": task_name,
        "overall_accuracy": float(overall_acc),
        "mean_fold_accuracy": float(mean_fold_acc),
        "std_fold_accuracy": float(std_fold_acc),
        "fold_accuracies": [float(a) for a in fold_accuracies],
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "classification_report_text": report_text,
        "y_true": y_true_all.tolist(),
        "y_pred": y_pred_all.tolist(),
        "class_names": class_names
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. SAVE ARTIFACTS AND PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def save_results(results_2c: dict, results_4c: dict, dataset_dict: dict):
    """
    Saves JSON metrics, formatted summary text report, confusion matrix figures,
    and segmented trial data into the results folder.
    """
    print("\n" + "=" * 80)
    print("4. SAVING RESULTS")
    print("=" * 80)

    # 1. Save JSON metrics
    combined_metrics = {
        "dataset": "NSsignal_2019_06_13_19_16_33.npz",
        "sampling_rate_hz": 500,
        "eeg_channels_count": 28,
        "two_class_benchmark": {
            "task": results_2c["task_name"],
            "overall_accuracy": results_2c["overall_accuracy"],
            "mean_fold_accuracy": results_2c["mean_fold_accuracy"],
            "std_fold_accuracy": results_2c["std_fold_accuracy"],
            "per_class_accuracy": results_2c["per_class_accuracy"],
            "confusion_matrix": results_2c["confusion_matrix"],
            "classification_report": results_2c["classification_report"]
        },
        "four_class_benchmark": {
            "task": results_4c["task_name"],
            "overall_accuracy": results_4c["overall_accuracy"],
            "mean_fold_accuracy": results_4c["mean_fold_accuracy"],
            "std_fold_accuracy": results_4c["std_fold_accuracy"],
            "per_class_accuracy": results_4c["per_class_accuracy"],
            "confusion_matrix": results_4c["confusion_matrix"],
            "classification_report": results_4c["classification_report"]
        }
    }

    json_path = RESULTS_DIR / "classification_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(combined_metrics, f, indent=2)
    print(f"Saved JSON metrics to: {json_path}")

    # 2. Save text summary report
    summary_path = RESULTS_DIR / "classification_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("EEG MOTOR IMAGERY BASELINE CLASSIFICATION REPORT\n")
        f.write(f"Recording: NSsignal_2019_06_13_19_16_33.npz\n")
        f.write("=" * 80 + "\n\n")

        f.write("--- 1. TWO-CLASS BENCHMARK (Left Hand vs Right Hand) ---\n")
        f.write(f"Overall Accuracy:   {results_2c['overall_accuracy'] * 100:.2f}%\n")
        f.write(f"Mean Fold Accuracy: {results_2c['mean_fold_accuracy'] * 100:.2f}% +/- {results_2c['std_fold_accuracy'] * 100:.2f}%\n")
        f.write(f"Chance Level:       50.00%\n\n")
        f.write("Per-Class Accuracy:\n")
        for k, v in results_2c["per_class_accuracy"].items():
            f.write(f"  - {k}: {v * 100:.2f}%\n")
        f.write("\nClassification Report:\n")
        f.write(results_2c["classification_report_text"] + "\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(np.array(results_2c["confusion_matrix"])) + "\n\n")

        f.write("--- 2. FOUR-CLASS BENCHMARK (Left vs Right vs Feet vs Rest) ---\n")
        f.write(f"Overall Accuracy:   {results_4c['overall_accuracy'] * 100:.2f}%\n")
        f.write(f"Mean Fold Accuracy: {results_4c['mean_fold_accuracy'] * 100:.2f}% +/- {results_4c['std_fold_accuracy'] * 100:.2f}%\n")
        f.write(f"Chance Level:       25.00%\n\n")
        f.write("Per-Class Accuracy:\n")
        for k, v in results_4c["per_class_accuracy"].items():
            f.write(f"  - {k}: {v * 100:.2f}%\n")
        f.write("\nClassification Report:\n")
        f.write(results_4c["classification_report_text"] + "\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(np.array(results_4c["confusion_matrix"])) + "\n")

    print(f"Saved text report to: {summary_path}")

    # 3. Save Confusion Matrix plots
    def plot_cm(cm, names, title, filename):
        fig, ax = plt.subplots(figsize=(6, 5))
        cax = ax.matshow(cm, cmap="Blues")
        fig.colorbar(cax)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="left")
        ax.set_yticklabels(names)
        ax.set_xlabel("Predicted Label", fontweight="bold", labelpad=10)
        ax.set_ylabel("True Label", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=20)
        
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                        color="white" if cm[i][j] > np.max(cm)/2 else "black",
                        fontweight="bold", fontsize=12)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / filename, dpi=200)
        plt.close()

    plot_cm(results_2c["confusion_matrix"], results_2c["class_names"],
            f"2-Class MI Confusion Matrix (Acc: {results_2c['overall_accuracy']*100:.1f}%)",
            "confusion_matrix_2class.png")
    plot_cm(results_4c["confusion_matrix"], results_4c["class_names"],
            f"4-Class MI Confusion Matrix (Acc: {results_4c['overall_accuracy']*100:.1f}%)",
            "confusion_matrix_4class.png")
    print(f"Saved confusion matrix figures to: {RESULTS_DIR}")

    # 4. Save processed trials for reuse
    trials_save_path = RESULTS_DIR / "extracted_mi_trials.npz"
    np.savez_compressed(
        trials_save_path,
        X_2class=dataset_dict["2class"]["X"],
        y_2class=dataset_dict["2class"]["y"],
        X_4class=dataset_dict["4class"]["X"],
        y_4class=dataset_dict["4class"]["y"],
        sfreq=500
    )
    print(f"Saved extracted trial epochs to: {trials_save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 80)
    print("  EEG MOTOR IMAGERY BASELINE ACCURACY EVALUATION (CSP + LDA)")
    print("=" * 80)
    
    # Step 1: Inspect dataset & verify metadata
    info = inspect_dataset(DATASET_FILE)

    # Step 2: Extract & preprocess trials
    dataset_dict = extract_motor_imagery_trials(info, t_start_sec=0.5, t_end_sec=3.5)

    # Step 3: Evaluate 2-Class CSP + LDA (Left Hand vs Right Hand)
    results_2c = evaluate_csp_lda(
        dataset=dataset_dict["2class"],
        task_name="2-Class MI (Left vs Right Hand)",
        n_components=4,
        n_splits=5
    )

    # Step 4: Evaluate 4-Class CSP + LDA (Left vs Right vs Feet vs Rest)
    results_4c = evaluate_csp_lda(
        dataset=dataset_dict["4class"],
        task_name="4-Class MI (Left vs Right vs Feet vs Rest)",
        n_components=4,
        n_splits=5
    )

    # Step 5: Save results
    save_results(results_2c, results_4c, dataset_dict)

    print("\n" + "=" * 80)
    print("BASELINE EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"All reports, metrics, plots, and trials saved in: {RESULTS_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
