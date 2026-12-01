
import numpy as np
from pathlib import Path

file = list(Path("data").glob("*.npz"))[0]
eeg = np.load(file, allow_pickle=True)

print("Sample Rate:", eeg["SampleRate"])
print("\n--- mark (first 20 rows) ---")
print(eeg["mark"][:20])

print("\n--- MarkOnSignal (first 30 rows) ---")
print(eeg["MarkOnSignal"][:30])

print("\n--- Signal first 5 rows, last column ---")
print(eeg["signal"][:5, -1])

print("\n--- Unique MarkOnSignal values ---")
print(np.unique(eeg["MarkOnSignal"], axis=0, return_counts=True))
