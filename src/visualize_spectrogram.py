
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "dataset"

# Select one matching training pair
clean_dir = DATASET_DIR / "train" / "clean"
noisy_dir = DATASET_DIR / "train" / "noisy"

clean_files = {
    f.name: f for f in clean_dir.rglob("*.wav")
}
noisy_files = {
    f.name: f for f in noisy_dir.rglob("*.wav")
}

matched = sorted(set(clean_files) & set(noisy_files))

if not matched:
    raise ValueError("No matching audio pairs found!")

filename = matched[0]

print("Analyzing:", filename)

# Load audio without changing sample rate
clean, sr = librosa.load(
    clean_files[filename], sr=None
)

noisy, noisy_sr = librosa.load(
    noisy_files[filename], sr=None
)

if sr != noisy_sr:
    raise ValueError("Sample rates do not match!")

if len(clean) != len(noisy):
    raise ValueError("Audio lengths do not match!")

# STFT settings
n_fft = 2048
hop_length = 512

# Generate spectrograms
clean_stft = librosa.stft(
    clean,
    n_fft=n_fft,
    hop_length=hop_length
)

noisy_stft = librosa.stft(
    noisy,
    n_fft=n_fft,
    hop_length=hop_length
)

clean_spec = np.abs(clean_stft)
noisy_spec = np.abs(noisy_stft)

# Use the same reference for both plots
reference = np.max(noisy_spec)

clean_db = librosa.amplitude_to_db(
    clean_spec,
    ref=reference
)

noisy_db = librosa.amplitude_to_db(
    noisy_spec,
    ref=reference
)

# Plot both spectrograms
fig, axes = plt.subplots(2, 1, figsize=(12, 9))

librosa.display.specshow(
    noisy_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="linear",
    ax=axes[0],
    vmin=-80,
    vmax=0
)

axes[0].set_title("Noisy Speech Spectrogram")
axes[0].set_ylabel("Frequency (Hz)")

librosa.display.specshow(
    clean_db,
    sr=sr,
    hop_length=hop_length,
    x_axis="time",
    y_axis="linear",
    ax=axes[1],
    vmin=-80,
    vmax=0
)

axes[1].set_title("Clean Speech Spectrogram")
axes[1].set_ylabel("Frequency (Hz)")

plt.tight_layout()
plt.show()

print("Spectrogram visualization completed!")
