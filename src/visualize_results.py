
import numpy as np
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results" / "cnn_evaluation"
OUTPUT_DIR = BASE_DIR / "results" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load example audio files
clean, sr = sf.read(RESULT_DIR / "clean_reference.wav")
noisy, _ = sf.read(RESULT_DIR / "noisy_audio.wav")
enhanced, _ = sf.read(RESULT_DIR / "cnn_enhanced.wav")

# Ensure mono
if clean.ndim > 1:
    clean = clean.mean(axis=1)
if noisy.ndim > 1:
    noisy = noisy.mean(axis=1)
if enhanced.ndim > 1:
    enhanced = enhanced.mean(axis=1)

# Use common length
length = min(len(clean), len(noisy), len(enhanced))
clean = clean[:length]
noisy = noisy[:length]
enhanced = enhanced[:length]

time = np.arange(length) / sr

# 1. Waveform comparison
plt.figure(figsize=(14, 9))

for i, (audio, title) in enumerate([
    (clean, "Clean Audio"),
    (noisy, "Noisy Audio"),
    (enhanced, "CNN Enhanced Audio")
], 1):
    plt.subplot(3, 1, i)
    plt.plot(time, audio, linewidth=0.5)
    plt.title(title)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "waveform_comparison.png", dpi=300)
plt.close()


# 2. Spectrogram comparison with a shared color scale

audio_list = [
    (clean, "Clean Audio Spectrogram"),
    (noisy, "Noisy Audio Spectrogram"),
    (enhanced, "CNN Enhanced Spectrogram")
]

spectrograms = []

for audio, title in audio_list:
    D = librosa.stft(audio, n_fft=2048, hop_length=512)
    spectrograms.append((np.abs(D), title))

# Use one common reference for all three spectrograms
common_ref = max(np.max(S) for S, _ in spectrograms)

plt.figure(figsize=(14, 10))

for i, (S, title) in enumerate(spectrograms, 1):
    S_db = librosa.amplitude_to_db(
        S,
        ref=common_ref
    )

    plt.subplot(3, 1, i)

    librosa.display.specshow(
        S_db,
        sr=sr,
        hop_length=512,
        x_axis="time",
        y_axis="hz",
        vmin=-80,
        vmax=0
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title(title)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "spectrogram_comparison.png",
    dpi=300
)

plt.close()

# 3. SNR comparison using full-test evaluation results
labels = ["Noisy Audio", "CNN Enhanced Audio"]
snr_values = [8.394864, 16.283993]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, snr_values)
plt.ylabel("Average SNR (dB)")
plt.title("CNN Audio Denoising Performance")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, snr_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.2f} dB",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "snr_comparison.png", dpi=300)
plt.close()

print("Visualization completed successfully!")
print("Saved graphs in:", OUTPUT_DIR)
