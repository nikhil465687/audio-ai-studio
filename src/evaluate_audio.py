
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Load all three audio files
original, sr = librosa.load(
    "data/raw/sample.wav", sr=None
)

noisy, _ = librosa.load(
    "data/processed/noisy_sample.wav", sr=sr
)

cleaned, _ = librosa.load(
    "outputs/cleaned_audio.wav", sr=sr
)

# Make signals equal in length
length = min(len(original), len(noisy), len(cleaned))

original = original[:length]
noisy = noisy[:length]
cleaned = cleaned[:length]

# Calculate Signal-to-Noise Ratio
def calculate_snr(reference, signal):
    noise = reference - signal

    signal_power = np.mean(reference ** 2)
    noise_power = np.mean(noise ** 2)

    return 10 * np.log10(
        signal_power / (noise_power + 1e-10)
    )

noisy_snr = calculate_snr(original, noisy)
cleaned_snr = calculate_snr(original, cleaned)

print("Noisy Audio SNR:", round(noisy_snr, 2), "dB")
print("Cleaned Audio SNR:", round(cleaned_snr, 2), "dB")

# Plot waveforms
fig, axes = plt.subplots(3, 1, figsize=(12, 9))

signals = [original, noisy, cleaned]
titles = [
    "Original Audio",
    "Noisy Audio",
    "Noise Reduced Audio"
]

for ax, signal, title in zip(axes, signals, titles):
    librosa.display.waveshow(signal, sr=sr, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")

plt.tight_layout()
plt.show()

# Plot spectrograms
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

for ax, signal, title in zip(axes, signals, titles):
    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(signal)),
        ref=np.max
    )

    librosa.display.specshow(
        D,
        sr=sr,
        x_axis="time",
        y_axis="hz",
        ax=ax
    )

    ax.set_title(title)

plt.tight_layout()
plt.show()
