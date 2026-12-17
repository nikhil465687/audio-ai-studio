
import librosa
import numpy as np
import soundfile as sf

# Load noisy audio
noisy_audio, sr = librosa.load(
    "data/processed/noisy_sample.wav",
    sr=None
)

# Load background noise reference
noise, _ = librosa.load(
    "data/processed/noise_reference.wav",
    sr=sr
)

# STFT parameters
n_fft = 2048
hop_length = 512

# Convert noisy audio into frequency representation
noisy_stft = librosa.stft(
    noisy_audio,
    n_fft=n_fft,
    hop_length=hop_length
)

# Convert noise into frequency representation
noise_stft = librosa.stft(
    noise,
    n_fft=n_fft,
    hop_length=hop_length
)

# Calculate magnitude spectrograms
noisy_magnitude = np.abs(noisy_stft)
noise_magnitude = np.abs(noise_stft)

# Estimate average noise magnitude at each frequency
noise_profile = np.mean(
    noise_magnitude,
    axis=1
)

# Calculate noise reduction mask
strength = 1.5
mask = 1 - (
    strength * noise_profile[:, np.newaxis]
    / (noisy_magnitude + 1e-8)
)

# Keep a small amount of signal
mask = np.clip(mask, 0.05, 1.0)

# Apply mask to noisy audio
cleaned_stft = noisy_stft * mask

# Convert back into audio
cleaned_audio = librosa.istft(
    cleaned_stft,
    hop_length=hop_length,
    length=len(noisy_audio)
)

# Save cleaned audio
sf.write(
    "outputs/cleaned_audio.wav",
    cleaned_audio,
    sr
)

print("Noise reduction completed!")
print("Cleaned audio saved successfully!")
