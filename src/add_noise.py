
import librosa
import numpy as np
import soundfile as sf

# Load original clean audio
audio, sr = librosa.load(
    "data/raw/sample.wav",
    sr=None
)

# Generate background noise
noise = np.random.normal(
    0,
    0.03,
    len(audio)
)

# Mix voice and noise
noisy_audio = audio + noise

# Apply the same scaling to both signals
scale = max(1.0, np.max(np.abs(noisy_audio)))

noisy_audio = noisy_audio / scale
noise = noise / scale

# Save noisy audio
sf.write(
    "data/processed/noisy_sample.wav",
    noisy_audio,
    sr
)

# Save noise reference
sf.write(
    "data/processed/noise_reference.wav",
    noise,
    sr
)

print("Noisy audio created!")
print("Noise reference saved!")
