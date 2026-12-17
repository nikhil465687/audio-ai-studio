
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Load audio file
audio_file = "data/raw/sample.wav"

audio, sample_rate = librosa.load(
    audio_file,
    sr=None
)

# Display audio information
print("Audio loaded successfully!")
print("Sample Rate:", sample_rate)
print("Duration:", len(audio) / sample_rate, "seconds")
print("Audio Shape:", audio.shape)

# Plot waveform
plt.figure(figsize=(12, 4))

librosa.display.waveshow(
    audio,
    sr=sample_rate
)

plt.title("Original Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.show()
