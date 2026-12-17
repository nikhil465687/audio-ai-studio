
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

# ======================================
# 1. PROJECT PATHS
# ======================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "data" / "dataset"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "results" / "cnn_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_DIR = DATASET_DIR / "test" / "clean"
NOISY_DIR = DATASET_DIR / "test" / "noisy"

MODEL_PATH = MODEL_DIR / "best_audio_denoising_cnn.keras"

# ======================================
# 2. CONFIGURATION
# ======================================

SR = 48000
N_FFT = 2048
HOP_LENGTH = 512
PATCH_FRAMES = 128

# ======================================
# 3. LOAD TRAINED MODEL
# ======================================

print("Loading trained CNN model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

model = tf.keras.models.load_model(MODEL_PATH)

print("CNN model loaded successfully!")

# ======================================
# 4. MATCH TEST AUDIO PAIRS
# ======================================

clean_files = {
    f.name: f for f in CLEAN_DIR.rglob("*.wav")
}

noisy_files = {
    f.name: f for f in NOISY_DIR.rglob("*.wav")
}

matched = sorted(
    set(clean_files) & set(noisy_files)
)

if not matched:
    raise ValueError("No matching test audio pairs found!")

print("Matched test pairs:", len(matched))

# ======================================
# 5. AUDIO METRICS
# ======================================

def calculate_snr(clean, estimated):

    noise = clean - estimated

    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power < 1e-12:
        return 100.0

    if signal_power < 1e-12:
        return float("-inf")

    return 10 * np.log10(
        signal_power / noise_power
    )


# ======================================
# 6. CNN SPECTROGRAM PREDICTION
# ======================================

def enhance_audio(noisy_audio):

    stft = librosa.stft(
        noisy_audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    noisy_magnitude = np.abs(stft)
    noisy_phase = np.angle(stft)

    noisy_log = np.log1p(noisy_magnitude)

    total_frames = noisy_log.shape[1]

    enhanced_parts = []

    # Predict in patches of 128 frames
    for start in range(
        0,
        total_frames,
        PATCH_FRAMES
    ):

        end = min(
            start + PATCH_FRAMES,
            total_frames
        )

        patch = noisy_log[:, start:end]

        original_frames = patch.shape[1]

        if original_frames < PATCH_FRAMES:

            patch = np.pad(
                patch,
                (
                    (0, 0),
                    (0, PATCH_FRAMES - original_frames)
                )
            )

        model_input = patch[
            np.newaxis, ..., np.newaxis
        ].astype(np.float32)

        prediction = model(
            model_input,
            training=False
        ).numpy()[0, :, :, 0]

        prediction = prediction[:, :original_frames]

        enhanced_parts.append(prediction)

    enhanced_log = np.concatenate(
        enhanced_parts,
        axis=1
    )

    enhanced_magnitude = np.expm1(
        np.maximum(enhanced_log, 0)
    )

    enhanced_magnitude = np.maximum(
        enhanced_magnitude,
        0
    )

    enhanced_stft = (
        enhanced_magnitude *
        np.exp(1j * noisy_phase)
    )

    enhanced_audio = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(noisy_audio)
    )

    return enhanced_audio


# ======================================
# 7. EVALUATE TEST RECORDINGS
# ======================================

results = []

# Set to None to evaluate all 824 pairs.
# Use 10 first for a quicker initial check.
MAX_FILES = None

selected_files = (
    matched if MAX_FILES is None
    else matched[:MAX_FILES]
)

print("\nStarting CNN evaluation...\n")

for index, filename in enumerate(selected_files):

    print(
        f"Processing {index + 1}/"
        f"{len(selected_files)}: {filename}"
    )

    clean, clean_sr = sf.read(
        clean_files[filename],
        dtype="float32"
    )

    noisy, noisy_sr = sf.read(
        noisy_files[filename],
        dtype="float32"
    )

    # Convert stereo recordings to mono
    if clean.ndim > 1:
        clean = np.mean(clean, axis=1)

    if noisy.ndim > 1:
        noisy = np.mean(noisy, axis=1)

    if clean_sr != SR or noisy_sr != SR:
        raise ValueError(
            f"Unexpected sample rate in {filename}"
        )

    if len(clean) != len(noisy):
        raise ValueError(
            f"Audio lengths differ in {filename}"
        )

    enhanced = enhance_audio(noisy)

    # Calculate metrics
    noisy_snr = calculate_snr(clean, noisy)

    enhanced_snr = calculate_snr(
        clean,
        enhanced
    )

    improvement = enhanced_snr - noisy_snr

    mae = np.mean(
        np.abs(clean - enhanced)
    )

    results.append({
        "filename": filename,
        "noisy_snr": noisy_snr,
        "enhanced_snr": enhanced_snr,
        "improvement": improvement,
        "mae": mae
    })

    # Save first enhanced recording
    if index == 0:

        sf.write(
            OUTPUT_DIR / "clean_reference.wav",
            clean,
            SR
        )

        sf.write(
            OUTPUT_DIR / "noisy_audio.wav",
            noisy,
            SR
        )

        sf.write(
            OUTPUT_DIR / "cnn_enhanced.wav",
            enhanced,
            SR
        )

        # Plot waveforms
        plt.figure(figsize=(14, 8))

        plt.subplot(3, 1, 1)
        plt.plot(clean)
        plt.title("Original Clean Audio")

        plt.subplot(3, 1, 2)
        plt.plot(noisy)
        plt.title("Noisy Audio")

        plt.subplot(3, 1, 3)
        plt.plot(enhanced)
        plt.title("CNN Enhanced Audio")

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "waveform_comparison.png"
        )

        plt.close()

# ======================================
# 8. FINAL RESULTS
# ======================================

noisy_snrs = np.array([
    r["noisy_snr"] for r in results
])

enhanced_snrs = np.array([
    r["enhanced_snr"] for r in results
])

improvements = np.array([
    r["improvement"] for r in results
])

maes = np.array([
    r["mae"] for r in results
])

print("\n========== CNN EVALUATION RESULTS ==========")

print("Test recordings:", len(results))

print(
    "Average noisy SNR:",
    np.mean(noisy_snrs), "dB"
)

print(
    "Average enhanced SNR:",
    np.mean(enhanced_snrs), "dB"
)

print(
    "Average SNR improvement:",
    np.mean(improvements), "dB"
)

print(
    "Average MAE:",
    np.mean(maes)
)

print("\nEvaluation completed successfully!")

# ======================================
# 9. SAVE RESULTS
# ======================================

import csv

csv_path = OUTPUT_DIR / "evaluation_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("Results saved at:", OUTPUT_DIR)
