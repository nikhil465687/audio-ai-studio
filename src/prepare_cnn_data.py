
from pathlib import Path
import numpy as np
import librosa
import random
import json

# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "data" / "dataset"
OUTPUT_DIR = BASE_DIR / "data" / "cnn_data"

CLEAN_TRAIN = DATASET_DIR / "train" / "clean"
NOISY_TRAIN = DATASET_DIR / "train" / "noisy"

CLEAN_TEST = DATASET_DIR / "test" / "clean"
NOISY_TEST = DATASET_DIR / "test" / "noisy"

# --------------------------------
# 2. CONFIGURATION
# --------------------------------

SR = 48000
N_FFT = 2048
HOP_LENGTH = 512

PATCH_FRAMES = 128
STRIDE = 64

PATCHES_PER_SHARD = 16
VALIDATION_RATIO = 0.10

random.seed(42)

# --------------------------------
# 3. GET MATCHING FILES
# --------------------------------

def get_pairs(clean_dir, noisy_dir):
    clean_files = {
        f.name: f for f in clean_dir.rglob("*.wav")
    }

    noisy_files = {
        f.name: f for f in noisy_dir.rglob("*.wav")
    }

    common = sorted(set(clean_files) & set(noisy_files))

    if not common:
        raise ValueError(
            f"No matching audio files found in {clean_dir}"
        )

    return [
        (clean_files[name], noisy_files[name])
        for name in common
    ]

# --------------------------------
# 4. CONVERT AUDIO TO SPECTROGRAM
# --------------------------------

def make_spectrogram(path):
    audio, sr = librosa.load(
        path,
        sr=None,
        mono=True
    )

    if sr != SR:
        raise ValueError(
            f"Unexpected sample rate {sr} in {path.name}"
        )

    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    magnitude = np.abs(stft)

    # Log compression
    return np.log1p(magnitude).astype(np.float32)

# --------------------------------
# 5. SAVE PATCHES IN SMALL SHARDS
# --------------------------------

class PatchWriter:

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.inputs = []
        self.targets = []
        self.shard_number = 0
        self.total_patches = 0

    def add(self, noisy_spec, clean_spec):

        if noisy_spec.shape != clean_spec.shape:
            raise ValueError("Spectrogram dimensions differ")

        total_frames = noisy_spec.shape[1]

        if total_frames < PATCH_FRAMES:
            padding = PATCH_FRAMES - total_frames

            noisy_spec = np.pad(
                noisy_spec,
                ((0, 0), (0, padding))
            )

            clean_spec = np.pad(
                clean_spec,
                ((0, 0), (0, padding))
            )

            total_frames = PATCH_FRAMES

        for start in range(
            0,
            total_frames - PATCH_FRAMES + 1,
            STRIDE
        ):

            end = start + PATCH_FRAMES

            noisy_patch = noisy_spec[:, start:end]
            clean_patch = clean_spec[:, start:end]

            self.inputs.append(noisy_patch)
            self.targets.append(clean_patch)

            if len(self.inputs) >= PATCHES_PER_SHARD:
                self.flush()

    def flush(self):

        if not self.inputs:
            return

        x = np.stack(self.inputs)[..., np.newaxis]
        y = np.stack(self.targets)[..., np.newaxis]

        filename = (
            self.output_dir /
            f"shard_{self.shard_number:05d}.npz"
        )

        np.savez_compressed(
            filename,
            X=x.astype(np.float16),
            Y=y.astype(np.float16)
        )

        self.total_patches += len(self.inputs)

        print(
            f"Saved {filename.name} | "
            f"Patches: {len(self.inputs)}"
        )

        self.inputs.clear()
        self.targets.clear()

        self.shard_number += 1

    def finish(self):
        self.flush()
        return self.total_patches

# --------------------------------
# 6. PROCESS AUDIO PAIRS
# --------------------------------

def process_split(pairs, split_name):

    writer = PatchWriter(
        OUTPUT_DIR / split_name
    )

    processed = 0
    skipped = 0

    for index, (clean_path, noisy_path) in enumerate(pairs):

        try:
            clean_spec = make_spectrogram(clean_path)
            noisy_spec = make_spectrogram(noisy_path)

            writer.add(noisy_spec, clean_spec)

            processed += 1

        except Exception as error:
            skipped += 1
            print(
                f"Skipped {clean_path.name}: {error}"
            )

        if (index + 1) % 100 == 0:
            print(
                f"{split_name}: "
                f"{index + 1}/{len(pairs)} files processed"
            )

    total_patches = writer.finish()

    return {
        "audio_pairs": processed,
        "skipped": skipped,
        "patches": total_patches
    }

# --------------------------------
# 7. MAIN PROGRAM
# --------------------------------

def main():

    print("Preparing CNN dataset...")

    train_pairs = get_pairs(
        CLEAN_TRAIN,
        NOISY_TRAIN
    )

    test_pairs = get_pairs(
        CLEAN_TEST,
        NOISY_TEST
    )

    random.shuffle(train_pairs)

    validation_count = max(
        1,
        int(len(train_pairs) * VALIDATION_RATIO)
    )

    validation_pairs = train_pairs[:validation_count]
    training_pairs = train_pairs[validation_count:]

    print("\nDataset split:")
    print("Training pairs:", len(training_pairs))
    print("Validation pairs:", len(validation_pairs))
    print("Testing pairs:", len(test_pairs))

    results = {}

    results["train"] = process_split(
        training_pairs, "train"
    )

    results["validation"] = process_split(
        validation_pairs, "validation"
    )

    results["test"] = process_split(
        test_pairs, "test"
    )

    with open(
        OUTPUT_DIR / "dataset_info.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    print("\nCNN DATASET PREPARATION COMPLETE!")

    for split, info in results.items():
        print(f"\n{split.upper()}")
        print("Audio pairs:", info["audio_pairs"])
        print("Patches:", info["patches"])
        print("Skipped:", info["skipped"])

    print("\nSaved at:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
