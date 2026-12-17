
import zipfile
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = BASE_DIR / "data" / "downloads"
DATASET_DIR = BASE_DIR / "data" / "dataset"

# ZIP files and their destination folders
files = {
    "clean_trainset_28spk_wav.zip": "train/clean",
    "noisy_trainset_28spk_wav.zip": "train/noisy",
    "clean_testset_wav.zip": "test/clean",
    "noisy_testset_wav.zip": "test/noisy"
}

def safe_extract(zip_path, destination):
    destination.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as archive:
        # Prevent extraction outside the destination
        for member in archive.infolist():
            target = (destination / member.filename).resolve()

            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Unsafe ZIP file path detected!")

        archive.extractall(destination)

    print(f"Extracted: {zip_path.name}")

# Extract all four datasets
for filename, folder in files.items():
    zip_path = DOWNLOAD_DIR / filename
    destination = DATASET_DIR / folder

    if not zip_path.exists():
        print(f"Missing file: {filename}")
        continue

    safe_extract(zip_path, destination)

print("\nDataset extraction completed!")

# Count WAV files
for folder in [
    "train/clean",
    "train/noisy",
    "test/clean",
    "test/noisy"
]:
    path = DATASET_DIR / folder
    wav_files = list(path.rglob("*.wav"))

    print(f"{folder}: {len(wav_files)} audio files")
