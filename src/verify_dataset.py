
from pathlib import Path
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "dataset"

def get_audio_files(folder):
    return {
        file.name: file
        for file in folder.rglob("*.wav")
    }

def verify_pairs(split):
    clean_dir = DATASET_DIR / split / "clean"
    noisy_dir = DATASET_DIR / split / "noisy"

    clean_files = get_audio_files(clean_dir)
    noisy_files = get_audio_files(noisy_dir)

    matched = set(clean_files) & set(noisy_files)
    missing_clean = set(noisy_files) - set(clean_files)
    missing_noisy = set(clean_files) - set(noisy_files)

    print(f"\n--- {split.upper()} DATASET ---")
    print("Clean recordings:", len(clean_files))
    print("Noisy recordings:", len(noisy_files))
    print("Matched pairs:", len(matched))
    print("Missing clean files:", len(missing_clean))
    print("Missing noisy files:", len(missing_noisy))

    if matched:
        filename = sorted(matched)[0]

        clean_info = sf.info(clean_files[filename])
        noisy_info = sf.info(noisy_files[filename])

        print("\nSample pair:", filename)
        print("Clean sample rate:", clean_info.samplerate)
        print("Noisy sample rate:", noisy_info.samplerate)
        print("Clean duration:", clean_info.duration)
        print("Noisy duration:", noisy_info.duration)

    return len(matched), len(missing_clean), len(missing_noisy)

train = verify_pairs("train")
test = verify_pairs("test")

print("\n--- FINAL RESULT ---")

if all(value == 0 for result in [train, test] for value in result[1:]):
    print("All filenames have matching clean/noisy pairs!")
else:
    print("Some recordings need further investigation.")
