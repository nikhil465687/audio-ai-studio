
import csv
import json
import math
import numpy as np
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

from cnn_model import build_cnn


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "cnn_data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

INFO_PATH = DATA_DIR / "dataset_info.json"

BEST_MODEL_PATH = MODEL_DIR / "best_audio_denoising_cnn.keras"
LATEST_MODEL_PATH = MODEL_DIR / "latest_audio_denoising_cnn.keras"
FINAL_MODEL_PATH = MODEL_DIR / "final_audio_denoising_cnn.keras"

HISTORY_PATH = MODEL_DIR / "resumable_training_history.csv"


# ==========================================
# 2. TRAINING CONFIGURATION
# ==========================================

BATCH_SIZE = 8
EPOCHS = 20

INPUT_SHAPE = (1025, 128, 1)

tf.keras.utils.set_random_seed(42)


# ==========================================
# 3. LOAD DATASET INFORMATION
# ==========================================

if not INFO_PATH.exists():
    raise FileNotFoundError(
        f"Dataset information not found: {INFO_PATH}"
    )

with open(INFO_PATH, "r") as file:
    dataset_info = json.load(file)

train_count = dataset_info["train"]["patches"]
val_count = dataset_info["validation"]["patches"]

train_steps = math.ceil(train_count / BATCH_SIZE)
val_steps = math.ceil(val_count / BATCH_SIZE)

print("\n========== DATASET INFORMATION ==========")

print("Training patches:", train_count)
print("Validation patches:", val_count)
print("Batch size:", BATCH_SIZE)

print("Training steps:", train_steps)
print("Validation steps:", val_steps)


# ==========================================
# 4. LOAD PATCHES FROM SHARDS
# ==========================================

def patch_generator(split, shuffle=False):

    shard_dir = DATA_DIR / split

    shard_files = sorted(
        shard_dir.glob("shard_*.npz")
    )

    if not shard_files:
        raise FileNotFoundError(
            f"No dataset shards found in {shard_dir}"
        )

    while True:

        files = list(shard_files)

        if shuffle:
            np.random.shuffle(files)

        for shard in files:

            with np.load(shard) as data:

                X = data["X"].astype(np.float32)
                Y = data["Y"].astype(np.float32)

            if shuffle:

                indices = np.random.permutation(len(X))

                X = X[indices]
                Y = Y[indices]

            for start in range(0, len(X), BATCH_SIZE):

                end = start + BATCH_SIZE

                yield X[start:end], Y[start:end]


# ==========================================
# 5. CREATE TENSORFLOW DATASETS
# ==========================================

output_signature = (

    tf.TensorSpec(
        shape=(None, *INPUT_SHAPE),
        dtype=tf.float32
    ),

    tf.TensorSpec(
        shape=(None, *INPUT_SHAPE),
        dtype=tf.float32
    )
)


train_dataset = tf.data.Dataset.from_generator(

    lambda: patch_generator(
        "train",
        shuffle=True
    ),

    output_signature=output_signature

).prefetch(1)


validation_dataset = tf.data.Dataset.from_generator(

    lambda: patch_generator(
        "validation",
        shuffle=False
    ),

    output_signature=output_signature

).prefetch(1)


# ==========================================
# 6. RESUME TRAINING OR BUILD NEW MODEL
# ==========================================

print("\n========== MODEL INITIALIZATION ==========")

if LATEST_MODEL_PATH.exists():

    print("\nLatest checkpoint found!")

    print("Loading:", LATEST_MODEL_PATH)

    model = tf.keras.models.load_model(
        LATEST_MODEL_PATH
    )

    print("Previous training checkpoint loaded!")

elif BEST_MODEL_PATH.exists():

    print("\nLatest checkpoint not found.")

    print("Loading previously trained best model...")

    model = tf.keras.models.load_model(
        BEST_MODEL_PATH
    )

    print("Previous best model loaded!")

else:

    print("\nNo previous checkpoint found.")

    print("Building a new CNN model...")

    model = build_cnn()

    print("New CNN model created!")


model.summary()


# ==========================================
# 7. DETERMINE COMPLETED EPOCHS
# ==========================================

initial_epoch = 0

if HISTORY_PATH.exists():

    with open(HISTORY_PATH, "r", newline="") as file:

        reader = csv.DictReader(file)

        completed_epochs = [
            row for row in reader
            if row.get("epoch", "").strip() != ""
        ]

        initial_epoch = len(completed_epochs)


print("\n========== TRAINING PROGRESS ==========")

print("Completed epochs:", initial_epoch)
print("Target epochs:", EPOCHS)
print("Remaining epochs:", max(0, EPOCHS - initial_epoch))


if initial_epoch >= EPOCHS:

    print("\nTraining has already reached the target epochs.")

    print("Increase EPOCHS if you want to continue training.")

    raise SystemExit(0)


# ==========================================
# 8. TRAINING CALLBACKS
# ==========================================

print("\n========== CONFIGURING CHECKPOINTS ==========")


latest_checkpoint = ModelCheckpoint(

    filepath=str(LATEST_MODEL_PATH),

    save_best_only=False,

    save_freq="epoch",

    verbose=1

)


best_checkpoint = ModelCheckpoint(

    filepath=str(BEST_MODEL_PATH),

    monitor="val_loss",

    mode="min",

    save_best_only=True,

    verbose=1

)

# Preserve the previous best validation loss
# when restarting training.

if HISTORY_PATH.exists():

    with open(HISTORY_PATH, "r", newline="") as file:

        reader = csv.DictReader(file)

        previous_val_losses = []

        for row in reader:

            try:
                previous_val_losses.append(
                    float(row["val_loss"])
                )
            except (ValueError, KeyError):
                pass

    if previous_val_losses:

        best_checkpoint.best = min(previous_val_losses)

        print(
            "Previous best validation loss:",
            best_checkpoint.best
        )


early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True,

    verbose=1

)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=0.00001,

    verbose=1

)


history_logger = CSVLogger(

    filename=str(HISTORY_PATH),

    append=True

)


callbacks = [

    latest_checkpoint,

    best_checkpoint,

    early_stopping,

    reduce_lr,

    history_logger

]


# ==========================================
# 9. START OR RESUME CNN TRAINING
# ==========================================

print("\n==========================================")
print("       STARTING CNN TRAINING")
print("==========================================")

print("Starting epoch:", initial_epoch + 1)
print("Final epoch:", EPOCHS)

print("Latest checkpoint:", LATEST_MODEL_PATH)

print("\nTraining in progress...\n")


history = model.fit(

    train_dataset,

    steps_per_epoch=train_steps,

    validation_data=validation_dataset,

    validation_steps=val_steps,

    initial_epoch=initial_epoch,

    epochs=EPOCHS,

    callbacks=callbacks,

    verbose=1

)


# ==========================================
# 10. SAVE FINAL MODEL
# ==========================================

print("\n========== SAVING FINAL MODEL ==========")

model.save(FINAL_MODEL_PATH)

print("Final model saved successfully!")


# ==========================================
# 11. DISPLAY TRAINING RESULTS
# ==========================================

print("\n==========================================")
print("        CNN TRAINING FINISHED")
print("==========================================")

print("\nBest model:")
print(BEST_MODEL_PATH)

print("\nLatest checkpoint:")
print(LATEST_MODEL_PATH)

print("\nFinal model:")
print(FINAL_MODEL_PATH)

print("\nTraining history:")
print(HISTORY_PATH)


if history.history.get("val_loss"):

    print("\nBest validation loss in this run:")

    print(
        min(history.history["val_loss"])
    )


if history.history.get("loss"):

    print("\nFinal training loss in this run:")

    print(
        history.history["loss"][-1]
    )


print("\nAll training results saved successfully!")
