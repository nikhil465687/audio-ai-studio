
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn():

    # Input spectrogram dimensions
    input_shape = (1025, 128, 1)

    inputs = layers.Input(shape=input_shape)

    # First convolution layer
    x = layers.Conv2D(
        16,
        (3, 3),
        padding="same",
        activation="relu"
    )(inputs)

    # Second convolution layer
    x = layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    # Third convolution layer
    x = layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    # Fourth convolution layer
    x = layers.Conv2D(
        16,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    # Predict clean spectrogram
    outputs = layers.Conv2D(
        1,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="Audio_Denoising_CNN"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="mean_absolute_error",
        metrics=["mae"]
    )

    return model


if __name__ == "__main__":

    model = build_cnn()

    model.summary()

    print("\nCNN model created successfully!")

    print(
        "\nInput shape:",
        model.input_shape
    )

    print(
        "Output shape:",
        model.output_shape
    )

    # Save model architecture and weights
    output_path = (
        "models/audio_denoising_cnn.keras"
    )

    import os
    os.makedirs("models", exist_ok=True)

    model.save(output_path)

    print("\nModel saved at:", output_path)
