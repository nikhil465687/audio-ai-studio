# Audio Noise Reduction — AI Speech Enhancement

An AI-powered audio denoising application built using Python, TensorFlow, and Convolutional Neural Networks (CNNs). The system processes audio recordings to reduce unwanted background noise while preserving important speech characteristics.

The project includes a trained CNN model and a Streamlit web interface that allows users to upload audio, enhance recordings, compare results, and download the processed audio.

## Project Overview

Background noise can reduce speech clarity and make audio recordings difficult to understand. This project explores deep learning-based audio enhancement using a Convolutional Neural Network.

The application uses Short-Time Fourier Transform (STFT) representations to process audio in the frequency domain. A trained CNN estimates a cleaner magnitude spectrogram, which is reconstructed into an audio signal using the original phase.

Additional spectral noise suppression and low-frequency reduction controls are available in the application.

## Features

- CNN-based audio denoising.
- Audio upload through a Streamlit interface.
- Automatic conversion to 48 kHz mono audio.
- Additional noise suppression control.
- Low-frequency noise reduction control.
- Original and enhanced audio playback.
- Waveform comparison.
- Spectrogram comparison.
- Download enhanced recordings in WAV format.
- Pretrained CNN models included in the repository.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | CNN model development and inference |
| Librosa | Audio processing and STFT |
| NumPy | Numerical computation |
| SciPy | Signal processing |
| SoundFile | Audio reading and writing |
| Matplotlib | Waveform and spectrogram visualization |
| Streamlit | Interactive web application |

## Project Structure

```text
audio-noise-reduction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── audio_denoising_cnn.keras
│   ├── best_audio_denoising_cnn.keras
│   ├── final_audio_denoising_cnn.keras
│   └── training_history.csv
│
├── src/
│   ├── add_noise.py
│   ├── audio_processor.py
│   ├── cnn_model.py
│   ├── evaluate_audio.py
│   ├── evaluate_cnn.py
│   ├── noise_reduction.py
│   ├── prepare_cnn_data.py
│   ├── prepare_dataset.py
│   ├── train_cnn.py
│   ├── verify_dataset.py
│   ├── visualize_results.py
│   └── visualize_spectrogram.py
│
├── notebooks/
│
└── results/
    ├── cnn_evaluation/
    └── visualizations/
```

Note: The training dataset is not included in the GitHub repository. The pretrained models are included so users can run the application without training the CNN again.

## CNN Architecture

The project uses a convolutional neural network that accepts spectrogram patches with an input shape of:

`(1025, 128, 1)`

| Layer | Filters | Kernel | Activation |
|---|---:|---|---|
| Conv2D | 16 | 3 × 3 | ReLU |
| Conv2D | 32 | 3 × 3 | ReLU |
| Conv2D | 32 | 3 × 3 | ReLU |
| Conv2D | 16 | 3 × 3 | ReLU |
| Conv2D | 1 | 3 × 3 | ReLU |

**Model configuration**

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Absolute Error (MAE)
- Training epochs: 20
- Trainable parameters: 18,817

## Audio Processing Pipeline

1. Load the input audio recording.
2. Convert the recording to mono at 48 kHz.
3. Calculate the Short-Time Fourier Transform.
4. Apply logarithmic magnitude compression.
5. Divide the spectrogram into patches of 128 frames.
6. Process the patches through the trained CNN.
7. Reconstruct the enhanced magnitude spectrogram.
8. Combine the enhanced magnitude with the original noisy phase.
9. Apply optional additional spectral noise suppression.
10. Apply optional low-frequency rumble reduction.
11. Reconstruct and export the enhanced audio.

## Model Evaluation Results

The trained CNN was evaluated using 824 test recordings.

| Evaluation Metric | Result |
|---|---:|
| Average Noisy SNR | 8.39 dB |
| Average Enhanced SNR | 16.28 dB |
| Average SNR Improvement | **7.89 dB** |
| Average MAE | 0.00795 |

These results are based on the project's test dataset and reference clean recordings. They do not guarantee the same improvement for every new recording.

## Installation and Usage on Your Own Computer

You can run this project locally without needing to retrain the CNN.

### Requirements

- Python installed on your computer.
- Git.
- Internet connection for initial installation.
- Sufficient memory to load TensorFlow and process audio.
- A WAV audio recording for testing.

### Step 1: Install Git and Python

Install Git from:

https://git-scm.com/downloads

Install Python from:

https://www.python.org/downloads/

Use a Python version compatible with the TensorFlow version listed in `requirements.txt`.

Verify the installations:

```bash
python --version
git --version
```

On some macOS or Linux systems, use `python3` instead of `python`.

### Step 2: Clone the GitHub Repository

Open Terminal on macOS/Linux or PowerShell on Windows.

Run:

```bash
git clone https://github.com/nikhil465687/audio-noise-reduction.git
```

Enter the project directory:

```bash
cd audio-noise-reduction
```

### Step 3: Create a Virtual Environment

**macOS / Linux**

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### Step 4: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Installation may take several minutes because TensorFlow and its dependencies can be relatively large.

### Step 5: Run the Application

Make sure you are in the main project directory and the virtual environment is activated.

Run:

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

http://localhost:8501

If it does not open automatically, copy that address into your browser.

### Step 6: Enhance Your Audio

1. Open the Audio AI Studio application.
2. Upload a WAV audio recording.
3. Adjust the additional noise suppression setting if needed.
4. Adjust the low-frequency rumble reduction setting if needed.
5. Select **Enhance Audio**.
6. Listen to the original and enhanced recordings.
7. Compare the waveforms and spectrograms.
8. Download your enhanced audio as a WAV file.

### Step 7: Stop the Application

To stop the local Streamlit application, return to the terminal and press:

```text
Ctrl + C
```

To deactivate your virtual environment:

```bash
deactivate
```

## Running on Different Devices

The application runs locally on the computer where it is installed.

Each user can clone the repository, create their own virtual environment, install dependencies, and run the application independently.

The application does not require access to your personal computer or GitHub account after the repository and required model files have been downloaded.

## Training the CNN Again

The repository includes pretrained models, so retraining is not necessary for normal application usage.

To train the model again, you will need to obtain and prepare the compatible clean and noisy audio dataset.

The training data is not included in this repository.

The main training script is:

```bash
python src/train_cnn.py
```

Follow the dataset preparation scripts and configuration in the source code before starting a new training run.

## Limitations

- The current CNN was trained on a particular dataset and may not generalize equally well to every type of noise.
- Very strong background noise can affect speech quality.
- Additional spectral suppression can sometimes remove quiet speech components.
- Low-frequency reduction can affect low-pitched voices.
- The application currently accepts WAV uploads.
- Audio enhancement quality depends on recording conditions and noise characteristics.

## Future Improvements

- Expand training data with diverse real-world noise types.
- Improve generalization across different environments.
- Explore more advanced speech enhancement architectures.
- Improve noise estimation and suppression.
- Support additional audio formats.
- Optimize inference speed.
- Add objective and perceptual audio quality metrics.

## Author

**Nikhil Rathore**

GitHub: https://github.com/nikhil465687

## License

This project is available for educational and research purposes. Add a suitable open-source license before allowing others to reuse or redistribute the code and model files.
