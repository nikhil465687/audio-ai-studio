
import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
import matplotlib.pyplot as plt
import tempfile
import os
import io

from scipy.ndimage import median_filter, gaussian_filter1d


# =========================================================
# CONFIGURATION
# =========================================================

SR = 48000
N_FFT = 2048
HOP_LENGTH = 512
PATCH_FRAMES = 128

MODEL_PATH = "models/best_audio_denoising_cnn.keras"


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Audio AI Studio",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# MINIMAL DARK THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #111318;
    color: #E5E7EB;
}

header[data-testid="stHeader"] {
    background-color: #111318;
}

section[data-testid="stSidebar"] {
    background-color: #17191F;
    border-right: 1px solid #30343D;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F3F4F6 !important;
    font-weight: 650 !important;
}

p, label {
    color: #B8BBC4;
}

.hero {
    background-color: #191C23;
    padding: 30px;
    border: 1px solid #30343D;
    border-radius: 12px;
    margin-bottom: 28px;
}

.hero-title {
    color: #F3F4F6;
    font-size: 30px;
    font-weight: 700;
    margin: 12px 0;
}

.hero-subtitle {
    color: #A1A1AA;
    font-size: 14px;
    line-height: 1.7;
}

.section-card {
    background-color: #191C23;
    border: 1px solid #30343D;
    border-radius: 12px;
    padding: 22px;
    margin-bottom: 18px;
}

.metric-card {
    background-color: #191C23;
    border: 1px solid #30343D;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
}

.metric-label {
    color: #A1A1AA;
    font-size: 13px;
}

.metric-value {
    color: #93B4F5;
    font-size: 24px;
    font-weight: 650;
    margin-top: 6px;
}

.small-muted {
    color: #9297A3;
    font-size: 12px;
    line-height: 1.7;
}

.stButton > button {
    background-color: #315FAD;
    color: white;
    border: 1px solid #315FAD;
    border-radius: 8px;
    min-height: 42px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #254D90;
    border-color: #254D90;
    color: white;
}

.stDownloadButton > button {
    background-color: #20232A;
    color: #D1D5DB;
    border: 1px solid #3A3F49;
    border-radius: 8px;
    min-height: 42px;
}

.stDownloadButton > button:hover {
    background-color: #292E38;
    color: white;
    border-color: #555D6B;
}

div[data-testid="stFileUploader"] {
    background-color: #191C23;
    border: 1px dashed #444B59;
    border-radius: 10px;
    padding: 14px;
}

div[data-testid="stExpander"] {
    background-color: #191C23;
    border: 1px solid #30343D;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    color: #B8BBC4;
}

.stTabs [aria-selected="true"] {
    color: #93B4F5 !important;
}

hr {
    border-color: #30343D;
}

div[data-testid="stAudio"] {
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD TRAINED CNN MODEL
# =========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


# =========================================================
# CNN AUDIO ENHANCEMENT
# ORIGINAL NON-OVERLAPPING INFERENCE
# =========================================================

def enhance_audio(audio, model):

    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    magnitude = np.abs(stft)
    phase = np.angle(stft)

    compressed = np.log1p(magnitude)

    enhanced_frames = []

    total_frames = compressed.shape[1]

    for start in range(0, total_frames, PATCH_FRAMES):

        patch = compressed[:, start:start + PATCH_FRAMES]

        original_width = patch.shape[1]

        if original_width < PATCH_FRAMES:

            patch = np.pad(
                patch,
                ((0, 0), (0, PATCH_FRAMES - original_width)),
                mode="constant"
            )

        model_input = patch[np.newaxis, :, :, np.newaxis]

        prediction = model.predict(
            model_input,
            verbose=0
        )[0, :, :, 0]

        prediction = prediction[:, :original_width]

        enhanced_frames.append(prediction)

    enhanced_compressed = np.concatenate(
        enhanced_frames,
        axis=1
    )

    enhanced_magnitude = np.expm1(
        np.maximum(enhanced_compressed, 0)
    )

    enhanced_stft = enhanced_magnitude * np.exp(1j * phase)

    enhanced_audio = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(audio)
    )

    return enhanced_audio


# =========================================================
# ADDITIONAL NOISE SUPPRESSION
# =========================================================

def additional_noise_suppression(audio, strength):

    if strength == 0:
        return audio

    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    magnitude = np.abs(stft)
    phase = np.angle(stft)

    frame_energy = np.mean(magnitude, axis=0)

    threshold = np.percentile(frame_energy, 20)

    quiet_frames = magnitude[:, frame_energy <= threshold]

    if quiet_frames.shape[1] == 0:
        return audio

    noise_profile = np.median(
        quiet_frames,
        axis=1
    )

    noise_profile = median_filter(
        noise_profile,
        size=9
    )

    noise_profile = gaussian_filter1d(
        noise_profile,
        sigma=2
    )

    alpha = strength / 60.0

    mask = 1 - (
        alpha * noise_profile[:, np.newaxis]
        / (magnitude + 1e-8)
    )

    mask = np.maximum(mask, 0.20)

    enhanced_magnitude = magnitude * mask

    enhanced_stft = enhanced_magnitude * np.exp(1j * phase)

    result = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(audio)
    )

    return result


# =========================================================
# LOW-FREQUENCY RUMBLE REDUCTION
# =========================================================

def reduce_rumble(audio, strength):

    if strength == 0:
        return audio

    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    magnitude = np.abs(stft)
    phase = np.angle(stft)

    frequencies = librosa.fft_frequencies(
        sr=SR,
        n_fft=N_FFT
    )

    rumble_curve = np.exp(
        -0.5 * ((frequencies - 90) / 85) ** 2
    )

    max_attenuation = 0.75

    reduction = (strength / 100.0) * max_attenuation

    gain = 1 - reduction * rumble_curve

    gain = np.clip(gain, 0.25, 1.0)

    enhanced_magnitude = magnitude * gain[:, np.newaxis]

    enhanced_stft = enhanced_magnitude * np.exp(1j * phase)

    result = librosa.istft(
        enhanced_stft,
        hop_length=HOP_LENGTH,
        length=len(audio)
    )

    return result


# =========================================================
# WAVEFORM VISUALIZATION
# =========================================================

def plot_waveforms(original, cnn_audio, final_audio):

    signals = [
        original,
        cnn_audio,
        final_audio
    ]

    titles = [
        "Original Audio",
        "CNN Enhanced Audio",
        "Final Enhanced Audio"
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 7)
    )

    for ax, signal, title in zip(axes, signals, titles):

        times = np.arange(len(signal)) / SR

        ax.plot(
            times,
            signal,
            linewidth=0.5
        )

        ax.set_title(title, color="#E5E7EB")
        ax.set_xlabel("Time (seconds)", color="#B8BBC4")
        ax.set_ylabel("Amplitude", color="#B8BBC4")

        ax.set_facecolor("#191C23")
        ax.tick_params(colors="#B8BBC4")

        for spine in ax.spines.values():
            spine.set_color("#444B59")

    fig.patch.set_facecolor("#111318")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# SPECTROGRAM VISUALIZATION
# =========================================================

def plot_spectrograms(original, cnn_audio, final_audio):

    signals = [
        original,
        cnn_audio,
        final_audio
    ]

    titles = [
        "Original Audio",
        "CNN Enhanced Audio",
        "Final Enhanced Audio"
    ]

    magnitudes = [
        np.abs(
            librosa.stft(
                signal,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH
            )
        )
        for signal in signals
    ]

    reference = max(
        np.max(magnitude)
        for magnitude in magnitudes
    )

    reference = max(reference, 1e-10)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9)
    )

    for ax, magnitude, title in zip(
        axes,
        magnitudes,
        titles
    ):

        D = librosa.amplitude_to_db(
            magnitude,
            ref=reference,
            top_db=80
        )

        ax.imshow(
            D,
            origin="lower",
            aspect="auto",
            extent=[
                0,
                magnitude.shape[1] * HOP_LENGTH / SR,
                0,
                SR / 2
            ],
            vmin=-80,
            vmax=0,
            cmap="gray"
        )

        ax.set_title(title, color="#E5E7EB")
        ax.set_ylabel("Frequency (Hz)", color="#B8BBC4")
        ax.tick_params(colors="#B8BBC4")

    axes[-1].set_xlabel(
        "Time (seconds)",
        color="#B8BBC4"
    )

    fig.patch.set_facecolor("#111318")

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# AUDIO EXPORT
# =========================================================

def audio_to_wav_bytes(audio):

    buffer = io.BytesIO()

    sf.write(
        buffer,
        audio,
        SR,
        format="WAV"
    )

    return buffer.getvalue()


# =========================================================
# HERO SECTION
# =========================================================

st.html("""
<div class="hero">

    <div style="
        font-size:12px;
        color:#93B4F5;
        font-weight:600;
        letter-spacing:2px;
    ">
        AUDIO AI STUDIO
    </div>

    <div class="hero-title">
        Clearer audio. Less noise.
    </div>

    <div class="hero-subtitle">
        AI-powered speech enhancement and background noise reduction.
        Upload a recording to get started.
    </div>

</div>
""")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## Audio AI Studio")

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Audio Enhancement",
            "About the Project"
        ]
    )

    st.markdown("---")

    st.markdown("### System Information")

    st.html("""
    <div class="small-muted">
        Model: CNN Audio Denoising<br>
        Sample Rate: 48 kHz<br>
        Processing: STFT + CNN<br>
        Output: WAV Audio
    </div>
    """)

    st.markdown("---")

    st.markdown(
        '<p class="small-muted">Speech Enhancement System</p>',
        unsafe_allow_html=True
    )


# =========================================================
# ABOUT PAGE
# =========================================================

if page == "About the Project":

    st.title("About the Project")

    st.html("""
    <div class="section-card">

        <h3>Audio AI Studio</h3>

        <p>
        This application uses a trained convolutional neural network
        to reduce background noise from audio recordings.
        </p>

        <h3>Technologies</h3>

        <ul>
            <li>Python</li>
            <li>TensorFlow and Keras</li>
            <li>Librosa</li>
            <li>NumPy</li>
            <li>Streamlit</li>
            <li>SoundFile</li>
        </ul>

        <h3>Processing Pipeline</h3>

        <ol>
            <li>Upload audio.</li>
            <li>Convert audio to 48 kHz mono.</li>
            <li>Calculate the Short-Time Fourier Transform.</li>
            <li>Process spectrogram patches using the CNN.</li>
            <li>Apply optional additional noise suppression.</li>
            <li>Reconstruct the enhanced audio.</li>
            <li>Download the result.</li>
        </ol>

    </div>
    """)


# =========================================================
# AUDIO ENHANCEMENT PAGE
# =========================================================

else:

    st.title("Audio Enhancement")

    st.markdown(
        "Upload a WAV recording to enhance speech and reduce background noise."
    )

    uploaded_file = st.file_uploader(
        "Upload your audio recording",
        type=["wav"],
        help="Select a WAV audio file."
    )

    # -----------------------------------------------------
    # ENHANCEMENT SETTINGS
    # -----------------------------------------------------

    with st.expander(
        "Enhancement Settings",
        expanded=True
    ):

        col1, col2 = st.columns(2)

        with col1:

            noise_strength = st.slider(
                "Additional Noise Suppression",
                min_value=0,
                max_value=60,
                value=20
            )

        with col2:

            rumble_strength = st.slider(
                "Low-Frequency Rumble Reduction",
                min_value=0,
                max_value=100,
                value=30
            )

        st.caption(
            "Higher values apply stronger processing and may affect speech quality."
        )

    # -----------------------------------------------------
    # FILE UPLOAD AND READING
    # -----------------------------------------------------

    if uploaded_file is not None:

        try:

            audio_bytes = uploaded_file.getvalue()

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            ) as temp_file:

                temp_file.write(audio_bytes)
                temp_path = temp_file.name

            try:

                audio, original_sr = librosa.load(
                    temp_path,
                    sr=SR,
                    mono=True
                )

            finally:

                os.remove(temp_path)

            if len(audio) == 0:
                st.error("The uploaded audio is empty.")
                st.stop()

            duration = len(audio) / SR

            # -------------------------------------------------
            # RECORDING INFORMATION
            # -------------------------------------------------

            st.markdown("### Recording Information")

            c1, c2, c3 = st.columns(3)

            with c1:

                st.html(f"""
                <div class="metric-card">
                    <div class="metric-label">Duration</div>
                    <div class="metric-value">{duration:.2f}s</div>
                </div>
                """)

            with c2:

                st.html("""
                <div class="metric-card">
                    <div class="metric-label">Sample Rate</div>
                    <div class="metric-value">48 kHz</div>
                </div>
                """)

            with c3:

                st.html("""
                <div class="metric-card">
                    <div class="metric-label">Channels</div>
                    <div class="metric-value">Mono</div>
                </div>
                """)

            st.markdown("---")

            st.markdown("### Original Recording")

            st.audio(
                audio_bytes,
                format="audio/wav"
            )

            # -------------------------------------------------
            # ENHANCE AUDIO
            # -------------------------------------------------

            if st.button(
                "Enhance Audio",
                type="primary",
                use_container_width=True
            ):

                try:

                    progress = st.progress(0)

                    status = st.empty()

                    status.info("Loading trained CNN model...")

                    model = load_model()

                    progress.progress(15)

                    status.info("Processing audio with CNN...")

                    cnn_audio = enhance_audio(
                        audio,
                        model
                    )

                    progress.progress(55)

                    status.info("Applying additional noise suppression...")

                    suppressed_audio = additional_noise_suppression(
                        cnn_audio,
                        noise_strength
                    )

                    progress.progress(75)

                    status.info("Applying final audio enhancement...")

                    final_audio = reduce_rumble(
                        suppressed_audio,
                        rumble_strength
                    )

                    progress.progress(100)

                    status.success("Audio enhancement completed.")

                    st.session_state["audio_original"] = audio
                    st.session_state["audio_cnn"] = cnn_audio
                    st.session_state["audio_final"] = final_audio
                    st.session_state["processed_file"] = uploaded_file.name

                except Exception as e:

                    st.error(f"Audio processing failed: {e}")

            # -------------------------------------------------
            # DISPLAY RESULTS
            # -------------------------------------------------

            if (
                "audio_final" in st.session_state
                and st.session_state.get("processed_file") == uploaded_file.name
            ):

                original = st.session_state["audio_original"]
                cnn_audio = st.session_state["audio_cnn"]
                final_audio = st.session_state["audio_final"]

                st.markdown("---")

                st.markdown("## Enhancement Results")

                st.success("Your enhanced audio is ready.")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.markdown("### Original")

                    st.audio(
                        original,
                        sample_rate=SR
                    )

                with col2:

                    st.markdown("### CNN Enhanced")

                    st.audio(
                        cnn_audio,
                        sample_rate=SR
                    )

                with col3:

                    st.markdown("### Final Enhanced")

                    st.audio(
                        final_audio,
                        sample_rate=SR
                    )

                # -------------------------------------------------
                # DOWNLOADS
                # -------------------------------------------------

                st.markdown("---")

                st.markdown("## Download Enhanced Audio")

                cnn_bytes = audio_to_wav_bytes(cnn_audio)

                final_bytes = audio_to_wav_bytes(final_audio)

                d1, d2 = st.columns(2)

                with d1:

                    st.download_button(
                        "Download CNN Audio",
                        data=cnn_bytes,
                        file_name="cnn_enhanced.wav",
                        mime="audio/wav",
                        use_container_width=True
                    )

                with d2:

                    st.download_button(
                        "Download Final Audio",
                        data=final_bytes,
                        file_name="final_enhanced.wav",
                        mime="audio/wav",
                        use_container_width=True
                    )

                # -------------------------------------------------
                # VISUAL ANALYSIS
                # -------------------------------------------------

                st.markdown("---")

                st.markdown("## Audio Analysis")

                tab1, tab2 = st.tabs(
                    [
                        "Waveform Comparison",
                        "Spectrogram Comparison"
                    ]
                )

                with tab1:

                    st.markdown(
                        "Amplitude comparison over time."
                    )

                    plot_waveforms(
                        original,
                        cnn_audio,
                        final_audio
                    )

                with tab2:

                    st.markdown(
                        "Frequency distribution before and after enhancement."
                    )

                    plot_spectrograms(
                        original,
                        cnn_audio,
                        final_audio
                    )

        except Exception as e:

            st.error(
                f"Could not read the uploaded audio: {e}"
            )

    # -----------------------------------------------------
    # EMPTY UPLOAD STATE
    # -----------------------------------------------------

    else:

        st.html("""
        <div class="section-card" style="
            text-align:center;
            padding:55px 20px;
        ">

            <h3>Ready to enhance your audio?</h3>

            <p class="small-muted">
                Upload a WAV recording above to get started.
            </p>

        </div>
        """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.html("""
<div style="
    text-align:center;
    padding:12px;
    color:#9297A3;
    font-size:12px;
">
    AUDIO AI STUDIO<br>
    CNN-Based Audio Enhancement System
</div>
""")
