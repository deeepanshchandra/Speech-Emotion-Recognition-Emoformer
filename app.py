import streamlit as st
import torch
import librosa
import numpy as np
from model import Emoformer 

# --- 1. Configuration & Labels ---
MODEL_PATH = "emoformer_tess.pth"
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise', 'surprised']
device = "cpu"

# --- 2. Load the trained model (Cached so it doesn't reload every click) ---
@st.cache_resource
def load_my_model():
    model = Emoformer(
        input_dim=128, dim=256, n_heads=8, n_blocks=4,
        ff_hidden_dim=1024, n_classes=len(EMOTION_LABELS)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

# --- 3. Audio Processing Function ---
def process_audio(audio_file, max_len=128):
    y, sr = librosa.load(audio_file, sr=None)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    if log_mel_spec.shape[1] > max_len:
        log_mel_spec = log_mel_spec[:, :max_len]
    else:
        padding = max_len - log_mel_spec.shape[1]
        log_mel_spec = np.pad(log_mel_spec, ((0, 0), (0, padding)), mode='constant')
        
    spec_tensor = torch.tensor(log_mel_spec.T, dtype=torch.float32).unsqueeze(0).to(device)
    return spec_tensor

# --- 4. Streamlit UI Design ---
st.set_page_config(page_title="AI Speech Emotion Recognizer", page_icon="🎙️")

st.title("🎙️ AI Speech Emotion Recognizer")
st.markdown("""
This web application uses a custom **Emoformer (CNN + Transformer)** architecture to detect human emotion from speech. 
Upload an audio file to see the deep learning model in action.
""")

st.divider()

uploaded_file = st.file_uploader("Upload an audio clip (.wav)", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')
    
    if st.button('Analyze Emotion', type="primary"):
        with st.spinner('Extracting Mel Spectrogram & running Emoformer...'):
            try:
                model = load_my_model()
                input_tensor = process_audio(uploaded_file)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    _, predicted_idx = torch.max(output, 1)
                
                result = EMOTION_LABELS[predicted_idx.item()].capitalize()
                
                # --- COLOR MAPPING DICTIONARY ---
                emotion_colors = {
                    'Angry': '#FF3B30',     # Red
                    'Disgust': '#FF9500',   # Orange
                    'Fear': '#AF52DE',      # Purple
                    'Happy': '#34C759',     # Green
                    'Neutral': '#007AFF',   # Blue
                    'Sad': '#8E8E93',       # Gray
                    'Surprise': '#FF2D55',  # Pink
                    'Surprised': '#FF2D55'  # Pink
                }
                
                # Get the hex color for the result, default to white/black if not found
                hex_color = emotion_colors.get(result, '#FFFFFF')
                
                # Display Results using HTML for custom colors
                st.markdown(
                    f"""
                    <div style="padding: 20px; border-radius: 10px; background-color: #f0f2f6; text-align: center; margin-top: 20px;">
                        <h3 style="margin: 0; color: #31333F;">Detected Emotion</h3>
                        <h1 style="margin: 0; color: {hex_color}; font-size: 3em; text-shadow: 1px 1px 2px rgba(0,0,0,0.1);">{result}</h1>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
                
            except Exception as e:
                st.error(f"An error occurred during processing: {e}")