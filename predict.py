import torch
import librosa
import os
import numpy as np
from model import Emoformer

# --- 1. Configuration ---
MODEL_PATH = "emoformer_tess.pth"
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise', 'surprised']
device = "cpu"

# --- 2. Load the trained model ---
model = Emoformer(
    input_dim=128, dim=256, n_heads=8, n_blocks=4,
    ff_hidden_dim=1024, n_classes=len(EMOTION_LABELS)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# --- 3. Prediction function ---
def predict_emotion(audio_path, max_len=128):
    y, sr = librosa.load(audio_path, sr=None)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    if log_mel_spec.shape[1] > max_len:
        log_mel_spec = log_mel_spec[:, :max_len]
    else:
        padding = max_len - log_mel_spec.shape[1]
        log_mel_spec = np.pad(log_mel_spec, ((0, 0), (0, padding)), mode='constant')
        
    spec_tensor = torch.tensor(log_mel_spec.T, dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(spec_tensor)
        _, predicted_idx = torch.max(output, 1)
    
    return EMOTION_LABELS[predicted_idx.item()]

if __name__ == '__main__':
    # Change this path to the .wav file you want to test
    TEST_AUDIO_PATH = r"C:\Speech Emotion Recognition Project\Dataset\CREMA-D\1001_TSI_SAD_XX.wav"
    
    if os.path.exists(TEST_AUDIO_PATH):
        predicted_emotion = predict_emotion(TEST_AUDIO_PATH)
        print(f"The predicted emotion for the audio file is: {predicted_emotion}")
    else:
        print(f"Error: The file '{TEST_AUDIO_PATH}' was not found. Please update the path in predict.py.")