import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Change this path to any audio file from your dataset
AUDIO_FILE_PATH = r"C:\Speech Emotion Recognition Project\Dataset\TESS Toronto emotional speech set data\OAF_happy\OAF_back_happy.wav"
OUTPUT_IMAGE_PATH = "mel_spectrogram.png"

def save_spectrogram_image(audio_path, image_path):
    """Loads an audio file, creates a Mel-spectrogram, and saves it as an image."""
    try:
        y, sr = librosa.load(audio_path, sr=None)
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(log_mel_spectrogram, sr=sr, x_axis='time', y_axis='mel')
        plt.title('Mel-Spectrogram (Input to Models)')
        plt.colorbar(format='%+2.0f dB')
        plt.tight_layout()
        
        plt.savefig(image_path)
        print(f"Spectrogram image saved to {image_path}")
        plt.close()

    except Exception as e:
        print(f"Error processing {audio_path}: {e}")

if __name__ == '__main__':
    save_spectrogram_image(AUDIO_FILE_PATH, OUTPUT_IMAGE_PATH)