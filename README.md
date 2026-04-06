# 🎙️ Speech Emotion Recognition (Emoformer)

An end-to-end Deep Learning application that detects human emotion from audio files using a custom **CNN + Transformer (Emoformer)** architecture. 

### 🚀 Overview
This project processes audio signals into Mel Spectrograms and passes them through a hybrid Emoformer model to classify speech into 8 distinct emotional states. The UI is built with Streamlit for seamless interaction.

* **Architecture:** Convolutional Neural Network (for local spectral feature extraction) combined with a Transformer Encoder (for capturing long-range temporal dependencies).
* **Emotions Detected:** Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.
* **Datasets Used:** TESS, CREMA-D, RAVDESS, SAVEE.

### 🛠️ Tech Stack
* **Deep Learning Framework:** PyTorch
* **Audio Processing:** Librosa
* **Frontend:** Streamlit
* **Language:** Python

### 📄 Research & Documentation
Included in this repository is a technical research paper authored during the development of this project, detailing the preprocessing pipeline and model architecture.

### ⚙️ How to Run Locally
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `python -m streamlit run app.py`