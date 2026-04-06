# In file: model.py

import torch
import torch.nn as nn

class CnnLstmModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        
        # --- CNN "Eyes" Part ---
        # Takes the spectrogram "image" (1 channel, 128 mel bands, 128 time steps)
        self.cnn_layers = nn.Sequential(
            # Layer 1
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 2
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Layer 3
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # --- LSTM "Ears" Part ---
        # After the CNN, the "image" is smaller. We need to find its new size.
        # The output shape of CNN will be (batch, 64, 16, 16).
        # We'll treat the time dimension (last one) as the sequence for the LSTM.
        # The feature size will be the channels * height (64 * 16 = 1024).
        self.lstm = nn.LSTM(
            input_size=1024,  # Features from CNN
            hidden_size=128,   # LSTM memory units
            num_layers=2,
            batch_first=True,  # Important for easy tensor shaping
            bidirectional=True # Looks at the sequence forwards and backwards
        )
        
        # --- Final Classifier ---
        # The LSTM output is twice the hidden size because it's bidirectional
        self.classifier = nn.Linear(128 * 2, n_classes)

    def forward(self, x):
        # Input x has shape: (batch_size, seq_length, n_mels)
        
        # 1. Add a channel dimension for the CNN
        x = x.unsqueeze(1) # Shape becomes: (batch, 1, seq_len, n_mels)
        # We need to swap seq_len and n_mels for a standard "image" shape
        x = x.permute(0, 1, 3, 2) # Shape becomes: (batch, 1, n_mels, seq_len)
        
        # 2. Pass through CNN layers
        x = self.cnn_layers(x) # Shape: (batch, 64, 16, 16)
        
        # 3. Reshape for LSTM
        # We want a sequence of shape (batch, seq_len, features)
        x = x.permute(0, 3, 1, 2) # Shape: (batch, 16, 64, 16)
        batch_size, seq_len, channels, height = x.shape
        x = x.reshape(batch_size, seq_len, channels * height) # Shape: (batch, 16, 1024)
        
        # 4. Pass through LSTM
        # We only need the output sequence, not the hidden states (hence the _)
        x, _ = self.lstm(x) # Shape: (batch, 16, 256) (256 because bidirectional)
        
        # 5. We take the output of the last time step for classification
        x = x[:, -1, :] # Shape: (batch, 256)
        
        # 6. Pass through the final classifier
        x = self.classifier(x)
        
        return x