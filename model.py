"""
CNN + LSTM classifier for OTDR trace data.

Input  : (batch, T, 1)   — single-channel OTDR trace
CNN    : extracts local trace patterns (steps, notches, reflections, slopes)
LSTM   : models long-range dependencies along the fiber distance axis
Head   : dense logits over 5 OTDR fault classes
"""

import torch
import torch.nn as nn


class CNNLSTM(nn.Module):
    def __init__(self, n_channels: int = 1, n_classes: int = 5,
                 cnn_filters: int = 32, lstm_hidden: int = 64,
                 lstm_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        # CNN expects (batch, channels, time)
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, cnn_filters, kernel_size=7, padding=3),
            nn.BatchNorm1d(cnn_filters),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(cnn_filters, cnn_filters * 2, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_filters * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_filters * 2,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(lstm_hidden, n_classes)

    def forward(self, x):
        # x: (B, T, C) → (B, C, T) for Conv1d
        x = x.transpose(1, 2)
        feats = self.cnn(x)                 # (B, F, T')
        feats = feats.transpose(1, 2)       # (B, T', F)
        out, (h, _) = self.lstm(feats)      # h: (layers, B, H)
        h_last = h[-1]                      # (B, H)
        return self.head(self.dropout(h_last))
