"""LSTM forecaster: last-timestep hidden state -> [return_z, vol_z].

Imports torch, so only the training script and (later) inference import this.
"""
from __future__ import annotations

import torch
from torch import nn


class ReturnVolLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])