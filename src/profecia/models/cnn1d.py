"""Temporal PyTorch CNN: two kernel-3 convolutions, mean pooling and a scalar head.
Input [batch, time, features+availability]; no spatial patch. See docs/training.md."""
from __future__ import annotations


def build_cnn1d(n_features: int, params: dict):
    from torch import nn
    hidden = int(params.get('hidden_size', 32))
    dropout = float(params.get('dropout', 0.0))
    if n_features < 1 or hidden < 1 or not 0 <= dropout < 1:
        raise ValueError('CNN1D: n_features/hidden_size > 0 and 0 <= dropout < 1')

    class TemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = nn.Sequential(
                nn.Conv1d(n_features, hidden, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                nn.Linear(hidden, 1))

        def forward(self, x):
            if x.ndim != 3 or x.shape[-1] != n_features:
                raise ValueError(f'CNN1D expects [B,T,{n_features}]; received {tuple(x.shape)}')
            return self.network(x.transpose(1, 2)).reshape(-1)

    return TemporalCNN()
