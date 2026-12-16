"""Stacked PyTorch LSTM regressor using the last temporal output and a scalar head.
Input [batch, time, features+availability]; no spatial patch. See docs/training.md."""
from __future__ import annotations


def build_lstm(n_features: int, params: dict):
    from torch import nn
    hidden = int(params.get('hidden_size', 32))
    layers = int(params.get('num_layers', 1))
    dropout = float(params.get('dropout', 0.0))
    if min(n_features, hidden, layers) < 1 or not 0 <= dropout < 1:
        raise ValueError('LSTM: n_features/hidden_size/num_layers >= 1 y dropout en [0,1)')

    class TemporalLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(n_features, hidden, layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            if x.ndim != 3 or x.shape[-1] != n_features:
                raise ValueError(f'LSTM expects [B,T,{n_features}]; received {tuple(x.shape)}')
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :]).reshape(-1)

    return TemporalLSTM()
