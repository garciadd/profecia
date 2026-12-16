"""Stacked ConvLSTM regressor; legacy one-layer weight keys stay unchanged.

Each layer has independent recurrent hidden/cell states. All layers share the
configured hidden width. Dropout remains in the output head, as in old models.
Input: [batch, time, features+availability, patch, patch].
"""
from __future__ import annotations


def build_convlstm(n_features: int, params: dict):
    import torch
    from torch import nn
    hidden = int(params.get('hidden_size', 32))
    dropout = float(params.get('dropout', 0.0))
    layers = params.get('num_layers', 1)
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
        raise ValueError('ConvLSTM num_layers must be a positive integer')
    if n_features < 1 or hidden < 1 or not 0 <= dropout < 1:
        raise ValueError('ConvLSTM: n_features/hidden_size >= 1 and dropout in [0,1)')

    class ConvLSTMCell(nn.Module):
        def __init__(self, input_channels):
            super().__init__()
            self.gates = nn.Conv2d(input_channels + hidden, 4 * hidden, 3, padding=1)

        def forward(self, x, h, c):
            i, f, o, g = self.gates(torch.cat((x, h), dim=1)).chunk(4, dim=1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            return torch.sigmoid(o) * torch.tanh(c), c

    class ConvLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            # Keep cell.gates.* and head.* unchanged for existing one-layer weights.
            self.cell = ConvLSTMCell(n_features)
            self.extra_cells = nn.ModuleList(ConvLSTMCell(hidden) for _ in range(layers - 1))
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            if x.ndim != 5 or x.shape[2] != n_features or x.shape[1] < 1:
                raise ValueError(f'ConvLSTM expects [B,T,{n_features},P,P] with T>=1; received {tuple(x.shape)}')
            batch, steps, channels, height, width = x.shape
            states = [x.new_zeros((batch, hidden, height, width)) for _ in range(layers)]
            cells = [torch.zeros_like(h) for h in states]
            for t in range(steps):
                states[0], cells[0] = self.cell(x[:, t], states[0], cells[0])
                for level, cell in enumerate(self.extra_cells, 1):
                    states[level], cells[level] = cell(states[level - 1], states[level], cells[level])
            return self.head(states[-1][:, :, height // 2, width // 2]).reshape(-1)

    return ConvLSTM()
