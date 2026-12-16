"""Spatial PyTorch CNN: configurable convolutions and a center-pixel scalar head.
Input [batch, features+availability, patch, patch]. See docs/training.md."""
from __future__ import annotations


def build_cnn2d(n_features: int, params: dict):
    from torch import nn
    hidden = int(params.get('hidden_size', 32))
    dropout = float(params.get('dropout', 0.0))
    layers = int(params.get('num_layers', 2))
    kernel = int(params.get('kernel_size', 3))
    if n_features < 1 or hidden < 1 or layers < 1:
        raise ValueError('CNN2D: n_features, hidden_size and num_layers must be >= 1')
    if kernel < 1 or kernel % 2 != 1:
        raise ValueError('CNN2D: kernel_size must be a positive odd integer')
    if not 0 <= dropout < 1:
        raise ValueError('CNN2D: dropout must lie in [0,1)')

    class SpatialCNN(nn.Module):
        def __init__(self):
            super().__init__()
            blocks = []
            in_channels = n_features
            for _ in range(layers):
                blocks.extend((nn.Conv2d(in_channels, hidden, kernel_size=kernel,
                                          padding=kernel // 2), nn.ReLU()))
                in_channels = hidden
            self.features = nn.Sequential(*blocks)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            if x.ndim != 4 or x.shape[1] != n_features:
                raise ValueError(f'CNN2D expects [B,{n_features},P,P]; received {tuple(x.shape)}')
            features = self.features(x)
            cy, cx = features.shape[-2] // 2, features.shape[-1] // 2
            return self.head(features[:, :, cy, cx]).reshape(-1)

    return SpatialCNN()
