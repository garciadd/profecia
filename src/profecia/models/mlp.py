"""Dense PyTorch regressor: Linear/activation/Dropout hidden blocks and a scalar head.
Input [batch, features]; no temporal or spatial window. See docs/training.md."""


def build_mlp(n_features, params):
    from torch import nn
    sizes = params.get("hidden_layer_sizes", [64, 32])
    sizes = [sizes] if isinstance(sizes, int) else list(sizes)
    dropout = float(params.get("dropout", 0.))
    activation = params.get("activation", "relu")
    activations = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
    if not sizes or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in sizes):
        raise ValueError("hidden_layer_sizes: entero o lista de enteros positivos")
    if activation not in activations or not 0 <= dropout < 1:
        raise ValueError("MLP: activation=relu/tanh/gelu, dropout must lie in [0,1)")
    class FullyConnected(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            last = n_features
            for width in sizes:
                layers.extend([nn.Linear(last, width), activations[activation](), nn.Dropout(dropout)])
                last = width
            layers.append(nn.Linear(last, 1))
            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x).reshape(-1)
    return FullyConnected()
