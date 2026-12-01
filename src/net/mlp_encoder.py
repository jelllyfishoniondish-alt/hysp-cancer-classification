import torch.nn as nn


class MLPEncoder(nn.Module):
    """Encoder for tabular data (gene expression), used in place of ST-GCN.

    in_channels -> hidden_dims[0] -> ... -> out_channels
    Each layer is Linear + BatchNorm + ReLU (+ Dropout on hidden layers). Like ST-GCN after its
    global pooling, the output is a (N, out_channels) non-negative feature vector.
    """

    def __init__(self, in_channels, out_channels=1024, hidden_dims=(2048,), dropout=0.1, **kwargs):
        super().__init__()
        layers = []
        dim = in_channels
        hidden_dims = list(hidden_dims or [])
        for i, next_dim in enumerate(hidden_dims + [out_channels]):
            layers += [nn.Linear(dim, next_dim), nn.BatchNorm1d(next_dim), nn.ReLU(inplace=True)]
            if i < len(hidden_dims) and dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim = next_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1).float())
