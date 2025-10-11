import torch
import torch.nn as nn


def distance_matrix(x, y):
    """Compute the pairwise distance matrix between x and y.

    Args:
        x: (N, d) tensor.
        y: (M, d) tensor.
    Returns:
        (N, M) tensor, the pairwise distance matrix.
    """
    return torch.cdist(x, y)


def KDE(samples, h=0.1):
    """Modified Kernel Density Estimation (KDE) method, which only estimate the density at the given samples.

    Args:
        samples: (N, d) tensor, the samples to estimate the density.
        h: float, the bandwidth.
    Returns:
        (N,) tensor, the estimated density at the given samples.
    """
    distances = distance_matrix(samples, samples)  # (N, N)
    weights = torch.exp(-(distances**2) / (2 * h**2))  # (N,)
    weights = weights.sum(dim=-1)
    return weights / sum(weights) * samples.shape[0]


class RandomProjection(nn.Module):
    def __init__(self, in_features, out_features, normalize=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.normalize = normalize
        self.init_weight()

    def init_weight(self):
        self.linear.weight.data = torch.randn_like(self.linear.weight.data) / (
            self.in_features**0.5
        )
        if self.normalize:
            self.linear.weight.data /= self.linear.weight.data.norm(dim=1, keepdim=True)

    def forward(self, x):
        return self.linear(x)
