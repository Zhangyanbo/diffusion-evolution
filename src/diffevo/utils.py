import torch
import torch.nn as nn
import numpy as np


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

objs = [
    "rosenbrock",
    "beale",
    "himmelblau",
    "ackley",
    "rastrigin",
    "rastrigin_4d",
    "rastrigin_32d",
    "rastrigin_256d",
]


def statistics(func):
    """apply the func to each record of a list of experiments

    Args of decorated function:
        records: list of records of experiments
            structure: experiments[experiment_1[fitness_func_1, ...], ...]

    Returns:
        list of statistics of each experiment
            structure: [num_experiments, num_fitness_funcs, *statistics]
    """

    def wrapper(records, *args, **kwargs):
        results = []
        for record in records:
            result_temp = {}
            for fitness_func in record.keys():
                result_temp[fitness_func] = func(record[fitness_func], *args, **kwargs)
            results.append(result_temp)
        return results

    return wrapper


def group(statistics: list):
    results = {}
    for measure in statistics:
        for fitness_func in measure.keys():
            if fitness_func not in results:
                results[fitness_func] = []
            results[fitness_func].append(measure[fitness_func])
    return results


def avg_group(statistics: list):
    grouped = group(statistics)
    for k, v in grouped.items():
        grouped[k] = np.mean(v, axis=0)

    return grouped


def std_group(statistics: list):
    grouped = group(statistics)
    for k, v in grouped.items():
        grouped[k] = np.std(v, axis=0)

    return grouped


def get_top_values(fitness, x, n):
    idx = np.argsort(-fitness)[:n]
    return x[idx]


@statistics
def top_rewards(record, n=None, use_x0=False):
    fitnesses = record["x0_fitness"] if use_x0 else record["fitnesses"]

    if n is not None:
        if len(fitnesses.shape) == 1:
            fitnesses = fitnesses.unsqueeze(0)
        fitnesses = fitnesses[-1]
        fitnesses = get_top_values(fitnesses, fitnesses, n)
    else:
        fitnesses = fitnesses[-1]
    return fitnesses.mean().item()


def prob(x, scale=10):
    classification = torch.round(x * scale).long()
    # count the number of points in each class, return [class, num]
    classes, num = torch.unique(classification, return_counts=True, dim=0)
    prob = num.float() / num.sum()
    return prob


def entropy(x, scale=10):
    p = prob(x, scale)
    return torch.sum(-p * torch.log2(p))


@statistics
def point_entropy(record, n=None, scale=10, use_x0=False, name=None):
    if name != "MAPElite_benchmark":
        x = record["trace"][-1]
        fitnesses = record["x0_fitness"] if use_x0 else record["fitnesses"]
    else:
        x = [p for p, r in record["maps"].values()]
        x = torch.stack(x)
        fitnesses = record["fitnesses"].unsqueeze(0)

    if n is not None:
        x = get_top_values(fitnesses[-1], x, n)
    return entropy(x, scale).item()


def normalize_observation(observation, observation_space, extreme_threshold=1e3):
    # Replace inf/-inf with threshold values
    low = np.where(
        observation_space.low < -extreme_threshold, -1, observation_space.low
    )
    high = np.where(
        observation_space.high > extreme_threshold, 1, observation_space.high
    )

    # Normalize to [-1, 1] range
    rescaled = 2 * (observation - low) / (high - low) - 1
    return rescaled * np.sqrt(3)  # scale to unit variance
