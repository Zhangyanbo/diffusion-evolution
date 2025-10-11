import torch
import pytest
from src.diffevo.optimizer import DiffEvo

def fitness_function(x):
    return torch.sum(x ** 2, dim=-1)

def test_diffevo_optimizer():
    optimizer = DiffEvo(num_step=10)
    initial_population = torch.randn(100, 2)
    optimized_population = optimizer.optimize(fitness_function, initial_population)
    assert optimized_population.shape == initial_population.shape
