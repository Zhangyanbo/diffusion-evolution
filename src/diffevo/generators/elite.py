import torch

from .base import BaseGenerator


class EliteGenerator(BaseGenerator):
    """
    A generator that selects the top `k` individuals from the population based on fitness.
    """

    def __init__(self, x, fitness, alpha, k: int = 1):
        self.x = x
        self.fitness = fitness
        self.k = k

    def generate(self, noise: float = 1.0, return_x0: bool = False):
        _, indices = torch.topk(self.fitness, self.k)
        elites = self.x[indices]
        # For simplicity, we just repeat the elites to form the next generation
        # A more sophisticated implementation could involve crossover and mutation
        next_generation = elites.repeat(len(self.x) // self.k + 1, 1)[: len(self.x)]
        if return_x0:
            return next_generation, next_generation
        else:
            return next_generation
