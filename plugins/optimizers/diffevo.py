from typing import Callable, Optional
import torch
from diffevo.schedulers import DDIMScheduler, DDIMSchedulerCosine
from diffevo.fitness_mappings import Identity
from diffevo.generators import BayesianGenerator
from diffevo.optimizers.base import Optimizer

class DiffEvo(Optimizer):
    def __init__(self, num_params, popsize, num_step=100, noise=1.0, scaling=1.0,
                 fitness_mapping=None, scheduler=None, generator_class=BayesianGenerator,
                 generator_config={}, lower_bound=-1.0, upper_bound=1.0):

        self.num_params = num_params
        self.popsize = popsize
        self.num_step = num_step
        self.scaling = scaling
        self.noise = noise
        self.generator_class = generator_class
        self.generator_config = generator_config
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

        self.fitness_mapping = fitness_mapping or Identity()

        # Schedulers are iterators, so we convert it to a list of alphas upfront
        self.scheduler = scheduler or DDIMSchedulerCosine(num_step=self.num_step)
        self.alphas = [alpha for _, alpha in self.scheduler]

        # Initialize population within the given bounds
        self.population = torch.rand(self.popsize, self.num_params) * (self.upper_bound - self.lower_bound) + self.lower_bound
        self.step_idx = 0

    def ask(self):
        return self.population * self.scaling

    def tell(self, fitnesses):
        if self.step_idx >= len(self.alphas):
            return

        alpha = self.alphas[self.step_idx]

        generator = self.generator_class(
            self.population,
            self.fitness_mapping(fitnesses),
            alpha,
            **self.generator_config,
        )
        self.population = generator(noise=self.noise)
        self.step_idx += 1
