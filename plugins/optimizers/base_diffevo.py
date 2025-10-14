import torch
from diffevo.optimizers.base import Optimizer
from diffevo.schedulers import DDIMSchedulerCosine
from diffevo.fitness_mappings import Identity
from diffevo.generators import BayesianGenerator

class BaseDiffEvo(Optimizer):
    def __init__(self, problem, popsize, num_step=100, noise=1.0, scaling=1.0,
                 fitness_mapping=None, scheduler=None, generator_class=BayesianGenerator,
                 generator_config={}, **kwargs):

        self.num_params = problem.dim
        self.popsize = popsize
        self.noise = noise
        self.scaling = scaling
        self.generator_class = generator_class
        self.generator_config = generator_config
        self.lower_bound = problem.lower_bound
        self.upper_bound = problem.upper_bound

        self.fitness_mapping = fitness_mapping or Identity()

        # Handle num_step from kwargs for GraphBasedDiffEvo
        if 'num_step' in kwargs:
            num_step = kwargs.get('num_step', 100)

        self.scheduler = scheduler or DDIMSchedulerCosine(num_step=num_step)
        self.alphas = [alpha for _, alpha in self.scheduler]

        # Initialize population
        self.population = torch.rand(self.popsize, self.num_params) * (self.upper_bound - self.lower_bound) + self.lower_bound
        self.step_idx = 0

    def ask(self):
        """Returns the current population of candidate solutions."""
        return self.population * self.scaling

    def tell(self, fitnesses):
        raise NotImplementedError
