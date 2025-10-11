from typing import Callable, List, Optional, Tuple, Union

import torch
from tqdm import tqdm

from .base import BaseOptimizer
from ..schedulers import DDIMScheduler
from ..fitness_mappings import Identity
from ..generators import BayesianGenerator


class DiffEvo(BaseOptimizer):
    """Diffusion evolution algorithm for optimization.
    This class implements the core logic of the Diffusion Evolution algorithm.
    It provides a simple interface to run the optimization process.
    Example:
        ```python
        optimizer = DiffEvo(num_step=100)
        optimized_population, trace, fitness_counts = optimizer.optimize(
            fitness_function,
            initial_population,
            trace=True
        )
        ```
    """

    def __init__(
        self,
        num_step: int = 100,
        noise: float = 1.0,
        scaling: float = 1.0,
        fitness_mapping: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        scheduler: Optional[DDIMScheduler] = None,
        generator_class: type = BayesianGenerator,
        generator_config: dict = {},
    ):
        """
        Initializes the DiffEvo optimizer.
        Args:
            num_step: The number of steps to evolve the population.
            noise: The scaling factor for the noise added during the DDIM step.
            scaling: The scaling factor for the population.
            fitness_mapping: A function that maps fitness values to probabilities.
                             If None, an identity mapping is used.
            scheduler: The scheduler for the diffusion process.
                       If None, a DDIMScheduler is used.
            generator_class: The class of the generator to use.
            generator_config: The configuration for the generator.
        """
        self.num_step = num_step
        self.scaling = scaling
        self.noise = noise
        self.generator_class = generator_class
        self.generator_config = generator_config

        if fitness_mapping is None:
            self.fitness_mapping = Identity()
        else:
            self.fitness_mapping = fitness_mapping

        if scheduler is None:
            self.scheduler = DDIMScheduler(self.num_step)
        else:
            self.scheduler = scheduler

    def optimize(
        self,
        fitness_function: Callable[[torch.Tensor], torch.Tensor],
        initial_population: torch.Tensor,
        trace: bool = False,
    ) -> Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]],
    ]:
        """
        Optimizes the population using the Diffusion Evolution algorithm.
        Args:
            fitness_function: The fitness function to optimize.
            initial_population: The initial population.
            trace: Whether to return the population trace and fitness counts.
        Returns:
            If trace is False, returns the optimized population.
            If trace is True, returns the optimized population, the population trace,
            and the fitness counts.
        """
        x = initial_population
        fitness_count = []

        if trace:
            population_trace = [initial_population.clone()]

        for _, alpha in tqdm(self.scheduler):
            fitness = fitness_function(x * self.scaling)
            generator = self.generator_class(
                x,
                self.fitness_mapping(fitness),
                alpha,
                **self.generator_config,
            )
            x = generator(noise=self.noise)
            if trace:
                population_trace.append(x.clone())
            fitness_count.append(fitness)

        if trace:
            population_trace = torch.stack(population_trace) * self.scaling
            return x, population_trace, fitness_count
        else:
            return x
