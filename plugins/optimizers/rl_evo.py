from diffevo.optimizers.base import Optimizer
from diffevo import (
    LatentBayesianGenerator,
    RandomProjection,
    DDIMSchedulerCosine,
    BayesianGenerator,
)
import torch

class RLEvo(Optimizer):
    def __init__(
        self,
        problem,
        num_step: int = 10,
        T: float = 1.0,
        population_size: int = 512,
        latent_dim: int = None,
        scaling: float = 0.1,
        noise: float = 1.0,
        weight_decay: float = 0.0,
        *args,
        **kwargs
    ):
        super().__init__(problem, *args, **kwargs)
        self.num_step = num_step
        self.T = T
        self.population_size = population_size
        self.latent_dim = latent_dim
        self.scaling = scaling
        self.noise = noise
        self.weight_decay = weight_decay
        self.objective = self.problem.get_objective()

    def optimize(self):
        scheduler = DDIMSchedulerCosine(num_step=self.num_step)
        x = torch.randn(self.population_size, self.problem.dim)

        for t, alpha in scheduler:
            rewards = self.objective(x * self.scaling)
            l2 = torch.norm(x, dim=-1) ** 2
            fitness = torch.exp((rewards - rewards.max()) / self.T - l2 * self.weight_decay)

            if self.latent_dim is not None:
                random_map = RandomProjection(self.problem.dim, self.latent_dim, normalize=True)
                generator = LatentBayesianGenerator(
                    x, random_map(x).detach(), fitness, alpha
                )
            else:
                generator = BayesianGenerator(x, fitness, alpha)

            x, x0 = generator(noise=self.noise, return_x0=True)

        return x * self.scaling
