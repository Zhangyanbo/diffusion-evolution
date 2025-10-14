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
        popsize: int = 512,
        num_step: int = 10,
        T: float = 1.0,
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
        self.popsize = popsize
        self.latent_dim = latent_dim
        self.scaling = scaling
        self.noise = noise
        self.weight_decay = weight_decay

        self.scheduler = DDIMSchedulerCosine(num_step=self.num_step)
        # The scheduler returns tuples of (t, (alpha, alpha_past)), so we need to unpack the inner tuple
        self.alphas = [alpha_tuple[0] for _, alpha_tuple in self.scheduler]
        self.population = torch.randn(self.popsize, self.problem.dim)
        self.step_idx = 0

    def ask(self):
        return self.population * self.scaling

    def tell(self, rewards):
        if self.step_idx >= len(self.alphas):
            return

        alpha = self.alphas[self.step_idx]

        l2 = torch.norm(self.population, dim=-1) ** 2
        fitness = torch.exp((rewards - rewards.max()) / self.T - l2 * self.weight_decay)

        if self.latent_dim is not None:
            random_map = RandomProjection(self.problem.dim, self.latent_dim, normalize=True)
            generator = LatentBayesianGenerator(
                self.population, random_map(self.population).detach(), fitness, alpha
            )
        else:
            generator = BayesianGenerator(self.population, fitness, alpha)

        self.population, x0 = generator(noise=self.noise, return_x0=True)
        self.step_idx += 1
