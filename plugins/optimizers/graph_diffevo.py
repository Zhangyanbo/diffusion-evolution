import math
import torch
from diffevo.callbacks import Callback
from diffevo.optimizers.base import Optimizer

def get_alpha(t, T):
    return (math.cos(math.pi * t / (2.0 * T))) ** 2

class GraphDiffEvo(Optimizer):
    def __init__(
        self,
        num_params: int,
        popsize: int,
        lower_bound: float,
        upper_bound: float,
        T: int = 100,
        sigma_m: float = 0.0,
        power: float = 3.0,
        callbacks = None,
        **kwargs
    ):
        self.popsize = popsize
        self.num_params = num_params
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.T = T
        self.sigma_m = sigma_m
        self.power = power
        self.callbacks = callbacks if callbacks is not None else []

    def ask(self):
        raise NotImplementedError

    def tell(self, fitnesses):
        raise NotImplementedError

    def optimize(self, problem, orchestrator):
        x = torch.randn(self.popsize, self.num_params)

        for t in range(self.T, 1, -1):
            alpha_t = get_alpha(t, self.T)
            alpha_tm1 = get_alpha(t - 1, self.T)
            sqrt_alpha_t = math.sqrt(alpha_t)
            one_m_alpha_t = 1 - alpha_t
            var = one_m_alpha_t + 1e-9  # Add epsilon for numerical stability

            fitness = problem.evaluate(x)

            for callback in self.callbacks:
                callback.on_step_end(
                    orchestrator,
                    {
                        'step': self.T - t,
                        'population': x,
                        'fitnesses': fitness,
                        'best_fitness': torch.max(fitness).item(),
                    }
                )

            Q = torch.pow(fitness.clamp(min=0.0), self.power)

            diffs = x.unsqueeze(1) - sqrt_alpha_t * x.unsqueeze(0)
            dist_sq = torch.sum(diffs ** 2, dim=-1)
            log_gauss = -dist_sq / (2 * var) - (self.num_params / 2) * math.log(2 * math.pi * var)
            gauss = torch.exp(log_gauss)
            weights = Q.unsqueeze(0) * gauss
            Z = torch.sum(weights, dim=1)
            mask = Z > 1e-10
            sum_weighted_x = torch.sum(weights.unsqueeze(2) * x.unsqueeze(0), dim=1)
            hat_x0 = torch.zeros_like(x)
            hat_x0[mask] = sum_weighted_x[mask] / Z[mask].unsqueeze(1)
            hat_x0[~mask] = x[~mask]

            sigma_t = self.sigma_m * math.sqrt((1 - alpha_tm1) / (1 - alpha_t)) * math.sqrt((1 - alpha_t) / alpha_tm1)
            sqrt_oma_t = math.sqrt(one_m_alpha_t)
            epsilon_hat = (x - sqrt_alpha_t * hat_x0) / (sqrt_oma_t + 1e-9)
            sqrt_alpha_tm1 = math.sqrt(alpha_tm1)
            term1 = sqrt_alpha_tm1 * hat_x0
            term2 = math.sqrt(max(1 - alpha_tm1 - sigma_t ** 2, 0.0)) * epsilon_hat
            term3 = sigma_t * torch.randn_like(x)
            x = term1 + term2 + term3
            x = torch.clamp(x, self.lower_bound, self.upper_bound)

        return x
