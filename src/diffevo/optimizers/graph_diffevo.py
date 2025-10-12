import torch
import math

class GraphDiffEvo:
    def __init__(self, num_params: int, popsize: int = 512, num_steps: int = 100, sigma_m: float = 0.0, power: float = 3.0, callbacks: list = [], **kwargs):
        self.dim = num_params
        self.popsize = popsize
        self.num_steps = num_steps
        self.sigma_m = sigma_m
        self.power = power
        self.callbacks = callbacks

    def get_alpha(self, t):
        """Cosine alpha schedule (decreasing noise level)."""
        return (math.cos(math.pi * t / (2.0 * self.num_steps))) ** 2

    def optimize(self, problem, orchestrator):
        # Initialize population with noise
        x = torch.randn(self.popsize, self.dim)

        # Evolution loop (inverse diffusion)
        for i, t in enumerate(range(self.num_steps, 1, -1)):
            alpha_t = self.get_alpha(t)
            alpha_tm1 = self.get_alpha(t - 1)
            sqrt_alpha_t = math.sqrt(alpha_t)
            sqrt_alpha_tm1 = math.sqrt(alpha_tm1)
            one_m_alpha_t = 1 - alpha_t
            sqrt_oma_t = math.sqrt(one_m_alpha_t)
            var = one_m_alpha_t

            fitness = problem.evaluate(x)
            Q = torch.pow(fitness.clamp(min=0.0), self.power)  # Mapped fitness (non-negative)

            # Estimate hat_x0 (bayesian weighted average)
            diffs = x.unsqueeze(1) - sqrt_alpha_t * x.unsqueeze(0)
            dist_sq = torch.sum(diffs ** 2, dim=-1)
            log_gauss = -dist_sq / (2 * var) - (self.dim / 2) * math.log(2 * math.pi * var)
            gauss = torch.exp(log_gauss)
            weights = Q.unsqueeze(0) * gauss
            Z = torch.sum(weights, dim=1)
            mask = Z > 1e-10
            sum_weighted_x = torch.sum(weights.unsqueeze(2) * x.unsqueeze(0), dim=1)
            hat_x0 = torch.zeros_like(x)
            hat_x0[mask] = sum_weighted_x[mask] / Z[mask].unsqueeze(1)
            hat_x0[~mask] = x[~mask]

            # DDIM update step
            sigma_t = self.sigma_m * math.sqrt((1 - alpha_tm1) / (1 - alpha_t)) * math.sqrt((1 - alpha_t) / alpha_tm1)
            epsilon_hat = (x - sqrt_alpha_t * hat_x0) / sqrt_oma_t
            term1 = sqrt_alpha_tm1 * hat_x0
            term2 = math.sqrt(max(1 - alpha_tm1 - sigma_t ** 2, 0.0)) * epsilon_hat
            term3 = sigma_t * torch.randn_like(x)
            x = term1 + term2 + term3

            step_data = {
                'step': i,
                'population': x,
                'fitnesses': fitness,
                'best_fitness': torch.max(fitness).item()
            }
            for callback in self.callbacks:
                callback.on_step_end(orchestrator, step_data)

        # Return the final population for the orchestrator to handle
        return x
