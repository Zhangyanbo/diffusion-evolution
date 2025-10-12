import torch
import math

pop_size = 512  # Population size (number of graphs)
num_nodes = 3  # Number of nodes in the graph
dim = num_nodes ** 2  # Flattened adjacency matrix dimension
T = 100  # Number of denoising steps
sigma_m = 0.0  # Mutation strength (0 for deterministic)
power = 3.0  # Fitness mapping power (higher emphasizes top performers)

# Initialize population with noise
x = torch.randn(pop_size, dim)

# Cosine alpha schedule (decreasing noise level)
def get_alpha(t, T):
    return (math.cos(math.pi * t / (2.0 * T))) ** 2

# Fitness function: Maximize "flow" from node 0 to node 2
def compute_fitness(pop):
    cap = torch.relu(pop.view(pop_size, num_nodes, num_nodes))  # Positive weights
    fitness = cap[:, 0, 2] + torch.min(cap[:, 0, 1], cap[:, 1, 2])
    return fitness

# Evolution loop (inverse diffusion)
for t in range(T, 1, -1):
    alpha_t = get_alpha(t, T)
    alpha_tm1 = get_alpha(t - 1, T)
    sqrt_alpha_t = math.sqrt(alpha_t)
    sqrt_alpha_tm1 = math.sqrt(alpha_tm1)
    one_m_alpha_t = 1 - alpha_t
    sqrt_oma_t = math.sqrt(one_m_alpha_t)
    var = one_m_alpha_t

    fitness = compute_fitness(x)
    Q = torch.pow(fitness.clamp(min=0.0), power)  # Mapped fitness (non-negative)

    # Estimate hat_x0 (bayesian weighted average)
    diffs = x.unsqueeze(1) - sqrt_alpha_t * x.unsqueeze(0)  # Shape: (pop, pop, dim)
    dist_sq = torch.sum(diffs ** 2, dim=-1)
    log_gauss = -dist_sq / (2 * var) - (dim / 2) * math.log(2 * math.pi * var)
    gauss = torch.exp(log_gauss)
    weights = Q.unsqueeze(0) * gauss
    Z = torch.sum(weights, dim=1)
    mask = Z > 1e-10
    sum_weighted_x = torch.sum(weights.unsqueeze(2) * x.unsqueeze(0), dim=1)
    hat_x0 = torch.zeros_like(x)
    hat_x0[mask] = sum_weighted_x[mask] / Z[mask].unsqueeze(1)
    hat_x0[~mask] = x[~mask]  # Fall back to current if no neighbors

    # DDIM update step
    sigma_t = sigma_m * math.sqrt((1 - alpha_tm1) / (1 - alpha_t)) * math.sqrt((1 - alpha_t) / alpha_tm1)
    epsilon_hat = (x - sqrt_alpha_t * hat_x0) / sqrt_oma_t
    term1 = sqrt_alpha_tm1 * hat_x0
    term2 = math.sqrt(max(1 - alpha_tm1 - sigma_t ** 2, 0.0)) * epsilon_hat
    term3 = sigma_t * torch.randn_like(x)
    x = term1 + term2 + term3

# Final results
final_fitness = compute_fitness(x)
best_idx = torch.argmax(final_fitness)
best_fitness = final_fitness[best_idx].item()
best_adj = torch.relu(x[best_idx].view(num_nodes, num_nodes))

print(f"Best fitness: {best_fitness}")
print("Best adjacency matrix:")
print(best_adj)
