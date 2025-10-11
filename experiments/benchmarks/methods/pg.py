import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from .benchmarks import get_obj

class Policy(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Policy, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.mean = nn.Linear(128, output_dim)
        self.log_std = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        mean = self.mean(x)
        return mean

def reinforce_experiment(obj, policy, num_steps, dim=2, num_pop=512, lr=1e-3):
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    trace = []
    fitnesses = []

    for _ in range(num_steps):
        state = torch.zeros(1)
        mean = policy(state)
        dist = Normal(mean, policy.log_std.exp())
        actions = dist.sample((num_pop,))
        log_probs = dist.log_prob(actions).sum(dim=-1)

        rewards = obj(actions)

        loss = -(log_probs * rewards).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        trace.append(actions.detach().numpy())
        fitnesses.append(rewards.detach().numpy())

    return np.array(trace), np.array(fitnesses)

def PG_benchmark(objs, num_steps, lr=1e-3, **kwargs):
    records = {}
    for obj_name in objs:
        obj, _ = get_obj(obj_name, **kwargs)
        dim = 2
        if "_4d" in obj_name:
            dim = 4
        elif "_32d" in obj_name:
            dim = 32
        elif "_256d" in obj_name:
            dim = 256

        policy = Policy(1, dim)
        trace, fitnesses = reinforce_experiment(obj, policy, num_steps, dim=dim, lr=lr)
        records[obj_name] = {
            "trace": trace,
            "fitnesses": fitnesses
        }
    return records
