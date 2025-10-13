from diffevo.problems.base import Problem
import torch
import gymnasium as gym
import torch.nn as nn

class CartPolePolicy(nn.Module):
    def __init__(self, obs_space_dims, action_space_dims):
        super().__init__()
        self.linear = nn.Linear(obs_space_dims, action_space_dims)

    def forward(self, x):
        return self.linear(x)

class RL(Problem):
    def __init__(self, env_name: str = "CartPole-v1"):
        self.env_name = env_name
        self.env = gym.make(env_name)
        obs_space_dims = self.env.observation_space.shape[0]
        action_space_dims = self.env.action_space.n

        # The dimension is the number of parameters in the policy network
        self.policy = CartPolePolicy(obs_space_dims, action_space_dims)
        dim = sum(p.numel() for p in self.policy.parameters())

        super().__init__(name="ReinforcementLearning", dim=dim, lower_bound=-2.0, upper_bound=2.0)

    def _create_objective(self):
        def objective(pop: torch.Tensor) -> torch.Tensor:
            fitness_values = []
            for individual in pop:
                # Load the individual's parameters into the policy network
                with torch.no_grad():
                    start_idx = 0
                    for param in self.policy.parameters():
                        param_len = param.numel()
                        param.copy_(individual[start_idx:start_idx+param_len].view_as(param))
                        start_idx += param_len

                # Run an episode and get the total reward
                observation, info = self.env.reset()
                terminated = False
                total_reward = 0
                while not terminated:
                    action = self.policy(torch.tensor(observation, dtype=torch.float32)).argmax().item()
                    observation, reward, terminated, truncated, info = self.env.step(action)
                    total_reward += reward
                fitness_values.append(total_reward)

            return torch.tensor(fitness_values, dtype=torch.float32)
        return objective

    def __del__(self):
        if hasattr(self, 'env'):
            self.env.close()
