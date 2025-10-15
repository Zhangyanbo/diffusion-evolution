from diffevo.problems.base import Problem
from diffevo.utils import normalize_observation
import torch
import gymnasium as gym
import torch.nn as nn

class ControllerMLP(nn.Module):
    def __init__(self, dim_in, dim_out, n_hidden, n_hidden_layers=1):
        super().__init__()
        hidden_layers = []
        for _ in range(n_hidden_layers - 1):
            hidden_layers.append(nn.Linear(n_hidden, n_hidden))
            hidden_layers.append(nn.ReLU())

        self.mlp = nn.Sequential(
            nn.Linear(dim_in, n_hidden),
            nn.ReLU(),
            *hidden_layers,
            nn.Linear(n_hidden, dim_out),
        )

    def forward(self, x):
        return self.mlp(x)

    def __len__(self):
        # return the number of parameters
        return sum(p.numel() for p in self.parameters())

    def fill(self, params):
        # fill the parameters with a flat tensor
        if len(params) != len(self):
            raise ValueError(
                f"The number of parameters does not match, expected {len(self)} but got {len(params)}"
            )

        start_idx = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(params[start_idx:start_idx+n].view_as(p))
            start_idx += n

    @classmethod
    def from_parameter(cls, dim_in, dim_out, n_hidden, params, n_hidden_layers=1):
        # create a new instance and fill it with the given parameters
        instance = cls(dim_in, dim_out, n_hidden, n_hidden_layers=n_hidden_layers)
        instance.fill(params)
        return instance


class DiscreteController:
    def __init__(self, model, action_space):
        self.model = model
        self.action_space = action_space

    def __call__(self, x):
        with torch.no_grad():
            logits = self.model(x)
            return torch.argmax(logits).item()


class ContinuousController:
    def __init__(self, model, action_space, factor=1):
        self.model = model
        self.action_space = action_space
        self.factor = factor

    def __call__(self, x):
        with torch.no_grad():
            result = torch.tanh(self.model(x)).reshape(-1).numpy() * self.factor
            return result


class RL(Problem):
    def __init__(self, env_name: str = "CartPole-v1", dim_hidden: int = 8, n_hidden_layers: int = 1, factor: float = 1.0):
        self.env_name = env_name
        self.env = gym.make(env_name)

        obs_space_dims = self.env.observation_space.shape[0]

        if isinstance(self.env.action_space, gym.spaces.Discrete):
            self.controller_type = "discrete"
            action_space_dims = self.env.action_space.n
        elif isinstance(self.env.action_space, gym.spaces.Box):
            self.controller_type = "continuous"
            action_space_dims = self.env.action_space.shape[0]
        else:
            raise ValueError(f"Unsupported action space: {self.env.action_space}")

        self.dim_hidden = dim_hidden
        self.n_hidden_layers = n_hidden_layers
        self.factor = factor

        # The dimension is the number of parameters in the policy network
        self.policy = ControllerMLP(obs_space_dims, action_space_dims, dim_hidden, n_hidden_layers)
        dim = len(self.policy)

        super().__init__(name="ReinforcementLearning", dim=dim, lower_bound=-2.0, upper_bound=2.0)

    def _create_objective(self):
        def objective(pop: torch.Tensor) -> torch.Tensor:
            fitness_values = []
            for individual in pop:
                # Load the individual's parameters into the policy network
                self.policy.fill(individual)

                if self.controller_type == "discrete":
                    controller = DiscreteController(self.policy, self.env.action_space)
                else:
                    controller = ContinuousController(self.policy, self.env.action_space, factor=self.factor)

                # Run an episode and get the total reward
                observation, info = self.env.reset()
                done = False
                total_reward = 0
                while not done:
                    action = controller(
                        torch.from_numpy(
                            normalize_observation(observation, self.env.observation_space)
                        ).float()
                    )
                    observation, reward, terminated, truncated, info = self.env.step(action)
                    total_reward += reward
                    done = terminated or truncated
                fitness_values.append(total_reward)

            return torch.tensor(fitness_values, dtype=torch.float32)
        return objective

    def __del__(self):
        if hasattr(self, 'env'):
            self.env.close()
