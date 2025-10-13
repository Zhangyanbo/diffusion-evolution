from foobench import Objective
import torch

from diffevo.problems.base import Problem
from diffevo.problems.helpers import energy_wrapper, fitness_target, distance_scale, max_distances


class Rosenbrock(Problem):
    def __init__(self, dim: int = 2):
        super().__init__(name="rosenbrock", dim=dim, lower_bound=-100.0, upper_bound=100.0)

    def _create_objective(self):
        obj = Objective(foo="rosenbrock", maximize=False, limit_val=self.upper_bound)
        target = fitness_target[self.name]
        scale = distance_scale[self.name]
        return energy_wrapper(
            obj,
            target=target,
            scale=scale,
            max_distance=max_distances[self.name]
        )

class Rastrigin(Problem):
    def __init__(self, dim: int = 2):
        name = "rastrigin"
        if dim > 2:
            name = f"rastrigin_{dim}d"
        super().__init__(name=name, dim=dim, lower_bound=-100.0, upper_bound=100.0)

    def _create_objective(self):
        # The original name is needed for foobench
        original_name = "rastrigin"
        obj = Objective(foo=original_name, maximize=True, limit_val=self.upper_bound)
        target = fitness_target[self.name]
        scale = distance_scale[self.name]
        return energy_wrapper(
            obj,
            target=target,
            scale=scale,
            max_distance=max_distances[self.name]
        )
