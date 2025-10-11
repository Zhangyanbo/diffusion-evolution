# This file will define the `Problem` abstraction and its implementations.
from abc import ABC, abstractmethod
import torch
from foobench import Objective

# --- Constants and Helper Functions from benchmarks.py ---

fitness_target = {
    "rosenbrock": 0,
    "beale": 0,
    "himmelblau": 0,
    "ackley": -12.5401,
    "rastrigin": -64.6249,
    "rastrigin_4d": -129.2498,
    "rastrigin_32d": -1033.9980,
    "rastrigin_256d": -8271.9844,
}
distance_scale = {
    "rosenbrock": 287.51,
    "beale": 20,
    "himmelblau": 17.01,
    "ackley": 2,
    "rastrigin": 30,
    "rastrigin_4d": 60,
    "rastrigin_32d": 500,
    "rastrigin_256d": 4000,
}
max_distances = {
    "rosenbrock": 40009,
    "beale": 72769.2,
    "himmelblau": 308.803,
    "ackley": 12.5401,
    "rastrigin": 64.6249,
    "rastrigin_4d": 129.2498,
    "rastrigin_32d": 1033.9980,
    "rastrigin_256d": 8271.9844,
}

def energy_wrapper(obj, temperature=1, target=0, scale=1, max_distance=None, **kwargs):
    def wrapped_obj(x):
        minimal_p = torch.exp(-torch.tensor(max_distance) / (temperature * scale))
        p = torch.exp(-abs(obj(x) - target) / (temperature * scale))
        return (p - minimal_p) / (1 - minimal_p)
    return wrapped_obj

def _original_name(obj_name: str):
    return "rastrigin" if "rastrigin" in obj_name else obj_name

# --- Problem Abstraction ---

class Problem(ABC):
    """
    Abstract base class for an optimization problem.
    """
    def __init__(self, name: str, dim: int):
        self.name = name
        self.dim = dim
        self.objective_function = self._create_objective()

    @abstractmethod
    def _create_objective(self):
        """
        Initializes and returns the objective function.
        """
        raise NotImplementedError

    def evaluate(self, x):
        """
        Evaluates the objective function for a given input x.
        """
        return self.objective_function(x)

# --- Problem Implementations ---

class Rosenbrock(Problem):
    def __init__(self, dim: int = 2):
        super().__init__("rosenbrock", dim)

    def _create_objective(self):
        obj = Objective(foo="rosenbrock", maximize=False, limit_val=100)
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
        super().__init__(name, dim)

    def _create_objective(self):
        obj = Objective(foo="rastrigin", maximize=True, limit_val=100)
        target = fitness_target[self.name]
        scale = distance_scale[self.name]
        return energy_wrapper(
            obj,
            target=target,
            scale=scale,
            max_distance=max_distances[self.name]
        )
