# This file will define the `Problem` abstraction.
from abc import ABC, abstractmethod
from typing import Tuple
import torch

# --- Problem Abstraction ---

class Problem(ABC):
    """
    Abstract base class for an optimization problem.

    This class defines the interface for a problem to be solved by an optimizer.
    It encapsulates the objective function, the dimensionality of the problem,
    and the solution space (domain).
    """
    def __init__(self, name: str, dim: int, lower_bound: float, upper_bound: float):
        self.name = name
        self.dim = dim
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.objective_function = self._create_objective()

    @property
    def domain(self) -> Tuple[float, float]:
        """Returns the domain of the search space as (lower_bound, upper_bound)."""
        return (self.lower_bound, self.upper_bound)

    @abstractmethod
    def _create_objective(self):
        """
        Initializes and returns the objective function.
        The objective function should take a PyTorch tensor of shape (pop_size, dim)
        and return a tensor of shape (pop_size,) with fitness values.
        """
        raise NotImplementedError

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluates the objective function for a given population of solutions x.
        """
        return self.objective_function(x)
