from abc import ABC, abstractmethod
import torch


class BaseFitnessMapping(ABC):
    @abstractmethod
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
