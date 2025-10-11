from abc import ABC, abstractmethod


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, noise: float = 1.0, return_x0: bool = False):
        raise NotImplementedError

    def __call__(self, noise: float = 1.0, return_x0: bool = False):
        return self.generate(noise=noise, return_x0=return_x0)
