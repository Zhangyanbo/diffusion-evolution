from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    @abstractmethod
    def optimize(self, fitness_function, initial_population, *args, **kwargs):
        raise NotImplementedError
