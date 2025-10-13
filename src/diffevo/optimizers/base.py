from abc import ABC, abstractmethod
import torch

class Optimizer(ABC):
    """
    Abstract base class for an optimizer.
    """

    @abstractmethod
    def ask(self) -> torch.Tensor:
        """
        Returns a population of candidate solutions.
        """
        raise NotImplementedError

    @abstractmethod
    def tell(self, fitnesses: torch.Tensor):
        """
        Updates the optimizer's state with the fitnesses of the candidate solutions.
        """
        raise NotImplementedError

    def optimize(self, problem, orchestrator):
        """
        Runs the full optimization loop.
        This method is for optimizers that manage their own loop.
        """
        num_steps = orchestrator.config.optimizer.params.get('num_steps', 100)
        for step in range(num_steps):
            population = self.ask()
            fitnesses = problem.evaluate(population)
            self.tell(fitnesses)

            step_data = {
                'step': step,
                'population': population,
                'fitnesses': fitnesses,
                'best_fitness': torch.max(fitnesses).item()
            }

            for callback in orchestrator.callbacks:
                callback.on_step_end(orchestrator, step_data)

        return population
