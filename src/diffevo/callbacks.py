from abc import ABC

class Callback(ABC):
    """
    Abstract base class for a callback.
    """
    def on_experiment_start(self, orchestrator):
        """Called at the beginning of an experiment."""
        pass

    def on_step_end(self, orchestrator, step_data):
        """Called at the end of each optimization step."""
        pass

    def on_experiment_end(self, orchestrator):
        """Called at the end of an experiment."""
        pass
