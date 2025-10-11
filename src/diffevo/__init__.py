# __init__.py for the diffevo package

from .config import ExperimentConfig
from .orchestrator import Orchestrator

def run(config: ExperimentConfig, output_dir: str = "results"):
    """
    Programmatic API entry point for running an experiment.

    Args:
        config (ExperimentConfig): The experiment configuration object.
        output_dir (str): The base directory to save experiment results.
    """
    orchestrator = Orchestrator(config=config, output_dir=output_dir)
    orchestrator.run()
    return orchestrator.output_dir # Return the path to the results
