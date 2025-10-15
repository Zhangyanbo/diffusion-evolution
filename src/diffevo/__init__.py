# __init__.py for the diffevo package

from .config import ExperimentConfig
from .orchestrator import Orchestrator
from .generators import BayesianGenerator, LatentBayesianGenerator
from .utils import RandomProjection
from .schedulers import DDIMSchedulerCosine

def run(config: ExperimentConfig, output_dir: str = "results"):
    """
    Programmatic API entry point for running an experiment.

    Args:
        config (ExperimentConfig): The experiment configuration object.
        output_dir (str): The base directory to save experiment results.

    Returns:
        A tuple containing:
        - output_dir (str): The path to the directory where results were saved.
        - final_populations (list): A list of the final population from each run.
    """
    orchestrator = Orchestrator(config=config, output_dir=output_dir)
    output_dir, final_populations = orchestrator.run()
    return output_dir, final_populations
