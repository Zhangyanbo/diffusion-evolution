from diffevo.benchmarks import (
    DiffEvo_benchmark,
    LatentDiffEvo_benchmark,
    CMAES_benchmark,
    OpenES_benchmark,
    PEPG_benchmark,
    MAPElite_benchmark,
    PG_benchmark,
    EliteGenerator_benchmark
)
from diffevo.evaluation.experiment import Experiment

def create_experiment_config(method, num_steps, limit_val=100, **kwargs):
    """Helper function to create an experiment configuration."""
    config = {
        "class": Experiment,
        "method": method,
        "num_steps": num_steps,
        "limit_val": limit_val,
    }
    config.update(kwargs)
    return config

experiments_config = {
    "diffevo": create_experiment_config(DiffEvo_benchmark, 25),
    "latentdiffevo": create_experiment_config(LatentDiffEvo_benchmark, 25),
    "cmaes": create_experiment_config(CMAES_benchmark, 25),
    "openes": create_experiment_config(OpenES_benchmark, 1000),
    "pepg": create_experiment_config(PEPG_benchmark, 25),
    "mapelite": create_experiment_config(MAPElite_benchmark, 25),
    "pg": create_experiment_config(PG_benchmark, 100, lr=1e-3),
    "elite": create_experiment_config(EliteGenerator_benchmark, 25),
}
