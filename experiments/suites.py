from diffevo.benchmarks import (
    DiffEvo_benchmark,
    LatentDiffEvo_benchmark,
    CMAES_benchmark,
    OpenES_benchmark,
    PEPG_benchmark,
    MAPElite_benchmark,
    PG_benchmark,
    EliteGenerator_benchmark,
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


benchmark_definitions = [
    (DiffEvo_benchmark, 25, {}),
    (LatentDiffEvo_benchmark, 25, {}),
    (CMAES_benchmark, 25, {}),
    (OpenES_benchmark, 1000, {}),
    (PEPG_benchmark, 25, {}),
    (MAPElite_benchmark, 25, {}),
    (PG_benchmark, 100, {"lr": 1e-3}),
    (EliteGenerator_benchmark, 25, {}),
]

experiments_config = {
    benchmark.__name__.replace("_benchmark", "").replace("generator", "").lower(): create_experiment_config(
        benchmark, num_steps, **kwargs
    )
    for benchmark, num_steps, kwargs in benchmark_definitions
}
