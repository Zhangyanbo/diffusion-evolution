from src.diffevo.benchmarks import (
    DiffEvo_benchmark,
    LatentDiffEvo_benchmark,
    CMAES_benchmark,
    OpenES_benchmark,
    PEPG_benchmark,
    MAPElite_benchmark,
    PG_benchmark,
    EliteGenerator_benchmark
)
from src.diffevo.evaluation.experiment import Experiment

experiments_config = {
    "diffevo": {
        "class": Experiment,
        "method": DiffEvo_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "latentdiffevo": {
        "class": Experiment,
        "method": LatentDiffEvo_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "cmaes": {
        "class": Experiment,
        "method": CMAES_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "openes": {
        "class": Experiment,
        "method": OpenES_benchmark,
        "num_steps": 1000,
        "limit_val": 100
    },
    "pepg": {
        "class": Experiment,
        "method": PEPG_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "mapelite": {
        "class": Experiment,
        "method": MAPElite_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "pg": {
        "class": Experiment,
        "method": PG_benchmark,
        "num_steps": 100,
        "limit_val": 100,
        "lr": 1e-3
    },
    "elite": {
        "class": Experiment,
        "method": EliteGenerator_benchmark,
        "num_steps": 25,
        "limit_val": 100
    }
}
