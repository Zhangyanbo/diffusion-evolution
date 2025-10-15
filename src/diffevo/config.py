from pydantic import BaseModel
from typing import Dict, Any, List

class OptimizerConfig(BaseModel):
    module: str
    class_name: str
    params: Dict[str, Any] = {}

class ProblemConfig(BaseModel):
    name: str
    params: Dict[str, Any] = {}

class ExperimentConfig(BaseModel):
    name: str
    optimizer: OptimizerConfig
    problem: ProblemConfig
    seed: int
    num_runs: int
    callbacks: List[str]
