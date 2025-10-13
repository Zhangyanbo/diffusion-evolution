import torch
import os
import numpy as np
import random
import importlib
import datetime
import subprocess
import yaml
import pkgutil
import inspect
from .config import ExperimentConfig
from .problems.base import Problem
from .optimizers.base import Optimizer
from .callbacks import Callback

def _load_plugins(plugin_dir, base_class):
    """Dynamically loads plugins from a specified directory."""
    plugins = {}
    if not os.path.exists(plugin_dir):
        return plugins

    plugin_package = "plugins." + os.path.basename(plugin_dir)

    for _, name, _ in pkgutil.iter_modules([plugin_dir]):
        module = importlib.import_module(f"{plugin_package}.{name}")
        for attribute_name in dir(module):
            attribute = getattr(module, attribute_name)
            if inspect.isclass(attribute) and issubclass(attribute, base_class) and attribute is not base_class:
                plugins[attribute.__name__] = attribute
    return plugins

class Orchestrator:
    """
    Orchestrates an experiment based on a given configuration.
    It handles the initialization of the problem, optimizer, and callbacks,
    and executes the main optimization loop.
    """
    def __init__(self, config: ExperimentConfig, output_dir: str):
        self.config = config
        self.base_output_dir = output_dir
        self.output_dir = None  # Will be set in run()

        self.problem_registry = _load_plugins("plugins/problems", Problem)
        self.optimizer_registry = _load_plugins("plugins/optimizers", Optimizer)
        self.callback_registry = _load_plugins("plugins/callbacks", Callback)

        self.problem = self._init_problem()
        self.callbacks = self._init_callbacks()
        self.optimizer = self._init_optimizer()
        self.run_id = 0

    def _init_problem(self):
        """Instantiates the problem from the registry."""
        problem_class = self.problem_registry.get(self.config.problem.name)
        if not problem_class:
            raise ValueError(f"Problem '{self.config.problem.name}' not found in registry.")
        return problem_class(**self.config.problem.params)

    def _init_optimizer(self):
        """Instantiates the optimizer from the registry."""
        optimizer_class = self.optimizer_registry.get(self.config.optimizer.class_name)
        if not optimizer_class:
            raise ValueError(f"Optimizer '{self.config.optimizer.class_name}' not found in registry.")

        params = self.config.optimizer.params.copy()

        sig = inspect.signature(optimizer_class.__init__)
        if 'callbacks' in sig.parameters:
            params['callbacks'] = self.callbacks

        return optimizer_class(
            num_params=self.problem.dim,
            popsize=params.pop('popsize', 512),
            lower_bound=self.problem.lower_bound,
            upper_bound=self.problem.upper_bound,
            **params
        )

    def _init_callbacks(self):
        """Instantiates the callbacks from the registry."""
        callbacks = []
        for callback_name in self.config.callbacks:
            callback_class = self.callback_registry.get(callback_name)
            if not callback_class:
                raise ValueError(f"Callback '{callback_name}' not found in registry.")
            callbacks.append(callback_class())
        return callbacks

    def _save_artifacts(self):
        """Saves reproducibility artifacts to the output directory."""
        # Save config
        config_path = os.path.join(self.output_dir, "config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(self.config.dict(), f, default_flow_style=False)

        # Save environment
        env_path = os.path.join(self.output_dir, "environment.txt")
        with open(env_path, 'w') as f:
            subprocess.run(["pip", "freeze"], stdout=f, check=True)

        # Save git hash
        git_hash_path = os.path.join(self.output_dir, "git_hash.txt")
        try:
            with open(git_hash_path, 'w') as f:
                subprocess.run(["git", "rev-parse", "HEAD"], stdout=f, check=True, stderr=subprocess.PIPE)
        except (subprocess.CalledProcessError, FileNotFoundError):
            with open(git_hash_path, 'w') as f:
                f.write("Not a git repository or git not found.")

    def run(self):
        """Runs the full experiment, creating a unique directory for the results."""
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        experiment_name = self.config.name
        self.output_dir = os.path.join(self.base_output_dir, f"{experiment_name}_{timestamp}")
        os.makedirs(self.output_dir, exist_ok=True)

        self._save_artifacts()

        final_populations = []
        for i in range(self.config.num_runs):
            self.run_id = i
            final_population = self._run_single()
            final_populations.append(final_population)

        return self.output_dir, final_populations

    def _run_single(self):
        """Executes a single run of the experiment."""
        seed = self.config.seed + self.run_id
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        for callback in self.callbacks:
            callback.on_experiment_start(self)

        # All optimizers now have an `optimize` method
        final_population = self.optimizer.optimize(self.problem, self)

        for callback in self.callbacks:
            callback.on_experiment_end(self)

        return final_population
