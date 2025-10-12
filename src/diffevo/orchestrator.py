import torch
import os
import numpy as np
import random
import importlib
import datetime
import subprocess
import yaml

from .config import ExperimentConfig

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
        self.problem = self._init_problem()
        self.optimizer = self._init_optimizer()
        self.callbacks = self._init_callbacks()
        self.run_id = 0

    def _init_problem(self):
        """Dynamically imports and instantiates the problem."""
        problem_module = importlib.import_module("diffevo.problems")
        problem_class = getattr(problem_module, self.config.problem.name)
        return problem_class(**self.config.problem.params)

    def _init_optimizer(self):
        """Dynamically imports and instantiates the optimizer."""
        optimizer_name = self.config.optimizer.name
        try:
            # Check standard optimizers first
            optimizer_module = importlib.import_module("diffevo.optimizers.diffevo")
            optimizer_class = getattr(optimizer_module, optimizer_name)
        except (AttributeError, ModuleNotFoundError):
            try:
                # Check ES optimizers
                optimizer_module = importlib.import_module("diffevo.es")
                optimizer_class = getattr(optimizer_module, optimizer_name)
            except (AttributeError, ModuleNotFoundError):
                # Check for graph optimizers
                optimizer_module = importlib.import_module("diffevo.optimizers.graph_diffevo")
                optimizer_class = getattr(optimizer_module, optimizer_name)

        params = self.config.optimizer.params.copy()
        # Pass num_steps to optimizers that might need it (like GraphDiffEvo)
        num_steps = params.pop('num_steps', 100)

        # Consolidate pop_size and num_params as they are common
        pop_size = params.pop('pop_size', 512)

        # Pass callbacks to the optimizer if it accepts them
        import inspect
        sig = inspect.signature(optimizer_class.__init__)
        if 'callbacks' in sig.parameters:
            params['callbacks'] = self.callbacks

        # Pass problem domain and dimension to the optimizer
        return optimizer_class(
            num_params=self.problem.dim,
            popsize=pop_size,
            num_step=num_steps,
            lower_bound=self.problem.lower_bound,
            upper_bound=self.problem.upper_bound,
            **params
        )

    def _init_callbacks(self):
        """Dynamically imports and instantiates the callbacks."""
        callback_module = importlib.import_module("diffevo.callbacks")
        callbacks = []
        for callback_name in self.config.callbacks:
            callback_class = getattr(callback_module, callback_name)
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

        for i in range(self.config.num_runs):
            self.run_id = i
            self._run_single()

    def _run_single(self):
        """Executes a single run of the experiment."""
        seed = self.config.seed + self.run_id
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        for callback in self.callbacks:
            callback.on_experiment_start(self)

        # Check if the optimizer has a custom `optimize` method
        if hasattr(self.optimizer, 'optimize') and callable(getattr(self.optimizer, 'optimize')):
            # This path is for optimizers that manage their own loop, like GraphDiffEvo
            self.optimizer.optimize(self.problem, self)
        else:
            # This path is for traditional ask/tell optimizers
            num_steps = self.config.optimizer.params.get('num_steps', 100)
            for step in range(num_steps):
                population = self.optimizer.ask()
                fitnesses = self.problem.evaluate(population)
                self.optimizer.tell(fitnesses)

                step_data = {
                    'step': step,
                    'population': population,
                    'fitnesses': fitnesses,
                    'best_fitness': torch.max(fitnesses).item()
                }

                for callback in self.callbacks:
                    callback.on_step_end(self, step_data)

        for callback in self.callbacks:
            callback.on_experiment_end(self)
