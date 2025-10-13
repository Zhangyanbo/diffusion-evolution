# This file will define the Callback abstraction for logging, plotting, etc.
from abc import ABC, abstractmethod
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

class Callback(ABC):
    """
    Abstract base class for callbacks.
    Callbacks can be used to perform actions at various stages of the experiment.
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

class ConsoleLogger(Callback):
    """A simple callback to log progress to the console."""
    def on_experiment_start(self, orchestrator):
        print(f"--- Starting Experiment: {orchestrator.config.name} ---")
        print(f"Problem: {orchestrator.problem.name}, Optimizer: {orchestrator.config.optimizer.class_name}")

    def on_step_end(self, orchestrator, step_data):
        step = step_data['step']
        best_fitness = step_data['best_fitness']
        print(f"Step {step}: Best Fitness = {best_fitness:.4f}")

    def on_experiment_end(self, orchestrator):
        print(f"--- Experiment Finished ---")


class CSVLogger(Callback):
    """Callback to log all fitness scores at each step to a CSV file."""
    def on_experiment_start(self, orchestrator):
        self.output_dir = orchestrator.output_dir
        self.records = []

    def on_step_end(self, orchestrator, step_data):
        step = step_data['step']
        fitnesses = step_data['fitnesses']
        for i, fitness in enumerate(fitnesses):
            self.records.append({
                'step': step,
                'run_id': orchestrator.run_id,
                'individual_id': i,
                'fitness': fitness.item()
            })

    def on_experiment_end(self, orchestrator):
        df = pd.DataFrame(self.records)
        report_path = os.path.join(self.output_dir, "fitness_log.csv")
        df.to_csv(report_path, index=False)
        print(f"Saved fitness log to {report_path}")


class PlottingCallback(Callback):
    """Callback to generate and save plots of fitness progression."""
    def on_experiment_start(self, orchestrator):
        self.output_dir = orchestrator.output_dir
        self.all_runs_best_fitness = []

    def on_experiment_end(self, orchestrator):
        # This is a simplified plotting logic.
        # It assumes data from multiple runs is available.
        # For this refactor, we'll plot the progression of the single run.
        # A more robust implementation would aggregate data across multiple Orchestrator runs.

        # We need to load the data from the CSVLogger to do this properly.
        csv_path = os.path.join(self.output_dir, "fitness_log.csv")
        if not os.path.exists(csv_path):
            return # Cannot plot if there's no data

        df = pd.read_csv(csv_path)

        plt.figure()

        for run_id in df['run_id'].unique():
            run_df = df[df['run_id'] == run_id]
            best_fitness_per_step = run_df.groupby('step')['fitness'].max()
            plt.plot(best_fitness_per_step.index, best_fitness_per_step.values, alpha=0.5)

        # Calculate and plot mean and std dev
        mean_fitness = df.groupby('step')['fitness'].max().groupby(level=0).mean()
        std_fitness = df.groupby('step')['fitness'].max().groupby(level=0).std()

        plt.plot(mean_fitness.index, mean_fitness.values, label="Mean Best Fitness", color='blue', linewidth=2)
        plt.fill_between(
            mean_fitness.index,
            mean_fitness - std_fitness,
            mean_fitness + std_fitness,
            alpha=0.2,
            color='blue',
            label="Std Dev",
        )

        plt.xlabel("Step")
        plt.ylabel("Best Fitness")
        plt.title(f"Fitness Progression for {orchestrator.problem.name}")
        plt.legend()
        plot_path = os.path.join(self.output_dir, f"fitness_progression.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved plot to {plot_path}")
