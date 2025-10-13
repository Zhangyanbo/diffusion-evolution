
import torch
import sys
import os

# This is a hack to get the examples to run from the root of the repo
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from diffevo.config import ExperimentConfig
from diffevo import run

def main():
    """
    This example demonstrates the core DiffEvo optimizer on a simple, 2D mathematical function.
    The goal is to find the maximum of a density function with two peaks.
    """
    # 1. Define the configuration in-script
    config_dict = {
        "name": "ClassicOptimizationExample",
        "optimizer": {
            "module": "plugins.optimizers.diffevo",
            "class_name": "DiffEvo",
            "params": {
                "popsize": 200,
                "num_step": 100
            }
        },
        "problem": {
            "name": "TwoPeakDensity",
            "params": {
                "dim": 2
            }
        },
        "seed": 42,
        "num_runs": 1,
        "callbacks": ["CSVLogger", "ConsoleLogger"]
    }
    config = ExperimentConfig(**config_dict)

    # 2. Run the experiment using the programmatic API
    output_dir, final_populations = run(config)
    final_population = final_populations[0]

    # 3. Process and print the results
    # Re-create the problem to get access to its evaluate method
    from plugins.problems.classic import TwoPeakDensity
    problem = TwoPeakDensity(**config.problem.params)

    final_fitness = problem.evaluate(final_population)
    best_idx = torch.argmax(final_fitness)
    best_fitness = final_fitness[best_idx].item()
    best_solution = final_population[best_idx]

    print("\n--- Results ---")
    print(f"Results saved to: {output_dir}")
    print(f"Best fitness found: {best_fitness:.4f}")
    print(f"Best solution found: {best_solution.numpy()}")
    print("----------------")
    print("\nThe optimizer should find a solution close to either [1.0, 1.0] or [-1.0, -1.0].")


if __name__ == "__main__":
    main()
