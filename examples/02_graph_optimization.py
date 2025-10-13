
import torch
import sys
import os

# This is a hack to get the examples to run from the root of the repo
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from diffevo.config import ExperimentConfig
from diffevo import run
from plugins.problems.graph import Graphflow

def main():
    # 1. Define the configuration in-script
    config_dict = {
        "name": "GraphEvolutionExample",
        "optimizer": {
            "module": "plugins.optimizers.diffevo",
            "class_name": "DiffEvo",
            "params": {
                "popsize": 100,
                "num_step": 100
            }
        },
        "problem": {
            "name": "Graphflow",
            "params": {
                "num_nodes": 10
            }
        },
        "seed": 42,
        "num_runs": 1,
        "callbacks": ["CSVLogger", "ConsoleLogger"]
    }
    config = ExperimentConfig(**config_dict)

    # 2. Run the experiment using the programmatic API
    output_dir, final_populations = run(config)
    final_population = final_populations[0] # Get the population from the first run

    # 3. Process and print the results
    # We need to re-initialize the problem to evaluate the final population
    problem = Graphflow(**config.problem.params)

    final_fitness = problem.evaluate(final_population)
    best_idx = torch.argmax(final_fitness)
    best_fitness = final_fitness[best_idx].item()
    best_adj = torch.relu(final_population[best_idx].view(problem.num_nodes, problem.num_nodes))

    print("\n--- Results ---")
    print(f"Results saved to: {output_dir}")
    print(f"Best fitness: {best_fitness}")
    print("Best adjacency matrix:")
    print(best_adj)
    print("----------------")


if __name__ == "__main__":
    main()
