
import torch
import sys
import os

# This is a hack to get the examples to run from the root of the repo
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from diffevo.config import ExperimentConfig
from diffevo import run
from plugins.problems.rl import RL as RLProblem

def main():
    """
    This example demonstrates using DiffEvo to find a policy for a reinforcement learning problem.
    The goal is to evolve the weights of a simple neural network policy for the CartPole-v1 environment.
    """
    # 1. Define the configuration in-script
    config_dict = {
        "name": "RLExample",
        "optimizer": {
            "module": "plugins.optimizers.diffevo",
            "class_name": "DiffEvo",
            "params": {
                "popsize": 20,
                "num_step": 20
            }
        },
        "problem": {
            "name": "RL",
            "params": {
                "env_name": "CartPole-v1"
            }
        },
        "seed": 42,
        "num_runs": 1,
        "callbacks": ["CSVLogger", "ConsoleLogger"]
    }
    config = ExperimentConfig(**config_dict)

    # 2. Run the experiment
    output_dir, final_populations = run(config)
    final_population = final_populations[0]

    # 3. Process and print the results
    problem = RLProblem(**config.problem.params)

    final_fitness = problem.evaluate(final_population)
    best_idx = torch.argmax(final_fitness)
    best_fitness = final_fitness[best_idx].item()

    print("\n--- Results ---")
    print(f"Results saved to: {output_dir}")
    print(f"Best total reward (fitness): {best_fitness:.4f}")
    print("----------------")
    print("\nThe optimizer evolves the weights of a policy network to maximize the total reward in the CartPole environment.")


if __name__ == "__main__":
    main()
