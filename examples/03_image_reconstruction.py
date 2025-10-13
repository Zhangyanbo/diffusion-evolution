
import torch
import sys
import os
import matplotlib.pyplot as plt

# This is a hack to get the examples to run from the root of the repo
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from diffevo.config import ExperimentConfig
from diffevo import run
from plugins.problems.image import Image as ImageProblem
from diffevo.fitness_mappings import Energy

def main():
    """
    This example demonstrates using DiffEvo to solve an image reconstruction problem.
    The goal is to evolve a vector of pixel values to match a target image.
    """
    # 1. Define the configuration in-script
    config_dict = {
        "name": "ImageReconstructionExample",
        "optimizer": {
            "module": "plugins.optimizers.diffevo",
            "class_name": "DiffEvo",
            "params": {
                "popsize": 200,
                "num_step": 200, # More steps for a harder problem
                "fitness_mapping": Energy(temperature=0.01)
            }
        },
        "problem": {
            "name": "Image",
            "params": {
                "dim_sqrt": 28,
                "target_image_name": "mnist_7"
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
    problem = ImageProblem(**config.problem.params)

    final_fitness = problem.evaluate(final_population)
    best_idx = torch.argmax(final_fitness)
    best_fitness = final_fitness[best_idx].item()
    best_solution = final_population[best_idx]

    print("\n--- Results ---")
    print(f"Results saved to: {output_dir}")
    print(f"Best fitness (Negative MSE): {best_fitness:.4f}")

    # 4. Visualize the result
    dim_sqrt = problem.dim_sqrt
    target_image = problem.target_image.view(dim_sqrt, dim_sqrt).numpy()
    reconstructed_image = best_solution.view(dim_sqrt, dim_sqrt).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(target_image, cmap='gray')
    axes[0].set_title("Target Image")
    axes[0].axis('off')

    axes[1].imshow(reconstructed_image, cmap='gray')
    axes[1].set_title("Reconstructed Image")
    axes[1].axis('off')

    plot_path = os.path.join(output_dir, "reconstruction.png")
    plt.savefig(plot_path)
    print(f"Saved reconstruction plot to {plot_path}")
    print("----------------")


if __name__ == "__main__":
    main()
