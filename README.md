# Diffusion Evolution

This repository contains the official implementation of the ICLR 2025 paper, "[Diffusion Models are Evolutionary Algorithms](https://openreview.net/forum?id=xVefsBbG2O)". This work analytically proves that diffusion models can be interpreted as a form of evolutionary algorithm. This equivalence allows us to leverage advancements in diffusion models for evolutionary tasks, including accelerated sampling and latent space exploration.

The core idea of the Diffusion Evolution framework is to treat the reverse diffusion process as an evolutionary algorithm. A population of samples estimates the noise that was added to them (or their noise-free states) based on savory of their neighbors. The population then "evolves" by taking a denoising step.

## Project Structure

This project is organized with a focus on academic rigor, clarity, and reproducibility. The core library is located in `src/diffevo`, with a modular structure that separates concerns:

- `src/diffevo/optimizers`: Core evolutionary optimization algorithms.
- `src/diffevo/generators`: Population generation and update strategies.
- `src/diffevo/schedulers`: Denoising schedulers.
- `src/diffevo/evaluation`: Tools for running experiments and generating reports.
- `src/diffevo/benchmarks.py`: A collection of benchmark functions for evaluation.
- `experiments/`: Home for defining and running experiment suites.
- `tests/`: Unit tests for the core library.

## Installation

Getting started is as simple as cloning the repository and running the initialization script. This will handle the creation of a virtual environment and the installation of all necessary dependencies.

```bash
# Clone the repository
git clone https://github.com/Zhangyanbo/diffusion-evolution
cd diffusion-evolution

# Run the initialization script
python init.py
```

The `init.py` script will create a local Python environment in a `.venv` directory and install all dependencies. If you run it again, it will prompt you to reset the environment.

## Quick Start

To see the script in action, you can run a quick "smoketest" to verify that everything is working correctly.

```bash
# Make sure to activate the virtual environment first
source .venv/bin/activate

# Run the smoketest
python run.py configs/smoketest.yaml --smoketest
```

This will run a minimal configuration and save the results to a timestamped directory in `results/`.

## Running Experiments

All experiments are run through `run.py`, which takes a YAML configuration file as an argument.

```bash
python run.py <path_to_config>.yaml
```

We provide several example configurations in the `configs/` directory.

## Generating a Report

To run a sequence of experiments and generate a report, you can use the `report.py` script.

```bash
python report.py
```

This will run a predefined sequence of experiments (currently, just the smoketest) and will eventually generate a report of the results.

## Graph-Based Optimizers

This framework includes two distinct approaches to using graphs in Diffusion Evolution:

1.  **`GraphDiffEvo`**: For problems *defined on* a graph.
2.  **`GraphBasedDiffEvo`**: An optimizer where the population *is* a graph.

### 1. `GraphDiffEvo`: Solving Problems on Graphs

This is a specialized optimizer for graph-based optimization problems. The goal is to find a graph structure that maximizes a certain objective function.

#### Running `GraphDiffEvo` Experiments

We provide two example graph-based experiments:

-   **Graph Flow**: This experiment attempts to evolve a graph that maximizes the "flow" of capacity from a source node to a sink node. To run it:
    ```bash
    python run.py configs/graph_flow.yaml
    ```

-   **Max Clique**: This experiment attempts to find the largest clique (a fully connected subgraph) in a graph. To run it:
    ```bash
    python run.py configs/max_clique.yaml
    ```

### 2. `GraphBasedDiffEvo`: Structuring the Population as a Graph

This optimizer introduces a novel approach where the population of candidate solutions is itself structured as a sparse graph. The evolutionary updates (diffusion) only occur between connected nodes (neighbors), rather than across the entire population. This can improve efficiency and exploration for large populations.

#### Running `GraphBasedDiffEvo` Experiments

To run an experiment with this optimizer, you can use the example configuration:
```bash
python run.py configs/graph_based_evolution.yaml
```

This will run the Rosenbrock benchmark problem, but the `GraphBasedDiffEvo` optimizer will use a k-Nearest Neighbors graph to structure its internal population.

This repository includes a specialized framework for graph-based optimization problems using Diffusion Evolution. This framework is designed to be extensible, allowing researchers to easily define new graph problems and apply the `GraphDiffEvo` optimizer to them.

### Running Graph Evolution Experiments

We provide two example graph-based experiments:

1.  **Graph Flow**: This experiment attempts to evolve a graph that maximizes the "flow" of capacity from a source node to a sink node. To run it:
    ```bash
    python run.py configs/graph_flow.yaml
    ```

2.  **Max Clique**: This experiment attempts to find the largest clique (a fully connected subgraph) in a graph. To run it:
    ```bash
    python run.py configs/max_clique.yaml
    ```

### Creating a New Graph Problem

To define a new graph-based problem, you need to:

1.  **Create a New Problem Class**: In `src/diffevo/problems.py`, create a new class that inherits from `Problem`.
2.  **Implement `__init__`**: The constructor should call the parent constructor with the problem's name and dimension (`num_nodes ** 2`).
3.  **Implement `_create_objective`**: This method should return a fitness function. The fitness function will receive a population of individuals (each a flattened adjacency matrix) and must return a tensor of corresponding fitness scores.

Here is a simple template:

```python
# In src/diffevo/problems.py
class MyGraphProblem(Problem):
    def __init__(self, dim, num_nodes):
        self.num_nodes = num_nodes
        super().__init__("mygraphproblem", dim)

    def _create_objective(self):
        def compute_fitness(pop):
            # Your fitness logic here
            # - Reshape individuals to adjacency matrices
            # - Calculate fitness for each matrix in the population
            # - Return a tensor of fitness scores
            pass
        return compute_fitness
```

4.  **Create a Configuration File**: Create a new YAML file in the `configs/` directory. Copy an existing configuration (like `configs/graph_flow.yaml`) and update the `problem.name` to match your new class (in lowercase).

## Citing Our Work

```
@inproceedings{
zhang2025diffusion,
title={Diffusion Models are Evolutionary Algorithms},
author={Yanbo Zhang and Benedikt Hartl and Hananel Hazan and Michael Levin},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=xVefsBbG2O}
}
```

## License

This software is released under the Apache 2.0 License. See the [LICENSE](LICENSE) file for more details.
