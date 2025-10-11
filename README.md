# Diffusion Evolution

This repository contains the official implementation of the ICLR 2025 paper, "[Diffusion Models are Evolutionary Algorithms](https://openreview.net/forum?id=xVefsBbG2O)". This work analytically proves that diffusion models can be interpreted as a form of evolutionary algorithm. This equivalence allows us to leverage advancements in diffusion models for evolutionary tasks, including accelerated sampling and latent space exploration.

The core idea of the Diffusion Evolution framework is to treat the reverse diffusion process as an evolutionary algorithm. A population of samples estimates the noise that was added to them (or their noise-free states) based on the fitness of their neighbors. The population then "evolves" by taking a denoising step.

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

We recommend installing the package in editable mode, which allows you to modify the source code and see the changes reflected immediately.

```bash
# Clone the repository
git clone https://github.com/Zhangyanbo/diffusion-evolution
cd diffusion-evolution

# Install the dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt # For running tests

# Install the package in editable mode
pip install -e .
```

## Quick Start

The `diffevo` library provides a high-level interface for evolutionary optimization. Here's a simple example of how to use it to optimize a 2D function:

```python
import torch
from src.diffevo import DiffEvo
from src.diffevo.examples import two_peak_density

# Initialize the optimizer
optimizer = DiffEvo(num_step=100)

# Create an initial population
initial_population = torch.randn(512, 2)

# Run the optimization
optimized_population, trace, fitness_counts = optimizer.optimize(
    two_peak_density,
    initial_population,
    trace=True
)
```

## Running Benchmarks

We provide a turnkey evaluation system for running benchmarks and comparing performance against baselines.

### Running Pre-defined Experiment Suites

To run all pre-defined benchmarks with default settings, use the `diffevo-evaluate` command-line tool:

```bash
diffevo-evaluate
```

You can also run specific benchmarks, specify the number of runs, and change the output directory:

```bash
diffevo-evaluate --experiments diffevo cmaes --num_experiments 20 --output_dir results/my_experiment
```

For a full list of available arguments, run:

```bash
diffevo-evaluate --help
```

### Defining New Experiment Suites

You can easily define your own experiment suites by creating or modifying files in the `experiments/` directory. For example, to add a new suite, create a new file like `experiments/my_suite.py` and define an `experiments_config` dictionary:

```python
# experiments/my_suite.py
from src.diffevo.evaluation.experiment import Experiment
from src.diffevo.benchmarks import MyCustomBenchmark

experiments_config = {
    "my-custom-experiment": {
        "class": Experiment,
        "method": MyCustomBenchmark,
        "num_steps": 50,
        "limit_val": 100
    },
}
```

You can then run this new suite by pointing the evaluation script to it (the script will dynamically load the config).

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
