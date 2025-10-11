# Diffusion Evolution

This repo is for our ICLR 2025 paper [Diffusion models are evolutionary algorithms](https://openreview.net/forum?id=xVefsBbG2O), which anayatically proves that diffusion models are a type of evolutionary algorithm. This equivalence allows us to leverage advancements in diffusion models for evolutionary algorithm tasks, including accelerated sampling and latent space diffusion.

![](./experiments/visualizations/2d_models/two_peaks/images/framwork.jpg)

The Diffusion Evolution framework treats inversed diffusion as evolutionary algorithm, where the population estimates its added noise (or their noise-free states) based on its neighbors' fitness then evolves via denoising. The following figure shows the process on optimizing a two-peak density function. The Diffusion Evolution initially has large neighbor range (shown as blue disk), calculating $x_0$ based on the fitness of its neighbors then move toward estimated $x_0$.

![](./experiments/visualizations/2d_models/figures/process.png)


## Install

We recommend installing the package in editable mode, which will allow you to modify the source code and have the changes reflected immediately.

```bash
# Clone the repository
git clone https://github.com/Zhangyanbo/diffusion-evolution
cd diffusion-evolution

# Install the dependencies
pip install -r requirements.txt

# Install the package in editable mode
pip install -e .
```

## Typical Usage

The `DiffEvo` class provides a high-level interface for running the Diffusion Evolution algorithm. The following example shows how to use it to optimize a simple 2D function.

```python
import torch
from src.diffevo.optimizer import DiffEvo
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

We provide a turnkey evaluation system for running benchmarks and comparing performance against baselines. The `evaluate.py` script is the main entry point for this system.

To run all benchmarks with default settings, simply run:

```bash
python evaluate.py
```

You can also run specific benchmarks, specify the number of runs, and change the output directory:

```bash
python evaluate.py --experiments diffevo cmaes --num_experiments 20 --output_dir results/my_experiment
```

For a full list of available arguments, run:

```bash
python evaluate.py --help
```

### Cite our work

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

Our software is relased under modified Apache 2.0 License. We allow non-commercial usage for research, study, learning, etc., while limiting the commercial usage.
