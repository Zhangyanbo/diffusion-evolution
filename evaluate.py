import argparse
import torch
import os
import numpy as np
import random
from tqdm import tqdm
import pandas as pd
import sys

# Add the project root to the python path to allow imports from src and experiments
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
sys.path.insert(0, project_root)

from experiments.benchmarks.methods import (
    DiffEvo_benchmark,
    LatentDiffEvo_benchmark,
    CMAES_benchmark,
    OpenES_benchmark,
    PEPG_benchmark,
    MAPElite_benchmark
)

# A dictionary mapping experiment names to their corresponding functions and parameters
experiments = {
    "diffevo": {
        "method": DiffEvo_benchmark,
        "num_steps": 25
    },
    "latentdiffevo": {
        "method": LatentDiffEvo_benchmark,
        "num_steps": 25
    },
    "cmaes": {
        "method": CMAES_benchmark,
        "num_steps": 25
    },
    "openes": {
        "method": OpenES_benchmark,
        "num_steps": 1000
    },
    "pepg": {
        "method": PEPG_benchmark,
        "num_steps": 25
    },
    "mapelite": {
        "method": MAPElite_benchmark,
        "num_steps": 25
    }
}

OBJS = ["rosenbrock", "beale", "himmelblau", "ackley", "rastrigin", "rastrigin_4d", "rastrigin_32d", "rastrigin_256d"]

def run_all_experiments(num_experiments, exp_names, output_dir):
    """
    Runs the specified experiments and saves the results.
    """
    all_records = dict()
    pop_size = 512
    methods = [experiments[name]['method'] for name in exp_names]
    num_steps = [experiments[name]['num_steps'] for name in exp_names]

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for method, step in zip(methods, num_steps):
        name = method.__name__
        records = []
        print(f"Running {name}...")

        for i in tqdm(range(num_experiments)):
            r = method(OBJS, num_steps=step, disable_bar=True, limit_val=100, num_pop=pop_size, init_num_pop=pop_size)
            records.append(r)

        # save the records
        output_path = os.path.join(output_dir, f'{name}.pt')
        torch.save(records, output_path)
        print(f"Saved results to {output_path}")
        all_records[name] = records

    return all_records


def main():
    """
    Main function to run the evaluation script.
    """
    parser = argparse.ArgumentParser(description='Run Diffusion Evolution benchmarks')
    parser.add_argument('--experiments', nargs='+', default=['all'],
                       help='List of experiments to run. Use experiment names or "all" for all experiments. '
                            f'Valid names: {", ".join(experiments.keys())}')
    parser.add_argument('--num_experiments', type=int, default=10,
                        help='The number of times to run each experiment.')
    parser.add_argument('--output_dir', type=str, default='results/records',
                        help='The directory to save the experiment results.')
    parser.add_argument('--seed', type=int, default=42,
                        help='The random seed to use.')
    args = parser.parse_args()

    # Determine which experiments to run
    if 'all' in args.experiments:
        exp_names = list(experiments.keys())
    else:
        # Validate experiment names
        valid_names = set(experiments.keys())
        exp_names = []
        for name in args.experiments:
            if name not in valid_names:
                raise ValueError(f'Invalid experiment name: {name}. '
                               f'Valid names are: {", ".join(valid_names)}')
            exp_names.append(name)

    # set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Running experiments: {', '.join(exp_names)}")
    print(f"Number of runs per experiment: {args.num_experiments}")
    print(f"Output directory: {args.output_dir}")
    print(f"Random seed: {args.seed}")

    run_all_experiments(args.num_experiments, exp_names, args.output_dir)
    print("All experiments completed.")

if __name__ == '__main__':
    main()
