import argparse
import torch
import os
import numpy as np
import random
import sys

# Add the project root to the python path to allow imports from src and experiments
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
sys.path.insert(0, project_root)

from experiments.suites import experiments_config
from src.diffevo.evaluation.experiment import Experiment

def main():
    """Main function to run the evaluation script."""
    parser = argparse.ArgumentParser(description='Run Diffusion Evolution benchmarks')
    parser.add_argument('--experiments', nargs='+', default=['all'],
                       help='List of experiments to run. Use experiment names or "all" for all experiments. '
                            f'Valid names: {", ".join(experiments_config.keys())}')
    parser.add_argument('--num_experiments', type=int, default=10,
                        help='The number of times to run each experiment.')
    parser.add_argument('--output_dir', type=str, default='results/records',
                        help='The directory to save the experiment results.')
    parser.add_argument('--seed', type=int, default=42,
                        help='The random seed to use.')
    args = parser.parse_args()

    # Determine which experiments to run
    if 'all' in args.experiments:
        exp_names = list(experiments_config.keys())
    else:
        valid_names = set(experiments_config.keys())
        exp_names = [name for name in args.experiments if name in valid_names]
        if len(exp_names) != len(args.experiments):
            invalid_names = set(args.experiments) - valid_names
            raise ValueError(f'Invalid experiment name(s): {", ".join(invalid_names)}. '
                             f'Valid names are: {", ".join(valid_names)}')

    # set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Running experiments: {', '.join(exp_names)}")
    print(f"Number of runs per experiment: {args.num_experiments}")
    print(f"Output directory: {args.output_dir}")
    print(f"Random seed: {args.seed}")

    all_records = {}
    for name in exp_names:
        config = experiments_config[name]
        experiment_class = config["class"]
        experiment = experiment_class(
            name=name,
            method=config["method"],
            num_steps=config["num_steps"],
            limit_val=config["limit_val"],
            lr=config.get("lr")
        )
        records = experiment.run(args.num_experiments, args.output_dir)
        all_records.update(records)

    print("All experiments completed.")

if __name__ == '__main__':
    main()
