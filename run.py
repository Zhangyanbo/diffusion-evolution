import argparse
import torch
import numpy as np
import random
import logging
from experiments.suites import experiments_config
from diffevo.evaluation.experiment import Experiment

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    """Main function to run the evaluation script."""
    parser = argparse.ArgumentParser(description='Run Diffusion Evolution benchmarks')
    parser.add_argument('--smoketest', action='store_true',
                        help='Run a minimal smoke test configuration.')
    # Arguments for full evaluation, from run_evaluation.py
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

    if args.smoketest:
        logging.info("Running in smoketest mode.")
        run_smoketest()
    else:
        logging.info("Running in full evaluation mode.")
        run_full_evaluation(args)

def run_smoketest():
    """Runs a minimal smoke test configuration."""
    logging.info("Starting smoketest...")
    # Define a minimal configuration for the smoke test
    smoketest_config = {
        "diffevo": experiments_config["diffevo"],
    }
    smoketest_config["diffevo"]["num_steps"] = 1

    seed = 42
    num_experiments = 1
    output_dir = 'results/smoketest'

    # Set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    logging.info(f"Smoketest configuration: {smoketest_config}")
    logging.info(f"Number of runs per experiment: {num_experiments}")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Random seed: {seed}")

    all_records = {}
    for name, config in smoketest_config.items():
        logging.info(f"Running experiment: {name}")
        experiment_class = config["class"]
        experiment = experiment_class(
            name=name,
            method=config["method"],
            num_steps=config["num_steps"],
            limit_val=config["limit_val"],
            lr=config.get("lr")
        )
        records = experiment.run(num_experiments, output_dir)
        all_records.update(records)
        logging.info(f"Finished experiment: {name}")

    logging.info("Smoketest completed.")

def run_full_evaluation(args):
    """Runs the full evaluation suite."""
    logging.info("Starting full evaluation...")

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

    logging.info(f"Running experiments: {', '.join(exp_names)}")
    logging.info(f"Number of runs per experiment: {args.num_experiments}")
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Random seed: {args.seed}")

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

    logging.info("All experiments completed.")

if __name__ == '__main__':
    main()
