import os
import sys
import subprocess

# --- Virtual Environment Bootstrapping ---

# Get the directory where run.py is located and project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(SCRIPT_DIR, ".venv")

def in_virtual_environment():
    """
    Returns True if the script is running in the project's virtual environment.
    """
    # Check if the Python executable is within the project's venv directory
    return sys.prefix == VENV_DIR

def bootstrap():
    """
    Creates a virtual environment, installs dependencies,
    and re-launches the script within it.
    """
    print("First-time setup: Creating a virtual environment and installing dependencies. Please wait...")

    # Create venv if it doesn't exist
    if not os.path.exists(VENV_DIR):
        subprocess.run(
            [sys.executable, "-m", "venv", VENV_DIR],
            check=True, cwd=SCRIPT_DIR,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    # Determine platform-specific executable paths
    if sys.platform == "win32":
        venv_python = os.path.join(VENV_DIR, "Scripts", "python.exe")
    else:
        venv_python = os.path.join(VENV_DIR, "bin", "python")

    # Install dependencies, hiding the output
    subprocess.run(
        [venv_python, "-m", "pip", "install", "-r", "requirements-dev.txt"],
        check=True, cwd=SCRIPT_DIR,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    subprocess.run(
        [venv_python, "-m", "pip", "install", "-e", "."],
        check=True, cwd=SCRIPT_DIR,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    # Relaunch the script
    print("Setup complete. Running the script...")
    os.execv(venv_python, [venv_python] + sys.argv)

# Only bootstrap if not already in a venv
if not in_virtual_environment():
    bootstrap()

# --- Original Script ---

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

def _run_experiments(exp_configs, num_experiments, output_dir, seed):
    """Helper function to run a set of experiments."""
    # Set random seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    logging.info(f"Experiment configuration: {exp_configs}")
    logging.info(f"Number of runs per experiment: {num_experiments}")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Random seed: {seed}")

    all_records = {}
    for name, config in exp_configs.items():
        logging.info(f"Running experiment: {name}")
        try:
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
        except Exception as e:
            logging.error(f"Experiment {name} failed: {e}", exc_info=True)

    return all_records

def run_smoketest():
    """Runs a minimal smoke test configuration."""
    logging.info("Starting smoketest...")
    smoketest_config = {
        "diffevo": experiments_config["diffevo"],
    }
    smoketest_config["diffevo"]["num_steps"] = 1

    _run_experiments(
        exp_configs=smoketest_config,
        num_experiments=1,
        output_dir='results/smoketest',
        seed=42
    )
    logging.info("Smoketest completed.")

def run_full_evaluation(args):
    """Runs the full evaluation suite."""
    logging.info("Starting full evaluation...")

    # Determine which experiments to run
    if 'all' in args.experiments:
        exp_to_run = experiments_config
    else:
        valid_names = set(experiments_config.keys())
        exp_names = [name for name in args.experiments if name in valid_names]
        if len(exp_names) != len(args.experiments):
            invalid_names = set(args.experiments) - valid_names
            raise ValueError(f'Invalid experiment name(s): {", ".join(invalid_names)}. '
                             f'Valid names are: {", ".join(valid_names)}')
        exp_to_run = {name: experiments_config[name] for name in exp_names}

    _run_experiments(
        exp_configs=exp_to_run,
        num_experiments=args.num_experiments,
        output_dir=args.output_dir,
        seed=args.seed
    )
    logging.info("All experiments completed.")

if __name__ == '__main__':
    main()
