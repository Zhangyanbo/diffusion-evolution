import argparse
import torch
import os
import numpy as np
import random
from tqdm import tqdm
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Add the project root to the python path to allow imports from src and experiments
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
sys.path.insert(0, project_root)

from experiments.benchmarks.methods import (
    DiffEvo_benchmark,
    LatentDiffEvo_benchmark,
    CMAES_benchmark,
    OpenES_benchmark,
    PEPG_benchmark,
    MAPElite_benchmark,
    PG_benchmark,
    EliteGenerator_benchmark
)

OBJS = ["rosenbrock", "beale", "himmelblau", "ackley", "rastrigin", "rastrigin_4d", "rastrigin_32d", "rastrigin_256d"]

class Experiment:
    """A class to represent a single experiment."""
    def __init__(self, name, method, num_steps, pop_size=512, limit_val=100, lr=None):
        self.name = name
        self.method = method
        self.num_steps = num_steps
        self.pop_size = pop_size
        self.limit_val = limit_val
        self.lr = lr

    def run(self, num_experiments, output_dir):
        """Runs the experiment and saves the results."""
        records = []
        print(f"Running {self.name}...")

        for _ in tqdm(range(num_experiments)):
            method_kwargs = {
                "num_steps": self.num_steps,
                "disable_bar": True,
                "limit_val": self.limit_val,
                "num_pop": self.pop_size,
                "init_num_pop": self.pop_size,
            }
            if self.lr is not None:
                method_kwargs["lr"] = self.lr
            r = self.method(OBJS, **method_kwargs)
            records.append(r)

        # save the records
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_path = os.path.join(output_dir, f'{self.name}.pt')
        torch.save(records, output_path)
        print(f"Saved results to {output_path}")

        # Generate report and plots
        self.generate_report(records, output_dir)
        self.generate_plots(records, output_dir)

        return {self.name: records}

    def generate_report(self, records, output_dir):
        """Generates a summary report of the experiment results."""
        summary_data = []
        for obj_name in OBJS:
            final_fitnesses = []
            for run_record in records:
                if obj_name in run_record and 'fitnesses' in run_record[obj_name] and len(run_record[obj_name]['fitnesses']) > 0:
                    final_fitness_run = run_record[obj_name]['fitnesses'][-1]
                    best_fitness = np.max(final_fitness_run)
                    final_fitnesses.append(best_fitness)

            if not final_fitnesses:
                continue

            summary_data.append({
                'objective': obj_name,
                'mean_best_fitness': np.mean(final_fitnesses),
                'std_best_fitness': np.std(final_fitnesses),
                'min_best_fitness': np.min(final_fitnesses),
                'max_best_fitness': np.max(final_fitnesses)
            })

        df = pd.DataFrame(summary_data)
        report_path = os.path.join(output_dir, f'{self.name}_report.csv')
        df.to_csv(report_path, index=False)
        print(f"Saved summary report to {report_path}")

    def generate_plots(self, records, output_dir):
        """Generates plots of the fitness progression."""
        for obj_name in OBJS:
            plt.figure()
            all_fitnesses_per_step = []
            for run_record in records:
                if obj_name in run_record and 'fitnesses' in run_record[obj_name] and len(run_record[obj_name]['fitnesses']) > 0:
                    fitnesses_run = np.array(run_record[obj_name]['fitnesses'])
                    best_fitness_per_step = np.max(fitnesses_run, axis=1)
                    all_fitnesses_per_step.append(best_fitness_per_step)

            if not all_fitnesses_per_step:
                continue

            all_fitnesses_per_step = np.array(all_fitnesses_per_step)
            mean_fitness = np.mean(all_fitnesses_per_step, axis=0)
            std_fitness = np.std(all_fitnesses_per_step, axis=0)

            plt.plot(mean_fitness, label='Mean Best Fitness')
            plt.fill_between(
                range(len(mean_fitness)),
                mean_fitness - std_fitness,
                mean_fitness + std_fitness,
                alpha=0.2,
                label='Std Dev'
            )
            plt.xlabel('Step')
            plt.ylabel('Best Fitness')
            plt.title(f'Fitness Progression for {obj_name} ({self.name})')
            plt.legend()
            plot_path = os.path.join(output_dir, f'{self.name}_{obj_name}_plot.png')
            plt.savefig(plot_path)
            plt.close()
            print(f"Saved plot to {plot_path}")

# A dictionary mapping experiment names to their corresponding classes and parameters
experiments_config = {
    "diffevo": {
        "class": Experiment,
        "method": DiffEvo_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "latentdiffevo": {
        "class": Experiment,
        "method": LatentDiffEvo_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "cmaes": {
        "class": Experiment,
        "method": CMAES_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "openes": {
        "class": Experiment,
        "method": OpenES_benchmark,
        "num_steps": 1000,
        "limit_val": 100
    },
    "pepg": {
        "class": Experiment,
        "method": PEPG_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "mapelite": {
        "class": Experiment,
        "method": MAPElite_benchmark,
        "num_steps": 25,
        "limit_val": 100
    },
    "pg": {
        "class": Experiment,
        "method": PG_benchmark,
        "num_steps": 100,
        "limit_val": 100,
        "lr": 1e-3
    },
    "elite": {
        "class": Experiment,
        "method": EliteGenerator_benchmark,
        "num_steps": 25,
        "limit_val": 100
    }
}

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
