import torch
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

OBJS = [
    "rosenbrock",
    "beale",
    "himmelblau",
    "ackley",
    "rastrigin",
    "rastrigin_4d",
    "rastrigin_32d",
    "rastrigin_256d",
]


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
        output_path = os.path.join(output_dir, f"{self.name}.pt")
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
                if (
                    obj_name in run_record
                    and "fitnesses" in run_record[obj_name]
                    and len(run_record[obj_name]["fitnesses"]) > 0
                ):
                    final_fitness_run = run_record[obj_name]["fitnesses"][-1]
                    if isinstance(final_fitness_run, torch.Tensor):
                        final_fitness_run = final_fitness_run.numpy()
                    best_fitness = np.max(final_fitness_run)
                    final_fitnesses.append(best_fitness)

            if not final_fitnesses:
                continue

            summary_data.append(
                {
                    "objective": obj_name,
                    "mean_best_fitness": np.mean(final_fitnesses),
                    "std_best_fitness": np.std(final_fitnesses),
                    "min_best_fitness": np.min(final_fitnesses),
                    "max_best_fitness": np.max(final_fitnesses),
                }
            )

        df = pd.DataFrame(summary_data)
        report_path = os.path.join(output_dir, f"{self.name}_report.csv")
        df.to_csv(report_path, index=False)
        print(f"Saved summary report to {report_path}")

    def generate_plots(self, records, output_dir):
        """Generates plots of the fitness progression."""
        for obj_name in OBJS:
            plt.figure()
            all_fitnesses_per_step = []
            for run_record in records:
                if (
                    obj_name in run_record
                    and "fitnesses" in run_record[obj_name]
                    and len(run_record[obj_name]["fitnesses"]) > 0
                ):
                    fitnesses_run = np.array(run_record[obj_name]["fitnesses"])
                    best_fitness_per_step = np.max(fitnesses_run, axis=1)
                    all_fitnesses_per_step.append(best_fitness_per_step)

            if not all_fitnesses_per_step:
                continue

            all_fitnesses_per_step = np.array(all_fitnesses_per_step)
            mean_fitness = np.mean(all_fitnesses_per_step, axis=0)
            std_fitness = np.std(all_fitnesses_per_step, axis=0)

            plt.plot(mean_fitness, label="Mean Best Fitness")
            plt.fill_between(
                range(len(mean_fitness)),
                mean_fitness - std_fitness,
                mean_fitness + std_fitness,
                alpha=0.2,
                label="Std Dev",
            )
            plt.xlabel("Step")
            plt.ylabel("Best Fitness")
            plt.title(f"Fitness Progression for {obj_name} ({self.name})")
            plt.legend()
            plot_path = os.path.join(output_dir, f"{self.name}_{obj_name}_plot.png")
            plt.savefig(plot_path)
            plt.close()
            print(f"Saved plot to {plot_path}")
