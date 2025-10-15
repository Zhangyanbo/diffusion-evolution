import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import pandas as pd
from diffevo.utils import top_rewards, point_entropy, avg_group, std_group


if __name__ == "__main__":
    top_k = 64

    methods = [
        "DiffEvo_benchmark",
        "LatentDiffEvo_benchmark",
        "CMAES_benchmark",
        "PEPG_benchmark",
        "OpenES_benchmark",
        "MAPElite_benchmark",
    ]

    print("Loading records...")
    all_records = {}
    for method_name in methods:
        all_records[method_name] = torch.load(f"./data/records/{method_name}.pt")
    print("Done!")

    # add title
    with open("./data/results.md", "w") as f:
        f.write("# Benchmark Results\n\n")

    entropy_table = pd.DataFrame()
    entropy_std = pd.DataFrame()
    for method_name, records in all_records.items():
        use_x0 = "DiffEvo" in method_name
        avg = avg_group(
            point_entropy(records, n=top_k, use_x0=use_x0, name=method_name)
        )
        std = std_group(
            point_entropy(records, n=top_k, use_x0=use_x0, name=method_name)
        )
        for k, v in avg.items():
            entropy_table.loc[k, method_name.replace("_benchmark", "")] = v
        for k, v in std.items():
            entropy_std.loc[k, method_name.replace("_benchmark", "")] = v

    # save to ./data/entropy_top_<top_k>.csv
    entropy_table.to_csv(f"./data/entropy_top_{top_k}.csv")
    entropy_std.to_csv(f"./data/entropy_std_top_{top_k}.csv")

    fitness_table = pd.DataFrame()
    fitness_std = pd.DataFrame()
    for method_name, records in all_records.items():
        use_x0 = "DiffEvo" in method_name
        avg = avg_group(top_rewards(records, n=top_k, use_x0=use_x0))
        std = std_group(top_rewards(records, n=top_k, use_x0=use_x0))
        for k, v in avg.items():
            fitness_table.loc[k, method_name.replace("_benchmark", "")] = v
        for k, v in std.items():
            fitness_std.loc[k, method_name.replace("_benchmark", "")] = v

    # save to ./data/fitness_top_<top_k>.csv
    fitness_table.to_csv(f"./data/fitness_top_{top_k}.csv")
    fitness_std.to_csv(f"./data/fitness_std_top_{top_k}.csv")

    # merge two tables together, each cell is "entropy (fitness)"
    # use string to format
    merged_table = pd.DataFrame()
    for i in range(len(entropy_table)):
        for j in range(len(entropy_table.columns)):
            # merged_table.loc[i, j] = f"{entropy_table.iloc[i, j]:.2f} ({entropy_std.iloc[i, j]:.2f}), {fitness_table.iloc[i, j]:.2f} ({fitness_std.iloc[i, j]:.2f})"
            merged_table.loc[i, j] = (
                f"{entropy_table.iloc[i, j]:.2f} ({fitness_table.iloc[i, j]:.2f})"
            )
    # add row and column index
    merged_table.index = entropy_table.index
    merged_table.columns = entropy_table.columns

    with open("./data/results.md", "a") as f:
        f.write("## Result Table\n\n")
        f.write("Each cell is entropy (fitness)\n\n")
        f.write(merged_table.to_markdown(floatfmt=".2f") + "\n\n")
