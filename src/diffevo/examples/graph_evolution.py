import yaml
import torch

from ..orchestrator import Orchestrator
from ..problems import Graphflow
from ..optimizers import GraphDiffEvo


def main():
    # 1. Load the configuration
    with open("configs/graph_evolution.yaml", "r") as f:
        config_data = yaml.safe_load(f)

    # 2. Define the problem
    problem = Graphflow(**config_data['problem']['params'])

    # 3. Instantiate the optimizer
    optimizer = GraphDiffEvo(**config_data['optimizer']['params'])

    # 4. Set up the orchestrator
    orchestrator = Orchestrator(problem=problem, optimizer=optimizer, callbacks=[])

    # 5. Run the experiment
    final_population = orchestrator.run()

    # 6. Process and print the results
    final_fitness = problem.evaluate(final_population)
    best_idx = torch.argmax(final_fitness)
    best_fitness = final_fitness[best_idx].item()
    best_adj = torch.relu(final_population[best_idx].view(problem.num_nodes, problem.num_nodes))

    print(f"Best fitness: {best_fitness}")
    print("Best adjacency matrix:")
    print(best_adj)


if __name__ == "__main__":
    main()
