import torch
import networkx as nx
import numpy as np

from diffevo.problems.base import Problem


class Maxclique(Problem):
    def __init__(self, n_nodes: int = 10):
        self.n_nodes = n_nodes
        dim = n_nodes * n_nodes
        super().__init__(name='Maxclique', dim=dim, lower_bound=0.0, upper_bound=1.0)

    def _create_objective(self):
        def objective(pop: torch.Tensor) -> torch.Tensor:
            pop_size = pop.shape[0]
            adj_matrices = (pop.view(pop_size, self.n_nodes, self.n_nodes) > 0.5).int()

            fitness_values = []
            for i in range(pop_size):
                # Symmetrize the matrix to represent an undirected graph
                adj_matrix = adj_matrices[i].numpy()
                adj_matrix = np.maximum(adj_matrix, adj_matrix.T)
                G = nx.from_numpy_array(adj_matrix)
                max_clique = nx.max_weight_clique(G, weight=None)
                fitness_values.append(len(max_clique))

            return torch.tensor(fitness_values, dtype=torch.float32)
        return objective


class Graphflow(Problem):
    def __init__(self, num_nodes: int = 3):
        self.num_nodes = num_nodes
        dim = num_nodes ** 2
        super().__init__(name='Graphflow', dim=dim, lower_bound=-5.0, upper_bound=5.0)

    def _create_objective(self):
        def objective(pop: torch.Tensor) -> torch.Tensor:
            pop_size = pop.shape[0]
            cap = torch.clamp(pop.view(pop_size, self.num_nodes, self.num_nodes), min=0)  # Positive weights
            # Add a small epsilon for numerical stability
            fitness = cap[:, 0, 2] + torch.min(cap[:, 0, 1], cap[:, 1, 2]) + 1e-9
            return fitness
        return objective
