import torch
import networkx as nx
import numpy as np

from diffevo.problems.base import Problem


class Maxclique(Problem):
    def __init__(self, n_nodes: int = 10):
        self.n_nodes = n_nodes
        dim = n_nodes * n_nodes
        super().__init__(lower_bound=torch.zeros(dim), upper_bound=torch.ones(dim))

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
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


class Graphflow(Problem):
    def __init__(self, num_nodes: int = 3):
        self.num_nodes = num_nodes
        self.dim = num_nodes ** 2
        super().__init__(lower_bound=-torch.ones(self.dim) * 5, upper_bound=torch.ones(self.dim) * 5)

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        pop_size = pop.shape[0]
        cap = torch.relu(pop.view(pop_size, self.num_nodes, self.num_nodes))  # Positive weights
        fitness = cap[:, 0, 2] + torch.min(cap[:, 0, 1], cap[:, 1, 2])
        return fitness
