import networkx as nx
import torch

from .base import Problem


class Maxclique(Problem):
    def __init__(self, dim: int = 25, num_nodes: int = 5):
        if dim != num_nodes ** 2:
            raise ValueError("dim must be equal to num_nodes ** 2")
        self.num_nodes = num_nodes
        # Solutions are adjacency matrices, values are in [0, 1]
        super().__init__(name="maxclique", dim=dim, lower_bound=0.0, upper_bound=1.0)

    def _create_objective(self):
        def compute_fitness(pop):
            fitnesses = []
            for individual in pop:
                adj_matrix = individual.view(self.num_nodes, self.num_nodes)
                # Binarize the matrix to get a clear adjacency definition
                adj_matrix = (adj_matrix > 0.5).float()
                # Symmetrize the matrix
                adj_matrix = torch.max(adj_matrix, adj_matrix.t())

                # Convert to networkx graph to find the max clique
                G = nx.from_numpy_array(adj_matrix.numpy())
                max_clique_size = len(max(nx.find_cliques(G), key=len, default=[]))
                fitnesses.append(float(max_clique_size))
            return torch.tensor(fitnesses)
        return compute_fitness

class Graphflow(Problem):
    def __init__(self, dim: int = 9, num_nodes: int = 3):
        if dim != num_nodes ** 2:
            raise ValueError("dim must be equal to num_nodes ** 2")
        self.num_nodes = num_nodes
        # Solutions are adjacency matrices with weights. Let's bound them for stability.
        super().__init__(name="graphflow", dim=dim, lower_bound=-1.0, upper_bound=1.0)

    def _create_objective(self):
        def compute_fitness(pop):
            # Reshape the flattened adjacency matrix back to a 3D tensor (pop_size, num_nodes, num_nodes)
            adj_matrices = pop.view(pop.shape[0], self.num_nodes, self.num_nodes)

            # Apply ReLU to ensure edge weights are non-negative, representing capacities
            cap = torch.relu(adj_matrices)

            # Fitness is the "flow" from node 0 to node 2
            direct_path_flow = cap[:, 0, 2]
            indirect_path_flow = torch.min(cap[:, 0, 1], cap[:, 1, 2])

            fitness = direct_path_flow + indirect_path_flow
            return fitness
        return compute_fitness
