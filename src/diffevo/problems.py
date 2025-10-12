# This file will define the `Problem` abstraction and its implementations.
from abc import ABC, abstractmethod
import torch
from foobench import Objective
import networkx as nx

# --- Constants and Helper Functions from benchmarks.py ---

fitness_target = {
    "rosenbrock": 0,
    "beale": 0,
    "himmelblau": 0,
    "ackley": -12.5401,
    "rastrigin": -64.6249,
    "rastrigin_4d": -129.2498,
    "rastrigin_32d": -1033.9980,
    "rastrigin_256d": -8271.9844,
}
distance_scale = {
    "rosenbrock": 287.51,
    "beale": 20,
    "himmelblau": 17.01,
    "ackley": 2,
    "rastrigin": 30,
    "rastrigin_4d": 60,
    "rastrigin_32d": 500,
    "rastrigin_256d": 4000,
}
max_distances = {
    "rosenbrock": 40009,
    "beale": 72769.2,
    "himmelblau": 308.803,
    "ackley": 12.5401,
    "rastrigin": 64.6249,
    "rastrigin_4d": 129.2498,
    "rastrigin_32d": 1033.9980,
    "rastrigin_256d": 8271.9844,
}

def energy_wrapper(obj, temperature=1, target=0, scale=1, max_distance=None, **kwargs):
    def wrapped_obj(x):
        minimal_p = torch.exp(-torch.tensor(max_distance) / (temperature * scale))
        p = torch.exp(-abs(obj(x) - target) / (temperature * scale))
        return (p - minimal_p) / (1 - minimal_p)
    return wrapped_obj

def _original_name(obj_name: str):
    return "rastrigin" if "rastrigin" in obj_name else obj_name

# --- Problem Abstraction ---

class Problem(ABC):
    """
    Abstract base class for an optimization problem.
    """
    def __init__(self, name: str, dim: int):
        self.name = name
        self.dim = dim
        self.objective_function = self._create_objective()

    @abstractmethod
    def _create_objective(self):
        """
        Initializes and returns the objective function.
        """
        raise NotImplementedError

    def evaluate(self, x):
        """
        Evaluates the objective function for a given input x.
        """
        return self.objective_function(x)

# --- Problem Implementations ---

class Rosenbrock(Problem):
    def __init__(self, dim: int = 2):
        super().__init__("rosenbrock", dim)

    def _create_objective(self):
        obj = Objective(foo="rosenbrock", maximize=False, limit_val=100)
        target = fitness_target[self.name]
        scale = distance_scale[self.name]
        return energy_wrapper(
            obj,
            target=target,
            scale=scale,
            max_distance=max_distances[self.name]
        )

class Maxclique(Problem):
    def __init__(self, dim: int = 25, num_nodes: int = 5):
        if dim != num_nodes ** 2:
            raise ValueError("dim must be equal to num_nodes ** 2")
        self.num_nodes = num_nodes
        super().__init__("maxclique", dim)

    def _create_objective(self):
        def compute_fitness(pop):
            fitnesses = []
            for individual in pop:
                adj_matrix = individual.view(self.num_nodes, self.num_nodes)
                adj_matrix = (adj_matrix > 0.5).float()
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
        super().__init__("graphflow", dim)

    def _create_objective(self):
        def compute_fitness(pop):
            # Reshape the flattened adjacency matrix back to a 3D tensor (pop_size, num_nodes, num_nodes)
            adj_matrices = pop.view(pop.shape[0], self.num_nodes, self.num_nodes)

            # Apply ReLU to ensure edge weights are non-negative, representing capacities
            cap = torch.relu(adj_matrices)

            # Fitness is the "flow" from node 0 to node 2, defined as the direct path (0->2)
            # plus the bottleneck capacity of the indirect path (0->1->2).
            # The bottleneck for the indirect path is the minimum of the weights of the edges (0->1) and (1->2).
            direct_path_flow = cap[:, 0, 2]
            indirect_path_flow = torch.min(cap[:, 0, 1], cap[:, 1, 2])

            fitness = direct_path_flow + indirect_path_flow
            return fitness
        return compute_fitness

class Rastrigin(Problem):
    def __init__(self, dim: int = 2):
        name = "rastrigin"
        if dim > 2:
            name = f"rastrigin_{dim}d"
        super().__init__(name, dim)

    def _create_objective(self):
        obj = Objective(foo="rastrigin", maximize=True, limit_val=100)
        target = fitness_target[self.name]
        scale = distance_scale[self.name]
        return energy_wrapper(
            obj,
            target=target,
            scale=scale,
            max_distance=max_distances[self.name]
        )
