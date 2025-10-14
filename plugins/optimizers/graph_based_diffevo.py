import torch
from .base_diffevo import BaseDiffEvo

class GraphBasedDiffEvo(BaseDiffEvo):
    """
    An optimizer where the diffusion process is modeled as a sparse graph.
    Each candidate solution is a node, and updates only happen between neighbors.
    This implementation uses a k-Nearest Neighbors graph to structure the population.
    """
    def __init__(self, problem, popsize, k=5, **kwargs):
        super().__init__(problem, popsize, **kwargs)
        self.k = k
        # Build the k-NN graph
        self._build_graph()

    def _build_graph(self):
        """Builds a k-NN graph based on Euclidean distance between individuals."""
        distances = torch.cdist(self.population, self.population)
        # Get the indices of the k+1 nearest neighbors (including self)
        _, indices = torch.topk(distances, self.k + 1, largest=False, sorted=True)
        # The first column is the node itself, the rest are its neighbors
        self.adj = indices[:, 1:]

    def tell(self, fitnesses):
        """Updates the population based on a sparse diffusion process on the graph."""
        if self.step_idx >= len(self.alphas):
            return

        alpha = self.alphas[self.step_idx]
        new_population = torch.zeros_like(self.population)

        # Iterate through each individual to compute its update based on its local neighborhood
        for i in range(self.popsize):
            # Get the indices of the neighbors for the current individual
            neighbor_indices = self.adj[i]

            # Create the local population (the individual and its neighbors)
            local_indices = torch.cat([torch.tensor([i]), neighbor_indices])
            local_population = self.population[local_indices]
            local_fitnesses = fitnesses[local_indices]

            # Use the generator on the local population
            generator = self.generator_class(
                local_population,
                self.fitness_mapping(local_fitnesses),
                alpha,
                **self.generator_config,
            )

            # The generator creates a new full local population. We only care about the new version of our target individual 'i',
            # which is the first one in the local population.
            new_local_population = generator(noise=self.noise)
            new_population[i] = new_local_population[0]

        self.population = new_population

        # Optionally, the graph could be rebuilt periodically
        # self._build_graph()

        self.step_idx += 1
