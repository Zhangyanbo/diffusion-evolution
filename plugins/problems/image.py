from diffevo.problems.base import Problem
import torch
import torch.nn.functional as F


def get_target_image(image_name: str, dim_sqrt: int = 28):
    """
    Returns a target image tensor based on the name.
    For simplicity, we are not loading real datasets like MNIST.
    """
    if image_name == "mnist_7":
        # Create a dummy 28x28 image of a 7
        target = torch.zeros(dim_sqrt, dim_sqrt)
        target[2:4, 5:20] = 1.0  # top bar
        target[2:20, 18:20] = 1.0  # right bar
        return target.flatten()
    else:
        # Default to random
        return torch.rand(dim_sqrt**2)


class Image(Problem):
    def __init__(self, dim_sqrt: int = 28, target_image_name: str = "mnist_7"):
        self.dim_sqrt = dim_sqrt
        dim = dim_sqrt ** 2
        self.target_image = get_target_image(target_image_name, self.dim_sqrt)

        super().__init__(name="ImageReconstruction", dim=dim, lower_bound=0.0, upper_bound=1.0)

    def _create_objective(self):
        def objective(pop: torch.Tensor) -> torch.Tensor:
            # We want to minimize the MSE, but optimizers maximize fitness.
            # So, fitness is the negative of the MSE.
            # The target_image needs to be expanded to match the population size for mse_loss.
            target_expanded = self.target_image.unsqueeze(0).expand(pop.shape[0], -1)
            mse_per_individual = F.mse_loss(pop, target_expanded, reduction='none').mean(dim=1)
            return -mse_per_individual
        return objective
