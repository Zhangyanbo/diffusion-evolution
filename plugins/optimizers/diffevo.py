from .base_diffevo import BaseDiffEvo

class DiffEvo(BaseDiffEvo):
    def tell(self, fitnesses):
        if self.step_idx >= len(self.alphas):
            return

        alpha = self.alphas[self.step_idx]

        generator = self.generator_class(
            self.population,
            self.fitness_mapping(fitnesses),
            alpha,
            **self.generator_config,
        )
        self.population = generator(noise=self.noise)
        self.step_idx += 1
