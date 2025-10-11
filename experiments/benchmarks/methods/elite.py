import torch
from .benchmarks import get_obj
from diffevo.optimizers import DiffEvo
from diffevo.generators import EliteGenerator

def EliteGenerator_benchmark(objs, num_steps, num_pop=256, scaling=4.0, plot=False, disable_bar=False, dim=2, **kwargs):
    arg = {
        "limit_val": 100,
        "num_pop": num_pop,
        "num_step": num_steps,
        "scaling": scaling,
    }

    record = dict()

    for i, name in enumerate(objs):
        obj, obj_rescaled = get_obj(name, **kwargs)

        optimizer = DiffEvo(
            num_step=num_steps,
            scaling=scaling,
            generator_class=EliteGenerator,
            generator_config={'k': num_pop // 10} # Top 10%
        )

        initial_population = torch.randn(num_pop, dim)

        optimized_population, trace, fitness_counts = optimizer.optimize(
            obj_rescaled,
            initial_population,
            trace=True
        )

        record[name] = {
            "arguments": arg,
            "trace": trace,
            "fitnesses": fitness_counts,
        }

    return record
