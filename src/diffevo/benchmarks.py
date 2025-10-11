"""
This module provides a collection of benchmark functions for evaluating evolutionary algorithms.
"""

from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import matplotlib.pyplot as plt
import torch
from foobench import Objective
from copy import deepcopy

# region: Color Palette and Constants
traj_color = "#6F6E6E"
x0_color = "#E93A01"
colors = ["#F9F9F9", "#7BCFEA"]
custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)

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
# endregion


# region: Helper Functions
def visualize_2D(
    objective, ax=None, n_points=100, parameter_range=None, title=None, **imshow_kwargs
):
    if parameter_range is None:
        parameter_range = [[-4, 4], [-4, 4]]
    xy_points = torch.meshgrid(
        *[torch.linspace(pr[0], pr[1], n_points) for pr in parameter_range]
    )
    xy_points = torch.stack(xy_points, dim=-1).reshape(-1, len(parameter_range))
    Z = objective(xy_points).reshape(*[n_points for _ in parameter_range])
    if ax is None:
        _, ax = plt.subplots(1, 1)
    ax.imshow(
        torch.log(Z.T + 1e-3),
        extent=(*parameter_range[0], *reversed(parameter_range[1])),
        **imshow_kwargs
    )
    ax.invert_yaxis()
    ax.set_title(title)


def get_cmap(obj_name: str):
    return custom_cmap


def energy_wrapper(obj, temperature=1, target=0, scale=1, max_distance=None, **kwargs):
    def wrapped_obj(x):
        minimal_p = torch.exp(-torch.tensor(max_distance) / (temperature * scale))
        p = torch.exp(-abs(obj(x) - target) / (temperature * scale))
        return (p - minimal_p) / (1 - minimal_p)

    return wrapped_obj


def _original_name(obj_name: str):
    return "rastrigin" if "rastrigin" in obj_name else obj_name


def get_obj(obj_name: str, eps=1e-2, target=None, scale=None, wrapper=None, **kwargs):
    obj = Objective(
        foo=_original_name(obj_name),
        maximize=obj_name not in ["rosenbrock", "beale", "himmelblau"],
        limit_val=100,
    )
    target = fitness_target[obj_name] if target is None else target
    scale = distance_scale[obj_name] if scale is None else scale
    wrapper = energy_wrapper if wrapper is None else wrapper
    return obj, wrapper(
        obj,
        target=target,
        scale=scale,
        eps=eps,
        max_distance=max_distances[obj_name],
        **kwargs
    )


def plot_background(obj, ax=None, title=None):
    _, obj_rescaled = get_obj(obj.foo_name)
    visualize_2D(obj_rescaled, ax=ax, cmap=get_cmap(obj.foo_name), title=title)
    if ax:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")


# endregion


# region: CMA-ES Benchmark
def CMAES_experiment(obj, num_steps=10, sigma_init=1):
    from src.diffevo.es import CMAES

    es = CMAES(
        num_params=2,
        popsize=512,
        sigma_init=sigma_init,
        weight_decay=1e-3,
        inopts={"seed": np.nan},
    )
    populations, fitnesses, mu, cor = [], [], [np.zeros(2)], [np.eye(2) * sigma_init**2]
    for i in range(num_steps):
        pop = es.ask()
        populations.append(pop)
        mu.append(es.cma.mean)
        cor.append(es.cma.C)
        fitness = obj(pop)
        es.tell(fitness)
        fitnesses.append(fitness)
    mu, cor, populations, fitnesses = (
        np.stack(mu),
        np.stack(cor),
        np.stack(populations),
        np.stack(fitnesses),
    )
    return (
        es,
        mu,
        cor,
        torch.from_numpy(populations).float(),
        torch.from_numpy(fitnesses).float(),
    )


def CMAES_benchmark(objs, num_steps, **kwargs):
    """CMA-ES benchmark function."""
    record = {}
    for foo_name in objs:
        obj, obj_rescaled = get_obj(foo_name, **kwargs)
        es, mu, cor, trace, fitnesses = CMAES_experiment(
            obj_rescaled, num_steps=num_steps, sigma_init=kwargs.get("sigma_init", 4)
        )
        record[foo_name] = {"fitnesses": fitnesses}
    return record


# endregion


# region: DiffEvo and LatentDiffEvo Benchmarks
def _diffevo_experiment(
    obj,
    num_pop,
    num_step,
    scaling,
    dim,
    generator_class,
    generator_config,
    scheduler=None,
):
    from src.diffevo.schedulers import DDIMSchedulerCosine

    scheduler = (
        scheduler(num_step=num_step)
        if scheduler
        else DDIMSchedulerCosine(num_step=num_step)
    )
    x = torch.randn(num_pop, dim)
    trace, x0_trace, fitnesses, x0_fitness = [], [], [], []
    x0_fit = None  # Initialize x0_fit to None
    for _, alpha in scheduler:
        fitness = obj(x * scaling)
        fitnesses.append(fitness)
        generator = generator_class(
            x=x, fitness=fitness, alpha=alpha, **generator_config
        )
        x, x0 = generator(noise=0.1, return_x0=True)
        x0_fit = obj(x0 * scaling)
        x0_fitness.append(x0_fit)
        trace.append(x.clone() * scaling)
        x0_trace.append(x0.clone() * scaling)
    fitnesses.append(obj(x * scaling))
    if x0_fit is not None:
        x0_fitness.append(x0_fit)

    trace = torch.stack(trace) if trace else torch.empty(0)
    x0_trace = torch.stack(x0_trace) if x0_trace else torch.empty(0)
    fitnesses = torch.stack(fitnesses) if fitnesses else torch.empty(0)
    x0_fitness = torch.stack(x0_fitness) if x0_fitness else torch.empty(0)

    return x * scaling, trace, x0_trace, fitnesses, x0_fitness


def DiffEvo_benchmark(objs, num_steps, **kwargs):
    """DiffEvo benchmark function."""
    from src.diffevo.generators import BayesianGenerator

    record = {}
    for name in objs:
        obj, obj_rescaled = get_obj(name, **kwargs)
        pop, trace, x0_trace, fitnesses, x0_fitness = _diffevo_experiment(
            obj_rescaled,
            kwargs.get("num_pop", 256),
            num_steps,
            kwargs.get("scaling", 4.0),
            2,
            BayesianGenerator,
            {"density": "uniform"},
            kwargs.get("scheduler"),
        )
        record[name] = {"fitnesses": fitnesses, "x0_fitness": x0_fitness}
    return record


def LatentDiffEvo_benchmark(objs, num_steps, **kwargs):
    """LatentDiffEvo benchmark function."""
    from src.diffevo.generators import LatentBayesianGenerator
    from src.diffevo import RandomProjection

    record = {}
    for name in objs:
        dim = 2
        if "_4d" in name:
            dim = 4
        elif "_32d" in name:
            dim = 32
        elif "_256d" in name:
            dim = 256
        obj, obj_rescaled = get_obj(name, **kwargs)
        random_map = RandomProjection(dim, 2, normalize=True)
        pop, trace, x0_trace, fitnesses, x0_fitness = _diffevo_experiment(
            obj_rescaled,
            kwargs.get("num_pop", 256),
            num_steps,
            kwargs.get("scaling", 4.0),
            dim,
            LatentBayesianGenerator,
            {
                "latent": random_map(
                    torch.randn(kwargs.get("num_pop", 256), dim)
                ).detach(),
                "density": "uniform",
            },
            kwargs.get("scheduler"),
        )
        record[name] = {"fitnesses": fitnesses, "x0_fitness": x0_fitness}
    return record


# endregion


# region: MAP-Elite Benchmark
def MapEliteExperiment(
    obj, init_num_pop=100, num_iter=256, sigma_mut=0.1, sigma_init=1, grid_size=10
):
    maps = dict()

    def feature_descriptor(x):
        return tuple(torch.round(x * grid_size).long().tolist())

    pop_init = torch.randn(init_num_pop, 2) * sigma_init
    rewards = obj(pop_init)
    populations = []
    for p, r in zip(pop_init, rewards):
        cls = feature_descriptor(p)
        if cls not in maps or r > maps[cls][1]:
            maps[cls] = (p, r)
            populations.append(p)
    for i in range(num_iter - init_num_pop):
        idx = np.random.randint(0, len(maps))
        p_old = list(maps.values())[idx][0]
        p_new = p_old + torch.randn(2) * sigma_mut
        r_new = obj(p_new.unsqueeze(0)).squeeze(0)
        cls = feature_descriptor(p_new)
        if cls not in maps or r_new > maps[cls][1]:
            maps[cls] = (p_new, r_new)
            populations.append(p_new)
    return torch.stack(populations), maps, torch.stack([r for p, r in maps.values()])


def MAPElite_benchmark(objs, num_steps, **kwargs):
    """MAP-Elite benchmark function."""
    record = {}
    for foo_name in objs:
        obj, obj_rescaled = get_obj(foo_name, **kwargs)
        populations, maps, fitnesses = MapEliteExperiment(
            obj_rescaled,
            init_num_pop=kwargs.get("init_num_pop", 256),
            num_iter=num_steps * kwargs.get("init_num_pop", 256),
            sigma_mut=kwargs.get("sigma_mut", 0.5),
            sigma_init=kwargs.get("sigma_init", 4),
            grid_size=kwargs.get("grid_size", 1),
        )
        record[foo_name] = {"fitnesses": fitnesses}
    return record


# endregion


# region: OpenES Benchmark
class OpenES:
    def __init__(
        self,
        num_params,
        popsize,
        sigma_init=1,
        learning_rate=1e-3,
        learning_rate_decay=1,
        sigma_decay=1,
        momentum=0.9,
    ):
        (
            self.num_params,
            self.popsize,
            self.sigma,
            self.learning_rate,
            self.sigma_decay,
            self.learning_rate_decay,
            self.momentum,
        ) = (
            num_params,
            popsize,
            np.ones(num_params) * sigma_init,
            learning_rate,
            sigma_decay,
            learning_rate_decay,
            momentum,
        )
        self.theta, self.velocity, self.eps = (
            np.zeros(num_params),
            np.zeros(num_params),
            None,
        )

    def ask(self):
        self.eps = np.random.randn(self.popsize, self.num_params)
        return self.theta + self.sigma * self.eps

    def tell(self, fitnesses):
        fitnesses = np.array(fitnesses).reshape(-1, 1)
        dmu = (fitnesses * self.eps).mean(axis=0) / self.sigma
        self.velocity = self.momentum * self.velocity + (1 - self.momentum) * dmu
        self.theta += self.learning_rate * self.velocity
        self.sigma *= self.sigma_decay
        self.learning_rate *= self.learning_rate_decay


def OpenES_experiment(obj, num_steps=100, sigma_init=1):
    es = OpenES(
        num_params=2,
        popsize=512,
        sigma_init=sigma_init,
        learning_rate=1000,
        learning_rate_decay=0.00001 ** (1 / num_steps),
        sigma_decay=0.01 ** (1 / num_steps),
    )
    populations, fitnesses, mu = [], [], []
    for i in range(num_steps):
        pop = es.ask()
        populations.append(pop)
        fitness = obj(pop)
        fitnesses.append(fitness)
        mu.append(es.theta.copy())
        es.tell(fitness)
    return (
        es,
        torch.from_numpy(np.stack(populations)).float(),
        torch.from_numpy(np.stack(fitnesses)).float(),
        torch.from_numpy(np.stack(mu)).float(),
    )


def OpenES_benchmark(objs, num_steps, **kwargs):
    """OpenES benchmark function."""
    record = {}
    for foo_name in objs:
        obj, obj_rescaled = get_obj(foo_name, **kwargs)
        es, traj, fitnesses, mu = OpenES_experiment(
            obj_rescaled, num_steps=num_steps, sigma_init=kwargs.get("sigma_init", 4)
        )
        record[foo_name] = {"fitnesses": fitnesses}
    return record


# endregion


# region: PEPG Benchmark
def PEPG_experiment(obj, num_steps=10, sigma_init=1):
    from src.diffevo.es import PEPG

    es = PEPG(
        num_params=2,
        popsize=512,
        sigma_init=sigma_init,
        sigma_decay=0.01 ** (1 / num_steps),
        elite_ratio=0.1,
    )
    populations, mus, sigmas, fitnesses = [], [], [], []
    for i in range(num_steps):
        pop = es.ask()
        mus.append(deepcopy(es.mu))
        sigmas.append(deepcopy(es.sigma))
        populations.append(deepcopy(pop))
        fitness = obj(pop)
        fitnesses.append(fitness)
        es.tell(fitness)
    return (
        es,
        torch.from_numpy(np.stack(populations)).float(),
        np.stack(mus),
        np.stack(sigmas),
        torch.from_numpy(np.stack(fitnesses)).float(),
    )


def PEPG_benchmark(objs, num_steps, **kwargs):
    """PEPG benchmark function."""
    record = {}
    for foo_name in objs:
        obj, obj_rescaled = get_obj(foo_name, **kwargs)
        es, traj, mus, sigmas, fitnesses = PEPG_experiment(
            obj_rescaled, num_steps=num_steps, sigma_init=kwargs.get("sigma_init", 4)
        )
        record[foo_name] = {"fitnesses": fitnesses}
    return record


# endregion


# region: EliteGenerator Benchmark
def EliteGenerator_benchmark(objs, num_steps, **kwargs):
    """EliteGenerator benchmark function."""
    from src.diffevo.optimizers.diffevo import DiffEvo
    from src.diffevo.generators import EliteGenerator

    record = {}
    for name in objs:
        obj, obj_rescaled = get_obj(name, **kwargs)
        optimizer = DiffEvo(
            num_step=num_steps,
            scaling=kwargs.get("scaling", 4.0),
            generator_class=EliteGenerator,
            generator_config={"k": kwargs.get("num_pop", 256) // 10},
        )
        initial_population = torch.randn(kwargs.get("num_pop", 256), 2)
        optimized_population, trace, fitness_counts = optimizer.optimize(
            obj_rescaled, initial_population, trace=True
        )
        record[name] = {"fitnesses": fitness_counts}
    return record


# endregion


# region: PG Benchmark
class Policy(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Policy, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, 128)
        self.fc2 = torch.nn.Linear(128, 128)
        self.mean = torch.nn.Linear(128, output_dim)
        self.log_std = torch.nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.mean(x)


def reinforce_experiment(obj, policy, num_steps, dim=2, num_pop=512, lr=1e-3):
    from torch.distributions import Normal

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    trace, fitnesses = [], []
    for _ in range(num_steps):
        state = torch.zeros(1)
        mean = policy(state)
        dist = Normal(mean, policy.log_std.exp())
        actions = dist.sample((num_pop,))
        log_probs = dist.log_prob(actions).sum(dim=-1)
        rewards = obj(actions)
        loss = -(log_probs * rewards).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        trace.append(actions.detach().numpy())
        fitnesses.append(rewards.detach().numpy())
    return np.array(trace), np.array(fitnesses)


def PG_benchmark(objs, num_steps, **kwargs):
    """PG benchmark function."""
    records = {}
    for obj_name in objs:
        obj, _ = get_obj(obj_name, **kwargs)
        dim = 2
        if "_4d" in obj_name:
            dim = 4
        elif "_32d" in obj_name:
            dim = 32
        elif "_256d" in obj_name:
            dim = 256
        policy = Policy(1, dim)
        trace, fitnesses = reinforce_experiment(
            obj, policy, num_steps, dim=dim, lr=kwargs.get("lr", 1e-3)
        )
        records[obj_name] = {"trace": trace, "fitnesses": fitnesses}
    return records


# endregion
