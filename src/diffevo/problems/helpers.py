import torch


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
