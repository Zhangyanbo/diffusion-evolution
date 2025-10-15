import matplotlib.pyplot as plt
import torch
import numpy as np


def plot_alpha_schedules(ax=None, T=100):
    """Plots common alpha schedules."""
    if ax is None:
        ax = plt.gca()

    t = torch.linspace(0, T, T)
    alpha_linear = 1 - t / T
    alpha_cosine = torch.cos(t * np.pi / T) / 2 + 0.5
    beta0 = 0.0003
    gamma = 0.069
    alpha_ddpm = torch.exp(-beta0 * t - gamma * (t**2) / T)

    # Colors used in the original plot
    colors = ["#6F6E6E", "#F5851E", "#343434"]

    ax.plot(t, alpha_linear, label="Linear", color=colors[0])
    ax.plot(t, alpha_cosine, label="Cosine", color=colors[1])
    ax.plot(t, alpha_ddpm, label="DDPM", color=colors[2])
    ax.legend()
    ax.set_xlabel("$t$")
    ax.set_ylabel("$\\alpha$")
    ax.set_title(r"$\alpha$ schedule")
    return ax
