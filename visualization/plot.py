from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ga.population import Bounds, decode_chromosome


def plot_fitness_history(best_history: Sequence[float], average_history: Sequence[float], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(best_history, label="Best Objective", linewidth=2)
    ax.plot(average_history, label="Average Objective", linewidth=2)
    ax.set_title("Objective Progress per Generation")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Objective Value")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_population_scatter(
    population: Sequence[str],
    best_individual: str,
    output_path: Path,
    bounds: Bounds,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    decoded_population = [decode_chromosome(individual, bounds) for individual in population]
    x1_values = [individual[0] for individual in decoded_population]
    x2_values = [individual[1] for individual in decoded_population]
    best_x1, best_x2, _, _ = decode_chromosome(best_individual, bounds)
    ax.scatter(x1_values, x2_values, alpha=0.7, label="Population")
    ax.scatter([best_x1], [best_x2], color="red", marker="*", s=180, label="Best Individual")
    ax.set_title("Population Scatter Plot")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
