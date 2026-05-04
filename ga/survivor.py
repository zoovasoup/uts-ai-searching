from __future__ import annotations

from typing import Sequence


def elitism_survivor(
    current_population: Sequence[dict],
    offspring: Sequence[dict],
    objective_values: Sequence[float],
    elite_size: int = 1,
) -> list[dict]:
    if not current_population:
        return [dict(individual) for individual in offspring]

    elite_count = max(0, min(elite_size, len(current_population)))
    ranked_indices = sorted(
        range(len(current_population)),
        key=lambda index: objective_values[index],
    )
    elites = [dict(current_population[index]) for index in ranked_indices[:elite_count]]
    next_population = elites + [dict(individual) for individual in offspring]
    return next_population[: len(current_population)]
