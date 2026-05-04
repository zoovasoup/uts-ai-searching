from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from ga.population import Bounds, decode_chromosome

Chromosome = str
DEFAULT_BOUNDS: Bounds = (-10.0, 10.0)
EPSILON = 1e-9


def decode(chromosome: Chromosome, bounds: Bounds = DEFAULT_BOUNDS) -> Tuple[float, float, str, str]:
    # Chromosome is binary-coded and decoded into x1/x2.
    return decode_chromosome(chromosome, bounds)


def objective_function(chromosome: Chromosome, bounds: Bounds = DEFAULT_BOUNDS) -> float:
    x1, x2, _, _ = decode(chromosome, bounds)
    angle = x1 + x2
    cosine = math.cos(angle)

    # Avoid unstable values near tan poles.
    if abs(cosine) < 1e-12:
        return float("inf")

    value = -(math.sin(x1) * math.cos(x2) * math.tan(angle) + 0.5 * math.exp(1.0 - math.sqrt(x2 * x2)))
    if not math.isfinite(value):
        return float("inf")
    return value


def selection_scores(objective_values: Sequence[float]) -> List[float]:
    finite_values = [value for value in objective_values if math.isfinite(value)]
    if not finite_values:
        return [1.0 for _ in objective_values]

    worst_value = max(finite_values)
    scores = []
    for value in objective_values:
        if not math.isfinite(value):
            scores.append(EPSILON)
        else:
            scores.append(max(worst_value - value, 0.0) + EPSILON)

    return scores


def evaluate_population(population: Sequence[Chromosome], bounds: Bounds = DEFAULT_BOUNDS) -> List[float]:
    return [objective_function(individual, bounds) for individual in population]
