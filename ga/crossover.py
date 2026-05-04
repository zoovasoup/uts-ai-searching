from __future__ import annotations

import random
from typing import Tuple

Chromosome = str


def one_point_crossover(parent1: Chromosome, parent2: Chromosome, cut_point: int | None = None) -> Tuple[Chromosome, Chromosome, int]:
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have the same chromosome length")

    if len(parent1) < 2:
        raise ValueError("Chromosome length must be at least 2")

    if cut_point is None:
        cut_point = random.randint(1, len(parent1) - 1)

    child1 = parent1[:cut_point] + parent2[cut_point:]
    child2 = parent2[:cut_point] + parent1[cut_point:]
    return child1, child2, cut_point
