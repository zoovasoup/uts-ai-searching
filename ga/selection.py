from __future__ import annotations

import random
from typing import Sequence

Chromosome = str

def roulette_wheel_selection(population: Sequence[Chromosome], scores: Sequence[float]) -> Chromosome:
    if not population:
        raise ValueError("Population cannot be empty")

    total_score = sum(scores)
    if total_score <= 0:
        return random.choice(list(population))

    pick = random.uniform(0.0, total_score)
    cumulative = 0.0
    for chromosome, score in zip(population, scores):
        cumulative += score
        if cumulative >= pick:
            return chromosome

    return population[-1]
