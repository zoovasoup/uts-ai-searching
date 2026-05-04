from __future__ import annotations

import random
from typing import List, Tuple

Chromosome = str


def bit_flip_mutation(chromosome: Chromosome, mutation_rate: float) -> Tuple[Chromosome, List[int]]:
    mutated_bits = []
    mutated_positions: List[int] = []

    for index, bit in enumerate(chromosome, start=1):
        if random.random() < mutation_rate:
            mutated_bits.append("1" if bit == "0" else "0")
            mutated_positions.append(index)
        else:
            mutated_bits.append(bit)

    return "".join(mutated_bits), mutated_positions
