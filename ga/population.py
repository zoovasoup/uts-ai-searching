from __future__ import annotations

import random
from typing import List, Sequence, Tuple

Chromosome = str
Population = List[Chromosome]
Bounds = Tuple[float, float]

BIT_PER_VAR = 16
VAR_COUNT = 2
CHROMOSOME_BITS = BIT_PER_VAR * VAR_COUNT


def create_individual() -> Chromosome:
    return "".join(random.choice("01") for _ in range(CHROMOSOME_BITS))


def create_population(size: int) -> List[dict]:
    return [{"chromosome": create_individual(), "lineage": None} for _ in range(size)]


def split_chromosome(chromosome: Chromosome) -> tuple[str, str]:
    midpoint = len(chromosome) // 2
    return chromosome[:midpoint], chromosome[midpoint:]


def bits_to_int(bits: str) -> int:
    return int(bits, 2)


def int_to_bits(value: int, bit_per_var: int = BIT_PER_VAR) -> str:
    return format(value, f"0{bit_per_var}b")


def clip_value(value: float, bounds: Bounds) -> float:
    lower, upper = bounds
    return max(lower, min(upper, value))


def decode_gene(bits: str, bounds: Bounds) -> float:
    lower, upper = bounds
    levels = (1 << len(bits)) - 1
    if levels <= 0:
        return lower
    ratio = bits_to_int(bits) / levels
    return lower + ratio * (upper - lower)


def decode_chromosome(chromosome: Chromosome, bounds: Bounds) -> tuple[float, float, str, str]:
    x1_bits, x2_bits = split_chromosome(chromosome)
    x1 = decode_gene(x1_bits, bounds)
    x2 = decode_gene(x2_bits, bounds)
    return x1, x2, x1_bits, x2_bits


def encode_gene(value: float, bounds: Bounds, bit_per_var: int = BIT_PER_VAR) -> str:
    lower, upper = bounds
    levels = (1 << bit_per_var) - 1
    clipped = clip_value(value, bounds)
    ratio = (clipped - lower) / (upper - lower)
    encoded = round(ratio * levels)
    encoded = max(0, min(levels, encoded))
    return int_to_bits(encoded, bit_per_var)


def encode_chromosome(chromosome: Sequence[float], bounds: Bounds, bit_per_var: int = BIT_PER_VAR) -> tuple[str, str, str]:
    x1_bits = encode_gene(chromosome[0], bounds, bit_per_var)
    x2_bits = encode_gene(chromosome[1], bounds, bit_per_var)
    return x1_bits + x2_bits, x1_bits, x2_bits
