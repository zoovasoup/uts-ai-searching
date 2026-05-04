from __future__ import annotations

import math
import random
from pathlib import Path

from ga.crossover import one_point_crossover
from ga.evaluation import (
    DEFAULT_BOUNDS,
    decode,
    evaluate_population,
    selection_scores,
)
from ga.mutation import bit_flip_mutation
from ga.population import BIT_PER_VAR, create_population
from ga.selection import roulette_wheel_selection
from ga.survivor import elitism_survivor
from visualization.plot import plot_fitness_history, plot_population_scatter

POPULATION_SIZE = 100
MAX_GENERATION = 100
PC = 0.8
PM = 0.1
ELITE_SIZE = 1
SNAPSHOT_INTERVAL = 10
BOUNDS = DEFAULT_BOUNDS
SEED = 67


def print_header() -> None:
    print("=" * 62)
    print("   GENETIC ALGORITHM -  Minimasi f(x1, x2)")
    print("=" * 62)
    print(
        f"  Populasi: {POPULATION_SIZE} | Bit/var: {BIT_PER_VAR} | Pc: {PC} | Pm: {PM} | Generasi: {MAX_GENERATION}"
    )
    print("=" * 62)


def print_generation_snapshot(generation: int, chromosome: str, fitness_score: float, objective_value: float) -> None:
    x1, x2, _, _ = decode(chromosome, BOUNDS)
    print(
        f"Gen {generation:>4} | Fitness: {fitness_score:>12.6f} | f(x1,x2): {objective_value:>12.6f} | x1={x1:>8.4f}  x2={x2:>8.4f}"
    )


def format_cut(chromosome: str, cut_point: int | None) -> str:
    if cut_point is None:
        return chromosome
    return f"{chromosome[:cut_point]} | {chromosome[cut_point:]}"


def print_final_result(best_individual: dict) -> None:
    best_chromosome = best_individual["chromosome"]
    best_objective = best_individual["objective"]
    x1, x2, x1_bits, x2_bits = decode(best_chromosome, BOUNDS)
    lineage = best_individual.get("lineage") or {}
    print()
    print("=" * 62)
    print("                       HASIL AKHIR")
    print("=" * 62)
    print()
    print(f"  Kromosom Terbaik\t: {best_chromosome}")
    print(f"     Bagian x1 (bit)\t: {x1_bits}")
    print(f"     Bagian x2 (bit)\t: {x2_bits}")
    print(f"     Nilai x1\t\t: {x1:.6f}")
    print(f"     Nilai x2\t\t: {x2:.6f}")
    print(f"     Nilai f(x1,x2)\t: {best_objective:.6f}")

    print()
    print("  Asal Pembentukan")
    if lineage:
        print(f"     Child\t\t: {lineage.get('child_index', '-')}")
        parent1 = lineage.get("parent1", "-")
        parent2 = lineage.get("parent2", "-")
        cut_point = lineage.get("cut_point")
        print(f"     Parent 1\t\t: {parent1}")
        print(f"     Parent 1 cut\t: {format_cut(parent1, cut_point) if cut_point is not None else '-'}")
        print(f"     Parent 2\t\t: {parent2}")
        print(f"     Parent 2 cut\t: {format_cut(parent2, cut_point) if cut_point is not None else '-'}")
        print(f"     Titik potong\t: {cut_point if cut_point is not None else '-'}")
        cross_chromosome = lineage.get("cross_chromosome")
        mutated_chromosome = lineage.get("mutated_chromosome")
        print(f"     Hasil cross\t: {cross_chromosome}")
        print(f"     Hasil cross cut\t: {format_cut(cross_chromosome, cut_point) if cross_chromosome else '-'}")
        mutations = lineage.get("mutations", [])
        mutation_text = ", ".join(str(position) for position in mutations) if mutations else "-"
        print(f"     Mutasi bit\t\t: {mutation_text}")
        print(f"     Hasil mutasi\t: {mutated_chromosome if mutated_chromosome else '-'}")
        print(f"     Hasil akhir\t: {best_chromosome}")
    else:
        print("     Parent 1\t\t: -")
        print("     Parent 1 cut\t: -")
        print("     Parent 2\t\t: -")
        print("     Parent 2 cut\t: -")
        print("     Titik potong\t: -")
        print("     Hasil cross\t: -")
        print("     Hasil cross cut\t: -")
        print("     Mutasi bit\t\t: -")
        print("     Hasil  mutasi\t: -")
        print("     Hasil akhir\t: -")
    print("=" * 62)


def build_offspring(population: list[dict], scores: list[float]) -> list[dict]:
    offspring: list[dict] = []
    chromosomes = [individual["chromosome"] for individual in population]

    while len(offspring) < len(chromosomes):
        parent1 = roulette_wheel_selection(chromosomes, scores)
        parent2 = roulette_wheel_selection(chromosomes, scores)

        cut_point: int | None = None
        if random.random() < PC:
            cross_child1, cross_child2, cut_point = one_point_crossover(parent1, parent2)
        else:
            cross_child1, cross_child2 = parent1, parent2

        child1, mutation1 = bit_flip_mutation(cross_child1, PM)
        child2, mutation2 = bit_flip_mutation(cross_child2, PM)

        offspring.append(
            {
                "chromosome": child1,
                "lineage": {
                    "child_index": 1,
                    "parent1": parent1,
                    "parent2": parent2,
                    "cut_point": cut_point,
                    "cross_chromosome": cross_child1,
                    "mutated_chromosome": child1,
                    "mutations": mutation1,
                },
            }
        )
        if len(offspring) < len(chromosomes):
            offspring.append(
                {
                    "chromosome": child2,
                    "lineage": {
                        "child_index": 2,
                        "parent1": parent1,
                        "parent2": parent2,
                        "cut_point": cut_point,
                        "cross_chromosome": cross_child2,
                        "mutated_chromosome": child2,
                        "mutations": mutation2,
                    },
                }
            )

    return offspring


def run_ga() -> None:
    random.seed(SEED)

    population = create_population(POPULATION_SIZE)
    best_objective_history: list[float] = []
    average_objective_history: list[float] = []
    global_best_individual: dict | None = None
    global_best_objective = float("inf")

    print_header()

    for generation in range(1, MAX_GENERATION + 1):
        chromosomes = [individual["chromosome"] for individual in population]
        objective_values = evaluate_population(chromosomes, BOUNDS)
        scores = selection_scores(objective_values)

        best_index = min(range(len(chromosomes)), key=lambda index: objective_values[index])
        current_best_individual = dict(population[best_index])
        current_best_chromosome = chromosomes[best_index]
        current_best_objective = objective_values[best_index]
        current_best_score = scores[best_index]

        finite_objectives = [value for value in objective_values if math.isfinite(value)]
        average_objective = sum(finite_objectives) / len(finite_objectives) if finite_objectives else float("inf")

        best_objective_history.append(current_best_objective)
        average_objective_history.append(average_objective)

        current_best_individual["objective"] = current_best_objective

        if current_best_objective < global_best_objective:
            global_best_objective = current_best_objective
            global_best_individual = current_best_individual

        if generation == 1 or generation % SNAPSHOT_INTERVAL == 0 or generation == MAX_GENERATION:
            print_generation_snapshot(generation, current_best_chromosome, current_best_score, current_best_objective)

        if generation < MAX_GENERATION:
            offspring = build_offspring(population, scores)
            population = elitism_survivor(population, offspring, objective_values, ELITE_SIZE)

    fitness_plot_path = Path("artifacts") / "fitness_progress.png"
    scatter_plot_path = Path("artifacts") / "population_scatter.png"

    plot_fitness_history(best_objective_history, average_objective_history, fitness_plot_path)
    plot_population_scatter([individual["chromosome"] for individual in population], global_best_individual["chromosome"], scatter_plot_path, BOUNDS)

    print_final_result(global_best_individual)
    print(f"Grafik fitness: {fitness_plot_path.resolve()}")
    print(f"Grafik populasi: {scatter_plot_path.resolve()}")


if __name__ == "__main__":
    run_ga()
