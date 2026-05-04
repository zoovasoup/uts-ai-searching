# Genetic Algorithm Optimization Program

This project implements a simple genetic algorithm in Python using only `math`, `random`, and `matplotlib`.

## Objective

The project minimizes the function from the assignment:

`f(x1, x2) = - (sin(x1)cos(x2)tan(x1 + x2) + 1/2 * exp(1 - sqrt(x2^2)))`

The GA uses a maximization score internally:

`fitness = -f`

Note: `tan(x1 + x2)` has singularities, so the implementation avoids exact poles during evaluation.

## Representation

- Binary chromosome
- `16` bits for `x1`
- `16` bits for `x2`
- Total chromosome length: `32` bits

## Features

- Roulette wheel selection
- One-point crossover
- Bit-flip mutation
- Elitism survivor selection
- Fitness and population visualization

## Run

```bash
python main.py
```

## Output

- Console output with generation snapshots
- Final result includes parent, cut point, and mutation provenance for the best chromosome
- Best chromosome in binary form
- Decoded `x1`
- Decoded `x2`
- Minimum objective value
- Best fitness score
- `artifacts/fitness_progress.png`
- `artifacts/population_scatter.png`

## Notes

- Population size: 50
- Max generation: 100
- Crossover probability: 0.8
- Mutation probability: 0.1
