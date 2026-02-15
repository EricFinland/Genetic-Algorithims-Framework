# ga-lite: Genetic Algorithm Framework

A small, composable **genetic algorithm (GA)** framework implemented in
pure Python. It provides reusable building blocks for evolutionary
optimization:

- Population and individual representations
- Selection operators (tournament selection)
- Crossover operators (single-point crossover)
- Mutation operators (Gaussian mutation)
- A driver that wires everything together

The focus is on clarity and extensibility rather than squeezing out the
last bit of performance.

## Why this is technically interesting

This project highlights skills that are useful in both ML/optimization
and systems work:

- **Algorithmic thinking** – representing genomes, fitness functions,
  selection, crossover, and mutation in a way that can be swapped out.
- **API design** – providing a high-level `GeneticAlgorithm` interface
  with a convenience factory `make_default_ga`, while still allowing
  custom operators.
- **Testing stochastic algorithms** – writing tests that assert
  statistical behavior (e.g., fitness improves over generations) rather
  than exact values.

The core implementation lives in `src/ga/engine.py`.

## Project structure

```text
genetic-algorithms-framework/
├─ pyproject.toml        # PEP 621 metadata + dev dependencies
├─ README.md             # This file
├─ src/
│  └─ ga/
│     ├─ __init__.py
│     └─ engine.py       # GA engine and default operators
└─ tests/
   └─ test_engine.py     # Property-style unit tests
```

## Installation

Create and activate a virtual environment, then install the project in
editable mode with dev dependencies.

On Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running the tests

From an activated virtual environment:

```bash
py -m pytest
# or
pytest
```

The tests in `tests/test_engine.py` check that:

- The GA improves fitness over generations on a simple benchmark
  function (the sphere function).
- Population size remains constant through evolution.
- Genomes have the expected length.

Because GAs are stochastic, the tests assert qualitative behavior
(\"fitness improves\") rather than exact numeric equality.

## Example usage

This example uses the built-in operators to minimize the sphere function
(\"sum of squares\") in 10 dimensions.

```python
from ga import make_default_ga

# We want to *maximize* fitness, so we use the negative sphere.
def sphere_fitness(genome):
    return -sum(g * g for g in genome)

# Create a GA with default operators
 ga = make_default_ga(
     fitness_fn=sphere_fitness,
     population_size=50,
     genome_length=10,
     mutation_rate=0.2,
 )

# Run for 50 generations
 final_pop = ga.evolve(generations=50)
 best = final_pop.best()

 print("Best fitness:", best.fitness)
 print("Best genome:", best.genome)
```

## Extending the framework

You can plug in your own operators by constructing `GeneticAlgorithm`
explicitly:

```python
from ga.engine import GeneticAlgorithm

# Your custom operators here

def custom_selection(pop, k):
    ...


def custom_crossover(a, b):
    ...


def custom_mutation(genome):
    ...


def fitness(genome):
    ...

 ga = GeneticAlgorithm(
     fitness_fn=fitness,
     selection_fn=custom_selection,
     crossover_fn=custom_crossover,
     mutation_fn=custom_mutation,
     population_size=100,
     genome_length=8,
 )
```

Because the entire implementation is under 200 lines, it's realistic to
read and fully understand the code before adapting it to a more complex
optimization problem.

## Git: how to publish this to GitHub

A local Git repository has already been initialized for you.

After you create an empty GitHub repository (for example
`ga-lite`), run the following from **this** folder:

```bash
# 1. Add the remote (replace <your-username> and repo name)
git remote add origin git@github.com:<your-username>/ga-lite.git

# 2. Ensure main branch name
git branch -M main

# 3. Push your local history
git push -u origin main
```

This keeps all Git operations local until you're ready to publish.
