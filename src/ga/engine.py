from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Protocol, Sequence, Tuple, runtime_checkable
import random

Genome = Sequence[float]


@runtime_checkable
class Individual(Protocol):  # pragma: no cover - Protocol container
    genome: Genome
    fitness: float


@dataclass
class Population:
    individuals: List[Individual]

    def best(self) -> Individual:
        return max(self.individuals, key=lambda ind: ind.fitness)


FitnessFn = Callable[[Genome], float]
SelectionFn = Callable[[Population, int], List[Individual]]
CrossoverFn = Callable[[Genome, Genome], Tuple[Genome, Genome]]
MutationFn = Callable[[Genome], Genome]


class GeneticAlgorithm:
    """Genetic algorithm driver.

    This class wires together configurable building blocks:

    - Fitness function
    - Selection
    - Crossover
    - Mutation

    It operates on numeric genomes (sequences of floats), which makes it
    straightforward to adapt to many real-world optimization problems.
    """

    def __init__(
        self,
        fitness_fn: FitnessFn,
        selection_fn: SelectionFn,
        crossover_fn: CrossoverFn,
        mutation_fn: MutationFn,
        population_size: int = 100,
        genome_length: int = 10,
        mutation_rate: float = 0.1,
    ) -> None:
        if population_size <= 0:
            raise ValueError("population_size must be positive")
        if genome_length <= 0:
            raise ValueError("genome_length must be positive")

        self.fitness_fn = fitness_fn
        self.selection_fn = selection_fn
        self.crossover_fn = crossover_fn
        self.mutation_fn = mutation_fn
        self.population_size = population_size
        self.genome_length = genome_length
        self.mutation_rate = mutation_rate

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _random_genome(self) -> Genome:
        return [random.uniform(-5.0, 5.0) for _ in range(self.genome_length)]

    def _evaluate(self, genome: Genome) -> Tuple[Genome, float]:
        return genome, self.fitness_fn(genome)

    def init_population(self) -> Population:
        individuals = []
        for _ in range(self.population_size):
            genome = self._random_genome()
            g, fit = self._evaluate(genome)
            individuals.append(_SimpleIndividual(g, fit))
        return Population(individuals)

    # ------------------------------------------------------------------
    # Evolution loop
    # ------------------------------------------------------------------
    def evolve(self, generations: int) -> Population:
        """Run the GA for a fixed number of generations.

        Returns the final population; use :meth:`Population.best` to get
        the best individual.
        """

        pop = self.init_population()
        for _ in range(generations):
            pop = self._next_generation(pop)
        return pop

    def _next_generation(self, pop: Population) -> Population:
        # Selection
        parents = self.selection_fn(pop, self.population_size)

        # Crossover & mutation
        new_individuals: List[Individual] = []
        while len(new_individuals) < self.population_size:
            p1, p2 = random.sample(parents, 2)
            c1_genome, c2_genome = self.crossover_fn(p1.genome, p2.genome)

            c1_genome = self._maybe_mutate(c1_genome)
            c2_genome = self._maybe_mutate(c2_genome)

            g1, f1 = self._evaluate(c1_genome)
            g2, f2 = self._evaluate(c2_genome)

            new_individuals.append(_SimpleIndividual(g1, f1))
            if len(new_individuals) < self.population_size:
                new_individuals.append(_SimpleIndividual(g2, f2))

        return Population(new_individuals)

    def _maybe_mutate(self, genome: Genome) -> Genome:
        return [self.mutation_fn([gene])[0] if random.random() < self.mutation_rate else gene for gene in genome]


@dataclass
class _SimpleIndividual:
    genome: Genome
    fitness: float


# ----------------------------------------------------------------------
# Default building blocks
# ----------------------------------------------------------------------


def tournament_selection(pop: Population, k: int, tournament_size: int = 3) -> List[Individual]:
    """Return ``k`` parents using tournament selection.

    Repeatedly sample ``tournament_size`` individuals and keep the best.
    """

    if k <= 0:
        raise ValueError("k must be positive")

    chosen: List[Individual] = []
    for _ in range(k):
        competitors = random.sample(pop.individuals, tournament_size)
        chosen.append(max(competitors, key=lambda ind: ind.fitness))
    return chosen


def single_point_crossover(a: Genome, b: Genome) -> Tuple[Genome, Genome]:
    if len(a) != len(b):
        raise ValueError("Genomes must be of equal length")
    if len(a) < 2:
        return list(a), list(b)
    point = random.randint(1, len(a) - 1)
    return list(a[:point]) + list(b[point:]), list(b[:point]) + list(a[point:])


def gaussian_mutation(genome: Genome, sigma: float = 0.1) -> Genome:
    return [gene + random.gauss(0.0, sigma) for gene in genome]


# Convenience factory ----------------------------------------------------


def make_default_ga(
    fitness_fn: FitnessFn,
    population_size: int = 100,
    genome_length: int = 10,
    mutation_rate: float = 0.1,
) -> GeneticAlgorithm:
    """Create a GA with sensible default operators.

    - Tournament selection
    - Single-point crossover
    - Gaussian mutation
    """

    return GeneticAlgorithm(
        fitness_fn=fitness_fn,
        selection_fn=tournament_selection,
        crossover_fn=single_point_crossover,
        mutation_fn=lambda g: gaussian_mutation(g),
        population_size=population_size,
        genome_length=genome_length,
        mutation_rate=mutation_rate,
    )
