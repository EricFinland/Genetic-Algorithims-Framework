import math

from ga import make_default_ga


def sphere_fitness(genome):
    # Maximize the negative sphere function -> best fitness is 0 at origin.
    return -sum(g * g for g in genome)


def test_ga_improves_over_generations():
    ga = make_default_ga(sphere_fitness, population_size=30, genome_length=5, mutation_rate=0.2)

    pop0 = ga.init_population()
    best0 = pop0.best().fitness

    popN = ga.evolve(generations=20)
    bestN = popN.best().fitness

    # Over time, we expect the GA to move closer to 0 (less negative).
    assert bestN >= best0
    assert bestN <= 1e-6  # close to zero


def test_ga_respects_population_size():
    ga = make_default_ga(sphere_fitness, population_size=42, genome_length=3)

    pop = ga.evolve(generations=5)
    assert len(pop.individuals) == 42


def test_ga_genomes_have_expected_length():
    ga = make_default_ga(sphere_fitness, population_size=10, genome_length=7)

    pop = ga.evolve(generations=1)
    lengths = {len(ind.genome) for ind in pop.individuals}
    assert lengths == {7}
